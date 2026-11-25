"""Review fixes for auto-compaction: it is not tried when even the kept messages are above the threshold, and
after a failed attempt it waits until the context has grown by a tenth of the window."""
import pytest

from shh_code.backends.base import BackendError
from test_p11_compact_agent import overfill, three_turns
from test_p11_compact_fakes import is_summary_request


def summaries(b):
    return [m for m, _ in b.requests if is_summary_request(m)]


def test_no_summary_request_when_the_kept_part_alone_is_above_the_threshold(tmp_path):
    agent, b, out, infos = three_turns(tmp_path)
    agent.usage.window, agent.compact_threshold = 1000, 0.5  # the system prompt alone is above 500 tokens
    for q in ("four", "five", "six"):
        assert agent.run_turn(q).ok
    assert summaries(b) == [] and infos == []
    assert "Auto-compaction skipped (what it would keep already comes to about" in out.getvalue()


@pytest.mark.parametrize("fail", ["error", "empty"])
def test_failed_auto_compaction_is_not_retried_until_the_context_grows(tmp_path, fail):
    def respond(messages, kw, backend):
        if is_summary_request(messages):
            if fail == "error":
                raise BackendError("HTTP 503")
            return "   "
        return "short"

    agent, b, out, infos = three_turns(tmp_path, respond)
    overfill(agent)
    assert agent.run_turn("one").ok
    assert len(summaries(b)) == 1
    for q in ("two", "three", "four"):  # a few small turns: well under a tenth of the 8K window
        assert agent.run_turn(q).ok
    assert len(summaries(b)) == 1 and out.getvalue().count("Auto-compaction failed") == 1
    agent.history[2]["content"] += "y" * 4000  # about 1K tokens more: worth another try
    assert agent.run_turn("five").ok
    assert len(summaries(b)) == 2


def test_a_successful_auto_compaction_clears_the_wait(tmp_path):
    calls = {"n": 0}

    def respond(messages, kw, backend):
        if is_summary_request(messages):
            calls["n"] += 1
            if calls["n"] == 1:
                raise BackendError("HTTP 503")
            return "SUMMARY"
        return "short"

    agent, b, out, infos = three_turns(tmp_path, respond)
    overfill(agent)
    assert agent.run_turn("one").ok and agent._compact_retry_at is not None
    agent.history[2]["content"] += "y" * 4000
    assert agent.run_turn("two").ok
    assert infos and infos[-1]["trigger"] == "auto" and agent._compact_retry_at is None

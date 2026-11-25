"""Auto-compaction follow-ups: a compaction that leaves the context above the threshold is not repeated before
every request, the floor counts the summary and the native tool schemas, and the wait is cleared once the
context is back under the threshold, by /compact and by /model."""
from shh_code.backends.pool import ModelSessions
from shh_code.compaction import estimate
from test_p11_compact_agent import answers, overfill, three_turns
from test_p11_compact_fakes import Fake, is_summary_request, make


def summaries(b):
    return [m for m, _ in b.requests if is_summary_request(m)]


def test_a_compaction_that_is_not_enough_is_not_repeated_every_request(tmp_path):
    agent, b, out, infos = three_turns(tmp_path, answers(summary="S" * 6000))  # a summary of ~1.5K tokens
    overfill(agent)
    assert agent.run_turn("four").ok
    assert len(summaries(b)) == 1 and agent.context_tokens() > 4500 and agent._compact_retry_at is not None
    for q in ("five", "six"):
        assert agent.run_turn(q).ok
    assert len(summaries(b)) == 1


def test_the_wait_is_cleared_under_the_threshold_by_compact_and_by_model(tmp_path):
    main = Fake(answers(), models=("m1", "m2"))
    main.attest("m1")
    pool = ModelSessions(main, "m1", main.last_report)
    agent, b, out = make(tmp_path, answers(), backend=main, sessions=pool)
    agent._compact_retry_at = 10 ** 9
    assert agent.run_turn("small").ok and agent._compact_retry_at is None  # under the threshold
    agent._compact_retry_at = 10 ** 9
    agent.compact()
    assert agent._compact_retry_at is None
    agent._compact_retry_at = 10 ** 9
    agent.switch_model("m2")
    assert agent._compact_retry_at is None


def test_floor_counts_native_tool_schemas(tmp_path):
    agent, b, out = make(tmp_path, lambda m, kw, be: "SUMMARY" if is_summary_request(m) else ("answer " * 50, []),
                         native=True)
    for q in ("one", "two", "three"):
        assert agent.run_turn(q).ok
    agent.history[2]["content"] += "x" * 8000
    kept = estimate([agent.history[0], *agent.history[3:]])
    schemas = agent.schema_tokens()
    assert schemas > 1000
    # without the schemas the kept part fits; with them (and the summary) it does not
    agent.compact_threshold = 0.5
    agent.window = 2 * (kept + schemas // 2)
    n = len(summaries(b))
    assert agent.run_turn("four").ok
    assert len(summaries(b)) == n and "Auto-compaction skipped" in out.getvalue()

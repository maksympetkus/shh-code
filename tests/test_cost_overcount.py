"""Cost overcounting: a request that fails before it is sent must not count the previous reply's usage again,
an estimated request gets the cache discount of the agent's last counted one, and a usage block shaped like
the real one (reasoning and cache details) is priced from prompt/completion/cached only."""
import io
import threading

import httpx
import pytest

from shh_code import pricing
from shh_code.backends import tinfoil as tb
from shh_code.backends.base import (
    BackendError,
    Check,
    ResponseVerification,
    StreamEvent,
    TransportError,
    VerificationError,
)
from shh_code.backends.sampling import SamplingError
from shh_code.usage import ESTIMATED, VERIFIED, UsageTracker
from test_agent_loop import FakeBackend, make_agent

# one reply's usage as the server reports it: 40K in (36K of it cached), 500 out of which 120 reasoning
REAL_USAGE = {
    "prompt_tokens": 40_000,
    "completion_tokens": 500,
    "total_tokens": 40_500,
    "prompt_tokens_details": {"cached_tokens": 36_000},
    "completion_tokens_details": {"reasoning_tokens": 120},
    "created_cache_tokens": 4_000,
}


class StaleUsageBackend(FakeBackend):
    """The first reply succeeds with REAL_USAGE; every later request fails before anything is sent, the way
    the old backend did it: without clearing last_usage first."""

    usage_provenance = VERIFIED

    def __init__(self, fail):
        super().__init__(["done"])
        self.fail = fail
        self.calls = 0

    def chat_stream(self, messages, *, max_tokens=None, temperature=None):
        self.calls += 1
        if self.calls == 1:
            yield StreamEvent("content", "done")
            self._last = ResponseVerification(True, True, [Check("sig", True)])
            self.last_usage = dict(REAL_USAGE)
            return
        self._last = None
        raise self.fail() if callable(self.fail) else self.fail


def _one_counted(agent):
    t = agent.usage.session()
    assert (t.requests, t.prompt, t.completion, t.cached) == (1, 40_000, 500, 36_000)


@pytest.mark.parametrize("fail", [lambda: TransportError("the network is down"), KeyboardInterrupt])
def test_reply_then_pre_send_failure_records_one_request(tmp_path, fail):
    agent, _, _, _ = make_agent(tmp_path, [], backend=StaleUsageBackend(fail))
    assert agent.run_turn("one").status == "done"
    agent.run_turn("two")
    _one_counted(agent)


def test_reply_then_pre_send_abort_records_one_request(tmp_path):
    stop = threading.Event()

    def abort():
        stop.set()  # a sibling's 402 or Ctrl-C marks the batch, then the backend refuses to send
        return BackendError("the request was cancelled")

    agent, _, _, _ = make_agent(tmp_path, [], backend=StaleUsageBackend(abort))
    agent.cancel = stop
    assert agent.run_turn("one").status == "done"
    agent.run_turn("two")  # a stopped batch: the BackendError branch counts a cancelled request, if any
    _one_counted(agent)


def test_repro_cost_is_one_request_not_two():
    u = UsageTracker()
    u.record_response("main", REAL_USAGE, VERIFIED, messages=[], reply_chars=0, model="glm-5-3")
    usd, complete = u.cost()
    assert complete and usd == pytest.approx(0.02627, abs=1e-5)  # was $0.053: the same request counted twice


def test_chat_stream_clears_last_usage_even_when_it_raises_before_sending():
    b = tb.TinfoilBackend("k" * 20, http=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))))
    b.last_usage = dict(REAL_USAGE)
    with pytest.raises(VerificationError):  # no attested session: refused before anything is sent
        next(b.chat_stream([{"role": "user", "content": "hi"}]))
    assert b.last_usage is None
    b.last_usage = dict(REAL_USAGE)
    with pytest.raises(SamplingError):  # a bad parameter, refused before the session is even looked at
        next(b.chat_stream([{"role": "user", "content": "hi"}], temperature=99.0))
    assert b.last_usage is None


def test_estimate_gets_the_cached_share_of_the_last_counted_request():
    u = UsageTracker()
    u.record_response("main", REAL_USAGE, VERIFIED, messages=[], reply_chars=0, model="glm-5-3")
    msgs = [{"role": "user", "content": "x" * 40_000}]
    r = u.record_response("main", None, ESTIMATED, messages=msgs, reply_chars=400, cancelled=True,
                          model="glm-5-3")
    assert r.provenance == ESTIMATED and r.prompt > 0
    assert r.cached == int(r.prompt * 0.9)  # 36K of 40K
    # the cached part is priced at the cached rate
    assert pricing.cost(pricing.PRICES["glm-5-3"], r.prompt, r.completion, r.cached) < \
        pricing.cost(pricing.PRICES["glm-5-3"], r.prompt, r.completion, 0)


def test_estimate_without_a_counted_request_has_no_cache_and_other_agents_do_not_lend_theirs():
    u = UsageTracker()
    u.record_response("explore#1", REAL_USAGE, VERIFIED, messages=[], reply_chars=0)
    u.record("main", 1000, 10, 0, ESTIMATED)  # estimates never set the share
    r = u.record_response("main", None, ESTIMATED, messages=[{"role": "user", "content": "x" * 4000}],
                          reply_chars=10)
    assert r.cached == 0


def test_estimate_share_is_clamped():
    u = UsageTracker()
    u.record("main", 100, 1, 500, VERIFIED)  # a server reporting more cached than prompt
    r = u.record_response("main", None, ESTIMATED, messages=[{"role": "user", "content": "x" * 4000}],
                          reply_chars=10)
    assert r.cached == r.prompt


def test_real_shaped_usage_prices_without_adding_reasoning_on_top():
    u = UsageTracker()
    r = u.record_response("main", REAL_USAGE, VERIFIED, messages=[], reply_chars=0, model="glm-5-3")
    assert (r.prompt, r.completion, r.cached) == (40_000, 500, 36_000)  # reasoning is inside completion
    p = pricing.PRICES["glm-5-3"]
    want = (4_000 * p.input_per_m + 36_000 * p.cached_per_m + 500 * p.output_per_m) / 1e6
    assert u.cost()[0] == pytest.approx(want)


def test_turn_line_labels_a_resumed_sessions_total():
    u = UsageTracker()
    u.record("main", 1000, 10, 0, VERIFIED, model="glm-5-3")
    assert any("session $" in t for v in u.status_variants(session_label=True) for t, _ in v)
    out = io.StringIO()
    u2 = UsageTracker()
    u2.new_session(u2.earlier_from([{"type": "meta", "model": "glm-5-3"},
                                    {"type": "usage", "turn": 1,
                                     "session_total": {"tokens_in": 1000, "tokens_out": 10, "cached": 0,
                                                       "requests": 1, "usd": 0.01, "complete": True}}]))
    u2.record("main", 1000, 10, 0, VERIFIED, model="glm-5-3")
    texts = [t for v in u2.status_variants(session_label=True) for t, _ in v]
    out.write("\n".join(texts))
    assert any(t.startswith("session (incl. resumed) $") for t in texts), out.getvalue()

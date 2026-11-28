"""How sub-agents (and the main agent) end when something goes wrong, offline with fakes only.

The failure modes found when sub-agents ended badly, each with the behaviour it has now:
- finish_reason "length": a final answer is asked to go on (twice at most), then marked as cut; a reply that
  spent the cap on reasoning, or was cut inside a tool call, fails with that reason;
- a re-attestation at the session's time limit never closes the client under a sibling's reply;
- a connection that drops, a front end answering 502/503/504 without EHBP, a timeout before the headers and a
  429 are retried with backoff, and only then fail the one sub-agent; after a 429 no new sub-agent starts until fewer than 2 are running;
- a failed sub-agent returns its partial work, and its siblings' reports are kept;
- a real verification failure (EHBP framing that does not authenticate, the wrong TLS key) is still a hard stop.
"""
import io
import threading
import time

import httpx
import pytest

from prompt_echo import echoed
from shh_code import agent as agent_mod, batchbox, ehbp
from shh_code.agent import CONTINUE_PROMPT, CUT_IN_CALL, CUT_IN_REASONING, CUT_MARK, Agent
from shh_code.attestation import netretry, tinfoil as tfa
from shh_code.backends import tinfoil as tb
from shh_code.backends.base import (
    RATE_LIMIT,
    Check as BaseCheck,
    ConnectionDropped,
    ProviderRefusal,
    ResponseVerification,
    StreamEvent,
    TransportError,
    VerificationError,
)
from shh_code.permissions import Permissions
from shh_code.ui import UI
from test_subagents import Script, requests_of, tc, without_context
from test_tinfoil_backend import KEY, Enclave, FakePin, chunk, make_backend, sse, verified

# ---------------------------------------------------------------- a scripted backend with finish reasons

class Fake(Script):
    """Script with dict replies: {"text", "calls", "finish" ("stop"), "fail" (raised after the text), "raise"
    (raised before anything), "before" (called with the backend first), "hold" (seconds before replying)}.
    It records how many requests were under way when each one started."""

    def __init__(self, script, **kw):
        super().__init__(script, **kw)
        self.active = 0
        self.starts = []  # (key, requests under way including this one, time)

    def chat_stream(self, messages, *, max_tokens=None, temperature=None, tools=None, **kw):
        key = without_context(next(m["content"] for m in messages if m["role"] == "user")).split("\n\n")[0]
        with self.lock:
            self.requests.append((key, [dict(m) for m in messages], tools))
            reply = self.script[key].pop(0)
            self.active += 1
            self.starts.append((key, self.active, time.monotonic()))
        try:
            self._last = None
            self.last_usage = None
            self.last_finish_reason = None
            if reply.get("before"):
                reply["before"](self)
            if reply.get("hold"):
                time.sleep(reply["hold"])
            if reply.get("raise"):
                raise reply["raise"]
            if reply.get("text"):
                yield StreamEvent("content", reply["text"])
            if reply.get("fail"):
                raise reply["fail"]
            self._last = ResponseVerification(True, True, [BaseCheck("aead", True)])
            self.last_finish_reason = reply.get("finish", "stop")
            if reply.get("calls"):
                yield StreamEvent("tool_calls", "", reply["calls"])
        finally:
            with self.lock:
                self.active -= 1


def fake(tmp_path, script, **kw):
    backend = Fake(script)
    out = io.StringIO()
    ui = UI(out=out, err=out, color=False)
    agent = Agent(backend, echoed(Permissions(interactive=True, input_fn=lambda q: "y")), ui, cwd=tmp_path, **kw)
    return agent, backend, out


def agents(*prompts):
    return {"text": "", "calls": [tc("Agent", f"a{i}", description=f"job {i}", prompt=p)
                                  for i, p in enumerate(prompts)]}


def results(agent):
    return {m["tool_call_id"]: m["content"] for m in agent.history if m["role"] == "tool"}


@pytest.fixture(autouse=True)
def quick_retries(monkeypatch):
    """The sub-agent's own resend of a broken reply waits nothing here; the backend's waits are recorded."""
    monkeypatch.setattr(agent_mod, "RETRY_DELAYS", (0.0,) * 5)
    waits = []
    monkeypatch.setattr(netretry, "sleep", waits.append)
    monkeypatch.setattr(tb, "_jitter", lambda delay: delay)
    return waits


# ---------------------------------------------------------------- #3: a blip mid-reply

def test_a_sub_agent_reply_that_breaks_off_is_sent_again(tmp_path):
    script = {"go": [agents("task 1"), {"text": "all done"}],
              "task 1": [{"text": "half a rep", "fail": ConnectionDropped("host broke off (ReadError)")},
                         {"text": "the report"}]}
    agent, b, out = fake(tmp_path, script)
    r = agent.run_turn("go")
    assert r.status == "done" and r.text == "all done"
    assert results(agent) == {"a0": "the report"}  # nothing of the broken reply is used
    assert len(requests_of(b, "task 1")) == 2


def test_drops_that_outlast_the_retries_fail_only_that_sub_agent_with_its_partial_work(tmp_path):
    notes = tmp_path / "notes.md"
    notes.write_text("alpha\n")
    script = {"go": [agents("task 1", "task 2"), {"text": "carried on"}],
              "task 1": [{"text": "Looking at the notes.", "calls": [tc("Read", "r1", path=str(notes))]},
                         *[{"text": "half", "fail": ConnectionDropped("x")} for _ in range(6)]],
              "task 2": [{"text": "report two"}]}
    agent, b, out = fake(tmp_path, script)
    r = agent.run_turn("go")
    assert r.status == "done" and r.text == "carried on"  # the parent's turn goes on
    got = results(agent)
    assert got["a1"] == "report two"
    a0 = got["a0"]
    assert a0.startswith("[error] failed: the connection to the enclave dropped mid-reply; gave up after 6 attempts.")
    assert "Looking at the notes." in a0 and f"Files read: {notes}" in a0 and "Tools used: Read x1" in a0
    assert "Hand the unfinished part to a new sub-agent" in a0
    assert len(requests_of(b, "task 1")) == 1 + 6
    assert "couldn't confirm" not in out.getvalue()


# ---------------------------------------------------------------- #4 and #7: a busy front end

def test_a_front_end_503_that_never_clears_fails_one_sub_agent_in_plain_words(tmp_path):
    busy = TransportError("the enclave's front end answered HTTP 503 (busy); gave up after 6 attempts", status=503)
    script = {"go": [agents("task 1", "task 2"), {"text": "ok"}],
              "task 1": [{"raise": busy}], "task 2": [{"text": "report two"}]}
    agent, b, out = fake(tmp_path, script)
    assert agent.run_turn("go").status == "done"
    got = results(agent)
    assert got["a0"] == "[error] failed: the enclave's front end answered HTTP 503 (busy); gave up after 6 attempts."
    assert got["a1"] == "report two"
    assert "EHBP" not in out.getvalue() and "couldn't confirm" not in out.getvalue()


def test_the_main_agent_names_a_busy_front_end_plainly(tmp_path):
    busy = TransportError("the enclave's front end answered HTTP 503 (busy); gave up after 6 attempts", status=503)
    agent, b, out = fake(tmp_path, {"go": [{"raise": busy}]})
    r = agent.run_turn("go")
    assert r.status == "backend_error" and not r.dropped
    text = out.getvalue()
    assert "Couldn't get a reply: the enclave's front end answered HTTP 503 (busy); gave up after 6 attempts." in text
    assert "EHBP" not in text and "couldn't confirm" not in text and "Backend error" not in text


# ---------------------------------------------------------------- #5: 429

def test_a_429_slows_the_batch_to_two_and_one_still_refused_fails_alone(tmp_path):
    def signal(backend):  # what TinfoilBackend.chat_stream does before it waits out a 429
        backend._notify_retry(ProviderRefusal(RATE_LIMIT, 429, ehbp_authenticated=False), 0.0, 1)

    refused = ProviderRefusal(RATE_LIMIT, 429, "{}", ehbp_authenticated=True, attempts=6)
    script = {"go": [agents(*[f"task {i}" for i in range(6)]), {"text": "ok"}],
              "task 0": [{"before": signal, "raise": refused}],
              **{f"task {i}": [{"text": f"report {i}", "hold": 0.3}] for i in range(1, 6)}}
    agent, b, out = fake(tmp_path, script)
    r = agent.run_turn("go")
    assert r.status == "done"  # not provider_refused: the rate limit failed one sub-agent, not the turn
    got = results(agent)
    assert got["a0"] == "[error] failed: rate limited by the provider (HTTP 429), still after 6 attempts."
    assert all(got[f"a{i}"] == f"report {i}" for i in range(1, 6))
    text = out.getvalue()
    assert "no new sub-agent starts until fewer than 2 are running" in text and "Tinfoil is rate limiting" not in text
    late = [n for key, n, _ in b.starts if key in ("task 4", "task 5")]  # queued behind the first four
    assert late and max(late) <= 2


# ---------------------------------------------------------------- #1: finish_reason "length"

def test_a_sub_agent_report_cut_at_max_tokens_is_continued(tmp_path):
    script = {"go": [agents("task 1"), {"text": "ok"}],
              "task 1": [{"text": "part one, ", "finish": "length"}, {"text": "part two.", "finish": "stop"}]}
    agent, b, out = fake(tmp_path, script)
    assert agent.run_turn("go").status == "done"
    assert results(agent)["a0"] == "part one, part two."
    first, second = requests_of(b, "task 1")
    assert second[1][-2:] == [{"role": "assistant", "content": "part one, "}, {"role": "user", "content": CONTINUE_PROMPT}]
    assert len(second[1]) == len(first[1]) + 2


def test_a_report_still_cut_after_two_continuations_is_marked(tmp_path):
    script = {"go": [agents("task 1"), {"text": "ok"}],
              "task 1": [{"text": f"part {i} ", "finish": "length"} for i in range(3)]}
    agent, b, out = fake(tmp_path, script)
    assert agent.run_turn("go").status == "done"
    report = results(agent)["a0"]
    assert report.startswith("[cut] part 0 part 1 part 2") and report.endswith(CUT_MARK)
    assert len(requests_of(b, "task 1")) == 3
    assert "finished, report cut at max_tokens" in out.getvalue()


def test_the_batch_footer_counts_a_cut_report_as_cut_not_failed(tmp_path):
    script = {"go": [agents("task 1", "task 2"), {"text": "ok"}],
              "task 1": [{"text": f"part {i} ", "finish": "length"} for i in range(3)],
              "task 2": [{"text": "report two"}]}
    agent, b, out = fake(tmp_path, script)
    assert agent.run_turn("go").status == "done"
    assert "done · 1 ok · 1 cut" in out.getvalue() and "failed" not in out.getvalue()
    assert batchbox.outcome("native", results(agent)["a0"]) == "cut"


def test_reasoning_that_used_up_max_tokens_is_a_failure_not_an_empty_report(tmp_path):
    script = {"go": [agents("task 1"), {"text": "ok"}], "task 1": [{"text": "", "finish": "length"}]}
    agent, b, out = fake(tmp_path, script)
    assert agent.run_turn("go").status == "done"
    assert results(agent)["a0"] == f"[error] failed: {CUT_IN_REASONING}."
    assert len(requests_of(b, "task 1")) == 1  # nothing to continue
    assert "finished without" not in out.getvalue()


def test_a_cut_inside_a_tool_call_is_a_clear_error_and_runs_nothing(tmp_path):
    target = tmp_path / "never.txt"
    script = {"go": [agents("task 1"), {"text": "ok"}],
              "task 1": [{"text": "", "calls": [tc("Read", "r1", path=str(target))], "finish": "length"}]}
    agent, b, out = fake(tmp_path, script)
    assert agent.run_turn("go").status == "done"
    report = results(agent)["a0"]
    assert report == f"[error] failed: {CUT_IN_CALL}."  # no "Tools used": the call never ran


def test_the_main_agent_continues_a_cut_answer_and_keeps_one_message(tmp_path):
    agent, b, out = fake(tmp_path, {"go": [{"text": "Hello ", "finish": "length"}, {"text": "world."}]})
    r = agent.run_turn("go")
    assert r.status == "done" and r.text == "Hello world." and not r.cut
    assert agent.history[-1] == {"role": "assistant", "content": "Hello world."}
    assert not any(m.get("content") == CONTINUE_PROMPT for m in agent.history)


def test_the_main_agent_says_when_reasoning_used_up_the_cap(tmp_path):
    agent, b, out = fake(tmp_path, {"go": [{"text": "", "finish": "length"}]})
    r = agent.run_turn("go")
    assert r.status == "cut" and r.reason == CUT_IN_REASONING
    assert f"Stopped: {CUT_IN_REASONING} (raise --max-tokens or lower --effort)." in out.getvalue()


def test_agent_tool_max_tokens_says_it_includes_reasoning():
    desc = next(p.description for p in agent_mod.AGENT_TOOL.params if p.name == "max_tokens")
    assert "includes reasoning; leave unset unless you need a cap" in desc
    assert "file:line" in agent_mod.AGENT_TOOL.description


# ---------------------------------------------------------------- real verification failures stay hard

def test_a_forged_sub_agent_reply_still_ends_the_turn_but_keeps_finished_reports(tmp_path):
    script = {"go": [agents("task 1", "task 2"), {"text": "never"}],
              "task 1": [{"text": "report one"}],
              "task 2": [{"hold": 0.3, "text": "x", "fail": VerificationError("response failed AEAD authentication")}]}
    agent, b, out = fake(tmp_path, script)
    r = agent.run_turn("go")
    assert r.status == "verification_failed"
    got = results(agent)
    assert got["a0"] == "report one"  # verified before the stop, so it is kept
    assert got["a1"].startswith("[error] not run") or got["a1"].startswith("[error]")
    assert "couldn't confirm" in out.getvalue() and "AEAD" in out.getvalue()
    assert len(requests_of(b, "go")) == 1


# ---------------------------------------------------------------- the Tinfoil backend on the wire

def seq(*handlers):
    calls = []

    def handler(request):
        h = handlers[min(len(calls), len(handlers) - 1)]
        calls.append(request)
        return h(request)
    handler.calls = calls
    return handler


def ok_reply(server):
    return Enclave(server, sse(chunk({"content": "hi"}), chunk(finish="stop")))


def unsealed(server, status):
    e = Enclave(server, [b"x"], status=status, nonce_header=False, content_type="text/html")
    e.tamper = lambda sealed: b"<html>503 Service Unavailable</html>"
    return e


def send(b):
    return [(ev.kind, ev.text) for ev in b.chat_stream([{"role": "user", "content": "hi"}])]


def test_a_503_without_a_nonce_is_retried_and_worded_as_a_busy_front_end(monkeypatch, quick_retries):
    server = ehbp.ServerForTests()
    h = seq(unsealed(server, 503), unsealed(server, 503), ok_reply(server))
    b = make_backend(h, monkeypatch, server=server)
    shown = []
    b.on_status = lambda phase, detail, count: shown.append(detail)
    assert send(b) == [("content", "hi")]
    assert len(h.calls) == 3 and quick_retries == [1.0, 2.0]
    assert "the enclave's front end answered HTTP 503 (busy); retrying in 1s (attempt 2 of 6)" in shown
    assert b.session_active and b.last_verification().signature_ok


@pytest.mark.parametrize("status", [502, 503, 504])
def test_a_front_end_that_stays_busy_ends_as_a_transport_error(monkeypatch, quick_retries, status):
    server = ehbp.ServerForTests()
    h = seq(unsealed(server, status))
    b = make_backend(h, monkeypatch, server=server)
    with pytest.raises(TransportError) as e:
        send(b)
    assert not isinstance(e.value, VerificationError)
    assert f"the enclave's front end answered HTTP {status} (" in str(e.value) and "EHBP" not in str(e.value)
    assert str(e.value).endswith("gave up after 6 attempts") and e.value.attempts == 6 == len(h.calls)
    assert b.session_active  # nothing about the enclave is in doubt


def test_retry_after_is_honoured_up_to_60s(monkeypatch, quick_retries):
    server = ehbp.ServerForTests()
    busy = unsealed(server, 503)
    busy.extra_headers = [("retry-after", "90")]
    b = make_backend(seq(busy, ok_reply(server)), monkeypatch, server=server)
    assert send(b) == [("content", "hi")] and quick_retries == [60.0]


def test_an_authenticated_5xx_is_retried(monkeypatch, quick_retries):
    server = ehbp.ServerForTests()
    failing = Enclave(server, [b'{"error": "engine overloaded"}'], status=500, content_type="application/json")
    h = seq(failing, ok_reply(server))
    b = make_backend(h, monkeypatch, server=server)
    assert send(b) == [("content", "hi")] and len(h.calls) == 2


@pytest.mark.parametrize("blip", [httpx.ConnectError("connection refused"), httpx.ReadTimeout("no headers")])
def test_no_answer_before_the_headers_is_retried(monkeypatch, quick_retries, blip):
    server = ehbp.ServerForTests()

    def fail(request):
        raise blip
    h = seq(fail, ok_reply(server))
    b = make_backend(h, monkeypatch, server=server)
    assert send(b) == [("content", "hi")] and len(h.calls) == 2


def test_a_drop_after_part_of_the_reply_is_handed_out_is_left_to_the_caller(monkeypatch, quick_retries):
    server = ehbp.ServerForTests()
    reply = sse(chunk({"content": "a" * 50}), chunk({"content": "b" * 50}), chunk(finish="stop"))
    whole = len(ehbp.ServerForTests.seal_response(b"\0" * 32, b"\0" * 32, reply, b"\0" * 32))
    h = seq(Enclave(server, reply, break_after=whole - 30), ok_reply(server))
    b = make_backend(h, monkeypatch, server=server)
    got = []
    with pytest.raises(ConnectionDropped):
        for ev in b.chat_stream([{"role": "user", "content": "hi"}]):
            got.append(ev.text)
    assert got and len(h.calls) == 1  # not resent behind the caller's back: it already has part of the reply
    # nothing of it is used, and the session is taken out of use: the next request attests again first
    assert not b.session_active and b.last_verification() is None


def flip(sealed):
    bad = bytearray(sealed)
    bad[-5] ^= 0x40
    return bytes(bad)


@pytest.mark.parametrize("status", [200, 503])
def test_a_reply_with_ehbp_framing_that_fails_authentication_is_never_retried(monkeypatch, quick_retries, status):
    """A 503 that carries the EHBP nonce came from the enclave: its body must authenticate like any other."""
    server = ehbp.ServerForTests()
    content_type = "text/event-stream" if status == 200 else "application/json"
    h = seq(Enclave(server, sse(chunk({"content": "x"}, finish="stop")), status=status, tamper=flip,
                    content_type=content_type), ok_reply(server))
    b = make_backend(h, monkeypatch, server=server)
    with pytest.raises(VerificationError):
        send(b)
    assert len(h.calls) == 1 and quick_retries == [] and not b.session_active


def test_the_wrong_tls_key_is_never_retried(monkeypatch, quick_retries):
    from test_tinfoil_backend import make_cert
    server = ehbp.ServerForTests()
    h = seq(Enclave(server, sse(chunk({"content": "x"}, finish="stop")), cert=make_cert()), ok_reply(server))
    b = make_backend(h, monkeypatch, server=server)
    with pytest.raises(VerificationError, match="other than the attested one"):
        send(b)
    assert len(h.calls) == 1 and not b.session_active


def test_a_429_is_reported_to_the_threads_retry_hook(monkeypatch, quick_retries):
    server = ehbp.ServerForTests()
    limited = Enclave(server, [b"{}"], status=429, nonce_header=False, content_type="application/json")
    b = make_backend(seq(limited, ok_reply(server)), monkeypatch, server=server)
    seen = []
    b.bind_thread_retry(lambda e, delay, attempt: seen.append((type(e).__name__, getattr(e, "kind", ""), attempt)))
    assert send(b) == [("content", "hi")]
    assert seen == [("ProviderRefusal", RATE_LIMIT, 1)]


def test_finish_reason_is_kept_per_thread(monkeypatch):
    server = ehbp.ServerForTests()
    b = make_backend(Enclave(server, sse(chunk({"content": "x"}), chunk(finish="length"))), monkeypatch)
    send(b)
    assert b.last_finish_reason == "length"
    other = {}
    t = threading.Thread(target=lambda: other.setdefault("f", b.last_finish_reason))
    t.start()
    t.join()
    assert other["f"] is None


# ---------------------------------------------------------------- #2: the session's time limit

class Gated(httpx.SyncByteStream):
    """Delivers the first n bytes, says so, then waits for the gate before the rest."""

    def __init__(self, data, n, started, gate):
        self.data, self.n, self.started, self.gate = data, n, started, gate

    def __iter__(self):
        yield self.data[:self.n]
        self.started.set()
        assert self.gate.wait(10)
        yield self.data[self.n:]


def ttl_backend(monkeypatch, server, enclave, *, gate=None, started=None, reattest_every_request=False):
    """A backend with a hand-moved clock, whose pinned clients are kept (to see which one carried each request
    and when it was closed). With a gate, the first request's reply stops half way until the gate opens."""
    now = [1_000.0]
    attests = []

    def verify(doc, nonce, host, spec, svc):
        attests.append(now[0])
        return verified(server)
    monkeypatch.setattr(tfa, "verify_document", verify)

    def attest_handler(request):
        if request.url.path == "/.well-known/tinfoil-proxy":
            return httpx.Response(404)
        return httpx.Response(200, json={"format": "v3"})

    clients, carried = [], []

    def factory(host, fp):
        index = len(clients)

        def handler(request):
            r = enclave(request)
            carried.append(index)
            if gate is not None and len(carried) == 1:
                return httpx.Response(r.status_code, headers=r.headers, extensions=r.extensions,
                                      stream=Gated(r.read(), 60, started, gate))
            return r
        client = httpx.Client(transport=httpx.MockTransport(handler))
        clients.append(client)
        return client, FakePin()

    b = tb.TinfoilBackend(KEY, http=httpx.Client(transport=httpx.MockTransport(attest_handler)),
                          services=lambda h: None, client_factory=factory, clock=lambda: now[0],
                          reattest_every_request=reattest_every_request)
    b.attest("glm-5-3")
    return b, now, attests, clients, carried


def test_the_ttl_reattestation_swaps_the_session_without_cutting_a_siblings_reply(monkeypatch):
    server = ehbp.ServerForTests()
    enclave = Enclave(server, sse(chunk({"content": "a long "}), chunk({"content": "reply"}), chunk(finish="stop")))
    gate, started = threading.Event(), threading.Event()
    b, now, attests, clients, carried = ttl_backend(monkeypatch, server, enclave, gate=gate, started=started)
    sibling = {}

    def in_flight():
        try:
            sibling["text"] = "".join(ev.text for ev in b.chat_stream([{"role": "user", "content": "one"}]))
            sibling["verified"] = b.last_verification().signature_ok
        except Exception as e:  # noqa: BLE001 - checked below
            sibling["error"] = e

    t = threading.Thread(target=in_flight)
    t.start()
    assert started.wait(10)
    now[0] += tfa.SESSION_TTL_SECONDS + 1  # the session's time is up while that reply is still arriving
    assert send(b) == [("content", "a long "), ("content", "reply")]
    assert len(attests) == 2  # the new request attested first, with a fresh nonce
    assert carried == [0, 1]  # and went out on the new session's client, never on the expired one
    assert not clients[0].is_closed  # the sibling's reply is still arriving on the old one
    gate.set()
    t.join(10)
    assert "error" not in sibling, sibling.get("error")
    assert sibling == {"text": "a long reply", "verified": True}
    assert clients[0].is_closed and not clients[1].is_closed  # closed once its last reply ended


def test_an_expired_idle_session_is_closed_when_it_is_replaced(monkeypatch):
    server = ehbp.ServerForTests()
    b, now, attests, clients, carried = ttl_backend(monkeypatch, server, ok_reply(server))
    assert send(b) == [("content", "hi")]
    now[0] += tfa.SESSION_TTL_SECONDS
    assert send(b) == [("content", "hi")]
    assert len(attests) == 2 and carried == [0, 1] and clients[0].is_closed


def test_reattest_every_request_still_attests_before_each_one(monkeypatch):
    server = ehbp.ServerForTests()
    b, now, attests, clients, carried = ttl_backend(monkeypatch, server, ok_reply(server),
                                                    reattest_every_request=True)
    send(b)
    send(b)
    assert len(attests) == 3 and carried == [1, 2] and clients[0].is_closed and clients[1].is_closed


def test_dropping_the_session_closes_its_client_at_once(monkeypatch):
    server = ehbp.ServerForTests()
    b, now, attests, clients, carried = ttl_backend(monkeypatch, server, ok_reply(server))
    b.drop_session()
    assert clients[0].is_closed and not b.session_active

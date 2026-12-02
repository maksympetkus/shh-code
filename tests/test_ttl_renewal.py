"""The re-attestation a request waits for when its session's 30 minutes are up (or after the session was taken
out of use): the whole chain runs again with a fresh nonce, every request (a sibling thread's too) waits for it
and goes out only on the new session, a failure is a hard stop with nothing sent, nothing but GitHub's release
lists comes from a cache, and the outcome is shown under the reason line. Offline: a mocked enclave, a scripted
verify_document that records when it starts and ends, and a fake clock."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import httpx
import pytest

from shh_code import ehbp
from shh_code.agent import Agent
from shh_code.attestation import ghcache, netretry, tinfoil as tfa
from shh_code.backends import tinfoil as tb
from shh_code.backends.base import AttestationReport, Check, Renewal, VerificationError
from test_agent_loop import FakeBackend, make_agent
from test_tinfoil_backend import KEY, Enclave, chunk, sse, verified

CHECKS = [Check("format", True, "v3"), Check("CPU attestation", True, "AMD Turin"),
          Check("NVIDIA GPU attestation (NRAS)", True, "8 GPUs")]


class Rig:
    """One backend over a mocked enclave. `events` records, in order, each verification's start and end and
    each chat request as it reaches the enclave (with the session's client number); `nonces` every nonce."""

    def __init__(self, monkeypatch) -> None:
        monkeypatch.setattr(netretry, "sleep", lambda s: None)
        self.server = ehbp.ServerForTests()
        self.events: list[str] = []
        self.nonces: list[bytes] = []
        self.docs = 0
        self.lock = threading.Lock()
        self.verifying = threading.Event()  # set while a verification is under way
        self.release = threading.Event()  # a verification waits for this before it ends
        self.release.set()
        self.fail_next: tfa.AttestationFailed | None = None
        self.hits_per_attest = 0
        self.clients = 0
        self.now = [1000.0]
        monkeypatch.setattr(tfa, "verify_document", self.verify)

        def attest_handler(request):
            if request.url.path == "/.well-known/tinfoil-proxy":
                return httpx.Response(404)
            with self.lock:
                self.docs += 1
            return httpx.Response(200, json={"format": "v3"})

        http = httpx.Client(transport=httpx.MockTransport(attest_handler))
        self.b = tb.TinfoilBackend(KEY, http=http, services=lambda h: None, client_factory=self.factory,
                                   clock=lambda: self.now[0])
        self.notes: list[str] = []
        self.renewals: list[Renewal] = []
        self.b.on_note = self.notes.append
        self.b.on_renewed = self.renewals.append
        self.b.attest("glm-5-3")

    def verify(self, doc, nonce, host, spec, svc):
        with self.lock:
            self.events.append("verify-start")
            self.nonces.append(nonce)
        self.verifying.set()
        try:
            assert self.release.wait(5)
            for _ in range(self.hits_per_attest):  # GitHub release lists answered by the 10-minute cache
                ghcache._local.hits = ghcache.hits() + 1
            if self.fail_next is not None:
                e, self.fail_next = self.fail_next, None
                with self.lock:
                    self.events.append("verify-failed")
                raise e
            v = verified(self.server)
            v.checks = list(CHECKS)
            with self.lock:
                self.events.append("verify-end")
            return v
        finally:
            self.verifying.clear()

    def factory(self, host, fp):
        with self.lock:
            self.clients += 1
            n = self.clients
        reply = Enclave(self.server, sse(chunk({"content": "hi"}), chunk(finish="stop")))

        def handler(request):
            with self.lock:
                self.events.append(f"send@{n}")
            return reply(request)
        return httpx.Client(transport=httpx.MockTransport(handler)), SimpleNamespace(
            pinned_handshakes=1, connections_opened=1)

    def send(self) -> str:
        return "".join(ev.text for ev in self.b.chat_stream([{"role": "user", "content": "hi"}]))

    def expire(self) -> None:
        self.now[0] += tfa.SESSION_TTL_SECONDS


@pytest.fixture
def rig(monkeypatch):
    r = Rig(monkeypatch)
    yield r
    r.b.close()


def test_the_request_goes_out_only_after_the_whole_renewal(rig):
    assert rig.send() == "hi"
    rig.expire()
    assert rig.send() == "hi"
    # the first session's client took the first request; the renewal ended before the second, on a new client
    assert rig.events == ["verify-start", "verify-end", "send@1", "verify-start", "verify-end", "send@2"]
    assert rig.notes == ["re-attesting glm-5-3 because its attestation is 30 minutes old"]


def test_a_sibling_request_waits_for_the_renewal_and_uses_the_new_session(rig):
    """While one thread's renewal is still verifying, a second thread's request neither goes out on the old
    session nor on the new one before its verification has ended."""
    assert rig.send() == "hi"
    rig.expire()
    rig.release.clear()
    results: list[str] = []
    first = threading.Thread(target=lambda: results.append(rig.send()))
    first.start()
    assert rig.verifying.wait(5)  # the renewal is under way, its verification not finished
    second = threading.Thread(target=lambda: results.append(rig.send()))
    second.start()
    time.sleep(0.2)
    assert rig.events == ["verify-start", "verify-end", "send@1", "verify-start"]  # nothing was sent meanwhile
    rig.release.set()
    first.join(5)
    second.join(5)
    assert results == ["hi", "hi"]
    assert rig.events == ["verify-start", "verify-end", "send@1", "verify-start", "verify-end", "send@2", "send@2"]
    assert len(rig.renewals) == 1  # one renewal, not one per waiting request


def test_the_outcome_is_told_with_checks_time_and_reason(rig):
    rig.send()
    rig.expire()
    rig.send()
    (r,) = rig.renewals
    assert r.ok and r.model == "glm-5-3" and r.reason == tb.AFTER_TTL
    assert [c.name for c in r.report.checks] == [c.name for c in CHECKS]
    assert r.seconds >= 0 and r.report.seconds is not None and r.report.reused == []


def test_a_renewal_after_a_failure_is_told_too(rig):
    rig.send()
    rig.b.drop_session()
    rig.send()
    assert rig.notes == ["re-attesting glm-5-3 after a failure"]
    assert [r.reason for r in rig.renewals] == [tb.AFTER_FAILURE] and rig.renewals[0].ok


def test_a_failed_renewal_is_a_hard_stop_with_nothing_sent(rig):
    rig.send()
    rig.expire()
    checks = [Check("format", True, "v3"), Check("NVIDIA GPU attestation (NRAS)", False, "NRAS said no")]
    rig.fail_next = tfa.AttestationFailed("attestation check 'NVIDIA GPU attestation (NRAS)' failed for h: "
                                          "NRAS said no", checks)
    with pytest.raises(VerificationError, match="NRAS said no") as e:
        rig.send()
    assert e.value.shown is True and e.value.checks == checks
    assert rig.events == ["verify-start", "verify-end", "send@1", "verify-start", "verify-failed"]  # never sent
    assert not rig.b.session_active
    (r,) = rig.renewals
    assert not r.ok and r.checks == checks and "NRAS said no" in r.error
    # the next request attests from scratch (and says why); nothing of the failed attempt is kept
    assert rig.send() == "hi" and rig.events[-3:] == ["verify-start", "verify-end", "send@2"]
    assert rig.notes[-1] == "re-attesting glm-5-3 after a failure"


def test_no_verdict_is_reused(rig):
    """Each renewal fetches a new attestation document with a new nonce and runs the whole verification; only
    GitHub's release lists may come from their cache, and the report says so."""
    rig.send()
    rig.hits_per_attest = 2
    for _ in range(2):
        rig.expire()
        rig.send()
    assert rig.events.count("verify-start") == 3 and rig.docs == 3
    assert len(set(rig.nonces)) == 3 and all(len(n) == 32 for n in rig.nonces)
    assert [r.report.reused for r in rig.renewals] == [["2 GitHub release lists from the 10-minute cache"]] * 2


def test_the_context_length_is_never_probed_over_an_expired_session(rig, monkeypatch):
    probes: list[int] = []
    monkeypatch.setattr(rig.b, "_probe_models", lambda s: probes.append(1))
    rig.expire()
    assert rig.b.attested_context_length("glm-5-3") is None and probes == []


# --- what is shown ---------------------------------------------------------------------------------------------

class Rec:
    utf8 = True

    def __init__(self) -> None:
        self.lines: list[tuple] = []

    def check(self, ok, text, tone=None):
        self.lines.append(("check", ok, str(text)))

    def error(self, text, *, wrap=False):
        self.lines.append(("error", str(text)))


def show(r: Renewal, *, verbose=False) -> list[tuple]:
    rec = Rec()
    Agent.show_renewal(SimpleNamespace(ui=rec, verbose=verbose), r)
    return rec.lines


def report(reused=()) -> AttestationReport:
    return AttestationReport("tinfoil", "glm-5-3", "Tinfoil", "", list(CHECKS), seconds=1.83, reused=list(reused))


def test_the_renewal_line():
    assert show(Renewal("glm-5-3", tb.AFTER_TTL, 1.83, report=report())) == [
        ("check", True, "glm-5-3 re-attested: 3/3 checks · 1.8s")]


def test_the_renewal_line_says_what_was_reused():
    lines = show(Renewal("glm-5-3", tb.AFTER_TTL, 0.4, report=report(["2 GitHub release lists from the "
                                                                        "10-minute cache"])))
    assert lines == [("check", True, "glm-5-3 re-attested: 3/3 checks · 0.4s · reused 2 GitHub release lists "
                                     "from the 10-minute cache")]


def test_verbose_lists_every_check():
    lines = show(Renewal("glm-5-3", tb.AFTER_TTL, 1.83, report=report()), verbose=True)
    assert lines[1:] == [("check", True, "format: v3"), ("check", True, "CPU attestation: AMD Turin"),
                         ("check", True, "NVIDIA GPU attestation (NRAS): 8 GPUs")]


def test_a_failure_lists_every_check_as_at_startup():
    checks = [Check("format", True, "v3"), Check("NVIDIA GPU attestation (NRAS)", False, "NRAS said no")]
    lines = show(Renewal("glm-5-3", tb.AFTER_TTL, 2.0, error="attestation check 'NVIDIA GPU attestation (NRAS)' "
                                                              "failed for h: NRAS said no.", checks=checks))
    assert lines == [
        ("check", False, "glm-5-3 re-attestation failed: 1/2 checks passed · 2.0s"),
        ("check", True, "format: v3"),
        ("check", False, "NVIDIA GPU attestation (NRAS): NRAS said no"),
        ("error", "ATTESTATION FAILED: attestation check 'NVIDIA GPU attestation (NRAS)' failed for h: NRAS said "
                  "no. Nothing was sent to that enclave, and this turn was stopped."),
    ]


class RenewingBackend(FakeBackend):
    """Its first request finds the session expired: the renewal passes (ok=True) or fails before anything is
    sent."""

    def __init__(self, replies, *, ok: bool) -> None:
        super().__init__(replies)
        self.ok = ok

    def chat_stream(self, messages, **kw):
        if not self.ok:
            e = VerificationError("attestation check 'CPU attestation' failed for h: bad signature")
            e.shown = self._notify_renewed(Renewal("fake-model", tb.AFTER_TTL, 1.0, error=str(e),
                                                   checks=[Check("CPU attestation", False, "bad signature")]))
            raise e
        self._notify_renewed(Renewal("fake-model", tb.AFTER_TTL, 1.0, report=report()))
        yield from super().chat_stream(messages, **kw)


def test_the_agent_shows_a_passing_renewal(tmp_path):
    agent, _, out, err = make_agent(tmp_path, [], backend=RenewingBackend(["Hello."], ok=True))
    assert agent.run_turn("hi").status == "done"
    assert "✓ fake-model re-attested: 3/3 checks · 1.0s" in out.getvalue() + err.getvalue()


def test_the_agent_stops_on_a_failed_renewal_and_says_it_once(tmp_path):
    agent, backend, out, err = make_agent(tmp_path, [], backend=RenewingBackend([], ok=False))
    assert agent.run_turn("hi").status == "verification_failed"
    text = out.getvalue() + err.getvalue()
    assert "✗ fake-model re-attestation failed: 0/1 checks passed" in text
    assert "✗ CPU attestation: bad signature" in text
    assert text.count("ATTESTATION FAILED") == 1
    assert "couldn't confirm that reply" not in text  # no reply existed: nothing was sent
    assert backend.requests == []

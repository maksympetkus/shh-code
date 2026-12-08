"""Release lines accepted from principles, not a pin table (2026-11-19). A model's release line is accepted when
its release passes every check (Sigstore, the config policy, the floors, withdrawn handling, and GPU counts that
agree between the evidence, the signed vm_shape and the measured config); the first time this install sees a line
with no built-in or local floor, the user is asked, and a yes is remembered through the line's floor.

A host that fails only the config policy, GPU consistency or the new-line question is skipped and the next one is
tried, which has to pass every check in full; every other failure stays a hard stop. Found live on 2026-11-19:
deepseek-v4-1-flash had one host on +b200 and three on +b300 / +b300-throughput."""
from __future__ import annotations

import io
import time

import httpx
import pytest

from shh_code.attestation import builtin_floors, releasefloor, tinfoil as tfa
from shh_code.backends import tinfoil as tb
from shh_code.backends.base import BackendError, Check, VerificationError
from shh_code.permissions import Permissions
from test_release_lines import REAL, REAL_SPEC, REPO, deepseek, line_svc
from test_tinfoil_attestation import edit_statement

MODEL = "deepseek-v4-1-flash"
B200 = "deepseek-v4-1-flash-inf9.tinfoil.containers.tinfoil.dev"
B300 = ["deepseek-v4-1-flash-inf3.tinfoil.containers.tinfoil.dev",
        "deepseek-v4-1-flash-inf4.tinfoil.containers.tinfoil.dev",
        "deepseek-v4-1-flash-inf5.tinfoil.containers.tinfoil.dev"]
NEW_REASON = f"runs v0.0.10+b300, on +b300, {tfa.NEW_LINE_UNACCEPTED}"
QUESTION = ("Tinfoil has a new build line +b300 for deepseek-v4-1-flash (v0.0.10+b300, 8 GPUs). It's signed by "
            "Tinfoil's release workflow and its config passes shh's privacy checks, but this install hasn't seen it "
            "before. Accept this build line?")


@pytest.fixture(autouse=True)
def _b300_is_new(monkeypatch):
    """The shipped table as it stood before b300 went live: deepseek's +b200 (and the plain line) only."""
    monkeypatch.setattr(builtin_floors, "FLOORS", {
        REPO: {"b200": "v0.0.0+b200", "": "v0.0.0"}, tfa.PLATFORM_REPO: {"": "platform-v0.0.0"}})


def asking(answer: bool):
    asked: list[tfa.NewLine] = []
    return asked, lambda nl: asked.append(nl) or answer


# --- the verifier ---------------------------------------------------------------------------------------------

def test_a_new_line_is_asked_about_once_and_a_yes_is_remembered():
    doc, nonce = deepseek("v0.0.10+b300")
    svc = line_svc(doc, REAL)
    asked, svc.new_line = asking(True)
    v = tfa.verify_document(doc, nonce, "h.example", REAL_SPEC, svc)
    assert [nl.question for nl in asked] == [QUESTION] and v.new_line == "+b300"
    assert any(c.name == "new release line" and c.ok for c in v.checks)
    assert releasefloor.floor(REPO, "b300") == "v0.0.10+b300"  # the yes, remembered through the line's floor
    # a later session: the line is accepted now, and nobody is asked
    doc, nonce = deepseek("v0.0.10+b300")
    svc = line_svc(doc, REAL)
    asked, svc.new_line = asking(False)
    v = tfa.verify_document(doc, nonce, "h.example", REAL_SPEC, svc)
    assert asked == [] and not v.new_line


@pytest.mark.parametrize("answer", [False, None])
def test_a_no_or_nobody_to_ask_refuses_the_host_and_remembers_nothing(answer):
    doc, nonce = deepseek("v0.0.10+b300")
    svc = line_svc(doc, REAL)
    if answer is not None:
        asked, svc.new_line = asking(answer)
    with pytest.raises(tfa.NewLineRefused) as e:
        tfa.verify_document(doc, nonce, "h.example", REAL_SPEC, svc)
    assert e.value.reason == NEW_REASON and e.value.line.line == "b300"
    assert [c.name for c in e.value.checks if not c.ok] == ["new release line"]
    assert releasefloor.floor(REPO, "b300") is None


def test_a_line_with_a_built_in_floor_is_not_asked_about():
    doc, nonce = deepseek("v0.0.10+b200")
    svc = line_svc(doc, REAL)
    asked, svc.new_line = asking(False)
    tfa.verify_document(doc, nonce, "h.example", REAL_SPEC, svc)
    assert asked == []


def test_gpu_counts_that_disagree_on_a_new_line_are_refused_before_anyone_is_asked():
    doc, nonce = deepseek("v0.0.10+b300")  # 8 GPU evidence items, config 8; the signed vm_shape now says 4
    edit_statement(doc, "code", lambda p: p.setdefault("vm_shape", {}).update(gpus=4))
    svc = line_svc(doc, REAL)
    asked, svc.new_line = asking(True)
    with pytest.raises(tfa.HostNotAccepted) as e:
        tfa.verify_document(doc, nonce, "h.example", REAL_SPEC, svc)
    assert not isinstance(e.value, tfa.NewLineRefused) and asked == []
    assert "GPU counts that disagree (8 in the evidence, 4 in the signed vm_shape, 8 in the config)" in e.value.reason
    assert releasefloor.floor(REPO, "b300") is None


def test_a_config_policy_failure_on_a_new_line_is_refused_and_skippable(monkeypatch):
    # live on 2026-11-19 the +b300 configs set FLASHINFER_AUTOTUNE_TIMER=cuda_event, which the policy has not
    # reviewed: such a host is refused (another may serve), and nobody is asked about its line
    import shh_code.attestation.configpolicy as cp

    def unreviewed(*a, **kw):
        raise ValueError("this enclave's configuration uses settings this version of shh-code doesn't know yet")
    monkeypatch.setattr(cp, "check_deployment", unreviewed)
    doc, nonce = deepseek("v0.0.10+b300")
    svc = line_svc(doc, REAL)
    asked, svc.new_line = asking(True)
    with pytest.raises(tfa.HostNotAccepted) as e:
        tfa.verify_document(doc, nonce, "h.example", REAL_SPEC, svc)
    assert "whose configuration doesn't pass shh's config policy" in e.value.reason and asked == []
    assert [c.name for c in e.value.checks if not c.ok] == ["enclave config policy"]
    assert releasefloor.floor(REPO, "b300") is None


def test_a_rollback_within_an_accepted_new_line_is_a_hard_stop():
    releasefloor.record(REPO, "v0.0.10+b300")  # accepted earlier, at the user's yes
    doc, nonce = deepseek("v0.0.9+b300")
    svc = line_svc(doc, REAL)
    asked, svc.new_line = asking(True)
    with pytest.raises(tfa.AttestationFailed) as e:
        tfa.verify_document(doc, nonce, "h.example", REAL_SPEC, svc)
    assert not isinstance(e.value, tfa.HostNotAccepted) and asked == []
    assert "v0.0.10+b300" in str(e.value)
    assert releasefloor.floor(REPO, "b300") == "v0.0.10+b300"


@pytest.mark.parametrize("tag", ["v0.0.11-rc1+b300", "v0.0.11+b300+x"])
def test_a_prerelease_or_malformed_line_is_a_hard_stop(tag):
    doc, nonce = deepseek(tag)
    svc = line_svc(doc, REAL)
    asked, svc.new_line = asking(True)
    with pytest.raises(tfa.AttestationFailed) as e:
        tfa.verify_document(doc, nonce, "h.example", REAL_SPEC, svc)
    assert not isinstance(e.value, tfa.HostNotAccepted) and asked == []


def test_a_measurement_mismatch_on_a_new_line_is_still_a_hard_stop():
    doc, nonce = deepseek("v0.0.10+b300")
    edit_statement(doc, "code", lambda p: p["tdx_measurement"].__setitem__("rtmr1", "00" * 48))
    with pytest.raises(tfa.AttestationFailed) as e:
        tfa.verify_document(doc, nonce, "h.example", REAL_SPEC, line_svc(doc, REAL))
    assert not isinstance(e.value, tfa.HostNotAccepted)
    assert "RTMR1/RTMR2 differ" in str(e.value)


def test_a_signature_failure_on_a_new_line_is_still_a_hard_stop():
    doc, nonce = deepseek("v0.0.10+b300")
    svc = line_svc(doc, REAL)

    def bad_dsse(*a, **kw):
        raise tfa.provenance.ProvenanceError("signature does not verify")
    svc.dsse = bad_dsse
    with pytest.raises(tfa.AttestationFailed) as e:
        tfa.verify_document(doc, nonce, "h.example", REAL_SPEC, svc)
    assert not isinstance(e.value, tfa.HostNotAccepted)


# --- the host loop ------------------------------------------------------------------------------------------

def fake_verify(bad: set[str] | None = None, config: set[str] | None = None):
    """verify_document stand-in: B300 hosts run the new +b300 line and ask about it as the real one does; hosts
    in `bad` fail a measurement, hosts in `config` fail only the config policy."""
    tried: list[str] = []

    def verify(doc, nonce, host, spec, svc):
        tried.append(host)
        if bad and host in bad:
            raise tfa.AttestationFailed(f"attestation check 'measurements' failed for {host}: RTMR1/RTMR2 differ",
                                        [Check("measurements", False, "RTMR1/RTMR2 differ")])
        tag = "v0.0.10+b300" if host in B300 else "v0.0.10+b200"
        if config and host in config:
            raise tfa.HostNotAccepted(f"attestation of {host} failed", [Check("enclave config policy", False, "x")],
                                      host, tag, f"runs {tag}, whose configuration doesn't pass shh's config policy")
        if host in B300 and not tfa.line_accepted(spec.repo, "b300"):
            nl = tfa.NewLine(spec.model, spec.repo, "b300", tag, 8)
            if svc.new_line is None or not svc.new_line(nl):
                raise tfa.NewLineRefused(f"attestation of {host} failed", [Check("new release line", False, "x")],
                                         host, tag, NEW_REASON, nl)
        releasefloor.record(spec.repo, tag)
        return tfa.Verified(host, spec.repo, tag, "TDX", "detail", 4, "ab" * 32, "11" * 32, [Check("x", True, "ok")])
    verify.tried = tried
    return verify


def backend(monkeypatch, hosts, verify, permissions=None):
    from shh_code.cli import _ask_withdrawn_with

    monkeypatch.setattr(tfa, "verify_document", verify)
    monkeypatch.setattr(tb.TinfoilBackend, "candidate_hosts", lambda self, m: list(hosts))
    monkeypatch.setattr(tb, "knock", lambda http, hs, timeout=tb.PROBE_TIMEOUT: [None] * len(hs))
    http = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"format": "v3"})))
    factory = lambda host, fp: (httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))),  # noqa: E731
                                object())
    b = tb.TinfoilBackend("tf-test-key-not-real-000", http=http, client_factory=factory,
                          services=lambda h: tfa.Services(http=h, now=time.time))
    _ask_withdrawn_with(b, permissions or Permissions(interactive=False, auto_yes=True))
    notes: list[str] = []
    b.on_note = notes.append
    return b, notes


def test_without_a_terminal_a_new_line_host_is_skipped_for_one_on_an_accepted_line(monkeypatch):
    verify = fake_verify()
    b, notes = backend(monkeypatch, [*B300, B200], verify)
    report = b.attest(MODEL)
    assert report.ok and report.audit["enclave_host"] == B200 and verify.tried == [*B300, B200]
    assert notes == [f"skipped {h}: {NEW_REASON}" for h in B300]
    assert f"skipped hosts: {B300[0]} ({NEW_REASON})" in report.summary
    assert releasefloor.floor(REPO, "b300") is None
    # a re-attest (expiry, reattest-every-request, /model, a sub-agent's clone) tries the b200 host first now
    verify.tried.clear()
    notes.clear()
    b.attest(MODEL)
    assert verify.tried == [B200] and notes == []
    b.clone().attest(MODEL)
    assert verify.tried == [B200, B200]


def test_without_a_terminal_and_only_new_line_hosts_the_error_says_how_to_accept(monkeypatch):
    b, notes = backend(monkeypatch, B300, fake_verify())
    with pytest.raises(VerificationError) as e:
        b.attest(MODEL)
    msg = str(e.value)
    assert msg.startswith(f"no enclave host for {MODEL} passed attestation (")
    assert all(f"{h}: {NEW_REASON}" in msg for h in B300)
    assert msg.endswith("Run shh once interactively to accept it, and answer yes when it asks.")
    assert not isinstance(e.value, BackendError) and not b.session_active


def test_the_yes_flag_does_not_answer_the_question_and_a_no_holds_for_the_run(monkeypatch):
    prompts: list[str] = []
    shown = io.StringIO()
    perms = Permissions(interactive=True, auto_yes=True, input_fn=lambda q: prompts.append(q) or "n", out=shown)
    b, notes = backend(monkeypatch, [*B300, B200], fake_verify(), perms)
    assert b.attest(MODEL).audit["enclave_host"] == B200
    assert len(prompts) == 1 and prompts[0].rstrip().endswith("Accept this build line? [y]es / [n]o:")
    assert "Tinfoil has a new build line +b300 for deepseek-v4-1-flash" in shown.getvalue() + prompts[0]
    assert releasefloor.floor(REPO, "b300") is None


def test_a_yes_at_the_terminal_is_asked_once_and_remembered_for_later_sessions(monkeypatch):
    prompts: list[str] = []
    perms = Permissions(interactive=True, input_fn=lambda q: prompts.append(q) or "y", out=io.StringIO())
    b, notes = backend(monkeypatch, [B300[0]], fake_verify(), perms)
    assert b.attest(MODEL).audit["enclave_host"] == B300[0] and len(prompts) == 1
    assert releasefloor.floor(REPO, "b300") == "v0.0.10+b300"
    later, _ = backend(monkeypatch, [B300[0]], fake_verify(), Permissions(interactive=False))
    assert later.attest(MODEL).audit["enclave_host"] == B300[0]  # accepted: nobody is asked, even without a tty


def test_a_config_policy_failure_falls_back_to_the_next_host(monkeypatch):
    releasefloor.record(REPO, "v0.0.10+b300")
    verify = fake_verify(config={B300[0]})
    b, notes = backend(monkeypatch, [B300[0], B300[1]], verify)
    assert b.attest(MODEL).audit["enclave_host"] == B300[1]
    assert notes == [f"skipped {B300[0]}: runs v0.0.10+b300, whose configuration doesn't pass shh's config policy"]


def test_a_host_with_a_measurement_mismatch_still_stops_everything(monkeypatch):
    verify = fake_verify(bad={B300[1]})
    b, notes = backend(monkeypatch, [B300[0], B300[1], B200], verify)
    with pytest.raises(VerificationError, match="RTMR1/RTMR2 differ"):
        b.attest(MODEL)
    assert verify.tried == [B300[0], B300[1]]  # the b200 host after it is never tried
    assert not b.session_active


def test_the_combined_error_also_names_unreachable_hosts(monkeypatch):
    b, notes = backend(monkeypatch, [B300[0], "x-inf1.tinfoil.containers.tinfoil.dev"], fake_verify())

    def handler(request):
        if request.url.host.startswith("x-"):
            raise httpx.ConnectError("refused")
        return httpx.Response(200, json={"format": "v3"})
    b._http = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(VerificationError) as e:
        b.attest(MODEL)
    assert f"{B300[0]}: {NEW_REASON}" in str(e.value)
    assert "x-inf1.tinfoil.containers.tinfoil.dev: unreachable" in str(e.value)


def test_a_clone_and_a_thread_bound_listener_hear_the_skip(monkeypatch):
    b, notes = backend(monkeypatch, [B300[0], B200], fake_verify())
    assert b.clone().attest(MODEL).audit["enclave_host"] == B200 and notes == [f"skipped {B300[0]}: {NEW_REASON}"]
    b, notes = backend(monkeypatch, [B300[0], B200], fake_verify())
    mine: list[str] = []
    b.bind_thread_note(mine.append)
    b.attest(MODEL)
    b.bind_thread_note(None)
    assert mine == [f"skipped {B300[0]}: {NEW_REASON}"] and notes == []


def test_the_silent_pass_neither_asks_nor_notes(monkeypatch):
    prompts: list[str] = []
    perms = Permissions(interactive=True, input_fn=lambda q: prompts.append(q) or "y", out=io.StringIO())
    b, notes = backend(monkeypatch, [B300[0], B200], fake_verify(), perms)
    with b.withdrawn.silent():
        assert b.attest(MODEL).audit["enclave_host"] == B200
    assert prompts == [] and notes == [] and releasefloor.floor(REPO, "b300") is None


# --- the outbound scrub's auto pick -------------------------------------------------------------------------

def test_the_scrub_auto_pick_skips_an_unaccepted_new_line_silently(tmp_path):
    from shh_code.web import outbound
    from test_outbound import AutoSessions, auto_agent

    class NewLineSessions(AutoSessions):
        def __init__(self, backend, policy, new):
            super().__init__(backend)
            self.policy, self.new = policy, new

        def backend_for(self, model, on_new=None, **kw):
            self.calls.append(model)
            if model in self.new and not self.policy.decide_line(
                    tfa.NewLine(model, "tinfoilsh/x", "b300", "v0.0.10+b300", 4)):
                raise VerificationError(f"no enclave host for {model} passed attestation (h: {NEW_REASON}).")
            return self.backend

    agent, _, scrubber, fake, prompts, out = auto_agent(tmp_path)
    policy = tb.WithdrawnPolicy()
    asked: list[str] = []
    policy.line_asker = lambda text: asked.append(text) or True
    agent.backend.withdrawn = policy
    first = outbound.scrub_candidates()[0]
    agent.sessions = NewLineSessions(scrubber, policy, {first})
    agent.run_turn("go")
    assert agent.sessions.calls[:2] == outbound.scrub_candidates()[:2] and asked == []
    assert agent.web_log[0]["scrub"]["model"] == outbound.scrub_candidates()[1]
    assert "skipped" not in out.getvalue() and "build line" not in out.getvalue()


@pytest.mark.parametrize("answer", [False, None])
def test_a_declined_new_line_on_a_withdrawn_release_is_a_hard_stop_not_a_skip(answer):
    # v0.0.5+b300 is no longer listed: declining the line must not turn that into "try the next host"
    doc, nonce = deepseek("v0.0.5+b300")
    svc = line_svc(doc, [r for r in REAL if r["tag_name"] != "v0.0.5+b300"])
    if answer is not None:
        asked, svc.new_line = asking(answer)
    svc.withdrawn = lambda w: pytest.fail("asked about a withdrawn release on a declined line")
    with pytest.raises(tfa.AttestationFailed) as e:
        tfa.verify_document(doc, nonce, "h.example", REAL_SPEC, svc)
    assert not isinstance(e.value, tfa.HostNotAccepted)
    assert [c.name for c in e.value.checks if not c.ok] == ["new release line", "withdrawn release"]
    assert "v0.0.5+b300" in str(e.value) and releasefloor.floor(REPO, "b300") is None


def test_a_platform_floor_that_cannot_be_written_leaves_the_new_line_unaccepted(monkeypatch):
    real = releasefloor.record

    def record(repo, tag, *a, **kw):
        if repo == tfa.PLATFORM_REPO:
            raise OSError("read-only file system")
        return real(repo, tag, *a, **kw)
    monkeypatch.setattr(releasefloor, "record", record)
    doc, nonce = deepseek("v0.0.10+b300")
    svc = line_svc(doc, REAL)
    asked, svc.new_line = asking(True)
    with pytest.raises(tfa.AttestationFailed, match="could not record the release floor"):
        tfa.verify_document(doc, nonce, "h.example", REAL_SPEC, svc)
    assert releasefloor.floor(REPO, "b300") is None  # the yes is not remembered for an attestation that failed

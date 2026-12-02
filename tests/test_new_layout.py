"""A collateral layout this version of shh-code does not know (an unrecognised collateral_format) is skipped like an
unreachable host and never used; when no host is left the attestation fails closed with a plain message. Any other
failure stays a hard stop. The config-registry layout (attestation-collaterals/v3), which these tests once skipped,
is now verified in full (test_config_layout.py).

The fixture v3_snp_glm_new_layout.json is a live attestation captured from glm-5-3-inf19-0 on 2026-12-02 with a
random nonce (v3_snp_glm_new_layout.nonce). It holds public attestation material only."""
from __future__ import annotations

import copy
import time

import httpx
import pytest

from shh_code import agent as ag
from shh_code.attestation import tinfoil as tfa
from shh_code.backends import tinfoil as tb
from shh_code.backends.base import BackendError, Check, VerificationError
from test_tinfoil_attestation import GLM, load, services

MODEL = "glm-5-3"
NEW = ["glm-5-3-inf19-0.tinfoil.containers.tinfoil.dev", "glm-5-3-inf26-0.tinfoil.containers.tinfoil.dev"]
OLD = "glm-5-3-inf22-0.tinfoil.containers.tinfoil.dev"
SKIP_NOTE = "skipped {}: new attestation layout, not supported yet"
FUTURE = "https://tinfoil.sh/predicate/attestation-collaterals/v4"


def exploding_services() -> tfa.Services:
    """Services whose every network-facing helper fails the test: a skipped document must not reach them."""
    def boom(*a, **kw):
        pytest.fail("a check past the layout detection ran")
    svc = tfa.Services(http=None, now=time.time, dsse=boom, latest_release=boom, latest_platform=boom,
                       dcap_verify=boom, nras_verify=boom, trusted_root=boom)
    svc.amd_chain = boom
    svc.amd_crl = boom
    return svc


def future_doc():
    doc, nonce = load("v3_snp_glm_new_layout")
    doc["collateral_format"] = FUTURE
    return doc, nonce


# --- detection ------------------------------------------------------------------------------------------------

def test_only_an_unknown_collateral_format_is_skipped():
    assert tfa.unsupported_layout(future_doc()[0])
    assert not tfa.unsupported_layout(load("v3_snp_glm_new_layout")[0])  # v3: verified in full
    assert not tfa.unsupported_layout(load("v3_snp_glm")[0])  # no collateral_format: the release layout
    v2, _ = load("v3_snp_glm")
    v2["collateral_format"] = "https://tinfoil.sh/predicate/attestation-collaterals/v2"
    assert not tfa.unsupported_layout(v2)


def test_it_is_skipped_right_after_the_format_and_nonce_check():
    doc, nonce = future_doc()
    with pytest.raises(tfa.UnsupportedLayout) as e:
        tfa.verify_document(doc, nonce, "h.example", GLM, exploding_services())
    assert not isinstance(e.value, tfa.HostNotAccepted)
    assert [(c.name, c.ok) for c in e.value.checks] == [("document format and nonce", True),
                                                        ("collateral layout", False)]
    assert e.value.reason == tfa.LAYOUT_SKIP_REASON and tfa.LAYOUT_UNSUPPORTED in str(e.value)


def test_an_unknown_layout_with_a_stale_nonce_is_still_a_hard_stop():
    doc, _ = future_doc()
    with pytest.raises(tfa.AttestationFailed) as e:
        tfa.verify_document(doc, bytes(32), "h.example", GLM, exploding_services())
    assert not isinstance(e.value, tfa.UnsupportedLayout) and "not our fresh nonce" in str(e.value)


@pytest.mark.parametrize("fmt", [None, "https://tinfoil.sh/predicate/attestation-collaterals/v2"])
def test_registry_collateral_under_the_release_layout_marker_is_a_hard_stop(fmt):
    # the new collateral without the v3 marker is read as the release layout, which it is not: no 'code'
    doc, nonce = load("v3_snp_glm_new_layout")
    doc["collateral_format"] = fmt
    with pytest.raises(tfa.AttestationFailed) as e:
        tfa.verify_document(doc, nonce, "h.example", GLM, exploding_services())
    assert not isinstance(e.value, (tfa.UnsupportedLayout, tfa.HostNotAccepted))
    assert "no single 'code' collateral" in str(e.value)


def test_a_document_with_code_and_the_new_extras_takes_the_old_path_unchanged():
    # a release-layout document (no collateral_format) carrying the new layout's extras too: the old path, as if
    # the extras were not there (they are not part of what REPORT_DATA binds). It verifies in full.
    doc, nonce = load("v3_snp_glm")
    new, _ = load("v3_snp_glm_new_layout")
    doc["collateral"] = doc["collateral"] + [copy.deepcopy(c) for c in new["collateral"]
                                             if c["id"] in ("runtime", "tinfoil-config", "runtime-freshness")]
    assert not tfa.unsupported_layout(doc)
    v = tfa.verify_document(doc, nonce, "glm.example", GLM, services(doc))
    assert all(c.ok for c in v.checks) and len(v.checks) == 11 and v.tag == "v0.0.7"


# --- the host loop --------------------------------------------------------------------------------------------

def fake_verify(new: set[str], bad: set[str] | None = None):
    """verify_document stand-in: hosts in `new` are on the new layout, hosts in `bad` fail a measurement, the
    rest pass. Records which hosts were fetched and verified."""
    tried: list[str] = []

    def verify(doc, nonce, host, spec, svc):
        tried.append(host)
        if host in new:
            raise tfa.UnsupportedLayout(f"{host} uses {tfa.LAYOUT_UNSUPPORTED}",
                                        [Check("collateral layout", False, "x")], host)
        if bad and host in bad:
            raise tfa.AttestationFailed(f"attestation check 'measurements' failed for {host}: RTMR1/RTMR2 differ",
                                        [Check("measurements", False, "RTMR1/RTMR2 differ")])
        return tfa.Verified(host, spec.repo, "v0.0.7", "SEV-SNP", "detail", 4, "ab" * 32, "11" * 32,
                            [Check("x", True, "ok")])
    verify.tried = tried
    return verify


class Clock:
    def __init__(self) -> None:
        self.t = 1_000_000.0

    def __call__(self) -> float:
        return self.t


def backend(monkeypatch, hosts, verify, clock=None, handler=None):
    monkeypatch.setattr(tfa, "verify_document", verify)
    monkeypatch.setattr(tfa, "record_floors", lambda v: None)
    monkeypatch.setattr(tb.TinfoilBackend, "candidate_hosts", lambda self, m: list(hosts))
    monkeypatch.setattr(tb, "knock", lambda http, hs: [None] * len(hs))
    http = httpx.Client(transport=httpx.MockTransport(handler or (lambda r: httpx.Response(200, json={}))))
    factory = lambda host, fp: (httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))),  # noqa: E731
                                object())
    b = tb.TinfoilBackend("tf-test-key-not-real-000", http=http, client_factory=factory, clock=clock or time.time,
                          services=lambda h: tfa.Services(http=h, now=time.time))
    notes: list[str] = []
    b.on_note = notes.append
    return b, notes


def test_a_new_layout_host_is_skipped_for_an_old_layout_one(monkeypatch):
    verify = fake_verify(set(NEW))
    b, notes = backend(monkeypatch, [*NEW, OLD], verify)
    report = b.attest(MODEL)
    assert report.ok and report.audit["enclave_host"] == OLD and verify.tried == [*NEW, OLD]
    assert notes == [SKIP_NOTE.format(h) for h in NEW]
    assert "skipped 2 hosts on an attestation layout not supported yet" in report.summary
    assert any(line.startswith("skipped hosts: ") and NEW[0] in line for line in report.summary)
    # remembered for the run: a re-attest, and a clone for a sub-agent, don't fetch them again
    verify.tried.clear()
    notes.clear()
    report = b.attest(MODEL)
    assert verify.tried == [OLD] and notes == []
    assert "skipped 2 hosts on an attestation layout not supported yet" in report.summary
    b.clone().attest(MODEL)
    assert verify.tried == [OLD, OLD]


def test_when_every_host_is_on_the_new_layout_it_fails_closed_plainly(monkeypatch):
    verify = fake_verify(set(NEW))
    b, notes = backend(monkeypatch, NEW, verify)
    with pytest.raises(VerificationError) as e:
        b.attest(MODEL)
    msg = str(e.value)
    assert msg.startswith("every glm-5-3 enclave now uses an attestation layout this version of shh can't verify "
                          "yet (2 skipped); nothing was sent.")
    assert "updating shh-code" in msg and "nothing to fix on your side" in msg
    assert not isinstance(e.value, BackendError) and not b.session_active  # the same exit code as before
    # the next try fetches neither host again, and says the same
    verify.tried.clear()
    with pytest.raises(VerificationError, match=r"\(2 skipped\); nothing was sent"):
        b.attest(MODEL)
    assert verify.tried == []


def test_new_layout_and_unreachable_hosts_are_both_named(monkeypatch):
    def handler(request):
        if request.url.host == OLD:
            raise httpx.ConnectError("refused")
        return httpx.Response(200, json={})
    b, notes = backend(monkeypatch, [NEW[0], OLD], fake_verify({NEW[0]}), handler=handler)
    with pytest.raises(VerificationError) as e:
        b.attest(MODEL)
    msg = str(e.value)
    assert f"{NEW[0]}: {tfa.LAYOUT_SKIP_REASON}" in msg and f"{OLD}: unreachable" in msg
    assert "nothing was sent" in msg and tfa.LAYOUT_UNSUPPORTED in msg


def test_any_other_failure_is_still_a_hard_stop(monkeypatch):
    verify = fake_verify({NEW[0]}, bad={NEW[1]})
    b, notes = backend(monkeypatch, [NEW[0], NEW[1], OLD], verify)
    with pytest.raises(VerificationError, match="RTMR1/RTMR2 differ"):
        b.attest(MODEL)
    assert verify.tried == [NEW[0], NEW[1]] and not b.session_active  # the old-layout host is never tried


@pytest.mark.parametrize("trigger", ["ttl", "dropped"])
def test_a_renewal_whose_host_moved_to_the_new_layout_moves_to_another_host(monkeypatch, trigger):
    # the user's case on 2026-12-02: the session's host switched layout, and the renewal (TTL, or after a reply
    # that failed or broke off) met it first. It now goes on to an old-layout host, attested from scratch
    clock = Clock()
    new: set[str] = set()
    verify = fake_verify(new)
    b, notes = backend(monkeypatch, [NEW[0], OLD], verify, clock=clock)
    assert b.attest(MODEL).audit["enclave_host"] == NEW[0]
    new.add(NEW[0])  # Tinfoil moves the host to the new layout
    sent_to: list[str] = []

    def send_fresh(s, messages, **args):
        sent_to.append(s.verified.host)
        yield from ()
    monkeypatch.setattr(b, "_send_fresh", send_fresh)
    if trigger == "ttl":
        clock.t += tfa.SESSION_TTL_SECONDS + 1
    else:
        b.drop_session()
    verify.tried.clear()
    list(b.chat_stream([{"role": "user", "content": "hi"}]))
    assert verify.tried == [NEW[0], OLD] and sent_to == [OLD]
    assert SKIP_NOTE.format(NEW[0]) in notes


def test_a_renewal_with_no_old_layout_host_left_fails_closed_and_sends_nothing(monkeypatch):
    clock = Clock()
    new: set[str] = set()
    b, notes = backend(monkeypatch, [NEW[0]], fake_verify(new), clock=clock)
    b.attest(MODEL)
    new.add(NEW[0])
    monkeypatch.setattr(b, "_send_fresh", lambda *a, **kw: pytest.fail("sent without a verified host"))
    clock.t += tfa.SESSION_TTL_SECONDS + 1
    with pytest.raises(VerificationError, match="every glm-5-3 enclave now uses an attestation layout"):
        list(b.chat_stream([{"role": "user", "content": "hi"}]))
    assert not b.session_active


def test_a_newer_release_candidate_on_the_new_layout_is_passed_over(monkeypatch):
    # the search for a host on the latest release (_prefer_latest) used to stop hard on such a host
    tried: list[str] = []

    def verify(doc, nonce, host, spec, svc):
        tried.append(host)
        if host == NEW[0]:
            raise tfa.UnsupportedLayout("x", [Check("collateral layout", False, "x")], host)
        grace = (f"{spec.repo}: v0.0.6, not the latest",) if host == OLD else ()
        return tfa.Verified(host, spec.repo, "v0.0.6" if grace else "v0.0.7", "SEV-SNP", "d", 4, "ab" * 32,
                            "11" * 32, [Check("x", True, "ok")], grace)
    latest = "glm-5-3-inf23-0.tinfoil.containers.tinfoil.dev"
    b, notes = backend(monkeypatch, [OLD, NEW[0], latest], verify)
    report = b.attest(MODEL)
    assert tried == [OLD, NEW[0], latest] and report.audit["enclave_host"] == latest
    assert notes == [SKIP_NOTE.format(NEW[0])]


# --- what the user sees ---------------------------------------------------------------------------------------

REASON = tb.layout_failure(MODEL, {h: tfa.LAYOUT_SKIP_REASON for h in NEW})


def test_the_web_reader_names_the_real_reason():
    text = ag.verification_failed_text(REASON, what="a reply in the web reader",
                                       outcome=ag.DISCARDED + ", and this turn was stopped")
    assert text.startswith("⚠ Every glm-5-3 enclave now uses an attestation layout this version of shh can't "
                           "verify yet (2 skipped); nothing was sent.")
    assert "(This happened in the web reader.)" in text and text.endswith("This turn was stopped.")
    assert "couldn't confirm" not in text and "discarded" not in text and "/attest" not in text


def test_a_layout_failure_flags_the_turn_for_the_model_advice_even_when_already_shown():
    class _Backend:
        def drop_session(self):
            pass

    fake = type("A", (), {})()
    fake.backend = _Backend()
    fake.ui = type("U", (), {"utf8": True, "error": lambda self, t: None})()
    assert ag.Agent._verification_failed(fake, None, cause=REASON).outdated
    assert ag.Agent._verification_failed(fake, REASON).outdated
    assert not ag.Agent._verification_failed(fake, None, cause="response signature did not verify").outdated

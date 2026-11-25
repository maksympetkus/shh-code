"""A host below the local release floor on a release that is still listed is skipped, not a hard stop (root
decision 2026-11-20). Found in review: with hosts [old, new], the first run preferred the new one, which raised
the floor, and every later run (or a re-attest in the same session) stopped at the old host as a "rollback".
Only the host actually used records its release; candidates that lose record nothing."""
from __future__ import annotations

import httpx
import pytest

from shh_code.attestation import builtin_floors, releasefloor, tinfoil as tfa
from shh_code.backends import tinfoil as tb
from shh_code.backends.base import VerificationError
from test_release_lines import REAL, REPO, deepseek, entry, line_svc

MODEL = "deepseek-v4-1-flash"
OLD, MID, NEW = (f"deepseek-v4-1-flash-inf{i}.tinfoil.containers.tinfoil.dev" for i in (7, 8, 9))
TAGS = {OLD: "v0.0.8+b200", MID: "v0.0.9+b200", NEW: "v0.0.10+b200"}
LISTED = [entry("v0.0.9+b200"), *REAL]  # v0.0.9+b200 listed too, for the candidate that loses


@pytest.fixture(autouse=True)
def _floors(monkeypatch):
    monkeypatch.setattr(builtin_floors, "FLOORS", {
        REPO: {"b200": "v0.0.0+b200", "": "v0.0.0"}, tfa.PLATFORM_REPO: {"": "platform-v0.0.0"}})


def backend(monkeypatch, hosts, releases=LISTED):
    nonce = deepseek(TAGS[NEW])[1]

    def handler(request):
        if request.url.path == tb.PROBE_PATH:
            return httpx.Response(200)
        return httpx.Response(200, json=deepseek(TAGS[request.url.host])[0])

    monkeypatch.setattr(tb.TinfoilBackend, "candidate_hosts", lambda self, m: list(hosts))
    factory = lambda host, fp: (httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))),  # noqa: E731
                                object())
    b = tb.TinfoilBackend("tf-test-key-not-real-000", http=httpx.Client(transport=httpx.MockTransport(handler)),
                          client_factory=factory, nonce_source=lambda n: nonce,
                          services=lambda h: line_svc(deepseek(TAGS[NEW])[0], releases))
    notes: list[str] = []
    b.on_note = notes.append
    return b, notes


def test_the_old_host_is_skipped_on_the_next_run_and_on_a_re_attest(monkeypatch):
    b, notes = backend(monkeypatch, [OLD, NEW])
    assert b.attest(MODEL).audit["enclave_host"] == NEW  # preferred: the latest release
    assert releasefloor.floor(REPO, "b200") == TAGS[NEW]
    # the next run: OLD passes everything but the floor, so it is skipped with a note, never used
    b2, notes2 = backend(monkeypatch, [OLD, NEW])
    assert b2.attest(MODEL).audit["enclave_host"] == NEW
    assert notes2 == [f"skipped {OLD}: runs {TAGS[OLD]} of {REPO}, older than {TAGS[NEW]}, which shh has already "
                      "seen in use here"]
    # a re-attest in the same session does the same
    assert b.attest(MODEL).audit["enclave_host"] == NEW and b._session.verified.host == NEW


def test_with_no_other_host_left_it_is_a_hard_stop(monkeypatch):
    releasefloor.record(REPO, TAGS[NEW])
    b, _ = backend(monkeypatch, [OLD])
    with pytest.raises(VerificationError, match="older than v0.0.10[+]b200") as e:
        b.attest(MODEL)
    assert f"no enclave host for {MODEL} passed attestation" in str(e.value) and not b.session_active


def test_below_the_floor_and_withdrawn_stays_a_hard_stop(monkeypatch):
    releasefloor.record(REPO, TAGS[NEW])
    b, _ = backend(monkeypatch, [OLD, NEW], releases=[r for r in LISTED if r["tag_name"] != TAGS[OLD]])
    with pytest.raises(VerificationError, match="refusing the rollback"):
        b.attest(MODEL)


def test_only_the_host_used_records_its_release(monkeypatch):
    # OLD is used; MID was attested as a candidate, passed, but is not the latest, so it loses and records nothing
    b, _ = backend(monkeypatch, [OLD, MID])
    assert b.attest(MODEL).audit["enclave_host"] == OLD
    assert releasefloor.floor(REPO, "b200") == TAGS[OLD]
    # so the next run can still use OLD, rather than skip it for a release this install never used
    b2, notes = backend(monkeypatch, [OLD, MID])
    assert b2.attest(MODEL).audit["enclave_host"] == OLD and notes == []


def test_the_verifier_refuses_only_this_host():
    releasefloor.record(REPO, TAGS[NEW])
    doc, nonce = deepseek(TAGS[OLD])
    with pytest.raises(tfa.HostNotAccepted) as e:
        tfa.verify_document(doc, nonce, "h.example", tb.MODELS[MODEL], line_svc(doc, LISTED))
    assert [c.name for c in e.value.checks if not c.ok] == ["latest release"]
    assert releasefloor.floor(REPO, "b200") == TAGS[NEW]

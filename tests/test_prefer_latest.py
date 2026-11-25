"""Preferring an enclave host on the latest release (TinfoilBackend._prefer_latest): when the first host to pass
runs an older listed release, up to PREFER_TRIES more are attested in full and one on the latest is used."""
import ssl
import time

import httpx
import pytest

from shh_code import ehbp
from shh_code.attestation import tinfoil as tfa
from shh_code.backends import tinfoil as tb
from shh_code.backends.base import Check, VerificationError

KEY = "tf-test-key-not-real-000"
HOSTS = tb.KNOWN_HOSTS["gemma4-31b"]
REPO = tb.MODELS["gemma4-31b"].repo
OLDER = (f"{REPO}: v1 is an older release, still listed; the latest is v2",)
PLATFORM_OLDER = (f"{tfa.PLATFORM_REPO}: platform-v1 is an older release, still listed; the latest is v2",)


class Closable:
    def __init__(self, host):
        self.host, self.closed = host, False

    def close(self):
        self.closed = True

    @property
    def is_closed(self):
        return self.closed


BUILT: list = []  # every backend run() made, so a test can look at one whose attest() raised
BUILT_CLIENTS: list = []


def kind_of(kinds, host):
    return kinds[HOSTS.index(host)] if HOSTS.index(host) < len(kinds) else "older"


def run(monkeypatch, kinds, *, prefer=True, services=None, every_request=False, silent=False):
    """Attest gemma4-31b where host i is kinds[i]: "older" (passes on an older listed release), "latest" (passes
    on the latest), "fail" (fails verification: a bad signature), "withdrawn" (would need the user's yes),
    "timeout" (its attestation fetch times out), "netfail" (a service its checks need does not answer),
    "slow" (still checking when the deadline passes), "platform" (only the platform release lags), "certfail" (its
    TLS certificate does not verify, on the knock and the fetch), "decode" (its reply cannot be decoded), "broken"
    (it breaks off its reply), "policy" (refused by the config policy) or "newline" (on a line not accepted)."""
    fetched, clients = [], {}

    def handler(request):
        if request.url.path == "/.well-known/tinfoil-proxy":
            return httpx.Response(404)
        kind = kind_of(kinds, request.url.host)
        if kind == "certfail":
            try:
                raise ssl.SSLCertVerificationError(1, "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed")
            except ssl.SSLError as inner:
                raise httpx.ConnectError("handshake failed", request=request) from inner
        if request.url.path == tb.PROBE_PATH:
            return httpx.Response(200)
        fetched.append(request.url.host)
        if kind == "timeout":
            raise httpx.ReadTimeout("no answer", request=request)
        if kind == "decode":
            raise httpx.DecodingError("bad gzip", request=request)
        if kind == "broken":
            raise httpx.ReadError("broke off", request=request)
        return httpx.Response(200, json={"host": request.url.host})

    def verify(doc, nonce, host, spec, svc):
        kind = kind_of(kinds, host)
        if kind == "fail":
            raise tfa.AttestationFailed(f"attestation check 'code provenance (Sigstore)' failed for {host}: the "
                                        "signature does not verify", [Check("code provenance", False, "no")])
        if kind == "netfail":
            raise tfa.AttestationFailed(f"attestation check 'NVIDIA GPU attestation (NRAS)' failed for {host}: "
                                        "couldn't reach nras.attestation.nvidia.com: no answer in time", [],
                                        network=True)
        if kind == "policy":
            raise tfa.HostNotAccepted(f"{host} config refused", [], host, "v2", "runs v2, whose configuration "
                                      "doesn't pass shh's config policy (sets X)")
        if kind == "newline":
            raise tfa.NewLineRefused(f"{host} new line", [], host, "v2+b9", "runs v2+b9, a line not accepted", None)
        if kind == "slow":
            time.sleep(0.1)
            svc.progress("measurements")
        if kind == "withdrawn":
            if svc is None or not svc.withdrawn(object()):
                raise tfa.WithdrawnRefused("withdrawn release refused", [])
        grace = OLDER if kind in ("older", "withdrawn") else PLATFORM_OLDER if kind == "platform" else ()
        return tfa.Verified(host, spec.repo, "v1" if grace else "v2", "SEV-SNP", "detail", 1, "ab" * 32,
                            ehbp.ServerForTests().public_key.hex(), [Check("x", True, "ok")], grace)

    def client_factory(host, fp):
        clients[host] = Closable(host)
        return clients[host], object()

    monkeypatch.setattr(tfa, "verify_document", verify)
    b = tb.TinfoilBackend(KEY, http=httpx.Client(transport=httpx.MockTransport(handler)),
                          services=services or (lambda h: None), client_factory=client_factory,
                          prefer_latest=prefer, reattest_every_request=every_request)
    BUILT.append(b)
    BUILT_CLIENTS.append(clients)
    notes: list[str] = []
    b.on_note = notes.append
    if silent:
        with b.withdrawn.silent():
            report = b.attest("gemma4-31b")
    else:
        report = b.attest("gemma4-31b")
    return b, report, fetched, clients, notes


def real_services(http):
    return tfa.Services(http=http, now=lambda: 0.0)


def test_a_host_on_the_latest_release_is_preferred(monkeypatch):
    b, report, fetched, clients, _ = run(monkeypatch, ["older", "latest"])
    assert fetched == HOSTS[:2] and report.audit["enclave_host"] == HOSTS[1] and b.last_report is report
    assert b._session.verified.host == HOSTS[1] and clients[HOSTS[0]].closed and not clients[HOSTS[1]].closed
    assert any(s.startswith(f"preferred: {HOSTS[1]} runs the latest release") for s in report.summary)
    assert "release_grace" not in report.audit


def test_at_most_two_more_hosts_are_tried_and_the_first_is_kept(monkeypatch):
    b, report, fetched, clients, _ = run(monkeypatch, ["older"] * 6)
    assert fetched == HOSTS[:3] and report.audit["enclave_host"] == HOSTS[0]
    assert b._session.verified.host == HOSTS[0] and not clients[HOSTS[0]].closed
    assert clients[HOSTS[1]].closed and clients[HOSTS[2]].closed
    assert any("kept" in s and "2 more tried" in s for s in report.summary)


def test_a_candidate_that_fails_a_check_stops_everything(monkeypatch):
    """A failed check is a hard stop wherever it is found, also on a host looked at only for a newer release."""
    for kinds in (["older", "fail", "latest"], ["older", "fail"]):
        with pytest.raises(VerificationError, match="signature does not verify") as e:
            run(monkeypatch, kinds)
        assert HOSTS[1] in str(e.value)
        b = BUILT[-1]
        assert not b.session_active and BUILT_CLIENTS[-1][HOSTS[0]].closed


def test_a_candidate_that_times_out_is_passed_over_for_the_next(monkeypatch):
    b, report, fetched, _, notes = run(monkeypatch, ["older", "timeout", "latest"])
    assert report.audit["enclave_host"] == HOSTS[2] and b._session.verified.host == HOSTS[2]
    b, report, fetched, _, notes = run(monkeypatch, ["older", "timeout", "netfail"])
    assert report.audit["enclave_host"] == HOSTS[0] and b._session.verified.host == HOSTS[0]
    assert notes == [f"kept {HOSTS[0]}; couldn't check {HOSTS[1]} (no answer in time), {HOSTS[2]} (a service "
                     "its checks need did not answer) for a newer release"]
    assert not any("failed attestation" in n for n in notes)


def test_a_candidate_still_checking_at_the_deadline_is_stopped(monkeypatch):
    monkeypatch.setattr(tb, "PREFER_BUDGET", 0.05)
    b, report, fetched, _, notes = run(monkeypatch, ["older", "slow", "latest"], services=real_services)
    assert fetched == HOSTS[:2] and report.audit["enclave_host"] == HOSTS[0]
    assert notes == [f"kept {HOSTS[0]}; couldn't check {HOSTS[1]} (ran out of time) for a newer release"]


def test_the_silent_scrub_pass_notes_nothing_about_candidates(monkeypatch):
    _, report, _, _, notes = run(monkeypatch, ["older", "timeout"], silent=True)
    assert report.audit["enclave_host"] == HOSTS[0] and notes == []


@pytest.mark.parametrize("kinds, every_request", [(["platform", "latest"], False), (["older", "latest"], True)])
def test_not_tried_when_only_the_platform_lags_or_every_request_reattests(monkeypatch, kinds, every_request):
    _, report, fetched, _, _ = run(monkeypatch, kinds, every_request=every_request)
    assert fetched == HOSTS[:1] and report.audit["enclave_host"] == HOSTS[0]


def test_a_candidate_is_never_asked_about_a_withdrawn_release(monkeypatch):
    asked = []
    monkeypatch.setattr(tb.WithdrawnPolicy, "decide", lambda self, w: asked.append(w) or True)
    _, report, fetched, _, notes = run(monkeypatch, ["older", "withdrawn", "latest"], services=real_services)
    assert asked == [] and report.audit["enclave_host"] == HOSTS[2] and notes == []
    # refused only for the automatic no: passed over, never reported as a failed attestation
    _, report, fetched, _, notes = run(monkeypatch, ["older", "withdrawn"], services=real_services)
    assert report.audit["enclave_host"] == HOSTS[0] and notes == []
    # the same host first in line is asked (the user's answer is what lets it pass)
    _, report, _, _, _ = run(monkeypatch, ["withdrawn", "latest"], services=real_services)
    assert len(asked) == 1 and report.audit["enclave_host"] == HOSTS[1]


def test_the_first_host_on_the_latest_release_is_used_at_once(monkeypatch):
    _, report, fetched, _, _ = run(monkeypatch, ["latest", "latest"])
    assert fetched == HOSTS[:1] and not any(s.startswith(("preferred", "kept")) for s in report.summary)


@pytest.mark.parametrize("prefer, budget", [(False, tb.PREFER_BUDGET), (True, -1.0)])
def test_off_for_p_and_bounded_in_time(monkeypatch, prefer, budget):
    monkeypatch.setattr(tb, "PREFER_BUDGET", budget)
    _, report, fetched, _, _ = run(monkeypatch, ["older", "latest"], prefer=prefer)
    assert fetched == HOSTS[:1] and report.audit["enclave_host"] == HOSTS[0]


def test_cli_turns_it_off_for_p(monkeypatch):
    import argparse

    from shh_code import cli
    monkeypatch.setattr("shh_code.keyfile.load_api_key", lambda name: KEY)
    common = dict(reattest_every_request=False, incognito=True, sealed=False, no_stream=False)
    assert cli._make_tinfoil(argparse.Namespace(prompt=None, **common)).prefer_latest is True
    assert cli._make_tinfoil(argparse.Namespace(prompt="hi", **common)).prefer_latest is False


CERT = "its TLS certificate did not verify (something may be intercepting the connection)"


@pytest.mark.parametrize("kinds, at", [(["older", "certfail", "latest"], 1), (["certfail", "latest"], 0)])
def test_a_certificate_failure_on_any_host_stops_everything(monkeypatch, kinds, at):
    """Someone may be in the way: never a host passed over, neither a candidate nor the first host, and the knock
    keeps such a host in so that its attestation fetch stops on it (2026-11-20 review)."""
    with pytest.raises(VerificationError) as e:
        run(monkeypatch, kinds)
    assert str(e.value) == f"{HOSTS[at]}: {CERT}"
    b = BUILT[-1]
    assert not b.session_active and HOSTS[at] not in b.unreachable


def test_the_knock_keeps_a_host_whose_certificate_does_not_verify():
    def handler(request):
        if request.url.host == "a.example":
            try:
                raise ssl.SSLCertVerificationError(1, "[SSL: CERTIFICATE_VERIFY_FAILED]")
            except ssl.SSLError as inner:
                raise httpx.ConnectError("handshake failed", request=request) from inner
        raise httpx.ConnectError("refused", request=request)
    verdicts = tb.knock(httpx.Client(transport=httpx.MockTransport(handler)), ["a.example", "b.example"])
    assert verdicts[0] is None and verdicts[1] is not None


def test_only_a_transport_failure_leaves_a_candidate_unchecked(monkeypatch):
    # a reply that cannot be decoded came from a host that answered: a hard stop, as for the first host
    with pytest.raises(VerificationError, match=f"{HOSTS[1]} broke off its attestation response \\(DecodingError\\)"):
        run(monkeypatch, ["older", "decode", "latest"])
    _, report, _, _, _ = run(monkeypatch, ["older", "broken", "latest"])
    assert report.audit["enclave_host"] == HOSTS[2]


def test_a_candidate_refused_by_policy_gets_a_note_but_a_new_line_does_not(monkeypatch):
    _, report, _, _, notes = run(monkeypatch, ["older", "policy", "newline"])
    assert report.audit["enclave_host"] == HOSTS[0]
    assert notes == [f"skipped {HOSTS[1]}: runs v2, whose configuration doesn't pass shh's config policy (sets X)"]
    _, _, _, _, notes = run(monkeypatch, ["older", "policy"], silent=True)
    assert notes == []


def test_after_a_candidate_stops_everything_the_next_message_attests_again(monkeypatch):
    """Mid-session: the session expired, the re-attest stopped on a candidate's failed check, and the next message
    attests the same model again from scratch, as it does after the first host's failure."""
    kinds = ["latest"]
    b, _, _, _, _ = run(monkeypatch, kinds)
    kinds[:] = ["older", "fail"]
    with pytest.raises(VerificationError, match="signature does not verify"):
        b.attest("gemma4-31b", phase=tb.REATTEST)
    assert not b.session_active and b._model == "gemma4-31b"
    kinds[:] = ["latest"]
    events = b._chat_stream([{"role": "user", "content": "hi"}], max_tokens=16, temperature=None, tools=None,
                            top_p=None, effort=None)
    with pytest.raises(Exception):  # noqa: B017 - the fake client cannot send; the attestation is what counts
        next(events)
    assert b.session_active and b._session.verified.host == HOSTS[0] and b._model == "gemma4-31b"

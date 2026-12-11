"""The `network` flag on the attestation services' errors (netretry.Unanswered) and what reads it.

A service that gives no answer, or only an unavailable one (429, 500, 502-504 once the retries ran out), sets the
flag; a certificate that does not verify, or an answer that is wrong, never does. _network_failure honours it, so a
host checked while GitHub or NRAS is down is passed over (never used) instead of stopping everything, the first
host as much as a prefer-latest candidate; test_service_down.py covers the rest. A router whose TLS certificate
does not verify stops everything too."""
from __future__ import annotations

import json
import ssl

import httpx
import pytest

from shh_code.attestation import dcap, netretry, nras, provenance, sevsnp, tinfoil as tfa
from shh_code.backends import tinfoil as tb
from shh_code.backends.base import VerificationError
from test_prefer_latest import HOSTS, run

NONCE = "ab" * 32

NOW = 1791244800.0  # 2026-10-06, inside AMD's chain validity


@pytest.fixture(autouse=True)
def _no_waits(monkeypatch):
    monkeypatch.setattr(netretry, "sleep", lambda s: None)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setattr(provenance, "_rate_reset", None)


def client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def cert_error(request):
    try:
        raise ssl.SSLCertVerificationError(1, "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed")
    except ssl.SSLError as inner:
        raise httpx.ConnectError("handshake failed", request=request) from inner


def refused(request):
    raise httpx.ConnectError("refused", request=request)


def github(api, proxy):
    """A handler answering api.github.com with `api` and the proxy with `proxy` (a status or a callable)."""
    def answer(spec, request):
        return spec(request) if callable(spec) else httpx.Response(spec)

    def handler(request):
        return answer(proxy if request.url.host == "github-proxy.tinfoil.sh" else api, request)
    return client(handler)


def lookup_error(api, proxy) -> provenance.ProvenanceError:
    with pytest.raises(provenance.ProvenanceError) as e:
        provenance.latest_release("o/r", github(api, proxy))
    return e.value


# ---------------------------------------------------------------- GitHub and its proxy

@pytest.mark.parametrize("api, proxy", [(refused, refused), (503, 503), (refused, 502), (429, 504), (500, 503),
                                        (500, 500)])
def test_no_answer_from_github_or_the_proxy_is_a_network_failure(api, proxy):
    e = lookup_error(api, proxy)
    assert str(e).startswith("could not look up the latest release of o/r") and e.network is True
    assert tfa._network_failure(e)


@pytest.mark.parametrize("api, proxy", [(503, 400), (refused, 404), (500, 404), (401, 503), (403, 503)])
def test_an_answer_that_is_not_unavailable_is_not(api, proxy):
    e = lookup_error(api, proxy)
    assert e.network is False and not tfa._network_failure(e)


def test_a_rate_limit_with_no_proxy_answer_is_a_network_failure():
    import time

    limited = httpx.Response(403, json={"message": "API rate limit exceeded"},
                             headers={"x-ratelimit-remaining": "0", "x-ratelimit-reset": str(int(time.time()) + 600)})
    e = lookup_error(lambda r: limited, 503)
    assert "rate limit" in str(e) and e.network is True


def test_a_certificate_failure_is_never_a_network_failure():
    e = lookup_error(cert_error, 503)
    assert "TLS certificate" in str(e) and e.network is False and not tfa._network_failure(e)
    e = lookup_error(refused, cert_error)  # the proxy's certificate: no fallback answer, but not "no answer"
    assert e.network is False and not tfa._network_failure(e)


# ---------------------------------------------------------------- NRAS, Intel PCS, AMD KDS

def payload():
    return json.dumps({"nonce": NONCE, "evidence_list": [{"evidence": "x"}]})


@pytest.mark.parametrize("status, network", [(503, True), (502, True), (429, True), (504, True),
                                             (500, True), (400, False), (403, False)])
def test_nras_status(status, network):
    with pytest.raises(nras.NrasError, match=f"NRAS returned HTTP {status}") as e:
        nras.verify_gpus(payload(), NONCE, client(lambda r: httpx.Response(status)), 0.0)
    assert e.value.network is network and tfa._network_failure(e.value) is network


def test_nras_unreachable_and_certificate():
    with pytest.raises(nras.NrasError) as e:
        nras.verify_gpus(payload(), NONCE, client(refused), 0.0)
    assert e.value.network is True
    with pytest.raises(nras.NrasError) as e:
        nras.verify_gpus(payload(), NONCE, client(cert_error), 0.0)
    assert e.value.network is False and not tfa._network_failure(e.value)


def test_nras_bad_answer_is_not_a_network_failure():
    with pytest.raises(nras.NrasError) as e:
        nras.verify_gpus(payload(), NONCE, client(lambda r: httpx.Response(200, json={"bad": 1})), 0.0)
    assert e.value.network is False and not tfa._network_failure(e.value)


@pytest.mark.parametrize("status, network", [(503, True), (500, True), (404, False)])
def test_intel_pcs_status(status, network):
    with pytest.raises(dcap.DcapError, match=f"HTTP {status}") as e:
        dcap._get(dcap.QE_IDENTITY_URL, client(lambda r: httpx.Response(status)), "QE identity",
                  dcap.JSON_TYPES, dcap.MAX_JSON)
    assert e.value.network is network


@pytest.mark.parametrize("status, network", [(503, True), (500, True), (404, False)])
def test_amd_kds_status(status, network, no_snapshot):
    # AMD's chain ships with shh-code; the CRL is the one thing KDS is asked for
    svc = tfa.Services(http=client(lambda r: httpx.Response(status)), now=lambda: NOW)
    with pytest.raises(sevsnp.SnpError, match=f"HTTP {status}") as e:
        svc.amd_crl(next(iter(sevsnp.ARK_SPKI_SHA256)))
    assert e.value.network is network


def test_an_empty_crl_is_not_a_network_failure(no_snapshot):
    svc = tfa.Services(http=client(lambda r: httpx.Response(200, content=b"")), now=lambda: NOW)
    with pytest.raises(sevsnp.SnpError) as e:
        svc.amd_crl(next(iter(sevsnp.ARK_SPKI_SHA256)))
    assert e.value.network is False


def test_the_flag_defaults_off_and_never_beats_a_certificate():
    assert provenance.ProvenanceError("x").network is False
    assert not tfa._network_failure(ValueError("x"))
    flagged = nras.NrasError("x", network=True)
    try:
        try:
            cert_error(httpx.Request("GET", "https://a.example"))
        except httpx.ConnectError as inner:
            raise flagged from inner
    except nras.NrasError as e:
        assert not tfa._network_failure(e)


# ---------------------------------------------------------------- what the backend does with it

@pytest.mark.parametrize("api, proxy, network", [(503, 503, True), (refused, refused, True), (503, 400, False)])
def test_a_release_lookup_without_an_answer_marks_the_attestation_as_unchecked(api, proxy, network):
    """Through the real verify_document: GitHub and its proxy giving no answer (or an unavailable one) makes the
    failed attestation a network failure, which the backend passes over (the host is never used)."""
    from test_release_lines import B200, REAL, deepseek, line_svc

    doc, nonce = deepseek("v0.0.9+b200")  # not the latest, so the line's releases are looked up
    svc = line_svc(doc, REAL)
    svc.line_releases = lambda repo, latest, _http: provenance.line_releases(repo, latest, github(api, proxy))
    svc.latest_line_release = lambda repo, like, _http: provenance.latest_line_release(repo, like,
                                                                                     github(api, proxy))
    with pytest.raises(tfa.AttestationFailed) as e:
        tfa.verify_document(doc, nonce, "h.example", B200, svc)
    assert "could not look up" in str(e.value) and e.value.network is network


def test_a_candidate_without_an_answer_is_passed_over_and_the_first_host_kept(monkeypatch):
    _, report, _, _, notes = run(monkeypatch, ["older", "netfail"])
    assert report.audit["enclave_host"] == HOSTS[0]


def test_a_first_host_without_an_answer_is_passed_over_too(monkeypatch):
    b, report, fetched, clients, notes = run(monkeypatch, ["netfail", "latest"])
    assert report.audit["enclave_host"] == HOSTS[1] and HOSTS[0] not in clients  # never used, no session
    assert HOSTS[0] in b.unchecked and any(n.startswith(f"skipped {HOSTS[0]}: couldn't check it") for n in notes)


# ---------------------------------------------------------------- routers

def test_a_router_whose_certificate_does_not_verify_stops_everything():
    def handler(request):
        if request.url.host == tb.ROUTERS[0]:
            return cert_error(request)
        return httpx.Response(404)
    with pytest.raises(VerificationError) as e:
        tb.candidate_hosts(client(handler), "glm-5-3")
    assert str(e.value) == (f"{tb.ROUTERS[0]}: its TLS certificate did not verify "
                            "(something may be intercepting the connection)")


def test_a_router_that_does_not_answer_is_still_passed_over():
    assert tb.candidate_hosts(client(refused), "glm-5-3") == tb.KNOWN_HOSTS["glm-5-3"]
    assert tb.candidate_hosts(client(lambda r: httpx.Response(503)), "glm-5-3") == tb.KNOWN_HOSTS["glm-5-3"]

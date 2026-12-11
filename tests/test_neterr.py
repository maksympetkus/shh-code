"""Network failures read as plain words, never as an httpx class name (neterr.py)."""
import socket

import httpx
import pytest

from shh_code import neterr
from shh_code.attestation import dcap, tinfoil as tfa
from shh_code.attestation.sevsnp import SnpError


@pytest.mark.parametrize("err, words", [
    (httpx.ProxyError("403 Forbidden"), "blocked by the network or a proxy"),
    (httpx.ProxyError("502 Bad Gateway"), "blocked by the network or a proxy"),
    (httpx.ConnectTimeout("x"), "connection timed out"),
    (httpx.ReadTimeout("x"), "no answer in time"),
    (httpx.ReadError("x"), "the connection broke off"),
    (httpx.ConnectError("x"), "could not connect"),
])
def test_reason_is_plain(err, words):
    assert neterr.reason(err) == words
    if not isinstance(err, httpx.ReadError):
        hint = ("; in an sbx sandbox, allow it on the host with `sbx policy allow network kdsintf.amd.com` "
                "(docs/network.md lists every host shh-code needs)") if str(err).startswith("403") else ""
        assert neterr.unreachable("kdsintf.amd.com", err) == f"couldn't reach kdsintf.amd.com: {words}{hint}"


def test_reason_looks_through_the_cause():
    try:
        try:
            raise ConnectionRefusedError(111, "refused")
        except ConnectionRefusedError as inner:
            raise httpx.ConnectError("x") from inner
    except httpx.ConnectError as e:
        assert neterr.reason(e) == "connection refused"
    try:
        try:
            raise socket.gaierror(-2, "Name or service not known")
        except socket.gaierror as inner:
            raise httpx.ConnectError("x") from inner
    except httpx.ConnectError as e:
        assert neterr.reason(e) == "the host name could not be resolved (DNS)"


def _blocked(request):
    raise httpx.ProxyError("403 Forbidden", request=request)


def test_attestation_services_name_the_host_not_the_class(monkeypatch, no_snapshot):
    monkeypatch.setattr("shh_code.attestation.netretry.sleep", lambda s: None)
    http = httpx.Client(transport=httpx.MockTransport(_blocked))
    svc = tfa.Services(http=http, now=lambda: 1791244800.0)  # 2026-10-06
    with pytest.raises(SnpError) as e:
        svc.amd_crl("Turin")
    assert str(e.value) == ("couldn't reach AMD KDS (kdsintf.amd.com): blocked by the network or a proxy; in an sbx "
                            "sandbox, allow it on the host with `sbx policy allow network kdsintf.amd.com` "
                            "(docs/network.md lists every host shh-code needs)")
    with pytest.raises(dcap.DcapError) as e2:
        dcap._get(dcap.ROOT_CA_CRL_URL, http, "root CA CRL", dcap.ROOT_CRL_TYPES, dcap.MAX_CRL)
    assert str(e2.value) == ("couldn't reach Intel (certificates.trustedservices.intel.com): "
                             "blocked by the network or a proxy; in an sbx sandbox, allow it on the host with "
                             "`sbx policy allow network certificates.trustedservices.intel.com` (docs/network.md "
                             "lists every host shh-code needs)")


def test_a_certificate_failure_or_a_broken_connection_is_said_as_such():
    import ssl

    try:
        try:
            raise ssl.SSLCertVerificationError("CERTIFICATE_VERIFY_FAILED")
        except ssl.SSLError as inner:
            raise httpx.ConnectError("x") from inner
    except httpx.ConnectError as e:
        assert neterr.unreachable("api.example", e) == ("api.example: its TLS certificate did not verify (something "
                                                        "may be intercepting the connection)")
    for err in (httpx.ReadError("x"), httpx.RemoteProtocolError("x")):
        assert neterr.unreachable("api.example", err) == "api.example broke off the connection"

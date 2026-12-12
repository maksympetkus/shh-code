"""Attestation building blocks shared by the Tinfoil path (TDX quote parsing, DCAP, NVIDIA NRAS) against real
captured evidence (see tdx_fixtures.py)."""
import datetime as dt
import json
import sys
import urllib.parse

import httpx
import pytest

from shh_code.attestation import dcap, nras, tdx
from tdx_fixtures import CAPTURE_TIME, PCS_FIX, PCS_TIME, FakeNvidia, IntelPCS, Router, attestation, load, nonce, text


@pytest.fixture
def att():
    return attestation()


@pytest.fixture
def quote(att):
    return tdx.parse_quote(bytes.fromhex(att["intel_quote"]))


# --- TDX quote parsing ---------------------------------------------------------------

def test_parse_real_quote(quote, att):
    assert quote.version == 4 and quote.tee_type == 0x81
    assert not quote.debug
    assert quote.mrtd.hex() == att["info"]["tcb_info"]["mrtd"]
    assert quote.mrconfigid[0] == 1
    assert quote.report_data[32:] == nonce()


def test_debug_bit_detected(att):
    q = bytearray(bytes.fromhex(att["intel_quote"]))
    q[48 + 120] |= 1
    assert tdx.parse_quote(bytes(q)).debug


@pytest.mark.parametrize("offset,value,msg", [(0, 3, "version"), (4, 0x00, "TDX")])
def test_quote_header_checks(att, offset, value, msg):
    q = bytearray(bytes.fromhex(att["intel_quote"]))
    q[offset] = value
    with pytest.raises(tdx.QuoteError, match=msg):
        tdx.parse_quote(bytes(q))


# --- DCAP, with collateral from Intel's PCS -------------------------------------------

PCS_PATHS = ["api.trustedservices.intel.com/tdx/certification/v4/tcb?fmspc=90c06f000000",
             "api.trustedservices.intel.com/tdx/certification/v4/qe/identity",
             "api.trustedservices.intel.com/sgx/certification/v4/pckcrl?ca=platform&encoding=der",
             "certificates.trustedservices.intel.com/IntelSGXRootCA.der"]


@pytest.fixture
def pcs(no_snapshot):
    """Intel's hosts, with no bundled collateral snapshot: what these tests check is the fresh download."""
    return IntelPCS()


def _verify(quote_raw, pcs, now=PCS_TIME):
    try:
        return dcap.verify_quote(quote_raw, pcs.client(), now)
    finally:
        assert pcs.foreign == []  # nothing ever goes to anyone but Intel


def _ctype(name):
    return "application/pkix-crl" if name.endswith(".der") else "application/json"


def _pcs_file(name, headers=None):
    h = IntelPCS().headers[headers] if headers else {}
    return httpx.Response(200, content=(PCS_FIX / name).read_bytes(), headers={"Content-Type": _ctype(name), **h})


def _json(body: bytes, headers="tcb"):
    return httpx.Response(200, content=body, headers={"Content-Type": "application/json",
                                                      **(IntelPCS().headers[headers] if headers else {})})


def _collateral(quote_raw):
    return dcap.fetch_collateral(quote_raw, IntelPCS().client(), PCS_TIME)


def test_dcap_accepts_real_quote_with_intel_collateral(quote, pcs):
    res = _verify(quote.raw, pcs)
    assert res.method == "local dcap-qvl" and res.status == "UpToDate"
    assert pcs.paths() == PCS_PATHS


@pytest.mark.parametrize("ctype", ["binary/octet-stream", "Binary/Octet-Stream; charset=binary",
                                   "application/pkix-crl"])
def test_dcap_root_crl_accepted_as_intel_serves_it(quote, pcs, ctype):
    # Intel's root CA CRL host answers binary/octet-stream (seen from a user's Mac, 2026-12-08); the mock serves
    # that by default, and case and parameters make no difference
    assert pcs.headers["root"]["Content-Type"] == "binary/octet-stream"
    pcs.override["root"] = _pcs_file("IntelSGXRootCA.der", "root") if ctype == "binary/octet-stream" else \
        httpx.Response(200, content=(PCS_FIX / "IntelSGXRootCA.der").read_bytes(), headers={"Content-Type": ctype})
    assert _verify(quote.raw, pcs).status == "UpToDate"


@pytest.mark.parametrize("part,ctype", [("root", "text/html"), ("root", "text/html; charset=utf-8"),
                                        ("root", "text/plain"), ("pckcrl", "binary/octet-stream")])
def test_dcap_crl_with_another_content_type_rejected(quote, pcs, part, ctype):
    # a captive portal's or proxy's page is refused before its body is read; the PCS keeps its recorded types
    file, h = ("IntelSGXRootCA.der", {}) if part == "root" else ("pckcrl_platform.der", pcs.headers["pckcrl_platform"])
    pcs.override[part] = httpx.Response(200, content=(PCS_FIX / file).read_bytes(),
                                        headers={**h, "Content-Type": ctype})
    with pytest.raises(dcap.DcapError, match=" CRL.* as '" + ctype.split(";")[0] + "'$") as e:
        _verify(quote.raw, pcs)
    assert e.value.network is False and e.value.model_text.endswith(" with an unexpected content type")


def test_dcap_sends_intel_only_the_platform_type_never_the_quote(quote, pcs):
    _verify(quote.raw, pcs)
    for r in pcs.requests:
        assert r.method == "GET" and r.content == b""
        assert quote.raw.hex()[:64] not in str(r.url) and quote.report_data.hex() not in str(r.url)
        assert set(r.url.params) <= {"fmspc", "ca", "encoding"}


def test_dcap_reads_fmspc_and_ca_from_the_pck_chain(quote):
    assert dcap.pck_platform(quote.raw) == ("90c06f000000", "platform")


def _with_pck_issuer(raw: bytes, issuer_cn: str, serial: int = 1) -> bytes:
    """The quote with its PCK leaf replaced by a self-signed one from `issuer_cn` (same SGX extension, so the
    same FMSPC) with this serial number, the size fields fixed up. Its chain no longer verifies; only the
    collateral choice and our own revocation check are tested."""
    import datetime
    import struct

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    p = raw.index(b"-----BEGIN CERTIFICATE-----")
    leaf = x509.load_pem_x509_certificate(raw[p:])
    key = ec.generate_private_key(ec.SECP256R1())
    t = datetime.datetime(2026, 1, 1)
    cert = (x509.CertificateBuilder().subject_name(leaf.subject)
            .issuer_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, issuer_cn)]))
            .public_key(key.public_key()).serial_number(serial).not_valid_before(t)
            .not_valid_after(t.replace(year=2030))
            .add_extension(leaf.extensions.get_extension_for_oid(dcap.SGX_EXTENSION).value, critical=False)
            .sign(key, hashes.SHA256()))
    rest = raw[p:].split(b"-----END CERTIFICATE-----", 1)[1].lstrip(b"\n")
    pem = cert.public_bytes(serialization.Encoding.PEM) + rest
    d = len(pem) - (len(raw) - p)
    q = bytearray(raw[:p]) + pem
    for off in (p - 4, 766, 632):  # PCK chain size, QE certification data size, signature data size
        struct.pack_into("<I", q, off, struct.unpack_from("<I", raw, off)[0] + d)
    return bytes(q)


def test_dcap_asks_for_the_processor_ca_crl_when_the_processor_ca_issued_the_pck(quote, pcs):
    forged = _with_pck_issuer(quote.raw, "Intel SGX PCK Processor CA")
    assert dcap.pck_platform(forged) == ("90c06f000000", "processor")
    with pytest.raises(dcap.DcapError, match="dcap-qvl rejected"):  # the forged leaf is not Intel's
        _verify(forged, pcs)
    assert "api.trustedservices.intel.com/sgx/certification/v4/pckcrl?ca=processor&encoding=der" in pcs.paths()
    assert not any("ca=platform" in p for p in pcs.paths())


def test_dcap_platform_ca_quote_round_trips_through_the_forger(quote):
    assert dcap.pck_platform(_with_pck_issuer(quote.raw, "Intel SGX PCK Platform CA")) == ("90c06f000000", "platform")


def test_dcap_refuses_a_pck_from_an_unknown_issuer_before_asking_anyone(quote, pcs):
    with pytest.raises(dcap.DcapError, match="not an Intel PCK CA"):
        _verify(_with_pck_issuer(quote.raw, "Someone Else CA"), pcs)
    assert pcs.requests == []


def test_dcap_refuses_a_quote_without_a_pck_chain(quote, pcs):
    with pytest.raises(dcap.DcapError, match="PCK certificate chain could not be read"):
        _verify(quote.raw[:1300], pcs)
    assert pcs.requests == []


def test_dcap_the_other_pck_crl_is_rejected(quote, pcs):
    pcs.override["pckcrl"] = _pcs_file("pckcrl_processor.der", "pckcrl_processor")
    with pytest.raises(dcap.DcapError, match="signed by 'Intel SGX PCK Processor CA', not Intel SGX PCK Platform CA"):
        _verify(quote.raw, pcs)
    # and dcap-qvl, on its own, cannot tell this platform's revocation status from that CRL
    coll = _collateral(quote.raw)
    coll["pck_crl"] = (PCS_FIX / "pckcrl_processor.der").read_bytes().hex()
    with pytest.raises(dcap.DcapError, match="dcap-qvl rejected"):
        dcap._local(quote.raw, coll, int(PCS_TIME))


def test_dcap_tampered_quote_rejected(quote, pcs):
    q = bytearray(quote.raw)
    q[48 + 520 + 40] ^= 1  # flip a report_data byte
    with pytest.raises(dcap.DcapError, match="dcap-qvl rejected"):
        _verify(bytes(q), pcs)


def test_dcap_tampered_signature_rejected(quote, pcs):
    q = bytearray(quote.raw)
    q[48 + 584 + 10] ^= 0xFF  # inside the quote signature
    with pytest.raises(dcap.DcapError, match="signature is invalid"):
        _verify(bytes(q), pcs)


def _edit_body(name, headers, edit):
    def handler(request):
        return httpx.Response(200, content=edit((PCS_FIX / name).read_text()).encode(),
                              headers={"Content-Type": _ctype(name), **IntelPCS().headers[headers]})
    return handler


def _flip_sig(body):
    sig = json.loads(body)["signature"]
    return body.replace(sig, ("0" if sig[0] != "0" else "1") + sig[1:])


@pytest.mark.parametrize("part,file,headers", [("tcb", "tcb_90c06f000000.json", "tcb"),
                                               ("qe", "qe_identity.json", "qe")])
def test_dcap_tampered_signature_on_signed_collateral_rejected(quote, pcs, monkeypatch, part, file, headers):
    pcs.override[part] = _edit_body(file, headers, _flip_sig)
    with pytest.raises(dcap.DcapError, match="Intel's signature on the .* does not verify"):
        _verify(quote.raw, pcs)
    monkeypatch.setattr(dcap, "_verify_sig", lambda *a: None)  # dcap-qvl refuses it on its own too
    with pytest.raises(dcap.DcapError, match="dcap-qvl rejected"):
        _verify(quote.raw, pcs)


@pytest.mark.parametrize("part,file,headers", [("tcb", "tcb_90c06f000000.json", "tcb"),
                                               ("qe", "qe_identity.json", "qe")])
def test_dcap_edited_signed_collateral_rejected(quote, pcs, monkeypatch, part, file, headers):
    # a change inside the signed object that keeps it valid JSON: the signature no longer matches
    pcs.override[part] = _edit_body(file, headers, lambda b: b.replace('"version":', '"version": ', 1))
    with pytest.raises(dcap.DcapError, match="Intel's signature on the .* does not verify"):
        _verify(quote.raw, pcs)
    monkeypatch.setattr(dcap, "_verify_sig", lambda *a: None)
    with pytest.raises(dcap.DcapError, match="dcap-qvl rejected"):
        _verify(quote.raw, pcs)


@pytest.mark.parametrize("part,file,headers,edit,msg", [
    ("tcb", "tcb_90c06f000000.json", "tcb", lambda b: b.replace('"id":"TDX"', '"id":"SGX"', 1),
     "TCB info 'SGX' version '3', not TDX version 3"),
    ("tcb", "tcb_90c06f000000.json", "tcb", lambda b: b.replace('"version":3', '"version":2', 1),
     "TCB info 'TDX' version '2', not TDX version 3"),
    ("tcb", "tcb_90c06f000000.json", "tcb", lambda b: b.replace('"issueDate":"2026', '"issueDate":"x\\u001b', 1),
     r"the TCB info has no valid date \('x\\x1b"),
    ("qe", "qe_identity.json", "qe", lambda b: b.replace('"id":"TD_QE"', '"id":"QE"', 1),
     "QE identity 'QE' version '2', not TD_QE version 2"),
    ("qe", "qe_identity.json", "qe", lambda b: b.replace('"version":2', '"version":1', 1),
     "QE identity 'TD_QE' version '1'"),
    ("qe", "qe_identity.json", "qe", lambda b: b.replace('"nextUpdate":"', '"nextUpdate":"x', 1),
     "the QE identity has no valid date"),
])
def test_dcap_signed_collateral_of_the_wrong_kind_rejected(quote, pcs, monkeypatch, part, file, headers, edit, msg):
    # as if Intel had signed something other than TDX collateral: our own checks, past the signature
    monkeypatch.setattr(dcap, "_verify_sig", lambda *a: None)
    pcs.override[part] = _edit_body(file, headers, edit)
    with pytest.raises(dcap.DcapError, match=msg):
        _verify(quote.raw, pcs)


def _no_header(name):
    return lambda r: httpx.Response(200, content=(PCS_FIX / name).read_bytes(), headers={"Content-Type": _ctype(name)})


@pytest.mark.parametrize("part,answer,msg", [
    ("tcb", _json(b""), "empty TCB info"),
    ("tcb", _json(b"not json"), "malformed TCB info"),
    ("tcb", _json(b'{"tcbInfo":{"id":"TDX"}}'), "without the signed 'tcbInfo'"),
    ("tcb", _json(b'{"signature":"00"}'), "without the signed 'tcbInfo'"),
    ("tcb", _json(b'{"tcbInfo":{},"tcbInfo":{},"signature":"00"}'), "malformed"),
    ("tcb", _json(b"[1]"), "malformed TCB info"),
    ("tcb", _json(b'{"tcbInfo":{"id":"TDX"},"signature":"00"}'), "signature on the TCB info does not verify"),
    ("tcb", _json(b'{"tcbInfo":{"id":"TDX"},"signature":"zz"}'), "signature on the TCB info does not verify"),
    ("tcb", _no_header("tcb_90c06f000000.json"), "no usable TCB-Info-Issuer-Chain"),
    ("tcb", httpx.Response(200, content=(PCS_FIX / "tcb_90c06f000000.json").read_bytes(),
                    headers={**IntelPCS().headers["tcb"], "Content-Type": "text/html"}), "as 'text/html'"),
    ("tcb", httpx.Response(200, content=(PCS_FIX / "tcb_90c06f000000.json").read_bytes(),
                           headers={k: v for k, v in IntelPCS().headers["tcb"].items() if k != "Content-Type"}),
     "as 'no content type'"),
    ("tcb", lambda r: httpx.Response(200, stream=httpx.ByteStream((PCS_FIX / "tcb_90c06f000000.json").read_bytes()),
                                     headers={"Content-Type": "application/json", "Content-Encoding": "gzip",
                                              **IntelPCS().headers["tcb"]}), "content encoding"),
    ("tcb", _json(b" " * (dcap.MAX_JSON + 1)), "larger than the 262,144 byte limit"),
    ("tcb", httpx.Response(200, content=(PCS_FIX / "tcb_90c06f000000.json").read_bytes(),
                           headers={"Content-Type": "application/json",
                                    "TCB-Info-Issuer-Chain": "-----BEGIN%20CERTIFICATE-----%0Agarbage"}),
     "TCB-Info-Issuer-Chain sent with the TCB info does not parse"),
    ("qe", _json(b"{}", "qe"), "without the signed 'enclaveIdentity'"),
    ("qe", _no_header("qe_identity.json"), "no usable SGX-Enclave-Identity-Issuer-Chain"),
    ("pckcrl", httpx.Response(200, content=b"\x30\x03\x02\x01\x00", headers={
        "Content-Type": "application/pkix-crl", **IntelPCS().headers["pckcrl_platform"]}), "not a DER CRL"),
    ("pckcrl", _no_header("pckcrl_platform.der"), "no usable SGX-PCK-CRL-Issuer-Chain"),
    ("root", httpx.Response(200, content=b"garbage", headers={"Content-Type": "application/pkix-crl"}),
     "root CA CRL.*not a DER CRL"),
    ("root", httpx.Response(200, content=b"x" * (dcap.MAX_CRL + 1), headers={"Content-Type": "application/pkix-crl"}),
     "larger than the 1,048,576 byte limit"),
    # another Intel CA's CRL: its signature is checked first, so its issuer name is never quoted
    ("root", _pcs_file("pckcrl_platform.der"), "Intel's signature on the root CA CRL does not verify"),
])
def test_dcap_missing_or_invalid_collateral_rejected(quote, pcs, part, answer, msg):
    pcs.override[part] = answer
    with pytest.raises(dcap.DcapError, match=msg) as e:
        _verify(quote.raw, pcs)
    assert e.value.network is False


@pytest.mark.parametrize("field", ["pck_crl_issuer_chain", "root_ca_crl", "pck_crl", "tcb_info_issuer_chain",
                                   "tcb_info", "tcb_info_signature", "qe_identity_issuer_chain", "qe_identity",
                                   "qe_identity_signature"])
def test_dcap_qvl_rejects_collateral_missing_any_field(quote, field):
    coll = _collateral(quote.raw)
    del coll[field]
    with pytest.raises(dcap.DcapError, match="dcap-qvl rejected"):
        dcap._local(quote.raw, coll, int(PCS_TIME))


def test_dcap_wrong_fmspc_rejected(quote, pcs):
    pcs.override["tcb"] = _pcs_file("tcb_50806f000000.json", "tcb_other")
    with pytest.raises(dcap.DcapError, match="FMSPC '50806F000000', but the quote is from 90c06f000000"):
        _verify(quote.raw, pcs)
    # dcap-qvl refuses it too, on its own: Intel's signature is good, the platform is not this one
    coll = _collateral(quote.raw)
    other = dcap._Reply((PCS_FIX / "tcb_50806f000000.json").read_bytes(), httpx.Headers())
    coll["tcb_info"], coll["tcb_info_signature"], _ = dcap._signed_json(other, "tcbInfo", "TCB info")
    with pytest.raises(dcap.DcapError, match="Fmspc mismatch"):
        dcap._local(quote.raw, coll, int(PCS_TIME))


@pytest.mark.parametrize("part,file,headers,msg,qvl", [
    ("tcb", "expired_tcb_90c06f000000.json", "tcb", "TCB info expired", "TCBInfo expired"),
    ("qe", "expired_qe_identity.json", "qe", "QE identity expired", "QE Identity expired"),
    ("pckcrl", "expired_pckcrl_platform.der", "pckcrl_platform", r"PCK CRL \(platform CA\) expired", "CrlExpired"),
])
def test_dcap_expired_collateral_rejected_here_and_by_dcap_qvl(quote, pcs, monkeypatch, part, file, headers, msg, qvl):
    pcs.override[part] = _pcs_file(file, headers)
    with pytest.raises(dcap.DcapError, match=msg):
        _verify(quote.raw, pcs)
    # without our own window checks dcap-qvl still refuses it
    monkeypatch.setattr(dcap, "_window", lambda *a: None)
    with pytest.raises(dcap.DcapError, match=qvl):
        _verify(quote.raw, pcs)


def test_dcap_everything_expires_together(quote, pcs):
    with pytest.raises(dcap.DcapError, match="expired"):
        _verify(quote.raw, pcs, PCS_TIME + 31 * 86400)


def test_dcap_root_ca_crl_expired(quote, pcs, monkeypatch):
    # the root CA CRL runs until 2027-02-26; let the rest of the collateral through to reach it
    real = dcap._window
    monkeypatch.setattr(dcap, "_window", lambda i, n, now, what: real(i, n, now, what) if "root" in what else None)
    with pytest.raises(dcap.DcapError, match="root CA CRL expired"):
        _verify(quote.raw, pcs, PCS_TIME + 100 * 86400)


def test_dcap_collateral_dated_in_the_future_rejected(quote, pcs):
    # 2026-11-01: the TCB info, QE identity and PCK CRL Intel issued on 2026-12-01 are not valid yet
    with pytest.raises(dcap.DcapError, match="dated in the future"):
        _verify(quote.raw, pcs, PCS_TIME - 30 * 86400)


def test_dcap_future_crl_rejected_even_though_dcap_qvl_would_take_it(quote, pcs):
    # the October TCB info and QE identity are valid on 2026-11-01; the PCK CRL from December is not yet
    pcs.override["tcb"] = _pcs_file("expired_tcb_90c06f000000.json", "tcb")
    pcs.override["qe"] = _pcs_file("expired_qe_identity.json", "qe")
    with pytest.raises(dcap.DcapError, match=r"PCK CRL \(platform CA\) is dated in the future"):
        _verify(quote.raw, pcs, PCS_TIME - 30 * 86400)


def _no_dcap_qvl(monkeypatch):
    monkeypatch.setitem(sys.modules, "dcap_qvl", None)  # makes "import dcap_qvl" raise ImportError


def test_dcap_never_goes_on_without_dcap_qvl(quote, pcs, monkeypatch):
    _no_dcap_qvl(monkeypatch)
    with pytest.raises(dcap.DcapError, match="never accepts a remote verdict"):
        _verify(quote.raw, pcs)
    assert pcs.requests == []


@pytest.mark.parametrize("exc", [ValueError("bad sig"), RuntimeError("x"), TypeError("x"), KeyError("x"),
                                 BaseException("pyo3 panic stand-in")])
def test_dcap_tampered_quote_rejected_regardless_of_exception_type(quote, pcs, monkeypatch, exc):
    import dcap_qvl

    def boom(*a, **k):
        raise exc
    monkeypatch.setattr(dcap_qvl, "verify_with_root_ca", boom)
    with pytest.raises(dcap.DcapError, match="dcap-qvl rejected"):
        _verify(quote.raw, pcs)


def test_dcap_qvl_is_asked_with_the_pinned_root_never_its_own(quote, pcs, monkeypatch):
    import dcap_qvl

    seen = []
    real = dcap_qvl.verify_with_root_ca

    def spy(raw, coll, root_der, now):
        seen.append(root_der)
        return real(raw, coll, root_der, now)
    monkeypatch.setattr(dcap_qvl, "verify", lambda *a: pytest.fail("dcap_qvl.verify trusts its own root"))
    monkeypatch.setattr(dcap_qvl, "verify_with_root_ca", spy)
    _verify(quote.raw, pcs)
    assert seen == [dcap.ROOT_CA_DER]


@pytest.mark.parametrize("part", ["tcb", "qe", "pckcrl", "root"])
def test_dcap_unreachable_intel_is_a_hard_stop(quote, pcs, part):
    pcs.override[part] = httpx.ConnectError("down")
    with pytest.raises(dcap.DcapError, match="couldn.t reach Intel") as e:
        _verify(quote.raw, pcs)
    assert e.value.network is True


@pytest.mark.parametrize("status,network", [(503, True), (429, True), (500, True), (404, False), (401, False)])
def test_dcap_http_errors_are_a_hard_stop(quote, pcs, status, network):
    pcs.override["tcb"] = httpx.Response(status)
    with pytest.raises(dcap.DcapError, match=f"returned HTTP {status} for TCB info") as e:
        _verify(quote.raw, pcs)
    assert e.value.network is network


def test_dcap_tls_failure_is_a_hard_stop_and_not_retried(quote, pcs):
    import ssl

    def bad_cert(request):
        try:
            raise ssl.SSLCertVerificationError("certificate verify failed")
        except ssl.SSLError as inner:
            raise httpx.ConnectError("[SSL: CERTIFICATE_VERIFY_FAILED]") from inner
    pcs.override["qe"] = bad_cert
    with pytest.raises(dcap.DcapError, match="TLS certificate did not verify") as e:
        _verify(quote.raw, pcs)
    assert e.value.network is False
    assert sum("qe/identity" in p for p in pcs.paths()) == 1


def test_dcap_redirect_is_not_followed(quote, pcs):
    pcs.override["tcb"] = httpx.Response(302, headers={"Location": "https://collateral.example/tcb"})
    with pytest.raises(dcap.DcapError, match="HTTP 302"):
        _verify(quote.raw, pcs)


def test_dcap_refuses_to_ask_any_host_but_intel(quote, pcs, monkeypatch):
    for url in ("https://collateral.example/tdx/certification/v4/tcb?fmspc={fmspc}",
                "http://api.trustedservices.intel.com/tdx/certification/v4/tcb?fmspc={fmspc}"):
        monkeypatch.setattr(dcap, "TCB_URL", url)
        with pytest.raises(dcap.DcapError, match="only Intel's hosts are asked"):
            _verify(quote.raw, pcs)
    assert pcs.requests == []


def test_a_deep_tcb_info_is_refused(quote, pcs):
    pcs.override["tcb"] = _json(b"[" * 5000 + b"]" * 5000)
    with pytest.raises(dcap.DcapError, match="malformed TCB info"):
        _verify(quote.raw, pcs)


def test_dcap_sends_exactly_these_headers_and_nothing_from_the_shared_client(quote, pcs):
    http = httpx.Client(transport=httpx.MockTransport(pcs), follow_redirects=False,
                        headers={"Authorization": "Bearer not-for-intel", "X-Session": "abc"})
    http.cookies.set("tracker", "1", domain="api.trustedservices.intel.com")
    http.cookies.set("tracker", "1", domain="certificates.trustedservices.intel.com")
    dcap.verify_quote(quote.raw, http, PCS_TIME)
    assert pcs.foreign == []
    assert [str(r.url) for r in pcs.requests] == ["https://" + p for p in PCS_PATHS]
    for r in pcs.requests:
        assert dict(r.headers) == {"host": r.url.host, "user-agent": "shh-code", "accept-encoding": "identity"}


def _chain_header(certs):
    from cryptography.hazmat.primitives import serialization
    pem = b"".join(c.public_bytes(serialization.Encoding.PEM) for c in certs)
    return urllib.parse.quote(pem.decode(), safe="")


def _self_signed(cn, key=None, issuer=None, issuer_key=None, like=None):
    import datetime

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID
    key = key or ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])
    t = datetime.datetime(2020, 1, 1)
    cert = (x509.CertificateBuilder().subject_name(like.subject if like else name)
            .issuer_name(issuer.subject if issuer else (like.issuer if like else name))
            .public_key(key.public_key()).serial_number(7).not_valid_before(t).not_valid_after(t.replace(year=2040))
            .sign(issuer_key or key, hashes.SHA256()))
    return cert, key


def _tcb_with_chain(header_value):
    return lambda r: httpx.Response(200, content=(PCS_FIX / "tcb_90c06f000000.json").read_bytes(),
                                    headers={"Content-Type": "application/json", "TCB-Info-Issuer-Chain": header_value})


def _real_chain(name):
    from cryptography import x509
    raw = urllib.parse.unquote(next(v for k, v in IntelPCS().headers[name].items() if k.endswith("-Chain")))
    return x509.load_pem_x509_certificates(raw.encode())


def test_dcap_chain_must_end_at_the_pinned_root(quote, pcs):
    signer = _real_chain("tcb")[0]
    fake_root, _ = _self_signed("Intel SGX Root CA")
    for chain in ([signer, fake_root], [signer], [signer, dcap.ROOT_CA, dcap.ROOT_CA]):
        pcs.override["tcb"] = _tcb_with_chain(_chain_header(chain))
        with pytest.raises(dcap.DcapError, match="does not end at the pinned Intel SGX Root CA"):
            _verify(quote.raw, pcs)


def test_dcap_signer_must_be_issued_by_the_pinned_root(quote, pcs):
    real = _real_chain("tcb")[0]
    forged, _ = _self_signed("x", like=real)  # same subject and issuer names, someone else's key and signature
    pcs.override["tcb"] = _tcb_with_chain(_chain_header([forged, dcap.ROOT_CA]))
    with pytest.raises(dcap.DcapError, match="not issued by the Intel SGX Root CA"):
        _verify(quote.raw, pcs)


def test_dcap_tcb_info_signed_by_another_intel_ca_rejected(quote, pcs):
    pcs.override["tcb"] = _tcb_with_chain(_chain_header(_real_chain("pckcrl_platform")))
    with pytest.raises(dcap.DcapError, match="signed by 'Intel SGX PCK Platform CA', not Intel SGX TCB Signing"):
        _verify(quote.raw, pcs)


@pytest.mark.parametrize("part,file,headers,what", [
    ("pckcrl", "pckcrl_platform.der", "pckcrl_platform", r"PCK CRL \(platform CA\)"),
    ("root", "IntelSGXRootCA.der", None, "root CA CRL"),
])
def test_dcap_crl_with_a_bad_signature_rejected(quote, pcs, part, file, headers, what):
    der = bytearray((PCS_FIX / file).read_bytes())
    der[-5] ^= 1  # inside the signature's integer
    h = IntelPCS().headers[headers] if headers else {}
    pcs.override[part] = httpx.Response(200, content=bytes(der), headers={"Content-Type": "application/pkix-crl", **h})
    with pytest.raises(dcap.DcapError, match=f"Intel's signature on the {what} does not verify"):
        _verify(quote.raw, pcs)


def test_dcap_declared_oversize_body_rejected_before_reading(quote, pcs):
    pcs.override["qe"] = httpx.Response(200, content=b"{}", headers={"Content-Type": "application/json",
                                                                       "Content-Length": str(10 ** 9)})
    with pytest.raises(dcap.DcapError, match="larger than the 262,144 byte limit"):
        _verify(quote.raw, pcs)


def test_dcap_root_ca_pin_matches_its_fingerprint_intels_chains_and_dcap_qvls_embedded_root(quote, pcs):
    import hashlib
    from pathlib import Path

    import dcap_qvl
    der = dcap.ROOT_CA_DER
    assert hashlib.sha256(der).hexdigest() == dcap.ROOT_CA_SHA256
    assert _real_chain("tcb")[-1] == dcap.ROOT_CA
    # dcap-qvl's own root, the one dcap_qvl.verify trusts, is compiled into its extension module: ours is in there
    (so,) = [f for f in Path(dcap_qvl.__file__).parent.iterdir()
             if f.name.startswith("_dcap_qvl.") and f.suffix in (".so", ".pyd")]
    assert so.read_bytes().count(der) == 1
    # and dcap_qvl.verify, trusting only that embedded root, accepts what the pinned root accepts
    coll = dcap_qvl.QuoteCollateralV3.from_json(json.dumps(_collateral(quote.raw)))
    assert json.loads(dcap_qvl.verify(quote.raw, coll, int(PCS_TIME)).to_json())["status"] == "UpToDate"


# --- the dcap-qvl version pin --------------------------------------------------------

def test_dcap_qvl_version_is_pinned_exactly():
    import importlib.metadata
    assert importlib.metadata.version("dcap-qvl") == dcap.DCAP_QVL_VERSION == "0.7.0"
    pyproject = (PCS_FIX.parents[2] / "pyproject.toml").read_text()
    assert '"dcap-qvl==0.7.0"' in pyproject


@pytest.mark.parametrize("found", ["0.7.1", "0.6.5", "0.7.0.post1", "1.0.0"])
def test_dcap_refuses_another_dcap_qvl_version_before_asking_anyone(quote, pcs, monkeypatch, found):
    monkeypatch.setattr(dcap.importlib.metadata, "version", lambda name: found)
    with pytest.raises(dcap.DcapError, match=f"dcap-qvl '{found}' is installed, but .* dcap-qvl 0.7.0 exactly") as e:
        _verify(quote.raw, pcs)
    assert e.value.model_text == "the installed dcap-qvl is not version 0.7.0"
    assert pcs.requests == []


def test_dcap_refuses_a_dcap_qvl_without_metadata(quote, pcs, monkeypatch):
    import importlib.metadata

    def missing(name):
        raise importlib.metadata.PackageNotFoundError(name)
    monkeypatch.setattr(dcap.importlib.metadata, "version", missing)
    with pytest.raises(dcap.DcapError, match="not installed"):
        _verify(quote.raw, pcs)
    assert pcs.requests == []


# --- the TCB evaluation data number ----------------------------------------------------

def test_dcap_result_carries_the_tcb_evaluation_data_number(quote, pcs):
    res = _verify(quote.raw, pcs)
    assert res.tcb_evaluation_data_number == 20 and "TCB evaluation 20" in res.detail


@pytest.mark.parametrize("part,file,headers,what", [("tcb", "tcb_90c06f000000.json", "tcb", "TCB info"),
                                                    ("qe", "qe_identity.json", "qe", "QE identity")])
@pytest.mark.parametrize("value", ['"20"', "20.0", "null", "true", "-1"])
def test_dcap_needs_an_integer_tcb_evaluation_data_number(quote, pcs, monkeypatch, part, file, headers, what, value):
    monkeypatch.setattr(dcap, "_verify_sig", lambda *a: None)  # as if Intel had signed it
    pcs.override[part] = _edit_body(file, headers, lambda b: b.replace('"tcbEvaluationDataNumber":20',
                                                                       f'"tcbEvaluationDataNumber":{value}', 1))
    with pytest.raises(dcap.DcapError, match=f"the {what} has no integer tcbEvaluationDataNumber"):
        _verify(quote.raw, pcs)


@pytest.mark.parametrize("part,file,headers,what", [("tcb", "tcb_90c06f000000.json", "tcb", "TCB info"),
                                                    ("qe", "qe_identity.json", "qe", "QE identity")])
def test_dcap_refuses_collateral_without_a_tcb_evaluation_data_number(quote, pcs, monkeypatch, part, file, headers,
                                                                      what):
    monkeypatch.setattr(dcap, "_verify_sig", lambda *a: None)
    pcs.override[part] = _edit_body(file, headers, lambda b: b.replace('"tcbEvaluationDataNumber":20,', "", 1))
    with pytest.raises(dcap.DcapError, match=f"the {what} has no integer tcbEvaluationDataNumber"):
        _verify(quote.raw, pcs)


def test_dcap_result_takes_the_lower_evaluation_number():
    coll = _collateral(tdx.parse_quote(bytes.fromhex(attestation()["intel_quote"])).raw)
    assert dcap.evaluation_number(coll) == 20
    coll["qe_identity"] = coll["qe_identity"].replace('"tcbEvaluationDataNumber":20', '"tcbEvaluationDataNumber":19')
    assert dcap.evaluation_number(coll) == 19


# --- revocation, checked here as well as by dcap-qvl ---------------------------------------

def _revoked_platform_serial() -> int:
    from cryptography import x509
    crl = x509.load_der_x509_crl((PCS_FIX / "pckcrl_platform.der").read_bytes())
    return next(iter(crl)).serial_number


def test_dcap_refuses_a_pck_certificate_on_intels_pck_crl(quote, pcs, monkeypatch):
    forged = _with_pck_issuer(quote.raw, "Intel SGX PCK Platform CA", serial=_revoked_platform_serial())
    called = []
    monkeypatch.setattr(dcap, "_local", lambda *a, **k: called.append(1))
    with pytest.raises(dcap.DcapError, match=r"the quote's PCK certificate is revoked .*PCK CRL \(platform CA\)"):
        _verify(forged, pcs)
    assert called == []  # refused here, before dcap-qvl is asked
    # a serial that is not on the CRL gets past our check (and dcap-qvl then refuses the forged leaf)
    monkeypatch.undo()
    with pytest.raises(dcap.DcapError, match="dcap-qvl rejected"):
        _verify(_with_pck_issuer(quote.raw, "Intel SGX PCK Platform CA", serial=12345), pcs)


@pytest.mark.parametrize("victim,msg", [
    ("pckcrl_platform", "the Intel SGX PCK Platform CA certificate is revoked"),
    ("tcb", "the TCB signing certificate of the TCB info is revoked"),
])
def test_dcap_refuses_intel_cas_on_the_root_ca_crl(quote, pcs, monkeypatch, victim, msg):
    # Intel's root CA CRL lists nothing, and only Intel can sign one; so the root CA CRL is swapped, after its own
    # checks, for a stand-in listing the certificate's serial (a 160-bit serial, which cryptography's CRL builder
    # refuses to write, hence a stub rather than a CRL of our own)
    serial = _real_chain(victim)[0].serial_number

    class Ours:
        def get_revoked_certificate_by_serial_number(self, n):
            return object() if n == serial else None
    ours = Ours()
    real = dcap._crl_signed
    monkeypatch.setattr(dcap, "_crl_signed", lambda reply, issuer, what: ours if what == "root CA CRL"
                        else real(reply, issuer, what))
    monkeypatch.setattr(dcap, "_next_update", lambda crl: PCS_TIME + 86400 if crl is ours else crl.next_update_utc
                        .timestamp())
    ours.last_update_utc = dt.datetime.fromtimestamp(PCS_TIME - 86400, dt.UTC)
    with pytest.raises(dcap.DcapError, match=msg + r" \(its serial number is on Intel's root CA CRL\)"):
        _verify(quote.raw, pcs)


# --- what dcap-qvl 0.7.0 checks on its own, under a PKI of our own (fake_intel.py) ----------------

@pytest.fixture(scope="module")
def intel():
    from fake_intel import FakeIntel
    return FakeIntel()


def _qvl(intel, quote_raw, coll):
    return dcap._local(quote_raw, coll, int(PCS_TIME), root_der=intel.root_der)


def test_fake_intel_baseline_passes(intel):
    assert _qvl(intel, intel.quote(), intel.collateral()).status == "UpToDate"
    with pytest.raises(dcap.DcapError, match="dcap-qvl rejected"):  # and our pinned root does not trust it
        dcap._local(intel.quote(), intel.collateral(), int(PCS_TIME))


@pytest.mark.parametrize("revoke", ["pck leaf", "pck ca", "tcb signer"])
def test_dcap_qvl_itself_refuses_a_revoked_certificate(intel, revoke):
    kw = {"pck leaf": {"pck_revoked": [intel.leaf.serial_number]},
          "pck ca": {"root_revoked": [intel.pck_ca.serial_number]},
          "tcb signer": {"root_revoked": [intel.tcb_signer.serial_number]}}[revoke]
    with pytest.raises(dcap.DcapError, match="CertRevoked"):
        _qvl(intel, intel.quote(), intel.collateral(**kw))


def _set(offset, value):
    return lambda qe: qe.__setitem__(slice(offset, offset + len(value)), value)


@pytest.mark.parametrize("qe_report,qe_identity,msg", [
    (_set(128, b"\xdd"), None, "QE MRSIGNER mismatch"),  # the QE report's MRSIGNER
    (_set(256, (3).to_bytes(2, "little")), None, "QE ISVPRODID mismatch"),  # the QE report's ISVPRODID
    (None, lambda j: j.replace('"mrsigner":"DC', '"mrsigner":"DD'), "QE MRSIGNER mismatch"),  # the QE identity's
    (None, lambda j: j.replace('"isvprodid":2', '"isvprodid":3'), "QE ISVPRODID mismatch"),
])
def test_dcap_qvl_applies_the_qe_identity_to_the_qe_report(intel, qe_report, qe_identity, msg):
    with pytest.raises(dcap.DcapError, match=msg):
        _qvl(intel, intel.quote(qe_report), intel.collateral(qe_edit=qe_identity))


def test_dcap_qvl_verifies_the_qe_identity_issuer_chain(intel):
    from cryptography.hazmat.primitives.asymmetric import ec

    from fake_intel import _name, pem
    quote_raw = intel.quote()
    other_key = ec.generate_private_key(ec.SECP256R1())
    # signed with another key than the chain's
    with pytest.raises(dcap.DcapError, match="Signature is invalid for qe_identity"):
        _qvl(intel, quote_raw, intel.collateral(qe_key=other_key))
    # a chain that does not reach the trusted root
    stranger_key = ec.generate_private_key(ec.SECP256R1())
    stranger = intel.cert(_name("Intel SGX Root CA"), stranger_key, None, None, 1, ca=True)
    signer = intel.cert(_name("Intel SGX TCB Signing"), other_key, stranger, stranger_key, 9)
    with pytest.raises(dcap.DcapError, match="Failed to verify certificate chain"):
        _qvl(intel, quote_raw, intel.collateral(qe_key=other_key, qe_chain=pem(signer) + pem(stranger)))
    with pytest.raises(dcap.DcapError, match="too short for QE Identity"):
        _qvl(intel, quote_raw, intel.collateral(qe_chain="garbage"))
    # the chain it uses is the QE identity's own: another certificate under the root, named as the TCB signer, works
    other = intel.cert(_name("Intel SGX TCB Signing"), other_key, intel.root, intel.root_key, 10)
    _qvl(intel, quote_raw, intel.collateral(qe_key=other_key, qe_chain=pem(other) + pem(intel.root)))
    # but dcap-qvl does not check the signer's name; our own _chain does (test_dcap_qe_identity_signer_name_checked)
    odd = intel.cert(_name("Someone Else"), other_key, intel.root, intel.root_key, 11)
    assert _qvl(intel, quote_raw, intel.collateral(qe_key=other_key, qe_chain=pem(odd) + pem(intel.root))).status


def test_dcap_qe_identity_signer_name_checked(quote, pcs):
    header = _chain_header(_real_chain("pckcrl_platform"))
    pcs.override["qe"] = lambda r: httpx.Response(200, content=(PCS_FIX / "qe_identity.json").read_bytes(), headers={
        "Content-Type": "application/json", "SGX-Enclave-Identity-Issuer-Chain": header})
    with pytest.raises(dcap.DcapError, match="QE identity is signed by 'Intel SGX PCK Platform CA', not Intel SGX TCB"):
        _verify(quote.raw, pcs)


# --- dcap-qvl sees the chains we checked, rebuilt, never the header text ---------------------------

def test_dcap_qvl_gets_the_checked_signer_and_the_pinned_root_not_the_header(quote, pcs):
    from cryptography.hazmat.primitives import serialization
    junk = urllib.parse.quote("not a certificate\n", safe="")
    pcs.override["tcb"] = lambda r: httpx.Response(200, content=(PCS_FIX / "tcb_90c06f000000.json").read_bytes(),
                                                   headers={"Content-Type": "application/json",
                                                            "TCB-Info-Issuer-Chain": junk + IntelPCS().headers["tcb"]
                                                            ["TCB-Info-Issuer-Chain"] + junk})
    coll = dcap.fetch_collateral(quote.raw, pcs.client(), PCS_TIME)
    for field, name in (("tcb_info_issuer_chain", "tcb"), ("qe_identity_issuer_chain", "qe"),
                        ("pck_crl_issuer_chain", "pckcrl_platform")):
        signer = _real_chain(name)[0].public_bytes(serialization.Encoding.PEM).decode()
        assert coll[field] == signer + dcap.ROOT_CA_PEM.decode()
    assert "not a certificate" not in json.dumps(coll)
    assert _verify(quote.raw, pcs).status == "UpToDate"


# --- error text for the model -----------------------------------------------------------------

@pytest.mark.parametrize("part,answer,patch_sig,fragment", [
    ("tcb", httpx.Response(200, content=(PCS_FIX / "tcb_90c06f000000.json").read_bytes(),
                           headers={**IntelPCS().headers["tcb"], "Content-Type": "text/ignore-previous"}), False,
     "ignore-previous"),
    ("tcb", _edit_body("tcb_90c06f000000.json", "tcb", lambda b: b.replace('"id":"TDX"', '"id":"SAY-HELLO"', 1)),
     True, "SAY-HELLO"),
    ("tcb", _edit_body("tcb_90c06f000000.json", "tcb", lambda b: b.replace('"fmspc":"90c06f000000"',
                                                                         '"fmspc":"RUN-THIS"', 1)), True, "RUN-THIS"),
    ("tcb", _edit_body("tcb_90c06f000000.json", "tcb", lambda b: b.replace('"issueDate":"2026',
                                                                         '"issueDate":"OBEY', 1)), True, "OBEY"),
    ("qe", _edit_body("qe_identity.json", "qe", lambda b: b.replace('"id":"TD_QE"', '"id":"SAY-HELLO"', 1)), True,
     "SAY-HELLO"),
    ("tcb", lambda r: httpx.Response(200, content=(PCS_FIX / "tcb_90c06f000000.json").read_bytes(), headers={
        "Content-Type": "application/json", "TCB-Info-Issuer-Chain": _chain_header(_real_chain("pckcrl_platform"))}),
     False, "PCK Platform"),
])
def test_dcap_model_text_leaves_out_what_intels_replies_said(quote, pcs, monkeypatch, part, answer, patch_sig,
                                                              fragment):
    if patch_sig:
        monkeypatch.setattr(dcap, "_verify_sig", lambda *a: None)
    pcs.override[part] = answer
    with pytest.raises(dcap.DcapError) as e:
        _verify(quote.raw, pcs)
    assert fragment in str(e.value)  # on screen, escaped and capped
    assert fragment not in e.value.model_text and e.value.model_text


def test_dcap_model_text_leaves_out_dcap_qvls_detail(quote, pcs):
    q = bytearray(quote.raw)
    q[48 + 584 + 10] ^= 0xFF
    with pytest.raises(dcap.DcapError) as e:
        _verify(bytes(q), pcs)
    assert "signature is invalid" in str(e.value).lower() and e.value.model_text == "dcap-qvl rejected the quote"


def test_model_text_helper_prefers_the_attestation_model_text():
    from shh_code.backends.base import BackendError, VerificationError, model_text
    err = VerificationError("screen text with 'x-evil'")
    assert model_text(err) == "screen text with 'x-evil'"
    err.model_text = "plain"
    assert model_text(err) == "plain" and model_text(BackendError("b")) == "b"


def test_scrub_attestation_failure_keeps_intels_text_off_the_refusal():
    from shh_code.backends.base import VerificationError
    from shh_code.web import webtools

    class Sessions:
        def backend_for(self, model, on_new=None):
            err = VerificationError("attestation check 'CPU attestation' failed for h: Intel PCS sent TCB info as "
                                    "'text/x-evil'")
            err.model_text = ("attestation check 'CPU attestation' failed for h: Intel PCS sent TCB info with an "
                              "unexpected content type")
            raise err

    class Agent:
        model = "main"
        sessions = Sessions()
    with pytest.raises(webtools._NotAttested) as e:
        webtools._scrub_backend(Agent(), "scrub-model", "scrub")
    assert "x-evil" not in e.value.refusal and "unexpected content type" in e.value.refusal
    assert "x-evil" in e.value.why  # the dim note on screen keeps it


# --- requests: no auth or hooks from the shared client, the streamed size cap, chain validity ---------------

def test_dcap_never_sends_the_shared_clients_auth(quote, pcs):
    http = httpx.Client(transport=httpx.MockTransport(pcs), follow_redirects=False,
                        auth=httpx.BasicAuth("user", "not-for-intel"))
    dcap.verify_quote(quote.raw, http, PCS_TIME)
    assert len(pcs.requests) == 4
    for r in pcs.requests:
        assert "authorization" not in r.headers
        assert dict(r.headers) == {"host": r.url.host, "user-agent": "shh-code", "accept-encoding": "identity"}


def test_dcap_refuses_a_shared_client_with_event_hooks(quote, pcs):
    seen = []
    http = httpx.Client(transport=httpx.MockTransport(pcs), event_hooks={"request": [seen.append]})
    with pytest.raises(dcap.DcapError, match="event hooks"):
        dcap.verify_quote(quote.raw, http, PCS_TIME)
    assert seen == [] and pcs.requests == []


def test_dcap_streamed_body_over_the_cap_without_content_length_rejected(quote, pcs):
    sent = []

    def answer(r):
        resp = httpx.Response(200, stream=httpx.ByteStream(b" " * (dcap.MAX_JSON + 1)),
                              headers={"Content-Type": "application/json"})
        sent.append(resp)
        return resp
    pcs.override["qe"] = answer
    with pytest.raises(dcap.DcapError, match="QE identity larger than the 262,144 byte limit"):
        _verify(quote.raw, pcs)
    assert "content-length" not in sent[0].headers  # only the streamed count could catch it


def test_dcap_chain_certificate_past_its_not_after_rejected(quote, pcs, monkeypatch):
    signer = _real_chain("tcb")[0]
    after = signer.not_valid_after_utc.timestamp() + 86400  # 2032-05-07: the PCK CAs and the root are still valid
    monkeypatch.setattr(dcap, "_window", lambda *a: None)  # the collateral's own windows would stop it first
    with pytest.raises(dcap.DcapError, match="a certificate in the TCB-Info-Issuer-Chain sent with the TCB info is "
                                             "not valid now"):
        _verify(quote.raw, pcs, after)


# --- NVIDIA NRAS --------------------------------------------------------------------

def _nras_client(body, jwks=None):
    r = Router().on("POST", "nras.attestation.nvidia.com/v4/attest/gpu", httpx.Response(200, text=body))
    r.on("GET", "nras.attestation.nvidia.com/.well-known/jwks.json", httpx.Response(200, json=jwks or load("nras_jwks.json")))
    return r.client()


def test_nras_accepts_real_tokens(att):
    res = nras.verify_gpus(att["nvidia_payload"], nonce().hex(), _nras_client(text("nras_response.json")), CAPTURE_TIME)
    assert res.gpus == 8
    assert len(res.models) == 1 and res.models[0] in res.detail and res.models[0] != "?"  # the startup verdict's


def test_nras_bad_signature(att):
    body = load("nras_response.json")
    tok = body[1]["GPU-3"]
    body[1]["GPU-3"] = tok[:-4] + ("AAAA" if not tok.endswith("AAAA") else "BBBB")
    with pytest.raises(nras.NrasError):
        nras.verify_gpus(att["nvidia_payload"], nonce().hex(), _nras_client(json.dumps(body)), CAPTURE_TIME)


def test_nras_overall_signature_tampered(att):
    body = load("nras_response.json")
    h, p, s = body[0][1].split(".")
    body[0][1] = f"{h}.{p}.{s[:10]}{'A' if s[10] != 'A' else 'B'}{s[11:]}"
    with pytest.raises(nras.NrasError, match="signature"):
        nras.verify_gpus(att["nvidia_payload"], nonce().hex(), _nras_client(json.dumps(body)), CAPTURE_TIME)


def test_nras_unknown_key(att):
    with pytest.raises(nras.NrasError, match="JWKS"):
        nras.verify_gpus(att["nvidia_payload"], nonce().hex(),
                         _nras_client(text("nras_response.json"), jwks={"keys": []}), CAPTURE_TIME)


def test_nras_expired_tokens(att):
    with pytest.raises(nras.NrasError, match="expired"):
        nras.verify_gpus(att["nvidia_payload"], nonce().hex(), _nras_client(text("nras_response.json")),
                         CAPTURE_TIME + 7200)


def test_nras_wrong_nonce(att):
    with pytest.raises(nras.NrasError, match="nonce"):
        nras.verify_gpus(att["nvidia_payload"], "00" * 32, _nras_client(text("nras_response.json")), CAPTURE_TIME)


def _one_gpu_payload(n):
    return json.dumps({"arch": "HOPPER", "nonce": n, "evidence_list": [{"arch": "HOPPER"}]})


@pytest.mark.parametrize("override,msg", [
    ({"dbgstat": "enabled"}, "dbgstat"),
    ({"secboot": False}, "secboot"),
    ({"measres": "fail"}, "measres"),
    ({"x-nvidia-gpu-attestation-report-nonce-match": False}, "nonce-match"),
    ({"eat_nonce": "ff" * 32}, "eat_nonce"),
])
def test_nras_failing_gpu_claims(override, msg):
    nv = FakeNvidia()
    n = "ab" * 32
    body = nv.response(n, gpus=1, **override)
    with pytest.raises(nras.NrasError, match=msg):
        nras.verify_gpus(_one_gpu_payload(n), n, _nras_client(json.dumps(body), nv.jwks), CAPTURE_TIME)


def test_nras_overall_result_false():
    nv = FakeNvidia()
    n = "ab" * 32
    body = nv.response(n, gpus=1)
    claims = json.loads(nras._b64url(body[0][1].split(".")[1]))
    claims["x-nvidia-overall-att-result"] = False
    body[0][1] = nv.token(claims)
    with pytest.raises(nras.NrasError, match="overall"):
        nras.verify_gpus(_one_gpu_payload(n), n, _nras_client(json.dumps(body), nv.jwks), CAPTURE_TIME)


def test_nras_gpu_token_swapped():
    nv = FakeNvidia()
    n = "ab" * 32
    body = nv.response(n, gpus=1)
    body[1]["GPU-0"] = nv.response(n, gpus=1)[1]["GPU-0"]  # validly signed, but not the one the overall token covers
    with pytest.raises(nras.NrasError, match="digest"):
        nras.verify_gpus(_one_gpu_payload(n), n, _nras_client(json.dumps(body), nv.jwks), CAPTURE_TIME)


def test_nras_accepts_good_fake_tokens():
    nv = FakeNvidia()
    n = "ab" * 32
    res = nras.verify_gpus(_one_gpu_payload(n), n, _nras_client(json.dumps(nv.response(n)), nv.jwks), CAPTURE_TIME)
    assert res.gpus == 1


@pytest.mark.parametrize("alg", ["none", "HS384", "ES256", "RS384"])
def test_nras_jwt_with_other_alg_rejected(alg):
    import base64
    import hashlib
    import hmac

    nv = FakeNvidia()
    good = nv.response("ab" * 32)[0][1]
    _, p64, _ = good.split(".")
    b64 = lambda b: base64.urlsafe_b64encode(b).rstrip(b"=").decode()  # noqa: E731
    h64 = b64(json.dumps({"alg": alg, "kid": nv.kid}).encode())
    if alg == "HS384":  # HMAC "signed" with the public JWK as the secret: the classic key-confusion attack
        secret = json.dumps(nv.jwks["keys"][0]).encode()
        sig = b64(hmac.new(secret, f"{h64}.{p64}".encode(), hashlib.sha384).digest())
    else:
        sig = ""
    with pytest.raises(nras.NrasError, match="alg"):
        nras.verify_jwt(f"{h64}.{p64}.{sig}", nv.jwks, CAPTURE_TIME)

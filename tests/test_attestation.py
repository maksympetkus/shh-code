"""Attestation building blocks shared by the Tinfoil path (TDX quote parsing, DCAP, NVIDIA NRAS) against real
captured evidence (see tdx_fixtures.py)."""
import json
import sys

import httpx
import pytest

from shh_code.attestation import dcap, nras, tdx
from tdx_fixtures import CAPTURE_TIME, FakeNvidia, Router, attestation, load, nonce, text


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


# --- DCAP ---------------------------------------------------------------------------

def _phala_router(answer):
    return Router().on("POST", "cloud-api.phala.network/api/v1/attestations/verify", answer).client()


def test_dcap_local_accepts_real_quote(quote):
    res = dcap.verify_quote(quote.raw, _phala_router(httpx.Response(200, json=load("phala_verify.json"))), CAPTURE_TIME)
    assert res.method == "local dcap-qvl" and res.status == "UpToDate"


def test_dcap_tampered_quote_rejected_even_if_phala_says_ok(quote):
    q = bytearray(quote.raw)
    q[48 + 520 + 40] ^= 1  # flip a report_data byte
    with pytest.raises(dcap.DcapError, match="dcap-qvl rejected"):
        dcap.verify_quote(bytes(q), _phala_router(httpx.Response(200, json=load("phala_verify.json"))), CAPTURE_TIME)


def test_dcap_expired_collateral_rejected(quote):
    with pytest.raises(dcap.DcapError):
        dcap.verify_quote(quote.raw, _phala_router(httpx.Response(200, json=load("phala_verify.json"))),
                          CAPTURE_TIME + 90 * 86400)


def _no_dcap_qvl(monkeypatch):
    monkeypatch.setitem(sys.modules, "dcap_qvl", None)  # makes "import dcap_qvl" raise ImportError


def _phala_answer(collateral=False, **quote_fields):
    answer = load("phala_verify.json")
    if not collateral:
        del answer["quote_collateral"]
    answer["quote"].update(quote_fields)
    return answer


def test_dcap_never_takes_phalas_verdict_without_dcap_qvl(quote, monkeypatch):
    _no_dcap_qvl(monkeypatch)
    answer = _phala_answer(tcb_status="UpToDate")
    with pytest.raises(dcap.DcapError, match="never accepts a remote verdict"):
        dcap.verify_quote(quote.raw, _phala_router(httpx.Response(200, json=answer)), CAPTURE_TIME)


def test_dcap_collateral_stripped_rejected_even_if_phala_says_verified(quote):
    answer = _phala_answer(tcb_status="UpToDate")
    assert answer["success"] is True and answer["quote"]["verified"] is True
    with pytest.raises(dcap.DcapError, match="no DCAP collateral"):
        dcap.verify_quote(quote.raw, _phala_router(httpx.Response(200, json=answer)), CAPTURE_TIME)
    answer["quote_collateral"] = {}
    with pytest.raises(dcap.DcapError, match="no DCAP collateral"):
        dcap.verify_quote(quote.raw, _phala_router(httpx.Response(200, json=answer)), CAPTURE_TIME)


@pytest.mark.parametrize("mutate", [
    lambda c: c.pop("tcb_info"),                                    # missing field
    lambda c: c.update(pck_crl="zz"),                               # undecodable CRL
    lambda c: c.update(qe_identity="{}"),                           # empty QE identity
    lambda c: c.update(tcb_info=c["tcb_info"].replace("UpToDate", "UpToDatX", 1)),  # unparseable TCB info
    lambda c: c.update(tcb_info_signature="00" * 64),               # bad Intel signature on TCB info
    lambda c: c.update(tcb_info=c["tcb_info"].replace('"tcbLevels"', '"tcbLevels" ', 1)),  # edited, sig no longer matches
])
def test_dcap_malformed_collateral_rejected(quote, mutate):
    answer = load("phala_verify.json")
    mutate(answer["quote_collateral"])
    with pytest.raises(dcap.DcapError, match="dcap-qvl rejected"):
        dcap.verify_quote(quote.raw, _phala_router(httpx.Response(200, json=answer)), CAPTURE_TIME)


@pytest.mark.parametrize("exc", [ValueError("bad sig"), RuntimeError("x"), TypeError("x"), KeyError("x"),
                                 BaseException("pyo3 panic stand-in")])
def test_dcap_tampered_quote_rejected_regardless_of_exception_type(quote, monkeypatch, exc):
    import dcap_qvl

    def boom(*a, **k):
        raise exc
    monkeypatch.setattr(dcap_qvl, "verify", boom)
    with pytest.raises(dcap.DcapError, match="dcap-qvl rejected"):
        dcap.verify_quote(quote.raw, _phala_router(httpx.Response(200, json=load("phala_verify.json"))), CAPTURE_TIME)


def test_dcap_tampered_signature_rejected(quote):
    q = bytearray(quote.raw)
    q[48 + 584 + 10] ^= 0xFF  # inside the quote signature
    with pytest.raises(dcap.DcapError, match="signature is invalid"):
        dcap.verify_quote(bytes(q), _phala_router(httpx.Response(200, json=load("phala_verify.json"))), CAPTURE_TIME)


def test_dcap_rejects_when_phala_unavailable(quote):
    with pytest.raises(dcap.DcapError, match="couldn.t reach the Phala verifier"):
        dcap.verify_quote(quote.raw, _phala_router(httpx.ConnectError("down")), CAPTURE_TIME)
    with pytest.raises(dcap.DcapError, match="HTTP 503"):
        dcap.verify_quote(quote.raw, _phala_router(httpx.Response(503)), CAPTURE_TIME)


# --- NVIDIA NRAS --------------------------------------------------------------------

def _nras_client(body, jwks=None):
    r = Router().on("POST", "nras.attestation.nvidia.com/v3/attest/gpu", httpx.Response(200, text=body))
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

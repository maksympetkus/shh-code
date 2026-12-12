"""The optional post-quantum "hpke-pq" key in Tinfoil's crypto material (tinfoil-go verify/document, 2026-12).

The fixture v3_snp_glm_hpke_pq.json is a live attestation captured from glm-5-3-inf19-0 on 2026-12-11 with a random
nonce (v3_snp_glm_hpke_pq.nonce): the first document seen with the key set {tls, hpke, hpke-pq}, on Blackwell GPUs
whose evidence carries NVIDIA's NVDAOD opaque data. It holds public attestation material only. Edited key sets are
built on the TDX capture, whose REPORT_DATA can be rebound because its DCAP check is faked."""
from __future__ import annotations

import base64
import datetime as dt
import hashlib
import json

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import mlkem, x25519

import test_config_layout as tcl
import test_tinfoil_attestation as ta
from shh_code.attestation import gpuopaque, tinfoil as tfa

CAPTURED = dt.datetime(2026, 12, 11, 23, 50, tzinfo=dt.UTC).timestamp()
RAW = (serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def xwing_public_hex() -> str:
    ek = mlkem.MLKEM768PrivateKey.generate().public_key().public_bytes(*RAW)
    return (ek + x25519.X25519PrivateKey.generate().public_key().public_bytes(*RAW)).hex()


def set_coefficient(key_hex: str, i: int, value: int) -> str:
    """The key with ML-KEM coefficient i (12 bits, packed two per three bytes) set to value."""
    b, j = bytearray.fromhex(key_hex), (i // 2) * 3
    if i % 2 == 0:
        b[j], b[j + 1] = value & 0xFF, (b[j + 1] & 0xF0) | (value >> 8)
    else:
        b[j + 1], b[j + 2] = (b[j + 1] & 0x0F) | ((value & 0xF) << 4), value >> 4
    return b.hex()


def tdx_with(edit):
    """The TDX capture with its crypto_material items edited by `edit` and REPORT_DATA rebound."""
    doc, nonce = ta.load("v3_tdx_deepseek")
    cm = json.loads(base64.b64decode(doc["crypto_material"]))
    edit(cm["items"])
    ta.rebind_tdx(doc, nonce, cm=json.dumps(cm).encode())
    return doc, nonce


def add_pq(data=None, fmt=tfa.HPKE_PQ_KEY_FORMAT):
    def edit(items):
        items.append({"id": "hpke-pq", "format": fmt, "data": data if data is not None else xwing_public_hex()})
    return edit


def verify_tdx(doc, nonce):
    return tfa.verify_document(doc, nonce, "h.example", ta.DEEPSEEK, ta.services(doc))


# --- the live document --------------------------------------------------------------------------------------------

def test_the_live_glm_document_attests_its_post_quantum_key():
    doc, nonce = tcl.load("v3_snp_glm_hpke_pq")
    cm = json.loads(base64.b64decode(doc["crypto_material"]))
    assert sorted(i["id"] for i in cm["items"]) == ["hpke", "hpke-pq", "tls"]
    pq = next(i["data"] for i in cm["items"] if i["id"] == "hpke-pq")
    v = tcl.verify(doc, nonce, svc=tcl.services(doc, now=CAPTURED))  # its v0.0.16 config passes (test_worker_ids.py)
    checks = {c.name: c for c in v.checks}
    assert all(c.ok for c in v.checks) and v.tag == "v0.0.16"
    keys = checks["attested keys"].detail
    assert "HPKE X25519" in keys and "post-quantum MLKEM768-X25519" in keys and "not used yet" in keys
    assert "FIPS 203 key check passed" in keys
    assert hashlib.sha256(bytes.fromhex(pq)).hexdigest()[:16] in keys
    # Blackwell GPUs, NVDAOD opaque data: the mode is still read from the signed evidence
    assert checks["GPUs in an accepted confidential mode"].detail.startswith("confidential computing: multi-GPU (MPT)")


def test_its_pq_key_passes_the_fips_203_check():
    doc, _ = tcl.load("v3_snp_glm_hpke_pq")
    cm = json.loads(base64.b64decode(doc["crypto_material"]))
    item = next(i for i in cm["items"] if i["id"] == "hpke-pq")
    assert item["format"] == tfa.HPKE_PQ_KEY_FORMAT
    raw, fips = tfa.mlkem768_x25519_key(item["data"], "hpke-pq key")
    assert (len(raw), fips) == (1216, True)


def test_without_ml_kem_in_cryptography_only_format_and_size_are_checked(monkeypatch):
    import builtins
    real = builtins.__import__

    def no_mlkem(name, *a, **kw):
        if name.endswith("asymmetric") and a and a[2] and "mlkem" in a[2]:
            raise ImportError("no ML-KEM")
        return real(name, *a, **kw)
    monkeypatch.setattr(builtins, "__import__", no_mlkem)
    raw, fips = tfa.mlkem768_x25519_key(set_coefficient(xwing_public_hex(), 0, 3329), "hpke-pq key")
    assert (len(raw), fips) == (1216, False)
    with pytest.raises(ValueError, match="not 1216 bytes"):
        tfa.mlkem768_x25519_key("ab" * 1215, "hpke-pq key")


# --- key sets -----------------------------------------------------------------------------------------------------

def test_the_two_key_set_still_passes_and_records_no_pq_key():
    doc, nonce = ta.load("v3_tdx_deepseek")
    v = verify_tdx(doc, nonce)
    assert v.hpke_pq_fingerprint == ""
    assert "post-quantum" not in next(c.detail for c in v.checks if c.name == "attested keys")


def test_the_three_key_set_passes_and_records_the_pq_fingerprint():
    key = xwing_public_hex()
    doc, nonce = tdx_with(add_pq(key))
    v = verify_tdx(doc, nonce)
    assert all(c.ok for c in v.checks)
    assert v.hpke_pq_fingerprint == hashlib.sha256(bytes.fromhex(key)).hexdigest()
    assert v.hpke_key != v.hpke_pq_fingerprint  # sealing stays on the X25519 key
    assert len(bytes.fromhex(v.hpke_key)) == 32


@pytest.mark.parametrize("fmt", [tfa.HPKE_KEY_FORMAT, "https://tinfoil.sh/key/mlkem768-x25519-hpke/v2", "", None])
def test_a_pq_key_in_any_other_format_is_refused(fmt):
    doc, nonce = tdx_with(add_pq(fmt=fmt))
    ta.expect_fail(doc, nonce, ta.DEEPSEEK, ta.services(doc), "attested keys", "hpke-pq key in an unexpected format")


@pytest.mark.parametrize("data", ["ab" * 1215, "ab" * 1217, "AB" * 1216, "zz" * 1216, "", 7])
def test_a_pq_key_of_the_wrong_size_or_encoding_is_refused(data):
    doc, nonce = tdx_with(add_pq(data))
    ta.expect_fail(doc, nonce, ta.DEEPSEEK, ta.services(doc), "attested keys", "is not 1216 bytes of lowercase hex")


@pytest.mark.parametrize("i", [0, 1, 383, 767])
def test_a_pq_key_failing_the_fips_203_check_is_refused_not_skipped(i):
    doc, nonce = tdx_with(add_pq(set_coefficient(xwing_public_hex(), i, 3329)))
    with pytest.raises(tfa.AttestationFailed) as e:
        verify_tdx(doc, nonce)
    assert not isinstance(e.value, (tfa.HostNotAccepted, tfa.UnsupportedLayout))
    assert "hpke-pq key fails the FIPS 203 encapsulation key check" in str(e.value)


def test_the_largest_valid_coefficient_passes():
    doc, nonce = tdx_with(add_pq(set_coefficient(xwing_public_hex(), 5, 3328)))
    assert verify_tdx(doc, nonce).hpke_pq_fingerprint


@pytest.mark.parametrize("edit, got", [
    (lambda items: items.append({"id": "escrow", "format": tfa.HPKE_KEY_FORMAT, "data": "ab" * 32}),
     "['escrow', 'hpke', 'tls']"),
    (lambda items: (add_pq()(items), items.append({"id": "hpke-pq2", "format": tfa.HPKE_PQ_KEY_FORMAT,
                                                   "data": xwing_public_hex()})),
     "['hpke', 'hpke-pq', 'hpke-pq2', 'tls']"),
    (lambda items: items.__setitem__(slice(None), [i for i in items if i["id"] != "hpke"] +
                                     [{"id": "hpke-pq", "format": tfa.HPKE_PQ_KEY_FORMAT, "data": xwing_public_hex()}]),
     "['hpke-pq', 'tls']"),
    (lambda items: items.__setitem__(slice(None), [i for i in items if i["id"] != "tls"]), "['hpke']"),
])
def test_any_other_key_set_is_refused(edit, got):
    doc, nonce = tdx_with(edit)
    ta.expect_fail(doc, nonce, ta.DEEPSEEK, ta.services(doc), "attested keys",
                   f"expected a tls and an hpke key, and at most an hpke-pq key besides, got {got}")


def test_a_repeated_pq_key_is_refused():
    doc, nonce = tdx_with(lambda items: (add_pq()(items), add_pq()(items)))
    ta.expect_fail(doc, nonce, ta.DEEPSEEK, ta.services(doc), "attested keys", "duplicate hpke-pq key")


# --- an hpke key in the post-quantum format only -----------------------------------------------------------------

def mlkem_only_hpke(items):
    next(i for i in items if i["id"] == "hpke").update(format=tfa.HPKE_PQ_KEY_FORMAT, data=xwing_public_hex())


def test_an_hpke_key_in_the_mlkem_format_only_skips_the_host():
    doc, nonce = tdx_with(mlkem_only_hpke)
    with pytest.raises(tfa.UnsupportedLayout) as e:
        verify_tdx(doc, nonce)
    assert e.value.reason == tfa.PQ_ONLY_SKIP_REASON == "post-quantum-only HPKE key, not supported yet"
    assert e.value.host == "h.example" and tfa.LAYOUT_UNSUPPORTED in str(e.value)
    assert [c.name for c in e.value.checks] == ["document format and nonce", "REPORT_DATA binding", "attested keys"]
    assert "MLKEM768-X25519 only" in e.value.checks[-1].detail


def test_the_skip_also_applies_alongside_a_pq_key():
    doc, nonce = tdx_with(lambda items: (mlkem_only_hpke(items), add_pq()(items)))
    with pytest.raises(tfa.UnsupportedLayout):
        verify_tdx(doc, nonce)


def test_a_malformed_mlkem_hpke_key_is_a_failure_not_a_skip():
    def edit(items):
        next(i for i in items if i["id"] == "hpke").update(format=tfa.HPKE_PQ_KEY_FORMAT, data="ab" * 32)
    doc, nonce = tdx_with(edit)
    with pytest.raises(tfa.AttestationFailed) as e:
        verify_tdx(doc, nonce)
    assert not isinstance(e.value, tfa.UnsupportedLayout)
    assert "hpke key is not 1216 bytes" in str(e.value)


def test_the_backend_skips_such_a_host_with_the_reason(monkeypatch):
    import test_new_layout as tnl

    def verify(doc, nonce, host, spec, svc):
        if host == "a.example":
            raise tfa.UnsupportedLayout(f"{host} uses {tfa.LAYOUT_UNSUPPORTED} (pq only)", [], host,
                                        tfa.PQ_ONLY_SKIP_REASON)
        return tnl.fake_verify(set())(doc, nonce, host, spec, svc)
    b, notes = tnl.backend(monkeypatch, ["a.example", "b.example"], verify)
    report = b.attest("glm-5-3")
    assert any("a.example (post-quantum-only HPKE key, not supported yet)" in line for line in report.summary)
    assert "skipped a.example: post-quantum-only HPKE key, not supported yet" in notes
    assert b.host_cooldown.layout("a.example") == tfa.PQ_ONLY_SKIP_REASON


# --- the report ---------------------------------------------------------------------------------------------------

def test_the_report_names_the_pq_key_as_attested_but_unused(monkeypatch):
    import test_new_layout as tnl

    def verify(doc, nonce, host, spec, svc):
        v = tnl.fake_verify(set())(doc, nonce, host, spec, svc)
        v.hpke_pq_fingerprint = "cd" * 32
        return v
    report = tnl.backend(monkeypatch, ["b.example"], verify)[0].attest("glm-5-3")
    keys = next(line for line in report.summary if line.startswith("keys:"))
    assert keys.endswith("post-quantum key attested, not used yet (sha256 cdcdcdcdcdcdcdcd…)")
    assert report.audit["hpke_pq_fingerprint"] == "cd" * 32


# --- NVDAOD opaque data (Blackwell) ------------------------------------------------------------------------------

def live_evidence():
    doc, _ = tcl.load("v3_snp_glm_hpke_pq")
    de = json.loads(base64.b64decode(doc["device_evidence"]))
    return [it["evidence"]["evidence"] for it in de["items"]]


def opaque_span(raw: bytes) -> tuple[int, int]:
    r = raw[gpuopaque.REQUEST_LEN:]
    start = 8 + int.from_bytes(r[5:8], "little") + 32
    return gpuopaque.REQUEST_LEN + start + 2, int.from_bytes(r[start:start + 2], "little")


def with_opaque(ev: str, opaque: bytes) -> str:
    raw = base64.b64decode(ev)
    at, n = opaque_span(raw)
    out = raw[:at - 2] + len(opaque).to_bytes(2, "little") + opaque + raw[at + n:]
    return base64.b64encode(out).decode()


def opaque_of(ev: str) -> bytes:
    raw = base64.b64decode(ev)
    at, n = opaque_span(raw)
    return raw[at:at + n]


def test_the_live_blackwell_evidence_reads_as_mpt():
    evs = live_evidence()
    assert all(opaque_of(ev).startswith(b"NVDAOD\x00\x00\x02") for ev in evs)
    assert gpuopaque.check_modes(evs) == "multi-GPU (MPT)"
    assert gpuopaque.opaque_fields(base64.b64decode(evs[0]))[36] == b"\x01\x00"


@pytest.mark.parametrize("header, text", [
    (b"NVDAOD\x01\x00\x02\x00\x00\x00", "NVDAOD profile 1"),
    (b"NVDAOD\x00\x00\x03\x00\x00\x00", "NVDAOD version 3"),
    (b"NVDAOD\x00\x00\x00\x00\x00\x00", "NVDAOD version 0"),
])
def test_an_nvdaod_header_shh_cant_read_is_refused(header, text):
    ev = live_evidence()[0]
    bad = with_opaque(ev, header + opaque_of(ev)[12:])
    with pytest.raises(gpuopaque.GpuModeError, match=text):
        gpuopaque.check_modes([bad])


def entry(kind: int, value: bytes, value_type: int = 0x85) -> bytes:
    return kind.to_bytes(2, "little") + value_type.to_bytes(2, "little") + len(value).to_bytes(2, "little") + value


def test_the_nvdaod_version_comes_from_the_header_not_field_34():
    ev = live_evidence()[0]
    head = b"NVDAOD\x00\x00\x02\x00\x00\x00"
    # a legacy version entry saying 0, even twice, is ignored as NVIDIA ignores it
    ok = with_opaque(ev, head + entry(34, b"\x00\x00") + entry(34, b"\x00\x00") + entry(36, b"\x00\x00"))
    assert gpuopaque.check_modes([ok]) == "single-GPU (SPT)"


@pytest.mark.parametrize("body, text", [
    (entry(36, b"\x01\x00") + entry(36, b"\x01\x00"), "appears more than once"),
    (entry(35, b"x"), "no feature-flag"),
    (entry(36, b"\x02\x00"), "PPCIe"),
    (entry(36, b"\x01\x00") + b"\x24\x00\x85", "truncated"),
    (entry(36, b"\x01\x00")[:-1], "truncated"),
])
def test_malformed_or_refused_nvdaod_fields(body, text):
    ev = live_evidence()[0]
    bad = with_opaque(ev, b"NVDAOD\x00\x00\x02\x00\x00\x00" + body)
    with pytest.raises(gpuopaque.GpuModeError, match=text):
        gpuopaque.check_modes([bad])

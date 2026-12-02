"""Offline checks of the Tinfoil v3 attestation verifier.

The fixtures are real attestation documents captured from a glm-5-3 enclave (SEV-SNP) and a
deepseek-v4-1-flash enclave (TDX), with AMD's Turin and Genoa certificate chains. The network
services (Sigstore, GitHub, Intel PCS, NVIDIA NRAS) are replaced by fakes; the SEV-SNP report,
the VCEK chain, the CRL, REPORT_DATA, the measurements and the platform policies are checked for real.
"""
from __future__ import annotations

import base64
import datetime as dt
import hashlib
import json
from pathlib import Path

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from shh_code.attestation import dcap, nras, provenance, tinfoil as tfa

FIX = Path(__file__).parent / "fixtures" / "tinfoil"
NOW = dt.datetime(2026, 10, 6, 12, tzinfo=dt.UTC).timestamp()
# the glm fixture was captured 2026-10-13 from glm-5-3-inf20-0, whose release v0.0.7 runs on 4 GPUs
GLM = tfa.ModelSpec("glm-5-3", "tinfoilsh/confidential-glm5-3-nvfp4", gpus=4)
DEEPSEEK = tfa.ModelSpec("deepseek-v4-1-flash", "tinfoilsh/confidential-deepseek-v4-1-flash", gpus=8)


def load(name):
    doc = json.loads((FIX / f"{name}.json").read_text())
    return doc, bytes.fromhex((FIX / f"{name}.nonce").read_text().strip())


def chain(product):
    return x509.load_pem_x509_certificates((FIX / f"amd_{product.lower()}_chain.pem").read_bytes())


def _utf8(text: str) -> bytes:
    return bytes([0x0C, len(text)]) + text.encode()


def cert_with_san(uri: str, repo_id: str | None = None, owner_id: str | None = None):
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "test")])
    b = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
         .serial_number(1).not_valid_before(dt.datetime(2026, 1, 1)).not_valid_after(dt.datetime(2027, 1, 1))
         .add_extension(x509.SubjectAlternativeName([x509.UniformResourceIdentifier(uri)]), False))
    for oid, value in ((provenance.SOURCE_REPO_ID_OID, repo_id), (provenance.SOURCE_OWNER_ID_OID, owner_id)):
        if value is not None:
            b = b.add_extension(x509.UnrecognizedExtension(x509.ObjectIdentifier(oid), _utf8(value)), False)
    return b.sign(key, hashes.SHA256())


def fake_dsse(san_for=None, ids_for=None):
    """Skips the Sigstore signature check but returns the envelope as signed by the expected workflow
    (for the platform publisher, with its pinned GitHub repository and owner IDs)."""
    def dsse(bundle, repo, tag):
        env = bundle["dsseEnvelope"]
        wf = tfa.PLATFORM_WORKFLOW if repo == tfa.PLATFORM_REPO else "tinfoil-release-publish.yml"
        san = (san_for or {}).get(repo) or f"https://github.com/{repo}/.github/workflows/{wf}@refs/tags/{tag}"
        ids = (tfa.PLATFORM_REPO_ID, tfa.TINFOIL_OWNER_ID) if repo == tfa.PLATFORM_REPO else (tfa.REPO_IDS.get(repo), tfa.TINFOIL_OWNER_ID)
        ids = (ids_for or {}).get(repo, ids)
        return env["payloadType"], base64.b64decode(env["payload"]), cert_with_san(san, *ids)
    return dsse


class FakeKds:
    def __init__(self, product=None):
        self.product = product

    def __call__(self, svc_self, product):
        return tuple(chain(self.product or product))


def services(doc, *, latest=None, platform_latest=None, dsse=None, kds=None, gpus=None, dcap_ok=True, evaluation=20,
             source="api.github.com"):
    tags = {c["data"]["repo"]: c["data"]["tag"] for c in doc["collateral"] if c["id"] == "code"}
    plat = next(c["data"] for c in doc["collateral"] if c["id"] == "platform")

    def latest_release(repo, http):
        assert repo != tfa.PLATFORM_REPO, "platform releases are looked up by latest_platform"
        return provenance.Release(latest or tags[repo], None, source)

    def latest_platform(http, tag):
        return provenance.Release(platform_latest or plat["tag"], plat["digest"], source)
    svc = tfa.Services(
        http=None, now=lambda: NOW, dsse=dsse or fake_dsse(),
        latest_release=latest_release, latest_platform=latest_platform,
        # a plain line's latest comes from its list; here the same answer as the "latest" flag
        # (whatever svc.latest_release a test sets: looked up when asked)
        plain_line_release=lambda repo, like, http: svc.latest_release(repo, http),
        # the release list of the line holds only the latest, so an enclave on anything else runs a withdrawn one
        line_releases=lambda repo, top, http: [provenance.Release(top, None, source)],
        dcap_verify=lambda raw, http, now: dcap.DcapResult("fake dcap", "UpToDate", "quote ok", evaluation) if dcap_ok
        else (_ for _ in ()).throw(dcap.DcapError("quote signature invalid")),
        nras_verify=lambda payload, nonce, http, now, jwks=None: nras.GpuResult(
            gpus if gpus is not None else len(json.loads(payload)["evidence_list"]), "fake NRAS ok"),
    )
    kds = kds or FakeKds()
    svc.amd_chain = lambda product: kds(svc, product)
    svc.amd_crl = lambda product: (FIX / f"amd_{product.lower()}_crl.der").read_bytes()
    return svc


def failing_check(exc):
    return next(c for c in exc.checks if not c.ok)


# --- helpers that build a consistent TDX document around edited content ----------------------

def rebind_tdx(doc, nonce, *, cm=None, de=None):
    """Recompute REPORT_DATA after editing the key or GPU material, and write it into the quote.

    Possible only because the TDX quote signature is checked by the (faked) DCAP service; it lets
    the tests reach the later checks with edited GPU evidence.
    """
    cm = cm if cm is not None else base64.b64decode(doc["crypto_material"])
    de = de if de is not None else base64.b64decode(doc["device_evidence"])
    doc["crypto_material"] = base64.b64encode(cm).decode()
    doc["device_evidence"] = base64.b64encode(de).decode()
    rd = tfa.expected_report_data(nonce, cm, de)
    doc["challenge"]["report_data"] = rd.hex()
    doc["cpu_evidence"]["endorsed"] = {"crypto_material_hash": hashlib.sha256(cm).hexdigest(),
                                       "device_evidence_hash": hashlib.sha256(de).hexdigest()}
    raw = bytearray(base64.b64decode(doc["cpu_evidence"]["report_base64"]))
    raw[48 + 520:48 + 584] = rd
    doc["cpu_evidence"]["report_base64"] = base64.b64encode(bytes(raw)).decode()
    return doc


# --- the genuine documents pass -----------------------------------------------------------------

def test_snp_document_verifies():
    doc, nonce = load("v3_snp_glm")
    v = tfa.verify_document(doc, nonce, "glm.example", GLM, services(doc))
    assert (v.platform, v.gpus, v.repo, v.tag) == ("SEV-SNP", 4, GLM.repo, "v0.0.7")
    assert v.cpu == "AMD Turin"  # the VCEK's product, for the startup verdict
    assert all(c.ok for c in v.checks) and len(v.checks) == 11
    assert "VCEK chain to pinned ARK" in v.checks[7].detail and "debug off" in v.checks[7].detail


def test_tdx_document_verifies():
    doc, nonce = load("v3_tdx_deepseek")
    v = tfa.verify_document(doc, nonce, "ds.example", DEEPSEEK, services(doc))
    assert (v.platform, v.gpus, v.cpu) == ("TDX", 8, "Intel TDX")
    assert "policy tdx-" in v.checks[8].detail


def test_rebinding_keeps_a_tdx_document_valid():
    doc, nonce = load("v3_tdx_deepseek")
    rebind_tdx(doc, nonce)
    tfa.verify_document(doc, nonce, "ds.example", DEEPSEEK, services(doc))


# --- rejections ---------------------------------------------------------------------------------

def expect_fail(doc, nonce, spec, svc, step, text):
    with pytest.raises(tfa.AttestationFailed) as e:
        tfa.verify_document(doc, nonce, "h.example", spec, svc)
    bad = failing_check(e.value)
    assert bad.name == step and text in bad.detail, (bad.name, bad.detail)
    if isinstance(e.value, tfa.HostNotAccepted):
        # a config policy or GPU consistency refusal: the remaining checks still ran, and all the others passed
        assert [c for c in e.value.checks if not c.ok] == [bad]
    else:
        assert all(c.ok for c in e.value.checks[:-1])
    return bad


def test_rejects_wrong_nonce():
    doc, nonce = load("v3_snp_glm")
    other = bytes(32)
    expect_fail(doc, other, GLM, services(doc), "document format and nonce", "not our fresh nonce")


def test_rejects_report_data_mismatch():
    doc, nonce = load("v3_snp_glm")
    doc["challenge"]["report_data"] = "00" * 64
    expect_fail(doc, nonce, GLM, services(doc), "REPORT_DATA binding", "report_data differs")


def test_rejects_swapped_keys_even_if_challenge_is_recomputed():
    # an attacker swaps in their own TLS/HPKE keys and fixes up the unsigned challenge fields:
    # the hardware-signed REPORT_DATA in the SEV-SNP report no longer matches
    doc, nonce = load("v3_snp_glm")
    cm = json.loads(base64.b64decode(doc["crypto_material"]))
    cm["items"][0]["data"] = "ab" * 32
    cm = json.dumps(cm).encode()
    de = base64.b64decode(doc["device_evidence"])
    doc["crypto_material"] = base64.b64encode(cm).decode()
    doc["challenge"]["report_data"] = tfa.expected_report_data(nonce, cm, de).hex()
    doc["cpu_evidence"]["endorsed"]["crypto_material_hash"] = hashlib.sha256(cm).hexdigest()
    expect_fail(doc, nonce, GLM, services(doc), "CPU attestation", "report_data does not match")


def test_rejects_snp_debug_policy():
    doc, nonce = load("v3_snp_glm")
    raw = bytearray(base64.b64decode(doc["cpu_evidence"]["report_base64"]))
    raw[0x08 + 2] |= 0x08  # policy bit 19: DEBUG
    doc["cpu_evidence"]["report_base64"] = base64.b64encode(bytes(raw)).decode()
    expect_fail(doc, nonce, GLM, services(doc), "CPU attestation", "allows debugging")


def test_rejects_tdx_debug():
    doc, nonce = load("v3_tdx_deepseek")
    raw = bytearray(base64.b64decode(doc["cpu_evidence"]["report_base64"]))
    raw[48 + 120] |= 1  # TD_ATTRIBUTES.DEBUG
    doc["cpu_evidence"]["report_base64"] = base64.b64encode(bytes(raw)).decode()
    expect_fail(doc, nonce, DEEPSEEK, services(doc), "CPU attestation", "DEBUG")


def test_rejects_tdx_quote_that_dcap_rejects():
    doc, nonce = load("v3_tdx_deepseek")
    expect_fail(doc, nonce, DEEPSEEK, services(doc, dcap_ok=False), "CPU attestation", "quote signature invalid")


def test_rejects_bad_vcek_chain_wrong_root():
    doc, nonce = load("v3_snp_glm")
    # AMD's genuine Genoa ASK/ARK are not the Turin root that signs this chip's VCEK
    expect_fail(doc, nonce, GLM, services(doc, kds=FakeKds("Genoa")), "CPU attestation", "ARK is not AMD's pinned")


def test_rejects_bad_vcek_chain_forged_vcek():
    doc, nonce = load("v3_snp_glm")
    c = next(c for c in doc["collateral"] if c["id"] == "cpu-endorsement")
    der = bytearray(base64.b64decode(c["data"]["vcek_der_base64"]))
    der[-10] ^= 0x01  # corrupt the ASK's signature over the VCEK
    c["data"]["vcek_der_base64"] = base64.b64encode(bytes(der)).decode()
    expect_fail(doc, nonce, GLM, services(doc), "CPU attestation", "signature does not verify")


def test_rejects_tampered_snp_report_signature():
    doc, nonce = load("v3_snp_glm")
    raw = bytearray(base64.b64decode(doc["cpu_evidence"]["report_base64"]))
    raw[0x90] ^= 0x01  # flip a bit of the launch measurement
    doc["cpu_evidence"]["report_base64"] = base64.b64encode(bytes(raw)).decode()
    expect_fail(doc, nonce, GLM, services(doc), "CPU attestation", "report signature does not verify")


def test_rejects_code_from_another_repo():
    doc, nonce = load("v3_snp_glm")
    # the glm enclave is a valid Tinfoil enclave, but it is not running deepseek's repo
    expect_fail(doc, nonce, DEEPSEEK, services(doc), "code provenance (Sigstore)", "must come from")


def test_rejects_wrong_signing_identity():
    doc, nonce = load("v3_snp_glm")
    evil = {GLM.repo: "https://github.com/attacker/fork/.github/workflows/tinfoil-release-publish.yml@refs/tags/v0.0.3"}
    expect_fail(doc, nonce, GLM, services(doc, dsse=fake_dsse(evil)), "code provenance (Sigstore)",
                "is not the expected")


def test_rejects_wrong_workflow():
    doc, nonce = load("v3_snp_glm")
    evil = {GLM.repo: f"https://github.com/{GLM.repo}/.github/workflows/other.yml@refs/tags/v0.0.3"}
    expect_fail(doc, nonce, GLM, services(doc, dsse=fake_dsse(evil)), "code provenance (Sigstore)",
                "is not the expected")


def test_a_release_missing_from_the_list_is_refused_with_nobody_to_ask():
    doc, nonce = load("v3_snp_glm")  # the list's newest is v0.0.4 and v0.0.7 is not in it: withdrawn
    expect_fail(doc, nonce, GLM, services(doc, latest="v0.0.4"), "withdrawn release",
                "The provider has withdrawn release v0.0.7 of glm-5-3")


def test_rejects_measurement_not_in_release():
    doc, nonce = load("v3_snp_glm")
    code = next(c for c in doc["collateral"] if c["id"] == "code")["data"]
    bundle = code["sigstore_bundle"]
    st = json.loads(base64.b64decode(bundle["dsseEnvelope"]["payload"]))
    st["predicate"]["snp_measurement"] = "00" * 48
    bundle["dsseEnvelope"]["payload"] = base64.b64encode(json.dumps(st).encode()).decode()
    expect_fail(doc, nonce, GLM, services(doc), "measurements", "differs from the signed release")


def test_rejects_gpu_nonce_mismatch():
    doc, nonce = load("v3_tdx_deepseek")
    de = json.loads(base64.b64decode(doc["device_evidence"]))
    de["items"][3]["evidence"]["nonce"] = "11" * 32
    rebind_tdx(doc, nonce, de=json.dumps(de).encode())
    expect_fail(doc, nonce, DEEPSEEK, services(doc), "NVIDIA GPU attestation (NRAS)", "nonce is not our nonce")


def test_rejects_missing_gpu():
    doc, nonce = load("v3_tdx_deepseek")
    de = json.loads(base64.b64decode(doc["device_evidence"]))
    de["items"].pop()
    rebind_tdx(doc, nonce, de=json.dumps(de).encode())
    expect_fail(doc, nonce, DEEPSEEK, services(doc), "NVIDIA GPU attestation (NRAS)", "expects 8")


def test_rejects_nras_count_mismatch():
    doc, nonce = load("v3_snp_glm")
    expect_fail(doc, nonce, GLM, services(doc, gpus=7), "NVIDIA GPU attestation (NRAS)", "NRAS attested 7")


def test_gpu_evidence_is_bound_into_report_data():
    doc, nonce = load("v3_snp_glm")
    de = json.loads(base64.b64decode(doc["device_evidence"]))
    de["items"].pop()
    doc["device_evidence"] = base64.b64encode(json.dumps(de).encode()).decode()
    expect_fail(doc, nonce, GLM, services(doc), "REPORT_DATA binding", "differs")


# --- review follow-ups --------------------------------------------------------------------------

def edit_snp(doc, fn):
    raw = bytearray(base64.b64decode(doc["cpu_evidence"]["report_base64"]))
    fn(raw)
    doc["cpu_evidence"]["report_base64"] = base64.b64encode(bytes(raw)).decode()


def edit_statement(doc, cid, fn):
    bundle = next(c for c in doc["collateral"] if c["id"] == cid)["data"]["sigstore_bundle"]
    st = json.loads(base64.b64decode(bundle["dsseEnvelope"]["payload"]))
    fn(st["predicate"])
    bundle["dsseEnvelope"]["payload"] = base64.b64encode(json.dumps(st).encode()).decode()


def test_rejects_snp_vmpl_not_zero():
    doc, nonce = load("v3_snp_glm")
    edit_snp(doc, lambda raw: raw.__setitem__(0x30, 1))
    expect_fail(doc, nonce, GLM, services(doc), "CPU attestation", "not VMPL 0")


def test_rejects_snp_migration_agent():
    doc, nonce = load("v3_snp_glm")
    edit_snp(doc, lambda raw: raw.__setitem__(0x0A, raw[0x0A] | 0x04))  # policy bit 18
    expect_fail(doc, nonce, GLM, services(doc), "CPU attestation", "migration agent")


def test_rejects_snp_reported_tcb_not_matching_vcek():
    doc, nonce = load("v3_snp_glm")
    edit_snp(doc, lambda raw: raw.__setitem__(0x180 + 3, raw[0x180 + 3] + 1))  # reported_tcb snp byte
    expect_fail(doc, nonce, GLM, services(doc), "CPU attestation", "does not match the report's reported_tcb")


def test_rejects_snp_tcb_below_policy_floor():
    doc, nonce = load("v3_snp_glm")

    def raise_floor(p):
        for pol in p["policies"].values():
            if pol.get("platform") == "sev-snp":
                pol["sev_snp"]["minimum_tcb"]["snp_spl"] = 99
    edit_statement(doc, "platform", raise_floor)
    expect_fail(doc, nonce, GLM, services(doc), "CPU attestation", "below the minimum")


def test_crl_comes_from_amd_not_the_enclave():
    doc, nonce = load("v3_snp_glm")
    doc["collateral"] = [c for c in doc["collateral"] if c["id"] != "cpu-crl"]
    tfa.verify_document(doc, nonce, "glm.example", GLM, services(doc))
    svc = services(doc)
    svc.amd_crl = lambda product: b"not a crl"
    expect_fail(doc, nonce, GLM, svc, "CPU attestation", "CRL")


def test_rejects_tdx_rtmr_mismatch_and_nonzero_rtmr3():
    doc, nonce = load("v3_tdx_deepseek")
    edit_statement(doc, "code", lambda p: p["tdx_measurement"].__setitem__("rtmr1", "00" * 48))
    expect_fail(doc, nonce, DEEPSEEK, services(doc), "measurements", "RTMR1/RTMR2 differ")
    doc, nonce = load("v3_tdx_deepseek")
    edit_snp(doc, lambda raw: raw.__setitem__(48 + 328 + 3 * 48, 1))  # RTMR3 (signature checked by DCAP)
    expect_fail(doc, nonce, DEEPSEEK, services(doc), "measurements", "RTMR3 is not zero")


@pytest.mark.parametrize("field, offset", [("MRSIGNERSEAM", 64), ("SEAM_ATTRIBUTES", 112), ("MRCONFIGID", 184),
                                           ("MROWNER", 232), ("MROWNERCONFIG", 280)])
def test_rejects_tdx_nonzero_owner_and_seam_fields(field, offset):
    doc, nonce = load("v3_tdx_deepseek")
    edit_snp(doc, lambda raw: raw.__setitem__(48 + offset, 1))
    expect_fail(doc, nonce, DEEPSEEK, services(doc), "CPU attestation", f"{field} is not zero")


def test_tdx_needs_local_dcap(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "dcap_qvl", None)  # makes "import dcap_qvl" raise ImportError
    with pytest.raises(dcap.DcapError, match="never accepts a remote verdict"):
        tfa._dcap_local(b"quote", None, NOW)


def test_tdx_superseded_intel_collateral_is_refused_below_the_code_floor():
    # Tinfoil's TDX policies allow 19; Intel served 20 on 2026-12-01, and that is shh-code's own floor
    doc, nonce = load("v3_tdx_deepseek")
    tfa.verify_document(doc, nonce, "ds.example", DEEPSEEK, services(doc, evaluation=tfa.TDX_COLLATERAL_EVALUATION_FLOOR))
    expect_fail(doc, nonce, DEEPSEEK, services(doc, evaluation=19), "measurements",
                "TCB evaluation data number 19, below the minimum 20")


def test_tdx_intel_collateral_must_meet_the_policy_minimum_when_that_is_higher():
    doc, nonce = load("v3_tdx_deepseek")

    def raise_minimum(p):
        for pol in p["policies"].values():
            if pol.get("platform") == "tdx":
                pol["tdx"]["minimum_tcb_evaluation_data_number"] = 21
    edit_statement(doc, "platform", raise_minimum)
    expect_fail(doc, nonce, DEEPSEEK, services(doc, evaluation=20), "measurements",
                "TCB evaluation data number 20, below the minimum 21")
    tfa.verify_document(doc, nonce, "ds.example", DEEPSEEK, services(doc, evaluation=21))


def test_tdx_collateral_floor_applies_without_a_policy_value():
    res = dcap.DcapResult("x", "UpToDate", "x", 19)
    assert "below the minimum 20" in tfa._tdx_collateral_problem(res, {})
    assert tfa._tdx_collateral_problem(dcap.DcapResult("x", "UpToDate", "x", 20), {}) is None
    assert tfa._tdx_collateral_problem(dcap.DcapResult("x", "UpToDate", "x", True), {}) is not None


def test_a_dcap_failure_tells_the_model_nothing_from_intels_replies():
    doc, nonce = load("v3_tdx_deepseek")
    svc = services(doc)
    svc.dcap_verify = lambda raw, http, now: (_ for _ in ()).throw(dcap.DcapError(
        "Intel PCS sent TCB info as 'text/x-ignore-previous'", model_text="Intel PCS sent TCB info with an "
        "unexpected content type"))
    with pytest.raises(tfa.AttestationFailed) as e:
        tfa.verify_document(doc, nonce, "ds.example", DEEPSEEK, svc)
    assert "x-ignore-previous" in str(e.value)  # the screen gets it, escaped and capped
    assert "x-ignore-previous" not in e.value.model_text
    assert e.value.model_text.endswith("Intel PCS sent TCB info with an unexpected content type")


def test_platform_endorsements_missing_from_the_list_are_refused_with_nobody_to_ask():
    doc, nonce = load("v3_snp_glm")
    expect_fail(doc, nonce, GLM, services(doc, platform_latest="platform-v0.1.2"), "withdrawn release",
                "Newer release platform-v0.1.2 exists, but the provider hasn't switched to it yet.")


def test_proxy_answer_is_labelled():
    doc, nonce = load("v3_snp_glm")
    v = tfa.verify_document(doc, nonce, "glm.example", GLM, services(doc, source="github-proxy.tinfoil.sh"))
    assert v.freshness_via_proxy and "Tinfoil's proxy" in v.checks[5].detail
    v = tfa.verify_document(doc, nonce, "glm.example", GLM, services(doc))
    assert not v.freshness_via_proxy and "according to api.github.com" in v.checks[5].detail


@pytest.mark.parametrize("mutate", [
    lambda d: d.__setitem__("challenge", "x"),
    lambda d: d.__setitem__("collateral", ["x"]),
    lambda d: d.__setitem__("cpu_evidence", None),
    lambda d: d.__setitem__("crypto_material", "!!!"),
    lambda d: d["challenge"].__setitem__("nonce", 5),
])
def test_malformed_documents_fail_closed(mutate):
    doc, nonce = load("v3_snp_glm")
    svc = services(doc)
    mutate(doc)
    with pytest.raises(tfa.AttestationFailed):
        tfa.verify_document(doc, nonce, "glm.example", GLM, svc)


def test_non_dict_items_fail_closed():
    doc, nonce = load("v3_tdx_deepseek")
    rebind_tdx(doc, nonce, cm=json.dumps({"format": tfa.CRYPTO_FORMAT, "items": ["tls", "hpke"]}).encode())
    expect_fail(doc, nonce, DEEPSEEK, services(doc), "attested keys", "not a list of JSON objects")
    doc, nonce = load("v3_tdx_deepseek")
    rebind_tdx(doc, nonce, de=json.dumps({"format": tfa.DEVICE_FORMAT, "items": [1, 2]}).encode())
    expect_fail(doc, nonce, DEEPSEEK, services(doc), "NVIDIA GPU attestation (NRAS)", "not a list of JSON objects")
    doc, nonce = load("v3_snp_glm")
    edit_statement(doc, "platform", lambda p: p.__setitem__("machines", ["x"]))
    expect_fail(doc, nonce, GLM, services(doc), "platform endorsements (Sigstore)", "machines is not a JSON object")


def test_unexpected_exception_in_a_step_is_contained():
    doc, nonce = load("v3_snp_glm")
    svc = services(doc)

    def boom(repo, http):
        raise RuntimeError("surprise")
    svc.latest_release = boom
    bad = expect_fail(doc, nonce, GLM, svc, "latest release", "RuntimeError")
    assert "Traceback" not in bad.detail


# --- Sigstore identity policy, with sigstore's own policy code on the real Fulcio certificates ---

def real_cert_dsse(bundle, repo, tag):
    """Everything sigstore_verify_dsse does except the online trust-root checks: the identity policy
    from sigstore-python runs against the bundle's real Fulcio certificate."""
    from sigstore.models import Bundle

    b = Bundle.from_json(json.dumps(bundle))
    try:
        provenance.identity_policy(repo, tag).verify(b.signing_certificate)
    except Exception as e:  # noqa: BLE001
        raise provenance.ProvenanceError(f"Sigstore verification failed: {str(e)[:200]}") from None
    env = bundle["dsseEnvelope"]
    return env["payloadType"], base64.b64decode(env["payload"]), b.signing_certificate


def test_real_certificates_pass_the_identity_policy():
    for name, spec in (("v3_snp_glm", GLM), ("v3_tdx_deepseek", DEEPSEEK)):
        doc, nonce = load(name)
        tfa.verify_document(doc, nonce, "h.example", spec, services(doc, dsse=real_cert_dsse))


def test_identity_policy_rejects_wrong_repo_tag_and_workflow():
    doc, _ = load("v3_snp_glm")
    code = next(c for c in doc["collateral"] if c["id"] == "code")["data"]
    plat = next(c for c in doc["collateral"] if c["id"] == "platform")["data"]
    kw = dict(digest=code["digest"], predicate_type=tfa.CODE_PREDICATE, dsse=real_cert_dsse)
    with pytest.raises(provenance.ProvenanceError, match="GitHubWorkflowRepository"):
        provenance.verify_bundle(code["sigstore_bundle"], repo=DEEPSEEK.repo, tag=code["tag"],
                                 workflow=GLM.workflow, **kw)
    with pytest.raises(provenance.ProvenanceError, match="GitHubWorkflowRef"):
        provenance.verify_bundle(code["sigstore_bundle"], repo=GLM.repo, tag="v0.0.2", workflow=GLM.workflow, **kw)
    # the platform bundle is signed by build.yml, so it cannot pass as a code release (or vice versa)
    with pytest.raises(provenance.ProvenanceError, match="is not the expected"):
        provenance.verify_bundle(plat["sigstore_bundle"], repo=tfa.PLATFORM_REPO, tag=plat["tag"],
                                 workflow=GLM.workflow, digest=plat["digest"],
                                 predicate_type=tfa.PLATFORM_PREDICATE, dsse=real_cert_dsse)
    with pytest.raises(provenance.ProvenanceError, match="GitHubWorkflowRepository"):
        provenance.verify_bundle(plat["sigstore_bundle"], repo=GLM.repo, tag=plat["tag"], workflow="build.yml",
                                 digest=plat["digest"], predicate_type=tfa.PLATFORM_PREDICATE, dsse=real_cert_dsse)


# --- platform endorsements publisher: tinfoilsh/cvmimage, platform-release.yml, platform-vX.Y.Z ------
# Pinned to what Tinfoil's reference verifier accepts since tinfoil-go 31c57af (2026-10-08).

def _platform(doc):
    return next(c for c in doc["collateral"] if c["id"] == "platform")["data"]


def _cvm_san(workflow="platform-release.yml", ref="refs/tags/platform-v0.1.1"):
    return f"https://github.com/tinfoilsh/cvmimage/.github/workflows/{workflow}@{ref}"


@pytest.mark.parametrize("name,spec", [("v3_snp_glm", GLM), ("v3_tdx_deepseek", DEEPSEEK)])
def test_cvmimage_platform_publisher_is_accepted(name, spec):
    doc, nonce = load(name)
    assert _platform(doc)["repo"] == "tinfoilsh/cvmimage" and _platform(doc)["tag"] == "platform-v0.1.1"
    v = tfa.verify_document(doc, nonce, "h.example", spec, services(doc, dsse=real_cert_dsse))
    detail = v.checks[6].detail
    assert "tinfoilsh/cvmimage@platform-v0.1.1" in detail and "platform-release.yml" in detail and "902195777" in detail


@pytest.mark.parametrize("san", [
    _cvm_san(workflow="release.yml"),                                  # the runtime image workflow
    _cvm_san(workflow="build.yml"),
    _cvm_san(ref="refs/heads/main"),                                   # a branch run, not the tag
    _cvm_san(ref="refs/tags/platform-v0.1.0"),                         # another tag than the one named
    _cvm_san(ref="refs/tags/v0.14.13"),
    "https://github.com/tinfoilsh/platform-endorsements/.github/workflows/platform-release.yml@refs/tags/platform-v0.1.1",
    _cvm_san() + "/extra",
])
def test_cvmimage_wrong_workflow_or_ref_is_rejected(san):
    doc, nonce = load("v3_tdx_deepseek")
    svc = services(doc, dsse=fake_dsse(san_for={tfa.PLATFORM_REPO: san}))
    expect_fail(doc, nonce, DEEPSEEK, svc, "platform endorsements (Sigstore)", "is not the expected tinfoilsh/cvmimage")


@pytest.mark.parametrize("ids,text", [
    ((None, None), "repository ID is None"),
    (("902195778", tfa.TINFOIL_OWNER_ID), "repository ID is '902195778'"),
    ((tfa.PLATFORM_REPO_ID, None), "owner ID is None"),
    ((tfa.PLATFORM_REPO_ID, "1"), "owner ID is '1'"),
])
def test_cvmimage_repository_and_owner_ids_are_pinned(ids, text):
    # a deleted and re-created (or transferred) repository keeps the name but not GitHub's numeric IDs
    doc, nonce = load("v3_tdx_deepseek")
    svc = services(doc, dsse=fake_dsse(ids_for={tfa.PLATFORM_REPO: ids}))
    expect_fail(doc, nonce, DEEPSEEK, svc, "platform endorsements (Sigstore)", text)


def test_cvmimage_wrong_oidc_issuer_is_rejected():
    from cryptography.x509 import ObjectIdentifier, UnrecognizedExtension
    doc, _ = load("v3_tdx_deepseek")
    plat = _platform(doc)
    real = __import__("sigstore.models", fromlist=["Bundle"]).Bundle.from_json(
        json.dumps(plat["sigstore_bundle"])).signing_certificate
    provenance.identity_policy(tfa.PLATFORM_REPO, plat["tag"]).verify(real)  # the genuine issuer passes
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "test")])
    b = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
         .serial_number(1).not_valid_before(dt.datetime(2026, 1, 1)).not_valid_after(dt.datetime(2027, 1, 1)))
    for ext in real.extensions:  # the same certificate content, issuer swapped for another OIDC provider
        if ext.oid.dotted_string == "1.3.6.1.4.1.57264.1.8":
            evil = "https://token.actions.example.com"
            b = b.add_extension(UnrecognizedExtension(ObjectIdentifier(ext.oid.dotted_string),
                                                      bytes([0x0C, len(evil)]) + evil.encode()), False)
        elif ext.oid.dotted_string.startswith("1.3.6.1.4.1.57264.1.") or isinstance(ext.value, x509.SubjectAlternativeName):
            b = b.add_extension(ext.value, ext.critical)
    with pytest.raises(Exception, match="(?i)issuer"):
        provenance.identity_policy(tfa.PLATFORM_REPO, plat["tag"]).verify(b.sign(key, hashes.SHA256()))


@pytest.mark.parametrize("repo", ["tinfoilsh/confidential-websearch", "tinfoilsh/hardware-measurements",
                                  "tinfoilsh/cvmimage-fork", "evil/cvmimage"])
def test_other_platform_sources_are_rejected_with_a_clear_message(repo):
    doc, nonce = load("v3_tdx_deepseek")
    _platform(doc)["repo"] = repo
    bad = expect_fail(doc, nonce, DEEPSEEK, services(doc), "platform endorsements (Sigstore)", repr(repo))
    assert "does not trust" in bad.detail and "upstream change at Tinfoil" in bad.detail
    assert "update shh-code" in bad.detail and "override" not in bad.detail


def test_legacy_platform_endorsements_repo_is_no_longer_accepted():
    # captured 2026-10-06, before Tinfoil moved the publisher; tinfoil-go 31c57af dropped this repo too
    doc, nonce = load("v3_tdx_deepseek_legacy")
    assert _platform(doc)["repo"] == "tinfoilsh/platform-endorsements"
    for dsse in (fake_dsse(), real_cert_dsse):
        bad = expect_fail(doc, nonce, DEEPSEEK, services(doc, dsse=dsse), "platform endorsements (Sigstore)",
                          "'tinfoilsh/platform-endorsements', a source this version of shh-code does not trust")
        assert "update shh-code" in bad.detail


@pytest.mark.parametrize("tag", ["v0.14.13", "platform-v0.1", "platform-v0.1.1-rc.1", "platform-v01.1.1",
                                 "platform-v0.1.1+x", "xplatform-v0.1.1"])
def test_platform_tag_must_be_a_stable_platform_release(tag):
    doc, nonce = load("v3_tdx_deepseek")
    _platform(doc)["tag"] = tag
    expect_fail(doc, nonce, DEEPSEEK, services(doc, platform_latest=tag), "platform endorsements (Sigstore)",
                "is not a platform-vX.Y.Z release")


def test_platform_release_asset_digest_must_match():
    doc, nonce = load("v3_tdx_deepseek")
    svc = services(doc)
    svc.latest_platform = lambda http, tag: provenance.Release("platform-v0.1.1", "00" * 32, "api.github.com")
    expect_fail(doc, nonce, DEEPSEEK, svc, "platform endorsements (Sigstore)",
                "platform-endorsements-classic.json of release platform-v0.1.1 has a different digest")


# --- latest_series_release: the newest platform-vX.Y.Z release of cvmimage ------------------------

def _rel(tag, digest="ab" * 32, asset=tfa.PLATFORM_ASSET, **kw):
    return {"tag_name": tag, "draft": False, "prerelease": False,
            "assets": [{"name": asset, "digest": f"sha256:{digest}"}, {"name": "other.json", "digest": "x"}], **kw}


def _series(releases, **kw):
    import httpx
    return provenance.latest_series_release(tfa.PLATFORM_REPO, tfa.PLATFORM_TAG_PREFIX, tfa.PLATFORM_ASSET,
                                            gh({"api.github.com": httpx.Response(200, json=releases), **kw})[0])


def test_latest_series_release_picks_the_highest_stable_platform_tag():
    r = _series([_rel("v0.15.1-rc.5"), _rel("v0.14.13"), _rel("platform-v0.2.0", draft=True),
                 _rel("platform-v0.1.10-rc.1"), _rel("platform-v0.1.3", prerelease=True),
                 _rel("platform-v0.1.10", "cd" * 32), _rel("platform-v0.1.9"), _rel("platform-v0.1.1")])
    assert (r.tag, r.digest, r.source) == ("platform-v0.1.10", "cd" * 32, "api.github.com")


@pytest.mark.parametrize("releases,text", [
    ([_rel("v0.14.13")], "no stable platform-vX.Y.Z release"),
    ([_rel("platform-v0.1.1", asset="platform-endorsements.json")], "no single platform-endorsements-classic.json"),
    ([{**_rel("platform-v0.1.1"), "assets": [{"name": tfa.PLATFORM_ASSET, "digest": None}]}], "records no sha256"),
    ({"tag_name": "platform-v0.1.1"}, "not a list"),
])
def test_latest_series_release_fails_closed(releases, text):
    with pytest.raises(provenance.ProvenanceError, match=text):
        _series(releases)


def test_latest_series_release_pages_and_falls_back_to_the_proxy(monkeypatch):
    import httpx

    from shh_code.attestation import netretry
    monkeypatch.setattr(netretry, "sleep", lambda s: None)
    pages = {"1": [_rel(f"v0.0.{i}") for i in range(100)], "2": [_rel("platform-v0.1.1")]}

    def proxy(request):
        return httpx.Response(200, json=pages[request.url.params["page"]])
    http, seen = gh({"api.github.com": httpx.Response(503), "github-proxy.tinfoil.sh": proxy})
    r = provenance.latest_series_release(tfa.PLATFORM_REPO, tfa.PLATFORM_TAG_PREFIX, tfa.PLATFORM_ASSET, http)
    assert (r.tag, r.via_proxy) == ("platform-v0.1.1", True)
    assert seen.count("github-proxy.tinfoil.sh") == 2


# --- latest_release ------------------------------------------------------------------------------

def gh(handlers):
    import httpx
    seen = []

    def handler(request):
        seen.append(request.url.host)
        h = handlers[request.url.host]
        return h(request) if callable(h) else h
    return httpx.Client(transport=httpx.MockTransport(handler)), seen


def rel(tag="v1.0.0", body="Digest: `" + "ab" * 32 + "`", **kw):
    import httpx
    return httpx.Response(200, json={"tag_name": tag, "body": body, "draft": False, "prerelease": False, **kw})


def test_latest_release_asks_github_first(monkeypatch):
    import httpx

    from shh_code.attestation import netretry
    monkeypatch.setattr(netretry, "sleep", lambda s: None)
    http, seen = gh({"api.github.com": rel("v2"), "github-proxy.tinfoil.sh": rel("v1")})
    r = provenance.latest_release("o/r", http)
    assert (r.tag, r.source, r.digest, r.via_proxy) == ("v2", "api.github.com", "ab" * 32, False)
    assert seen == ["api.github.com"]
    # phase 11: no answer, 429 and 5xx are tried three times before the proxy is asked; 403 is not retried
    for down, tries in ((lambda q: (_ for _ in ()).throw(httpx.ConnectError("x")), 3), (httpx.Response(403), 1),
                        (httpx.Response(429), 3), (httpx.Response(503), 3)):
        http, seen = gh({"api.github.com": down, "github-proxy.tinfoil.sh": rel("v1")})
        r = provenance.latest_release("o/r", http)
        assert (r.tag, r.via_proxy) == ("v1", True) and seen == ["api.github.com"] * tries + ["github-proxy.tinfoil.sh"]


def test_latest_release_github_answer_is_final():
    import httpx
    for answer, text in ((httpx.Response(404), "HTTP 404"), (rel(draft=True), "draft"),
                         (rel(prerelease=True), "prerelease"), (httpx.Response(200, text="nope"), "not JSON"),
                         (rel(body="Digest: `" + "ab" * 32 + "` Digest: `" + "cd" * 32 + "`"), "more than one")):
        http, seen = gh({"api.github.com": answer, "github-proxy.tinfoil.sh": rel("v1")})
        with pytest.raises(provenance.ProvenanceError, match=text):
            provenance.latest_release("o/r", http)
        assert seen == ["api.github.com"]


def test_latest_release_digest_mismatch_is_rejected():
    doc, nonce = load("v3_snp_glm")
    svc = services(doc)
    tag = next(c for c in doc["collateral"] if c["id"] == "code")["data"]["tag"]
    svc.latest_release = lambda repo, http: provenance.Release(
        tag if repo == GLM.repo else "v0.0.16", "00" * 32 if repo == GLM.repo else None, "api.github.com")
    expect_fail(doc, nonce, GLM, svc, "latest release", "different digest")


def test_github_certificate_failure_is_not_a_reason_to_ask_the_proxy():
    import ssl

    import httpx

    def cert_fail(request):
        try:
            raise ssl.SSLCertVerificationError(1, "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed")
        except ssl.SSLError as inner:
            raise httpx.ConnectError("handshake failed") from inner
    http, seen = gh({"api.github.com": cert_fail, "github-proxy.tinfoil.sh": rel("v1")})
    with pytest.raises(provenance.ProvenanceError, match="does not verify"):
        provenance.latest_release("o/r", http)
    assert seen == ["api.github.com"]


@pytest.mark.parametrize("err", ["ReadTimeout", "ReadError", "RemoteProtocolError"])
def test_github_reply_breaking_off_is_final(err):
    import httpx

    def broken(request):
        raise getattr(httpx, err)("mid-reply")
    http, seen = gh({"api.github.com": broken, "github-proxy.tinfoil.sh": rel("v1")})
    with pytest.raises(provenance.ProvenanceError, match="broke off"):
        provenance.latest_release("o/r", http)
    assert seen == ["api.github.com"]


@pytest.mark.parametrize("err", ["ConnectError", "ConnectTimeout", "PoolTimeout"])
def test_github_unreachable_falls_back(err):
    import httpx

    def down(request):
        raise getattr(httpx, err)("down")
    http, seen = gh({"api.github.com": down, "github-proxy.tinfoil.sh": rel("v1")})
    assert provenance.latest_release("o/r", http).via_proxy


# --- gemma4-31b: one GPU, AMD Genoa -------------------------------------------------------------

GEMMA = tfa.ModelSpec("gemma4-31b", "tinfoilsh/confidential-gemma4-31b", gpus=1)


def test_snp_genoa_one_gpu_document_verifies():
    # captured live from gemma4-31b-inf6-3 (2026-10-07): Genoa VCEK, one Hopper GPU
    doc, nonce = load("v3_snp_gemma")
    v = tfa.verify_document(doc, nonce, "gemma.example", GEMMA, services(doc))
    assert (v.platform, v.gpus, v.repo, v.tag) == ("SEV-SNP", 1, GEMMA.repo, "v0.0.25")
    assert all(c.ok for c in v.checks) and len(v.checks) == 11
    assert "AMD Genoa, VCEK chain to pinned ARK" in v.checks[7].detail


def test_genoa_vcek_needs_the_genoa_root():
    doc, nonce = load("v3_snp_gemma")
    expect_fail(doc, nonce, GEMMA, services(doc, kds=FakeKds("Turin")), "CPU attestation", "ARK is not AMD's pinned")


def test_the_gpu_hint_gates_nothing():
    # a genuine one-GPU enclave passes under a spec whose hint says eight: the count comes from the release,
    # held to consistency between the evidence, the signed vm_shape and the measured config (user decision
    # 2026-11-19: no static GPU pins)
    doc, nonce = load("v3_snp_gemma")
    v = tfa.verify_document(doc, nonce, "h.example", tfa.ModelSpec(GEMMA.model, GEMMA.repo, gpus=8), services(doc))
    assert v.gpus == 1


def one_gpu_tdx():
    """The deepseek TDX document cut down to one GPU, with a release that says one GPU too."""
    doc, nonce = load("v3_tdx_deepseek")
    de = json.loads(base64.b64decode(doc["device_evidence"]))
    de["items"] = de["items"][:1]
    rebind_tdx(doc, nonce, de=json.dumps(de).encode())
    edit_statement(doc, "code", lambda p: p.setdefault("vm_shape", {}).update(gpus=1))
    return doc, nonce


def test_glm_passes_on_its_four_consistent_gpus():
    from shh_code.backends import tinfoil as tb

    spec = tb.MODELS["glm-5-3"]
    doc, nonce = load("v3_snp_glm")
    v = tfa.verify_document(doc, nonce, "glm.example", spec, services(doc))
    assert v.gpus == 4 and all(c.ok for c in v.checks)
    # under a spec whose hint says 8 or 1, the same consistent 4-GPU document passes all the same
    for n in (8, 1):
        v = tfa.verify_document(doc, nonce, "glm.example", tfa.ModelSpec(GLM.model, GLM.repo, gpus=n), services(doc))
        assert v.gpus == 4


def test_gpu_counts_that_disagree_are_refused():
    # the deepseek TDX document cut to 1 GPU with a vm_shape of 1, while the measured config still says 8
    for n, text in ((1, "the enclave's config asks for '8' GPUs, but its signed vm_shape and evidence say 1"),):
        doc, nonce = load("v3_tdx_deepseek")
        de = json.loads(base64.b64decode(doc["device_evidence"]))
        de["items"] = de["items"][:n]
        rebind_tdx(doc, nonce, de=json.dumps(de).encode())
        edit_statement(doc, "code", lambda p, n=n: p.setdefault("vm_shape", {}).update(gpus=n))
        bad = expect_fail(doc, nonce, DEEPSEEK, services(doc), "NVIDIA GPU attestation (NRAS)", text)
        assert bad.detail == text



def test_one_gpu_is_refused_for_an_eight_gpu_model():
    from shh_code.backends import tinfoil as tb

    assert tb.MODELS["gemma4-31b"].gpus == 1
    doc, nonce = one_gpu_tdx()
    # the release agrees with the evidence, but the measured config still says 8: that disagreement is found
    # before the per-model pin is compared (the plain v0.0.3 document, under deepseek's plain-line count of 8)
    expect_fail(doc, nonce, DEEPSEEK, services(doc), "NVIDIA GPU attestation (NRAS)",
                "the enclave's config asks for '8' GPUs, but its signed vm_shape and evidence say 1")
    # a 1-GPU spec matches the evidence and the edited vm_shape, but the measured config still says 8
    expect_fail(doc, nonce, tfa.ModelSpec(DEEPSEEK.model, DEEPSEEK.repo, gpus=1), services(doc),
                "NVIDIA GPU attestation (NRAS)", "the enclave's config asks for '8' GPUs, but its signed vm_shape "
                "and evidence say 1")


@pytest.mark.parametrize("n", [0, -1, True, 1.0])
def test_model_spec_never_accepts_zero_gpus(n):
    with pytest.raises(ValueError, match="at least 1"):
        tfa.ModelSpec("m", "o/r", gpus=n)


def test_no_gpu_evidence_is_refused():
    doc, nonce = load("v3_tdx_deepseek")
    de = json.loads(base64.b64decode(doc["device_evidence"]))
    de["items"] = []
    rebind_tdx(doc, nonce, de=json.dumps(de).encode())
    expect_fail(doc, nonce, DEEPSEEK, services(doc), "NVIDIA GPU attestation (NRAS)", "no GPU evidence")


# --- the GPUs' confidential-computing mode (SPDM FEATURE_FLAG) ----------------------------------------------------

def _set_gpu_mode(doc, nonce, modes):
    """Rewrite FEATURE_FLAG (opaque id 36) in the deepseek document's GPU evidence: one mode per GPU, by index."""
    de = json.loads(base64.b64decode(doc["device_evidence"]))
    for i, mode in modes.items():
        ev = de["items"][i]["evidence"]
        raw = base64.b64decode(ev["evidence"])
        old, new = bytes.fromhex("240002000100"), bytes.fromhex("24000200") + bytes([mode, 0])
        assert raw.count(old) == 1
        ev["evidence"] = base64.b64encode(raw.replace(old, new)).decode()
    rebind_tdx(doc, nonce, de=json.dumps(de).encode())


def test_gpu_mode_is_shown_on_genuine_documents():
    doc, nonce = load("v3_tdx_deepseek")
    v = tfa.verify_document(doc, nonce, "ds.example", DEEPSEEK, services(doc))
    assert v.gpu_mode == "multi-GPU (MPT)"
    assert v.checks[-1].name == "GPUs in an accepted confidential mode" and v.checks[-2].name == "NVIDIA GPU attestation (NRAS)"
    assert v.checks[-1].detail.startswith("confidential computing: multi-GPU (MPT), the same on all 8 GPU(s)")
    doc, nonce = load("v3_snp_gemma")
    v = tfa.verify_document(doc, nonce, "gemma.example", GEMMA, services(doc))
    assert v.gpu_mode == "single-GPU (SPT)"


@pytest.mark.parametrize("modes, text", [
    (dict.fromkeys(range(8), 2), "(reported PPCIe, protected PCIe"),
    ({5: 0}, "(reported different modes on one host: MPT, MPT, MPT, MPT, MPT, SPT, MPT, MPT;"),
    ({0: 9}, "(reported different modes on one host: mode 9, MPT"),
    (dict.fromkeys(range(8), 9), "(reported unknown mode 9;"),
])
def test_gpu_mode_refusal_is_a_hard_stop_even_when_nras_passes(modes, text):
    doc, nonce = load("v3_tdx_deepseek")
    _set_gpu_mode(doc, nonce, modes)
    posted = []
    svc = services(doc)
    nras_ok = svc.nras_verify
    svc.nras_verify = lambda *a, **k: posted.append(1) or nras_ok(*a, **k)
    with pytest.raises(tfa.AttestationFailed) as e:
        tfa.verify_document(doc, nonce, "h.example", DEEPSEEK, svc)
    assert not isinstance(e.value, tfa.HostNotAccepted)  # never skippable to another host
    assert not e.value.network
    bad = failing_check(e.value)
    assert bad.name == "GPUs in an accepted confidential mode"
    assert "the GPUs are not in a confidential-computing mode shh-code accepts " + text in bad.detail, bad.detail
    assert posted == [1]  # NRAS saw the same evidence and passed it
    nras_check = next(c for c in e.value.checks if c.name == "NVIDIA GPU attestation (NRAS)")
    assert nras_check.ok

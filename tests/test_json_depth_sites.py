"""A deeply nested JSON document at every place shh parses network, enclave or model JSON ends the same way on
Python 3.11 (whose json would raise RecursionError) and 3.12 (whose json would parse it): the site's usual
fail-closed answer, a verification failure and never a network one, and the router's list is passed over."""
from __future__ import annotations

import base64
import json

import httpx
import pytest

from shh_code import agent
from shh_code.attestation import dcap, ghcache, netretry, nras, provenance, tinfoil as tfa
from shh_code.backends import base, tinfoil as tb
from shh_code.backends.base import VerificationError
from test_tinfoil_attestation import DEEPSEEK, GLM, expect_fail, fake_dsse, load, rebind_tdx, services

DEEP = "[" * 2000 + "]" * 2000
DEEP_OBJ = '{"a": ' + "{" * 2000 + "}" * 2000 + "}"
NONCE = "ab" * 32


@pytest.fixture(autouse=True)
def _no_waits(monkeypatch):
    monkeypatch.setattr(netretry, "sleep", lambda s: None)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setattr(provenance, "_rate_reset", None)


def client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def not_network(e: BaseException) -> None:
    assert getattr(e, "network", False) is False and not tfa._network_failure(e)


# ---------------------------------------------------------------- the backend: document and router

def test_a_deep_attestation_document_stops_on_the_first_host():
    seen = []

    def handler(request):
        if request.url.path == "/.well-known/tinfoil-proxy":
            return httpx.Response(404)
        seen.append(request.url.host)
        return httpx.Response(200, content=DEEP_OBJ.encode())
    b = tb.TinfoilBackend("k" * 32, http=client(handler))
    with pytest.raises(VerificationError, match="not usable JSON .*nested more than 200 levels"):
        b.attest("glm-5-3")
    assert seen == tb.KNOWN_HOSTS["glm-5-3"][:1]  # a hard stop, not a host to pass over


def test_a_deep_router_list_is_passed_over():
    def handler(request):
        if request.url.path == "/.well-known/tinfoil-proxy":
            return httpx.Response(200, content=DEEP_OBJ.encode())
        return httpx.Response(404)
    assert tb.candidate_hosts(client(handler), "glm-5-3") == tb.KNOWN_HOSTS["glm-5-3"]


# ---------------------------------------------------------------- the key and GPU material inside the document

def test_deep_crypto_material_fails_the_key_step():
    doc, nonce = load("v3_tdx_deepseek")
    rebind_tdx(doc, nonce, cm=DEEP.encode())
    bad = expect_fail(doc, nonce, DEEPSEEK, services(doc), "attested keys", "crypto_material is not usable JSON")
    assert "nested more than 200" in bad.detail


def test_deep_device_evidence_fails_the_gpu_step():
    doc, nonce = load("v3_tdx_deepseek")
    rebind_tdx(doc, nonce, de=DEEP_OBJ.encode())
    with pytest.raises(tfa.AttestationFailed) as e:
        tfa.verify_document(doc, nonce, "h.example", DEEPSEEK, services(doc))
    assert not isinstance(e.value, tfa.HostNotAccepted)
    not_network(e.value)
    bad = next(c for c in e.value.checks if not c.ok)
    assert bad.name == "NVIDIA GPU attestation (NRAS)" and "device_evidence is not usable JSON" in bad.detail


def test_deep_device_evidence_fails_the_cpu_only_step():
    doc, nonce = load("v3_tdx_deepseek")
    rebind_tdx(doc, nonce, de=DEEP_OBJ.encode())
    spec = tfa.ModelSpec(DEEPSEEK.model, DEEPSEEK.repo, gpus=0, cpu_only=True)
    with pytest.raises(tfa.AttestationFailed) as e:
        tfa.verify_document(doc, nonce, "h.example", spec, services(doc))
    not_network(e.value)
    bad = next(c for c in e.value.checks if c.name == tfa.NO_GPU_CHECK)
    assert not bad.ok and "device_evidence is not usable JSON" in bad.detail


# ---------------------------------------------------------------- NVIDIA NRAS

def payload():
    return json.dumps({"nonce": NONCE, "evidence_list": [{"evidence": "x"}]})


def b64(s: str) -> str:
    return base64.urlsafe_b64encode(s.encode()).decode().rstrip("=")


@pytest.mark.parametrize("token", [f"{b64(DEEP)}.{b64('{}')}.AA", f"{b64('{}')}.{b64(DEEP_OBJ)}.AA"])
def test_a_deep_jwt_header_or_claims_is_malformed(token):
    with pytest.raises(nras.NrasError, match="malformed JWT") as e:
        nras.verify_jwt(token, {"keys": []}, 0.0)
    not_network(e.value)


def test_a_deep_nvidia_payload_is_refused():
    with pytest.raises(nras.NrasError, match="nvidia_payload is not JSON") as e:
        nras.verify_gpus(DEEP, NONCE, client(lambda r: pytest.fail("posted")), 0.0)
    not_network(e.value)


def test_a_deep_nras_body_is_an_unexpected_shape():
    with pytest.raises(nras.NrasError, match="unexpected NRAS response shape") as e:
        nras.verify_gpus(payload(), NONCE, client(lambda r: httpx.Response(200, content=DEEP.encode())), 0.0,
                         jwks={"keys": []})
    not_network(e.value)


def test_a_deep_jwks_is_refused():
    def handler(request):
        if request.url.path.endswith("jwks.json"):
            return httpx.Response(200, content=DEEP_OBJ.encode())
        return httpx.Response(200, json=[["JWT", "x"], {}])
    with pytest.raises(nras.NrasError, match="NVIDIA JWKS is not JSON") as e:
        nras.verify_gpus(payload(), NONCE, client(handler), 0.0)
    not_network(e.value)


# ---------------------------------------------------------------- Intel PCS, GitHub, Sigstore, the GitHub cache

def test_a_deep_intel_pcs_answer_is_refused():
    with pytest.raises(dcap.DcapError, match="malformed TCB info") as e:
        dcap._signed_json(dcap._Reply(DEEP.encode(), httpx.Headers()), "tcbInfo", "TCB info")
    not_network(e.value)


def test_a_deep_latest_release_is_refused():
    with pytest.raises(provenance.ProvenanceError, match="not JSON") as e:
        provenance.latest_release("o/r", client(lambda r: httpx.Response(200, content=DEEP_OBJ.encode())))
    not_network(e.value)


def test_a_deep_release_list_is_refused():
    with pytest.raises(provenance.ProvenanceError, match="release list that is not JSON") as e:
        provenance._read_pages("o/r", client(lambda r: httpx.Response(200, content=DEEP.encode())), "test",
                               skip_github=False)
    not_network(e.value)


def test_a_deep_reply_is_not_slimmed_for_the_cache():
    assert provenance._slim(DEEP.encode()) is None


def test_a_deep_signed_statement_is_refused():
    doc, _ = load("v3_snp_glm")
    code = next(c for c in doc["collateral"] if c["id"] == "code")["data"]
    bundle = {"dsseEnvelope": {"payloadType": "application/vnd.in-toto+json",
                               "payload": base64.b64encode(DEEP_OBJ.encode()).decode()}}
    with pytest.raises(provenance.ProvenanceError, match="signed statement is not JSON") as e:
        provenance.verify_bundle(bundle, repo=GLM.repo, tag=code["tag"], digest=code["digest"],
                                 workflow=GLM.workflow, predicate_type=tfa.CODE_PREDICATE, dsse=fake_dsse())
    not_network(e.value)


def test_a_deep_github_cache_file_is_ignored(tmp_path):
    path = tmp_path / ghcache.FILE_NAME
    path.write_text(DEEP_OBJ)
    path.chmod(0o600)
    assert ghcache._read(path) == {}


# ---------------------------------------------------------------- the enclave's replies and the model's calls

def test_a_deep_decrypted_stream_line_is_a_verification_failure():
    state = tb._SseState("glm-5-3")
    with pytest.raises(VerificationError, match="data line that is not JSON"):
        list(state.parse(b"data: " + DEEP_OBJ.encode()))


def test_a_deep_decrypted_completion_is_a_verification_failure():
    state = tb._SseState("glm-5-3")
    with pytest.raises(VerificationError, match="decrypted response is not JSON"):
        list(state._parse_completion(DEEP_OBJ.encode()))


def test_a_deep_error_body_is_an_ordinary_error():
    assert base.classify_refusal(500, DEEP_OBJ) is None


def test_deep_tool_call_arguments_are_not_a_call():
    assert agent._native_tool_call({"name": "Read", "arguments": DEEP_OBJ, "id": "c1"}) is None

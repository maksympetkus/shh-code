"""Provider changes that would weaken privacy must be refused, each with a clear message.

Each test plays one change on Tinfoil's side against real captured attestation documents (or the mocked
enclave of test_tinfoil_backend / test_web_tinfoil_ws) and checks that shh-code fails closed. The
config cases edit the release's signed deployment predicate the way Tinfoil would when it publishes a new
release: the config is changed and its hash on the kernel command line updated to match, so only the
config policy stands in the way.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import stat
from pathlib import Path

import httpx
import pytest
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305

from shh_code import ehbp
from shh_code.attestation import configpolicy as cp, releasefloor, tinfoil as tfa
from shh_code.backends import tinfoil as tb
from shh_code.backends.base import BackendError, VerificationError
from shh_code.web import tinfoil_ws as tw
from test_tinfoil_attestation import DEEPSEEK, GLM, expect_fail, fake_dsse, load, services
from test_tinfoil_backend import (
    CERT,
    KEY,
    Enclave,
    FakePin,
    chunk,
    make_backend,
    make_cert,
    run_and_expect,
    sse,
    verified,
)
from test_web_tinfoil_ws import load as ws_load, services as ws_services

DEPLOYMENTS = Path(__file__).parent / "fixtures" / "tinfoil" / "deployments"
CONFIG_STEP = "enclave config policy"


# --- helpers ------------------------------------------------------------------------------------

def edit_predicate(doc, cid, fn):
    """Edit the signed statement of the code or platform collateral (the fake DSSE check does not re-sign)."""
    c = next(c for c in doc["collateral"] if c["id"] == cid)
    env = c["data"]["sigstore_bundle"]["dsseEnvelope"]
    st = json.loads(base64.b64decode(env["payload"]))
    fn(st["predicate"])
    env["payload"] = base64.b64encode(json.dumps(st).encode()).decode()
    return doc


def edit_config(doc, fn, *, rehash=True):
    """Change the release's config text; with rehash, also the config hash on the signed kernel command line."""
    def change(p):
        text = base64.b64decode(p["config"]).decode()
        new = fn(text)
        assert new != text, "the edit did not apply"
        data = new.encode()
        p["config"] = base64.b64encode(data).decode()
        if rehash:
            p["cmdline"] = re.sub(r"tinfoil-config-hash=[0-9a-f]{64}",
                                  "tinfoil-config-hash=" + hashlib.sha256(data).hexdigest(), p["cmdline"])
    return edit_predicate(doc, "code", change)


def glm_refused(edit, text, *, rehash=True):
    doc, nonce = load("v3_snp_glm")
    edit_config(doc, edit, rehash=rehash)
    bad = expect_fail(doc, nonce, GLM, services(doc), CONFIG_STEP, text)
    assert "shh-code refuses it" in bad.detail or cp.OUTDATED in bad.detail
    assert "configpolicy.py" not in bad.detail
    assert "confidential-glm5-3-nvfp4 v0.0.7" in bad.detail


def ws_refused(edit, text):
    doc, nonce = ws_load()
    edit_config(doc, edit)
    with pytest.raises(tfa.AttestationFailed) as e:
        tfa.verify_document(doc, nonce, tw.DEFAULT_HOST, tw.SPEC, ws_services(doc))
    bad = next(c for c in e.value.checks if not c.ok)
    assert bad.name == CONFIG_STEP and text in bad.detail, bad.detail


def add_top(block):
    return lambda t: t.rstrip("\n") + "\n" + block


def after(anchor, insert):
    return lambda t: t.replace(anchor, anchor + insert, 1)


def add_arg(*args):
    joined = "".join(f'\n        "{a}",' for a in args)
    return after('"--enable-prefix-caching",', joined)


# --- the current releases pass ----------------------------------------------------------------

CURRENT = {
    "confidential-glm5-3-nvfp4-v0.0.7.json": "vllm",
    "confidential-deepseek-v4-1-flash-v0.0.3.json": "vllm",
    "confidential-gemma4-31b-v0.0.25.json": "vllm",
    "confidential-websearch-v0.5.13.json": "websearch",
    # the releases the 2026-11-12 campaign met (container models, read_only, memory; /tinfoil/models paths)
    "confidential-gemma4-31b-v0.0.30.json": "vllm",
    "confidential-gemma4-31b-v0.0.31.json": "vllm",
    "confidential-deepseek-v4-1-flash-v0.0.10+b200.json": "vllm",
    # its injection check moved from gpt-oss-safeguard-120b to decision-large (SAFEGUARD_MODEL)
    "confidential-websearch-v0.6.0.json": "websearch",
}


@pytest.mark.parametrize("name", sorted(CURRENT))
def test_current_release_configs_pass(name):
    deployment = json.loads((DEPLOYMENTS / name).read_bytes())
    detail = cp.check_deployment(deployment, repo="tinfoilsh/" + name.rsplit("-v", 1)[0], tag="v",
                                 profile=CURRENT[name])
    assert "bound to the measured kernel command line" in detail


@pytest.mark.parametrize("doc_name", ["v3_snp_glm", "v3_tdx_deepseek", "v3_snp_gemma", "v3_snp_websearch"])
def test_signed_predicate_is_the_release_asset(doc_name):
    """The Sigstore-signed predicate is the tinfoil-deployment.json asset itself, and the asset's SHA-256 is the
    signed subject digest: the config we check is the one Tinfoil signed (release assets fetched 2026-10-13)."""
    doc, _ = load(doc_name)
    code = next(c for c in doc["collateral"] if c["id"] == "code")["data"]
    st = json.loads(base64.b64decode(code["sigstore_bundle"]["dsseEnvelope"]["payload"]))
    asset = (DEPLOYMENTS / f"{code['repo'].split('/')[1]}-{code['tag']}.json").read_bytes()
    assert st["subject"] == [{"name": "tinfoil-deployment.json",
                              "digest": {"sha256": hashlib.sha256(asset).hexdigest()}}]
    assert json.loads(asset) == st["predicate"]


def test_yaml_subset_reads_the_configs_like_a_yaml_parser():
    text = base64.b64decode(json.loads((DEPLOYMENTS / "confidential-gemma4-31b-v0.0.25.json").read_bytes())["config"])
    cfg = cp.load_yaml(text.decode())
    c = cfg["containers"][0]
    assert c["command"][:2] == ["--model", "/tinfoil/mpk/mpk-cda2f261f72d80a847eb6fabea1f9949bf14ce5bb323808a8e2e4a9f09018357"]
    assert '{"video":0}' in c["command"] and c["tmpfs"]["/tmp"] == "size=512m,mode=1777,exec"
    assert {"VLLM_USE_V2_MODEL_RUNNER": "0"} in c["env"]


@pytest.mark.parametrize("text", [
    "a: &x 1\nb: *x\n", "a: !!python/object x\n", "a: |\n  x\n", "a: {b: c}\n", "a: 1\na: 2\n", "a:\n\t- x\n",
    "---\na: 1\n", "a: b\n  c\n", "<<: x\n", "a: 'unterminated\n", "a: [x, y\n",
])
def test_yaml_subset_refuses_what_it_does_not_understand(text):
    with pytest.raises(cp.YamlError):
        cp.load_yaml(text)


# --- config weakenings (one per field) -----------------------------------------------------------

def test_egress_allowlist_on_a_model_enclave():
    glm_refused(add_top("networks:\n  web:\n    egress: allowlist\n    allow: [api.example.com]\n"),
                "gives the enclave network access")


def test_egress_open_on_a_model_enclave():
    glm_refused(add_top("networks:\n  web:\n    egress: open\n"), "gives the enclave network access")


def test_container_network_attachment():
    glm_refused(after("    restart: always\n", "    networks: [web]\n"), "attaches a container to a network")


def test_container_secrets():
    glm_refused(after("    restart: always\n", "    secrets:\n      - LOG_SINK_TOKEN\n"), "provisions secrets")


def test_top_level_secrets():
    glm_refused(add_top("secrets:\n  - LOG_SINK_TOKEN\n"), "provisions secrets into the enclave")


def test_attested_keys():
    glm_refused(add_top("attested-keys:\n  - name: escrow\n"), "adds attested keys")


def test_admin_ssh():
    glm_refused(add_top("ssh:\n  authorized-keys: [ssh-ed25519 AAAA]\n"), "administrator SSH")


def test_extra_shim_path():
    glm_refused(after("  paths:\n", "    - /v1/load_lora_adapter\n"), "exposes extra shim paths")


@pytest.mark.parametrize("var", ['VLLM_DEBUG_LOG_API_SERVER_RESPONSE: "true"', 'VLLM_LOGGING_LEVEL: "DEBUG"',
                                 'VLLM_LOG_STATS_INTERVAL: "1"', 'VLLM_NO_USAGE_STATS: "0"',
                                 'OTEL_EXPORTER_OTLP_ENDPOINT: "http://collector:4318"'])
def test_debug_logging_or_telemetry_env(var):
    glm_refused(after("    env:\n", f"      - {var}\n"), "sets the environment variable")


def test_unknown_env():
    glm_refused(after("    env:\n", '      - SOMETHING_NEW: "1"\n'), "unknown environment variable SOMETHING_NEW")


@pytest.mark.parametrize("arg", ["--enable-log-requests", "--enable-log-outputs", "--log-requests",
                                 "--enable_log_requests", "--no-disable-log-requests"])
def test_request_logging_arg(arg):
    glm_refused(add_arg(arg), "logs requests or outputs")


def test_lmcache_connector():
    glm_refused(lambda t: re.sub(r"'\{\"kv_connector_extra_config\".*?'",
                                 '\'{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}\'', t),
                "LMCacheConnectorV1")


def test_non_native_offload_backend():
    glm_refused(lambda t: t.replace('"native"', '"lmcache"'), "--kv-offloading-backend")


def test_cpu_offload_gb():
    glm_refused(add_arg("--cpu-offload-gb", "64"), "offloads model state to CPU memory")


@pytest.mark.parametrize("args", [("--enable-lora",), ("--lora-modules", "x=/tinfoil/x"), ("--max-loras", "4")])
def test_lora(args):
    glm_refused(add_arg(*args), "loads LoRA adapters")


@pytest.mark.parametrize("args, text", [
    (("--otlp-traces-endpoint", "collector:4317"), "exports traces"),
    (("--collect-detailed-traces", "all"), "exports traces"),
    (("--allowed-local-media-path", "/"), "local media"),
    (("--download-dir", "/mnt/nfs"), "fetches weights"),
    (("--load-format", "s3"), "--load-format"),
    (("--trust-remote-code",), "runs code shipped with the model"),
])
def test_other_denied_args(args, text):
    glm_refused(add_arg(*args), text)


def test_remote_model_weights():
    glm_refused(lambda t: re.sub(r'"/tinfoil/mpk/mpk-[0-9a-f]{64}"', '"s3://bucket/glm"', t, count=1), "a URL")


def test_unknown_arg():
    glm_refused(add_arg("--frobnicate"), "unknown argument --frobnicate")


def test_unknown_top_level_key():
    glm_refused(add_top("telemetry: on\n"), "unknown top-level key 'telemetry'")


def test_unpinned_image():
    glm_refused(lambda t: re.sub(r"@sha256:[0-9a-f]{64}", ":latest", t, count=1), "not a ghcr.io/tinfoilsh image pinned")


def test_sidecar_container():
    sidecar = '  - name: "relay"\n    image: "ghcr.io/tinfoilsh/relay@sha256:' + "ab" * 32 + '"\n'
    glm_refused(lambda t: t.replace("\nshim:", "\n" + sidecar + "\nshim:", 1), "exactly one container")


def test_config_hash_mismatch_with_cmdline():
    glm_refused(add_top("# harmless-looking change\n"), "does not hash to the tinfoil-config-hash", rehash=False)


def test_extra_kernel_parameter():
    doc, nonce = load("v3_snp_glm")
    edit_predicate(doc, "code", lambda p: p.update(cmdline=p["cmdline"] + " tinfoil-debug=1"))
    expect_fail(doc, nonce, GLM, services(doc), CONFIG_STEP, "unexpected parameters")


def test_second_config_hash_on_the_cmdline():
    doc, nonce = load("v3_snp_glm")
    edit_predicate(doc, "code", lambda p: p.update(cmdline="tinfoil-config-hash=" + "00" * 32 + " " + p["cmdline"]))
    expect_fail(doc, nonce, GLM, services(doc), CONFIG_STEP, "exactly one tinfoil-config-hash")


def test_deployment_not_matching_the_signed_digest():
    # the enclave names a release digest the signed statement's subject does not have
    doc, nonce = load("v3_snp_glm")
    next(c for c in doc["collateral"] if c["id"] == "code")["data"]["digest"] = "ab" * 32
    expect_fail(doc, nonce, GLM, services(doc), "code provenance (Sigstore)", "signed subject digest")


def test_unknown_deployment_field():
    doc, nonce = load("v3_snp_glm")
    edit_predicate(doc, "code", lambda p: p.update(sidecar_config="eA=="))
    expect_fail(doc, nonce, GLM, services(doc), CONFIG_STEP, "unknown fields")


def test_tdx_document_config_is_checked_too():
    doc, nonce = load("v3_tdx_deepseek")
    edit_config(doc, after('"--enable-auto-tool-choice",', '\n        "--enable-log-requests",'))
    expect_fail(doc, nonce, DEEPSEEK, services(doc), CONFIG_STEP, "logs requests or outputs")


# websearch enclave: open egress is expected; what it is given is pinned

def test_websearch_new_secret():
    ws_refused(after("      - METRICS_API_KEY\n", "      - ANALYTICS_KEY\n"), "provisions new secrets ['ANALYTICS_KEY']")


def test_websearch_changed_pii_enclave():
    ws_refused(lambda t: t.replace("pii-filter.tinfoil.sh", "pii.example.com"), "PII_ENCLAVE")


def test_websearch_attested_keys():
    ws_refused(add_top("attested-keys:\n  - name: escrow\n"), "adds attested keys")


def test_websearch_sidecar():
    sidecar = '  - name: "relay"\n    image: "ghcr.io/tinfoilsh/relay@sha256:' + "ab" * 32 + '"\n'
    ws_refused(lambda t: t.replace("\nnetworks:", "\n" + sidecar + "\nnetworks:", 1), "exactly one container")


def test_websearch_extra_shim_path():
    ws_refused(after("  paths:\n", "    - /debug/pprof\n"), "exposes extra shim paths")


# SAFEGUARD_MODEL may name either injection-check model; every other environment value stays pinned

def ws_release(name, edit=None):
    """The signed deployment of a real websearch release, its config optionally edited and rehashed."""
    deployment = json.loads((DEPLOYMENTS / name).read_bytes())
    if edit:
        text = base64.b64decode(deployment["config"]).decode()
        new = edit(text)
        assert new != text, "the edit did not apply"
        deployment["config"] = base64.b64encode(new.encode()).decode()
        deployment["cmdline"] = re.sub(r"tinfoil-config-hash=[0-9a-f]{64}",
                                       "tinfoil-config-hash=" + hashlib.sha256(new.encode()).hexdigest(),
                                       deployment["cmdline"])
    return cp.check_deployment(deployment, repo=cp.WEBSEARCH_REPO, tag="v", profile="websearch")


V060 = "confidential-websearch-v0.6.0.json"
V0513 = "confidential-websearch-v0.5.13.json"


def test_websearch_safeguard_model_values():
    assert '- SAFEGUARD_MODEL: "decision-large"' in base64.b64decode(
        json.loads((DEPLOYMENTS / V060).read_bytes())["config"]).decode()
    assert "bound to the measured kernel command line" in ws_release(V060)
    assert "bound to the measured kernel command line" in ws_release(V0513)
    # either value passes on either release
    ws_release(V060, lambda t: t.replace('"decision-large"', '"gpt-oss-safeguard-120b"'))
    ws_release(V0513, lambda t: t.replace('"gpt-oss-safeguard-120b"', '"decision-large"'))


@pytest.mark.parametrize("value", ["decision-small", "decision-medium", "gpt-oss-120b", "Decision-Large",
                                   "decision-large ", "", "https://decide.example.com"])
def test_websearch_other_safeguard_model_is_refused(value):
    with pytest.raises(ValueError, match=r"environment \(SAFEGUARD_MODEL\)"):
        ws_release(V060, lambda t: t.replace('"decision-large"', json.dumps(value)))


def test_websearch_other_safeguard_model_is_refused_in_the_attestation():
    ws_refused(lambda t: t.replace("gpt-oss-safeguard-120b", "decision-small"), "SAFEGUARD_MODEL")


@pytest.mark.parametrize("edit, name", [
    (lambda t: t.replace("https://api.tinfoil.sh", "https://api.example.com"), "CONTROL_PLANE_URL"),
    (lambda t: t.replace("tinfoilsh/confidential-pii-cpu", "tinfoilsh/other-pii"), "PII_REPO"),
    (lambda t: t.replace("pii-filter.tinfoil.sh", "pii.example.com"), "PII_ENCLAVE"),
    (lambda t: t.replace('USAGE_REPORTER_ID: "websearch-mcp"', 'USAGE_REPORTER_ID: "other"'), "USAGE_REPORTER_ID"),
    (lambda t: re.sub(r"\n *- USAGE_REPORTER_ID: [^\n]*", "", t), "USAGE_REPORTER_ID"),
    (lambda t: re.sub(r"\n *- SAFEGUARD_MODEL: [^\n]*", "", t), "SAFEGUARD_MODEL"),
    (lambda t: t.replace('      - PII_ENCLAVE:', '      - ENABLE_PII_CHECK: "false"\n      - PII_ENCLAVE:'),
     "ENABLE_PII_CHECK"),
])
def test_websearch_other_env_changes_are_still_refused(edit, name):
    with pytest.raises(ValueError, match=rf"environment \({name}\)"):
        ws_release(V060, edit)


# --- attestation-level changes ------------------------------------------------------------------

def test_measurement_change():
    doc, nonce = load("v3_snp_glm")
    edit_predicate(doc, "code", lambda p: p.update(snp_measurement="ab" * 48))
    expect_fail(doc, nonce, GLM, services(doc), "measurements", "launch measurement differs")


def test_platform_publisher_change():
    doc, nonce = load("v3_snp_glm")
    next(c for c in doc["collateral"] if c["id"] == "platform")["data"]["repo"] = "tinfoilsh/platform-endorsements"
    expect_fail(doc, nonce, GLM, services(doc), "platform endorsements (Sigstore)", "does not trust")


def _snp_policy(doc, fn):
    def change(p):
        for pol in p["policies"].values():
            if pol.get("platform") == "sev-snp":
                fn(pol["sev_snp"])
    return edit_predicate(doc, "platform", change)


@pytest.mark.parametrize("field", ["minimum_tcb", "minimum_launch_tcb"])
def test_lowered_snp_tcb_floor(field):
    doc, nonce = load("v3_snp_glm")
    _snp_policy(doc, lambda pol: pol[field].update(ucode_spl=1))
    expect_fail(doc, nonce, GLM, services(doc), "CPU attestation", f"lowers the {field} microcode SPL")


def test_lowered_snp_firmware_floor():
    doc, nonce = load("v3_snp_glm")
    _snp_policy(doc, lambda pol: pol.update(minimum_api_version="1.0"))
    expect_fail(doc, nonce, GLM, services(doc), "CPU attestation", "lowers the minimum firmware")


def test_provisional_firmware_permitted():
    doc, nonce = load("v3_snp_glm")
    _snp_policy(doc, lambda pol: pol.update(permit_provisional_firmware=True))
    expect_fail(doc, nonce, GLM, services(doc), "CPU attestation", "permits provisional")


def test_lowered_tdx_tcb_floor():
    doc, nonce = load("v3_tdx_deepseek")

    def change(p):
        for pol in p["policies"].values():
            if pol.get("platform") == "tdx":
                pol["tdx"]["minimum_tee_tcb_svn"] = "02000000000000000000000000000000"
    edit_predicate(doc, "platform", change)
    expect_fail(doc, nonce, DEEPSEEK, services(doc), "measurements", "lowers the TEE TCB SVN floor")


def test_platform_release_older_than_the_minimum():
    doc, nonce = load("v3_snp_glm")
    next(c for c in doc["collateral"] if c["id"] == "platform")["data"]["tag"] = "platform-v0.1.0"
    expect_fail(doc, nonce, GLM, services(doc, platform_latest="platform-v0.1.0"),
                "platform endorsements (Sigstore)", "older than platform-v0.1.1")


def test_gpu_shape_change():
    doc, nonce = load("v3_snp_glm")
    edit_predicate(doc, "code", lambda p: p["vm_shape"].update(gpus=8))
    expect_fail(doc, nonce, GLM, services(doc), "NVIDIA GPU attestation (NRAS)", "signed release expects 8")


def test_attestation_format_change():
    doc, nonce = load("v3_snp_glm")
    doc["format"] = "https://tinfoil.sh/predicate/attestation/v4"
    bad = expect_fail(doc, nonce, GLM, services(doc), "document format and nonce",
                      "Tinfoil changed its attestation format ('https://tinfoil.sh/predicate/attestation/v4')")
    assert "Update shh-code" in bad.detail


def test_hpke_key_format_change():
    import test_tinfoil_attestation as ta
    doc, nonce = load("v3_tdx_deepseek")
    cm = json.loads(base64.b64decode(doc["crypto_material"]))
    next(i for i in cm["items"] if i["id"] == "hpke")["format"] = "https://tinfoil.sh/key/x25519-hpke/v2"
    ta.rebind_tdx(doc, nonce, cm=json.dumps(cm).encode())
    expect_fail(doc, nonce, DEEPSEEK, services(doc), "attested keys", "unexpected HPKE key format")


@pytest.mark.parametrize("ids, text", [(("999", tfa.TINFOIL_OWNER_ID), "repository ID"),
                                       ((tfa.REPO_IDS[GLM.repo], "999"), "owner ID"),
                                       ((None, None), "repository ID")])
def test_sigstore_identity_change(ids, text):
    doc, nonce = load("v3_snp_glm")
    svc = services(doc, dsse=fake_dsse(ids_for={GLM.repo: ids}))
    expect_fail(doc, nonce, GLM, svc, "code provenance (Sigstore)", text)


def test_repo_without_pinned_ids_is_refused():
    doc, nonce = load("v3_snp_glm")
    spec = tfa.ModelSpec("glm-5-3", GLM.repo, gpus=4, repo_id="")
    expect_fail(doc, nonce, spec, services(doc), "code provenance (Sigstore)", "no pinned GitHub repository")


def test_every_allowed_repo_is_pinned_by_id():
    for spec in [*tb.MODELS.values(), tw.SPEC]:
        assert spec.repo_id == tfa.REPO_IDS[spec.repo] and spec.owner_id == tfa.TINFOIL_OWNER_ID
    assert tw.SPEC.config_profile == "websearch" and all(s.config_profile == "vllm" for s in tb.MODELS.values())


# --- rollback ------------------------------------------------------------------------------------

@pytest.mark.parametrize("source", ["api.github.com", "github-proxy.tinfoil.sh"])
def test_rollback_to_an_older_release(source):
    doc, nonce = load("v3_snp_glm")
    releasefloor.record(GLM.repo, "v0.0.8")
    # the floor holds against the enclave's own release, whichever source answered the release lookup
    bad = expect_fail(doc, nonce, GLM, services(doc, source=source), "latest release", "refusing the rollback")
    assert "an enclave was already seen running v0.0.8" in bad.detail


def test_rollback_of_the_platform_endorsements():
    doc, nonce = load("v3_snp_glm")
    releasefloor.record(tfa.PLATFORM_REPO, "platform-v0.2.0")
    expect_fail(doc, nonce, GLM, services(doc), "platform endorsements (Sigstore)", "refusing the rollback")


def test_floor_rises_only_after_a_full_attestation(tmp_path):
    releasefloor.persist(tmp_path / "floors.json")
    doc, nonce = load("v3_snp_glm")
    tfa.verify_document(doc, nonce, "glm.example", GLM, services(doc))
    assert releasefloor.floor(GLM.repo) == "v0.0.7" and releasefloor.floor(tfa.PLATFORM_REPO) == "platform-v0.1.1"
    path = tmp_path / "floors.json"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    # a later run (fresh process memory) still refuses an older release
    releasefloor.reset()
    releasefloor.persist(path)
    with pytest.raises(releasefloor.RollbackError, match="refusing the rollback"):
        releasefloor.check(GLM.repo, "v0.0.6")
    releasefloor.check(GLM.repo, "v0.0.7")
    # a failed attestation does not raise it
    doc, nonce = load("v3_snp_glm")
    with pytest.raises(tfa.AttestationFailed):
        tfa.verify_document(doc, bytes(32), "glm.example", GLM, services(doc, latest="v0.0.9"))
    assert releasefloor.floor(GLM.repo) == "v0.0.7"


def test_incognito_writes_no_floors(monkeypatch, tmp_path):
    monkeypatch.setenv("SHH_HOME", str(tmp_path / "shh"))
    b = tb.TinfoilBackend(KEY, http=httpx.Client(), incognito=True)
    b.close()
    releasefloor.record(GLM.repo, "v0.0.7")
    assert releasefloor.floor(GLM.repo) == "v0.0.7"  # kept in memory
    assert not any(tmp_path.rglob(releasefloor.FILE_NAME))
    b = tb.TinfoilBackend(KEY, http=httpx.Client())
    b.close()
    releasefloor.record(GLM.repo, "v0.0.8")
    assert (tmp_path / "shh" / "state" / releasefloor.FILE_NAME).exists()


# --- the transport: TLS key, host, EHBP --------------------------------------------------------

def test_tls_certificate_change(monkeypatch):
    enclave = Enclave(ehbp.ServerForTests(), sse(chunk({"content": "x"}), chunk(finish="stop")), cert=make_cert())
    b = make_backend(enclave, monkeypatch)
    run_and_expect(b, VerificationError, "key other than the attested one")
    assert not b.session_active


def test_host_outside_the_allowed_pattern():
    def router(request):
        return httpx.Response(200, json={"models": {"glm-5-3": {"repo": GLM.repo, "enclaves": {
            "glm.attacker.example": {}, "glm-5-3-x.tinfoil.containers.tinfoil.dev.attacker.example": {},
            "glm-5-3-new.tinfoil.containers.tinfoil.dev": {}}}}})
    b = tb.TinfoilBackend(KEY, http=httpx.Client(transport=httpx.MockTransport(router)), incognito=True)
    hosts = b.candidate_hosts("glm-5-3")
    assert hosts[0] == "glm-5-3-new.tinfoil.containers.tinfoil.dev"
    assert all(h.endswith(".tinfoil.containers.tinfoil.dev") for h in hosts)


def test_router_only_model():
    b = tb.TinfoilBackend(KEY, http=httpx.Client(), incognito=True)
    with pytest.raises(VerificationError, match="not on the Tinfoil allowlist"):
        b.attest("kimi-k2-6")


def test_ehbp_ciphersuite_change(monkeypatch):
    """The enclave answers under another AEAD (ChaCha20-Poly1305 with the same derived key): refused."""
    server = ehbp.ServerForTests()

    def chacha_enclave(request):
        body = request.read()
        _, enc, secret = server.open_request(request.headers[ehbp.ENCAPSULATED_KEY_HEADER], body)
        nonce = os.urandom(32)
        key, base = ehbp.derive_response_keys(secret, enc, nonce)
        frame = ChaCha20Poly1305(key).encrypt(ehbp.chunk_nonce(base, 0), b"data: [DONE]\n\n", None)
        from shh_code import tlspin
        from test_tinfoil_backend import FakeStream
        net = FakeStream(CERT)
        net.pinned_fingerprint = tlspin.spki_sha256(CERT)
        return httpx.Response(200, headers=[("content-type", "text/event-stream"),
                                            (ehbp.RESPONSE_NONCE_HEADER, nonce.hex())],
                              stream=httpx.ByteStream(len(frame).to_bytes(4, "big") + frame),
                              extensions={"network_stream": net})
    b = make_backend(chacha_enclave, monkeypatch, server=server)
    run_and_expect(b, VerificationError, "failed AEAD authentication")
    assert not b.session_active


def test_hpke_key_rotation_mid_session(monkeypatch):
    """After a key rotation the enclave can no longer open our requests; however it says so (a bare 401, or a
    reply sealed under its new key), the session is dropped and the next request attests again."""
    old = ehbp.ServerForTests()
    enclave = Enclave(old, sse(chunk({"content": "x"}), chunk(finish="stop")))
    b = make_backend(enclave, monkeypatch)
    list(b.chat_stream([{"role": "user", "content": "hi"}]))
    enclave.status, enclave.nonce_header = 401, False
    enclave.tamper = lambda sealed: b""
    run_and_expect(b, BackendError, "HPKE key changed")
    assert not b.session_active
    # sealed under a different key than the attested one
    new = ehbp.ServerForTests()
    attests = []
    monkeypatch.setattr(tfa, "verify_document", lambda *a: attests.append(1) or verified(old))

    def rotated(request):
        body = request.read()
        _, enc, secret = old.open_request(request.headers[ehbp.ENCAPSULATED_KEY_HEADER], body)
        other_enc = ehbp.encrypt_request(new.public_key, b"x")
        nonce = os.urandom(32)
        sealed = new.seal_response(other_enc.enc, os.urandom(32), [b"data: [DONE]\n\n"], nonce)
        from shh_code import tlspin
        from test_tinfoil_backend import FakeStream
        net = FakeStream(CERT)
        net.pinned_fingerprint = tlspin.spki_sha256(CERT)
        return httpx.Response(200, headers=[("content-type", "text/event-stream"),
                                            (ehbp.RESPONSE_NONCE_HEADER, nonce.hex())],
                              stream=httpx.ByteStream(sealed), extensions={"network_stream": net})
    b._client_factory = lambda host, fp: (httpx.Client(transport=httpx.MockTransport(rotated)), FakePin())
    run_and_expect(b, VerificationError, "failed AEAD authentication")
    assert attests == [1]  # it attested again before sending, as the session had been dropped
    assert not b.session_active


# --- stale sessions -----------------------------------------------------------------------------

def test_stale_model_session_is_attested_again(monkeypatch):
    now = [1_000_000.0]
    server = ehbp.ServerForTests()
    enclave = Enclave(server, sse(chunk({"content": "x"}), chunk(finish="stop")))
    attests = []
    monkeypatch.setattr(tfa, "verify_document", lambda *a: attests.append(now[0]) or verified(server))

    def attest_handler(request):
        if request.url.path == "/.well-known/tinfoil-proxy":
            return httpx.Response(404)
        return httpx.Response(200, json={"format": "v3"})
    b = tb.TinfoilBackend(KEY, http=httpx.Client(transport=httpx.MockTransport(attest_handler)),
                          services=lambda h: None, clock=lambda: now[0], incognito=True,
                          client_factory=lambda host, fp: (httpx.Client(transport=httpx.MockTransport(enclave)),
                                                           FakePin()))
    b.attest("glm-5-3")
    list(b.chat_stream([{"role": "user", "content": "hi"}]))
    now[0] += tfa.SESSION_TTL_SECONDS - 1
    assert b.session_age() == tfa.SESSION_TTL_SECONDS - 1 and not b.session_expired()  # what /resume reuses
    list(b.chat_stream([{"role": "user", "content": "hi"}]))
    assert len(attests) == 1
    now[0] += 2  # older than 30 minutes now: attested again before the next request is sent
    assert b.session_expired()
    list(b.chat_stream([{"role": "user", "content": "hi"}]))
    assert len(attests) == 2 and attests[1] == now[0]
    assert len(enclave.requests) == 3


def test_stale_websearch_session_is_attested_again(monkeypatch):
    from test_web_tinfoil_ws import HITS, Enclave as WsEnclave, search_result, setup
    fake = WsEnclave(ehbp.ServerForTests(), {"search": search_result(HITS)})
    e, attests = setup(monkeypatch, fake)
    now = [5_000_000.0]
    e._clock = lambda: now[0]
    e.search("q")
    now[0] += tfa.SESSION_TTL_SECONDS - 1
    e.search("q")
    assert len(attests) == 1
    now[0] += 2
    e.search("q")
    assert len(attests) == 2


# --- websearch replies ---------------------------------------------------------------------------

@pytest.mark.parametrize("status", [200, 202, 204])
def test_websearch_refuses_unsealed_2xx_to_a_request(monkeypatch, status):
    from test_web_tinfoil_ws import (
        CERT as WS_CERT,
        HITS,
        Enclave as WsEnclave,
        FakeStream as WsStream,
        search_result,
        setup,
    )
    fake = WsEnclave(ehbp.ServerForTests(), {"search": search_result(HITS)})
    e, _ = setup(monkeypatch, fake)
    e.verify()

    def unsealed(request):
        return httpx.Response(status, stream=httpx.ByteStream(b""), extensions={"network_stream": WsStream(WS_CERT)})
    e._sealed._transport._pinned = httpx.Client(transport=httpx.MockTransport(unsealed))
    with pytest.raises(tw.ResponseUnverified, match="not EHBP-authenticated"):
        e.search("q")
    assert e._summary is None


def test_websearch_unsealed_401_drops_the_session(monkeypatch):
    from test_web_tinfoil_ws import (
        CERT as WS_CERT,
        HITS,
        Enclave as WsEnclave,
        FakeStream as WsStream,
        search_result,
        setup,
    )
    fake = WsEnclave(ehbp.ServerForTests(), {"search": search_result(HITS)})
    e, attests = setup(monkeypatch, fake)
    e.verify()
    e._sealed._transport._pinned = httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(401, stream=httpx.ByteStream(b"no"), extensions={"network_stream": WsStream(WS_CERT)})))
    with pytest.raises(tw.ResponseUnverified, match="HPKE key changed"):
        e.search("q")
    assert e._summary is None

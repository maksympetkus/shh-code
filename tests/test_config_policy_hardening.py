"""Hardening of the Tinfoil config policy after the 2026-10-13 review: characters a Go YAML parser may read as
line breaks, the CVM image version, the shim's paths, upstream port and authentication, the healthcheck,
telemetry off switches and the tie between the websearch profile and its repository."""
from __future__ import annotations

import json

import pytest

from shh_code.attestation import configpolicy as cp
from test_provider_changes import CURRENT, DEPLOYMENTS, after, glm_refused, ws_refused

# --- characters outside printable ASCII ------------------------------------------------------------

def test_lone_cr_cannot_smuggle_a_secrets_key():
    # Go's yaml.v3 reads a lone CR as a line break, so this would be a secrets key there
    glm_refused(lambda t: t.replace("    restart: always\n", "    restart: always\r    secrets:\r      - X\n", 1),
                "carriage return")


@pytest.mark.parametrize("char", ["\r", "\x85", " ", " ", "\x01", "\x0b", "\x0c", "\x1b", "\x7f", "\x9b",
                                  "\t", "\ufeff", "é", "\u200b"])
def test_only_printable_ascii_and_newline(char):
    with pytest.raises(cp.YamlError, match="only printable ASCII"):
        cp.load_yaml(f"a: b{char}c\nd: e\n")
    with pytest.raises(cp.YamlError):
        cp.load_yaml(f'a: "b{char}c"\n')


def test_nel_and_line_separator_end_to_end():
    for sep in ("\x85", " ", " "):
        glm_refused(lambda t, sep=sep: t.replace("    restart: always\n", f"    restart: always{sep}    secrets: [X]\n", 1),
                    f"U+{ord(sep):04X}")


def test_crlf_line_ends_are_still_read():
    assert cp.load_yaml("a: b\r\nc:\r\n  - d\r\n") == {"a": "b", "c": ["d"]}


@pytest.mark.parametrize("name", sorted(CURRENT))
def test_current_configs_are_plain_ascii(name):
    import base64
    raw = base64.b64decode(json.loads((DEPLOYMENTS / name).read_bytes())["config"])
    assert all(32 <= b < 127 or b == 10 for b in raw)


# --- cvm-version ---------------------------------------------------------------------------------

@pytest.mark.parametrize("version,text", [("0.10.9", "older than 0.11.0"), ("0.0.1", "older than 0.11.0"),
                                          ("latest", "no recognisable cvm-version"),
                                          ('"0.14"', "no recognisable cvm-version")])
def test_cvm_version_is_pinned_to_a_minimum(version, text):
    glm_refused(lambda t: t.replace("cvm-version: 0.14.13", f"cvm-version: {version}", 1), text)


def test_cvm_version_is_required():
    glm_refused(lambda t: t.replace("cvm-version: 0.14.13\n", "", 1), "no recognisable cvm-version")


def test_websearch_cvm_version_too():
    ws_refused(lambda t: t.replace("cvm-version: 0.11.0", "cvm-version: 0.9.0", 1), "older than 0.11.0")


# --- shim paths ----------------------------------------------------------------------------------

def test_shim_without_paths_is_refused():
    glm_refused(lambda t: t.split("  paths:\n")[0], "shim path list")


def test_shim_without_chat_completions_is_refused():
    glm_refused(lambda t: t.replace("  paths:\n    - /v1/chat/completions\n", "  paths:\n", 1),
                "without /v1/chat/completions")


def test_websearch_shim_without_mcp_is_refused():
    ws_refused(lambda t: t.replace("  paths:\n    - /mcp\n", "  paths:\n", 1), "without /mcp")


# --- shim upstream port and authentication ---------------------------------------------------------

def glm_accepted(edit):
    """The glm release's deployment with its config edited and the cmdline hash updated; must pass the policy."""
    import base64
    import hashlib
    import re
    deployment = json.loads((DEPLOYMENTS / "confidential-glm5-3-nvfp4-v0.0.7.json").read_bytes())
    text = base64.b64decode(deployment["config"]).decode()
    data = edit(text).encode()
    assert data != text.encode(), "the edit did not apply"
    deployment["config"] = base64.b64encode(data).decode()
    deployment["cmdline"] = re.sub(r"tinfoil-config-hash=[0-9a-f]{64}",
                                   "tinfoil-config-hash=" + hashlib.sha256(data).hexdigest(), deployment["cmdline"])
    return cp.check_deployment(deployment, repo="tinfoilsh/confidential-glm5-3-nvfp4", tag="v0.0.7", profile="vllm")


def test_shim_upstream_port_must_be_the_vllm_port():
    glm_refused(lambda t: t.replace("upstream-port: 8001", "upstream-port: 8002", 1),
                "upstream port '8002' instead of 8001")


def test_shim_upstream_port_follows_the_vllm_port():
    # vLLM moved but the shim left behind: refused; both moved together is still the current shape
    glm_refused(lambda t: t.replace('"--port",\n        "8001"', '"--port",\n        "8002"', 1),
                "upstream port '8001' instead of 8002")
    assert "bound to the measured kernel command line" in glm_accepted(lambda t: t.replace("8001", "8002"))


def test_vllm_default_port_applies_when_the_command_names_none():
    without = lambda t: t.replace('        "--port",\n        "8001",\n', "", 1)  # noqa: E731
    glm_refused(without, "upstream port '8001' instead of 8000")
    assert cp.vllm_port(["--model", "/tinfoil/mpk/x"]) == cp.VLLM_DEFAULT_PORT
    assert cp.vllm_port(["--port=8123"]) == "8123" and cp.vllm_port(["--port", "9"]) == "9"


def test_shim_without_upstream_port_is_refused():
    glm_refused(lambda t: t.replace("  upstream-port: 8001\n", "", 1), "upstream port 'None' instead of 8001")


@pytest.mark.parametrize("value", ["false", "yes", "1", "True", '"true "'])
def test_shim_must_authenticate(value):
    glm_refused(lambda t: t.replace("  authenticated: true\n", f"  authenticated: {value}\n", 1),
                "turns shim authentication off")


def test_shim_without_authenticated_is_refused():
    glm_refused(lambda t: t.replace("  authenticated: true\n", "", 1), "turns shim authentication off (authenticated: 'None')")


def test_websearch_shim_port_and_authentication_are_pinned_too():
    ws_refused(lambda t: t.replace("upstream-port: 8089", "upstream-port: 8090", 1), "upstream port '8090' instead of 8089")
    ws_refused(lambda t: t.replace("  authenticated: true\n", "  authenticated: false\n", 1), "turns shim authentication off")


# --- healthcheck ---------------------------------------------------------------------------------

@pytest.mark.parametrize("test", ['["CMD", "sh", "-c", "curl http://localhost:8001/health"]',
                                  '["CMD", "curl", "-sf", "http://localhost:8001/health", "-d", "x"]',
                                  '["CMD", "curl", "-sf", "http://localhost:8001/v1/chat/completions"]',
                                  '["CMD", "wget", "-q", "http://localhost:8001/health"]',
                                  '["CMD-SHELL", "true"]'])
def test_healthcheck_is_pinned_to_the_current_shape(test):
    glm_refused(lambda t: t.replace('test: ["CMD", "curl", "-sf", "http://localhost:8001/health"]', f"test: {test}", 1),
                "has a healthcheck other than")


def test_healthcheck_durations_must_be_durations():
    glm_refused(lambda t: t.replace("interval: 30s", "interval: always", 1), "not a duration")


# --- telemetry off switches ------------------------------------------------------------------------

@pytest.mark.parametrize("value", ['"0"', '"true"', '""', '"1 "'])
def test_off_switches_accept_only_the_off_value(value):
    glm_refused(after("    env:\n", f"      - DO_NOT_TRACK: {value}\n"), "switches telemetry back on")


def test_off_switch_set_to_off_is_fine():
    deployment = json.loads((DEPLOYMENTS / "confidential-glm5-3-nvfp4-v0.0.7.json").read_bytes())
    import base64
    import hashlib
    import re
    text = base64.b64decode(deployment["config"]).decode()
    data = text.replace("    env:\n", '    env:\n      - DO_NOT_TRACK: "1"\n', 1).encode()
    deployment["config"] = base64.b64encode(data).decode()
    deployment["cmdline"] = re.sub(r"tinfoil-config-hash=[0-9a-f]{64}",
                                   "tinfoil-config-hash=" + hashlib.sha256(data).hexdigest(), deployment["cmdline"])
    cp.check_deployment(deployment, repo="tinfoilsh/confidential-glm5-3-nvfp4", tag="v0.0.7", profile="vllm")


# --- the websearch profile belongs to the websearch repo -------------------------------------------

def test_profile_is_tied_to_the_repo():
    ws = json.loads((DEPLOYMENTS / "confidential-websearch-v0.5.13.json").read_bytes())
    glm = json.loads((DEPLOYMENTS / "confidential-glm5-3-nvfp4-v0.0.7.json").read_bytes())
    with pytest.raises(cp.ConfigPolicyError, match="does not belong to this repository"):
        cp.check_deployment(ws, repo="tinfoilsh/confidential-glm5-3-nvfp4", tag="v1", profile="websearch")
    with pytest.raises(cp.ConfigPolicyError, match="does not belong to this repository"):
        cp.check_deployment(glm, repo=cp.WEBSEARCH_REPO, tag="v1", profile="vllm")
    cp.check_deployment(ws, repo=cp.WEBSEARCH_REPO, tag="v1", profile="websearch")


def test_limits_note_names_the_trusted_build_claim():
    assert "not recompute the SNP launch digest or RTMR2" in cp.__doc__


# --- release floors: clear failures ------------------------------------------------------------------

@pytest.mark.parametrize("tag", ["release-2026-10", "v1.2", "latest", "v01.2.3", ""])
def test_unrecognised_tag_format_is_refused_clearly(tag):
    from shh_code.attestation import releasefloor
    with pytest.raises(releasefloor.RollbackError, match="unrecognised release tag format.*update shh-code"):
        releasefloor.version(tag)
    with pytest.raises(releasefloor.RollbackError, match="unrecognised release tag format"):
        releasefloor.record("tinfoilsh/x", tag)


def test_floor_file_that_cannot_be_written_fails_the_attestation_clearly(tmp_path):
    import os

    from shh_code.attestation import releasefloor, tinfoil as tfa
    from test_tinfoil_attestation import GLM, load, services
    if os.geteuid() == 0:
        pytest.skip("root can write to a read-only directory")
    locked = tmp_path / "locked"
    locked.mkdir(mode=0o500)  # readable (no floors yet), but nothing can be written into it
    releasefloor.persist(locked / "floors.json")
    doc, nonce = load("v3_snp_glm")
    try:
        # the first write is the floor itself, once every check has passed
        with pytest.raises(tfa.AttestationFailed, match="cannot save the release floors to .*--incognito") as e:
            tfa.verify_document(doc, nonce, "glm.example", GLM, services(doc))
    finally:
        locked.chmod(0o700)
    assert e.value.checks[-1].name == "release floor" and not e.value.checks[-1].ok

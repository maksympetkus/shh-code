"""Per-request worker ids: the registry configs glm-5-3 v0.0.16 and gemma4-31b v0.0.39 (tinfoilsh/inference@f1869e0).

The fixtures are live attestations captured on 2026-12-12 at 02:57 UTC with random nonces: v3_snp_glm_worker_ids.json
from glm-5-3-inf19-0 (SEV-SNP) and v3_tdx_gemma_worker_ids.json from gemma4-31b-inf8-0 (TDX). They hold public
attestation material only. Their configs drop `user: 65534:65534`, so the container starts as root, and add
cap_add [SETUID, SETGID, KILL] with SIDECAR_WORKER_IDS=unique, a few pinned environment variables and vLLM options.
The policy accepts exactly that shape and nothing near it (configpolicy._check_caps)."""
from __future__ import annotations

import base64
import copy
import datetime as dt
import json

import pytest

import test_config_layout as tcl
from shh_code.attestation import configpolicy as cp
from shh_code.backends.tinfoil import MODELS

CAPTURED = dt.datetime(2026, 12, 12, 2, 58, tzinfo=dt.UTC).timestamp()


def config(name: str) -> dict:
    doc, _ = tcl.load(name)
    return json.loads(base64.b64decode(tcl.col(doc, "tinfoil-config")["data"]["config_base64"]))


GLM = config("v3_snp_glm_worker_ids")
GEMMA = config("v3_tdx_gemma_worker_ids")
OLD_GLM = config("v3_snp_glm_new_layout")  # v0.0.15: user 65534:65534, no cap_add


def check(cfg: dict) -> str:
    return cp.check_registry_config(cfg, identity="/tinfoil-inference/x", revision="v0.0.16", profile="vllm")


def edited(cfg: dict, edit) -> dict:
    cfg = copy.deepcopy(cfg)
    edit(cfg["containers"][0])
    return cfg


def set_env(name: str, value: str | None):
    def edit(c):
        c["env"] = [e for e in c["env"] if name not in e] + ([{name: value}] if value is not None else [])
    return edit


def set_arg(flag: str, value: str):
    def edit(c):
        i = c["command"].index(flag)
        c["command"][i + 1] = value
    return edit


def refused(cfg: dict, text: str, *, unknown: bool = False) -> str:
    with pytest.raises(cp.ConfigPolicyError) as e:
        check(cfg)
    assert text in str(e.value), str(e.value)
    assert (cp.OUTDATED in str(e.value)) == unknown, str(e.value)
    return str(e.value)


# --- the live documents ------------------------------------------------------------------------------------------

def test_the_live_glm_v0_0_16_document_verifies_in_full():
    doc, nonce = tcl.load("v3_snp_glm_worker_ids")
    v = tcl.verify(doc, nonce, svc=tcl.services(doc, now=CAPTURED))
    assert all(c.ok for c in v.checks)
    assert (v.repo, v.tag, v.platform, v.gpus) == ("/tinfoil-inference/glm-5-3", "v0.0.16", "SEV-SNP", 4)


def test_the_live_gemma_v0_0_39_document_verifies_in_full():
    doc, nonce = tcl.load("v3_tdx_gemma_worker_ids")
    v = tcl.verify(doc, nonce, MODELS["gemma4-31b"], tcl.services(doc, now=CAPTURED))
    assert all(c.ok for c in v.checks)
    assert (v.repo, v.tag, v.platform, v.gpus) == ("/tinfoil-inference/gemma4-31b", "v0.0.39", "TDX", 1)


def test_the_live_configs_have_the_reviewed_shape():
    for cfg in (GLM, GEMMA):
        c = cfg["containers"][0]
        assert "user" not in c and c["cap_add"] == ["SETUID", "SETGID", "KILL"]
        assert {"SIDECAR_WORKER_IDS": "unique"} in c["env"]
        assert "uid=65534,gid=65534" in c["tmpfs"]["/home/model"]
        assert check(cfg).startswith("one pinned vLLM container")


def test_v0_0_15_with_user_nobody_and_no_capabilities_is_still_accepted():
    c = OLD_GLM["containers"][0]
    assert c["user"] == "65534:65534" and "cap_add" not in c
    assert check(OLD_GLM)


def test_explicit_root_with_worker_ids_is_accepted():
    for user in ("0:0", "root"):
        assert check(edited(GLM, lambda c, u=user: c.__setitem__("user", u)))


# --- capabilities ------------------------------------------------------------------------------------------------

def test_an_extra_capability_is_refused():
    for cap in ("SYS_ADMIN", "NET_ADMIN", "DAC_OVERRIDE", "NET_RAW"):
        refused(edited(GLM, lambda c, x=cap: c["cap_add"].append(x)), f"extra: {cap}")


def test_a_missing_kill_is_refused():
    refused(edited(GLM, lambda c: c["cap_add"].remove("KILL")), "missing: KILL")


def test_a_repeated_capability_is_refused():
    refused(edited(GLM, lambda c: c["cap_add"].append("KILL")), "(repeated)")


def test_a_cap_prefixed_spelling_is_refused():
    refused(edited(GLM, lambda c: c.__setitem__("cap_add", ["CAP_SETUID", "CAP_SETGID", "CAP_KILL"])), "extra:")


def test_capabilities_without_unique_worker_ids_are_refused():
    refused(edited(GLM, set_env("SIDECAR_WORKER_IDS", None)), "without SIDECAR_WORKER_IDS=unique")
    refused(edited(GLM, set_env("SIDECAR_WORKER_IDS", "shared")), "unreviewed value", unknown=True)


def test_capabilities_for_a_container_running_as_nobody_are_refused():
    refused(edited(GLM, lambda c: c.__setitem__("user", "65534:65534")), "runs as 65534:65534")


def test_a_user_other_than_nobody_or_root_is_refused():
    for user in ("1000:1000", "0:65534", "65534:0", "nobody", "model"):
        refused(edited(GLM, lambda c, u=user: c.__setitem__("user", u)), "not 65534:65534 (nobody) or root",
                unknown=True)
        refused(edited(OLD_GLM, lambda c, u=user: c.__setitem__("user", u)), "not 65534:65534 (nobody) or root",
                unknown=True)


def test_root_without_worker_ids_is_refused():
    refused(edited(OLD_GLM, lambda c: c.__setitem__("user", "0:0")), "as root without per-request worker ids")


def test_privileged_stays_refused():
    refused(edited(GLM, lambda c: c.__setitem__("privileged", True)), "runs a privileged container")


def test_home_must_be_a_tmpfs_owned_by_nobody():
    for opts in ("size=20g,mode=0700,exec", "size=20g,mode=0700,exec,uid=0,gid=0", "size=20g,uid=65534,gid=0"):
        refused(edited(GLM, lambda c, o=opts: c["tmpfs"].__setitem__("/home/model", o)), "owned by 65534:65534")
    refused(edited(GLM, lambda c: c["tmpfs"].__setitem__("/home/model", "uid=65534,gid=65534,uid=0")),
            "sets the tmpfs uid twice")
    refused(edited(GLM, lambda c: c["tmpfs"].pop("/home/model")), "owned by 65534:65534")


def test_capabilities_on_an_older_cvm_image_are_refused():
    cfg = copy.deepcopy(GLM)
    cfg["cvm-version"] = cfg["cvm-version"].replace("0.15.8+", "0.15.7+")
    refused(cfg, "older than 0.15.8")


# --- environment -------------------------------------------------------------------------------------------------

def test_shared_request_workers_are_refused():
    for value in ("shared", "single-use"):
        refused(edited(GLM, set_env("SIDECAR_REQUEST_WORKERS", value)), "kept apart from each other")


def test_sidecar_logging_stays_refused():
    for name in ("SIDECAR_LOG_STAGE_TIMES", "SIDECAR_LOG_REQUESTS"):
        refused(edited(GLM, set_env(name, "1")), "changes logging")


@pytest.mark.parametrize("name,value", [
    ("SIDECAR_START_LIMIT_MINUTES", "120"),
    ("SIDECAR_END_PAUSE_SECONDS", "0"),
    ("SINGLE_USE_SECCOMP_REFUSE_UNLISTED", "0"),
    ("SIDECAR_REGEX_CONSTRAINTS", "allow"),
    ("SIDECAR_PROCESSOR_ARGUMENTS", "max_soft_tokens=70,140,280,560,1120,2240"),
    ("VLLM_GRAMMAR_REPETITION_DETECTION", "0"),
])
def test_a_changed_pinned_environment_value_is_refused(name, value):
    refused(edited(GEMMA, set_env(name, value)), "unreviewed value", unknown=True)


# --- vLLM arguments ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("backend", ["mori", "nixl_ep", "mooncake_ep", "deepep_low_latency", "flashinfer_nvlink_one_sided",
                                     "naive", "MNNVL"])
def test_another_all2all_backend_is_refused(backend):
    refused(edited(GLM, set_arg("--all2all-backend", backend)), "not one of allgather_reducescatter")


def test_another_load_strategy_is_refused():
    refused(edited(GLM, set_arg("--safetensors-load-strategy", "eager")), "not one of prefetch")


def test_a_changed_effort_map_is_refused():
    for value in ('{"none":"low","minimal":"low","medium":"high","xhigh":"max","low":"max"}',
                  '{"none":"low"}', '"max"', "not json"):
        refused(edited(GLM, set_arg("--reasoning-effort-map", value)), "--reasoning-effort-map")
    # the same map with its keys in another order and other spacing is the same map
    assert check(edited(GLM, set_arg("--reasoning-effort-map",
                                     '{"xhigh": "max", "medium": "high", "minimal": "low", "none": "low"}')))


def test_another_load_format_is_refused():
    for fmt in ("tensorizer", "runai_streamer_sharded", "dummy", "fastsafetensors2"):
        refused(edited(GEMMA, set_arg("--load-format", fmt)), "--load-format")

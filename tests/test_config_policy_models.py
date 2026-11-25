"""The container keys the 2026-11-12 campaign met (Phase 32): `models`, `read_only` and `memory` on the container,
weights loaded from /tinfoil/models/<name>, and the plain "update shh-code" wording when a release uses a
setting the policy has not reviewed. The configs are the real, public tinfoil-deployment.json release assets of
gemma4-31b v0.0.30/v0.0.31 and deepseek-v4-1-flash v0.0.10+b200 (fetched 2026-11-13)."""
from __future__ import annotations

import base64
import hashlib
import json
import re
from pathlib import Path

import pytest

from shh_code import agent as ag
from shh_code.attestation import configpolicy as cp

DEPLOYMENTS = Path(__file__).parent / "fixtures" / "tinfoil" / "deployments"
GEMMA = "confidential-gemma4-31b-v0.0.30.json"
GEMMA_NEXT = "confidential-gemma4-31b-v0.0.31.json"
DEEPSEEK = "confidential-deepseek-v4-1-flash-v0.0.10+b200.json"


def predicate(name: str, edit=None) -> dict:
    p = json.loads((DEPLOYMENTS / name).read_bytes())
    if edit is not None:
        text = base64.b64decode(p["config"]).decode()
        new = edit(text)
        assert new != text, "the edit did not apply"
        data = new.encode()
        p["config"] = base64.b64encode(data).decode()
        p["cmdline"] = re.sub(r"tinfoil-config-hash=[0-9a-f]{64}",
                              "tinfoil-config-hash=" + hashlib.sha256(data).hexdigest(), p["cmdline"])
    return p


def check(name: str, edit=None) -> str:
    repo = "tinfoilsh/" + name.rsplit("-v", 1)[0]
    return cp.check_deployment(predicate(name, edit), repo=repo, tag="vX", profile="vllm")


def refused(name: str, edit, text: str, *, unknown: bool) -> str:
    with pytest.raises(cp.ConfigPolicyError) as e:
        check(name, edit)
    msg = str(e.value)
    assert text in msg, msg
    assert "configpolicy.py" not in msg
    if unknown:
        assert msg.startswith(cp.OUTDATED + " (Tinfoil's "), msg
    else:
        assert msg.endswith("; shh-code refuses it") and cp.OUTDATED not in msg, msg
    return msg


# --- the real releases pass ----------------------------------------------------------------------

@pytest.mark.parametrize("name", [GEMMA, GEMMA_NEXT, DEEPSEEK])
def test_campaign_releases_pass(name):
    assert "bound to the measured kernel command line" in check(name)


def test_the_fixtures_carry_the_keys_in_question():
    gemma = cp.load_yaml(base64.b64decode(predicate(GEMMA)["config"]).decode())["containers"][0]
    deepseek = cp.load_yaml(base64.b64decode(predicate(DEEPSEEK)["config"]).decode())["containers"][0]
    assert gemma["models"] == ["gemma-4-31b", "gemma-4-31b-assistant"] and gemma["memory"] == "64g"
    assert deepseek["read_only"] == "true"


# --- read_only -----------------------------------------------------------------------------------

def test_read_only_false_is_refused_as_a_weakening():
    # absent already means a read-only root file system in cvmimage, so false is a change for the worse
    refused(DEEPSEEK, lambda t: t.replace("read_only: true", "read_only: false"), "root file system writable",
            unknown=False)


@pytest.mark.parametrize("value", ["yes", "1", "True", "[true]"])
def test_read_only_other_values_are_unknown(value):
    refused(DEEPSEEK, lambda t: t.replace("read_only: true", f"read_only: {value}"), "read_only", unknown=True)


def test_read_only_absent_still_passes():
    assert check(DEEPSEEK, lambda t: t.replace("  read_only: true\n", ""))


# --- container models and the weight paths -------------------------------------------------------

def test_granting_an_undeclared_model_is_refused():
    refused(GEMMA, lambda t: t.replace('models: ["gemma-4-31b", "gemma-4-31b-assistant"]',
                                       'models: ["gemma-4-31b", "other-model"]'), "undeclared model 'other-model'",
            unknown=False)


def test_granting_a_model_twice_is_refused():
    refused(GEMMA, lambda t: t.replace('models: ["gemma-4-31b", "gemma-4-31b-assistant"]',
                                       'models: ["gemma-4-31b", "gemma-4-31b"]'), "a model twice", unknown=False)


def test_container_models_must_be_a_list_of_names():
    refused(GEMMA, lambda t: t.replace('models: ["gemma-4-31b", "gemma-4-31b-assistant"]', 'models: all'),
            "not a list of strings", unknown=False)


def test_model_path_must_be_granted_to_the_container():
    # declared at the top level, but not granted: the container could not read it; a path naming it is refused
    refused(GEMMA, lambda t: t.replace('models: ["gemma-4-31b", "gemma-4-31b-assistant"]', 'models: ["gemma-4-31b"]'),
            "draft model", unknown=False)


@pytest.mark.parametrize("path", ["/tinfoil/models/elsewhere", "/tinfoil/models/../mpk/x", "/data/gemma-4-31b",
                                  "/tinfoil/models/gemma-4-31b/../../etc"])
def test_model_path_outside_the_granted_packs_is_refused(path):
    refused(GEMMA, lambda t: t.replace('"--model", "/tinfoil/models/gemma-4-31b"', f'"--model", "{path}"'),
            "--model", unknown=False)


def test_legacy_pack_path_must_name_a_declared_pack():
    other = "0" * 64
    refused(DEEPSEEK, lambda t: re.sub(r"/tinfoil/mpk/mpk-[0-9a-f]{64}", f"/tinfoil/mpk/mpk-{other}", t),
            "model pack the config does not declare", unknown=False)


def test_model_pack_reference_in_an_unknown_form_is_unknown():
    refused(DEEPSEEK, lambda t: re.sub(r"mpk: [0-9a-f]{64}_", "mpk: emwp:", t), "model pack", unknown=True)


def test_model_names_must_not_repeat():
    refused(GEMMA, lambda t: t.replace('name: "gemma-4-31b-assistant"', 'name: "gemma-4-31b"'),
            "repeated model name", unknown=False)


def test_encrypted_model_entries_stay_unknown():
    refused(GEMMA, lambda t: t.replace('    mpk: "2d92', '    emwp: "x"\n    mpk: "2d92'), "model entry key 'emwp'",
            unknown=True)


# --- memory --------------------------------------------------------------------------------------

@pytest.mark.parametrize("value", ["32g", "512m", "1.5G", "64GiB", "1024"])
def test_memory_limits_in_docker_units_pass(value):
    assert check(GEMMA, lambda t: t.replace("memory: 64g", f"memory: {value}"))


def test_memory_in_another_form_is_unknown():
    refused(GEMMA, lambda t: t.replace("memory: 64g", "memory: lots"), "memory limit", unknown=True)


# --- the keys that widen access are still refused by name ------------------------------------------

@pytest.mark.parametrize("insert,text", [
    ("    volumes: [\"/:/host\"]\n", "mounts volumes"),
    ("    networks: [\"open\"]\n", "attaches a container to a network"),
    ("    secrets: [\"X\"]\n", "provisions secrets"),
    ("    cvm_admin: true\n", "unknown container key 'cvm_admin'"),
    ("    entrypoint: [\"sh\"]\n", "unknown container key 'entrypoint'"),
])
def test_widening_container_keys_still_fail_closed(insert, text):
    edit = lambda t: t.replace("    runtime: nvidia\n", "    runtime: nvidia\n" + insert, 1)  # noqa: E731
    refused(GEMMA, edit, text, unknown="unknown" in text)


def test_unknown_container_key_reads_as_update_shh_code():
    msg = refused(DEEPSEEK, lambda t: t.replace("read_only: true", "read_only: true\n  frobnicate: x"),
                  "unknown container key 'frobnicate'", unknown=True)
    assert msg.startswith("this enclave's configuration uses settings this version of shh-code doesn't know yet; "
                          "update shh-code")


# --- the new environment variables and arguments ----------------------------------------------------

def test_pinned_env_with_another_value_is_unknown():
    refused(DEEPSEEK, lambda t: t.replace("TINFOIL_TUNING_MODE: require", "TINFOIL_TUNING_MODE: off"),
            "TINFOIL_TUNING_MODE to the unreviewed value 'off'", unknown=True)


def test_pinned_cache_dir_cannot_move():
    refused(DEEPSEEK, lambda t: t.replace("VLLM_CACHE_ROOT: /root/.cache/vllm", "VLLM_CACHE_ROOT: /tinfoil/x"),
            "VLLM_CACHE_ROOT", unknown=True)


def test_logging_env_is_still_refused_by_reason():
    refused(DEEPSEEK, lambda t: t.replace("  - TINFOIL_PREFILL_GRAPHS: '1'\n",
                                          "  - TINFOIL_PREFILL_GRAPHS: '1'\n  - TINFOIL_LOG_PROMPTS: '1'\n"),
            "changes logging", unknown=False)


@pytest.mark.parametrize("flag", ["--enable-chunked-prefill", "--trust-request-mm-kwargs", "--cudagraph-metrics"])
def test_new_flags_take_no_value(flag):
    with pytest.raises(ValueError, match="gives the flag"):
        cp.check_vllm_args(["--model", "/tinfoil/mpk/mpk-" + "a" * 64, f"{flag}=1"])


# --- what the user sees -----------------------------------------------------------------------------

REASON = ("attestation check 'enclave config policy' failed for deepseek-v4-1-flash-inf16-0.tinfoil.containers."
          f"tinfoil.dev: {cp.OUTDATED} (Tinfoil's tinfoilsh/confidential-deepseek-v4-1-flash v0.0.11 config has the "
          "unknown container key 'frobnicate')")


def test_sub_agent_failure_reads_plainly():
    text = ag.verification_failed_text(REASON, what="a reply in a sub-agent",
                                       outcome=ag.DISCARDED + ", and this turn was stopped")
    assert text.startswith("⚠ This enclave's configuration uses settings this version of shh-code doesn't know yet; "
                           "update shh-code (Tinfoil's")
    assert text.endswith("Nothing was sent to that enclave, and this turn was stopped.")
    assert "couldn't confirm" not in text and "/attest" not in text and "configpolicy" not in text


def test_main_reply_failure_reads_plainly_and_flags_the_turn():
    assert ag.verification_failed_text(REASON).endswith("Nothing was sent to that enclave.")
    assert ag.policy_outdated(REASON) and not ag.policy_outdated("response signature did not verify")
    assert "/attest" not in ag.OUTDATED_NEXT


def test_turn_result_carries_the_outdated_flag():
    class _Backend:
        def drop_session(self):
            pass

    class _UI:
        utf8 = True

        def __init__(self):
            self.errors = []

        def error(self, text):
            self.errors.append(text)

    fake = type("A", (), {})()
    fake.backend, fake.ui = _Backend(), _UI()
    result = ag.Agent._verification_failed(fake, REASON)
    assert result.status == "verification_failed" and result.outdated and not result.dropped
    assert "update shh-code" in fake.ui.errors[0]
    plain = ag.Agent._verification_failed(fake, "response signature did not verify")
    assert not plain.outdated


def test_scrub_model_refusal_reads_plainly():
    from shh_code.backends.base import VerificationError
    from shh_code.web import webtools as wt

    class _Sessions:
        def backend_for(self, model, on_new=None):
            raise VerificationError(REASON)

    class _Web:
        routing = type("R", (), {"outbound_model": "gemma4-31b"})()

        def next_scrub_label(self):
            return "scrub#1"

    fake = type("A", (), {})()
    fake.web, fake.model, fake.sessions = _Web(), "glm-5-3", _Sessions()
    fake._cancelled = lambda: False
    fake.ui = type("U", (), {"set_status": lambda self, *a: None})()
    with pytest.raises(wt.ScrubRefused) as e:
        wt.run_scrub_model(fake, "query")
    msg = str(e.value)
    assert "was not used: this enclave's configuration uses settings this version of shh-code doesn't know yet; "\
           "update shh-code" in msg
    assert "attestation failed" not in msg and "/attest" not in msg


# --- the deepseek +b300 lines (reviewed 2026-11-19) ------------------------------------------------
# Real tinfoil-deployment.json assets of v0.0.10+b300 and v0.0.10+b300-throughput, fetched 2026-11-19. Both set
# FLASHINFER_AUTOTUNE_TIMER=cuda_event; the throughput line also passes --stream-interval 16. Each is allowed at
# exactly that value.
B300 = "confidential-deepseek-v4-1-flash-v0.0.10+b300.json"
B300_THROUGHPUT = "confidential-deepseek-v4-1-flash-v0.0.10+b300-throughput.json"


@pytest.mark.parametrize("name", [B300, B300_THROUGHPUT])
def test_b300_releases_pass(name):
    assert "bound to the measured kernel command line" in check(name)


def test_autotune_timer_globaltimer_still_passes():
    # cuda_event is the fixture's own value (test_b300_releases_pass); the earlier value stays allowed
    assert check(B300, lambda t: t.replace('FLASHINFER_AUTOTUNE_TIMER: "cuda_event"',
                                           'FLASHINFER_AUTOTUNE_TIMER: "globaltimer"'))


@pytest.mark.parametrize("value", ["cupti", "CUDA_EVENT", "auto", ""])
def test_autotune_timer_other_values_are_unknown(value):
    refused(B300, lambda t: t.replace('FLASHINFER_AUTOTUNE_TIMER: "cuda_event"', f'FLASHINFER_AUTOTUNE_TIMER: "{value}"'),
            "FLASHINFER_AUTOTUNE_TIMER", unknown=True)


@pytest.mark.parametrize("value", ["1", "8", "17", "160", "016"])
def test_stream_interval_other_values_are_refused(value):
    msg = refused(B300_THROUGHPUT, lambda t: t.replace('"--stream-interval",\n        "16"',
                                                       f'"--stream-interval",\n        "{value}"'),
                  "--stream-interval", unknown=False)
    assert "not one of 16" in msg


def test_stream_interval_is_checked_in_the_equals_form_too():
    assert check(B300_THROUGHPUT, lambda t: t.replace('"--stream-interval",\n        "16"', '"--stream-interval=16"'))
    refused(B300_THROUGHPUT, lambda t: t.replace('"--stream-interval",\n        "16"', '"--stream-interval=4"'),
            "--stream-interval", unknown=False)


def test_stream_interval_needs_a_value():
    refused(B300_THROUGHPUT, lambda t: t.replace('"--stream-interval",\n        "16",\n', '"--stream-interval",\n'),
            "--stream-interval without a value", unknown=False)

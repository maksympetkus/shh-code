"""What a Tinfoil enclave is configured to do, checked against an explicit local policy.

A Tinfoil release ships tinfoil-deployment.json, built by tinfoilsh/measure-image-action. Its `config` field
is the enclave's tinfoil-config.yml, base64-encoded, and its `cmdline` is the kernel command line, which
carries `tinfoil-config-hash=<sha256 of those config bytes>`. The command line is part of the measured
launch (the SEV-SNP launch digest; RTMR2 on TDX), and the guest refuses to boot when the config disk does
not hash to that value, so the config is bound to the measurement the enclave attests.

LIMITS: the link from this command line to the attested measurement is Tinfoil's signed build claim (the
same Sigstore-signed predicate carries cmdline and snp_measurement/tdx_measurement side by side). shh-code
does not recompute the SNP launch digest or RTMR2 from the kernel, initrd and command line; it trusts that the
signed measurement was computed from the signed command line by measure-image-action.

The whole deployment file is also the Sigstore-signed predicate of the release (actions/attest with
predicate-path tinfoil-deployment.json, predicate type snp-tdx-multiplatform/v1): checked on 2026-10-13, the
signed predicate of each of the four current releases equals the release asset, and the asset's SHA-256
equals the signed subject digest. So everything here comes from the verified DSSE payload, the same
predicate whose snp_measurement and tdx_measurement the attestation compares; nothing is downloaded.

Matching the measurement only says "this is the release Tinfoil signed". This module decides whether that
release is one we accept: what containers run, with which arguments and environment, whether they can
reach the network, what secrets or keys are provisioned and which paths the shim exposes. Anything it
does not know is refused (fail closed), with the plain OUTDATED message: the remedy is a newer shh-code whose
policy has reviewed the setting. The allowlists were built from the releases current on 2026-10-13:
  tinfoilsh/confidential-glm5-3-nvfp4 v0.0.7, confidential-deepseek-v4-1-flash v0.0.3,
  confidential-gemma4-31b v0.0.25 and confidential-websearch v0.5.13
and extended on 2026-11-13 for gemma4-31b v0.0.30/v0.0.31 and deepseek-v4-1-flash v0.0.10+b200 (container
models, read_only and memory, weights under /tinfoil/models, new pinned environment and four vLLM options; see
MODEL_CONTAINER and docs/PRIVACY-AUDIT.md). Their deployment files are test fixtures in
tests/fixtures/tinfoil/deployments/. On 2026-12-12 they were extended for the registry configs glm-5-3 v0.0.16 and
gemma4-31b v0.0.39 (tinfoilsh/inference@f1869e0, per-request worker ids: _check_caps, new pinned environment and four
vLLM options), captured live in tests/fixtures/tinfoil/v3_snp_glm_worker_ids.json and v3_tdx_gemma_worker_ids.json.

What it cannot judge: the container images are pinned by digest, but what code they hold is not inspected.

The YAML is read with a deliberately small parser (load_yaml) that accepts only the constructs these
configs use and refuses everything else (anchors, aliases, tags, block scalars, flow mappings, duplicate
keys, tabs), so a config cannot be written to mean one thing to us and another to Tinfoil's Go parser.
After CRLF line ends are normalised, only printable ASCII and \n may appear: a lone CR, NEL (U+0085), the
Unicode line and paragraph separators and every other control or non-ASCII character are refused, since
some YAML parsers treat some of them as line breaks and this one does not.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import re

from .. import jsondepth

MAX_CONFIG_BYTES = 1 << 20  # the guest reads at most 1 MiB from its config disk
# What the user is told when a release uses a setting this policy has never seen (a new key, argument,
# environment variable or value). It is not a judgement that the setting is unsafe, only that nobody has
# reviewed it yet, so the remedy is a newer shh-code (whose policy has), never a weaker check. agent.py and the
# web tools look for this text to show it plainly instead of the generic verification-failure advice.
OUTDATED = "this enclave's configuration uses settings this version of shh-code doesn't know yet; update shh-code"


class ConfigPolicyError(ValueError):
    pass


class UnknownSetting(ValueError):
    """A setting the policy has not reviewed (as opposed to one it refuses for a stated reason)."""


def _refuse(repo: str, tag: str, reason: str, *, unknown: bool = False) -> ConfigPolicyError:
    if unknown:
        return ConfigPolicyError(f"{OUTDATED} (Tinfoil's {repo} {tag} config {reason})")
    return ConfigPolicyError(f"Tinfoil's {repo} {tag} config {reason}; shh-code refuses it")


# ------------------------------------------------------------------------------------------------
# A strict YAML subset

class YamlError(ValueError):
    pass


_KEY_RE = re.compile(r"^([A-Za-z0-9_./-]+):(?: |$)")
_FORBIDDEN_START = set("{&*!|>%@`?")


def _scan(text: str, lineno: int) -> tuple[str, int]:
    """Strip a trailing comment outside quotes. Returns (content, net change in '[' depth)."""
    out, depth, i, quote = [], 0, 0, None
    while i < len(text):
        ch = text[i]
        if quote == '"':
            if ch == "\\":
                out.append(text[i:i + 2])
                i += 2
                continue
            if ch == '"':
                quote = None
        elif quote == "'":
            if ch == "'":
                if text[i + 1:i + 2] == "'":
                    out.append("''")
                    i += 2
                    continue
                quote = None
        else:
            before = "".join(out).rstrip()
            if ch in "\"'" and (not before or before[-1] in ":-[,"):
                quote = ch
            elif ch == "#" and (i == 0 or text[i - 1] == " "):
                break
            elif ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
        out.append(ch)
        i += 1
    if quote is not None:
        raise YamlError(f"line {lineno}: quoted scalar runs past the end of the line")
    return "".join(out).rstrip(), depth


def _lines(text: str) -> list[list]:
    """Logical lines [indent, content, lineno], comments and blank lines removed, multi-line flow sequences joined."""
    out: list[list] = []
    pending: list | None = None
    depth = 0
    for n, raw in enumerate(text.split("\n"), 1):
        if "\t" in raw:
            raise YamlError(f"line {n}: tab character")
        content, delta = _scan(raw, n)
        if pending is not None:
            if content.strip():
                pending[1] += " " + content.strip()
                depth += delta
            if depth < 0:
                raise YamlError(f"line {n}: unbalanced ]")
            if depth == 0:
                out.append(pending)
                pending = None
            continue
        if not content.strip():
            continue
        stripped = content.lstrip(" ")
        if stripped.startswith(("---", "...")) or stripped.startswith("%"):
            raise YamlError(f"line {n}: document markers and directives are not supported")
        entry = [len(content) - len(stripped), stripped, n]
        depth = delta
        if depth < 0:
            raise YamlError(f"line {n}: unbalanced ]")
        if depth > 0:
            pending = entry
        else:
            out.append(entry)
    if pending is not None:
        raise YamlError(f"line {pending[2]}: flow sequence is never closed")
    return out


_ESCAPES = {'"': '"', "\\": "\\", "/": "/", "n": "\n", "t": "\t", "r": "\r", "0": "\0"}


def _double(text: str, i: int) -> tuple[str, int]:
    out: list[str] = []
    i += 1
    while i < len(text):
        ch = text[i]
        if ch == '"':
            return "".join(out), i + 1
        if ch == "\\":
            esc = text[i + 1:i + 2]
            if esc in _ESCAPES:
                out.append(_ESCAPES[esc])
                i += 2
                continue
            m = re.match(r"(x[0-9A-Fa-f]{2}|u[0-9A-Fa-f]{4})", text[i + 1:])
            if not m:
                raise YamlError(f"unsupported escape \\{esc}")
            out.append(chr(int(m.group(0)[1:], 16)))
            i += 1 + len(m.group(0))
            continue
        out.append(ch)
        i += 1
    raise YamlError("unterminated double-quoted scalar")


def _single(text: str, i: int) -> tuple[str, int]:
    out, i = [], i + 1
    while i < len(text):
        if text[i] == "'":
            if text[i + 1:i + 2] == "'":
                out.append("'")
                i += 2
                continue
            return "".join(out), i + 1
        out.append(text[i])
        i += 1
    raise YamlError("unterminated single-quoted scalar")


def _plain(text: str, flow: bool) -> str:
    if not text or text[0] in _FORBIDDEN_START or text[0] in "-[]," and (len(text) == 1 or text[1] == " "):
        raise YamlError(f"unsupported value {text[:40]!r}")
    if ": " in text or text.endswith(":") or " #" in text:
        raise YamlError(f"ambiguous plain scalar {text[:40]!r}")
    if flow and any(c in text for c in ",[]{}"):
        raise YamlError(f"unsupported flow value {text[:40]!r}")
    return text


def _scalar(text: str, flow: bool = False) -> str:
    text = text.strip()
    if text.startswith('"'):
        value, end = _double(text, 0)
    elif text.startswith("'"):
        value, end = _single(text, 0)
    else:
        return _plain(text, flow)
    if text[end:].strip():
        raise YamlError(f"text after a quoted scalar: {text[end:end + 40]!r}")
    return value


def _flow_seq(text: str) -> list:
    if not text.startswith("["):
        raise YamlError("a flow sequence must start with [")
    items: list = []
    i, n = 1, len(text)
    while True:
        while i < n and text[i] == " ":
            i += 1
        if i < n and text[i] == "]" and not items:
            i += 1
            break
        if i >= n:
            raise YamlError("unterminated flow sequence")
        if text[i] == '"':
            value, i = _double(text, i)
        elif text[i] == "'":
            value, i = _single(text, i)
        else:
            j = i
            while j < n and text[j] not in ",]":
                j += 1
            value, i = _plain(text[i:j].strip(), True), j
        items.append(value)
        while i < n and text[i] == " ":
            i += 1
        if i < n and text[i] == ",":
            i += 1
            while i < n and text[i] == " ":
                i += 1
            if i < n and text[i] == "]":  # one trailing comma, as YAML allows (the vLLM command lists use it)
                i += 1
                break
            continue
        if i < n and text[i] == "]":
            i += 1
            break
        raise YamlError("malformed flow sequence")
    if text[i:].strip():
        raise YamlError(f"text after a flow sequence: {text[i:i + 40]!r}")
    return items


def _inline(text: str):
    text = text.strip()
    if text.startswith("["):
        return _flow_seq(text)
    return _scalar(text)


def _is_item(content: str) -> bool:
    return content == "-" or content.startswith("- ")


def _block(lines: list[list], i: int, indent: int):
    if _is_item(lines[i][1]):
        return _sequence(lines, i, indent)
    return _mapping(lines, i, indent)


def _nested(lines: list[list], i: int, indent: int, allow_same_indent_seq: bool):
    """The value of a key or item with nothing after its colon or dash: a nested block, or None."""
    if i < len(lines):
        ind, content, _ = lines[i]
        if ind > indent and content.startswith("["):  # a flow sequence on the lines below its key
            if i + 1 < len(lines) and lines[i + 1][0] > indent:
                raise YamlError(f"line {lines[i + 1][2]}: unexpected indentation")
            return _flow_seq(content), i + 1
        if ind > indent or (allow_same_indent_seq and ind == indent and _is_item(content)):
            return _block(lines, i, ind)
    return None, i


def _mapping(lines: list[list], i: int, indent: int):
    out: dict = {}
    while i < len(lines):
        ind, content, n = lines[i]
        if ind < indent:
            break
        if ind > indent:
            raise YamlError(f"line {n}: unexpected indentation")
        if _is_item(content):
            break
        m = _KEY_RE.match(content)
        if not m:
            raise YamlError(f"line {n}: expected 'key: value'")
        key, rest = m.group(1), content[m.end():].strip()
        if key in out or key == "<<":
            raise YamlError(f"line {n}: duplicate or merge key {key!r}")
        if rest:
            out[key] = _inline(rest)
            i += 1
            if i < len(lines) and lines[i][0] > indent:
                raise YamlError(f"line {lines[i][2]}: unexpected indentation (multi-line scalars are not supported)")
        else:
            out[key], i = _nested(lines, i + 1, indent, True)
    return out, i


def _sequence(lines: list[list], i: int, indent: int):
    out: list = []
    while i < len(lines):
        ind, content, n = lines[i]
        if ind < indent:
            break
        if ind > indent:
            raise YamlError(f"line {n}: unexpected indentation")
        if not _is_item(content):
            break
        rest = content[1:]
        if not rest.strip():
            value, i = _nested(lines, i + 1, indent, False)
            out.append(value)
            continue
        col = indent + 1 + (len(rest) - len(rest.lstrip(" ")))
        rest = rest.strip()
        if _KEY_RE.match(rest):
            lines[i] = [col, rest, n]  # "- key: value": a mapping that starts on the dash line
            value, i = _mapping(lines, i, col)
            out.append(value)
            continue
        if _is_item(rest):
            raise YamlError(f"line {n}: nested inline sequences are not supported")
        out.append(_inline(rest))
        i += 1
        if i < len(lines) and lines[i][0] > indent:
            raise YamlError(f"line {lines[i][2]}: unexpected indentation")
    return out, i


def load_yaml(text: str) -> dict:
    """Parse the YAML subset tinfoil-config.yml uses. Every scalar is returned as a string."""
    text = text.replace("\r\n", "\n")
    for n, line in enumerate(text.split("\n"), 1):
        bad = next((c for c in line if not 32 <= ord(c) < 127), None)
        if bad is not None:
            what = {"\r": "a carriage return that is not part of CRLF", "\t": "a tab character",
                    "\ufeff": "a byte-order mark"}.get(bad, f"the character U+{ord(bad):04X}")
            raise YamlError(f"line {n}: {what} (only printable ASCII is accepted)")
    lines = _lines(text)
    if not lines:
        raise YamlError("empty document")
    if lines[0][0] != 0:
        raise YamlError("the document does not start at column 0")
    value, i = _mapping(lines, 0, 0)
    if i != len(lines):
        raise YamlError(f"line {lines[i][2]}: unexpected content")
    return value


# ------------------------------------------------------------------------------------------------
# The policy

DEPLOYMENT_KEYS = {"snp_measurement", "tdx_measurement", "firmware", "vm_shape", "cmdline", "hashes", "config"}
# the kernel command line measure-image-action builds; anything else on it (a debug switch, a console, a
# second config hash, which the guest would ignore since it reads the first) is refused
CMDLINE_FIXED = ("readonly=on", "pci=realloc,nocrs", "modprobe.blacklist=nouveau", "nouveau.modeset=0",
                 "root=/dev/mapper/root")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")

# top-level and container keys that are refused outright, with the reason shown to the user
DENIED_TOP = {
    "networks": "gives the enclave network access",
    "secrets": "provisions secrets into the enclave",
    "attested-keys": "adds attested keys",
    "keys": "adds keys",
    "ssh": "enables administrator SSH access",
    "admin-ssh": "enables administrator SSH access",
    "ssh-keys": "enables administrator SSH access",
    "authorized-keys": "enables administrator SSH access",
    "debug": "turns on debug mode",
}
DENIED_CONTAINER = {
    "networks": "attaches a container to a network",
    "network_mode": "changes a container's network mode",
    "ports": "publishes container ports",
    "secrets": "provisions secrets into a container",
    "keys": "gives a container keys",
    "attested-keys": "gives a container attested keys",
    "volumes": "mounts volumes into a container",
    "privileged": "runs a privileged container",
    "devices": "passes devices into a container",
    "debug": "turns on debug mode for a container",
}

MODEL_TOP = {"cvm-version", "cpus", "memory", "gpus", "models", "containers", "shim"}
MODEL_CONTAINER = {"name", "image", "runtime", "gpus", "restart", "shm_size", "env", "command", "tmpfs",
                   "healthcheck", "models", "read_only", "memory", "user", "cap_add"}
MODEL_ENTRY = {"name", "repo", "mpk", "schema"}
# The container keys below follow tinfoilsh/tinfoil-config v0.1.18 (types.go, validation.go), the version
# cvmimage v0.14.17 builds with, and cvmimage's internal/containers/containers.go, read 2026-11-13:
#   models     names of top-level model packs to mount into this container only, read-only, at
#              /tinfoil/models/<name> (each must be declared at the top level; a granted pack is no longer
#              mounted for anyone else). It reads weights; it adds no network, secrets, environment or host path.
#   read_only  *bool for the container's root file system. Absent means read-only (unless cvm_admin, which this
#              policy never accepts), so `true` changes nothing and `false` makes it writable: only true passes.
#   memory     a Docker memory limit (units.RAMInBytes); it can only restrict the container.
CONTAINER_MODELS_DIR = "/tinfoil/models/"
MODEL_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,127}$")
# a model pack reference: verity root hash, size in bytes, pack UUID
MPK_REF_RE = re.compile(r"^([0-9a-f]{64})_[0-9]{1,15}_[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
MEMORY_RE = re.compile(r"^[0-9]{1,7}(\.[0-9]{1,3})? ?([kKmMgGtT][iI]?[bB]?|[bB])?$")
MODEL_SHIM_PATHS = {"/v1/chat/completions", "/v1/models", "/v1/responses", "/tokenize", "/metrics", "/health"}
SHIM_KEYS = {"upstream-port", "authenticated", "authenticated-endpoints", "paths"}
VLLM_DEFAULT_PORT = "8000"  # what vLLM listens on when the command passes no --port
WEBSEARCH_UPSTREAM_PORT = "8089"  # the websearch server's port in the current release
HEALTHCHECK_KEYS = {"test", "interval", "timeout", "start_period", "retries"}

WEBSEARCH_REPO = "tinfoilsh/confidential-websearch"
WEBSEARCH_TOP = {"cvm-version", "cpus", "memory", "containers", "networks", "shim"}
WEBSEARCH_CONTAINER = {"name", "image", "restart", "networks", "env", "secrets"}
WEBSEARCH_SHIM_PATHS = {"/mcp", "/health", "/metrics"}
# The websearch server must reach Exa and the pages it fetches, so its network is open; what it may be given
# is pinned instead. Its own credentials (Exa, Cloudflare, a Tinfoil key for the PII filter and the
# injection-check model, usage reporting and metrics) are secrets it needs to work, not access to our data; a
# secret beyond these is refused. Its environment is pinned name for name and value for value: changing which
# PII enclave or control plane it talks to is a change to review. SAFEGUARD_MODEL alone has two accepted
# values, because releases on both may be served at once. Up to v0.5.19 it names gpt-oss-safeguard-120b,
# asked through the chat endpoint; from v0.6.0 (internal/safeguard/prompt_injection.go, read 2026-12-11) it
# names decision-large, asked through /v1/decisions. Both calls go over the same tinfoil-go v0.15.2 client,
# which attests Tinfoil's model router and pins its TLS key (TransportTLS), and both carry the same text: one
# search result's or fetched page's content, with a fixed question (or, before, a fixed system prompt); never
# the query. Both models are Tinfoil-run models behind that router (confidential-model-router config.yml).
WEBSEARCH_SECRETS = {"EXA_API_KEY", "CLOUDFLARE_API_TOKEN", "TINFOIL_API_KEY", "USAGE_REPORTER_SECRET",
                     "USAGE_CONTEXT_SECRET", "METRICS_API_KEY"}
WEBSEARCH_ENV: dict[str, frozenset[str]] = {
    "SAFEGUARD_MODEL": frozenset({"gpt-oss-safeguard-120b", "decision-large"}),
    "PII_ENCLAVE": frozenset({"pii-filter.tinfoil.sh"}),
    "PII_REPO": frozenset({"tinfoilsh/confidential-pii-cpu"}),
    "CONTROL_PLANE_URL": frozenset({"https://api.tinfoil.sh"}),
    "USAGE_REPORTER_ID": frozenset({"websearch-mcp"}),
}
EGRESS_VALUES = {"closed", "allowlist", "open"}
# Tinfoil's CVM image version. The current releases use 0.11.0, 0.14.6 and 0.14.13; older images may not
# default to closed egress, so anything below the oldest of those (or not X.Y.Z) is refused.
CVM_MIN_VERSION = (0, 11, 0)
_CVM_VERSION_RE = re.compile(r"^(0|[1-9][0-9]{0,3})\.(0|[1-9][0-9]{0,3})\.(0|[1-9][0-9]{0,3})$")

IMAGE_RE = re.compile(r"^ghcr\.io/tinfoilsh/[a-z0-9][a-z0-9._/-]*@sha256:[0-9a-f]{64}$")
MODEL_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+@[0-9a-f]{40}$")
MPK_PATH_RE = re.compile(r"^/tinfoil/mpk/mpk-[0-9a-f]{64}$")

# Environment of a model container. Names that switch on logging, tracing, profiling, telemetry, remote
# endpoints, plugins or LoRA are refused with a reason; everything else must be on the allowlist below
# (the names the current releases use).
ENV_DENIED = [
    (re.compile(r"DEBUG"), "turns on debug output"),
    (re.compile(r"LOG"), "changes logging (it could record prompts or replies)"),
    (re.compile(r"TRACE|OTEL|OTLP"), "turns on tracing"),
    (re.compile(r"PROFIL"), "turns on profiling"),
    (re.compile(r"USAGE_STATS|USAGE_SOURCE|TELEMETRY|SENTRY|WANDB"), "changes telemetry"),
    (re.compile(r"LORA|PLUGIN|DEV_MODE"), "enables runtime LoRA, plugins or developer endpoints"),
    (re.compile(r"HF_TOKEN|ENDPOINT|_URL$|_HOST$"), "points the server at a remote service"),
    # "shared" has vLLM's own long-lived server parse every request instead of a fresh single-use worker per
    # request (tinfoilsh/inference@f1869e0:sidecar/workers.go:32-35); single-use is the default and the only
    # setting reviewed, so the switch is refused whatever its value
    (re.compile(r"^SIDECAR_REQUEST_WORKERS$"), "changes how requests are kept apart from each other"),
]
# telemetry switches that are fine when they switch it off
ENV_OFF_SWITCHES = {"VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1"}
MODEL_ENV = {
    "PYTORCH_CUDA_ALLOC_CONF", "VLLM_ALLREDUCE_USE_SYMM_MEM", "VLLM_ALLREDUCE_USE_FLASHINFER", "FLASHINFER_NO_DOWNLOAD",
    "NUMBA_CACHE_DIR", "VLLM_ENGINE_READY_TIMEOUT_S", "RUNAI_STREAMER_MEMORY_LIMIT", "RUNAI_STREAMER_CONCURRENCY",
    "VLLM_USE_V2_MODEL_RUNNER", "VLLM_DISABLE_UVA", "VLLM_KV_CACHE_LAYOUT", "VLLM_FLASHINFER_ALLREDUCE_BACKEND",
    "VLLM_CC_PAGEABLE_H2D", "VLLM_CC_OUTPUT_WORKER", "VLLM_CC_SPEC_COUNT_FAST_PUBLICATION",
    "VLLM_CC_DECODE_METADATA_FASTPATH", "VLLM_CC_BLOCK_TABLE_DIRTY_UPDATE", "VLLM_DISABLE_STRUCTURED_OUTPUT_REGEX",
    # 0 selects the native OffloadingConnector, which keys its CPU tier on vLLM's salted block hashes (so
    # cache_salt keeps working); 1 selects SimpleCPUOffloadConnector, which does the same. Either is fine.
    "VLLM_USE_SIMPLE_KV_OFFLOAD",
    *ENV_OFF_SWITCHES,
}
# Variables first seen in gemma4-31b v0.0.30/v0.0.31 and deepseek-v4-1-flash v0.0.10+b200 (2026-11-13). Most
# are switches of Tinfoil's own vLLM build whose code shh-code cannot read, so each is held to the value those
# releases set: a different value is a new setting to review. They cannot open a path out of the enclave
# whatever they do (the container has no network), and none matches the logging, tracing or telemetry
# patterns above. The two cache directories point into the container's /root tmpfs.
MODEL_ENV_PINNED = {
    "VLLM_GEMMA4_FIRST_RMS_R8192": {"1"},
    "VLLM_TINFOIL_CC_OPTIMIZATIONS": {"1"},
    "VLLM_TINFOIL_DEEPSEEK_TARGET_TACTIC": {"1"},
    # which clock FlashInfer's autotuner times candidate kernels with while it ranks them: the %globaltimer
    # register or CUDA events (flashinfer/autotuner/autotuner.py). It only changes which kernel tactic wins;
    # cuda_event is the deepseek +b300 lines' value (reviewed 2026-11-19)
    "FLASHINFER_AUTOTUNE_TIMER": {"globaltimer", "cuda_event"},
    "FLASHINFER_DISABLE_JIT": {"1"},
    "VLLM_CACHE_ROOT": {"/root/.cache/vllm"},
    "TORCH_EXTENSIONS_DIR": {"/root/.cache/deepseek-stock-torch-extensions"},
    "TINFOIL_TUNING_MODE": {"require"},
    "TINFOIL_FLASHINFER_REPLAY_ONLY": {"1"},
    "TINFOIL_TARGET_PREPARATION": {"1"},
    "TINFOIL_TARGET_VERIFICATION": {"1"},
    "TINFOIL_TARGET_FILTERING": {"1"},
    "TINFOIL_PROCESSOR_MIRRORS": {"1"},
    "TINFOIL_PREFILL_GRAPHS": {"1"},
    "TINFOIL_PREFILL_CAPTURE_SET": {"compact"},
    "VLLM_WORKER_MULTIPROC_METHOD": {"spawn"},
    "VLLM_USE_BREAKABLE_CUDAGRAPH": {"1"},
    # first seen in the config-registry layout (glm-5-3 and deepseek-v4-1-flash v0.0.15, 2026-12-02; reviewed
    # then): HOME points at the container's own /home/model tmpfs; VLLM_CONFIDENTIAL_COMPUTE switches on the
    # confidential-computing code paths of Tinfoil's vLLM build; SIDECAR_REQUEST_POLICY=strict is the request
    # policy of Tinfoil's in-container sidecar at its strict setting. None can open a path out of the enclave
    # (the container has no network) and none matches the logging, tracing or telemetry patterns above
    "HOME": {"/home/model"},
    "VLLM_CONFIDENTIAL_COMPUTE": {"1"},
    "SIDECAR_REQUEST_POLICY": {"strict"},
    # first seen in glm-5-3 v0.0.16 and gemma4-31b v0.0.39 (tinfoilsh/inference@f1869e0, "stricter workers"; read
    # 2026-12-12). Each is held to the value those releases set:
    #   SIDECAR_WORKER_IDS=unique: every request worker runs under a user id of its own (see _check_caps); any
    #     other value stops the supervisor (vllm/single_use/supervisor.py:799-809, sidecar/worker_ids.go:29-52)
    #   SINGLE_USE_SECCOMP_REFUSE_UNLISTED=1: a worker's seccomp filter also refuses every system call outside a
    #     candidate list (vllm/single_use/confine.py:358-371); socket, connect, bind and listen are denied
    #     whatever it says (confine.py:79-86). It only takes calls away
    #   SIDECAR_START_LIMIT_MINUTES: how long the model server may take to answer its first health check before
    #     the sidecar gives up (sidecar/liveness.go:58-61); 60 for glm, 30 for gemma
    #   SIDECAR_END_PAUSE_SECONDS: how long the sidecar waits after the server ended before it lets go of the GPUs
    #     (sidecar/end_pause.go:15-40)
    #   SIDECAR_REGEX_CONSTRAINTS=refuse: requests carrying a regex constraint are refused (sidecar/policy/
    #     routes.go:38,225-233); it only refuses more
    #   SIDECAR_PROCESSOR_ARGUMENTS: the multimodal processor arguments, and their values, a request may set
    #     (sidecar/policy/routes.go:265, sidecar/policy.go:606-611); a list that restricts, gemma's image sizes
    #   VLLM_GRAMMAR_REPETITION_DETECTION=1: a request with a JSON schema or grammar that sets no repetition
    #     detection of its own gets vLLM's (patterns of 3 to 20 tokens, 4 repeats) so a degenerate loop stops;
    #     its one log line is a fixed text (vllm/patches/0002-grammar-repetition-detection.patch)
    # None opens a path out of the enclave or logs request content
    "SIDECAR_WORKER_IDS": {"unique"},
    "SINGLE_USE_SECCOMP_REFUSE_UNLISTED": {"1"},
    "SIDECAR_START_LIMIT_MINUTES": {"60", "30"},
    "SIDECAR_END_PAUSE_SECONDS": {"60"},
    "SIDECAR_REGEX_CONSTRAINTS": {"refuse"},
    "SIDECAR_PROCESSOR_ARGUMENTS": {"max_soft_tokens=70,140,280,560,1120"},
    "VLLM_GRAMMAR_REPETITION_DETECTION": {"1"},
}

# vLLM arguments. A name maps to None (a flag without a value) or to a check of its value that returns a
# problem or None. Underscores are read as dashes, as vLLM does. Anything not listed is refused.
_NUM = re.compile(r"^[0-9]+(\.[0-9]+)?$")
_WORD = re.compile(r"^[A-Za-z0-9_.-]+$")


def _num(v: str) -> str | None:
    return None if _NUM.match(v) else "is not a number"


def _word(v: str) -> str | None:
    return None if _WORD.match(v) else "is not a plain name"


def _json_obj(v: str) -> tuple[dict | None, str | None]:
    try:
        obj = jsondepth.loads(v)
    except jsondepth.TooDeep:
        return None, "is nested too deeply"
    except (ValueError, RecursionError):
        return None, "is not JSON"
    if not isinstance(obj, dict):
        return None, "is not a JSON object"
    return obj, None


def _json(v: str) -> str | None:
    return _json_obj(v)[1]


class Weights:
    """The model packs a config declares, for checking the paths vLLM is told to load from: a legacy
    /tinfoil/mpk/mpk-<root hash> path must name a declared pack's verity root hash, and /tinfoil/models/<name>
    a pack declared at the top level and granted to the container (see MODEL_CONTAINER)."""

    def __init__(self, roots: set[str] | None = None, mounted: set[str] | None = None) -> None:
        self.roots = roots  # None: not known (check_vllm_args called on its own), any well-formed path passes
        self.mounted = mounted or set()

    def problem(self, v: str) -> str | None:
        m = MPK_PATH_RE.match(v)
        if m:
            root = v.rsplit("mpk-", 1)[1]
            if self.roots is not None and root not in self.roots:
                return "is a model pack the config does not declare"
            return None
        if v.startswith(CONTAINER_MODELS_DIR):
            name = v[len(CONTAINER_MODELS_DIR):]
            if MODEL_NAME_RE.match(name) and name in self.mounted:
                return None
            return "is not a model pack the config declares and mounts into this container"
        return "is not a measured local model pack (/tinfoil/mpk/mpk-<sha256> or /tinfoil/models/<declared name>)"


def _model_path(v: str, weights: Weights | None = None) -> str | None:
    return (weights or Weights()).problem(v)


def _speculative(v: str, weights: Weights | None = None) -> str | None:
    obj, problem = _json_obj(v)
    if obj is None:  # then problem says why
        return problem
    if "model" in obj and not (isinstance(obj["model"], str) and not (weights or Weights()).problem(obj["model"])):
        return "loads a draft model from somewhere other than a measured local model pack"
    return None


KV_TRANSFER_KEYS = {"kv_connector", "kv_role", "kv_connector_extra_config"}
OFFLOAD_EXTRA_KEYS = {"blocks_per_chunk", "store_threshold", "eviction_policy", "offload_prompt_only"}


def _kv_transfer(v: str) -> str | None:
    """Only vLLM's native OffloadingConnector: it keys the CPU tier on the salted block hashes, so our
    cache_salt isolates it. LMCache and other connectors key on raw tokens and ignore the salt."""
    obj, problem = _json_obj(v)
    if obj is None:  # then problem says why
        return problem
    if set(obj) - KV_TRANSFER_KEYS:
        return f"has unknown keys {sorted(set(obj) - KV_TRANSFER_KEYS)}"
    if obj.get("kv_connector", "OffloadingConnector") != "OffloadingConnector":
        return (f"uses the KV connector {str(obj['kv_connector'])[:60]!r}, not vLLM's native OffloadingConnector "
                "(other connectors may share cached prompts across tenants, ignoring cache_salt)")
    if obj.get("kv_role", "kv_both") != "kv_both":
        return "sets a KV role other than kv_both"
    extra = obj.get("kv_connector_extra_config", {})
    if not isinstance(extra, dict) or set(extra) - OFFLOAD_EXTRA_KEYS:
        unknown = sorted(set(extra) - OFFLOAD_EXTRA_KEYS) if isinstance(extra, dict) else extra
        return f"has unknown offloading options {unknown!r}"
    return None


def _one_of(*allowed: str):
    def check(v: str) -> str | None:
        return None if v in allowed else f"is {v[:60]!r}, not one of {', '.join(allowed)}"
    return check


# --reasoning-effort-map (vLLM v0.35.0 upstream, vllm-project/vllm@4cc0dd4: entrypoints/common/cli_args.py:111,540-556,
# renderers/params.py:56-63): rewrites the reasoning effort a request names to another effort name before the chat
# template sees it; keys and values are effort names only. Held to glm-5-3 v0.0.16's map.
REASONING_EFFORT_MAP = {"none": "low", "minimal": "low", "medium": "high", "xhigh": "max"}


def _effort_map(v: str) -> str | None:
    obj, problem = _json_obj(v)
    if obj is None:  # then problem says why
        return problem
    return None if obj == REASONING_EFFORT_MAP else "is not the reviewed effort map"


def _template(v: str) -> str | None:
    ok = _WORD.match(v.replace("/", "")) and not v.startswith("/") and ".." not in v
    return None if ok else "is not a bundled template path"


VLLM_ARGS: dict = {
    "--model": _model_path,
    "--served-model-name": _word,
    "--port": lambda v: None if v.isdigit() else "is not a port",
    "--tensor-parallel-size": _num,
    "--max-model-len": _num,
    "--max-num-seqs": _num,
    "--max-num-batched-tokens": _num,
    "--gpu-memory-utilization": _num,
    "--block-size": _num,
    # scheduling knobs (gemma4-31b v0.0.30): a fixed sampler seed for the engine, a prefill chunking threshold
    "--seed": _num,
    "--long-prefill-token-threshold": _num,
    "--kv-cache-dtype": _word,
    "--attention-backend": _word,
    "--tool-call-parser": _word,
    "--reasoning-parser": _word,
    "--scheduling-policy": _word,
    "--tokenizer-mode": _word,
    "--mm-encoder-tp-mode": _word,
    "--dtype": _word,
    "--quantization": _word,
    # weights come from the measured model pack (--model); the streamer only reads that local path. fastsafetensors
    # (gemma4-31b v0.0.39) is an upstream vLLM v0.35.0 format (vllm-project/vllm@4cc0dd4:
    # vllm/model_executor/model_loader/__init__.py:40,57, default_loader.py:192-197,347-351,
    # weight_utils.py:1275-1345): the default loader reads the same local *.safetensors files into GPU memory,
    # through GPUDirect Storage where it can; weights only, never a request
    "--load-format": _one_of("runai_streamer", "auto", "safetensors", "fastsafetensors"),
    # glm-5-3 v0.0.16. Expert-parallel MoE exchange with all-gather and reduce-scatter collectives between the
    # enclave's own GPUs (vllm-project/vllm@4cc0dd4:vllm/config/parallel.py:53-72). The other backends (mori,
    # nixl_ep, mooncake_ep, the DeepEP and FlashInfer ones...) can move activations over RDMA or another transport
    # and stay refused
    "--all2all-backend": _one_of("allgather_reducescatter"),
    # glm-5-3 v0.0.16. Reads the checkpoint files into the OS page cache before the workers load them
    # (vllm-project/vllm@4cc0dd4:vllm/config/load.py:64-85); weights only
    "--safetensors-load-strategy": _one_of("prefetch"),
    "--reasoning-effort-map": _effort_map,
    "--compilation-config": _json,
    "--hf-overrides": _json,
    "--engram-config": _json,
    "--override-generation-config": _json,
    "--limit-mm-per-prompt": _json,
    "--speculative-config": _speculative,
    "--chat-template": _template,
    # gemma4-31b sets this to a domain that cannot resolve, which switches media fetching off
    "--allowed-media-domains": _one_of("disabled.invalid"),
    # GPU prefix cache: per-request block hashes include cache_salt, which shh-code always sends
    "--enable-prefix-caching": None,
    # aggregate block-lifetime statistics (residency, reuse gaps) sampled for the metrics endpoint; they
    # carry no token ids or text
    "--kv-cache-metrics": None,
    "--kv-cache-metrics-sample": _num,
    # CPU tier of the prefix cache through vLLM's native connector, keyed on the salted block hashes
    "--kv-offloading-size": _num,
    "--kv-offloading-backend": _one_of("native"),
    "--kv-transfer-config": _kv_transfer,
    "--enable-expert-parallel": None,
    "--enable-chunked-prefill": None,
    # lets a request pass multimodal processor options for its own inputs; it reaches no other request
    "--trust-request-mm-kwargs": None,
    # aggregate CUDA graph dispatch counts (padded/unpadded token counts per mode) for the stats log; no text
    "--cudagraph-metrics": None,
    # how many tokens vLLM's output processor gathers before it sends a streamed chunk (the first and last are
    # sent at once); held to the deepseek +b300-throughput value, reviewed 2026-11-19
    "--stream-interval": _one_of("16"),
    "--enable-auto-tool-choice": None,
    "--enable-prompt-tokens-details": None,
    "--enable-force-include-usage": None,
    "--disable-custom-all-reduce": None,
    "--async-scheduling": None,
    "--no-enable-flashinfer-autotune": None,
    "--enforce-eager": None,
    "--disable-log-requests": None,
    "--disable-log-stats": None,
    "--no-enable-log-requests": None,
}
# refused with a reason, whatever the value (checked before the allowlist, so the message says why)
VLLM_DENIED = [
    (re.compile(r"^--(enable-)?log-(requests?|outputs?|prompts?)$|^--no-disable-log-requests$"),
     "logs requests or outputs"),
    (re.compile(r"^--enable-log-"), "logs requests or outputs"),
    (re.compile(r"lora|adapter"), "loads LoRA adapters"),
    (re.compile(r"^--cpu-offload-gb$"), "offloads model state to CPU memory"),
    (re.compile(r"^--otlp-traces-endpoint$|^--collect-detailed-traces$|trace"), "exports traces"),
    (re.compile(r"^--allowed-local-media-path$"), "lets the server read local media files named in requests"),
    (re.compile(r"^--download-dir$|^--tokenizer$|^--revision$|^--hf-token$|^--config$"),
     "fetches weights, tokenizers or settings from elsewhere"),
    (re.compile(r"^--kv-events-config$"), "publishes KV-cache events"),
    (re.compile(r"^--trust-remote-code$"), "runs code shipped with the model"),
]


def vllm_port(command: list[str]) -> str:
    """The port vLLM is told to listen on (its default when --port is absent). Called after check_vllm_args, so
    the command is a list of known arguments."""
    for i, tok in enumerate(command):
        raw, eq, value = tok.partition("=")
        if raw.replace("_", "-") == "--port":
            return value if eq else command[i + 1]
    return VLLM_DEFAULT_PORT


def check_vllm_args(command, weights: Weights | None = None) -> None:
    """Raise ValueError(reason) for any argument outside the policy (UnknownSetting for one it has not
    reviewed). `weights` names the model packs the config declares, for --model and the draft model."""
    checks = dict(VLLM_ARGS, **{"--model": lambda v: _model_path(v, weights),
                                "--speculative-config": lambda v: _speculative(v, weights)})
    if not isinstance(command, list) or not all(isinstance(t, str) for t in command):
        raise ValueError("has a container command that is not a list of strings")
    i = 0
    while i < len(command):
        tok = command[i]
        if not tok.startswith("--"):
            raise ValueError(f"passes vLLM the positional argument {tok[:60]!r}")
        raw, eq, value = tok.partition("=")
        name = raw.replace("_", "-")
        for pattern, why in VLLM_DENIED:
            if pattern.search(name) and name not in VLLM_ARGS:
                raise ValueError(f"passes vLLM {raw[:60]} (it {why})")
        if name not in checks:
            raise UnknownSetting(f"passes vLLM the unknown argument {raw[:60]}")
        check = checks[name]
        if check is None:
            if eq:
                raise ValueError(f"gives the flag {raw} a value")
            i += 1
            continue
        if not eq:
            if i + 1 >= len(command) or command[i + 1].startswith("--"):
                raise ValueError(f"passes {raw} without a value")
            value = command[i + 1]
            i += 1
        i += 1
        if "://" in value:
            raise ValueError(f"passes {raw} a URL")
        problem = check(value)
        if problem:
            raise ValueError(f"passes vLLM {raw} that {problem}")


def _env(entries) -> dict[str, str]:
    """A compose-style environment (list of single-key mappings or NAME=value strings) as a dict."""
    if entries is None:
        return {}
    if not isinstance(entries, list):
        raise ValueError("has a container environment that is not a list")
    out: dict[str, str] = {}
    for e in entries:
        if isinstance(e, dict) and len(e) == 1:
            (k, v), = e.items()
        elif isinstance(e, str) and "=" in e:
            k, v = e.split("=", 1)
        else:
            raise ValueError("has a malformed environment entry")
        if not isinstance(v, str) or k in out:
            raise ValueError(f"has a malformed or repeated environment variable {k[:60]}")
        out[k] = v
    return out


def check_model_env(env: dict[str, str]) -> None:
    for name, value in env.items():
        if name in ENV_OFF_SWITCHES:
            if value != ENV_OFF_SWITCHES[name]:
                raise ValueError(f"sets the environment variable {name[:60]} to {value[:20]!r}, not "
                                 f"{ENV_OFF_SWITCHES[name]!r} (it switches telemetry back on)")
            continue
        for pattern, why in ENV_DENIED:
            if pattern.search(name.upper()):
                raise ValueError(f"sets the environment variable {name[:60]} (it {why})")
        if name in MODEL_ENV_PINNED:
            if value not in MODEL_ENV_PINNED[name]:
                raise UnknownSetting(f"sets the environment variable {name[:60]} to the unreviewed value "
                                     f"{value[:40]!r}")
            continue
        if name not in MODEL_ENV:
            raise UnknownSetting(f"sets the unknown environment variable {name[:60]}")
        if "://" in value:
            raise ValueError(f"sets {name} to a URL")


def _keys(d, allowed: set, denied: dict, what: str) -> None:
    if not isinstance(d, dict):
        raise ValueError(f"has a {what} that is not a mapping")
    for key in d:
        if key in denied and key not in allowed:
            raise ValueError(f"{denied[key]} ({what} key {key!r})")
        if key not in allowed:
            raise UnknownSetting(f"has the unknown {what} key {key!r}")


def _str_list(v, what: str) -> list[str]:
    if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
        raise ValueError(f"has a {what} that is not a list of strings")
    return v


def _check_shim(shim, allowed_paths: set, required_path: str, upstream_port: str) -> None:
    """The shim is the enclave's front door: it must terminate TLS for the server on `upstream_port` and
    nothing else, and must require the API key, as every current release does."""
    _keys(shim, SHIM_KEYS, {}, "shim")
    port = shim.get("upstream-port")
    if port != upstream_port:
        raise ValueError(f"points the shim at upstream port {str(port)[:20]!r} instead of {upstream_port} (the port "
                         "the attested server listens on)")
    if shim.get("authenticated") != "true":
        raise ValueError(f"turns shim authentication off (authenticated: {str(shim.get('authenticated'))[:20]!r})")
    paths = set(_str_list(shim.get("paths"), "shim path list"))
    if required_path not in paths:
        raise ValueError(f"has a shim path list without {required_path}")
    if paths - allowed_paths:
        raise ValueError(f"exposes extra shim paths {sorted(paths - allowed_paths)}")
    auth = set(_str_list(shim.get("authenticated-endpoints", []), "shim endpoint list"))
    if auth - allowed_paths:
        raise ValueError(f"lists unknown authenticated endpoints {sorted(auth - allowed_paths)}")


def _check_image(c: dict) -> None:
    image = c.get("image")
    if not isinstance(image, str) or not IMAGE_RE.match(image):
        raise ValueError(f"runs the image {str(image)[:100]!r}, which is not a ghcr.io/tinfoilsh image pinned "
                         "by @sha256 digest")


def _check_cvm_version(cfg: dict) -> None:
    v = cfg.get("cvm-version")
    m = _CVM_VERSION_RE.match(v) if isinstance(v, str) else None
    if m is None:
        raise ValueError(f"has no recognisable cvm-version ({str(v)[:40]!r})")
    if tuple(int(g) for g in m.groups()) < CVM_MIN_VERSION:
        raise ValueError(f"runs the CVM image {v}, older than {'.'.join(map(str, CVM_MIN_VERSION))}, the oldest "
                         "this policy accepts (older images may not default to closed egress)")


# the healthcheck the current releases run: curl of vLLM's own /health on localhost, nothing else
HEALTHCHECK_URL_RE = re.compile(r"^http://localhost:[0-9]{1,5}/health$")
_DURATION_RE = re.compile(r"^[0-9]{1,6}(ms|s|m|h)$")


def _check_healthcheck(hc) -> None:
    _keys(hc, HEALTHCHECK_KEYS, {}, "healthcheck")
    test = _str_list(hc.get("test"), "healthcheck command")
    if len(test) != 4 or test[:3] != ["CMD", "curl", "-sf"] or not HEALTHCHECK_URL_RE.match(test[3]):
        raise ValueError(f"has a healthcheck other than curl -sf http://localhost:<port>/health ({str(test)[:100]})")
    for key in ("interval", "timeout", "start_period"):
        if key in hc and not (isinstance(hc[key], str) and _DURATION_RE.match(hc[key])):
            raise ValueError(f"has a healthcheck {key} that is not a duration")
    if "retries" in hc and not (isinstance(hc["retries"], str) and hc["retries"].isdigit()):
        raise ValueError("has a healthcheck retries count that is not a number")


def _check_container_models(granted, declared: set[str]) -> set[str]:
    """The container's `models` grant: names of declared top-level packs, each once."""
    names = _str_list(granted, "container model list")
    for name in names:
        if name not in declared:
            raise ValueError(f"grants the container the undeclared model {name[:60]!r}")
    if len(set(names)) != len(names):
        raise ValueError("grants the container a model twice")
    return set(names)


def _check_read_only(c: dict) -> None:
    if "read_only" not in c or c["read_only"] == "true":
        return
    if c["read_only"] == "false":
        raise ValueError("makes the container's root file system writable (read_only: false; when the key is "
                         "absent it is read-only)")
    raise UnknownSetting(f"sets read_only to {str(c['read_only'])[:40]!r}, not true or false")


# Who the model container runs as, and with which capabilities.
#   user     absent (the image's user), 65534:65534 (nobody; the registry configs up to glm-5-3 v0.0.15), or root
#            (0:0 or root) only together with the per-request worker ids below. Anything else is unreviewed.
#   cap_add  only exactly SETUID, SETGID and KILL, and only for per-request worker ids (glm-5-3 v0.0.16, gemma4-31b
#            v0.0.39; tinfoilsh/inference@f1869e0). The container then starts as root so that its supervisor can
#            give each request worker a user id of its own (vllm/single_use/ids.py:16-26): a worker sets its
#            groups, group and user to that id and checks that its permitted capability set is empty before it
#            touches a request (ids.py:106-119); KILL is for ending workers that run under those other ids
#            (vllm/single_use/supervisor.py:441,530,537). The sidecar runs the engine as the owner of $HOME and
#            refuses a root owner (sidecar/worker_ids.go:29-52), so /home/model must be a tmpfs owned by
#            65534:65534. Tinfoil's runtime drops every other capability (CapDrop ALL, CapAdd only what the config
#            lists, no-new-privileges: tinfoilsh/cvmimage@a62cc18 (v0.15.8):tinfoil/internal/containers/
#            containers.go:518-521), which is why the CVM image must be 0.15.8 or newer for cap_add to pass.
#            Isolation between requests is what these capabilities buy; they open no network and no path out.
CAPS_FOR_WORKER_IDS = frozenset({"SETUID", "SETGID", "KILL"})
CAPS_MIN_CVM = (0, 15, 8)
NOBODY = "65534:65534"
ROOT_USERS = {"0:0", "root"}
MODEL_HOME = "/home/model"


def _tmpfs_owner(options: str) -> tuple[str | None, str | None]:
    """(uid, gid) a tmpfs mount's options set, each None when absent; a repeated one is refused."""
    found: dict[str, str] = {}
    for opt in options.split(","):
        key, eq, value = opt.strip().partition("=")
        if key in ("uid", "gid") and eq:
            if key in found:
                raise ValueError(f"sets the tmpfs {key} twice")
            found[key] = value
    return found.get("uid"), found.get("gid")


def _check_caps(c: dict, env: dict[str, str], cvm: str) -> None:
    user = c.get("user")
    if user is not None and user != NOBODY and user not in ROOT_USERS:
        raise UnknownSetting(f"runs a container as the user {str(user)[:40]!r}, not 65534:65534 (nobody) or root")
    if "cap_add" not in c:
        if user in ROOT_USERS:
            raise ValueError("runs the container as root without per-request worker ids (no cap_add with "
                             "SIDECAR_WORKER_IDS=unique)")
        return
    caps = _str_list(c["cap_add"], "capability list")
    if len(set(caps)) != len(caps) or set(caps) != CAPS_FOR_WORKER_IDS:
        extra, missing = sorted(set(caps) - CAPS_FOR_WORKER_IDS), sorted(CAPS_FOR_WORKER_IDS - set(caps))
        raise ValueError(f"adds the container capabilities {caps!r}; only exactly SETUID, SETGID and KILL (for "
                         f"per-request worker ids) are accepted"
                         + (f" (extra: {', '.join(x[:30] for x in extra)})" if extra else "")
                         + (f" (missing: {', '.join(missing)})" if missing else "")
                         + (" (repeated)" if len(set(caps)) != len(caps) else ""))
    if env.get("SIDECAR_WORKER_IDS") != "unique":
        raise ValueError("adds SETUID, SETGID and KILL without SIDECAR_WORKER_IDS=unique (they are accepted only to "
                         "give each request worker a user id of its own)")
    if user == NOBODY:
        raise ValueError("adds capabilities to a container that runs as 65534:65534 (the supervisor must start as "
                         "root to hand out worker ids)")
    if env.get("HOME") != MODEL_HOME:
        raise ValueError(f"adds capabilities without HOME={MODEL_HOME} (the engine runs as the owner of HOME)")
    tmpfs = c.get("tmpfs")
    options = tmpfs.get(MODEL_HOME) if isinstance(tmpfs, dict) else None
    if not isinstance(options, str) or _tmpfs_owner(options) != ("65534", "65534"):
        raise ValueError(f"adds capabilities but {MODEL_HOME} is not a tmpfs owned by 65534:65534 (the engine and "
                         "the sidecar run as its owner)")
    m = _CVM_VERSION_RE.match(cvm)
    if m is None or tuple(int(g) for g in m.groups()) < CAPS_MIN_CVM:
        raise ValueError(f"adds capabilities on the CVM image {cvm[:20]}, older than "
                         f"{'.'.join(map(str, CAPS_MIN_CVM))} (the oldest whose capability drop has been reviewed)")


def _check_model_config(cfg: dict) -> None:
    _keys(cfg, MODEL_TOP, DENIED_TOP, "top-level")
    _check_cvm_version(cfg)
    models = cfg.get("models", [])
    if not isinstance(models, list):
        raise ValueError("has a models list that is not a list")
    roots: set[str] = set()
    names: set[str] = set()
    for m in models:
        _keys(m, MODEL_ENTRY, {}, "model entry")
        if not isinstance(m.get("repo"), str) or not MODEL_REPO_RE.match(m["repo"]):
            raise ValueError(f"loads model weights {str(m.get('repo'))[:80]!r} not pinned to a commit")
        ref = MPK_REF_RE.match(m["mpk"]) if isinstance(m.get("mpk"), str) else None
        if ref is None:
            raise UnknownSetting(f"names the model pack {str(m.get('mpk'))[:100]!r} in a form this policy does "
                                 "not know")
        roots.add(ref.group(1))
        name = m.get("name")
        if name is not None:
            if not isinstance(name, str) or not MODEL_NAME_RE.match(name) or name in names:
                raise ValueError(f"has a malformed or repeated model name {str(name)[:60]!r}")
            names.add(name)
    containers = cfg.get("containers")
    if not isinstance(containers, list) or len(containers) != 1:
        raise ValueError("does not run exactly one container (an added sidecar would see the traffic)")
    c = containers[0]
    _keys(c, MODEL_CONTAINER, DENIED_CONTAINER, "container")
    _check_image(c)
    mounted = _check_container_models(c.get("models", []), names)
    _check_read_only(c)
    if "memory" in c and not (isinstance(c["memory"], str) and MEMORY_RE.match(c["memory"])):
        raise UnknownSetting(f"sets a container memory limit {str(c['memory'])[:40]!r} in a form this policy "
                             "does not know")
    env = _env(c.get("env"))
    check_model_env(env)
    _check_caps(c, env, cfg["cvm-version"])
    check_vllm_args(c.get("command"), Weights(roots, mounted))
    hc = c.get("healthcheck")
    if hc is not None:
        _check_healthcheck(hc)
    tmpfs = c.get("tmpfs", {})
    if not isinstance(tmpfs, dict) or not all(isinstance(v, str) for v in tmpfs.values()):
        raise ValueError("has a malformed tmpfs list")
    _check_shim(cfg.get("shim"), MODEL_SHIM_PATHS, "/v1/chat/completions", vllm_port(c["command"]))


def _check_websearch_config(cfg: dict) -> None:
    _keys(cfg, WEBSEARCH_TOP, {k: v for k, v in DENIED_TOP.items() if k != "networks"}, "top-level")
    _check_cvm_version(cfg)
    nets = cfg.get("networks", {})
    if not isinstance(nets, dict):
        raise ValueError("has a networks section that is not a mapping")
    for name, net in nets.items():
        _keys(net, {"egress", "allow"}, {}, f"network {name!r}")
        if net.get("egress", "closed") not in EGRESS_VALUES:
            raise ValueError(f"gives network {name!r} the unknown egress mode {str(net.get('egress'))[:40]!r}")
    containers = cfg.get("containers")
    if not isinstance(containers, list) or len(containers) != 1:
        raise ValueError("does not run exactly one container (an added sidecar would see the traffic)")
    c = containers[0]
    if "user" in c:  # the registry layout's nobody only: it can only take privileges away
        if c["user"] != NOBODY:
            raise UnknownSetting(f"runs the websearch container as the user {str(c['user'])[:40]!r}, not "
                                 "65534:65534 (nobody)")
        c = {k: v for k, v in c.items() if k != "user"}
    _keys(c, WEBSEARCH_CONTAINER, DENIED_CONTAINER, "container")
    _check_image(c)
    if not c["image"].startswith("ghcr.io/tinfoilsh/confidential-websearch@"):
        raise ValueError("runs an image other than ghcr.io/tinfoilsh/confidential-websearch")
    for net in _str_list(c.get("networks", []), "container network list"):
        if net not in nets:
            raise ValueError(f"attaches the container to an undeclared network {net!r}")
    secrets = set(_str_list(c.get("secrets", []), "secret list"))
    if secrets - WEBSEARCH_SECRETS:
        raise ValueError(f"provisions new secrets {sorted(secrets - WEBSEARCH_SECRETS)}")
    env = _env(c.get("env"))
    changed = sorted(k for k in set(env) | set(WEBSEARCH_ENV) if env.get(k) not in WEBSEARCH_ENV.get(k, ()))
    if changed:
        raise ValueError(f"changes the websearch server's environment ({', '.join(changed)[:200]})")
    _check_shim(cfg.get("shim"), WEBSEARCH_SHIM_PATHS, "/mcp", WEBSEARCH_UPSTREAM_PORT)


PROFILES = {"vllm": _check_model_config, "websearch": _check_websearch_config}


def config_bytes(predicate: dict) -> bytes:
    """The config bytes from a signed deployment predicate, after checking they are the ones the measured
    kernel command line names. Raises ValueError(reason)."""
    if not isinstance(predicate, dict):
        raise ValueError("deployment is not a JSON object")
    unknown = set(predicate) - DEPLOYMENT_KEYS
    if unknown:
        raise UnknownSetting(f"deployment has unknown fields {sorted(unknown)}")
    cmdline = predicate.get("cmdline")
    if not isinstance(cmdline, str):
        raise ValueError("deployment has no kernel command line")
    tokens = cmdline.split(" ")
    hashes = [t[len("tinfoil-config-hash="):] for t in tokens if t.startswith("tinfoil-config-hash=")]
    roots = [t for t in tokens if t.startswith("roothash=")]
    rest = [t for t in tokens if not t.startswith(("tinfoil-config-hash=", "roothash="))]
    if len(hashes) != 1 or not _HEX64.match(hashes[0]):
        raise ValueError("kernel command line does not carry exactly one tinfoil-config-hash")
    if len(roots) != 1 or not _HEX64.match(roots[0][len("roothash="):]):
        raise ValueError("kernel command line does not carry exactly one roothash")
    extra = [t for t in rest if t not in CMDLINE_FIXED]
    if extra or len(rest) != len(set(rest)):
        raise ValueError(f"kernel command line has unexpected parameters {extra[:5] or rest}")
    raw = predicate.get("config")
    if not isinstance(raw, str):
        raise ValueError("deployment carries no config")
    try:
        data = base64.b64decode(raw, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("deployment config is not base64") from None
    if len(data) > MAX_CONFIG_BYTES:
        raise ValueError("deployment config is larger than 1 MiB")
    if hashlib.sha256(data).hexdigest() != hashes[0]:
        raise ValueError("does not hash to the tinfoil-config-hash in the signed kernel command line")
    return data


def check_deployment(predicate: dict, *, repo: str, tag: str, profile: str) -> str:
    """Check a Sigstore-verified deployment predicate against the policy. Returns a one-line summary or raises
    ConfigPolicyError with the message for the user."""
    if profile not in PROFILES:
        raise _refuse(repo, tag, f"has no policy profile {profile!r}")
    # the websearch profile (open egress, pinned secrets) belongs to the websearch repo and to nothing else
    if (profile == "websearch") != (repo == WEBSEARCH_REPO):
        raise _refuse(repo, tag, f"would be checked with the {profile!r} profile, which does not belong to this "
                                 "repository")
    try:
        data = config_bytes(predicate)
        try:
            cfg = load_yaml(data.decode("utf-8"))
        except UnicodeDecodeError:
            raise ValueError("is not UTF-8") from None
        except YamlError as e:
            raise ValueError(f"uses YAML this policy cannot read safely ({e})") from None
        PROFILES[profile](cfg)
    except ConfigPolicyError:
        raise
    except UnknownSetting as e:
        raise _refuse(repo, tag, str(e), unknown=True) from None
    except ValueError as e:
        raise _refuse(repo, tag, str(e)) from None
    digest = hashlib.sha256(data).hexdigest()
    if profile == "vllm":
        return (f"config {digest[:16]}… (bound to the measured kernel command line): one pinned vLLM container, "
                "no network, secrets, keys or SSH, no request logging, known arguments only, salted KV offload")
    return (f"config {digest[:16]}… (bound to the measured kernel command line): the pinned websearch container, "
            "known secrets and environment only, no keys or SSH")


# ------------------------------------------------------------------------------------------------
# The config-registry layout (attestation/configlayout.py): the config is JSON, endorsed by Tinfoil's registry and
# attested by the hardware itself (SEV-SNP HOST_DATA, TDX MRCONFIGID), rather than YAML inside a signed release.
# It is mapped onto the strings the YAML reader yields and then held to the same profiles, after the few
# settings only this layout has are checked here:
#   security     {"include-config-in-attestation": true}, the switch that puts the config's hash into the
#                attestation (and so the binding this layout relies on); nothing else is accepted
#   cvm-version  <X.Y.Z>[+variant]@sha256:<manifest digest>, the runtime the registry endorses with the config;
#                its X.Y.Z is held to the same minimum as before
#   provenance   per container, checked against Sigstore by configlayout.verify_containers; no runtime effect
#   user         per container: checked by the profile (_check_caps for models: nobody, or root only with
#                per-request worker ids; the websearch profile: nobody only)
#   drain_connections  shim: true or false, whether the shim lets open requests finish on shutdown
#   a leading positional argument naming the model (vLLM's `serve <model>`), read as --model and held to the
#                same measured-model-pack rule; a --model as well is refused
V3_SECURITY = {"include-config-in-attestation": "true"}
_V3_CVM_RE = re.compile(r"^((0|[1-9][0-9]{0,3})\.(0|[1-9][0-9]{0,3})\.(0|[1-9][0-9]{0,3}))(\+[0-9a-z-]{1,40})?"
                        r"@sha256:[0-9a-f]{64}$")


def _as_strings(v, where: str = "config"):
    """A JSON value as the YAML reader would have given it: every scalar a string (true/false, integers in
    decimal). null and floating-point numbers are refused, since a YAML config never yields them here."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, str):
        return v
    if isinstance(v, list):
        return [_as_strings(x, where) for x in v]
    if isinstance(v, dict):
        return {k: _as_strings(x, f"{where}.{k}") for k, x in v.items()}
    raise ValueError(f"has a {'null' if v is None else type(v).__name__} value at {where[:80]}")


def _v3_to_profile(config: dict) -> dict:
    cfg = _as_strings(config)
    sec = cfg.pop("security", None)
    if sec != V3_SECURITY:
        raise UnknownSetting(f"has the security settings {str(sec)[:80]!r}; only include-config-in-attestation: "
                             "true is known")
    m = _V3_CVM_RE.match(cfg.get("cvm-version", "")) if isinstance(cfg.get("cvm-version"), str) else None
    if m is None:
        raise ValueError(f"has no recognisable cvm-version ({str(cfg.get('cvm-version'))[:60]!r})")
    cfg["cvm-version"] = m.group(1)
    containers = cfg.get("containers")
    if isinstance(containers, list):
        for c in containers:
            if not isinstance(c, dict):
                continue
            c.pop("provenance", None)
            cmd = c.get("command")
            if isinstance(cmd, list) and cmd and isinstance(cmd[0], str) and not cmd[0].startswith("--"):
                if any(isinstance(t, str) and t.replace("_", "-").partition("=")[0] == "--model" for t in cmd):
                    raise ValueError("names the model both as a positional argument and with --model")
                c["command"] = ["--model", *cmd]
    shim = cfg.get("shim")
    if isinstance(shim, dict) and "drain_connections" in shim:
        if shim.pop("drain_connections") not in ("true", "false"):
            raise ValueError("has a shim drain_connections that is not true or false")
    return cfg


def check_registry_config(config: dict, *, identity: str, revision: str, profile: str) -> str:
    """Check a registry-endorsed JSON config (already verified and hash-bound by configlayout) against the policy.
    Returns a one-line summary or raises ConfigPolicyError."""
    if profile not in PROFILES:
        raise _refuse(identity, revision, f"has no policy profile {profile!r}")
    try:
        PROFILES[profile](_v3_to_profile(config))
    except ConfigPolicyError:
        raise
    except UnknownSetting as e:
        raise _refuse(identity, revision, str(e), unknown=True) from None
    except ValueError as e:
        raise _refuse(identity, revision, str(e)) from None
    if profile == "vllm":
        return ("one pinned vLLM container, no network, secrets, keys or SSH, no request logging, known arguments "
                "only, salted KV offload")
    return "the pinned websearch container, known secrets and environment only, no keys or SSH"

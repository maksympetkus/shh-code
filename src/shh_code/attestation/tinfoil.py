"""Verification of a Tinfoil enclave's v3 attestation document, fetched with our own nonce.

The document (GET /.well-known/tinfoil-attestation?nonce=<64 hex>) carries:
  challenge        {nonce, report_data, report_data_algorithm}
  cpu_evidence     an SEV-SNP report or a TDX quote whose REPORT_DATA is
                   SHA256(algorithm || nonce || SHA256(crypto_material) || SHA256(device_evidence)) || 32 zero bytes
  crypto_material  base64 JSON: the TLS key fingerprint (SHA-256 of the SPKI) and the X25519 HPKE key
  device_evidence  base64 JSON: one NVIDIA evidence blob per GPU, each carrying our nonce
  collateral       the AMD VCEK, and Sigstore bundles for the code release and the platform
                   endorsements (reference measurements and hardware policies). The document also
                   carries an AMD CRL, but we take the CRL from AMD ourselves (collateral.py keeps it
                   within its signed window); AMD's ASK and ARK ship with shh-code.

Everything is checked here before the keys are used; any failed step raises AttestationFailed with
the checks done so far. Network lookups (AMD KDS for the CRL, Intel's DCAP collateral from Intel PCS, NVIDIA NRAS,
GitHub releases, the Sigstore trust root) go through injectable callables so tests run offline.
"""
from __future__ import annotations

import base64
import binascii
import datetime as _dt
import hashlib
import json
import re
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
from cryptography import x509

from .. import jsondepth, neterr
from ..backends.base import Check
from . import (
    builtin_floors,
    collateral,
    configlayout,
    configpolicy,
    dcap,
    ghcache,
    gpuopaque,
    netretry,
    nras,
    provenance,
    releasefloor,
    sevsnp,
    tdx,
)

V3_FORMAT = "https://tinfoil.sh/predicate/attestation/v3"
REPORT_DATA_ALG = "https://tinfoil.sh/report-data/v1"
CRYPTO_FORMAT = "https://tinfoil.sh/crypto-material/v1"
DEVICE_FORMAT = "https://tinfoil.sh/device-evidence/v1"
SNP_FORMAT = "https://tinfoil.sh/format/sev-snp-report/v1"
TDX_FORMAT = "https://tinfoil.sh/format/tdx-quote/v1"
GPU_FORMAT = "https://tinfoil.sh/format/nvidia-gpu-evidence/v1"
TLS_KEY_FORMAT = "https://tinfoil.sh/key/spki-fp-sha256/v1"
HPKE_KEY_FORMAT = "https://tinfoil.sh/key/x25519-hpke/v1"
# The optional "hpke-pq" item (tinfoil-go verify/document, 2026-12): a 1216-byte MLKEM768-X25519 (X-Wing, HPKE KEM
# 0x647a) public key, the 1184-byte ML-KEM-768 encapsulation key followed by the 32-byte X25519 key. Tinfoil's client
# seals to it when it is there; shh checks it in full, records its fingerprint and still seals to the X25519 "hpke"
# key. The "hpke" item may itself come in this format; shh can't seal to that yet, so such a host is skipped.
HPKE_PQ_KEY_FORMAT = "https://tinfoil.sh/key/mlkem768-x25519-hpke/v1"
MLKEM768_EK_BYTES = 1184
HPKE_PQ_KEY_BYTES = MLKEM768_EK_BYTES + 32
KEY_SETS = (frozenset({"tls", "hpke"}), frozenset({"tls", "hpke", "hpke-pq"}))
PQ_ONLY_SKIP_REASON = "post-quantum-only HPKE key, not supported yet"
CODE_COLLATERAL = "https://tinfoil.sh/collateral/sigstore-code/v1"
PLATFORM_COLLATERAL = "https://tinfoil.sh/collateral/sigstore-platform/v1"
VCEK_COLLATERAL = "https://tinfoil.sh/collateral/amd-vcek/v1"
CRL_COLLATERAL = "https://tinfoil.sh/collateral/amd-crl/v1"
# Tinfoil's config-registry layout (collateral_format attestation-collaterals/v3), rolled out host by host from
# 2026-12-02 under the same v3 document format: no "code" collateral; a "runtime" (IGVM runtime, SLSA provenance
# for tinfoilsh/cvmimage) and a "tinfoil-config" (config endorsement signed under Tinfoil's config registry root)
# instead, plus freshness approvals and per-container provenance. Verified in full by configlayout.py; only an
# unknown collateral_format is still skipped (see unsupported_layout()).
RUNTIME_COLLATERAL = "https://tinfoil.sh/collateral/igvm-runtime/v1"
CONFIG_ENDORSEMENT_COLLATERAL = "https://tinfoil.sh/collateral/config-endorsement/v2"
NEW_LAYOUT_MARKERS = frozenset({("runtime", RUNTIME_COLLATERAL), ("tinfoil-config", CONFIG_ENDORSEMENT_COLLATERAL)})
LAYOUT_SKIP_REASON = "new attestation layout, not supported yet"  # the short form in "skipped <host>: ..."
# in every message about it; agent.py looks for this text to say it plainly instead of the generic advice
LAYOUT_UNSUPPORTED = "an attestation layout this version of shh can't verify yet"
CODE_PREDICATE = "https://tinfoil.sh/predicate/snp-tdx-multiplatform/v1"
PLATFORM_PREDICATE = "https://tinfoil.sh/predicate/platform-endorsements/v1"
# Who may sign the platform endorsements (reference MRTD/RTMR0 values, machine inventory, TCB policies).
# Since 2026-10-08 Tinfoil publishes them from the cvmimage repo, as platform-vX.Y.Z releases cut by its
# platform-release.yml workflow, and its reference verifier trusts that publisher and no other:
# tinfoil-go commit 31c57af ("refactor: trust the cvmimage platform publisher", #224) set
#   platformEndorsementsRepo = "tinfoilsh/cvmimage" (endorsement/freshness/statement.go),
#   identity ^https://github\.com/tinfoilsh/cvmimage/\.github/workflows/platform-release\.yml@refs/tags/platform-v[0-9][^@]*$
#   OIDC issuer https://token.actions.githubusercontent.com, repository ID 902195777, owner ID 168487856
# (verify/internal/endorsement/provenance.go), and dropped tinfoilsh/platform-endorsements entirely, so we
# no longer accept that repo either. The tag pattern below is the stricter one the publishing workflow
# itself enforces (cvmimage .github/workflows/platform-release.yml, PLATFORM_TAG_PATTERN).
PLATFORM_REPO = "tinfoilsh/cvmimage"
PLATFORM_WORKFLOW = "platform-release.yml"
PLATFORM_TAG_PREFIX = "platform-v"
PLATFORM_TAG_RE = re.compile(r"^platform-v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\Z")
PLATFORM_REPO_ID = "902195777"
TINFOIL_OWNER_ID = "168487856"
# the release asset the v1 ("classic") platform predicate is signed over
PLATFORM_ASSET = "platform-endorsements-classic.json"
# Release repos shh-code knows, pinned by GitHub's numeric repository ID (read from api.github.com/repos/
# tinfoilsh/<repo> on 2026-10-13); a name can be deleted and re-registered, the ID cannot. All are owned by the
# tinfoilsh organisation (owner ID TINFOIL_OWNER_ID).
REPO_IDS = {
    "tinfoilsh/confidential-glm5-3-nvfp4": "1354050359",
    "tinfoilsh/confidential-deepseek-v4-1-flash": "1365454035",
    "tinfoilsh/confidential-gemma4-31b": "1200874207",
    "tinfoilsh/confidential-websearch": "1125178535",
}
# Local floors under Tinfoil's signed platform policy. The platform release supplies the minimum firmware and
# TCB levels; a release that lowers them, or that permits provisional firmware, is refused rather than followed.
# Values are those of platform-v0.1.1 (the current release on 2026-10-13); raise them, never lower them.
PLATFORM_MIN_TAG = "platform-v0.1.1"
SNP_TCB_FLOORS = {
    "Genoa": {"bootloader": 7, "tee": 0, "snp": 14, "microcode": 72},
    "Turin": {"fmc": 1, "bootloader": 1, "tee": 1, "snp": 4, "microcode": 82},
}
SNP_FIRMWARE_FLOORS = {"Genoa": ((1, 55), 21), "Turin": ((1, 58), 0)}  # (minimum API version, minimum build)
TDX_TEE_TCB_SVN_FLOOR = bytes.fromhex("03010200000000000000000000000000")
TDX_TCB_EVALUATION_FLOOR = 19
# The lowest tcbEvaluationDataNumber accepted in the Intel collateral a TDX quote is checked against (dcap.py),
# whatever the platform policy allows: what Intel's PCS served on 2026-12-01. Raise it, never lower it.
TDX_COLLATERAL_EVALUATION_FLOOR = 20
# A verified session is used for at most this long; the next request after that attests the host again.
SESSION_TTL_SECONDS = 30 * 60
# Which releases are accepted (user decision 2026-11-19, docs/PRIVACY-AUDIT.md): no time limit. An enclave's
# release R is accepted when it is in the repo's release list as a stable release (not a draft or prerelease),
# in a stable, well-formed release line (any build suffix, judged within its own line), and not below either
# floor: the highest release seen in use here (releasefloor) and the built-in floor this version of shh-code
# shipped with (builtin_floors). A model line with neither floor is new to this install and accepted only at
# the user's yes (Services.new_line, NewLine), once per install. Tinfoil publishes no security
# advisories, so the only signal that a release should no longer be trusted is the provider withdrawing it from
# the list. A signed release that is absent from the list (withdrawn), or that the list flags as a prerelease, is
# never accepted on its own: the user is asked (Services.withdrawn) only after every other check has passed, and
# without an answer it is refused. A release accepted only on that answer never raises the local floor, so the
# provider can still roll the enclave back to the listed release before it.
WITHDRAWN_LEAD = "The provider has withdrawn release"
KDS = "https://kdsintf.amd.com/vcek/v1"
KDS_SERVICE = "AMD's certificate service (kdsintf.amd.com)"  # named this way when it does not answer
MAX_AMD_CRL = 1024 * 1024  # AMD's CRLs were 0.9 KB in December 2026
NO_GPU_CHECK = "no GPU (CPU-only enclave)"
GPU_MODE_CHECK = "GPUs in an accepted confidential mode"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class AttestationFailed(Exception):
    def __init__(self, message: str, checks: list[Check], *, network: bool = False,
                 model_text: str | None = None, service: str | None = None, detail: str | None = None) -> None:
        super().__init__(message)
        self.checks = checks
        # the message without text taken from Intel's replies (dcap.DcapError.model_text), for the model. The
        # checks quote enclave text only capped and ASCII-escaped; as a second line of defence, control and
        # format characters (bidi overrides, zero-width marks) are escaped here before anything reaches the model
        self.model_text = model_safe(message if model_text is None else model_text)
        # the failing check could not get an answer from a service it needs (a timeout, a broken connection or
        # an unavailable answer such as HTTP 500 from AMD, Intel, NVIDIA or GitHub), rather than finding something
        # wrong. The host was not checked, so it is never used: the backend moves on to the next host, which has
        # to pass every check in full. `service` and `detail` (netretry.Unanswered) name the service and say
        # what it did, in our own words; None when the failure did not say
        self.network = network
        self.service = service if network else None
        self.detail = detail if network else None


def model_safe(text: str, limit: int = 2000) -> str:
    """`text` capped, with every control, format, separator (other than space) or unassigned character escaped."""
    import unicodedata

    text = text[:limit]
    return "".join(ch if ch == " " or unicodedata.category(ch)[0] not in "CZ" else ascii(ch)[1:-1] for ch in text)


class WithdrawnRefused(AttestationFailed):
    """Every other check passed, but the enclave runs a withdrawn (or prerelease) release and the answer to the
    question was no, or nobody could be asked."""


class SkippableRefusal(ValueError):
    """Raised inside a check for a failure that lets the caller try another host: the release's measured config
    does not pass the config policy, or the GPU counts of the evidence, the signed vm_shape and the measured
    config disagree (or are zero for a model), or the release is older than one already seen in use here while
    still listed. `reason` is the short form shown when the host is skipped."""

    def __init__(self, message: str, reason: str) -> None:
        super().__init__(message)
        self.reason = reason


class HostNotAccepted(AttestationFailed):
    """The host passed every other check, and failed only the config policy, GPU consistency or the local release
    floor on a release that is still listed (SkippableRefusal). The caller may try another host, which has to pass
    every check in full; any other AttestationFailed (a signature, measurement, built-in floor or
    withdrawn-release failure, among others) stays a hard stop."""

    def __init__(self, message: str, checks: list[Check], host: str, tag: str, reason: str) -> None:
        super().__init__(message, checks)
        self.host, self.tag, self.reason = host, tag, reason


class UnsupportedLayout(AttestationFailed):
    """The document is in a collateral layout this version of shh-code does not support (unsupported_layout):
    found from its structure alone, right after the format and nonce check and before anything in it is relied
    on. The host is never used and nothing is sent to it; the caller may try another host, which has to pass
    every check in full."""

    def __init__(self, message: str, checks: list[Check], host: str, reason: str = LAYOUT_SKIP_REASON) -> None:
        super().__init__(message, checks)
        self.host, self.reason = host, reason


class UnsupportedKey(ValueError):
    """Raised by the key check when the enclave's "hpke" key is in the MLKEM768-X25519 format only, which this
    version can't seal to: the host is skipped (UnsupportedLayout), never used."""


def mlkem768_x25519_key(data: object, what: str) -> tuple[bytes, bool]:
    """The raw bytes of an attested MLKEM768-X25519 HPKE key, which must be exactly 1216 bytes of lowercase hex,
    and whether its ML-KEM-768 part was put through the encapsulation key check of FIPS 203 section 7.2 (every
    coefficient below q). pyca/cryptography runs that check where it has ML-KEM (the locked 50.x does); an older
    cryptography, which shh-code's ">=42" still allows, leaves only the format and size checks, which is enough
    while shh-code never seals to this key. A key that fails is an attestation failure, never a reason to use
    another key."""
    if not isinstance(data, str) or not re.fullmatch(f"[0-9a-f]{{{2 * HPKE_PQ_KEY_BYTES}}}", data):
        raise ValueError(f"{what} is not {HPKE_PQ_KEY_BYTES} bytes of lowercase hex")
    raw = bytes.fromhex(data)
    try:
        from cryptography.hazmat.primitives.asymmetric import mlkem
    except ImportError:
        return raw, False
    try:
        mlkem.MLKEM768PublicKey.from_public_bytes(raw[:MLKEM768_EK_BYTES])
    except ValueError:
        raise ValueError(f"{what} fails the FIPS 203 encapsulation key check") from None
    return raw, True


def unsupported_layout(doc: object) -> bool:
    """Whether `doc` names a collateral_format this version does not know. None or v2 is the release ("code")
    layout and v3 the config-registry layout (configlayout.py), both verified in full; any other value is a layout
    still to come, and such a host is skipped (UnsupportedLayout), never used."""
    if not isinstance(doc, dict):
        return False
    fmt = doc.get("collateral_format")
    return fmt not in configlayout.LEGACY_COLLATERALS and fmt != configlayout.V3_COLLATERALS


class NewLineRefused(HostNotAccepted):
    """Every check passed, but the release line is new to this install and the user said no, or could not be
    asked (no terminal, or the outbound scrub's silent attempt). Another host, on an accepted line, may serve."""

    def __init__(self, message: str, checks: list[Check], host: str, tag: str, reason: str, line: NewLine) -> None:
        super().__init__(message, checks, host, tag, reason)
        self.line = line


@dataclass
class ModelSpec:
    model: str
    repo: str
    # how many GPUs the model's enclaves were last seen on: a display hint only, never an acceptance gate. What
    # is checked is that the GPU evidence, the signed vm_shape and the measured config agree on one count of at
    # least 1 (exactly 0 for a CPU-only enclave), whatever the release line
    gpus: int
    workflow: str = "tinfoil-release-publish.yml"
    # A CPU-only enclave (the websearch MCP server, not a model): it must attest no GPU at all, its signed
    # release must say gpus: 0, and GPU evidence in its document is a failure rather than something to check.
    # Model specs never set this, so they keep requiring at least one GPU.
    cpu_only: bool = False
    # GitHub's numeric IDs of the release repository and its owner, required in the signing certificate
    # (Fulcio extensions), so a deleted and re-created repository of the same name is not trusted
    repo_id: str | None = None
    owner_id: str | None = TINFOIL_OWNER_ID
    # which enclave config policy applies (attestation/configpolicy.py): "vllm" for model enclaves
    config_profile: str = "vllm"
    # Release lines (a build suffix such as +b200, or none) are not listed here: any stable, well-formed line of
    # the repository is accepted when its release passes every check, each line with its own latest release,
    # release list and floors (releasefloor). A line this install has not seen before is noted once.

    def __post_init__(self) -> None:
        if self.repo_id is None:
            self.repo_id = REPO_IDS.get(self.repo)
        if not isinstance(self.cpu_only, bool):
            raise ValueError(f"{self.model}: cpu_only must be True or False")
        if self.cpu_only:
            if not isinstance(self.gpus, int) or isinstance(self.gpus, bool) or self.gpus != 0:
                raise ValueError(f"{self.model}: a CPU-only enclave must expect exactly 0 GPUs")
        elif not isinstance(self.gpus, int) or isinstance(self.gpus, bool) or self.gpus < 1:
            raise ValueError(f"{self.model}: expected GPU count must be a whole number of at least 1")

    @property
    def config_identity(self) -> str:
        """The config-registry identity this model's enclaves must be endorsed for (the config-registry layout)."""
        return f"/{configlayout.CONFIG_ORG}/{self.model}"


@dataclass
class Verified:
    host: str
    repo: str
    tag: str
    platform: str  # "SEV-SNP" or "TDX"
    platform_detail: str
    gpus: int
    tls_fingerprint: str
    hpke_key: str
    checks: list[Check] = field(default_factory=list)
    # one line per component (code, platform endorsements) the enclave runs at a release other than the latest
    # listed one: an older release still in the list, or a withdrawn one the user chose to continue with; the
    # check and the turn's line are yellow then. Empty when both are the latest. (The name is historical: there
    # is no time limit on any of these any more.)
    grace: tuple[str, ...] = ()
    # where "latest release" came from for the code and the platform endorsements
    release_sources: tuple[str, ...] = ()
    # the matched code measurement: the SEV-SNP launch measurement, or "rtmr1=…,rtmr2=…" for TDX
    measurement: str = ""
    cpu: str = ""  # "AMD Turin" (the VCEK's product) or "Intel TDX", for the startup verdict
    gpu_model: str = ""  # the attested GPUs' model as NVIDIA's tokens name it ("GH100"); "" for CPU-only
    # the GPUs' confidential-computing mode from their signed evidence ("multi-GPU (MPT)"); "" for CPU-only
    gpu_mode: str = ""
    # the withdrawn releases the user chose to continue with, in plain words, for the audit record and /attest
    withdrawn: tuple[str, ...] = ()
    # expired revocation lists or TCB data the user allowed while their issuer was not answering (collateral.Stale
    # .short), for the check list, the audit record and /attest
    stale: tuple[str, ...] = ()
    # the entries of `grace` that are older releases still in the list (the rest are withdrawn ones)
    older: tuple[str, ...] = ()
    platform_tag: str = ""  # the platform endorsements' release (platform-vX.Y.Z)
    # the release line accepted at the user's answer during this attestation ("+b300"), else ""
    new_line: str = ""
    # (repo, tag) pairs that raise the release floors once this host is the one used (see record_floors())
    floor_records: tuple[tuple[str, str], ...] = ()
    # the config-registry layout (configlayout.py) only; empty for the release layout. The config identity
    # (/tinfoil-inference/glm-5-3) and revision are also in repo and tag
    config_scope: str = ""
    rekor: tuple[str, ...] = ()  # "config #227757825", one per Rekor entry checked
    runtime: str = ""  # the cvmimage release, "tinfoilsh/cvmimage@v0.15.5+gpu"
    containers: tuple[str, ...] = ()  # "tinfoilsh/inference@v0.1.9", one per container
    freshness: tuple[str, ...] = ()  # "config approved 1.2 h ago", one per approval
    # the one-line note for a config identity or revision new to this install, shown and audited once it is used
    config_note: str = ""
    # SHA-256 (lowercase hex) of the attested post-quantum "hpke-pq" key's bytes, as Tinfoil's verifier reports it
    # (HPKEPQPublicKeyFP), or "" when the enclave attests none. Checked and recorded; not sealed to yet
    hpke_pq_fingerprint: str = ""

    @property
    def layout(self) -> str:
        return "config" if self.config_scope else "release"

    @property
    def freshness_via_proxy(self) -> bool:
        return any(src != "api.github.com" for src in self.release_sources)


def _dcap_local(quote: bytes, http: httpx.Client, now: float) -> dcap.DcapResult:
    """Tinfoil never takes a remote DCAP verdict: dcap-qvl must be installed. (Services.dcap_verify's default
    calls dcap.verify_quote with the expired-collateral question as well; this is the same without it.)"""
    return dcap.verify_quote(quote, http, now)


@dataclass(frozen=True)
class Withdrawn:
    """A signed release the enclave runs that the provider's list of stable releases does not show: withdrawn
    (gone from the list), or still there but flagged as a prerelease (`prerelease`)."""
    component: str  # "glm-5-3 (tinfoilsh/confidential-glm5-3-nvfp4)", "the enclave platform (tinfoilsh/cvmimage)"
    tag: str
    successor: str | None  # the newest listed release of the same line, when it is newer than `tag`
    repo: str = ""  # the repository whose floor this release would otherwise raise
    prerelease: bool = False  # listed, but flagged as a prerelease rather than withdrawn

    @property
    def text(self) -> str:
        """The plain-language warning, without the question."""
        newer = (f"Newer release {self.successor} exists, but the provider hasn't switched to it yet."
                 if self.successor else "There is no newer release yet.")
        if self.prerelease:
            return (f"Release {self.tag} of {self.component}, which this enclave runs, isn't in the provider's "
                    "list of stable releases: it is marked as a prerelease. Providers do that when a release "
                    f"isn't ready for general use, or to pull one back; we can't tell which. {newer} Your messages "
                    "would still be encrypted to this enclave, but you'd be relying on software its own maker "
                    "hasn't released as stable.")
        return (f"{WITHDRAWN_LEAD} {self.tag} of {self.component}, which this enclave still runs. Providers "
                "withdraw a release when it is broken or has a security problem; we can't tell which. "
                f"{newer} Your messages would still be encrypted to this enclave, but you'd be relying on "
                "software its own maker has pulled.")

    @property
    def short(self) -> str:
        """One line for the startup notice and the audit record."""
        return f"{self.tag} of {self.component}" + (" (marked as a prerelease)" if self.prerelease else "")


NEW_LINE_LEAD = "Tinfoil has a new build line"
NEW_LINE_NO_TERMINAL = "Run shh once interactively to accept it."
NEW_LINE_QUESTION = "Accept this build line?"
NEW_LINE_UNACCEPTED = "a build line this install hasn't accepted"  # in the reason a host on one is skipped for


@dataclass(frozen=True)
class NewLine:
    """A release line of a model's repository that this install has not accepted before: no built-in floor and
    no local floor for it (a line is accepted once an enclave on it has passed here, which records its floor).
    Asked about once every other check has passed; a yes is remembered through that floor."""
    model: str
    repo: str
    line: str  # the build suffix ("b300"), or "" for plain vX.Y.Z
    tag: str
    gpus: int

    @property
    def text(self) -> str:
        """The plain-language statement, without the question."""
        return (f"{NEW_LINE_LEAD} {_line_label(self.line)} for {self.model} ({self.tag}, {self.gpus} GPU"
                f"{'' if self.gpus == 1 else 's'}). It's signed by Tinfoil's release workflow and its config passes "
                "shh's privacy checks, but this install hasn't seen it before.")

    @property
    def question(self) -> str:
        return f"{self.text} {NEW_LINE_QUESTION}"


def line_accepted(repo: str, release_line: str) -> bool:
    """Whether this install already accepts `release_line` of `repo` without asking: it has a built-in floor (it
    was live when this version of shh-code was made), or an enclave on it has passed here before (local floor)."""
    return builtin_floors.floor(repo, release_line) is not None or releasefloor.floor(repo, release_line) is not None


WITHDRAWN_QUESTION = "Continue anyway?"


@dataclass
class Services:
    """Network-facing helpers; replaced by fakes in the offline tests."""
    http: httpx.Client
    now: Callable[[], float]
    dsse: provenance.Dsse = provenance.sigstore_verify_dsse
    # Sigstore's trusted root (Rekor v2 logs and timestamp authorities) for the config-registry layout's
    # key-signed bundles, verified offline
    trusted_root: Callable[[], Any] = provenance.sigstore_trusted_root
    # GitHub's "latest" flag for a repo; for a plain-line model asked only when api.github.com cannot answer
    # plain_line_release, since Tinfoil's proxy serves this question and not a model's release list
    latest_release: Callable[[str, httpx.Client], provenance.Release] = provenance.latest_release
    # the newest release of a plain (suffixless) line, from its release list on api.github.com alone; raises
    # provenance.GitHubUnavailable when GitHub cannot answer
    plain_line_release: Callable[[str, str, httpx.Client], provenance.Release] = provenance.plain_line_release
    # the newest platform-vX.Y.Z release and those below it; told the enclave's platform tag, so the list's later
    # pages are not read once a page lists it (provenance.latest_series_release)
    latest_platform: Callable[[httpx.Client, str], provenance.Release] = (
        lambda http, tag: provenance.latest_series_release(PLATFORM_REPO, PLATFORM_TAG_PREFIX, PLATFORM_ASSET, http,
                                                           want=tag))
    # every stable release of a given latest one's line, highest first; only asked when the enclave does not run
    # the latest, to see whether its release is still listed or was withdrawn
    line_releases: Callable[[str, str, httpx.Client], list[provenance.Release]] = provenance.line_releases
    # the newest release in the same release line as a given tag (v0.0.10+b200 -> the highest +b200 release);
    # asked when the enclave runs a build variant, or when GitHub's "latest" names another line's release
    latest_line_release: Callable[[str, str, httpx.Client], provenance.Release] = provenance.latest_line_release
    # asked, once every other check has passed, whether to continue with a withdrawn release (True) or not;
    # None refuses every withdrawn release (no one to ask). The backend's WithdrawnPolicy.decide fills it in
    withdrawn: Callable[[Withdrawn], bool] | None = None
    # asked about a model's release line this install has not accepted yet (NewLine); None, or False, refuses it
    new_line: Callable[[NewLine], bool] | None = None
    # None: dcap.verify_quote with this Services' stale, note and stale_used (tests put a fake here)
    dcap_verify: Callable[[bytes, httpx.Client, float], dcap.DcapResult] | None = None
    nras_verify: Callable[..., nras.GpuResult] = nras.verify_gpus
    progress: Callable[[str], None] | None = None  # told the name of each check before it runs
    # False: a passing attestation records no release floor; the caller records the chosen host's with
    # record_floors() once it has picked one (the backend attests more than one host when preferring the latest)
    record_floors: bool = True
    # asked whether an expired revocation list or TCB data may be used for this session while its issuer is not
    # answering (collateral.Stale); None, or False, refuses it. The backend's WithdrawnPolicy.decide_stale
    stale: Callable[[collateral.Stale], bool] | None = None
    # the expired pieces the user allowed during this attestation (filled in by amd_crl and dcap_verify)
    stale_used: list[collateral.Stale] = field(default_factory=list)
    note: Callable[[str], None] | None = None  # a dim note (a skipped daily refresh, a damaged saved copy)

    def amd_chain(self, product: str) -> tuple[x509.Certificate, x509.Certificate]:
        """(ASK, ARK) of the product: the certificates that ship with shh-code (bundled_collateral.AMD_CHAINS),
        checked on every use against the pinned ARK key, their signatures and their validity. AMD's KDS is not
        asked for them."""
        return sevsnp.bundled_chain(product, _dt.datetime.fromtimestamp(self.now(), _dt.UTC))

    def amd_crl(self, product: str) -> bytes:
        """AMD's CRL for the product, from AMD itself (not from the enclave's collateral): a copy inside its
        window, fetched again at most once a day, or a fresh one (collateral.py)."""
        if product not in sevsnp.ARK_SPKI_SHA256:
            raise sevsnp.SnpError(f"unknown AMD product {product!r}")
        now = self.now()
        ark = self.amd_chain(product)[1]
        key = f"amd-crl/{product}"

        def fetch() -> collateral.Copy:
            try:
                r = netretry.fetch(lambda: self.http.get(f"{KDS}/{product}/crl", timeout=60))
            except httpx.HTTPError as e:
                raise sevsnp.SnpError(neterr.unreachable("AMD KDS (kdsintf.amd.com)", e),
                                      network=netretry.no_answer(e), service=KDS_SERVICE,
                                      detail=neterr.unanswered("kdsintf.amd.com", e)) from None
            if r.status_code != 200 or not r.content:
                raise sevsnp.SnpError(f"AMD KDS returned HTTP {r.status_code} for the CRL",
                                      network=r.status_code != 200 and netretry.unavailable(r.status_code),
                                      service=KDS_SERVICE, detail=f"HTTP {r.status_code}")
            if len(r.content) > MAX_AMD_CRL:
                raise sevsnp.SnpError(f"AMD KDS sent a CRL larger than the {MAX_AMD_CRL:,} byte limit")
            return collateral.Copy(r.content)

        def stale(end: float, e: BaseException) -> collateral.Stale:
            return collateral.Stale(key, f"AMD's revocation list for this enclave's chips ({product})", "AMD",
                                    "a chip revoked since then wouldn't be caught", "list", end, now,
                                    getattr(e, "service", None) or KDS_SERVICE, getattr(e, "detail", None))

        def window(c: collateral.Checked) -> None:
            if now < c.start:
                raise sevsnp.SnpError("AMD CRL is dated in the future (check this machine's clock)")
            if now >= c.end:
                raise sevsnp.SnpError("AMD CRL is out of date")

        got = collateral.obtain(key, what=f"AMD CRL for {product}", now=now, fetch=fetch,
                                check=lambda c: sevsnp.check_crl(c.body, ark), window=window, cap=MAX_AMD_CRL,
                                stale=stale, ask=self.stale, error=sevsnp.SnpError, note=self.note)
        if got.stale is not None:
            self.stale_used.append(got.stale)
        return got.copy.body

    def verify_dcap(self, quote: bytes) -> dcap.DcapResult:
        if self.dcap_verify is not None:
            return self.dcap_verify(quote, self.http, self.now())
        return dcap.verify_quote(quote, self.http, self.now(), ask=self.stale, note=self.note,
                                 stale_used=self.stale_used)


def b64d(s) -> bytes:
    if not isinstance(s, str):
        raise ValueError("expected a base64 string")
    try:
        return base64.b64decode(s + "=" * (-len(s) % 4), validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("invalid base64") from None


def expected_report_data(nonce: bytes, crypto_material: bytes, device_evidence: bytes) -> bytes:
    return hashlib.sha256(REPORT_DATA_ALG.encode() + nonce + hashlib.sha256(crypto_material).digest()
                          + hashlib.sha256(device_evidence).digest()).digest() + bytes(32)


def _dict(value, what: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{what} is not a JSON object")
    return value


def _json_object(raw: bytes, what: str) -> dict:
    """`raw` (enclave-supplied bytes) parsed as a JSON object under jsondepth's nesting limit; anything else is a
    ValueError naming `what`, so the step fails closed as a verification failure."""
    try:
        value = jsondepth.loads(raw)
    except jsondepth.TooDeep as e:
        raise ValueError(f"{what} is not usable JSON ({e})") from None
    except (ValueError, RecursionError):
        raise ValueError(f"{what} is not JSON") from None
    return _dict(value, what)


def _list_of_dicts(value, what: str) -> list[dict]:
    if not isinstance(value, list) or not all(isinstance(v, dict) for v in value):
        raise ValueError(f"{what} is not a list of JSON objects")
    return value


def _collateral(doc: dict, cid: str, fmt: str) -> dict:
    items = [c for c in _list_of_dicts(doc.get("collateral"), "collateral") if c.get("id") == cid]
    if len(items) != 1 or items[0].get("format") != fmt or not isinstance(items[0].get("data"), dict):
        raise ValueError(f"attestation has no single {cid!r} collateral of format {fmt}")
    return items[0]["data"]


def verify_document(doc: dict, nonce: bytes, host: str, spec: ModelSpec, svc: Services) -> Verified:
    checks: list[Check] = []
    state: dict = {}
    svc.stale_used.clear()  # filled in by the CPU check's collateral (collateral.py), for this attestation only

    grace: list[str] = []
    older: list[str] = []  # the grace entries that are older releases still listed
    pending: list[Withdrawn] = []  # withdrawn releases, asked about once everything else has passed

    # A config policy or GPU consistency failure is recorded here and every remaining check still runs: the host
    # is refused at the end, and only a host whose failures are all of this kind raises HostNotAccepted (so the
    # caller may try another host). Any other failure stops at once, as always.
    refused: list[SkippableRefusal] = []

    def step(name: str, fn: Callable[[], str]) -> None:
        if svc.progress is not None:
            svc.progress(name)
        before = len(grace)
        try:
            detail = fn()
        except SkippableRefusal as e:
            checks.append(Check(name, False, str(e)))
            refused.append(e)
            return
        except UnsupportedKey as e:  # like an unknown layout: the host is skipped, never used
            checks.append(Check(name, False, str(e)))
            raise UnsupportedLayout(f"{host} uses {LAYOUT_UNSUPPORTED} ({e})", checks, host,
                                    PQ_ONLY_SKIP_REASON) from None
        except Exception as e:  # noqa: BLE001 - whatever goes wrong in a step, the attestation fails closed
            known = (ValueError, tdx.QuoteError, sevsnp.SnpError, dcap.DcapError, nras.NrasError,
                     provenance.ProvenanceError)
            msg = (str(e) if isinstance(e, known) and not isinstance(e, (KeyError, UnicodeError)) else
                   f"malformed attestation data ({type(e).__name__}: {str(e)[:120]})")
            checks.append(Check(name, False, msg))
            lead = f"attestation check '{name}' failed for {host}: "
            raise AttestationFailed(lead + msg, checks, network=_network_failure(e),
                                    model_text=lead + e.model_text if isinstance(e, dcap.DcapError) else None,
                                    service=getattr(e, "service", None), detail=getattr(e, "detail", None)
                                    ) from None
        checks.append(Check(name, True, detail, warn=len(grace) > before))

    def fmt() -> str:
        _dict(doc, "attestation document")
        if doc.get("format") != V3_FORMAT:
            raise ValueError(f"Tinfoil changed its attestation format ({configlayout.shown(doc.get('format'))}); this "
                             f"version of shh-code only understands {V3_FORMAT}. Update shh-code")
        ch = _dict(doc.get("challenge"), "challenge")
        if ch.get("nonce") != nonce.hex():
            raise ValueError("challenge nonce is not our fresh nonce")
        if ch.get("report_data_algorithm") != REPORT_DATA_ALG:
            raise ValueError(f"unknown report_data algorithm {configlayout.shown(ch.get('report_data_algorithm'))}")
        return "v3 document, challenge carries our fresh 32-byte nonce"

    def binding() -> str:
        cm, de = b64d(doc["crypto_material"]), b64d(doc["device_evidence"])
        rd = expected_report_data(nonce, cm, de)
        if doc["challenge"].get("report_data") != rd.hex():
            raise ValueError("challenge report_data differs from SHA256(alg | nonce | H(keys) | H(GPU evidence))")
        endorsed = _dict(_dict(doc.get("cpu_evidence"), "cpu_evidence").get("endorsed"), "endorsed hashes")
        if endorsed.get("crypto_material_hash") != hashlib.sha256(cm).hexdigest() or \
                endorsed.get("device_evidence_hash") != hashlib.sha256(de).hexdigest():
            raise ValueError("endorsed hashes differ from the delivered key and GPU material")
        state.update(cm=cm, de=de, rd=rd)
        return "REPORT_DATA recomputed from our nonce, the key material and the GPU evidence"

    def keys() -> str:
        cmj = _json_object(state["cm"], "crypto_material")
        if cmj.get("format") != CRYPTO_FORMAT:
            raise ValueError("unknown crypto_material format")
        items = {}
        for it in _list_of_dicts(cmj.get("items"), "crypto_material items"):
            if it.get("id") in items:
                raise ValueError(f"duplicate {it.get('id')} key")
            items[it.get("id")] = it
        if set(items) not in KEY_SETS:
            raise ValueError(f"expected a tls and an hpke key, and at most an hpke-pq key besides, got "
                             f"{sorted(map(str, items))}")
        if items["tls"].get("format") != TLS_KEY_FORMAT:
            raise ValueError("unexpected TLS key format")
        pq_fp, fips = "", False
        if "hpke-pq" in items:
            if items["hpke-pq"].get("format") != HPKE_PQ_KEY_FORMAT:
                raise ValueError(f"hpke-pq key in an unexpected format "
                                 f"({configlayout.shown(items['hpke-pq'].get('format'))})")
            pq_raw, fips = mlkem768_x25519_key(items["hpke-pq"].get("data"), "hpke-pq key")
            pq_fp = hashlib.sha256(pq_raw).hexdigest()
        if items["hpke"].get("format") == HPKE_PQ_KEY_FORMAT:
            mlkem768_x25519_key(items["hpke"].get("data"), "hpke key")  # malformed is a failure, not a skip
            raise UnsupportedKey("its hpke key is MLKEM768-X25519 only, and this version of shh-code can seal only "
                                 "to an X25519 one")
        if items["hpke"].get("format") != HPKE_KEY_FORMAT:
            raise ValueError("unexpected HPKE key format")
        tls_fp, hpke = str(items["tls"].get("data", "")), str(items["hpke"].get("data", ""))
        if not _HEX64.match(tls_fp) or not _HEX64.match(hpke):
            raise ValueError("keys are not 32-byte lowercase hex")
        state.update(tls=tls_fp, hpke=hpke, hpke_pq_fp=pq_fp)
        pq = (f"; post-quantum MLKEM768-X25519 sha256 {pq_fp[:16]}… ("
              f"{'FIPS 203 key check passed' if fips else 'format and size checked'}; attested, not used yet)"
              if pq_fp else "")
        return f"TLS SPKI sha256 {tls_fp[:16]}…, HPKE X25519 {hpke[:16]}…{pq}"

    def code() -> str:
        data = _collateral(doc, "code", CODE_COLLATERAL)
        if data.get("repo") != spec.repo:
            raise ValueError(f"enclave runs code from {data.get('repo')!r}, "
                             f"but {spec.model} must come from {spec.repo}")
        tag, digest = str(data.get("tag", "")), str(data.get("digest", "")).lower()
        if not _HEX64.match(digest):
            raise ValueError("code digest is not a sha256")
        if not spec.repo_id or not spec.owner_id:
            raise ValueError(f"{spec.repo} has no pinned GitHub repository and owner ID in this version of shh-code")
        st = provenance.verify_bundle(data.get("sigstore_bundle"), repo=spec.repo, tag=tag, digest=digest,
                                      workflow=spec.workflow, predicate_type=CODE_PREDICATE, dsse=svc.dsse,
                                      repo_id=spec.repo_id, owner_id=spec.owner_id)
        state.update(tag=tag, code=st.predicate)
        return (f"{spec.repo}@{tag} signed by GitHub Actions ({spec.workflow}, repo ID {spec.repo_id}), "
                f"Rekor-logged, digest {digest[:16]}…")

    def config() -> str:
        # the signed predicate is the release's tinfoil-deployment.json: the same object whose measurements are
        # compared below, carrying the config bytes the measured kernel command line names by hash. A config
        # the policy refuses lets the caller try another host; the next one is checked in full
        try:
            return configpolicy.check_deployment(state["code"], repo=spec.repo, tag=state["tag"],
                                                 profile=spec.config_profile)
        except ValueError as e:
            state["config_refused"] = True
            raise SkippableRefusal(str(e), f"runs {state['tag']}, whose configuration doesn't pass shh's config "
                                           f"policy ({_policy_detail(str(e))})") from None

    def below_local_floor(repo: str, fn: Callable[[], str]) -> Callable[[], str]:
        """Run a release check whose _floors() call may find the enclave below the local floor (BelowFloor,
        kept in state rather than raised, so the release list is still read). A release that is below it but
        still listed, stable and not below the built-in floor refuses only this host: another one may serve,
        and has to pass every check in full. Below it and withdrawn or a prerelease stays a hard stop."""
        def run() -> str:
            detail = fn()
            e = state.get("below", {}).get(repo)
            if e is None:
                return detail
            if any(w.repo == repo for w in pending):
                raise e
            raise SkippableRefusal(str(e), f"runs {e.tag} of {repo}, older than {e.have}, which shh has already "
                                           "seen in use here")
        return run

    def latest() -> str:
        # an unrecognised tag format fails here, with its own message. A build suffix (v0.0.10+b200) names a
        # hardware or build variant: each suffix, and no suffix, is its own release line, and "latest", the
        # floors and the release list are all read within the enclave's line, never across lines
        own_line = releasefloor.line(state["tag"])
        # a model line this install has not accepted yet: asked about once every other check has passed
        if not spec.cpu_only and not line_accepted(spec.repo, own_line):
            state["new_line"] = own_line

        def lookup() -> provenance.Release:
            rel = None
            if not own_line:
                # the line's release list decides its latest release, and the same (cached) reply then lists the
                # releases below it: one request. Only when GitHub can't answer is the "latest" flag asked, which
                # Tinfoil's proxy serves, as before
                try:
                    rel = svc.plain_line_release(spec.repo, state["tag"], svc.http)
                except provenance.GitHubUnavailable:
                    rel = svc.latest_release(spec.repo, svc.http)
            # a "latest" tag in a format we cannot read is refused here, never quietly replaced by the release list
            if rel is None or releasefloor.line(rel.tag) != own_line:
                # GitHub's one "latest" flag names a single release of the whole repo, possibly another variant's
                rel = svc.latest_line_release(spec.repo, state["tag"], svc.http)
                if not releasefloor.same_line(rel.tag, state["tag"]):
                    raise ValueError(f"the release list named {rel.tag[:60]!r} as the latest of the line of "
                                     f"{state['tag']}; refusing to compare release lines")
            return rel

        # GitHub's replies may come from ghcache, at most TTL_SECONDS old (the withdrawal-detection delay)
        started, hits = ghcache.clock(), ghcache.hits()
        reread = False
        try:
            rel = lookup()
        except provenance.ProvenanceError:
            # a cached release list from before the first release of the enclave's line has no release of that
            # line: read again rather than fail for up to the TTL. A fresh answer that says so still fails
            if ghcache.hits() == hits:
                raise
            reread = True
        if reread:
            # outside the except block, so a failure here does not carry the first one in its context: a real
            # failure after a first read that broke off must not pass for a network failure (_network_failure)
            with ghcache.fresh_since(started):
                rel = lookup()
        state.setdefault("sources", []).append(rel.source)
        source_at = len(state["sources"]) - 1
        _floors(spec.repo, state["tag"], tofu=not spec.cpu_only, below=state.setdefault("below", {}))
        have = releasefloor.floor(spec.repo, own_line)
        seen = f"{'not older than ' + have + ', the newest seen in use before' if have else 'none seen in use before'}"
        data = _collateral(doc, "code", CODE_COLLATERAL)
        enclave_digest = str(data.get("digest", "")).lower()
        chain: list[provenance.Release] = []
        if rel.tag != state["tag"]:
            try:
                chain = svc.line_releases(spec.repo, rel.tag, svc.http)
                again = state["tag"] not in {r.tag for r in chain}
            except provenance.ReleaseListDisagrees:
                # "latest" and the list are separate replies, possibly of different ages (a cached /latest from
                # before a new release and a fresh list, or the reverse). Only two fresh answers that disagree
                # are an error
                if ghcache.hits() == hits:
                    raise
                again = True
            if again and ghcache.hits() != hits:
                # cached replies do not list the enclave's release (it may be newer than they are) or disagree
                # with each other, so they are read again before the enclave's release can count as withdrawn
                with ghcache.fresh_since(started):
                    rel = lookup()
                    chain = [] if rel.tag == state["tag"] else svc.line_releases(spec.repo, rel.tag, svc.http)
                state["sources"][source_at] = rel.source
        if rel.tag == state["tag"]:
            if rel.digest is not None and rel.digest != enclave_digest:
                raise ValueError("the latest release names a different digest")
            return f"{state['tag']} is the latest release of {spec.repo} (according to {_source(rel)}; {seen})"
        state["sources"].extend(r.source for r in chain[:1])
        before = len(pending)
        detail = _listed(state["tag"], enclave_digest, rel, chain, f"{spec.model} ({spec.repo})", pending,
                         repo=spec.repo)
        grace.append(f"{spec.repo}: {detail}")
        if len(pending) == before:
            older.append(grace[-1])
        return f"{detail} (according to {_source(rel)}; {seen})"

    def platform() -> str:
        data = _collateral(doc, "platform", PLATFORM_COLLATERAL)
        source = data.get("repo")
        if source != PLATFORM_REPO:
            raise ValueError(f"the enclave's platform endorsements come from {str(source)[:80]!r}, a source this "
                             f"version of shh-code does not trust (it accepts only {PLATFORM_REPO}). This may be "
                             "an upstream change at Tinfoil; update shh-code to a version that knows about it")
        tag, digest = str(data.get("tag", "")), str(data.get("digest", "")).lower()
        if not PLATFORM_TAG_RE.match(tag):
            raise ValueError(f"platform endorsements tag {tag[:80]!r} is not a {PLATFORM_TAG_PREFIX}X.Y.Z release")
        if releasefloor.version(tag) < releasefloor.version(PLATFORM_MIN_TAG):
            raise ValueError(f"platform endorsements {tag} are older than {PLATFORM_MIN_TAG}, the oldest this version "
                             "of shh-code accepts")
        if not _HEX64.match(digest):
            raise ValueError("platform endorsements digest is not a sha256")
        st = provenance.verify_bundle(data.get("sigstore_bundle"), repo=PLATFORM_REPO, tag=tag, digest=digest,
                                      workflow=PLATFORM_WORKFLOW, predicate_type=PLATFORM_PREDICATE, dsse=svc.dsse,
                                      repo_id=PLATFORM_REPO_ID, owner_id=TINFOIL_OWNER_ID)
        p = st.predicate
        for key in ("measurements", "policies", "machines"):
            _dict(p.get(key, {} if key == "machines" else None), f"platform endorsements' {key}")
        for key in ("measurements", "policies"):
            for name, value in p[key].items():
                _dict(value, f"platform endorsement {key}[{name!r}]")
        _floors(PLATFORM_REPO, tag, below=state.setdefault("below", {}))
        started, hits = ghcache.clock(), ghcache.hits()
        rel = svc.latest_platform(svc.http, tag)
        if tag not in {rel.tag, *(r.tag for r in rel.series)} and ghcache.hits() != hits:
            # as for the code: cached replies that do not list the enclave's release are read again first
            with ghcache.fresh_since(started):
                rel = svc.latest_platform(svc.http, tag)
        state.setdefault("sources", []).append(rel.source)
        signed = (f"{PLATFORM_REPO}@{tag} signed by GitHub Actions ({PLATFORM_WORKFLOW}, repo ID {PLATFORM_REPO_ID}), "
                  "Rekor-logged")
        if rel.tag == tag:
            if rel.digest != digest:
                raise ValueError(f"the {PLATFORM_ASSET} of release {tag} has a different digest")
            state.update(platform=p, platform_tag=tag)
            return f"{signed}, latest platform release (according to {_source(rel)})"
        # the enclave's endorsements are not the latest: the same rule as for the code, within the
        # platform-vX.Y.Z series (the release list that found the latest also lists the releases below it)
        before = len(pending)
        detail = _listed(tag, digest, rel, [rel, *rel.series], f"the enclave platform ({PLATFORM_REPO})", pending,
                         repo=PLATFORM_REPO, asset=PLATFORM_ASSET)
        grace.append(f"{PLATFORM_REPO}: {detail}")
        if len(pending) == before:
            older.append(grace[-1])
        state.update(platform=p, platform_tag=tag)
        return f"{signed}, {detail} (according to {_source(rel)})"

    def cpu() -> str:
        ev = _dict(doc.get("cpu_evidence"), "cpu_evidence")
        raw = b64d(ev.get("report_base64"))
        if ev.get("format") == SNP_FORMAT:
            return _snp(raw)
        if ev.get("format") == TDX_FORMAT:
            return _tdx(raw)
        raise ValueError(f"unsupported CPU evidence format {ev.get('format')!r}")

    def _snp(raw: bytes) -> str:
        report = sevsnp.parse_report(raw)
        vdata = _collateral(doc, "cpu-endorsement", VCEK_COLLATERAL)
        with warnings.catch_warnings():  # AMD's VCEK serials trip a cryptography deprecation warning
            warnings.simplefilter("ignore")
            vcek = x509.load_der_x509_certificate(b64d(vdata.get("vcek_der_base64")))
        product = sevsnp.vcek_product(vcek)
        ask, ark = svc.amd_chain(product)
        crl = svc.amd_crl(product)
        machine = state["platform"].get("machines", {}).get(report.chip_id.hex())
        if machine is not None and not isinstance(machine, str):
            raise ValueError("platform endorsements' machine entry is not a policy name")
        pol = state["platform"]["policies"].get(machine) if machine else None
        if not pol or pol.get("platform") != "sev-snp" or not isinstance(pol.get("sev_snp"), dict):
            raise sevsnp.SnpError("this chip is not listed with an SEV-SNP policy in Tinfoil's platform endorsements")
        weak = _snp_floor_problem(pol["sev_snp"], product)
        if weak:
            raise sevsnp.SnpError(f"Tinfoil's platform policy {machine} {weak}; shh-code refuses a weaker platform "
                                  "policy than the one it was built against")
        now = _dt.datetime.fromtimestamp(svc.now(), _dt.UTC)
        expired_ok = any(s.key == f"amd-crl/{product}" for s in svc.stale_used)
        res = sevsnp.verify_report(report, vcek, ask, ark, crl, state["rd"], now, pol["sev_snp"],
                                   crl_expired_ok=expired_ok)
        state.update(platform_name="SEV-SNP", measurement=("snp", res.measurement), cpu_name=f"AMD {product}")
        if "registry" in state:
            # the config-registry layout: the hardware-signed HOST_DATA is the SHA-256 of the endorsed config
            if report.host_data.hex() != state["registry"].digest:
                raise sevsnp.SnpError("HOST_DATA is not the SHA-256 of the registry-endorsed config")
            return f"{res.detail}, machine policy {machine}, HOST_DATA = SHA-256 of the endorsed config"
        return f"{res.detail}, machine policy {machine}"

    def _tdx(raw: bytes) -> str:
        quote = tdx.parse_quote(raw)
        if quote.debug:
            raise tdx.QuoteError("TD_ATTRIBUTES has the DEBUG bit set")
        if quote.report_data != state["rd"]:
            raise tdx.QuoteError("report_data does not match the value recomputed from our nonce")
        body = quote.raw[tdx.HEADER_LEN:tdx.HEADER_LEN + 584]
        registry = state.get("registry")
        for name, (a, b) in TDX_ZERO_FIELDS.items():
            if name == "MRCONFIGID" and registry is not None:
                # the config-registry layout: MRCONFIGID is the SHA-256 of the endorsed config, then 16 zero bytes
                if body[a:b] != bytes.fromhex(registry.digest) + bytes(16):
                    raise tdx.QuoteError("MRCONFIGID is not the SHA-256 of the registry-endorsed config")
                continue
            if body[a:b] != bytes(b - a):
                raise tdx.QuoteError(f"{name} is not zero")
        res = svc.verify_dcap(quote.raw)
        state.update(platform_name="TDX", measurement=("tdx", quote), cpu_name="Intel TDX", dcap=res)
        bound = ", MRCONFIGID = SHA-256 of the endorsed config" if registry is not None else ""
        return f"Intel TDX, {res.method}: {res.detail}, debug off{bound}"

    def measurement() -> str:
        code_p, plat = state["code"], state["platform"]
        kind, value = state["measurement"]
        if kind == "snp":
            want = str(code_p.get("snp_measurement", "")).lower()
            if not want or value != want:
                raise ValueError("SEV-SNP launch measurement differs from the signed release")
            state["measurement_hex"] = value
            return f"launch measurement {value[:16]}… equals the release's snp_measurement"
        quote: tdx.TdxQuote = value
        tm = code_p.get("tdx_measurement") or {}
        if (quote.rtmrs[1].hex() != str(tm.get("rtmr1", "")).lower()
                or quote.rtmrs[2].hex() != str(tm.get("rtmr2", "")).lower()):
            raise ValueError("RTMR1/RTMR2 differ from the signed release")
        if quote.rtmrs[3] != bytes(48):
            raise ValueError("RTMR3 is not zero (something was extended after boot)")
        shape = code_p.get("vm_shape") or {}
        names = [n for n, m in plat["measurements"].items() if isinstance(m, dict)
                 and m.get("mrtd") == quote.mrtd.hex() and m.get("rtmr0") == quote.rtmrs[0].hex()
                 and all((m.get("shape") or {}).get(k) == shape.get(k) for k in ("cpus", "memory_mb", "disks"))]
        if not names:
            raise ValueError("MRTD/RTMR0 match no endorsed platform of this VM shape")
        body = quote.raw[48:48 + 584]
        problems = []
        for pname, pol in plat["policies"].items():
            t = pol.get("tdx") if isinstance(pol, dict) and pol.get("platform") == "tdx" else None
            if not isinstance(t, dict) or not set(names) & set(t.get("platform_measurements") or []):
                continue
            why = (_tdx_floor_problem(t) or _tdx_policy_problem(quote.raw[12:28], body, t)
                   or _tdx_collateral_problem(state["dcap"], t))
            if why is None:
                state["measurement_hex"] = f"rtmr1={quote.rtmrs[1].hex()},rtmr2={quote.rtmrs[2].hex()}"
                return f"MRTD/RTMR0 endorsed ({names[0]}), RTMR1/2 equal the release, RTMR3 zero, policy {pname}"
            problems.append(f"{pname}: {why}")
        raise ValueError("no TDX platform policy accepts this quote"
                         + (f" ({'; '.join(problems)})" if problems else ""))

    def gpus() -> str:
        dej = _json_object(state["de"], "device_evidence")
        if dej.get("format") != DEVICE_FORMAT:
            raise ValueError("unknown device_evidence format")
        items = _list_of_dicts(dej.get("items"), "device_evidence items")
        if not items:
            raise SkippableRefusal("no GPU evidence", f"runs {state['tag']} with no GPU evidence")
        evs = []
        for it in items:
            if it.get("vendor") != "nvidia" or it.get("kind") != "gpu" or it.get("format") != GPU_FORMAT:
                raise ValueError(f"unexpected device evidence item {configlayout.shown(it.get('id'))}")
            ev = _dict(it.get("evidence"), f"{it.get('id')} evidence")
            if ev.get("nonce") != nonce.hex():
                raise nras.NrasError(f"{it.get('id')}: GPU evidence nonce is not our nonce")
            evs.append(ev)
        arch = {ev.get("arch") for ev in evs}
        if len(arch) != 1:
            raise ValueError("GPU evidence mixes architectures")
        # GPU consistency, for every release line alike: the evidence, the signed vm_shape and the measured
        # config (its hash is on the signed, measured kernel command line) name one count. Compared after NRAS
        # below, so a host is only skipped for it when the GPUs themselves checked out
        if "registry" in state:
            # the config-registry layout has no vm_shape: the endorsed, hardware-bound config names the count
            want = state["registry"].config.get("gpus")
            cfg_gpus = want
        else:
            want = (state["code"].get("vm_shape") or {}).get("gpus")
            try:
                cfg_gpus = configpolicy.load_yaml(configpolicy.config_bytes(state["code"]).decode()).get("gpus")
            except ValueError:
                if not state.get("config_refused"):
                    raise
                cfg_gpus = ...  # unreadable, and already refused by the config policy above
        cfg = str(cfg_gpus).strip()[:20] if cfg_gpus is not None and cfg_gpus is not ... else None
        problem = None
        if not isinstance(want, int) or isinstance(want, bool) or want != len(evs):
            problem = f"{len(evs)} GPU evidence items, but the signed release expects {want!r} GPUs"
        elif cfg_gpus is ...:
            pass
        elif cfg is None:
            problem = (f"the enclave's config does not say how many GPUs it uses, while its signed vm_shape and "
                       f"evidence say {want}")
        elif cfg != str(want):
            problem = f"the enclave's config asks for {cfg!r} GPUs, but its signed vm_shape and evidence say {want}"
        state["gpu_evidence"] = [e.get("evidence") for e in evs]  # what NRAS gets, read again by gpu_mode()
        payload = json.dumps({"nonce": nonce.hex(), "arch": evs[0]["arch"], "claims_version": nras.CLAIMS_VERSION,
                              "evidence_list": [{"certificate": e["certificate"], "evidence": e["evidence"]}
                                                for e in evs]})
        res = svc.nras_verify(payload, nonce.hex(), svc.http, svc.now())
        if res.gpus != len(evs):
            raise nras.NrasError(f"NRAS attested {res.gpus} GPUs, evidence has {len(evs)}")
        state["gpus"] = res.gpus
        state["gpu_model"] = "/".join(getattr(res, "models", ()) or ())
        if problem is not None:
            raise SkippableRefusal(problem, f"runs {state['tag']} with GPU counts that disagree ({len(evs)} in the "
                                            f"evidence, {want!r} in the signed vm_shape, "
                                            f"{cfg if cfg is not None else 'none'} in the config)")
        return res.detail + "; evidence hash-bound into REPORT_DATA"

    def gpu_mode() -> str:
        # the GPUs' confidential-computing mode, from the same signed evidence bytes NRAS got (and REPORT_DATA
        # binds): SPT or MPT on every GPU alike, else a hard stop whatever NRAS said (gpuopaque)
        evidence = state.get("gpu_evidence") or []
        state["gpu_mode"] = gpuopaque.check_modes(evidence)
        return (f"confidential computing: {state['gpu_mode']}, the same on all {len(evidence)} GPU(s), "
                "from each GPU's signed measurement report")

    def no_gpus() -> str:
        dej = _json_object(state["de"], "device_evidence")
        if dej.get("format") != DEVICE_FORMAT:
            raise ValueError("unknown device_evidence format")
        items = dej.get("items")
        if not isinstance(items, list):
            raise ValueError("device_evidence items is not a list")
        if items:
            raise ValueError(f"{len(items)} device evidence item(s) present, but {spec.model} is a CPU-only "
                             "enclave that must attest no GPU")
        if "registry" in state:
            want = state["registry"].config.get("gpus", 0)
        else:
            want = (state["code"].get("vm_shape") or {}).get("gpus")
        if not isinstance(want, int) or isinstance(want, bool) or want != 0:
            raise ValueError(f"the signed release expects {want!r} GPUs, but {spec.model} must be CPU-only (0)")
        state["gpus"] = 0
        return "no GPU evidence and the signed release's vm_shape has gpus: 0 (CPU-only enclave); NRAS not used"

    # --- the config-registry layout (configlayout.py) ---------------------------------------------------------------

    def collateral_set() -> str:
        state["col"] = configlayout.collateral_set(doc)
        n = sum(1 for k in state["col"] if k.startswith("container:"))
        return f"exactly the expected collateral ({len(state['col'])} entries, {n} container(s)), no unknown fields"

    def registry_config() -> str:
        root = svc.trusted_root()
        state["root"] = root
        cfg = configlayout.verify_config(state["col"]["tinfoil-config"], root, svc.now())
        if cfg.identity != spec.config_identity:
            raise ValueError(f"the enclave's config is endorsed for {cfg.identity}, not {spec.config_identity}")
        state.update(registry=cfg, tag=cfg.revision)
        key = config_floor_key(cfg.identity)
        state["config_before"] = releasefloor.floor(key)
        state.setdefault("rekor", []).append(f"config #{cfg.rekor_index}")
        # a lower revision than one already used here is never used, and the floor never drops. As for an older
        # release that is still listed (2026-11-20), only this host is refused: every remaining check still runs,
        # and another host may serve if it passes all of them. With every host below it, nothing is used
        try:
            releasefloor.check(key, cfg.revision)
        except releasefloor.BelowFloor as e:
            raise SkippableRefusal(str(e), f"runs {cfg.identity} {cfg.revision}, older than {e.have}, which shh has "
                                           "already seen in use here") from None
        return (f"{cfg.identity} {cfg.revision}, scope public, signed by a registry certificate issued by Tinfoil's "
                f"pinned root (SHA-256 {configlayout.REGISTRY_ROOT_SHA256[:16]}…), Rekor v2 #{cfg.rekor_index}, "
                f"timestamped {cfg.signed_at:%Y-%m-%d %H:%M} UTC; config {cfg.digest[:16]}…")

    def registry_policy() -> str:
        cfg = state["registry"]
        try:
            detail = configpolicy.check_registry_config(cfg.config, identity=cfg.identity, revision=cfg.revision,
                                                        profile=spec.config_profile)
        except ValueError as e:
            state["config_refused"] = True
            raise SkippableRefusal(str(e), f"runs {cfg.identity} {cfg.revision}, whose configuration doesn't pass "
                                           f"shh's config policy ({_policy_detail(str(e))})") from None
        return f"config {cfg.digest[:16]}… (attested by the hardware itself): {detail}"

    def runtime() -> str:
        cfg = state["registry"]
        rt = configlayout.verify_runtime(state["col"]["runtime"], tag=cfg.runtime_tag, digest=cfg.runtime_digest,
                                         dsse=svc.dsse)
        state["runtime"] = rt
        idx = _bundle_index(state["col"]["runtime"].get("sigstore_bundle"))
        if idx is not None:
            state.setdefault("rekor", []).append(f"runtime #{idx}")
        trigger = configlayout.BUILD_TRIGGERS[(configlayout.RUNTIME_REPO, configlayout.RUNTIME_WORKFLOW)]
        return (f"{configlayout.RUNTIME_REPO}@{rt.tag} manifest {rt.digest[:16]}…, signed by GitHub Actions "
                f"({configlayout.RUNTIME_WORKFLOW} at refs/tags/{configlayout.canonical_tag(rt.tag)}, github-hosted "
                f"runner, triggered by {trigger}, "
                f"repo ID {configlayout.CVMIMAGE_REPO_ID}, commit {rt.commit[:12]}), "
                "Rekor-logged")

    def containers() -> str:
        entries = {k: v for k, v in state["col"].items() if k.startswith("container:")}
        cs = configlayout.verify_containers(state["registry"].config, entries, dsse=svc.dsse)
        state["containers"] = cs
        for c in cs:
            if c.rekor_index is not None:
                state.setdefault("rekor", []).append(f"container {c.label} #{c.rekor_index}")
        trig = configlayout.BUILD_TRIGGERS
        return "; ".join(f"{c.label} ({c.workflow}, triggered by {trig[(c.repo, c.workflow)]}, "
                         f"repo ID {c.repo_id}, commit {c.commit[:12]}) built "
                         f"{c.image.rsplit('@', 1)[1][:23]}…" for c in cs)

    def registry_platform() -> str:
        pl = configlayout.verify_platform(state["col"]["platform"], dsse=svc.dsse)
        if releasefloor.version(pl.tag) < releasefloor.version(PLATFORM_MIN_TAG):
            raise ValueError(f"platform endorsements {pl.tag} are older than {PLATFORM_MIN_TAG}, the oldest this "
                             "version of shh-code accepts")
        _floors(PLATFORM_REPO, pl.tag)
        state.update(platform=pl.predicate, platform_tag=pl.tag, platform_digest=pl.digest)
        idx = _bundle_index(state["col"]["platform"].get("sigstore_bundle"))
        if idx is not None:
            state.setdefault("rekor", []).append(f"platform #{idx}")
        return (f"{PLATFORM_REPO}@{pl.tag} (format v2) signed by GitHub Actions ({configlayout.PLATFORM_WORKFLOW}, "
                f"github-hosted runner, started by hand (workflow_dispatch) at the tag, repo ID "
                f"{configlayout.CVMIMAGE_REPO_ID}), Rekor-logged")

    def freshness() -> str:
        cfg, rt, now = state["registry"], state["runtime"], svc.now()
        rf = configlayout.verify_freshness(state["col"]["runtime-freshness"], state["root"], now, kind="runtime",
                                           tag=configlayout.canonical_tag(rt.tag),
                                           name=f"tinfoil-inference-{rt.tag}-manifest.json", digest=rt.digest)
        pf = configlayout.verify_freshness(state["col"]["platform-freshness"], state["root"], now, kind="platform",
                                           tag=state["platform_tag"], name="platform-endorsements.json",
                                           digest=state["platform_digest"])
        state.setdefault("rekor", []).extend([f"runtime approval #{rf.rekor_index}",
                                              f"platform approval #{pf.rekor_index}"])
        ages = [("config", cfg.approved_at), ("runtime", rf.approved_at), ("platform", pf.approved_at)]
        state["freshness"] = [f"{what} approved {configlayout.age_text(now - t.timestamp())} ago"
                              for what, t in ages]
        return ("registry approvals, each with a Sigstore RFC 3161 timestamp, all within 7 days: "
                + ", ".join(state["freshness"]))

    def registry_measurement() -> str:
        rt: configlayout.Runtime = state["runtime"]
        kind, value = state["measurement"]
        if kind == "snp":
            if value != rt.snp_measurement:
                raise ValueError("SEV-SNP launch measurement differs from the signed runtime manifest")
            state["measurement_hex"] = value
            return f"launch measurement {value[:16]}… equals the signed runtime manifest's snp_launch"
        quote: tdx.TdxQuote = value
        if quote.mrtd.hex() != rt.mrtd:
            raise ValueError("MRTD differs from the signed runtime manifest")
        if tuple(r.hex() for r in quote.rtmrs) != rt.rtmrs:
            raise ValueError("RTMR0-3 differ from the signed runtime manifest (all zero)")
        ppid = dcap.pck_ppid(quote.raw)  # from the PCK certificate DCAP has just verified
        plat = state["platform"]
        machine = plat["machines"].get(ppid)
        pol = plat["policies"].get(machine) if machine else None
        t = pol.get("tdx") if isinstance(pol, dict) and pol.get("platform") == "tdx" else None
        if not isinstance(t, dict):
            raise ValueError("this TDX machine (its PPID) is not listed with a TDX policy in Tinfoil's platform "
                             "endorsements")
        body = quote.raw[48:48 + 584]
        why = (_tdx_floor_problem(t) or _tdx_policy_problem(quote.raw[12:28], body, t)
               or _tdx_collateral_problem(state["dcap"], t))
        if why is not None:
            raise ValueError(f"TDX platform policy {machine} does not accept this quote ({why})")
        state["measurement_hex"] = f"mrtd={quote.mrtd.hex()}"
        return f"MRTD equals the signed runtime manifest, RTMR0-3 zero, machine policy {machine}"

    step("document format and nonce", fmt)
    registry_layout = doc.get("collateral_format") == configlayout.V3_COLLATERALS
    if unsupported_layout(doc):
        # nothing else in the document is looked at: the host is skipped, never used
        detail = (f"collateral_format {configlayout.shown(doc.get('collateral_format'))}, {LAYOUT_UNSUPPORTED}")
        checks.append(Check("collateral layout", False, detail))
        raise UnsupportedLayout(f"{host} uses {LAYOUT_UNSUPPORTED} (an unknown collateral format)", checks, host)
    step("REPORT_DATA binding", binding)
    step("attested keys", keys)
    if registry_layout:
        step("collateral set", collateral_set)
        step("config endorsement (Tinfoil registry)", registry_config)
        step("enclave config policy", registry_policy)
        step("runtime provenance (Sigstore)", runtime)
        step("container provenance (Sigstore)", containers)
        step("platform endorsements (Sigstore)", registry_platform)
        step("freshness approvals", freshness)
        step("CPU attestation", cpu)
        step("measurements", registry_measurement)
    else:
        step("code provenance (Sigstore)", code)
        step("enclave config policy", config)
        step("latest release", below_local_floor(spec.repo, latest))
        step("platform endorsements (Sigstore)", below_local_floor(PLATFORM_REPO, platform))
        step("CPU attestation", cpu)
        step("measurements", measurement)
    if spec.cpu_only:
        step(NO_GPU_CHECK, no_gpus)
    else:
        step("NVIDIA GPU attestation (NRAS)", gpus)
        if "gpu_evidence" in state:
            step(GPU_MODE_CHECK, gpu_mode)
    if refused:
        if pending:
            # a withdrawn release on top: that is not a config or GPU refusal alone, so it stays a hard stop, and
            # nobody is asked about a host that would be refused anyway
            checks.append(Check("withdrawn release", False, pending[0].text))
            raise AttestationFailed(f"{refused[0]} Also: {pending[0].text}", checks)
        raise HostNotAccepted(f"attestation of {host} failed: {refused[0]}", checks, host, state["tag"],
                              refused[0].reason)
    # a model release line this install has not accepted: the user's call, asked only now that everything else
    # has passed. A no, or no one to ask, refuses this host, and the caller may try one on an accepted line
    accepted_line = ""
    if "new_line" in state:
        nl = NewLine(spec.model, spec.repo, state["new_line"], state["tag"], state["gpus"])
        if svc.new_line is None or not svc.new_line(nl):
            checks.append(Check("new release line", False, nl.text))
            if pending:
                # a withdrawn release as well: as for a config or GPU refusal above, that stays a hard stop
                # rather than a skip to the next host
                checks.append(Check("withdrawn release", False, pending[0].text))
                raise AttestationFailed(f"attestation of {host} failed: {nl.text} Also: {pending[0].text}", checks)
            raise NewLineRefused(f"attestation of {host} failed: {nl.text}", checks, host, state["tag"],
                                 f"runs {state['tag']}, on {_line_label(nl.line)}, {NEW_LINE_UNACCEPTED}", nl)
        checks.append(Check("new release line", True, f"{_line_label(nl.line)} ({nl.tag}, {nl.gpus} GPUs) accepted "
                                                      "at the user's answer; asked once per install"))
        accepted_line = _line_label(nl.line)
    # a withdrawn release is the user's call, asked only now that everything else has passed; no answer
    # (no terminal, nobody to ask) or "no" refuses it
    accepted = []
    for w in pending:
        if svc.withdrawn is None or not svc.withdrawn(w):
            checks.append(Check("withdrawn release", False, w.text))
            raise WithdrawnRefused(w.text, checks)
        what = "is marked as a prerelease" if w.prerelease else "was withdrawn by the provider"
        note = f"{w.component}: {w.tag} {what}; continued at the user's answer"
        checks.append(Check("withdrawn release", True, note, warn=True))
        accepted.append(w.short)
    # only a fully verified release raises the rollback floors, to the releases this enclave was seen running.
    # A release accepted only because the user said yes to the withdrawn question raises nothing: the provider's
    # way out of a pulled release is rolling the enclave back to the listed one before it, and a floor raised to
    # the pulled release would refuse that rollback. A floor that cannot be recorded (an odd tag, a file that
    # cannot be written) fails the attestation with a clear message rather than an exception
    on_answer = {w.repo for w in pending}
    # the platform first: the model's record is also what remembers a newly accepted line, which must not
    # stay persisted when the attestation then fails on the platform's
    floor_records = tuple((repo, tag) for repo, tag in ((PLATFORM_REPO, state["platform_tag"]),
                                                       (spec.repo, state["tag"])) if repo not in on_answer)
    extra: dict[str, Any] = {}
    if registry_layout:
        # the config identity's revision is a floor that only rises (accepted with no question: the registry key
        # is trusted as Tinfoil's GitHub is); a revision new to this install is noted once, when the host is used
        cfg = state["registry"]
        key = config_floor_key(cfg.identity)
        floor_records = ((PLATFORM_REPO, state["platform_tag"]), (key, cfg.revision))
        before = state.get("config_before")
        rk = f"Rekor #{cfg.rekor_index}"
        note = ("" if before == cfg.revision else
                f"{spec.model} config {cfg.identity} now at {cfg.revision} (was {before}); {rk}" if before else
                f"{spec.model} config {cfg.identity} at {cfg.revision}, new to this install; {rk}")
        extra = dict(config_scope=cfg.scope, rekor=tuple(state.get("rekor", ())),
                     runtime=f"{configlayout.RUNTIME_REPO}@{state['runtime'].tag}",
                     containers=tuple(c.label for c in state["containers"]),
                     freshness=tuple(state.get("freshness", ())), config_note=note)
    if svc.record_floors:
        try:
            _record(floor_records)
        except (releasefloor.RollbackError, OSError) as e:
            checks.append(Check("release floor", False, str(e)))
            raise AttestationFailed(f"attestation of {host} could not record the release floor: {e}",
                                    checks) from None
    cpu_detail = next(c.detail for c in checks if c.name == "CPU attestation")
    for st in svc.stale_used:  # expired collateral the user allowed for this session: passed, but flagged
        checks.append(Check("expired revocation data", True, st.short, warn=True))
    return Verified(host, state["registry"].identity if registry_layout else spec.repo, state["tag"],
                    state["platform_name"], cpu_detail, state["gpus"],
                    state["tls"], state["hpke"], checks, tuple(grace), tuple(state.get("sources", ())),
                    measurement=state.get("measurement_hex", ""), cpu=state.get("cpu_name", ""),
                    gpu_model=state.get("gpu_model", ""), gpu_mode=state.get("gpu_mode", ""),
                    withdrawn=tuple(accepted), older=tuple(older), stale=tuple(st.short for st in svc.stale_used),
                    platform_tag=state["platform_tag"], new_line=accepted_line, floor_records=floor_records,
                    hpke_pq_fingerprint=state["hpke_pq_fp"],
                    **extra)


CONFIG_FLOOR_PREFIX = "tinfoil-config:"  # release_floors.json key of a config identity's revision floor


def config_floor_key(identity: str) -> str:
    return CONFIG_FLOOR_PREFIX + identity


def _bundle_index(bundle: object) -> int | None:
    """The Rekor log index of a Sigstore bundle's (single) entry, for the record; None when unreadable."""
    try:
        return int(bundle["verificationMaterial"]["tlogEntries"][0]["logIndex"])  # type: ignore[index]
    except (TypeError, KeyError, IndexError, ValueError):
        return None


def _record(pairs: tuple[tuple[str, str], ...]) -> None:
    for repo, tag in pairs:
        releasefloor.record(repo, tag)


def record_floors(v: Verified) -> None:
    """Raise the release floors to the releases of `v`, the host chosen after an attestation that ran with
    Services.record_floors False. Raises AttestationFailed when a floor cannot be recorded."""
    try:
        _record(v.floor_records)
    except (releasefloor.RollbackError, OSError) as e:
        raise AttestationFailed(f"attestation of {v.host} could not record the release floor: {e}",
                                list(v.checks)) from None


def _network_failure(e: BaseException) -> bool:
    """Whether a failed check failed for want of an answer (a timeout or a broken connection somewhere in the
    exception's chain, or a service error whose `network` flag says every failure behind it was no answer or
    an unavailable one, such as GitHub and its proxy both unreachable or a 500 after the retries) rather than on
    what it found. An error with a `network` attribute is taken at its word, whatever its chain holds; otherwise the
    chain is followed through __cause__, and through __context__ only where it was not suppressed (`from
    None`). A TLS certificate that does not verify is never counted: that may be someone in the way."""
    if netretry.certificate_failure(e):
        return False
    if hasattr(e, "network"):  # the service error has said what it was; its chain is not asked again
        return getattr(e, "network", None) is True
    seen: set[int] = set()
    cur: BaseException | None = e
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, httpx.TransportError):
            return not netretry.certificate_failure(e)
        # `raise ... from None` hides the context on purpose: what was raised says all there is to say
        cur = cur.__cause__ or (None if cur.__suppress_context__ else cur.__context__)
    return False


def _line_name(release_line: str) -> str:
    return f"+{release_line}" if release_line else "vX.Y.Z (no build suffix)"


def _line_label(release_line: str) -> str:
    return f"+{release_line}" if release_line else "vX.Y.Z"


def _policy_detail(message: str) -> str:
    """The specific part of a config policy refusal ("sets the environment variable X to ..."), for a host note."""
    inner = message.rsplit(" config ", 1)[-1].rstrip(")")
    return inner.replace("; shh-code refuses it", "")[:160]


def _older(tag: str, than: str) -> bool:
    """tag is an older release than `than` of the same release line (False across lines or for odd tags)."""
    try:
        return releasefloor.same_line(tag, than) and releasefloor.version(tag) < releasefloor.version(than)
    except releasefloor.RollbackError:
        return False


def _floors(repo: str, tag: str, *, tofu: bool = False,
            below: dict[str, releasefloor.BelowFloor] | None = None) -> None:
    """Refuse `tag` below the built-in floor of its line (the release live enclaves ran when this version of
    shh-code was made) or below the highest release of its line already seen in use here (releasefloor). The
    platform and the websearch enclave must have a built-in floor: a missing one is a packaging mistake, and it
    fails closed. A model line without one (`tofu`: a line that appeared after this version was made) starts at
    the release first accepted here, with the user's yes to the new-line question, and its local floor holds
    from then on. With `below`, a release under the local floor only (BelowFloor) is put there by repo instead
    of raised, for the caller to judge once it knows whether the release is still listed."""
    built_in = builtin_floors.floor(repo, releasefloor.line(tag))
    if built_in is None and tofu:
        _local(repo, tag, below)
        return
    if built_in is None:
        raise ValueError(f"this version of shh-code has no built-in release floor for {repo} "
                         f"(release line {_line_name(releasefloor.line(tag))}), so it cannot tell whether {tag} is "
                         "too old; rejected. This is a packaging mistake: update or reinstall shh-code")
    if _older(tag, built_in):
        raise ValueError(f"this enclave runs {tag}, older than {built_in}, the oldest release of {repo} this version "
                         "of shh-code accepts; rejected")
    _local(repo, tag, below)


def _local(repo: str, tag: str, below: dict[str, releasefloor.BelowFloor] | None) -> None:
    try:
        releasefloor.check(repo, tag)
    except releasefloor.BelowFloor as e:
        if below is None:
            raise
        below[repo] = e


def _listed(tag: str, digest: str, latest: provenance.Release, chain: list[provenance.Release], component: str,
            pending: list[Withdrawn], *, repo: str = "", asset: str | None = None) -> str:
    """The check detail for an enclave on `tag` while `latest` is the newest listed release of its line, or raise
    ValueError. `chain` is every stable release of the line, highest first (chain[0] must be `latest`). A release
    still in the list is accepted (its digest must be the enclave's; with `asset`, the platform endorsements, the
    list must record that asset's sha256). One that is not is withdrawn, or flagged as a prerelease when the list
    still shows it that way (chain[0].prereleases): it is added to `pending`, for the user to decide once every
    other check has passed."""
    if not chain or chain[0].tag != latest.tag:
        top = chain[0].tag if chain else "nothing"
        raise ValueError(f"the release list disagrees about the latest release ({top[:60]}, not {latest.tag})")
    if {r.source for r in chain} != {latest.source}:
        other = ", ".join(sorted({r.source for r in chain} - {latest.source}))
        raise ValueError(f"the latest release and the release list came from different sources ({latest.source}, "
                         f"{other})")
    entry = next((r for r in chain if r.tag == tag), None)
    if entry is None:
        flagged = tag in chain[0].prereleases
        pending.append(Withdrawn(component, tag, latest.tag if _older(tag, latest.tag) else None, repo=repo,
                                 prerelease=flagged))
        newer = f"; the newest listed is {latest.tag}" if _older(tag, latest.tag) else ""
        if flagged:
            return f"{tag} isn't in the provider's list of stable releases (marked as a prerelease){newer}"
        return f"{tag} is not in the release list (withdrawn by the provider){newer}"
    if asset is not None and entry.digest is None:
        raise ValueError(f"release {tag} records no sha256 for {asset}")
    if entry.digest is not None and entry.digest != digest:
        raise ValueError(f"release {tag} names a different digest than the enclave")
    return f"{tag} is an older release, still listed; the latest is {latest.tag}"


def _source(rel: provenance.Release) -> str:
    if rel.via_proxy:
        return f"{rel.source}, Tinfoil's proxy, because api.github.com was unavailable"
    return rel.source


# TD quote body fields that must be zero. Tinfoil's reference verifier (tinfoil-go, verifier/internal/
# quote/tdx/expectations.go) pins MRCONFIGID, MROWNER and MROWNERCONFIG to zero because Tinfoil never
# sets them. MRSIGNERSEAM and SEAM_ATTRIBUTES are zero for Intel's own TDX module; the reference does
# not check them, we additionally require it.
TDX_ZERO_FIELDS = {"MRSIGNERSEAM": (64, 112), "SEAM_ATTRIBUTES": (112, 120), "MRCONFIGID": (184, 232),
                   "MROWNER": (232, 280), "MROWNERCONFIG": (280, 328)}


def _snp_floor_problem(policy: dict, product: str) -> str | None:
    """Why an SEV-SNP platform policy is weaker than shh-code's own floors, or None."""
    floors = SNP_TCB_FLOORS.get(product)
    if floors is None:
        return f"is for AMD {product}, for which shh-code has no TCB floor"
    if policy.get("permit_provisional_firmware", False) is not False:
        return "permits provisional (uncommitted) firmware"
    names = {v: k for k, v in sevsnp.POLICY_TCB_KEYS.items()}
    for tcb_key in ("minimum_tcb", "minimum_launch_tcb"):
        given = policy.get(tcb_key)
        if not isinstance(given, dict):
            return f"has no {tcb_key}"
        for component, floor in floors.items():
            raw: Any = given.get(names[component])  # JSON: int() decides
            try:
                value = int(raw)
            except (TypeError, ValueError):
                return f"has no {tcb_key} for the {component}"
            if value < floor:
                return f"lowers the {tcb_key} {component} SPL to {value} (shh-code requires at least {floor})"
    api, build = SNP_FIRMWARE_FLOORS[product]
    try:
        want_api = tuple(int(x) for x in str(policy.get("minimum_api_version", "")).split("."))
        want_build = int(policy.get("minimum_build", 0))
    except ValueError:
        return "has no usable minimum firmware version"
    if want_api < api or want_build < build:
        return (f"lowers the minimum firmware to {'.'.join(map(str, want_api))} build {want_build} (shh-code "
                f"requires at least {api[0]}.{api[1]} build {build})")
    return None


def _tdx_floor_problem(t: dict) -> str | None:
    """Why a TDX platform policy is weaker than shh-code's own floors, or None."""
    try:
        floor = bytes.fromhex(str(t.get("minimum_tee_tcb_svn", "")))
    except ValueError:
        return "bad minimum_tee_tcb_svn"
    if len(floor) != 16 or any(f < g for f, g in zip(floor, TDX_TEE_TCB_SVN_FLOOR, strict=True)):
        return f"policy lowers the TEE TCB SVN floor below {TDX_TEE_TCB_SVN_FLOOR.hex()}"
    ev = t.get("minimum_tcb_evaluation_data_number", 0)
    if not isinstance(ev, int) or isinstance(ev, bool) or ev < TDX_TCB_EVALUATION_FLOOR:
        return f"policy lowers the TCB evaluation data number below {TDX_TCB_EVALUATION_FLOOR}"
    return None


def _tdx_collateral_problem(res: dcap.DcapResult, t: dict) -> str | None:
    """Why the Intel collateral the quote was checked against is older than this policy (or shh-code's own
    floor) accepts, or None. Superseded collateral can still be inside its validity window; its
    tcbEvaluationDataNumber is what tells it apart."""
    policy = t.get("minimum_tcb_evaluation_data_number")
    want = max(TDX_COLLATERAL_EVALUATION_FLOOR,
               policy if isinstance(policy, int) and not isinstance(policy, bool) else 0)
    got = res.tcb_evaluation_data_number
    if not isinstance(got, int) or isinstance(got, bool) or got < want:
        return f"Intel's collateral has TCB evaluation data number {got}, below the minimum {want}"
    return None


def _tdx_policy_problem(qe_vendor: bytes, body: bytes, t: dict) -> str | None:
    if qe_vendor.hex() != str(t.get("qe_vendor_id", "")).lower():
        return "QE vendor differs"
    if body[16:64].hex() != str(t.get("mr_seam", "")).lower():
        return "MR_SEAM (TDX module) differs"
    if body[120:128].hex() != str(t.get("td_attributes", "")).lower():
        return "TD attributes differ"
    if body[128:136].hex() != str(t.get("xfam", "")).lower():
        return "XFAM differs"
    try:
        floor = bytes.fromhex(str(t.get("minimum_tee_tcb_svn", "")))
    except ValueError:
        return "bad minimum_tee_tcb_svn"
    if len(floor) != 16 or any(h < f for h, f in zip(body[0:16], floor, strict=True)):
        return "TEE TCB SVN below the minimum"
    return None

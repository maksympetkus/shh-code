"""Tinfoil's config-registry collateral layout (collateral_format attestation-collaterals/v3), verified offline.

Since 2026-12-02 Tinfoil's enclaves are moving, host by host, to a layout in which a model's deployment is no longer
a GitHub release of a per-model repository. Instead:

  - tinfoil-config: the enclave's config (JSON), endorsed for one identity and revision (/org/project/revision)
    by a short-lived certificate that Tinfoil's config registry root key issued. The DSSE statement is logged
    in Rekor v2 and timestamped by Sigstore's TSA, and it carries a second RFC 3161 token: the registry's
    freshness approval. The config's SHA-256 is what the hardware attests: SEV-SNP HOST_DATA, or TDX
    MRCONFIGID (hash || 16 zero bytes).
  - runtime: the IGVM runtime manifest of tinfoilsh/cvmimage (launch measurements), with the SLSA provenance
    GitHub Actions signed through Sigstore for cvmimage's release.yml. The config pins it in cvm-version.
  - runtime-freshness / platform-freshness: approvals signed with the same registry root key, logged in Rekor v2,
    each carrying an RFC 3161 token; at most seven days old.
  - platform: tinfoilsh/cvmimage's platform-endorsements/v2 (machines and policies), Sigstore-signed by
    platform-release.yml.
  - container:sha256:<digest>: the SLSA provenance of each container image the config runs.

Everything is verified here against things this file pins, plus Sigstore's TUF trusted root (Fulcio, the Rekor
logs, the TSA), which shh-code already fetches from tuf-repo-cdn.sigstore.dev. No request is made to Rekor, the
TSA, GitHub or Tinfoil: inclusion proofs, checkpoints and timestamps travel in the bundles. The registry root
key is a constant below, compared with the issuer certificate the enclave sends, and never learnt from it.

shh-code is stricter than Tinfoil's own verifier (tinfoil-go v0.17.0, verify/internal/endorsement and
verify/internal/quote, read at e8992cf): it accepts only the public scope, exactly one Rekor entry per bundle,
tag refs only, a provenance block on every container (Tinfoil skips containers without one), container
repositories pinned by repository ID under Tinfoil's GitHub organisation ID, an exact collateral set with no
unknown or duplicate entries or fields, and every bundle's own fields exactly as Tinfoil writes them. See
docs/design/v3-config-layout.md.
"""
from __future__ import annotations

import base64
import binascii
import datetime as _dt
import hashlib
import importlib.metadata
import json
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID

from . import provenance

V3_COLLATERALS = "https://tinfoil.sh/predicate/attestation-collaterals/v3"
# what tinfoil-go reads as the old ("code") layout: no collateral_format at all, or v2 named explicitly
LEGACY_COLLATERALS = (None, "", "https://tinfoil.sh/predicate/attestation-collaterals/v2")

CONFIG_FORMAT = "https://tinfoil.sh/collateral/config-endorsement/v2"
RUNTIME_FORMAT = "https://tinfoil.sh/collateral/igvm-runtime/v1"
FRESHNESS_FORMAT = "https://tinfoil.sh/collateral/artifact-freshness/v1"
PLATFORM_FORMAT = "https://tinfoil.sh/collateral/sigstore-platform/v1"
CONTAINER_FORMAT = "https://tinfoil.sh/collateral/container-provenance/v1"
VCEK_FORMAT = "https://tinfoil.sh/collateral/amd-vcek/v1"
CRL_FORMAT = "https://tinfoil.sh/collateral/amd-crl/v1"
INTEL_PCS_FORMAT = "https://tinfoil.sh/collateral/intel-pcs/v1"
SNP_EVIDENCE = "https://tinfoil.sh/format/sev-snp-report/v1"
TDX_EVIDENCE = "https://tinfoil.sh/format/tdx-quote/v1"

CONFIG_PREDICATE = "https://tinfoil.sh/predicate/config-endorsement/v2"
FRESHNESS_PREDICATE = "https://tinfoil.sh/predicate/artifact-freshness/v1"
PLATFORM_PREDICATE_V2 = "https://tinfoil.sh/predicate/platform-endorsements/v2"
SLSA_V1 = "https://slsa.dev/provenance/v1"
STATEMENT_V1 = "https://in-toto.io/Statement/v1"
IN_TOTO = "application/vnd.in-toto+json"
BUNDLE_V03 = "application/vnd.dev.sigstore.bundle.v0.3+json"

# Tinfoil's registry root (tinfoil-go verify/internal/endorsement/signing_keys.go, publicSigningKeyPEM). It
# issues the registry's signing certificates and signs the runtime and platform freshness approvals.
REGISTRY_ROOT_PEM = b"""-----BEGIN PUBLIC KEY-----
MFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAEcadRPBdmNf1LPWYcY9AZ2Crrqxsy
nqzLE7k3kahjPxIM42bgZbze0GnT/EmGqe1w6So5AhmXci8By8Azt8gAhw==
-----END PUBLIC KEY-----
"""
# SHA-256 of its DER SubjectPublicKeyInfo; base64 of these bytes is the bundles' key hint
REGISTRY_ROOT_SHA256 = "278fddc22c6778ebd43c4122cc5dd619c4622cea50bf393929df1384008b2bad"
PUBLIC_SCOPE = "https://registry.tinfoil.sh/scopes/public"  # the only registry scope accepted
CONFIG_ORG = "tinfoil-inference"  # a model's config identity is /tinfoil-inference/<model>

RUNTIME_REPO = "tinfoilsh/cvmimage"
RUNTIME_WORKFLOW = "release.yml"
PLATFORM_WORKFLOW = "platform-release.yml"
CVMIMAGE_REPO_ID = "902195777"
TINFOIL_OWNER_ID = "168487856"  # GitHub organisation ID of tinfoilsh
# the only repositories whose container images a config may run: repository -> (GitHub repository ID, the one
# workflow that may build them), both from the Fulcio-signed certificate of v0.1.9's build (2026-12-02). Anything
# else is refused until reviewed here
CONTAINER_REPO_IDS = {"tinfoilsh/inference": ("1478504472", "containers.yml")}
GITHUB_HOSTED = "github-hosted"
# The event that started each accepted workflow (Fulcio's build-trigger extension), exactly as Tinfoil's real
# builds carry it (read from the live certificates on 2026-12-02); any other trigger is refused. cvmimage's
# platform-release.yml is the one workflow started by hand (workflow_dispatch) rather than by a tag push. It is
# accepted only there: the certificate still pins the workflow file and the source to the platform-vX.Y.Z tag,
# but a manual run may take inputs no certificate records (see docs/design/v3-config-layout.md)
BUILD_TRIGGERS = {
    (RUNTIME_REPO, RUNTIME_WORKFLOW): "push",
    (RUNTIME_REPO, PLATFORM_WORKFLOW): "workflow_dispatch",
    ("tinfoilsh/inference", "containers.yml"): "push",
}

# The Sigstore stack this file was checked against, exactly: rekor_v2 and tsa_time use sigstore internals
# (TransparencyLogEntry._verify, TrustedRoot._inner.tlogs, sigstore._internal.trust) and import rfc3161_client and
# sigstore_models directly. pyproject.toml pins the same versions; an install that ignores lock files may still
# bring others, so they are checked again when the code runs (as dcap.py does for dcap-qvl)
SIGSTORE_STACK = {"sigstore": "4.5.0", "sigstore-models": "0.0.6", "rfc3161-client": "1.0.9"}

MAX_AGE = 7 * 24 * 3600  # seconds; Tinfoil's MaxFreshnessAge, the same here
FUTURE_SKEW = 5 * 60
INNER_AFTER_SIGNATURE = 60  # a config's approval may be at most this much later than its signature
LEAF_MAX_LIFETIME = 10 * 60
TSA_POLICY = "1.3.6.1.4.1.57264.2"
MAX_CONFIG = 1 << 20
MAX_STATEMENT = 128 << 10

# Fulcio certificate extensions (1.3.6.1.4.1.57264.1.x)
OID_BUILD_SIGNER_URI = "1.3.6.1.4.1.57264.1.9"
OID_RUNNER_ENV = "1.3.6.1.4.1.57264.1.11"
OID_SOURCE_REPO_URI = "1.3.6.1.4.1.57264.1.12"
OID_SOURCE_DIGEST = "1.3.6.1.4.1.57264.1.13"
OID_SOURCE_REF = "1.3.6.1.4.1.57264.1.14"
OID_BUILD_TRIGGER = "1.3.6.1.4.1.57264.1.20"

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_HEX96 = re.compile(r"^[0-9a-f]{96}$")
_COMMIT = re.compile(r"^[0-9a-f]{40}$")
_SLUG = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_REVISION = re.compile(r"^v(0|[1-9][0-9]{0,8})\.(0|[1-9][0-9]{0,8})\.(0|[1-9][0-9]{0,8})$")
_CVM = re.compile(r"^((0|[1-9][0-9]{0,3})\.(0|[1-9][0-9]{0,3})\.(0|[1-9][0-9]{0,3})(\+[0-9a-z-]{1,40})?)"
                  r"@sha256:([0-9a-f]{64})$")
_PLATFORM_TAG = re.compile(r"^platform-v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")
_CONTAINER_REPO = re.compile(r"^tinfoilsh/[A-Za-z0-9_.-]{1,100}$")
_WORKFLOW = re.compile(r"^[A-Za-z0-9_.-]{1,100}\.ya?ml$")
_TAG_REF = re.compile(r"^refs/tags/([A-Za-z0-9_.+-]{1,100})$")
_IMAGE = re.compile(r"^[a-z0-9.-]+/[a-z0-9._/-]+@sha256:([0-9a-f]{64})$")


class LayoutError(ValueError):
    """Anything in a new-layout document that does not verify: always a hard stop for the host."""


def shown(value: object, limit: int = 80) -> str:
    """Text from the enclave, not yet covered by a checked signature, for an error message: capped, then
    ASCII-escaped and quoted, so nothing it holds reaches the terminal or the model as it is."""
    return ascii(str(value)[:limit])


def require_sigstore_stack() -> None:
    """Refuse to verify anything with a sigstore, sigstore-models or rfc3161-client other than SIGSTORE_STACK."""
    for dist, want in SIGSTORE_STACK.items():
        try:
            found: str | None = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            found = None
        if found != want:
            raise LayoutError(f"{dist} {shown(found, 30) if found else '(not installed)'} is installed, but this "
                              f"shh-code was checked against {dist} {want} exactly; reinstall shh-code to get it")


def _b64(value: object, what: str) -> bytes:
    if not isinstance(value, str):
        raise LayoutError(f"{what} is not base64 text")
    try:
        return base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        raise LayoutError(f"{what} is not valid base64") from None


def _obj(value: object, what: str, keys: set[str], optional: set[str] = frozenset()) -> dict:  # type: ignore[assignment]
    """A JSON object with exactly `keys`, plus any of `optional`, and nothing else."""
    if not isinstance(value, dict):
        raise LayoutError(f"{what} is not a JSON object")
    have = set(value)
    if not keys <= have or have - keys - optional:
        extra, missing = sorted(have - keys - optional), sorted(keys - have)
        shown_extra = ", ".join(ascii(str(k)[:40]) for k in extra[:5])
        raise LayoutError(f"{what} has unexpected fields {shown_extra}" if extra else f"{what} lacks {missing[:5]}")
    return value


def _str(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise LayoutError(f"{what} is not a string")
    return value


def strict_json(data: bytes, what: str) -> Any:
    """JSON with no duplicate keys, no NaN or Infinity, and a bounded depth."""
    from .. import jsondepth

    def pairs(items: list) -> dict:
        out: dict = {}
        for k, v in items:
            if k in out:
                raise LayoutError(f"{what} repeats the key {shown(k, 40)}")
            out[k] = v
        return out

    def constant(name: str) -> None:
        raise LayoutError(f"{what} holds {name}")

    try:
        text = data.decode("utf-8")
        jsondepth.check_depth(text)
        return json.loads(text, object_pairs_hook=pairs, parse_constant=constant)
    except LayoutError:
        raise
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise LayoutError(f"{what} is not valid JSON") from None


def jcs(obj: Any) -> bytes:
    """RFC 8785 canonical JSON for the statements Tinfoil timestamps (strings, objects, arrays and integers only;
    a float, which JCS would print differently from Python, is refused)."""
    def check(o: Any) -> None:
        if isinstance(o, float):
            raise LayoutError("a timestamped statement holds a floating-point number")
        if isinstance(o, dict):
            for v in o.values():
                check(v)
        elif isinstance(o, list):
            for v in o:
                check(v)
    check(obj)
    # JCS sorts keys by UTF-16 code units; Python sorts by code points. They differ only above U+FFFF, so
    # such keys are refused rather than risk a different order
    def keys(o: Any) -> None:
        if isinstance(o, dict):
            for k, v in o.items():
                if any(ord(ch) > 0xFFFF for ch in k):
                    raise LayoutError("a timestamped statement has a key outside the Basic Multilingual Plane")
                keys(v)
        elif isinstance(o, list):
            for v in o:
                keys(v)
    keys(obj)
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def pae(payload_type: str, payload: bytes) -> bytes:
    t = payload_type.encode()
    return b"DSSEv1 %d %s %d %s" % (len(t), t, len(payload), payload)


def registry_root() -> ec.EllipticCurvePublicKey:
    key = serialization.load_pem_public_key(REGISTRY_ROOT_PEM)
    der = key.public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    if hashlib.sha256(der).hexdigest() != REGISTRY_ROOT_SHA256 or not isinstance(key, ec.EllipticCurvePublicKey):
        raise LayoutError("the pinned registry root key does not match its recorded SHA-256")
    return key


def _spki(key: Any) -> bytes:
    return key.public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)


def root_hint() -> str:
    return base64.b64encode(bytes.fromhex(REGISTRY_ROOT_SHA256)).decode()


def _when(t: float) -> _dt.datetime:
    return _dt.datetime.fromtimestamp(t, _dt.UTC)


def age_text(seconds: float) -> str:
    seconds = max(0.0, seconds)
    if seconds < 3600:
        return f"{int(seconds // 60)} min"
    if seconds < 2 * 86400:
        return f"{seconds / 3600:.1f} h"
    return f"{seconds / 86400:.1f} d"


# --- Sigstore pieces: RFC 3161 timestamps and Rekor v2 entries, against the TUF trusted root ---------------------

def tsa_time(token: bytes, message: bytes, trusted_root: Any, what: str) -> _dt.datetime:
    """The time an RFC 3161 token from one of the trusted root's timestamp authorities vouches for `message`."""
    require_sigstore_stack()
    from rfc3161_client import VerifierBuilder, decode_timestamp_response

    try:
        resp = decode_timestamp_response(token)
    except Exception:  # noqa: BLE001 - the parser raises its own types
        raise LayoutError(f"{what}: the RFC 3161 timestamp does not parse") from None
    for ca in trusted_root.get_timestamp_authorities():
        certs = ca.certificates(allow_expired=True)
        if not certs:
            continue
        try:
            b = VerifierBuilder().tsa_certificate(certs[0]).add_root_certificate(certs[-1])
            for c in certs[1:-1]:
                b = b.add_intermediate_certificate(c)
            b.build().verify_message(resp, message)
        except Exception:  # noqa: BLE001 - try the next authority
            continue
        t = resp.tst_info.gen_time
        t = t if t.tzinfo else t.replace(tzinfo=_dt.UTC)
        start, end = ca.validity_period_start, ca.validity_period_end
        start = start if start.tzinfo else start.replace(tzinfo=_dt.UTC)
        if t < start or (end is not None and t > (end if end.tzinfo else end.replace(tzinfo=_dt.UTC))):
            continue
        if resp.tst_info.policy.dotted_string != TSA_POLICY:
            raise LayoutError(f"{what}: the timestamp was issued under policy {resp.tst_info.policy.dotted_string}, "
                              f"not Sigstore's {TSA_POLICY}")
        return t
    raise LayoutError(f"{what}: the RFC 3161 timestamp is not from a trusted timestamp authority or does not "
                      "cover this statement")


def _utc(t: _dt.datetime) -> _dt.datetime:
    return t if t.tzinfo else t.replace(tzinfo=_dt.UTC)


def _rekor_v2_log(trusted_root: Any, key_id: str, at: _dt.datetime) -> tuple[str, Any]:
    """(origin host name, public key) of the Rekor v2 log with this key ID in the trusted root, whose key was
    valid at `at` (the timestamped time of the statement it logged): a key past the end of its valid_for window,
    or not yet in it, is refused rather than accepted as sigstore's VERIFY keyring would."""
    for log in trusted_root._inner.tlogs:
        if base64.b64encode(log.log_id.key_id).decode() == key_id:
            host = urlparse(log.base_url).hostname or ""
            if not host.endswith(".rekor.sigstore.dev") or host == "rekor.sigstore.dev":
                break  # the v1 log (rekor.sigstore.dev) cannot hold a hashedrekord 0.0.2 entry
            window = log.public_key.valid_for
            start = _utc(window.start) if window is not None and window.start is not None else None
            end = _utc(window.end) if window is not None and window.end is not None else None
            if start is None or at < start or (end is not None and at > end):
                raise LayoutError(f"the Rekor v2 log {host}'s key was not valid at {at:%Y-%m-%d %H:%M} UTC, when "
                                  "the statement it logged was timestamped")
            return host, log.public_key
    raise LayoutError(f"the Rekor entry names log {shown(key_id, 16)}, which is not a Rekor v2 log in Sigstore's "
                      "trusted root")


def rekor_v2(entry: object, trusted_root: Any, *, digest: bytes, signature: bytes, verifier: dict,
             at: _dt.datetime, what: str) -> int:
    """Check one Rekor v2 (hashedrekord 0.0.2) entry offline: its fields, that its body names exactly this
    signature, digest and verifier, its Merkle inclusion proof and the log's signed checkpoint, the latter
    against that one log's key, valid at `at`. Returns the log index."""
    require_sigstore_stack()
    from sigstore._internal.trust import Keyring, RekorKeyring
    from sigstore.models import TransparencyLogEntry

    e = _obj(entry, f"{what} Rekor entry", {"logIndex", "logId", "kindVersion", "inclusionProof",
                                             "canonicalizedBody"})
    if e["kindVersion"] != {"kind": "hashedrekord", "version": "0.0.2"}:
        raise LayoutError(f"{what}: the Rekor entry is not a hashedrekord 0.0.2 (Rekor v2) entry")
    key_id = _str(_obj(e["logId"], f"{what} log ID", {"keyId"})["keyId"], "log key ID")
    origin, log_key = _rekor_v2_log(trusted_root, key_id, at)
    proof = _obj(e["inclusionProof"], f"{what} inclusion proof", {"logIndex", "rootHash", "treeSize", "hashes",
                                                                    "checkpoint"})
    try:
        index, size = int(_str(e["logIndex"], "log index")), int(_str(proof["treeSize"], "tree size"))
    except ValueError:
        raise LayoutError(f"{what}: the Rekor log index or tree size is not a number") from None
    if _str(proof["logIndex"], "proof index") != e["logIndex"] or not 0 <= index < size:
        raise LayoutError(f"{what}: the Rekor inclusion proof is for another entry")
    note = _str(_obj(proof["checkpoint"], f"{what} checkpoint", {"envelope"})["envelope"], "checkpoint")
    lines = note.split("\n")
    if len(lines) < 4 or lines[0] != origin or lines[1] != str(size) or lines[2] != proof["rootHash"]:
        raise LayoutError(f"{what}: the Rekor checkpoint is not {origin}'s checkpoint of this proof")
    body = strict_json(_b64(e["canonicalizedBody"], "Rekor body"), f"{what} Rekor body")
    want = {"apiVersion": "0.0.2", "kind": "hashedrekord", "spec": {"hashedRekordV002": {
        "data": {"algorithm": "SHA2_256", "digest": base64.b64encode(digest).decode()},
        "signature": {"content": base64.b64encode(signature).decode(),
                      "verifier": dict(verifier, keyDetails="PKIX_ECDSA_P256_SHA_256")}}}}
    if body != want:
        raise LayoutError(f"{what}: the Rekor entry logs a different statement, signature or signing key")
    try:
        import sigstore_models.rekor.v1 as rekor_v1

        TransparencyLogEntry(rekor_v1.TransparencyLogEntry.from_dict(e))._verify(RekorKeyring(Keyring([log_key])))
    except Exception as ex:  # noqa: BLE001 - sigstore raises a range of error types
        msg = (str(ex).strip().splitlines() or [type(ex).__name__])[0][:160]
        raise LayoutError(f"{what}: the Rekor inclusion proof or checkpoint does not verify ({msg})") from None
    return index


def _dsse(bundle: dict, what: str) -> tuple[bytes, bytes, str]:
    """(payload, signature, keyid) of a bundle's single-signature in-toto DSSE envelope."""
    env = _obj(bundle.get("dsseEnvelope"), f"{what} DSSE envelope", {"payload", "payloadType", "signatures"})
    if env["payloadType"] != IN_TOTO:
        raise LayoutError(f"{what}: unexpected DSSE payload type {shown(env['payloadType'], 60)}")
    sigs = env["signatures"]
    if not isinstance(sigs, list) or len(sigs) != 1:
        raise LayoutError(f"{what}: the DSSE envelope does not carry exactly one signature")
    sig = _obj(sigs[0], f"{what} signature", {"sig"}, {"keyid"})
    return _b64(env["payload"], "DSSE payload"), _b64(sig["sig"], "DSSE signature"), str(sig.get("keyid", ""))


def _verify_ecdsa(key: Any, signature: bytes, message: bytes, what: str) -> None:
    if not isinstance(key, ec.EllipticCurvePublicKey) or not isinstance(key.curve, ec.SECP256R1):
        raise LayoutError(f"{what}: the signing key is not ECDSA P-256")
    try:
        key.verify(signature, message, ec.ECDSA(hashes.SHA256()))
    except InvalidSignature:
        raise LayoutError(f"{what}: the signature does not verify") from None


def _statement(payload: bytes, what: str, predicate_type: str) -> dict:
    if len(payload) > MAX_STATEMENT:
        raise LayoutError(f"{what}: the signed statement is larger than {MAX_STATEMENT} bytes")
    st = _obj(strict_json(payload, f"{what} statement"), f"{what} statement",
              {"_type", "subject", "predicateType", "predicate"})
    if st["_type"] != STATEMENT_V1:
        raise LayoutError(f"{what}: not an in-toto v1 statement")
    if st["predicateType"] != predicate_type:
        raise LayoutError(f"{what}: predicate type {shown(st['predicateType'])}, expected {predicate_type}")
    if not isinstance(st["subject"], list) or not st["subject"]:
        raise LayoutError(f"{what}: the statement has no subject")
    return st


def _subject(s: object, what: str) -> tuple[str, str]:
    sub = _obj(s, f"{what} subject", {"name", "digest"})
    d = _obj(sub["digest"], f"{what} subject digest", {"sha256"})
    digest = _str(d["sha256"], "subject digest")
    if not _HEX64.match(digest):
        raise LayoutError(f"{what}: the subject digest is not a lowercase sha256")
    return _str(sub["name"], "subject name"), digest


# --- the config endorsement ----------------------------------------------------------------------------------------

@dataclass
class Config:
    identity: str  # /org/project
    revision: str  # vX.Y.Z
    scope: str
    digest: str  # sha256 of the config bytes, the attested HOST_DATA / MRCONFIGID
    raw: bytes
    config: dict
    runtime_tag: str  # cvmimage tag the config pins, e.g. v0.15.5+gpu
    runtime_digest: str
    rekor_index: int
    signed_at: _dt.datetime
    approved_at: _dt.datetime


def runtime_pin(config: dict) -> tuple[str, str]:
    """(tag, manifest digest) of the cvmimage runtime a config pins in cvm-version (<ver>@sha256:<digest>)."""
    m = _CVM.match(config.get("cvm-version", "")) if isinstance(config.get("cvm-version"), str) else None
    if m is None:
        raise LayoutError(f"the config's cvm-version {shown(config.get('cvm-version'), 80)} is not "
                          "X.Y.Z[+variant]@sha256:<digest>")
    return "v" + m.group(1), m.group(6)


def _issuer(der: bytes, signed_at: _dt.datetime) -> x509.Certificate:
    try:
        cert = x509.load_der_x509_certificate(der)
    except ValueError:
        raise LayoutError("the registry issuer certificate does not parse") from None
    if _spki(cert.public_key()) != _spki(registry_root()):
        raise LayoutError("the registry issuer certificate's key is not Tinfoil's pinned registry root "
                          f"(SHA-256 {REGISTRY_ROOT_SHA256[:16]}…)")
    if cert.issuer != cert.subject:
        raise LayoutError("the registry issuer certificate is not self-issued")
    try:
        bc = cert.extensions.get_extension_for_class(x509.BasicConstraints).value
    except x509.ExtensionNotFound:
        raise LayoutError("the registry issuer certificate has no basic constraints") from None
    if not bc.ca:
        raise LayoutError("the registry issuer certificate is not a CA")
    if not isinstance(cert.signature_hash_algorithm, hashes.SHA256):
        raise LayoutError("the registry issuer certificate is not signed with ECDSA-SHA256")
    _verify_ecdsa(cert.public_key(), cert.signature, cert.tbs_certificate_bytes, "registry issuer self-signature")
    if not cert.not_valid_before_utc <= signed_at <= cert.not_valid_after_utc:
        raise LayoutError("the registry issuer certificate was not valid when the config was signed")
    return cert


def _leaf(der: bytes, issuer: x509.Certificate, signed_at: _dt.datetime) -> tuple[x509.Certificate, str]:
    """The registry's signing certificate, held to tinfoil-go's certificate.go rules. Returns it and its scope."""
    try:
        cert = x509.load_der_x509_certificate(der)
    except ValueError:
        raise LayoutError("the config signing certificate does not parse") from None
    exts = cert.extensions
    try:
        bc = exts.get_extension_for_class(x509.BasicConstraints).value
        ku = exts.get_extension_for_class(x509.KeyUsage).value
        eku = exts.get_extension_for_class(x509.ExtendedKeyUsage).value
        san_ext = exts.get_extension_for_class(x509.SubjectAlternativeName)
    except x509.ExtensionNotFound as e:
        raise LayoutError(f"the config signing certificate lacks an extension ({e})") from None
    if bc.ca:
        raise LayoutError("the config signing certificate is a CA")
    usages = [n for n in ("digital_signature", "content_commitment", "key_encipherment", "data_encipherment",
                          "key_agreement", "key_cert_sign", "crl_sign") if getattr(ku, n)]
    if usages != ["digital_signature"]:
        raise LayoutError("the config signing certificate's key usage is not digitalSignature alone")
    if list(eku) != [ExtendedKeyUsageOID.CODE_SIGNING]:
        raise LayoutError("the config signing certificate's extended key usage is not codeSigning alone")
    if not isinstance(cert.signature_hash_algorithm, hashes.SHA256):
        raise LayoutError("the config signing certificate is not signed with ECDSA-SHA256")
    if len(cert.subject) != 0:
        raise LayoutError("the config signing certificate has a subject name")
    san = san_ext.value
    uris = san.get_values_for_type(x509.UniformResourceIdentifier)
    if not san_ext.critical or len(uris) != 1 or len(list(san)) != 1:
        raise LayoutError("the config signing certificate does not name exactly one scope (a critical URI SAN)")
    lifetime = (cert.not_valid_after_utc - cert.not_valid_before_utc).total_seconds()
    if not 0 < lifetime <= LEAF_MAX_LIFETIME:
        raise LayoutError("the config signing certificate is valid for longer than ten minutes")
    if not cert.not_valid_before_utc <= signed_at <= cert.not_valid_after_utc:
        raise LayoutError("the config was not signed while its certificate was valid")
    if not (issuer.not_valid_before_utc <= cert.not_valid_before_utc
            and cert.not_valid_after_utc <= issuer.not_valid_after_utc):
        raise LayoutError("the config signing certificate outlives its issuer")
    if _spki(cert.public_key()) == _spki(registry_root()):
        raise LayoutError("the config was signed with the registry root key itself")
    if cert.issuer != issuer.subject:
        raise LayoutError("the config signing certificate names another issuer")
    _verify_ecdsa(issuer.public_key(), cert.signature, cert.tbs_certificate_bytes, "config signing certificate")
    return cert, uris[0]


def parse_name(name: str) -> tuple[str, str]:
    """(/org/project, revision) of a config subject /org/project/revision. The revision must be vX.Y.Z, so it can
    be held to a floor (Tinfoil allows more forms; shh-code refuses them until it knows how they order)."""
    parts = name.split("/")
    if len(parts) != 4 or parts[0] != "" or not all(_SLUG.match(p) and len(p) <= 63 for p in parts[1:3]):
        raise LayoutError(f"the config subject {shown(name, 120)} is not /org/project/revision")
    if not _REVISION.match(parts[3]):
        raise LayoutError(f"the config revision {shown(parts[3], 60)} is not vX.Y.Z, so shh-code cannot order it")
    return f"/{parts[1]}/{parts[2]}", parts[3]


def verify_config(data: object, trusted_root: Any, now: float) -> Config:
    d = _obj(data, "tinfoil-config collateral", {"config_base64", "endorsement_ref", "issuer_certificate_der",
                                                  "sigstore_bundle"})
    bundle = _obj(d["sigstore_bundle"], "config bundle", {"mediaType", "verificationMaterial", "dsseEnvelope"})
    if bundle["mediaType"] != BUNDLE_V03:
        raise LayoutError("the config bundle is not a Sigstore v0.3 bundle")
    vm = _obj(bundle["verificationMaterial"], "config verification material",
              {"certificate", "tlogEntries", "timestampVerificationData"})
    payload, sig, keyid = _dsse(bundle, "config endorsement")
    if keyid:
        raise LayoutError("the config signature names a key ID, but it is certificate-signed")
    leaf_der = _b64(_obj(vm["certificate"], "config certificate", {"rawBytes"})["rawBytes"], "certificate")
    stamps = _obj(vm["timestampVerificationData"], "config timestamps", {"rfc3161Timestamps"})["rfc3161Timestamps"]
    if not isinstance(stamps, list) or len(stamps) != 1:
        raise LayoutError("the config bundle does not carry exactly one RFC 3161 timestamp")
    token = _b64(_obj(stamps[0], "config timestamp", {"signedTimestamp"})["signedTimestamp"], "timestamp")
    signed_at = tsa_time(token, sig, trusted_root, "config signature")
    if signed_at.timestamp() > now + FUTURE_SKEW:
        raise LayoutError("the config signature's timestamp is in the future")
    issuer = _issuer(_b64(d["issuer_certificate_der"], "issuer certificate"), signed_at)
    leaf, scope = _leaf(leaf_der, issuer, signed_at)
    message = pae(IN_TOTO, payload)
    _verify_ecdsa(leaf.public_key(), sig, message, "config endorsement")
    tlog = vm["tlogEntries"]
    if not isinstance(tlog, list) or len(tlog) != 1:
        raise LayoutError("the config bundle does not carry exactly one Rekor entry")
    index = rekor_v2(tlog[0], trusted_root, digest=hashlib.sha256(message).digest(), signature=sig,
                     verifier={"x509Certificate": {"rawBytes": base64.b64encode(leaf_der).decode()}},
                     at=signed_at, what="config endorsement")
    if d["endorsement_ref"] != "sha256:" + hashlib.sha256(message).hexdigest():
        raise LayoutError("the config's endorsement_ref does not name its signed envelope")

    st = _statement(payload, "config endorsement", CONFIG_PREDICATE)
    if len(st["subject"]) != 1:
        raise LayoutError("the config endorsement does not have exactly one subject")
    name, digest = _subject(st["subject"][0], "config endorsement")
    identity, revision = parse_name(name)
    pred = _obj(st["predicate"], "config predicate", {"scope", "runtime", "freshness"})
    if pred["scope"] != PUBLIC_SCOPE:
        raise LayoutError(f"the config is endorsed in scope {shown(pred['scope'], 100)}; shh-code accepts only "
                          f"{PUBLIC_SCOPE}")
    if scope != pred["scope"]:
        raise LayoutError("the config signing certificate is for another scope than the statement names")
    rt = _obj(pred["runtime"], "config runtime", {"repo", "tag", "digest"})
    raw = _b64(d["config_base64"], "config")
    if not 0 < len(raw) <= MAX_CONFIG:
        raise LayoutError("the config is empty or larger than 1 MiB")
    if hashlib.sha256(raw).hexdigest() != digest:
        raise LayoutError("the config bytes do not hash to the endorsed digest")
    config = strict_json(raw, "the config")
    if not isinstance(config, dict):
        raise LayoutError("the config is not a JSON object")
    tag, rdigest = runtime_pin(config)
    if rt != {"repo": RUNTIME_REPO, "tag": tag, "digest": rdigest}:
        raise LayoutError("the endorsed runtime is not the one the config pins in cvm-version")
    fresh = _obj(pred["freshness"], "config freshness", {"rfc3161Timestamp"})
    core = json.loads(json.dumps(st))
    del core["predicate"]["freshness"]
    approved = tsa_time(_b64(fresh["rfc3161Timestamp"], "freshness token"),
                        b"tinfoil-config-freshness/v2\x00" + jcs(core), trusted_root, "config approval")
    _fresh(approved, now, "the config's registry approval")
    if approved.timestamp() > signed_at.timestamp() + INNER_AFTER_SIGNATURE:
        raise LayoutError("the config's approval is dated after its signature")
    return Config(identity, revision, scope, digest, raw, config, tag, rdigest, index, signed_at, approved)


def _fresh(t: _dt.datetime, now: float, what: str) -> None:
    age = now - t.timestamp()
    if age > MAX_AGE:
        raise LayoutError(f"{what} is {age_text(age)} old, more than the 7 days shh-code allows")
    if age < -FUTURE_SKEW:
        raise LayoutError(f"{what} is dated in the future")


# --- freshness approvals (runtime and platform) -------------------------------------------------------------------

@dataclass
class Freshness:
    approved_at: _dt.datetime
    rekor_index: int


def verify_freshness(data: object, trusted_root: Any, now: float, *, kind: str, tag: str, name: str,
                     digest: str) -> Freshness:
    what = f"{kind} freshness"
    d = _obj(data, f"{kind}-freshness collateral", {"sigstore_bundle"})
    bundle = _obj(d["sigstore_bundle"], f"{what} bundle", {"mediaType", "verificationMaterial", "dsseEnvelope"})
    if bundle["mediaType"] != BUNDLE_V03:
        raise LayoutError(f"the {what} bundle is not a Sigstore v0.3 bundle")
    vm = _obj(bundle["verificationMaterial"], f"{what} verification material", {"publicKey", "tlogEntries"})
    if vm["publicKey"] != {"hint": root_hint()}:
        raise LayoutError(f"the {what} approval is not signed with Tinfoil's pinned registry root key")
    payload, sig, keyid = _dsse(bundle, what)
    if keyid not in ("", root_hint()):
        raise LayoutError(f"the {what} signature names another key")
    message = pae(IN_TOTO, payload)
    _verify_ecdsa(registry_root(), sig, message, what)
    tlog = vm["tlogEntries"]
    if not isinstance(tlog, list) or len(tlog) != 1:
        raise LayoutError(f"the {what} bundle does not carry exactly one Rekor entry")
    st = _statement(payload, what, FRESHNESS_PREDICATE)
    if len(st["subject"]) != 1 or _subject(st["subject"][0], what) != (name, digest):
        raise LayoutError(f"the {what} approval is for another artifact than the one the enclave runs")
    pred = _obj(st["predicate"], f"{what} predicate", {"kind", "repo", "tag", "freshness"})
    if (pred["kind"], pred["repo"], pred["tag"]) != (kind, RUNTIME_REPO, tag):
        raise LayoutError(f"the {what} approval is for another artifact than the one the enclave runs")
    fresh = _obj(pred["freshness"], f"{what} token", {"rfc3161Timestamp"})
    core = json.loads(json.dumps(st))
    del core["predicate"]["freshness"]
    approved = tsa_time(_b64(fresh["rfc3161Timestamp"], "freshness token"),
                        b"tinfoil-artifact-freshness/v1\x00" + jcs(core), trusted_root, what)
    _fresh(approved, now, f"the {kind} approval")
    # the bundle has no timestamp of its own: the log key must have been valid when the approval was timestamped
    index = rekor_v2(tlog[0], trusted_root, digest=hashlib.sha256(message).digest(), signature=sig,
                     verifier={"publicKey": {"rawBytes": base64.b64encode(_spki(registry_root())).decode()}},
                     at=approved, what=what)
    return Freshness(approved, index)


# --- Sigstore-signed GitHub provenance (runtime, platform, containers) -----------------------------------------------

def _fulcio(cert: Any, oid: str) -> str | None:
    return provenance._fulcio_text(cert, oid)


def check_github_cert(cert: Any, *, repo: str, workflow: str, ref: str, repo_id: str, owner_id: str,
                      commit: str | None = None) -> str:
    """Hold a Fulcio certificate (already verified by Sigstore with the GitHub Actions issuer) to one workflow of
    one repository at one tag ref, started by the event BUILD_TRIGGERS pins for that workflow, built on a
    GitHub-hosted runner, with the repository and owner pinned by numeric ID. Returns the source commit."""
    trigger = BUILD_TRIGGERS.get((repo, workflow))
    if trigger is None:
        raise LayoutError(f"{repo}'s workflow {shown(workflow)} is not one this version of shh-code has reviewed")
    san = provenance._san_uri(cert)
    want = f"https://github.com/{repo}/.github/workflows/{workflow}@{ref}"
    if san != want:
        raise LayoutError(f"signed by {shown(san, 160)}, not {want}")
    checks = ((OID_BUILD_SIGNER_URI, want, "build signer"), (OID_RUNNER_ENV, GITHUB_HOSTED, "runner"),
              (OID_SOURCE_REPO_URI, f"https://github.com/{repo}", "source repository"),
              (OID_SOURCE_REF, ref, "source ref"), (OID_BUILD_TRIGGER, trigger, "build trigger"),
              (provenance.SOURCE_REPO_ID_OID, repo_id, "repository ID"),
              (provenance.SOURCE_OWNER_ID_OID, owner_id, "owner ID"))
    for oid, value, label in checks:
        got = _fulcio(cert, oid)
        if got != value:
            raise LayoutError(f"the signing certificate's {label} is {shown(got)}, not {value!r}")
    got_commit = _fulcio(cert, OID_SOURCE_DIGEST) or ""
    if not _COMMIT.match(got_commit) or (commit is not None and got_commit != commit):
        raise LayoutError(f"the signing certificate's source commit is {shown(got_commit, 60)}"
                          + (f", not {commit}" if commit else ""))
    return got_commit


def _signed(dsse: provenance.Dsse, bundle: object, repo: str, tag: str, what: str) -> tuple[bytes, Any]:
    if not isinstance(bundle, dict):
        raise LayoutError(f"{what}: the Sigstore bundle is not a JSON object")
    payload_type, payload, cert = dsse(bundle, repo, tag)
    if payload_type != IN_TOTO:
        raise LayoutError(f"{what}: unexpected DSSE payload type")
    return payload, cert


def canonical_tag(tag: str) -> str:
    """semver.Canonical: v0.15.5+gpu -> v0.15.5 (build metadata dropped); anything but vX.Y.Z[+build] refused."""
    m = re.match(r"^(v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*))(\+[0-9A-Za-z-]+(\.[0-9A-Za-z-]+)*)?$", tag)
    if m is None:
        raise LayoutError(f"the runtime tag {shown(tag, 60)} is not vX.Y.Z[+build]")
    return m.group(1)


@dataclass
class Runtime:
    tag: str
    digest: str
    commit: str
    snp_measurement: str
    mrtd: str
    rtmrs: tuple[str, str, str, str]
    manifest: dict = field(repr=False, default_factory=dict)


MANIFEST_KEYS = {"version", "root", "initrd", "kernel", "raw", "igvm"}
IGVM_KEYS = {"format_version", "snp", "tdx", "snp_launch", "tdx_launch", "cmdline"}


def verify_runtime(data: object, *, tag: str, digest: str, dsse: provenance.Dsse) -> Runtime:
    d = _obj(data, "runtime collateral", {"repo", "tag", "digest", "manifest_base64", "sigstore_bundle"})
    if (d["repo"], d["tag"], d["digest"]) != (RUNTIME_REPO, tag, digest):
        raise LayoutError("the runtime the enclave names is not the one its endorsed config pins")
    raw = _b64(d["manifest_base64"], "runtime manifest")
    if hashlib.sha256(raw).hexdigest() != digest:
        raise LayoutError("the runtime manifest does not hash to the pinned digest")
    m = _obj(strict_json(raw, "runtime manifest"), "runtime manifest", MANIFEST_KEYS)
    if m["version"] != tag:
        raise LayoutError(f"the runtime manifest is for {shown(m['version'], 40)}, not {tag}")
    igvm = _obj(m["igvm"], "runtime IGVM", IGVM_KEYS)
    if igvm["format_version"] != 1 or isinstance(igvm["format_version"], bool):
        raise LayoutError("the runtime manifest is not IGVM format version 1")
    snp = _str(_obj(igvm["snp_launch"], "SNP launch", {"measurement"})["measurement"], "SNP measurement")
    t = _obj(igvm["tdx_launch"], "TDX launch", {"mrtd", "rtmr0", "rtmr1", "rtmr2", "rtmr3"})
    values = [_str(t[k], k) for k in ("mrtd", "rtmr0", "rtmr1", "rtmr2", "rtmr3")]
    if not _HEX96.match(snp) or not all(_HEX96.match(v) for v in values):
        raise LayoutError("the runtime manifest's measurements are not 48-byte lowercase hex")
    if any(v != "0" * 96 for v in values[1:]):
        raise LayoutError("the runtime manifest (format 1) has a nonzero RTMR")
    ref = f"refs/tags/{canonical_tag(tag)}"
    payload, cert = _signed(dsse, d["sigstore_bundle"], RUNTIME_REPO, canonical_tag(tag), "runtime")
    commit = check_github_cert(cert, repo=RUNTIME_REPO, workflow=RUNTIME_WORKFLOW, ref=ref,
                               repo_id=CVMIMAGE_REPO_ID, owner_id=TINFOIL_OWNER_ID)
    st = _statement(payload, "runtime provenance", SLSA_V1)
    want = f"tinfoil-inference-{tag}-manifest.json"
    named = [_subject(s, "runtime provenance") for s in st["subject"]]
    if [dg for n, dg in named if n == want] != [digest]:
        raise LayoutError(f"the runtime provenance does not name {want} once with the pinned digest")
    return Runtime(tag, digest, commit, snp, values[0], (values[1], values[2], values[3], values[4]), m)


@dataclass
class Platform:
    tag: str
    digest: str
    predicate: dict
    commit: str


def verify_platform(data: object, *, dsse: provenance.Dsse) -> Platform:
    d = _obj(data, "platform collateral", {"repo", "tag", "digest", "sigstore_bundle"})
    tag, digest = _str(d["tag"], "platform tag"), _str(d["digest"], "platform digest")
    if d["repo"] != RUNTIME_REPO or not _PLATFORM_TAG.match(tag) or not _HEX64.match(digest):
        raise LayoutError(f"the platform endorsements are not a {RUNTIME_REPO} platform-vX.Y.Z release")
    payload, cert = _signed(dsse, d["sigstore_bundle"], RUNTIME_REPO, tag, "platform endorsements")
    commit = check_github_cert(cert, repo=RUNTIME_REPO, workflow=PLATFORM_WORKFLOW, ref=f"refs/tags/{tag}",
                               repo_id=CVMIMAGE_REPO_ID, owner_id=TINFOIL_OWNER_ID)
    st = _statement(payload, "platform endorsements", PLATFORM_PREDICATE_V2)
    if len(st["subject"]) != 1 or _subject(st["subject"][0], "platform") != ("platform-endorsements.json", digest):
        raise LayoutError("the platform endorsements' signed subject is not the enclave's platform-endorsements.json")
    p = _obj(st["predicate"], "platform predicate", {"format", "machines", "policies"})
    if p["format"] != PLATFORM_PREDICATE_V2:
        raise LayoutError("the platform endorsements are not format v2")
    machines, policies = p["machines"], p["policies"]
    if not isinstance(machines, dict) or not all(isinstance(k, str) and isinstance(v, str)
                                                 for k, v in machines.items()):
        raise LayoutError("the platform endorsements' machines are not a map of names")
    if not isinstance(policies, dict) or not all(isinstance(v, dict) for v in policies.values()):
        raise LayoutError("the platform endorsements' policies are not a map of objects")
    for name, pol in policies.items():
        sev = pol.get("sev_snp")
        tdx = pol.get("tdx")
        # format v2 derives HOST_DATA from the config and drops measurements from the platform side: either
        # appearing here would be a policy this verifier does not apply, so it is refused
        if isinstance(sev, dict) and "host_data" in sev:
            raise LayoutError(f"platform policy {name} pins host_data, which format v2 does not allow")
        if isinstance(tdx, dict) and "platform_measurements" in tdx:
            raise LayoutError(f"platform policy {name} lists platform measurements, which format v2 does not allow")
    return Platform(tag, digest, p, commit)


@dataclass
class Container:
    image: str
    repo: str
    repo_id: str
    workflow: str
    ref: str
    commit: str
    rekor_index: int | None = None

    @property
    def label(self) -> str:
        return f"{self.repo}@{self.ref.removeprefix('refs/tags/')}"


def config_containers(config: dict) -> list[Container]:
    """Every container the config runs, each with its mandatory GitHub provenance (Tinfoil skips a container
    without one; shh-code refuses it)."""
    cs = config.get("containers")
    if not isinstance(cs, list) or not cs:
        raise LayoutError("the config runs no containers")
    out = []
    for c in cs:
        if not isinstance(c, dict):
            raise LayoutError("a config container is not an object")
        name = shown(c.get("name"), 60)
        if "provenance" not in c:
            raise LayoutError(f"container {name} has no provenance, so its image cannot be traced to a build")
        gh = _obj(_obj(c["provenance"], f"container {name} provenance", {"github"})["github"],
                  f"container {name} GitHub provenance", {"repository", "repository_id", "workflow", "ref", "commit"})
        repo, rid, wf, ref, commit = (_str(gh[k], k) for k in ("repository", "repository_id", "workflow", "ref",
                                                                 "commit"))
        image = _str(c.get("image"), "container image")
        m = _IMAGE.match(image)
        if m is None:
            raise LayoutError(f"container {name} runs {shown(image, 100)}, not an image pinned by sha256 digest")
        if not _CONTAINER_REPO.match(repo):
            raise LayoutError(f"container {name} is built from {shown(repo, 80)}, outside the tinfoilsh organisation")
        if CONTAINER_REPO_IDS.get(repo) is None:
            raise LayoutError(f"container {name} is built from {repo}, a repository this version of shh-code has "
                              "not reviewed; update shh-code")
        pinned_id, pinned_wf = CONTAINER_REPO_IDS[repo]
        if rid != pinned_id:
            raise LayoutError(f"container {name} names repository ID {shown(rid, 20)} for {repo}, not its pinned "
                              f"{pinned_id}")
        if not _WORKFLOW.match(wf) or wf != pinned_wf:
            raise LayoutError(f"container {name} names the workflow {shown(wf, 80)}, not {repo}'s pinned {pinned_wf}")
        if not _TAG_REF.match(ref):
            raise LayoutError(f"container {name} was built from {shown(ref, 80)}; shh-code accepts tag refs only")
        if not _COMMIT.match(commit):
            raise LayoutError(f"container {name} names the commit {shown(commit, 60)}")
        out.append(Container(image, repo, rid, wf, ref, commit))
    return out


def verify_containers(config: dict, entries: dict[str, dict], *, dsse: provenance.Dsse) -> list[Container]:
    """Check each container's image against its Sigstore-signed SLSA provenance. `entries` maps the container
    collateral ids (container:sha256:<digest>) to their data; it must hold exactly the config's images."""
    containers = config_containers(config)
    digests = {c.image.rsplit("@sha256:", 1)[1] for c in containers}
    if set(entries) != {f"container:sha256:{d}" for d in digests}:
        raise LayoutError("the container provenance collateral does not match the config's container images")
    for c in containers:
        digest = c.image.rsplit("@sha256:", 1)[1]
        d = _obj(entries[f"container:sha256:{digest}"], "container collateral", {"digest", "sigstore_bundle"})
        if d["digest"] != digest:
            raise LayoutError("a container collateral names another digest than its id")
        tag = _TAG_REF.match(c.ref).group(1)  # type: ignore[union-attr]
        payload, cert = _signed(dsse, d["sigstore_bundle"], c.repo, tag, f"container {c.label}")
        check_github_cert(cert, repo=c.repo, workflow=c.workflow, ref=c.ref, repo_id=c.repo_id,
                          owner_id=TINFOIL_OWNER_ID, commit=c.commit)
        st = _statement(payload, f"container {c.label} provenance", SLSA_V1)
        if len(st["subject"]) != 1 or _subject(st["subject"][0], "container")[1] != digest:
            raise LayoutError(f"the provenance of {c.label} is not for the image digest the config runs")
        idx = (d["sigstore_bundle"].get("verificationMaterial") or {}).get("tlogEntries") or [{}]
        try:
            c.rekor_index = int(idx[0].get("logIndex"))
        except (TypeError, ValueError, AttributeError):
            c.rekor_index = None
    return containers


# --- the collateral set ---------------------------------------------------------------------------------------------

DOC_KEYS = {"format", "challenge", "cpu_evidence", "crypto_material", "device_evidence", "collateral_format",
            "collateral"}
FIXED = {  # id -> (format, role, data keys)
    "runtime": (RUNTIME_FORMAT, "reference-values"),
    "tinfoil-config": (CONFIG_FORMAT, "reference-values"),
    "runtime-freshness": (FRESHNESS_FORMAT, "reference-values"),
    "platform": (PLATFORM_FORMAT, "reference-values"),
    "platform-freshness": (FRESHNESS_FORMAT, "reference-values"),
}
CPU = {  # evidence format -> {id: (format, data keys)}
    SNP_EVIDENCE: {"cpu-endorsement": (VCEK_FORMAT, {"vcek_der_base64", "cert_chain_pem"}),
                   "cpu-crl": (CRL_FORMAT, {"crl_der_base64"})},
    TDX_EVIDENCE: {"cpu-endorsement": (INTEL_PCS_FORMAT, {"responses"})},
}


def collateral_set(doc: dict) -> dict[str, dict]:
    """The document's collateral by id, held to exactly the entries this layout has: no duplicate, no unknown id
    or format, no missing entry and no extra field anywhere. Returns id -> data."""
    _obj(doc, "attestation document", DOC_KEYS)
    ev = _obj(doc["cpu_evidence"], "cpu_evidence", {"format", "report_base64", "endorsed"})
    cpu = CPU.get(ev["format"])
    if cpu is None:
        raise LayoutError(f"unknown CPU evidence format {shown(ev['format'])}")
    items = doc["collateral"]
    if not isinstance(items, list):
        raise LayoutError("collateral is not a list")
    out: dict[str, dict] = {}
    for it in items:
        if not isinstance(it, dict):
            raise LayoutError("a collateral entry is not an object")
        cid = it.get("id")
        if not isinstance(cid, str) or cid in out:
            raise LayoutError(f"collateral {shown(cid)} is repeated or has no id")
        if cid in cpu:
            fmt, keys = cpu[cid]
            _obj(it, f"collateral {cid}", {"id", "role", "format", "data", "subjects"})
            if it["format"] != fmt or it["role"] != "endorsement" or it["subjects"] != ["cpu"]:
                raise LayoutError(f"collateral {cid} has an unexpected format, role or subject")
            out[cid] = _obj(it["data"], f"collateral {cid} data", keys)
            continue
        _obj(it, f"collateral {shown(cid)}", {"id", "role", "format", "data"})
        if cid in FIXED:
            fmt, role = FIXED[cid]
        elif re.match(r"^container:sha256:[0-9a-f]{64}$", cid):
            fmt, role = CONTAINER_FORMAT, "reference-values"
        else:
            raise LayoutError(f"unknown collateral {shown(cid)}")
        if it["format"] != fmt or it["role"] != role:
            raise LayoutError(f"collateral {shown(cid)} has an unexpected format or role")
        if not isinstance(it["data"], dict):
            raise LayoutError(f"collateral {shown(cid)} data is not an object")
        out[cid] = it["data"]
    missing = (set(FIXED) | set(cpu)) - set(out)
    if missing:
        raise LayoutError(f"the document lacks the collateral {sorted(missing)}")
    return out

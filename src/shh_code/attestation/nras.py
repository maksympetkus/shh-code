"""NVIDIA GPU attestation through NRAS (NVIDIA Remote Attestation Service).

The attestation's nvidia_payload ({"nonce", "evidence_list", "arch"}, plus
"claims_version": "4.0") is posted verbatim to NRAS's v4 GPU endpoint, which
answers [["JWT", overall_token], {"GPU-0": token, ...}]. Version 4 is what
NVIDIA's own attestation SDK requests (nv-attestation-sdk-cpp gpu/verify.cpp,
/v4/attest/gpu with claims version 4.0, the only one it supports); the v3
endpoint refuses Blackwell evidence in the newer NVDAOD opaque-data form
(error 4024, "requires a newer claims version") and so fails the whole set.
The per-GPU claims checked below are the same in both versions.
Every token is an ES384 JWT; we verify each signature against NVIDIA's JWKS
(fetched from the NRAS host over TLS), then the claims: issuer, validity window,
nonce, the overall result, and per GPU secure boot, debug status, measurement
result and the report-nonce match. The overall token's submods digests must be
the SHA-256 of the per-GPU tokens, so the set of GPUs cannot be swapped.

The secboot and dbgstat claims are not separate hardware readings: NVIDIA's
verifier sets them (secboot true, dbgstat "disabled") exactly when the
measurement comparison succeeds (nvtrust, claims_utils.py), so they say no
more than measres does. The GPUs' confidential-computing mode is not a claim
at all; gpuopaque reads it from the same signed evidence before it is posted
here.
"""
from __future__ import annotations

import base64
import hashlib
from dataclasses import dataclass

import httpx
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature

from .. import jsondepth, neterr
from . import netretry

NRAS_URL = "https://nras.attestation.nvidia.com/v4/attest/gpu"
CLAIMS_VERSION = "4.0"  # sent in the payload; v4 is NVIDIA SDK's only claims version
JWKS_URL = "https://nras.attestation.nvidia.com/.well-known/jwks.json"
# how the user is told either is not answering (netretry.Unanswered.service)
NRAS_SERVICE = "NVIDIA's GPU attestation service (nras.attestation.nvidia.com)"
JWKS_SERVICE = "NVIDIA's signing-key list for GPU attestation (nras.attestation.nvidia.com)"
ISSUER = "https://nras.attestation.nvidia.com"
LEEWAY = 120  # seconds of clock skew tolerated on iat/nbf/exp


class NrasError(netretry.Unanswered, Exception):
    pass


@dataclass
class GpuResult:
    gpus: int
    detail: str
    models: tuple[str, ...] = ()  # the GPUs' hwmodel claims, sorted, each once ("GH100")


def _b64url(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def _jwk_key(jwk: dict) -> ec.EllipticCurvePublicKey:
    if jwk.get("kty") != "EC" or jwk.get("crv") != "P-384":
        raise NrasError(f"JWKS key {jwk.get('kid')} is not P-384")
    x = int.from_bytes(_b64url(jwk["x"]), "big")
    y = int.from_bytes(_b64url(jwk["y"]), "big")
    return ec.EllipticCurvePublicNumbers(x, y, ec.SECP384R1()).public_key()


def verify_jwt(token: str, jwks: dict, now: float) -> dict:
    """Verify an NRAS ES384 JWT and its time claims; return the claims."""
    try:
        h64, p64, s64 = token.split(".")
        header = jsondepth.loads(_b64url(h64))
        claims = jsondepth.loads(_b64url(p64))
        sig = _b64url(s64)
    except (ValueError, TypeError, RecursionError) as e:  # jsondepth.TooDeep is a ValueError
        raise NrasError("malformed JWT (not base64url JSON, or nested too deeply)") from e
    if not isinstance(header, dict) or not isinstance(claims, dict):
        raise NrasError("malformed JWT (header or claims not a JSON object)")
    if header.get("alg") != "ES384":
        raise NrasError(f"unexpected JWT alg {header.get('alg')!r}")
    jwk = next((k for k in jwks.get("keys", []) if k.get("kid") == header.get("kid")), None)
    if jwk is None:
        raise NrasError(f"JWT key id {header.get('kid')!r} is not in NVIDIA's JWKS")
    if len(sig) != 96:
        raise NrasError("ES384 signature must be 96 bytes")
    der = encode_dss_signature(int.from_bytes(sig[:48], "big"), int.from_bytes(sig[48:], "big"))
    try:
        _jwk_key(jwk).verify(der, f"{h64}.{p64}".encode(), ec.ECDSA(hashes.SHA384()))
    except InvalidSignature:
        raise NrasError("JWT signature does not verify against NVIDIA's key") from None
    if claims.get("iss") != ISSUER:
        raise NrasError(f"unexpected JWT issuer {claims.get('iss')!r}")
    exp, nbf = claims.get("exp"), claims.get("nbf", claims.get("iat"))
    if not isinstance(exp, (int, float)) or now > exp + LEEWAY:
        raise NrasError("JWT expired")
    if isinstance(nbf, (int, float)) and now + LEEWAY < nbf:
        raise NrasError("JWT not yet valid")
    return claims


def check_gpu_claims(name: str, c: dict, nonce_hex: str) -> None:
    if c.get("eat_nonce") != nonce_hex:
        raise NrasError(f"{name}: eat_nonce is not our nonce")
    want = {
        "x-nvidia-gpu-attestation-report-nonce-match": True,
        "x-nvidia-gpu-attestation-report-signature-verified": True,
        "secboot": True,
        "dbgstat": "disabled",
        "measres": "success",
    }
    for k, v in want.items():
        if c.get(k) != v:
            raise NrasError(f"{name}: {k} is {c.get(k)!r}, expected {v!r}")


def verify_gpus(
    nvidia_payload: str,
    nonce_hex: str,
    http: httpx.Client,
    now: float,
    jwks: dict | None = None,
) -> GpuResult:
    try:
        payload = jsondepth.loads(nvidia_payload)
    except (TypeError, ValueError, RecursionError):
        raise NrasError("nvidia_payload is not JSON (or is nested too deeply)") from None
    if not isinstance(payload, dict):
        raise NrasError("nvidia_payload is not a JSON object")
    if payload.get("nonce") != nonce_hex:
        raise NrasError("nvidia_payload nonce is not our nonce")
    evidence = payload.get("evidence_list") or []
    if not evidence:
        raise NrasError("nvidia_payload has no GPU evidence")
    try:
        r = netretry.fetch(lambda: http.post(
            NRAS_URL,
            content=nvidia_payload.encode(),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            timeout=90,
        ))
    except httpx.HTTPError as e:
        raise NrasError(neterr.unreachable("nras.attestation.nvidia.com", e), network=netretry.no_answer(e),
                        service=NRAS_SERVICE, detail=neterr.unanswered("nras.attestation.nvidia.com", e)) from None
    if r.status_code != 200:
        raise NrasError(f"NRAS returned HTTP {r.status_code}", network=netretry.unavailable(r.status_code),
                        service=NRAS_SERVICE, detail=f"HTTP {r.status_code}")
    if jwks is None:
        try:
            jr = netretry.fetch(lambda: http.get(JWKS_URL, timeout=30))
        except httpx.HTTPError as e:
            raise NrasError(neterr.unreachable("nras.attestation.nvidia.com (NVIDIA JWKS)", e),
                            network=netretry.no_answer(e), service=JWKS_SERVICE,
                            detail=neterr.unanswered("nras.attestation.nvidia.com", e)) from None
        if jr.status_code != 200:
            raise NrasError(f"NVIDIA JWKS returned HTTP {jr.status_code}", network=netretry.unavailable(jr.status_code),
                            service=JWKS_SERVICE, detail=f"HTTP {jr.status_code}")
        try:
            jwks = jsondepth.loads(jr.content)
        except (ValueError, RecursionError):
            raise NrasError("NVIDIA JWKS is not JSON (or is nested too deeply)") from None
        if not isinstance(jwks, dict):
            raise NrasError("NVIDIA JWKS is not a JSON object")
    try:
        body = jsondepth.loads(r.content)
        overall_token = body[0][1]
        gpu_tokens: dict = body[1]
        if body[0][0] != "JWT" or not isinstance(gpu_tokens, dict):
            raise ValueError
    except (ValueError, IndexError, KeyError, TypeError, RecursionError):  # incl. jsondepth.TooDeep
        raise NrasError("unexpected NRAS response shape") from None

    overall = verify_jwt(overall_token, jwks, now)
    if overall.get("x-nvidia-overall-att-result") is not True:
        raise NrasError("NRAS overall attestation result is not true")
    if overall.get("eat_nonce") != nonce_hex:
        raise NrasError("overall token eat_nonce is not our nonce")
    submods = overall.get("submods") or {}
    if set(submods) != set(gpu_tokens) or len(gpu_tokens) != len(evidence):
        raise NrasError(
            f"GPU set mismatch: {len(evidence)} evidence entries, {len(gpu_tokens)} tokens, {len(submods)} submods"
        )
    models = set()
    for name, tok in sorted(gpu_tokens.items()):
        digest = submods[name]
        try:
            algo, value = digest[1]
        except (TypeError, ValueError, IndexError):
            algo, value = None, None
        if algo != "SHA-256" or value != hashlib.sha256(str(tok).encode()).hexdigest():
            raise NrasError(f"{name}: token digest does not match the overall token")
        claims = verify_jwt(tok, jwks, now)
        check_gpu_claims(name, claims, nonce_hex)
        models.add(str(claims.get("hwmodel", "?")))
    return GpuResult(len(gpu_tokens), f"{len(gpu_tokens)} GPU(s) {'/'.join(sorted(models))}: "
                                      "signed by NVIDIA, nonce fresh, secure boot on, debug off, measurements match",
                     tuple(sorted(models)))

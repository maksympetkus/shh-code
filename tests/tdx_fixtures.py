"""Captured TDX evidence and fakes for the attestation building-block tests (no network).

The evidence (a TDX quote, its Intel collateral as Phala returned it, and NVIDIA NRAS tokens) was captured
from a NEAR-hosted enclave on 2026-10-06. It is used only because it is real, signed evidence for the shared
parsers and verifiers (tdx.parse_quote, dcap, nras), which the Tinfoil path uses for its TDX enclaves."""
from __future__ import annotations

import base64
import copy
import json
from pathlib import Path

import httpx
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature

FIX = Path(__file__).parent / "fixtures"
# All captured evidence was valid at this instant (NRAS tokens: iat 1791321813, exp +1h).
CAPTURE_TIME = 1791321900.0


def load(name: str):
    return json.loads((FIX / name).read_text())


def text(name: str) -> str:
    return (FIX / name).read_text()


def nonce() -> bytes:
    return bytes.fromhex(text("near_attestation.nonce").strip())


def attestation() -> dict:
    return copy.deepcopy(load("near_attestation.json"))


# --- signers we control -------------------------------------------------------------

def _b64url(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


class FakeNvidia:
    """A P-384 key with a JWKS, to mint NRAS-shaped tokens with chosen claims."""

    def __init__(self, kid: str = "test-kid") -> None:
        self.kid = kid
        self.key = ec.generate_private_key(ec.SECP384R1())
        n = self.key.public_key().public_numbers()
        self.jwks = {"keys": [{"kty": "EC", "crv": "P-384", "kid": kid,
                               "x": _b64url(n.x.to_bytes(48, "big")), "y": _b64url(n.y.to_bytes(48, "big"))}]}

    def token(self, claims: dict) -> str:
        h = _b64url(json.dumps({"alg": "ES384", "kid": self.kid}).encode())
        p = _b64url(json.dumps(claims).encode())
        r, s = decode_dss_signature(self.key.sign(f"{h}.{p}".encode(), ec.ECDSA(hashes.SHA384())))
        return f"{h}.{p}.{_b64url(r.to_bytes(48, 'big') + s.to_bytes(48, 'big'))}"

    def response(self, nonce_hex: str, gpus: int = 1, now: float = CAPTURE_TIME, **gpu_overrides) -> list:
        import hashlib

        base = {"iss": "https://nras.attestation.nvidia.com", "iat": int(now), "nbf": int(now),
                "exp": int(now) + 3600, "eat_nonce": nonce_hex}
        tokens = {}
        for i in range(gpus):
            c = dict(base, **{"x-nvidia-gpu-attestation-report-nonce-match": True,
                              "x-nvidia-gpu-attestation-report-signature-verified": True,
                              "secboot": True, "dbgstat": "disabled", "measres": "success", "hwmodel": "GH100"})
            c.update(gpu_overrides)
            tokens[f"GPU-{i}"] = self.token(c)
        overall = dict(base, **{"x-nvidia-overall-att-result": True,
                                "submods": {k: ["DIGEST", ["SHA-256", hashlib.sha256(t.encode()).hexdigest()]]
                                            for k, t in tokens.items()}})
        return [["JWT", self.token(overall)], tokens]


class Router:
    """httpx.MockTransport handler that dispatches on (method, host+path) and records requests."""

    def __init__(self) -> None:
        self.routes: dict[tuple[str, str], object] = {}
        self.requests: list[httpx.Request] = []

    def on(self, method: str, url_prefix: str, handler) -> Router:
        self.routes[(method, url_prefix)] = handler
        return self

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        url = f"{request.url.host}{request.url.path}"
        for (method, prefix), handler in self.routes.items():
            if request.method == method and url.startswith(prefix):
                resp = handler(request) if callable(handler) else handler
                if isinstance(resp, Exception):
                    raise resp
                return resp
        return httpx.Response(404, json={"error": f"no mock for {request.method} {url}"})

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self))

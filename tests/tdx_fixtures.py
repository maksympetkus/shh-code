"""Captured TDX evidence and fakes for the attestation building-block tests (no network).

The evidence (a TDX quote and NVIDIA NRAS tokens) was captured from a NEAR-hosted enclave on 2026-10-06. It is
used only because it is real, signed evidence for the shared parsers and verifiers (tdx.parse_quote, dcap,
nras), which the Tinfoil path uses for its TDX enclaves.

The DCAP collateral in fixtures/intel_pcs is what Intel's PCS (api.trustedservices.intel.com, v4) answered on
2026-12-01, bodies byte for byte and the issuer-chain headers as sent (URL-encoded): the TCB info for the quote's
FMSPC 90c06f000000 and for another TDX platform (50806f000000), the TDX QE identity, and both PCK CRLs. The root
CA CRL (IntelSGXRootCA.der) is Intel's, signed by the SGX root CA, valid 2026-02-26 to 2027-02-26; it was not
fetched from certificates.trustedservices.intel.com because that host was not yet allowed in the sandbox.
headers.json also holds the Content-Type each PCS answer came with (captured live on 2026-12-01; none came with a
Content-Encoding), and IntelPCS serves them; the root CA CRL's is not known yet (see fixtures/intel_pcs/README.md)."""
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
# The Intel collateral in fixtures/intel_pcs is valid at this instant (2026-12-01T12:00:00Z), and so is the quote.
PCS_TIME = 1796126400.0
PCS_FIX = FIX / "intel_pcs"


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


class IntelPCS:
    """httpx.MockTransport handler standing in for Intel's PCS and root CA CRL host, serving fixtures/intel_pcs.

    Any request to another host, or over plain HTTP, is refused with a connection error and recorded in
    `foreign`, so a test can assert that nothing ever left for anyone but Intel. `override[part]` (part: "tcb",
    "qe", "pckcrl", "root") replaces an answer with an httpx.Response, an exception to raise, or a callable taking
    the request and returning either."""

    HOSTS = frozenset({"api.trustedservices.intel.com", "certificates.trustedservices.intel.com"})

    def __init__(self) -> None:
        self.headers = json.loads((PCS_FIX / "headers.json").read_text())
        self.override: dict[str, object] = {}
        self.requests: list[httpx.Request] = []
        self.foreign: list[str] = []

    # TODO: the root CA CRL host was blocked when the PCS answers were captured, so its Content-Type is a guess
    # from the allowed set (dcap.CRL_TYPES); capture it into headers.json once the host is reachable
    ROOT_CRL_TYPE = "application/pkix-crl"

    def _file(self, name: str, headers: str | None = None, ctype: str = "application/json") -> httpx.Response:
        """A fixture file with the headers Intel sent with it (headers.json: issuer chain and Content-Type)."""
        path = PCS_FIX / name
        if not path.exists():
            return httpx.Response(404, json={"statusCode": 404, "message": "Resource not found"})
        h = dict(self.headers[headers]) if headers else {"Content-Type": ctype}
        return httpx.Response(200, content=path.read_bytes(), headers=h)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        url = request.url
        if url.scheme != "https" or url.host not in self.HOSTS:
            self.foreign.append(str(url))
            raise httpx.ConnectError(f"refused by the test transport: {url.host} is not an Intel host")
        self.requests.append(request)
        path, q = url.path, url.params
        if url.host == "certificates.trustedservices.intel.com":
            part, resp = "root", (self._file("IntelSGXRootCA.der", ctype=self.ROOT_CRL_TYPE)
                                  if path == "/IntelSGXRootCA.der" else self._file("missing"))
        elif path == "/tdx/certification/v4/tcb":
            fmspc = q.get("fmspc", "").lower()
            part, resp = "tcb", self._file(f"tcb_{fmspc}.json", "tcb" if fmspc == "90c06f000000" else "tcb_other")
        elif path == "/tdx/certification/v4/qe/identity":
            part, resp = "qe", self._file("qe_identity.json", "qe")
        elif path == "/sgx/certification/v4/pckcrl" and q.get("encoding") == "der" \
                and q.get("ca") in ("platform", "processor"):
            ca = q["ca"]
            part, resp = "pckcrl", self._file(f"pckcrl_{ca}.der", f"pckcrl_{ca}", "application/pkix-crl")
        else:
            part, resp = "", self._file("missing")
        if part in self.override:
            got = self.override[part]
            got = got(request) if callable(got) else got
            if isinstance(got, BaseException):
                raise got
            assert isinstance(got, httpx.Response)
            resp = got
        return resp

    def paths(self) -> list[str]:
        return [f"{r.url.host}{r.url.raw_path.decode()}" for r in self.requests]

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self), follow_redirects=False)

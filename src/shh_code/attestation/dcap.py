"""DCAP verification of a TDX quote, with collateral straight from Intel.

The collateral (TCB info, QE identity, the PCK and root CA CRLs, and their issuer chains) comes from Intel's
Provisioning Certification Service (PCS v4, api.trustedservices.intel.com) and, for the root CA CRL, from the
location Intel's SGX root certificate names (certificates.trustedservices.intel.com). Each piece is kept within its
own signed validity window and fetched again at most once a day while it is inside it (collateral.py), and a
snapshot of each ships with shh-code (bundled_collateral.py); a saved or bundled copy is checked exactly as a fresh
one is, on every use. Nothing else is asked: no third party sits in the TDX path, and Intel never sees the quote.
The requests carry only the platform type (FMSPC), which PCK CA issued the platform's certificate, and the CRL
encoding, read from the PCK certificate chain inside the quote; the headers are a fixed, generic set (no cookies,
keys or session data), and the request is built here rather than by the shared client, so none of its defaults
are merged in.

Every piece is checked here before dcap-qvl sees it, and dcap-qvl then checks it all again:
- each issuer chain is exactly [signing CA, Intel SGX Root CA], the root byte-equal to ROOT_CA_PEM (the same
  root dcap-qvl pins), the signing CA directly issued by it, both within their validity;
- the TCB info and QE identity signatures (ECDSA P-256 over the signed object exactly as sent) verify with the
  TCB signing key; the TCB info is TDX TCB info version 3 for the quote's FMSPC, the QE identity is the TD QE's,
  version 2, and both are within issueDate..nextUpdate;
- the PCK CRL is signed by the PCK CA its chain names (the one that issued the quote's PCK certificate), the root
  CA CRL by the pinned root, and both are within thisUpdate..nextUpdate.
- the TCB info and QE identity each carry an integer tcbEvaluationDataNumber; the lower of the two goes back in
  DcapResult, and the Tinfoil path refuses one below its floor (tinfoil.measurement), so superseded collateral
  that is still inside its window is not taken;
- revocation, here as well as in dcap-qvl: the quote's PCK certificate must not be on the PCK CRL, and neither
  the PCK CA nor the TCB signing certificates on the root CA CRL.
dcap-qvl then verifies the quote, its PCK chain and revocation against those CRLs, the signatures again, the FMSPC
and the TCB info and QE identity windows, against the pinned root (verify_with_root_ca), and with issuer chains
rebuilt here from the two certificates checked above, never the header text itself. Measured against dcap-qvl
0.7.0 on 2026-12-01: it refuses expired TCB info, QE identity and CRLs and future-dated TCB info and QE identity,
but accepts a CRL whose thisUpdate lies in the future, which the checks above catch. Measured again on
2026-12-01 with a test PKI of our own (tests/fake_intel.py): it refuses a revoked PCK certificate, PCK CA or TCB
signing certificate, a QE report whose MRSIGNER or ISVPRODID differs from the QE identity, and a QE identity
whose issuer chain does not reach the root or whose key did not sign it, but it does not check the signer's
name, which _chain does. Exactly dcap-qvl DCAP_QVL_VERSION is accepted (_require_dcap_qvl): a git+ install
ignores lock files, so the version is checked when it runs.

Any anomaly in an answer rejects the quote: a non-200 answer other than "unavailable" (netretry.unavailable), a
redirect (never followed), an unexpected content type or content encoding, a body over its size cap, JSON nested too
deeply, an issuer chain that does not parse or does not end at the pinned root, a missing, malformed, unsigned,
revoked or out-of-window piece, a TLS certificate that does not verify, or a missing dcap-qvl or one of another
version. Requests go only to the two Intel hosts, over HTTPS with normal certificate checks and the same proxy
settings as the other attestation lookups. When Intel does not answer, a saved copy inside its window is used; an
expired one only at the user's answer for this session (collateral.py), and then dcap-qvl is given the last second
at which every piece in use was valid, since it checks the windows itself.

The saved copies live in ~/.shh/state/collateral.json, except in --incognito and --sealed runs, which keep them in
memory only (collateral.py). Text taken from Intel's replies (or from the quote's own certificates) only appears
in error messages shown on screen, escaped and capped (_shown), and only after the signature that vouches for it
has verified. Each DcapError also carries `model_text`, the same message without any of that text; that is what a
tool result gets (backends.base model_text), so none of it reaches the model.
"""
from __future__ import annotations

import importlib.metadata
import json
import struct
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import httpx
from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature
from cryptography.x509.oid import NameOID

from .. import jsondepth, neterr
from . import collateral, netretry

PCS_HOST = "api.trustedservices.intel.com"
ROOT_CRL_HOST = "certificates.trustedservices.intel.com"
INTEL_HOSTS = frozenset({PCS_HOST, ROOT_CRL_HOST})
PCS = f"https://{PCS_HOST}"
TCB_URL = PCS + "/tdx/certification/v4/tcb?fmspc={fmspc}"
QE_IDENTITY_URL = PCS + "/tdx/certification/v4/qe/identity"
PCK_CRL_URL = PCS + "/sgx/certification/v4/pckcrl?ca={ca}&encoding=der"
# the CRL distribution point in Intel's SGX root CA certificate
ROOT_CA_CRL_URL = f"https://{ROOT_CRL_HOST}/IntelSGXRootCA.der"
TIMEOUT = 30.0
# the same fixed, generic User-Agent as shh-code's other plain fetches (web.localfetch.USER_AGENT)
HEADERS = {"User-Agent": "shh-code", "Accept-Encoding": "identity"}
JSON_TYPES = frozenset({"application/json"})
CRL_TYPES = frozenset({"application/pkix-crl", "application/x-pkcs7-crl", "application/x-x509-crl",
                       "application/octet-stream"})
# Intel serves the root CA CRL as the non-standard 'binary/octet-stream' (seen from a user's Mac on 2026-12-08).
# The content type is not a trust signal: the body is still DER-parsed, size-capped, issuer-pinned, checked
# against the pinned Intel root's signature and window-checked. The check only keeps out pages that are plainly
# something else, such as a captive portal's or a proxy's text/html.
ROOT_CRL_TYPES = CRL_TYPES | {"binary/octet-stream"}
# Size caps. Seen 2026-12-01: TCB info 5.7-8 KB, QE identity 0.6 KB, PCK CRLs 1-3.4 KB, root CA CRL 0.3 KB.
MAX_JSON = 256 * 1024
MAX_CRL = 1024 * 1024
MAX_HEADER = 16 * 1024

# Intel SGX Root CA (SHA-256 of the DER 44a0196b2b99f889b8e149e95b807a350e7424964399e885a7cbb8ccfab674d3),
# the root dcap-qvl pins too. Valid 2018-05-21 to 2049-12-31.
ROOT_CA_PEM = b"""-----BEGIN CERTIFICATE-----
MIICjzCCAjSgAwIBAgIUImUM1lqdNInzg7SVUr9QGzknBqwwCgYIKoZIzj0EAwIw
aDEaMBgGA1UEAwwRSW50ZWwgU0dYIFJvb3QgQ0ExGjAYBgNVBAoMEUludGVsIENv
cnBvcmF0aW9uMRQwEgYDVQQHDAtTYW50YSBDbGFyYTELMAkGA1UECAwCQ0ExCzAJ
BgNVBAYTAlVTMB4XDTE4MDUyMTEwNDUxMFoXDTQ5MTIzMTIzNTk1OVowaDEaMBgG
A1UEAwwRSW50ZWwgU0dYIFJvb3QgQ0ExGjAYBgNVBAoMEUludGVsIENvcnBvcmF0
aW9uMRQwEgYDVQQHDAtTYW50YSBDbGFyYTELMAkGA1UECAwCQ0ExCzAJBgNVBAYT
AlVTMFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAEC6nEwMDIYZOj/iPWsCzaEKi7
1OiOSLRFhWGjbnBVJfVnkY4u3IjkDYYL0MxO4mqsyYjlBalTVYxFP2sJBK5zlKOB
uzCBuDAfBgNVHSMEGDAWgBQiZQzWWp00ifODtJVSv1AbOScGrDBSBgNVHR8ESzBJ
MEegRaBDhkFodHRwczovL2NlcnRpZmljYXRlcy50cnVzdGVkc2VydmljZXMuaW50
ZWwuY29tL0ludGVsU0dYUm9vdENBLmRlcjAdBgNVHQ4EFgQUImUM1lqdNInzg7SV
Ur9QGzknBqwwDgYDVR0PAQH/BAQDAgEGMBIGA1UdEwEB/wQIMAYBAf8CAQEwCgYI
KoZIzj0EAwIDSQAwRgIhAOW/5QkR+S9CiSDcNoowLuPRLsWGf/Yi7GSX94BgwTwg
AiEA4J0lrHoMs+Xo5o/sX6O9QWxHRAvZUGOdRQ7cvqRXaqI=
-----END CERTIFICATE-----
"""
ROOT_CA = x509.load_pem_x509_certificate(ROOT_CA_PEM)
ROOT_CA_DER = ROOT_CA.public_bytes(serialization.Encoding.DER)
ROOT_CA_SHA256 = "44a0196b2b99f889b8e149e95b807a350e7424964399e885a7cbb8ccfab674d3"

# The issuer of the platform's PCK certificate decides which PCK CRL applies.
PCK_ISSUERS = {"Intel SGX PCK Platform CA": "platform", "Intel SGX PCK Processor CA": "processor"}
TCB_SIGNER = "Intel SGX TCB Signing"
# OIDs of Intel's SGX certificate extension and of the FMSPC inside it
SGX_EXTENSION = x509.ObjectIdentifier("1.2.840.113741.1.13.1")
_FMSPC_OID_DER = bytes.fromhex("060a2a864886f84d010d0104")  # 1.2.840.113741.1.13.1.4
TDX_TCB_INFO_VERSION = 3
TD_QE_IDENTITY_VERSION = 2
# the only dcap-qvl this code was measured against (see the module docstring and pyproject.toml)
DCAP_QVL_VERSION = "0.7.0"

# TCB statuses we accept. OutOfDate / Revoked platforms are rejected.
ACCEPTED_TCB = {"UpToDate", "SWHardeningNeeded", "ConfigurationNeeded", "ConfigurationAndSWHardeningNeeded"}


class DcapError(netretry.Unanswered, Exception):
    """str() is for the screen and may quote, escaped and capped, text from Intel's replies or the quote.
    `model_text` is the same failure without any of it, for anything the model reads."""

    def __init__(self, message: str, *, network: bool = False, model_text: str | None = None,
                 service: str | None = None, detail: str | None = None) -> None:
        super().__init__(message, network=network, service=service, detail=detail)
        self.model_text = message if model_text is None else model_text


@dataclass
class DcapResult:
    method: str  # "local dcap-qvl"
    status: str
    detail: str
    # the lower of the TCB info's and QE identity's tcbEvaluationDataNumber (tinfoil.measurement checks it)
    tcb_evaluation_data_number: int


def _shown(value: object, limit: int = 60) -> str:
    """Untrusted text (from a reply or the quote) for an error message: ASCII-escaped, quoted, capped."""
    s = str(value)
    cut = len(s) > limit
    return ascii(s[:limit]) + ("..." if cut else "")


def _short(e: BaseException) -> str:
    """An error on one line, with dcap-qvl's "Caused by:" detail (CrlExpired, ...) joined on; non-printable
    and non-ASCII characters escaped, capped."""
    lines = [ln.strip() for ln in str(e).splitlines() if ln.strip() and ln.strip() != "Caused by:"]
    text = ": ".join(lines) or type(e).__name__
    return ascii(text)[1:-1][:200]


# ---------------------------------------------------------------- what the quote says about its platform

def quote_pck_chain(quote: bytes) -> list[x509.Certificate]:
    """The PCK certificate chain in a v4 quote's certification data, leaf first, as the quote states it (not
    verified here: dcap-qvl does that)."""
    try:
        (sig_len,) = struct.unpack_from("<I", quote, 632)
        end = 636 + sig_len
        pos = 636 + 64 + 64  # ECDSA signature, attestation key
        ctype, size = struct.unpack_from("<HI", quote, pos)
        if ctype != 6 or pos + 6 + size > end:
            raise ValueError("no QE report certification data")
        pos += 6 + 384 + 64  # QE report, its signature
        (auth_len,) = struct.unpack_from("<H", quote, pos)
        pos += 2 + auth_len
        ctype, size = struct.unpack_from("<HI", quote, pos)
        pos += 6
        if ctype != 5 or pos + size > end:
            raise ValueError("no PCK certificate chain")
        return x509.load_pem_x509_certificates(quote[pos:pos + size])
    except (struct.error, ValueError, IndexError) as e:
        raise DcapError(f"the quote's PCK certificate chain could not be read ({_short(e)})",
                        model_text="the quote's PCK certificate chain could not be read") from None


def pck_platform(quote: bytes) -> tuple[str, str]:
    """(FMSPC as 12 lowercase hex digits, "platform" or "processor") from the PCK certificate chain in a v4
    quote's certification data. Nothing here is trusted yet: dcap-qvl verifies the chain later, and a quote
    that lies about its FMSPC or CA gets collateral that does not match it and is rejected. So the issuer's
    name, unverified, is not quoted in the error."""
    leaf = quote_pck_chain(quote)[0]
    issuers = leaf.issuer.get_attributes_for_oid(NameOID.COMMON_NAME)
    issuer = str(issuers[0].value) if len(issuers) == 1 else ""
    ca = PCK_ISSUERS.get(issuer)
    if ca is None:
        raise DcapError("the quote's PCK certificate names an issuer that is not an Intel PCK CA")
    try:
        ext = leaf.extensions.get_extension_for_oid(SGX_EXTENSION).value
        fmspc = _fmspc(ext.value if isinstance(ext, x509.UnrecognizedExtension) else b"")
    except (x509.ExtensionNotFound, ValueError, IndexError) as e:
        raise DcapError(f"the quote's PCK certificate has no readable FMSPC ({_short(e)})",
                        model_text="the quote's PCK certificate has no readable FMSPC") from None
    return fmspc.hex(), ca


_PPID_OID_DER = bytes.fromhex("060a2a864886f84d010d0101")  # 1.2.840.113741.1.13.1.1


def pck_ppid(quote: bytes) -> str:
    """The platform's PPID (16 bytes, lowercase hex) from the PCK certificate in a v4 quote: the key of Tinfoil's
    platform-endorsements v2 `machines` map for TDX. Only meaningful once dcap-qvl has verified the quote and its
    PCK chain, as verify_quote has by the time this is called."""
    leaf = quote_pck_chain(quote)[0]
    try:
        ext = leaf.extensions.get_extension_for_oid(SGX_EXTENSION).value
        return _sgx_field(ext.value if isinstance(ext, x509.UnrecognizedExtension) else b"", _PPID_OID_DER, 16).hex()
    except (x509.ExtensionNotFound, ValueError, IndexError) as e:
        raise DcapError(f"the quote's PCK certificate has no readable PPID ({_short(e)})",
                        model_text="the quote's PCK certificate has no readable PPID") from None


def _tlv(der: bytes, pos: int) -> tuple[int, int, int]:
    """(tag, start of value, end of value) of the DER element at pos."""
    tag, n = der[pos], der[pos + 1]
    pos += 2
    if n & 0x80:
        k = n & 0x7F
        if not 1 <= k <= 3:
            raise ValueError("bad DER length")
        n = int.from_bytes(der[pos:pos + k], "big")
        pos += k
    if pos + n > len(der):
        raise ValueError("truncated DER")
    return tag, pos, pos + n


def _fmspc(ext: bytes) -> bytes:
    return _sgx_field(ext, _FMSPC_OID_DER, 6)


def _sgx_field(ext: bytes, oid_der: bytes, size: int) -> bytes:
    """The OCTET STRING of `size` bytes under `oid_der` at the top level of Intel's SGX extension."""
    tag, pos, end = _tlv(ext, 0)
    if tag != 0x30:
        raise ValueError("SGX extension is not a SEQUENCE")
    while pos < end:
        tag, ipos, iend = _tlv(ext, pos)
        pos = iend
        if tag != 0x30:
            continue
        _, _, oend = _tlv(ext, ipos)
        if ext[ipos:oend] != oid_der:
            continue
        tag, vstart, vend = _tlv(ext, oend)
        if tag != 0x04 or vend - vstart != size:
            raise ValueError(f"SGX extension field is not {size} bytes")
        return ext[vstart:vend]
    raise ValueError("field not in the SGX extension")


# ---------------------------------------------------------------- fetching from Intel

@dataclass
class _Reply:
    body: bytes
    headers: httpx.Headers


def _get(url: str, http: httpx.Client, what: str, types: frozenset[str], cap: int) -> _Reply:
    """GET one piece of collateral: Intel's hosts only, HTTPS, no redirects, fixed headers, the body capped."""
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname or ""
    if parts.scheme != "https" or host not in INTEL_HOSTS or parts.port not in (None, 443) or parts.username:
        raise DcapError(f"refusing to fetch {what} from {_shown(host)}: only Intel's hosts are asked, over HTTPS")
    label = f"Intel PCS ({host})" if host == PCS_HOST else f"Intel ({host})"
    # how the user is told the host is not answering (netretry.Unanswered.service)
    service = (f"Intel's attestation service ({host})" if host == PCS_HOST
               else f"Intel's certificate service ({host})")

    if any(http.event_hooks.values()):  # nothing sets any today; if something ever does, it does not see these
        raise DcapError("the shared HTTP client has event hooks, and Intel's collateral is never fetched through them")

    def send() -> httpx.Response:
        # a bare Request: none of the shared client's headers or cookies are merged in (Client.send sends it
        # as is) and auth=None keeps its auth off, while its transport, proxy settings and certificate checks
        # still apply
        req = httpx.Request("GET", url, headers=HEADERS, extensions={"timeout": httpx.Timeout(TIMEOUT).as_dict()})
        return http.send(req, stream=True, follow_redirects=False, auth=None)

    try:
        r = netretry.fetch(send)
    except httpx.HTTPError as e:
        raise DcapError(neterr.unreachable(label, e), network=netretry.no_answer(e), service=service,
                        detail=neterr.unanswered(host, e)) from None
    try:
        if r.status_code != 200:
            raise DcapError(f"{label} returned HTTP {r.status_code} for {what}",
                            network=netretry.unavailable(r.status_code), service=service,
                            detail=f"HTTP {r.status_code}")
        ctype = r.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if ctype not in types:
            raise DcapError(f"{label} sent {what} as {_shown(ctype or 'no content type')}",
                            model_text=f"{label} sent {what} with an unexpected content type")
        if r.headers.get("content-encoding", "identity").strip().lower() != "identity":
            raise DcapError(f"{label} sent {what} with a content encoding we did not ask for")
        declared = r.headers.get("content-length")
        if declared is not None and (not declared.strip().isdigit() or int(declared) > cap):
            raise DcapError(f"{label} sent {what} larger than the {cap:,} byte limit")
        body = bytearray()
        try:
            for chunk in r.iter_bytes():  # identity only (checked above), so no decoding
                body += chunk
                if len(body) > cap:
                    raise DcapError(f"{label} sent {what} larger than the {cap:,} byte limit")
        except httpx.HTTPError as e:
            raise DcapError(neterr.unreachable(label, e), network=False) from None
        if not body:
            raise DcapError(f"{label} sent an empty {what}")
        return _Reply(bytes(body), r.headers)
    finally:
        r.close()


def _chain(reply: _Reply, header: str, what: str, now: float, signer: str) -> tuple[x509.Certificate,
                                                                                 x509.Certificate]:
    """The two certificates of an issuer-chain header, (signer, root), after checking that the chain is exactly
    [signer, the pinned Intel SGX Root CA], the signer issued by that root, both valid now, and only then that
    the signer has the expected name (so a name is never quoted before Intel's root has vouched for it)."""
    raw = reply.headers.get(header, "")
    if not raw or len(raw) > MAX_HEADER:
        raise DcapError(f"Intel PCS sent no usable {header} with the {what}")
    try:
        certs = x509.load_pem_x509_certificates(urllib.parse.unquote(raw, errors="strict").encode("ascii"))
    except (ValueError, UnicodeError):
        raise DcapError(f"the {header} sent with the {what} does not parse") from None
    if len(certs) != 2 or certs[1] != ROOT_CA:
        raise DcapError(f"the {header} sent with the {what} does not end at the pinned Intel SGX Root CA")
    leaf = certs[0]
    try:
        leaf.verify_directly_issued_by(ROOT_CA)
    except (ValueError, TypeError, InvalidSignature):
        raise DcapError(f"the {header} sent with the {what} is not issued by the Intel SGX Root CA") from None
    for c in certs:
        if not c.not_valid_before_utc.timestamp() <= now <= c.not_valid_after_utc.timestamp():
            raise DcapError(f"a certificate in the {header} sent with the {what} is not valid now")
    names = leaf.subject.get_attributes_for_oid(NameOID.COMMON_NAME)
    if len(names) != 1 or names[0].value != signer:
        raise DcapError(f"the {what} is signed by {_shown(names[0].value if names else '?')}, not {signer}",
                        model_text=f"the {what} is signed by an Intel certificate other than {signer}")
    return leaf, certs[1]


def _pem_chain(certs: tuple[x509.Certificate, x509.Certificate]) -> str:
    """An issuer chain for dcap-qvl, rebuilt from the checked signer and the pinned root."""
    return certs[0].public_bytes(serialization.Encoding.PEM).decode("ascii") + ROOT_CA_PEM.decode("ascii")


def _verify_sig(cert: x509.Certificate, signed: bytes, sig_hex: str, what: str) -> None:
    try:
        sig = bytes.fromhex(sig_hex)
        if len(sig) != 64:
            raise ValueError("not 64 bytes")
        key = cert.public_key()
        if not isinstance(key, ec.EllipticCurvePublicKey):
            raise ValueError("not an EC key")
        der = encode_dss_signature(int.from_bytes(sig[:32], "big"), int.from_bytes(sig[32:], "big"))
        key.verify(der, signed, ec.ECDSA(hashes.SHA256()))
    except (ValueError, InvalidSignature):
        raise DcapError(f"Intel's signature on the {what} does not verify") from None


def _signed_json(reply: _Reply, key: str, what: str) -> tuple[str, str, dict[str, Any]]:
    """(the signed object exactly as Intel sent it, its hex signature, the object parsed) from a body
    {"<key>": {...}, "signature": "..."}. The signature covers the object's bytes, so it is cut out of the
    body rather than serialized again."""
    try:
        text = reply.body.decode("utf-8")
        body = jsondepth.loads(text)
        raw = _top_level_raw(text, key)
    except (ValueError, RecursionError):  # incl. jsondepth.TooDeep and UnicodeDecodeError
        raise DcapError(f"Intel PCS sent a malformed {what}") from None
    body = body if isinstance(body, dict) else {}
    inner, sig = body.get(key), body.get("signature")
    if not isinstance(inner, dict) or not isinstance(sig, str) or not sig or raw is None:
        raise DcapError(f"Intel PCS sent a {what} without the signed {key!r} object or its signature")
    return raw, sig, inner


def _skip_ws(text: str, i: int) -> int:
    while i < len(text) and text[i] in " \t\r\n":
        i += 1
    return i


def _top_level_raw(text: str, key: str) -> str | None:
    """The source text of top-level member `key` of a JSON object (None if absent; ValueError on a repeat).
    Only called on text jsondepth.loads has already accepted."""
    dec = json.JSONDecoder()
    i = _skip_ws(text, 0)
    if text[i:i + 1] != "{":
        raise ValueError("not an object")
    i += 1
    found: str | None = None
    while True:
        i = _skip_ws(text, i)
        if text[i:i + 1] == "}":
            return found
        name, i = dec.raw_decode(text, i)
        i = _skip_ws(text, i)
        if text[i:i + 1] != ":":
            raise ValueError("expected ':'")
        start = i = _skip_ws(text, i + 1)
        _, i = dec.raw_decode(text, i)
        if name == key:
            if found is not None:
                raise ValueError(f"{key} appears twice")
            found = text[start:i]
        i = _skip_ws(text, i)
        if text[i:i + 1] == ",":
            i += 1
        elif text[i:i + 1] != "}":
            raise ValueError("expected ',' or '}'")


def _when(value: object, what: str) -> float:
    try:
        t = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if t.tzinfo is None:
            raise ValueError("no time zone")
        return t.timestamp()
    except ValueError:
        raise DcapError(f"the {what} has no valid date ({_shown(value, 40)})",
                        model_text=f"the {what} has no valid date") from None


def _evaluation(obj: dict[str, Any], what: str) -> int:
    """The tcbEvaluationDataNumber of a signed TCB info or QE identity: an integer, required."""
    n = obj.get("tcbEvaluationDataNumber")
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        raise DcapError(f"the {what} has no integer tcbEvaluationDataNumber")
    return n


def evaluation_number(collateral: dict[str, str]) -> int:
    """The lower tcbEvaluationDataNumber of the collateral's TCB info and QE identity (the signed objects)."""
    out = []
    for key, what in (("tcb_info", "TCB info"), ("qe_identity", "QE identity")):
        try:
            obj = jsondepth.loads(collateral[key])
        except (KeyError, ValueError, RecursionError):
            raise DcapError(f"the {what} is not usable JSON") from None
        out.append(_evaluation(obj if isinstance(obj, dict) else {}, what))
    return min(out)


def _window(issued: float, next_update: float, now: float, what: str) -> None:
    if now < issued:
        raise DcapError(f"the {what} is dated in the future (check this machine's clock)")
    if now >= next_update:
        raise DcapError(f"the {what} expired")


def _crl_signed(reply: _Reply, issuer: x509.Certificate, what: str) -> x509.CertificateRevocationList:
    """The CRL, after its signature verified with the issuer's key (checked first: nothing in an unsigned CRL is
    quoted) and its issuer name is the issuer's; it has a nextUpdate. Its window is checked by the caller."""
    try:
        crl = x509.load_der_x509_crl(reply.body)
    except ValueError:
        raise DcapError(f"Intel PCS sent a {what} that is not a DER CRL") from None
    pub = issuer.public_key()
    if not isinstance(pub, ec.EllipticCurvePublicKey) or not crl.is_signature_valid(pub):
        raise DcapError(f"Intel's signature on the {what} does not verify")
    if crl.issuer != issuer.subject:
        raise DcapError(f"the {what} names another issuer than the certificate whose key signed it")
    if crl.next_update_utc is None:
        raise DcapError(f"the {what} has no nextUpdate")
    return crl


def _revoked(crl: x509.CertificateRevocationList, cert: x509.Certificate, what: str, crl_name: str) -> None:
    if crl.get_revoked_certificate_by_serial_number(cert.serial_number) is not None:
        raise DcapError(f"{what} is revoked (its serial number is on Intel's {crl_name})")


# ---------------------------------------------------------------- the pieces, checked (collateral.py keeps them)

TCB_CHAIN, QE_CHAIN = "TCB-Info-Issuer-Chain", "SGX-Enclave-Identity-Issuer-Chain"
PCK_CHAIN = "SGX-PCK-CRL-Issuer-Chain"
QE_KEY, ROOT_CRL_KEY = "intel-qe-identity", "intel-root-crl"


def tcb_key(fmspc: str) -> str:
    return f"intel-tcb/{fmspc}"


def pck_crl_key(ca: str) -> str:
    return f"intel-pck-crl/{ca}"


def cap_of(key: str) -> int:
    """The largest body kept for a piece: the fetch cap of its kind."""
    return MAX_JSON if key.startswith("intel-tcb/") or key == QE_KEY else MAX_CRL


def _reply_of(copy: collateral.Copy, header: str) -> _Reply:
    return _Reply(copy.body, httpx.Headers({header: copy.chain} if copy.chain else {}))


def check_tcb(copy: collateral.Copy, fmspc: str, now: float) -> collateral.Checked:
    """TDX TCB info version 3 for `fmspc`, signed by Intel's TCB signing key under the pinned root; every check
    but its issueDate..nextUpdate window. value: (signed text, signature, issuer chain)."""
    reply = _reply_of(copy, TCB_CHAIN)
    raw, sig, tcb = _signed_json(reply, "tcbInfo", "TCB info")
    chain = _chain(reply, TCB_CHAIN, "TCB info", now, TCB_SIGNER)
    _verify_sig(chain[0], raw.encode(), sig, "TCB info")
    if tcb.get("id") != "TDX" or tcb.get("version") != TDX_TCB_INFO_VERSION:
        raise DcapError(f"Intel PCS sent TCB info {_shown(tcb.get('id'))} version {_shown(tcb.get('version'))}, "
                        f"not TDX version {TDX_TCB_INFO_VERSION}",
                        model_text=f"Intel PCS sent TCB info that is not TDX version {TDX_TCB_INFO_VERSION}")
    if str(tcb.get("fmspc", "")).lower() != fmspc:
        raise DcapError(f"Intel PCS sent TCB info for FMSPC {_shown(tcb.get('fmspc'))}, but the quote is from {fmspc}",
                        model_text=f"Intel PCS sent TCB info for another FMSPC than the quote's ({fmspc})")
    return collateral.Checked(_when(tcb.get("issueDate"), "TCB info"), _when(tcb.get("nextUpdate"), "TCB info"),
                              _evaluation(tcb, "TCB info"), (raw, sig, chain))


def check_qe(copy: collateral.Copy, now: float) -> collateral.Checked:
    """The TD QE identity, version 2, signed like the TCB info; every check but its window."""
    reply = _reply_of(copy, QE_CHAIN)
    raw, sig, qe = _signed_json(reply, "enclaveIdentity", "QE identity")
    chain = _chain(reply, QE_CHAIN, "QE identity", now, TCB_SIGNER)
    _verify_sig(chain[0], raw.encode(), sig, "QE identity")
    if qe.get("id") != "TD_QE" or qe.get("version") != TD_QE_IDENTITY_VERSION:
        raise DcapError(f"Intel PCS sent the QE identity {_shown(qe.get('id'))} version {_shown(qe.get('version'))}, "
                        f"not TD_QE version {TD_QE_IDENTITY_VERSION}",
                        model_text=f"Intel PCS sent a QE identity that is not TD_QE version {TD_QE_IDENTITY_VERSION}")
    return collateral.Checked(_when(qe.get("issueDate"), "QE identity"), _when(qe.get("nextUpdate"), "QE identity"),
                              _evaluation(qe, "QE identity"), (raw, sig, chain))


def check_pck_crl(copy: collateral.Copy, ca: str, now: float) -> collateral.Checked:
    """The PCK CRL of the `ca` ("platform"/"processor") PCK CA, signed by it under the pinned root; every check but
    its window. value: (the CRL, its issuer chain)."""
    pck_ca = next(name for name, kind in PCK_ISSUERS.items() if kind == ca)
    what = f"PCK CRL ({ca} CA)"
    reply = _reply_of(copy, PCK_CHAIN)
    chain = _chain(reply, PCK_CHAIN, what, now, pck_ca)
    crl = _crl_signed(reply, chain[0], what)
    return collateral.Checked(crl.last_update_utc.timestamp(), _next_update(crl), value=(crl, chain))


def check_root_crl(copy: collateral.Copy) -> collateral.Checked:
    """The SGX root CA CRL, signed by the pinned root; every check but its window."""
    crl = _crl_signed(_Reply(copy.body, httpx.Headers()), ROOT_CA, "root CA CRL")
    return collateral.Checked(crl.last_update_utc.timestamp(), _next_update(crl), value=crl)


def _next_update(crl: x509.CertificateRevocationList) -> float:
    end = crl.next_update_utc
    if end is None:  # _crl_signed refuses one without it
        raise DcapError("a CRL has no nextUpdate")
    return end.timestamp()


def check_copy(key: str, copy: collateral.Copy, now: float) -> collateral.Checked:
    """check_* for a piece named by its key (the bundled snapshot's tests and scripts/update_collateral_snapshot.py)."""
    if key.startswith("intel-tcb/"):
        return check_tcb(copy, key.split("/", 1)[1], now)
    if key == QE_KEY:
        return check_qe(copy, now)
    if key.startswith("intel-pck-crl/"):
        return check_pck_crl(copy, key.split("/", 1)[1], now)
    if key == ROOT_CRL_KEY:
        return check_root_crl(copy)
    raise DcapError(f"no such piece of Intel collateral: {_shown(key)}")


# what the user is told about each piece when it has expired and Intel is not answering (collateral.Stale)
def _stale_words(key: str) -> tuple[str, str, str]:
    if key.startswith("intel-tcb/"):
        return (f"Intel's TCB info for this enclave's platform (FMSPC {key.split('/', 1)[1]})",
                "a security update Intel has required since then wouldn't be enforced", "copy")
    if key == QE_KEY:
        return ("Intel's identity of its TDX quoting enclave",
                "a quoting enclave Intel has retired since then wouldn't be refused", "copy")
    if key.startswith("intel-pck-crl/"):
        return (f"Intel's revocation list for machine certificates ({key.split('/', 1)[1]} CA)",
                "a machine whose certificate Intel revoked since then wouldn't be caught", "list")
    return ("Intel's revocation list for its signing certificates",
            "a signing certificate Intel revoked since then wouldn't be caught", "list")


def _service(host: str) -> str:
    return (f"Intel's attestation service ({host})" if host == PCS_HOST
            else f"Intel's certificate service ({host})")


@dataclass
class _Pieces:
    fields: dict[str, str]  # QuoteCollateralV3
    evaluate_at: float  # the time dcap-qvl checks the windows at: now, or within an expired piece the user allowed
    stale: list[collateral.Stale]


def _gather(quote: bytes, http: httpx.Client, now: float, ask: Callable[[collateral.Stale], bool] | None,
            note: Callable[[str], None] | None) -> _Pieces:
    fmspc, ca = pck_platform(quote)
    pck_ca = next(name for name, kind in PCK_ISSUERS.items() if kind == ca)

    def piece(key: str, url: str, what: str, types: frozenset[str], header: str | None,
              check: Callable[[collateral.Copy], collateral.Checked]) -> collateral.Got:
        host = urllib.parse.urlsplit(url).hostname or ""

        def fetch() -> collateral.Copy:
            r = _get(url, http, what, types, cap_of(key))
            return collateral.Copy(r.body, r.headers.get(header, "") if header else "")

        def stale(end: float, e: BaseException) -> collateral.Stale:
            lead, risk, noun = _stale_words(key)
            return collateral.Stale(key, lead, "Intel", risk, noun, end, now,
                                    getattr(e, "service", None) or _service(host), getattr(e, "detail", None))

        return collateral.obtain(key, what=what, now=now, fetch=fetch, check=check,
                                 window=lambda c: _window(c.start, c.end, now, what), cap=cap_of(key), stale=stale,
                                 ask=ask, error=DcapError, note=note)

    tcb = piece(tcb_key(fmspc), TCB_URL.format(fmspc=fmspc), "TCB info", JSON_TYPES, TCB_CHAIN,
                lambda c: check_tcb(c, fmspc, now))
    qe = piece(QE_KEY, QE_IDENTITY_URL, "QE identity", JSON_TYPES, QE_CHAIN, lambda c: check_qe(c, now))
    pck = piece(pck_crl_key(ca), PCK_CRL_URL.format(ca=ca), f"PCK CRL ({ca} CA)", CRL_TYPES, PCK_CHAIN,
                lambda c: check_pck_crl(c, ca, now))
    root = piece(ROOT_CRL_KEY, ROOT_CA_CRL_URL, "root CA CRL", ROOT_CRL_TYPES, None, check_root_crl)
    got = ((tcb, "TCB info"), (qe, "QE identity"), (pck, f"PCK CRL ({ca} CA)"), (root, "root CA CRL"))
    # every piece in use is inside its window, unless it is an expired one the user allowed for this session
    for g, what in got:
        if g.stale is None:
            _window(g.checked.start, g.checked.end, now, what)
    tcb_raw, tcb_sig, tcb_chain = tcb.checked.value
    qe_raw, qe_sig, qe_chain = qe.checked.value
    pck_crl, crl_chain = pck.checked.value
    root_crl = root.checked.value

    # revocation, checked here too rather than left to dcap-qvl alone, and whatever the list's age
    quote_chain = quote_pck_chain(quote)
    _revoked(pck_crl, quote_chain[0], "the quote's PCK certificate", f"PCK CRL ({ca} CA)")
    _revoked(root_crl, crl_chain[0], f"the {pck_ca} certificate", "root CA CRL")
    if len(quote_chain) > 1:
        _revoked(root_crl, quote_chain[1], "the PCK CA certificate in the quote", "root CA CRL")
    _revoked(root_crl, tcb_chain[0], "the TCB signing certificate of the TCB info", "root CA CRL")
    _revoked(root_crl, qe_chain[0], "the TCB signing certificate of the QE identity", "root CA CRL")

    stale = [g.stale for g, _ in got if g.stale is not None]
    evaluate_at = now
    if stale:
        # dcap-qvl refuses any piece outside its window at the time it is given, so it is given the last second
        # every piece in use is valid at; with an allowed expired piece that is just before it expired
        evaluate_at = min(g.checked.end for g, _ in got) - 1
        if evaluate_at < max(g.checked.start for g, _ in got):
            first = stale[0]
            raise DcapError("Intel's saved collateral has expired and its pieces no longer share a time when all "
                            "are valid", network=True, service=first.service, detail=first.detail)
    return _Pieces({
        "pck_crl_issuer_chain": _pem_chain(crl_chain),
        "root_ca_crl": root.copy.body.hex(),
        "pck_crl": pck.copy.body.hex(),
        "tcb_info_issuer_chain": _pem_chain(tcb_chain),
        "tcb_info": tcb_raw,
        "tcb_info_signature": tcb_sig,
        "qe_identity_issuer_chain": _pem_chain(qe_chain),
        "qe_identity": qe_raw,
        "qe_identity_signature": qe_sig,
    }, evaluate_at, stale)


def fetch_collateral(quote: bytes, http: httpx.Client, now: float, *,
                     ask: Callable[[collateral.Stale], bool] | None = None,
                     note: Callable[[str], None] | None = None) -> dict[str, str]:
    """The QuoteCollateralV3 fields for this quote, from Intel or a saved copy, and checked (see the module
    docstring)."""
    return _gather(quote, http, now, ask, note).fields


# ---------------------------------------------------------------- local verification

def _local(quote: bytes, collateral: dict[str, str], now: int, root_der: bytes = ROOT_CA_DER) -> DcapResult:
    """dcap-qvl's verdict on the quote against this collateral, trusting only `root_der` (the pinned Intel SGX
    root; tests pass the root of their own PKI)."""
    import dcap_qvl  # imported lazily; verify_quote has already refused to go on without it

    try:
        coll = dcap_qvl.QuoteCollateralV3.from_json(json.dumps(collateral))
        report = dcap_qvl.verify_with_root_ca(quote, coll, root_der, int(now))
        js = json.loads(report.to_json())
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as e:  # noqa: BLE001 - dcap-qvl raises ValueError; a pyo3 panic is a BaseException
        # Measured against the fixtures: bad quote signature, edited or unsigned collateral, expired or
        # future-dated TCB info and QE identity, expired CRLs, a CRL of the other PCK CA, a TCB info for another
        # FMSPC, truncated quotes and malformed collateral JSON all raise ValueError.
        raise DcapError(f"dcap-qvl rejected the quote: {_short(e)}", model_text="dcap-qvl rejected the quote") from None
    evaluation = evaluation_number(collateral)
    status = js.get("status", "")
    if status not in ACCEPTED_TCB:
        raise DcapError(f"TCB status {_shown(status)} is not acceptable "
                        f"(advisories {_shown(js.get('advisory_ids'), 120)})",
                        model_text="the platform's TCB status is not acceptable")
    td = (js.get("report") or {}).get("TD10") or (js.get("report") or {}).get("TD15") or {}
    if str(td.get("report_data", "")).lower() != quote[48 + 520:48 + 584].hex():
        raise DcapError("dcap-qvl report_data differs from the parsed quote")
    adv = [a for a in (js.get("advisory_ids") or []) if isinstance(a, str)]
    shown = ", ".join(a if a.replace("-", "").isalnum() and len(a) <= 20 else _shown(a, 20) for a in adv[:20])
    return DcapResult("local dcap-qvl", status,
                      f"TCB {status}" + (f", advisories [{shown}{', ...' if len(adv) > 20 else ''}]" if adv else "")
                      + f", TCB evaluation {evaluation}", evaluation)


def _require_dcap_qvl() -> None:
    """dcap-qvl, importable and exactly DCAP_QVL_VERSION. pyproject.toml pins it, but a git+ install ignores
    lock files and an existing environment may hold another version, so it is checked here, every time."""
    try:
        found = importlib.metadata.version("dcap-qvl")
    except importlib.metadata.PackageNotFoundError:
        found = None
    if found is not None and found != DCAP_QVL_VERSION:
        raise DcapError(f"dcap-qvl {_shown(found, 30)} is installed, but this shh-code was checked against "
                        f"dcap-qvl {DCAP_QVL_VERSION} exactly; reinstall shh-code to get it",
                        model_text=f"the installed dcap-qvl is not version {DCAP_QVL_VERSION}")
    try:
        import dcap_qvl  # noqa: F401
    except ImportError:
        found = None
    if found is None:
        raise DcapError("dcap-qvl is not installed (or its version cannot be read), and this backend never accepts "
                        "a remote verdict")


def verify_quote(quote: bytes, http: httpx.Client, now: float, *,
                 ask: Callable[[collateral.Stale], bool] | None = None, note: Callable[[str], None] | None = None,
                 stale_used: list[collateral.Stale] | None = None) -> DcapResult:
    """Verify a TDX quote locally with dcap-qvl against Intel's collateral (collateral.py: a copy inside its window,
    or fetched just now). A missing dcap-qvl, or one of another version, is a hard failure: there is no remote
    verdict to fall back on. `ask`: asked about an expired piece while Intel is not answering; `stale_used` is
    told each one the user allowed."""
    _require_dcap_qvl()
    pieces = _gather(quote, http, now, ask, note)
    if stale_used is not None:
        stale_used.extend(pieces.stale)
    return _local(quote, pieces.fields, int(pieces.evaluate_at))

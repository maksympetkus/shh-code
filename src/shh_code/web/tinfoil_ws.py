"""Web search and fetch through Tinfoil's websearch enclave, attested before it gets anything.

The enclave (websearch.tinfoil.sh, code from github.com/tinfoilsh/confidential-websearch) is an MCP
server with two tools, search and fetch, which it serves through Exa with its own key. We talk to it
directly, never through Tinfoil's router, and only after its attestation passed the same verifier as
the model enclaves (attestation/tinfoil.py) with a fresh nonce:

  - genuine AMD SEV-SNP report or Intel TDX quote, debug off, Tinfoil's signed platform policy;
  - REPORT_DATA binds our nonce, the enclave's TLS key fingerprint and HPKE key;
  - the measured code is the latest Sigstore-signed release of tinfoilsh/confidential-websearch;
  - CPU-only policy: no GPU evidence at all, and the signed release's vm_shape says gpus: 0
    (ModelSpec(cpu_only=True); model specs still require at least one GPU).

Every request then goes over a connection whose TLS key must be the attested one (checked in the
handshake, before a byte is written, and again on the response's connection) and is sealed with
EHBP to the attested HPKE key; every response body must open under keys derived from that request.
The enclave's front end (Tinfoil's shim) wraps /mcp in EHBP the same way it wraps a model's chat
endpoint, so EHBP is used, not just the pin.

Each tools/call carries X-Tinfoil-Tool-PII-Check: true and X-Tinfoil-Tool-Injection-Check: true
(internal/server/handlers.go in confidential-websearch). An explicit injection-check value also
switches off the server's popularity skip, so results from top-ranked domains are screened too.
"""
from __future__ import annotations

import functools
import json
import os
import re
import threading
import time
from collections.abc import Callable

import httpx

from .. import ehbp, jsondepth, neterr, tlspin
from ..attestation import collateral, ghcache, netretry, provenance, releasefloor, tinfoil as tfa
from ..keyfile import remember_secret
from .htmltext import clean_untrusted
from .mcp import McpClient, McpError, tool_structured, tool_text
from .types import EnclaveSummary, EnclaveUnverified, FetchedPage, SearchHit, WebBlocked, WebError

REPO = "tinfoilsh/confidential-websearch"
SPEC = tfa.ModelSpec("websearch", REPO, gpus=0, cpu_only=True, config_profile="websearch")
DEFAULT_HOST = "websearch.tinfoil.sh"
MCP_PATH = "/mcp"
# Header names and accepted values ("true"/"1"/"false"/"0", anything else falls back to the server default)
# from internal/server/handlers.go (resolveSafetyFlag, resolveInjectionCheck) at v0.5.13.
PII_HEADER = "X-Tinfoil-Tool-PII-Check"
INJECTION_HEADER = "X-Tinfoil-Tool-Injection-Check"
SAFETY_HEADERS = {PII_HEADER: "true", INJECTION_HEADER: "true"}
BLOCKED_BY_FILTER = "content blocked by safety filters"  # internal/tools/service.go blockedContentError
MAX_RESULTS = 30
MAX_QUERY_CHARS = 1000
MAX_PAGE_CHARS = 200_000
MAX_SNIPPET_CHARS = 4000
MAX_BODY_BYTES = 8 * 1024 * 1024
MAX_ATTESTATION_BYTES = 4 * 1024 * 1024  # the document is tens of KB (certificates, quotes, GPU evidence)
ATTESTATION_TIMEOUT = 60.0              # per read, and as the deadline for the whole download
SEARCH_OPTIONS = frozenset({"user_location_country", "allowed_domains", "excluded_domains", "content_mode",
                            "max_content_chars", "category", "start_published_date", "end_published_date",
                            "max_age_hours"})
_HOST_RE = re.compile(r"^[a-z0-9]([a-z0-9-]{0,62})(\.[a-z0-9]([a-z0-9-]{0,62}))+$")

HttpFactory = Callable[[str, "str | None"], httpx.Client]


class ResponseUnverified(WebError):
    """A reply from the enclave failed EHBP or TLS-pin checks; it was discarded and the session dropped."""

    kind = "enclave reply unverified"


def _default_http_factory(host: str, fingerprint: str | None) -> httpx.Client:
    """fingerprint None: the client for attestation and collateral lookups; otherwise one pinned to it."""
    if fingerprint is None:
        return httpx.Client(timeout=httpx.Timeout(120.0, connect=15.0), follow_redirects=False)
    client, _ = tlspin.pinned_client(host, fingerprint, timeout=httpx.Timeout(120.0, connect=15.0))
    return client


class _SealedTransport(httpx.BaseTransport):
    """Seals each request body with EHBP to the attested key, sends it on the pinned client and opens the reply.

    A reply that is not EHBP-framed, fails to open, or arrives on a connection without the attested TLS key
    raises ResponseUnverified; the caller never sees its bytes."""

    def __init__(self, pinned: httpx.Client, verified: tfa.Verified) -> None:
        self._pinned = pinned
        self._v = verified

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.scheme != "https" or request.url.host != self._v.host:
            raise ResponseUnverified(f"refusing to send to {request.url.host}: only {self._v.host} is attested")
        try:
            ctx = ehbp.encrypt_request(bytes.fromhex(self._v.hpke_key), request.read())
        except ehbp.EhbpError as e:
            raise ResponseUnverified(f"could not encrypt the request to the attested key: {e}") from None
        skip = {"content-length", "accept-encoding", "host", "transfer-encoding"}
        headers = [(k, v) for k, v in request.headers.multi_items() if k.lower() not in skip]
        headers += list(ctx.headers.items()) + [("Accept-Encoding", "identity")]
        out = self._pinned.build_request(request.method, request.url, headers=headers, content=ctx.body)
        try:
            r = self._pinned.send(out, stream=True)
        except tlspin.TlsPinError as e:
            raise EnclaveUnverified(f"TLS pin to the attested key failed, nothing was sent: {e}") from None
        try:
            self._check_pin(r)
            nonces = r.headers.get_list(ehbp.RESPONSE_NONCE_HEADER)
            raw = bytearray()
            for piece in r.iter_raw():
                raw += piece
                if len(raw) > MAX_BODY_BYTES:
                    # unverified like any other bad reply: discarded, and the session is dropped
                    raise ResponseUnverified("the enclave's reply is larger than 8 MiB", kind="too large")
        except httpx.HTTPError as e:
            raise ResponseUnverified(f"the reply from {self._v.host} broke off ({type(e).__name__})") from None
        finally:
            r.close()
        status = r.status_code
        if not nonces:
            if status in (401, 403):
                # Refused without EHBP: the API key was rejected, or the enclave no longer holds the HPKE key we
                # sealed to. The status came over the connection pinned to the attested key, but either way the
                # session is no good: ResponseUnverified makes the caller drop it, so the next call attests again.
                raise ResponseUnverified(f"the attested websearch enclave answered HTTP {status} without EHBP sealing: "
                                         "either the API key was rejected (check TINFOIL_API_KEY) or the enclave's "
                                         "HPKE key changed. The session was dropped; the next call attests again",
                                         kind="API key rejected or enclave key changed")
            if status == 202 and not raw and _is_notification(request):
                # MCP (Streamable HTTP) answers a JSON-RPC notification with 202 Accepted and no body, and the
                # shim may pass that through unsealed. It carries no content, and the client ignores everything
                # but the status (the notification asked for no reply); it came over the pinned connection.
                # Any other unsealed reply, a 2xx included, is refused.
                plain = b""
            else:
                raise ResponseUnverified(f"HTTP {status} reply from {self._v.host} is not EHBP-authenticated")
        else:
            if len(nonces) > 1:
                raise ResponseUnverified("reply carries more than one Ehbp-Response-Nonce header")
            try:
                dec = ctx.response_decryptor(nonces[0])
                plain = b"".join(dec.push(bytes(raw)))
                dec.finish()
            except ehbp.EhbpError as e:
                raise ResponseUnverified(f"HTTP {status} reply failed EHBP authentication: {e}") from None
        drop = {"content-length", "content-encoding", "transfer-encoding", ehbp.RESPONSE_NONCE_HEADER.lower()}
        keep = [(k, v) for k, v in r.headers.multi_items() if k.lower() not in drop]
        return httpx.Response(status, headers=keep, content=plain, request=request)

    def _check_pin(self, r: httpx.Response) -> None:
        stream = r.extensions.get("network_stream")
        try:
            fp = tlspin.peer_fingerprint(stream)
        except tlspin.TlsPinError as e:
            raise ResponseUnverified(f"TLS check on the reply's connection failed: {e}") from None
        if fp != self._v.tls_fingerprint:
            raise ResponseUnverified("the reply arrived on a TLS connection with a key other than the attested one")
        if tlspin.pinned_fingerprint(stream) != self._v.tls_fingerprint:
            raise ResponseUnverified("the request's connection was not pinned to the attested key in its handshake")

    def close(self) -> None:
        self._pinned.close()


def _get_capped(http: httpx.Client, url: str, params: dict) -> httpx.Response:
    """GET, streamed and read raw with at most MAX_ATTESTATION_BYTES decoded and ATTESTATION_TIMEOUT as an
    overall deadline; the reply comes back fully read (body only, nothing left to decode). WebError when too
    large or too slow."""
    from .localfetch import read_capped

    req = http.build_request("GET", url, params=params, headers={"Accept-Encoding": "identity"},
                             timeout=ATTESTATION_TIMEOUT)
    deadline = time.monotonic() + ATTESTATION_TIMEOUT
    r = http.send(req, stream=True)
    try:
        body = read_capped(r, MAX_ATTESTATION_BYTES, deadline=deadline, what="the attestation document")
    finally:
        r.close()
    return httpx.Response(r.status_code, content=body, request=req)


def _is_notification(request: httpx.Request) -> bool:
    """True when the request is a JSON-RPC notification (a method and no id), which needs no reply."""
    try:
        msg = json.loads(request.content)
    except ValueError:
        return False
    return isinstance(msg, dict) and "id" not in msg and isinstance(msg.get("method"), str) \
        and msg["method"].startswith("notifications/")


class WebsearchEnclave:
    """Search and fetch through the attested Tinfoil websearch enclave. Fail closed: no verified enclave, no call."""

    def __init__(self, api_key: str, *, host: str = DEFAULT_HOST, services=None,
                 http_factory: HttpFactory | None = None, nonce_source: Callable[[int], bytes] | None = None,
                 clock: Callable[[], float] | None = None, incognito: bool = False,
                 withdrawn: Callable[[tfa.Withdrawn], bool] | None = None,
                 stale: Callable[[collateral.Stale], bool] | None = None) -> None:
        if not api_key or not isinstance(api_key, str):
            raise ValueError("a Tinfoil API key is required")
        host = host.lower().rstrip(".")
        if not _HOST_RE.match(host):
            raise ValueError(f"{host!r} is not a host name")
        remember_secret(api_key)
        self._key = api_key
        self.host = host
        self._services = services  # Services, or a callable(http) -> Services; None builds the real ones
        self._http_factory = http_factory or _default_http_factory
        self._nonce = nonce_source or os.urandom
        self._clock = clock or time.time
        # incognito: Sigstore's trust root (the only thing attestation would write to disk) goes to a temporary
        # directory deleted at exit, as for the model enclaves (backends/tinfoil.py)
        self.incognito = incognito
        # asked whether to continue with a withdrawn release (the backend's WithdrawnPolicy.decide, so the
        # question works as it does for the model enclaves); None refuses every withdrawn release
        self._withdrawn = withdrawn
        # asked whether expired revocation data may be used while its issuer is down (collateral.py; the backend's
        # WithdrawnPolicy.decide_stale); None refuses it
        self._stale = stale
        # rollback floors survive this run (attestation/releasefloor.py); incognito reads earlier runs' floors
        # but writes nothing
        releasefloor.persist(write=not incognito)
        ghcache.enable(disk=not incognito)  # GitHub release lookups, shared with the model backends
        collateral.enable(disk=not incognito)  # AMD's and Intel's revocation and TCB data, likewise
        self._lock = threading.RLock()
        self._attested_at: float | None = None
        self._plain: httpx.Client | None = None
        self._mcp: McpClient | None = None
        self._sealed: httpx.Client | None = None
        self._summary: EnclaveSummary | None = None
        self.checks: list = []
        # what the enclave said about PII filtering of the last search (pii_checked, pii_masked,
        # redacted_query, pii_redactions); shown to the user by the tool layer
        self.last_search: dict = {}

    # --- attestation ---------------------------------------------------------------------------

    def _make_services(self, http: httpx.Client) -> tfa.Services:
        if self._services is None:
            if not self.incognito:
                svc = tfa.Services(http=http, now=self._clock)
            else:
                tuf_dir = provenance.ephemeral_trust_dir()
                dsse = functools.partial(provenance.sigstore_verify_dsse, tuf_dir=tuf_dir)
                svc = tfa.Services(http=http, now=self._clock, dsse=dsse,
                                   trusted_root=functools.partial(provenance.sigstore_trusted_root, tuf_dir=tuf_dir))
        elif isinstance(self._services, tfa.Services):
            svc = self._services
        else:
            svc = self._services(http)
        if svc is not None and svc.withdrawn is None:
            svc.withdrawn = self._withdrawn
        if svc is not None and svc.stale is None:
            svc.stale = self._stale
        return svc

    def verify(self) -> EnclaveSummary:
        """Attest the enclave with a fresh nonce (cached after success for up to SESSION_TTL_SECONDS, then attested
        again). Raises EnclaveUnverified."""
        with self._lock:
            if self._summary is not None and self._attested_at is not None \
                    and self._clock() - self._attested_at < tfa.SESSION_TTL_SECONDS:
                return self._summary
            self._drop()
            try:
                return self._verify()
            except EnclaveUnverified:
                self._drop()
                raise
            except Exception as e:  # noqa: BLE001 - anything unexpected while attesting fails closed
                self._drop()
                raise EnclaveUnverified(f"could not verify the websearch enclave at {self.host} "
                                        f"({type(e).__name__})") from None

    def _verify(self) -> EnclaveSummary:
        if self._plain is None:
            self._plain = self._http_factory(self.host, None)
        plain = self._plain
        nonce = self._nonce(32)
        if len(nonce) != 32:
            raise EnclaveUnverified("nonce source must return 32 bytes")
        url = f"https://{self.host}/.well-known/tinfoil-attestation"
        try:
            r = netretry.fetch(lambda: _get_capped(plain, url, {"nonce": nonce.hex()}))
        except httpx.HTTPError as e:
            raise EnclaveUnverified(f"could not fetch the attestation of {self.host} ({neterr.reason(e)})") from None
        except WebError as e:
            raise EnclaveUnverified(f"could not fetch the attestation of {self.host}: {e}") from None
        if r.status_code != 200:
            raise EnclaveUnverified(f"{self.host} answered the attestation request with HTTP {r.status_code}")
        try:
            doc = jsondepth.loads(r.content)
        except (ValueError, RecursionError):
            raise EnclaveUnverified(f"{self.host} returned an attestation document that is not JSON") from None
        if not isinstance(doc, dict):
            raise EnclaveUnverified(f"{self.host} returned an attestation document that is not a JSON object")
        try:
            v = tfa.verify_document(doc, nonce, self.host, SPEC, self._make_services(plain))
        except tfa.AttestationFailed as e:
            self.checks = list(e.checks)
            raise EnclaveUnverified(str(e)) from None
        if v.gpus != 0 or v.repo != REPO or v.host != self.host:
            raise EnclaveUnverified("verified enclave does not match the websearch policy")
        pinned = self._http_factory(self.host, v.tls_fingerprint)
        self._sealed = httpx.Client(transport=_SealedTransport(pinned, v), trust_env=False,
                                    follow_redirects=False, timeout=httpx.Timeout(120.0, connect=15.0))
        self._mcp = McpClient(self._sealed, f"https://{self.host}{MCP_PATH}",
                              headers={"Authorization": f"Bearer {self._key}", **SAFETY_HEADERS})
        self.checks = list(v.checks)
        notes = [f"{c.name}: {c.detail}" for c in v.checks]
        if v.freshness_via_proxy:
            notes.append("latest-release lookup answered by Tinfoil's GitHub proxy (api.github.com unavailable)")
        self._summary = EnclaveSummary(host=self.host, repo=v.repo, tag=v.tag, platform=v.platform,
                                       platform_detail=v.platform_detail, measurement=v.measurement,
                                       tls_fingerprint=v.tls_fingerprint, ehbp=True, gpus=0, notes=tuple(notes),
                                       release_grace="; ".join(v.grace),
                                       release_withdrawn="; ".join(v.withdrawn))
        self._attested_at = self._clock()
        return self._summary

    def _drop(self) -> None:
        """Forget the verified session; the next call attests again from scratch."""
        self._summary = None
        self._attested_at = None
        self._mcp = None
        if self._sealed is not None:
            try:
                self._sealed.close()
            except Exception:  # noqa: BLE001
                pass
            self._sealed = None

    # --- tools ---------------------------------------------------------------------------------

    def _call(self, tool: str, arguments: dict) -> dict:
        with self._lock:
            self.verify()
            mcp = self._mcp
            if mcp is None:  # verify() opens it or raises; fail closed all the same
                raise EnclaveUnverified(f"no attested websearch session is open at {self.host}")
            try:
                result = mcp.call_tool(tool, arguments)
            except (ResponseUnverified, EnclaveUnverified):
                self._drop()
                raise
            except McpError as e:
                if e.status == 404:  # session gone: start a new one next time, attested afresh
                    self._drop()
                raise WebError(f"Tinfoil websearch: {e}", kind=e.kind) from None
        return result

    def search(self, query: str, max_results: int = 8, **opts) -> list[SearchHit]:
        query = (query or "").strip()
        if not query:
            raise WebError("empty search query")
        if len(query) > MAX_QUERY_CHARS:
            raise WebError(f"search query longer than {MAX_QUERY_CHARS} characters")
        if isinstance(max_results, bool) or not isinstance(max_results, int) or not 1 <= max_results <= MAX_RESULTS:
            raise WebError(f"max_results must be between 1 and {MAX_RESULTS}")
        unknown = set(opts) - SEARCH_OPTIONS
        if unknown:
            raise WebError(f"unknown search option(s): {', '.join(sorted(unknown))}")
        args = {"query": query, "max_results": max_results, **{k: v for k, v in opts.items() if v is not None}}
        result = self._call("search", args)
        self.last_search = {}
        if result.get("isError"):
            msg = tool_text(result).strip()[:300] or "unknown error"
            raise WebError(f"Tinfoil websearch could not search: {msg}. The enclave reports a failed PII check "
                           "the same way as a search provider failure; either way no results came back, and if "
                           "the PII check failed the query never reached the provider")
        data = tool_structured(result)
        if data is None:
            raise WebError("Tinfoil websearch returned a search result without structured content")
        if data.get("pii_checked") is not True:
            raise WebError("Tinfoil websearch did not confirm that the PII check ran on the query; results discarded")
        redactions, redacted = data.get("pii_redactions"), data.get("redacted_query")
        if not isinstance(redactions, list):
            redactions = []
        self.last_search = {"pii_checked": True, "pii_masked": bool(data.get("pii_masked")),
                            "redacted_query": redacted if isinstance(redacted, str) else None,
                            "pii_redactions": [r for r in redactions if isinstance(r, dict)]}
        rows = data.get("results") or []
        if not isinstance(rows, list):
            raise WebError("Tinfoil websearch returned a malformed result list")
        hits = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            url = row.get("url")
            if not isinstance(url, str) or not re.match(r"^https?://", url, re.IGNORECASE):
                continue
            title, content = row.get("title"), row.get("content")
            title = clean_untrusted(title) if isinstance(title, str) else ""
            snippet = clean_untrusted(content) if isinstance(content, str) else ""
            hits.append(SearchHit(title=title.strip()[:500] or url, url=url,
                                  snippet=snippet.strip()[:MAX_SNIPPET_CHARS]))
        return hits[:max_results]

    def fetch(self, url: str) -> FetchedPage:
        try:
            u = httpx.URL(url)
        except (httpx.InvalidURL, ValueError, TypeError):
            raise WebBlocked("not a valid URL") from None
        if u.scheme not in ("http", "https") or not u.host:
            raise WebBlocked("only http(s) URLs can be fetched")
        if u.userinfo:
            raise WebBlocked("URLs with a user name or password are refused")
        result = self._call("fetch", {"urls": [url]})
        if result.get("isError"):
            raise WebError("Tinfoil websearch could not fetch the page: "
                           f"{tool_text(result).strip()[:300] or 'unknown error'}")
        data = tool_structured(result)
        if data is None:
            raise WebError("Tinfoil websearch returned a fetch result without structured content")
        rows = ([r for r in (data.get("results") or []) if isinstance(r, dict)]
                if isinstance(data.get("results"), list) else [])
        row = next((r for r in rows if r.get("url") == url), rows[0] if len(rows) == 1 else None)
        if row is None:
            pages = ([p for p in (data.get("pages") or []) if isinstance(p, dict)]
                     if isinstance(data.get("pages"), list) else [])
            page = next((p for p in pages if p.get("url") == url), pages[0] if len(pages) == 1 else None)
            if page is None:
                raise WebError("Tinfoil websearch returned no result for this URL")
            row = {"url": page.get("url"), "status": "completed", "content": page.get("content")}
        status, content = row.get("status"), row.get("content")
        if status != "completed" or not isinstance(content, str) or not content:
            error = row.get("error")
            if not isinstance(error, str):
                error = ""
            if error.strip().lower() == BLOCKED_BY_FILTER:
                raise WebError("Tinfoil's prompt-injection filter blocked this page; its content was withheld",
                               kind="blocked by Tinfoil's injection filter")
            raise WebError(f"Tinfoil websearch could not fetch the page{': ' + error[:300] if error else ''}")
        final = row.get("url")
        if not isinstance(final, str):
            final = url
        truncated = len(content) > MAX_PAGE_CHARS
        return FetchedPage(url=url, final_url=final, content_type="text/markdown", text=content[:MAX_PAGE_CHARS],
                           links=(), truncated=truncated)

    def close(self) -> None:
        with self._lock:
            self._drop()
            if self._plain is not None:
                self._plain.close()
                self._plain = None

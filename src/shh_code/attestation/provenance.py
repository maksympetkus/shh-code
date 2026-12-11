"""Code provenance for Tinfoil enclaves: Sigstore bundles and the repo's latest GitHub release.

A Tinfoil enclave publishes, inside its attestation document, the Sigstore bundle that GitHub
Actions produced when the enclave's config repo cut a release. verify_bundle() checks it with
sigstore-python against the public-good Sigstore trust root (Fulcio certificate chain, Rekor
transparency-log inclusion, DSSE signature) and against an identity policy: the certificate must
come from GitHub's OIDC issuer for a workflow in exactly the expected repository, run on the
expected release tag. The signed in-toto statement then yields the reference measurements.

latest_release() asks api.github.com for the repo's latest release, and line_releases() for every stable
release of a release line, so attestation can tell whether the release an enclave runs is the latest, an
older one still listed, or one that is no longer listed. Only when GitHub cannot be reached or is rate-limiting us does
it fall back to Tinfoil's GitHub proxy, and the result then says so: in that case the party being
attested is also the one telling us what "latest" is. latest_series_release() does the same for a
release series that shares its repo with other releases (Tinfoil's platform-vX.Y.Z endorsements).

GitHub's replies go through ghcache (reused for up to ghcache.TTL_SECONDS, then revalidated with their ETag), and
an exhausted rate limit is reported with the time GitHub gives for its reset.
"""
from __future__ import annotations

import functools
import json
import os
import re
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from .. import jsondepth, neterr
from . import ghcache, netretry

OIDC_ISSUER = "https://token.actions.githubusercontent.com"
GITHUB_PROXY = "https://github-proxy.tinfoil.sh"
GITHUB_API = "https://api.github.com"
# how the user is told GitHub is not answering (netretry.Unanswered.service)
GITHUB_SERVICE = "GitHub's release records (api.github.com, and Tinfoil's mirror github-proxy.tinfoil.sh)"
STATEMENT_FIELDS = {"_type", "subject", "predicateType", "predicate"}
_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_TAG_RE = re.compile(r"^[A-Za-z0-9_.+-]+$")


class ProvenanceError(netretry.Unanswered, ValueError):
    pass


class GitHubUnavailable(ProvenanceError):
    """api.github.com could not answer (unreachable, rate-limited, or a 403/5xx) and the lookup was one Tinfoil's
    proxy is not asked for (plain_line_release): the caller falls back to a question the proxy does serve."""


class ReleaseListDisagrees(ProvenanceError):
    """The release list does not name the release given as the latest as the top of its line. Two answers of
    different ages (a cached "latest" and a fresh list, or the reverse) can disagree this way after a new
    release; attestation reads both again before it treats this as an error."""


@dataclass
class Statement:
    predicate_type: str
    predicate: dict
    subject_digest: str
    workflow: str  # the signing certificate's SAN URI


def _san_uri(cert) -> str:
    from cryptography import x509

    try:
        sans = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    except x509.ExtensionNotFound:
        return ""
    uris = sans.get_values_for_type(x509.UniformResourceIdentifier)
    return uris[0] if len(uris) == 1 else ""


# Fulcio certificate extensions (OID 1.3.6.1.4.1.57264.1.x) carrying GitHub's numeric repository and
# owner IDs. A name can be freed and re-registered; these IDs cannot, so they pin the very repository.
SOURCE_REPO_ID_OID = "1.3.6.1.4.1.57264.1.15"
SOURCE_OWNER_ID_OID = "1.3.6.1.4.1.57264.1.17"


def _fulcio_text(cert, oid: str) -> str | None:
    """A Fulcio v2 extension's DER UTF8String value, or None when the certificate lacks it."""
    from cryptography import x509

    try:
        raw = cert.extensions.get_extension_for_oid(x509.ObjectIdentifier(oid)).value.value
    except (x509.ExtensionNotFound, AttributeError):
        return None
    if len(raw) < 2 or raw[0] != 0x0C or raw[1] != len(raw) - 2:  # short-form UTF8String only; IDs are short
        raise ProvenanceError(f"signing certificate extension {oid} is not a short UTF8String")
    return raw[2:].decode("utf-8", "strict")


def workflow_identity_re(repo: str, tag: str, workflow: str | None) -> re.Pattern:
    wf = re.escape(workflow) if workflow else r"[^/@]+"
    return re.compile(rf"^https://github\.com/{re.escape(repo)}/\.github/workflows/{wf}@refs/tags/{re.escape(tag)}\Z")


def identity_policy(repo: str, tag: str):
    """Sigstore identity policy: GitHub Actions OIDC, this repository, this release tag."""
    from sigstore.verify.policy import AllOf, GitHubWorkflowRef, GitHubWorkflowRepository, OIDCIssuerV2

    return AllOf([OIDCIssuerV2(OIDC_ISSUER), GitHubWorkflowRepository(repo), GitHubWorkflowRef(f"refs/tags/{tag}")])


def _tuf_network_failure(e: BaseException) -> bool:
    """A TUF refresh that failed to download (no answer, or a 429/5xx), as opposed to metadata that did not
    verify. Only the former is worth another try."""
    from tuf.api import exceptions as tuf_errors

    seen: set[int] = set()
    cur: BaseException | None = e
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, tuf_errors.DownloadHTTPError):
            return cur.status_code in netretry.RETRY_STATUSES
        if isinstance(cur, tuf_errors.DownloadLengthMismatchError) or netretry.certificate_failure(cur):
            return False
        if isinstance(cur, (tuf_errors.DownloadError, tuf_errors.SlowRetrievalError, ConnectionError, TimeoutError)):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


# Sigstore's TUF client keeps the trust root under the user's data and cache directories. In incognito
# mode it is pointed at a private temporary directory instead, removed when the process exits; one that a
# killed process left behind (no atexit clean-up) is removed by the next run that makes its own.
TUF_PREFIX = "shh-code-tuf-"  # + the owning process id + "-" + random, as sandbox.CACHE_PREFIX
_tuf_lock = threading.Lock()
_ephemeral: tempfile.TemporaryDirectory | None = None
# one refreshed production (trusted root, Verifier) per trust-root location
_verifiers: dict[str | None, tuple[object, object]] = {}


def ephemeral_trust_dir() -> str:
    """The process's temporary Sigstore trust-root directory (created on first use, deleted at exit)."""
    global _ephemeral
    with _tuf_lock:
        if _ephemeral is None:
            from ..sandbox import sweep_stale_caches

            sweep_stale_caches(prefix=TUF_PREFIX)
            _ephemeral = tempfile.TemporaryDirectory(prefix=f"{TUF_PREFIX}{os.getpid()}-")
        return _ephemeral.name


def cleanup_ephemeral_trust_dir() -> None:
    """Delete the temporary trust-root directory now (also happens at exit)."""
    global _ephemeral
    with _tuf_lock:
        if _ephemeral is not None:
            _ephemeral.cleanup()
            _verifiers.pop(_ephemeral.name, None)
            _ephemeral = None


def _production_trust() -> tuple[object, object]:
    """(trusted root, Verifier) for Sigstore's production instance, through sigstore's public API: one TUF
    refresh of the client trust config, its trusted root, and a Verifier built on that same root."""
    from sigstore.models import ClientTrustConfig
    from sigstore.verify import Verifier

    root = ClientTrustConfig.production().trusted_root
    return root, Verifier(trusted_root=root)


def _production(tuf_dir: str | None) -> tuple[object, object]:
    """Sigstore's production (trusted root, Verifier), the trust root refreshed once per run (with retries on
    network failures). With tuf_dir, sigstore's TUF metadata and targets go there and nowhere else."""
    with _tuf_lock:
        if tuf_dir in _verifiers:
            return _verifiers[tuf_dir]
        if tuf_dir is None:
            v = netretry.retry_call(_production_trust, _tuf_network_failure)
        else:
            from sigstore._internal import tuf as sigstore_tuf

            original = getattr(sigstore_tuf, "_get_dirs", None)
            if original is None:
                # never fall back to the user's directories: incognito must not write there
                raise ProvenanceError("this sigstore version cannot keep its trust root out of the home "
                                      "directory, so incognito mode cannot verify code provenance")
            base = Path(tuf_dir)

            def dirs(url: str) -> tuple[Path, Path]:
                data, cache = original(url)
                return base / "data" / data.name, base / "cache" / cache.name

            sigstore_tuf._get_dirs = dirs
            try:
                v = netretry.retry_call(_production_trust, _tuf_network_failure)
            finally:
                sigstore_tuf._get_dirs = original
        _verifiers[tuf_dir] = v
        return v


def _production_verifier(tuf_dir: str | None):
    """Sigstore's production Verifier (see _production)."""
    return _production(tuf_dir)[1]


def sigstore_trusted_root(tuf_dir: str | None = None):
    """Sigstore's production trusted root (Fulcio, the Rekor logs, the timestamp authorities), from the same
    TUF refresh as the verifier; the config-registry layout checks its Rekor v2 entries and timestamps with it."""
    return _production(tuf_dir)[0]


def sigstore_verify_dsse(bundle: dict, repo: str, tag: str, *, tuf_dir: str | None = None
                         ) -> tuple[str, bytes, object]:
    """Real Sigstore verification. Returns (payload type, payload, signing certificate)."""
    return verify_dsse_with(_production_verifier(tuf_dir), bundle, repo, tag)


def verify_dsse_with(verifier, bundle: dict, repo: str, tag: str) -> tuple[str, bytes, object]:
    """Sigstore verification of a GitHub Actions DSSE bundle by `verifier` (a sigstore Verifier)."""
    from sigstore.models import Bundle

    if "x509CertificateChain" in (bundle.get("verificationMaterial") or {}):
        raise ProvenanceError("legacy Sigstore bundle layout (certificate chain) is not accepted")
    try:
        b = Bundle.from_json(json.dumps(bundle))
        payload_type, payload = verifier.verify_dsse(b, identity_policy(repo, tag))
    except ProvenanceError:
        raise
    except Exception as e:  # noqa: BLE001 - sigstore raises a range of error types
        msg = (str(e).strip().splitlines() or [type(e).__name__])[0][:300]
        raise ProvenanceError(f"Sigstore verification failed: {msg}") from None
    return payload_type, payload, b.signing_certificate


Dsse = Callable[[dict, str, str], tuple[str, bytes, object]]


def verify_bundle(bundle: object, *, repo: str, tag: str, digest: str, workflow: str | None,
                  predicate_type: str, dsse: Dsse = sigstore_verify_dsse,
                  repo_id: str | None = None, owner_id: str | None = None) -> Statement:
    if not _REPO_RE.match(repo) or not _TAG_RE.match(tag):
        raise ProvenanceError(f"malformed repo or tag {repo!r}@{tag!r}")
    if not isinstance(bundle, dict):
        raise ProvenanceError("Sigstore bundle is not a JSON object")
    payload_type, payload, cert = dsse(bundle, repo, tag)
    san = _san_uri(cert)
    if not workflow_identity_re(repo, tag, workflow).match(san):
        raise ProvenanceError(f"signing identity {san!r} is not the expected {repo} workflow"
                              + (f" {workflow}" if workflow else "") + f" at tag {tag}")
    for oid, want, what in ((SOURCE_REPO_ID_OID, repo_id, "repository ID"),
                            (SOURCE_OWNER_ID_OID, owner_id, "owner ID")):
        if want is not None:
            got = _fulcio_text(cert, oid)
            if got != want:
                raise ProvenanceError(f"signing certificate's GitHub {what} is {got!r}, not {repo}'s pinned {want}")
    if payload_type != "application/vnd.in-toto+json":
        raise ProvenanceError(f"unexpected DSSE payload type {payload_type!r}")
    try:
        st = jsondepth.loads(payload)
    except (ValueError, RecursionError):  # incl. jsondepth.TooDeep
        raise ProvenanceError("signed statement is not JSON (or is nested too deeply)") from None
    if not isinstance(st, dict) or set(st) - STATEMENT_FIELDS:
        raise ProvenanceError("signed statement has unexpected top-level fields")
    if st.get("predicateType") != predicate_type:
        raise ProvenanceError(f"predicate type is {st.get('predicateType')!r}, expected {predicate_type!r}")
    subjects: Any = st.get("subject")
    try:
        sub_digest = subjects[0]["digest"]["sha256"]
    except (TypeError, KeyError, IndexError):
        raise ProvenanceError("signed statement has no sha256 subject") from None
    if len(subjects) != 1 or sub_digest.lower() != digest.lower():
        raise ProvenanceError("signed subject digest is not the release digest named by the enclave")
    if not isinstance(st.get("predicate"), dict):
        raise ProvenanceError("signed statement has no predicate")
    return Statement(st["predicateType"], st["predicate"], sub_digest.lower(), san)


@dataclass
class Release:
    tag: str
    digest: str | None
    source: str  # "api.github.com" or "github-proxy.tinfoil.sh"
    # every stable release of the same series below this one, highest version first, when the
    # lookup that found this one listed them (latest_series_release does); empty when unknown. Attestation
    # looks for the enclave's platform release here when it is not the latest
    series: tuple[Release, ...] = ()
    # tags of the same series and line that the list shows but flags as prereleases (vX.Y.Z tags, not -rc
    # ones), when the lookup read the whole list (line_releases and latest_series_release set it on the
    # release they return first). An enclave on one of these is told apart from one on a withdrawn release
    prereleases: tuple[str, ...] = ()

    @property
    def via_proxy(self) -> bool:
        return self.source != "api.github.com"


_DIGEST_RE = re.compile(r"Digest: `([a-fA-F0-9]{64})`")
# GitHub answers we treat as "GitHub is unavailable to us right now" (rate limits, outages); anything
# else, a 404 or a malformed release included, is an answer and is never second-guessed by the proxy
_FALLBACK_STATUSES = {403, 429, 500, 502, 503, 504}
# transport failures that mean "could not get an answer at all"
UNREACHABLE_ERRORS = netretry.TRANSIENT_ERRORS


_certificate_failure = netretry.certificate_failure


def _parse_release(r: httpx.Response, name: str) -> Release:
    try:
        data = jsondepth.loads(r.content)
    except (ValueError, RecursionError):  # incl. jsondepth.TooDeep
        raise ProvenanceError(f"{name} returned a latest release that is not JSON (or is nested too deeply)") from None
    if not isinstance(data, dict):
        raise ProvenanceError(f"{name} returned a latest release that is not a JSON object")
    tag = data.get("tag_name")
    if not isinstance(tag, str) or not _TAG_RE.match(tag):
        raise ProvenanceError(f"{name} returned no usable release tag")
    if data.get("draft") or data.get("prerelease"):
        raise ProvenanceError(f"{name} names a draft or prerelease ({tag}) as the latest release")
    body = data.get("body") or ""
    digests = {d.lower() for d in _DIGEST_RE.findall(body if isinstance(body, str) else "")}
    if len(digests) > 1:
        raise ProvenanceError(f"release {tag} names more than one digest")
    return Release(tag, digests.pop() if digests else None, name)


def latest_release(repo: str, http: httpx.Client) -> Release:
    """The repo's latest (non-draft, non-prerelease) release: api.github.com first, Tinfoil's proxy
    only if GitHub is unreachable or rate-limited."""
    if not _REPO_RE.match(repo):
        raise ProvenanceError(f"malformed repo {repo!r}")
    r, name = _github_get(f"/repos/{repo}/releases/latest", http, f"the latest release of {repo}", "latest-release")
    return _parse_release(r, name)


GITHUB_TOKEN_ENV = "GITHUB_TOKEN"
# the release fields provenance reads; a cached reply keeps only these (the ETag still names the full reply)
_KEPT_FIELDS = ("tag_name", "draft", "prerelease", "body", "assets")
_rate_lock = threading.Lock()
_rate_reset: float | None = None  # when GitHub said our exhausted rate limit resets (epoch seconds)


def _token() -> str | None:
    """GITHUB_TOKEN, if set to something usable as a header value. Sent to api.github.com only."""
    tok = os.environ.get(GITHUB_TOKEN_ENV, "").strip()
    if not tok or not re.fullmatch(r"[\x21-\x7e]{1,255}", tok):
        return None
    from ..keyfile import remember_secret

    remember_secret(tok)  # never echoed back in an error excerpt
    return tok


def _slim(content: bytes) -> bytes | None:
    """The reply with only the fields provenance reads (assets reduced to name and digest), or None if it is
    not a release or a list of releases."""
    def one(x):
        if not isinstance(x, dict):
            raise ValueError
        out = {k: x[k] for k in _KEPT_FIELDS if k in x}
        if isinstance(out.get("assets"), list):
            out["assets"] = [{k: a[k] for k in ("name", "digest") if k in a} if isinstance(a, dict) else a
                             for a in out["assets"]]
        return out
    try:
        data = jsondepth.loads(content)
        data = [one(x) for x in data] if isinstance(data, list) else one(data)
    except (ValueError, TypeError, RecursionError):
        return None
    return json.dumps(data, separators=(",", ":")).encode()


def _rate_limited(r: httpx.Response) -> float | None:
    """When GitHub's exhausted rate limit resets, if r says it ran out (403/429 with no requests remaining)."""
    if r.status_code not in (403, 429) or r.headers.get("x-ratelimit-remaining") != "0":
        return None
    try:
        return float(r.headers.get("x-ratelimit-reset", ""))
    except ValueError:
        return time.time() + 3600


RATE_LIMIT_HINT = ("Without a token GitHub allows 60 requests an hour, shared by everything on this network address, "
                   "sandboxes included. Set GITHUB_TOKEN to raise that to 5,000 an hour; a fine-grained token with no "
                   "permissions is enough.")


def rate_limit_message(reset: float) -> str:
    who = "your GITHUB_TOKEN" if _token() else "unauthenticated requests"
    at = time.strftime("%H:%M", time.localtime(reset))
    return f"GitHub's rate limit for {who} ran out; try again after {at}"


EXCERPT_LIMIT = 160
# reply headers that say why a proxy or gateway refused; nothing else of a refusal is shown
_REFUSAL_HEADERS = ("x-ratelimit-remaining", "x-ratelimit-reset", "retry-after", "x-github-request-id", "server")


def _refusal_detail(r: httpx.Response) -> str:
    """A short, safe note on why a server refused: a few telling headers and the start of the body, on one line,
    printable ASCII only (anything else escaped), loaded secrets taken out, capped at EXCERPT_LIMIT characters."""
    from ..keyfile import loaded_secrets

    parts = [f"{h}={r.headers[h]}" for h in _REFUSAL_HEADERS if h in r.headers]
    try:
        text = r.content[:4 * EXCERPT_LIMIT].decode("utf-8", "replace")
    except Exception:  # noqa: BLE001 - a body that cannot be read is simply not shown
        text = ""
    for secret in sorted({*loaded_secrets(), _token() or ""} - {""}, key=len, reverse=True):
        text = text.replace(secret, "<redacted>")
    text = " ".join(text.split())
    if text:
        parts.append(repr(text)[1:-1] if text.isascii() else text.encode("ascii", "backslashreplace").decode())
    out = "; ".join(parts)
    out = "".join(c if " " <= c <= "~" else "?" for c in out)
    return out[:EXCERPT_LIMIT] + ("..." if len(out) > EXCERPT_LIMIT else "")


def _limited_until() -> float | None:
    with _rate_lock:
        return _rate_reset if _rate_reset is not None and time.time() < _rate_reset else None


def reset_rate_limit() -> None:
    """Forget a remembered exhausted rate limit (tests)."""
    global _rate_reset
    with _rate_lock:
        _rate_reset = None


def _github_get(path: str, http: httpx.Client, what: str, reply: str, *,
                skip_github: bool = False, proxy: bool = True) -> tuple[httpx.Response, str]:
    """GET path from api.github.com, or from Tinfoil's proxy only if GitHub is unreachable or rate-limiting
    us. Returns the 200 response and which of the two gave it. GitHub's replies go through ghcache: a fresh
    one is reused without asking, an older one is revalidated with If-None-Match. While GitHub's rate limit is
    known to be exhausted, it is not asked until the time it gave for the reset. With proxy=False the proxy is
    never asked and a GitHub that could not answer raises GitHubUnavailable.

    A reply not in the cache (or too old) is fetched under ghcache.fetching(path), a lock shared with other
    processes, which then look in the cache again: two runs that start at once ask GitHub once."""
    with ghcache.url_lock(path):
        cached, fresh = (None, False) if skip_github else ghcache.get(path)
        if cached is not None and fresh:
            return httpx.Response(200, content=cached.body), "api.github.com"
        if skip_github:
            return _github_get_locked(path, http, what, reply, skip_github, proxy, cached)
        with ghcache.fetching(path):
            again, fresh = ghcache.get(path)  # another process may have fetched it while we waited
            if again is not None and fresh:
                return httpx.Response(200, content=again.body), "api.github.com"
            return _github_get_locked(path, http, what, reply, skip_github, proxy, again or cached)


def _github_get_locked(path: str, http: httpx.Client, what: str, reply: str, skip_github: bool, proxy: bool,
                       cached: ghcache.Entry | None) -> tuple[httpx.Response, str]:
    global _rate_reset
    errors: list[str] = []
    plain: list[str] = []  # the same failures in our own words only, no text from a reply (Unanswered.detail)
    unanswered = True  # every failure so far was no answer, or an unavailable one (ProvenanceError.network)
    limited = _limited_until()
    for base, name in ((GITHUB_API, "api.github.com"), (GITHUB_PROXY, "github-proxy.tinfoil.sh")):
        headers = {"Accept": "application/vnd.github+json"}
        if name != "api.github.com" and not proxy:
            # every way of getting here is GitHub being unavailable to us: an answer that is not breaks out above
            rest = "; ".join(errors)
            raise GitHubUnavailable(f"could not look up {what} ({rest})", network=unanswered and bool(errors),
                                    service=GITHUB_SERVICE, detail="; ".join(plain))
        if name == "api.github.com":
            if limited is not None:
                errors.append(rate_limit_message(limited))
                plain.append(f"{name}: rate limited")
                continue
            if skip_github:
                continue
            if cached is not None and cached.etag:
                headers["If-None-Match"] = cached.etag
            tok = _token()
            if tok:
                headers["Authorization"] = f"Bearer {tok}"
        try:
            r = netretry.fetch(functools.partial(http.get, f"{base}{path}", timeout=30, headers=headers))
        except UNREACHABLE_ERRORS as e:
            if name == "api.github.com" and _certificate_failure(e):
                # someone is interfering with our TLS to GitHub; never let that hand the question to the proxy
                raise ProvenanceError("api.github.com presented a TLS certificate that does not verify") from None
            errors.append(neterr.unreachable(name, e))
            plain.append(f"{name}: {neterr.unanswered(name, e)}")
            unanswered = unanswered and netretry.no_answer(e)
            continue
        except httpx.HTTPError as e:
            # GitHub (or the proxy) answered and the reply then broke off: not "unavailable", so no fallback to
            # the proxy. Classified on purpose, as the backend does for a candidate host's own reply: a transport
            # failure (a connection that broke off) is no answer, so a candidate on a newer release is passed
            # over; a reply that came whole but cannot be read (DecodingError and the like) is a real failure
            raise ProvenanceError(f"{name} broke off its {reply} reply ({type(e).__name__})",
                                  network=isinstance(e, httpx.TransportError) and not _certificate_failure(e),
                                  service=GITHUB_SERVICE, detail=f"{name} broke off the connection") from None
        if name == "api.github.com":
            if r.status_code == 304 and cached is not None:
                ghcache.confirmed(path, cached)
                return httpx.Response(200, content=cached.body), name
            if r.status_code == 200:
                slim = _slim(r.content)
                if slim is not None:
                    ghcache.store(path, r.headers.get("etag"), slim)
                return r, name
            reset = _rate_limited(r)
            if reset is not None:
                with _rate_lock:
                    _rate_reset = reset
                errors.append(rate_limit_message(reset))
                plain.append(f"{name}: rate limited")
                continue
            if r.status_code == 401:
                errors.append(f"api.github.com refused the {GITHUB_TOKEN_ENV} (HTTP 401); fix or unset it"
                              if _token() else "api.github.com: HTTP 401")
                unanswered = False
                break
        elif r.status_code == 200:
            return r, name
        else:
            # the proxy refused: say why, as far as its reply tells (a few headers and the start of the body)
            detail = _refusal_detail(r)
            errors.append(f"{name}: HTTP {r.status_code}" + (f" ({detail})" if detail else ""))
            plain.append(f"{name}: HTTP {r.status_code}")
            unanswered = unanswered and netretry.unavailable(r.status_code)
            break
        errors.append(f"{name}: HTTP {r.status_code}")
        plain.append(f"{name}: HTTP {r.status_code}")
        unanswered = unanswered and netretry.unavailable(r.status_code)
        if r.status_code not in _FALLBACK_STATUSES:
            break
    limit = [e for e in errors if e.startswith("GitHub's rate limit")]
    if limit:
        rest = "; ".join(e for e in errors if e not in limit)
        hint = "" if _token() else f". {RATE_LIMIT_HINT}"
        raise ProvenanceError(f"{limit[0]} (could not look up {what}{'; ' + rest if rest else ''}){hint}",
                              network=unanswered, service=GITHUB_SERVICE, detail="; ".join(plain))
    raise ProvenanceError(f"could not look up {what} ({'; '.join(errors)})", network=unanswered and bool(errors),
                          service=GITHUB_SERVICE, detail="; ".join(plain))


_SEMVER_RE = r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
_RELEASE_PAGES = 10  # 100 releases a page; a list longer than this is refused rather than half read


_Found = list[tuple[tuple[int, int, int], dict]]


_LINE_RE = re.compile(r"[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*")


_Stop = Callable[[list[dict]], bool]


def _release_list(repo: str, http: httpx.Client, what: str, *, proxy: bool = True,
                  stop: _Stop | None = None) -> tuple[list[dict], str]:
    """Every release of repo, read page by page to the end of the list, and which source listed them. Every
    page must come from the same source. Nothing here relies on the order GitHub lists releases in: callers
    sort by version. A
    list that still goes on after _RELEASE_PAGES pages is refused, since a release on a page not read could be
    the one that matters. With `stop`, reading ends early after the first page for which stop(that page) is
    true (latest_series_release's want); with proxy=False the proxy is never asked (GitHubUnavailable)."""
    try:
        return _read_pages(repo, http, what, skip_github=False, proxy=proxy, stop=stop)
    except _MixedSources:
        # GitHub stopped answering partway (its rate limit ran out): read the whole list from the proxy instead
        return _read_pages(repo, http, what, skip_github=True, proxy=proxy, stop=stop)


class _MixedSources(Exception):
    pass


def _read_pages(repo: str, http: httpx.Client, what: str, *, skip_github: bool, proxy: bool = True,
                stop: _Stop | None = None) -> tuple[list[dict], str]:
    source = None
    out: list[dict] = []
    for page in range(1, _RELEASE_PAGES + 1):
        r, name = _github_get(f"/repos/{repo}/releases?per_page=100&page={page}", http, what, "release-list",
                              skip_github=skip_github, proxy=proxy)
        if source is not None and name != source:
            if not skip_github and name != "api.github.com":
                raise _MixedSources
            raise ProvenanceError(f"{what}: release pages came from both GitHub and Tinfoil's proxy")
        source = name
        try:
            data = jsondepth.loads(r.content)
        except (ValueError, RecursionError):  # incl. jsondepth.TooDeep
            raise ProvenanceError(f"{name} returned a release list that is not JSON (or is nested too "
                                  "deeply)") from None
        if not isinstance(data, list) or not all(isinstance(x, dict) for x in data):
            raise ProvenanceError(f"{name} returned a release list that is not a list of JSON objects")
        out.extend(data)
        if len(data) < 100 or (stop is not None and stop(data)):
            return out, source
    raise ProvenanceError(f"{what}: the release list of {repo} runs past {_RELEASE_PAGES * 100} releases, so "
                          "shh-code cannot be sure which is the latest; update shh-code")


def _stable(x: dict, tag_re: re.Pattern[str]) -> re.Match[str] | None:
    m = tag_re.match(x.get("tag_name") or "") if isinstance(x.get("tag_name"), str) else None
    return m if m and not x.get("draft") and not x.get("prerelease") else None


def _series(repo: str, prefix: str, http: httpx.Client, what: str, line: str = "", *, proxy: bool = True,
            want: str | None = None) -> tuple[_Found, str, tuple[str, ...]]:
    """The stable (published, non-draft, non-prerelease) releases tagged <prefix>X.Y.Z, or <prefix>X.Y.Z+<line>
    when a release line (build-metadata suffix) is given, highest version first, which source listed them, and
    the tags of that form the list shows but flags as prereleases. Tags of other lines never match. The whole
    release list is read (_release_list) and sorted by version here, so neither the line's top release nor the
    one before it can be missed because GitHub listed them late. The one exception is `want`: reading stops after
    the first page that lists `want` as a stable release (see latest_series_release)."""
    if line and not _LINE_RE.fullmatch(line):
        raise ProvenanceError(f"malformed release line {line[:60]!r}")
    tag_re = re.compile(re.escape(prefix) + _SEMVER_RE + (re.escape("+" + line) if line else "") + r"\Z")

    def has_want(page: list[dict]) -> bool:
        return any(x.get("tag_name") == want and _stable(x, tag_re) for x in page)
    items, source = _release_list(repo, http, what, proxy=proxy, stop=has_want if want else None)
    found: _Found = []
    flagged: list[str] = []
    for x in items:
        m = _stable(x, tag_re)
        if m:
            found.append((tuple(int(g) for g in m.groups()), x))  # type: ignore[arg-type]
        elif x.get("prerelease") and not x.get("draft") and isinstance(x.get("tag_name"), str) \
                and tag_re.match(x["tag_name"]):
            flagged.append(x["tag_name"])
    found.sort(key=lambda t: t[0], reverse=True)
    if len(found) > 1 and found[0][0] == found[1][0]:
        raise ProvenanceError(f"{what}: two releases carry version {found[0][1].get('tag_name')}")
    return found, source, tuple(flagged)


def _series_prefix(tag: str) -> tuple[str, str]:
    """(prefix, line) of a <prefix>X.Y.Z[+<line>] tag."""
    m = re.match(r"^(.*?)" + _SEMVER_RE + r"(?:\+(" + _LINE_RE.pattern + r"))?\Z", tag or "")
    if not m or not re.fullmatch(r"[A-Za-z0-9_.-]*", m.group(1)):
        raise ProvenanceError(f"release tag {str(tag)[:60]!r} is not a <prefix>X.Y.Z tag")
    return m.group(1), m.group(5) or ""


def _body_digest(x: dict) -> str | None:
    body = x.get("body") or ""
    digests = {d.lower() for d in _DIGEST_RE.findall(body if isinstance(body, str) else "")}
    if len(digests) > 1:
        raise ProvenanceError(f"release {x.get('tag_name')} names more than one digest")
    return digests.pop() if digests else None


def line_releases(repo: str, latest: str, http: httpx.Client) -> list[Release]:
    """Every stable release of repo in the series and release line of `latest` (same tag prefix and build
    suffix: v0.5.13, v0.5.14; v0.0.8+b200, v0.0.10+b200), highest version first, from one read of the release
    list. Drafts and prereleases do not count, and neither do releases that are no longer listed (deleted or
    withdrawn). The list must agree that `latest` is the highest stable release of its line. Attestation looks
    for the enclave's release here when it is not the latest; the first entry carries the line's
    prerelease-flagged tags (Release.prereleases)."""
    if not _REPO_RE.match(repo):
        raise ProvenanceError(f"malformed repo {repo!r}")
    what = f"the release list of {repo}"
    prefix, line = _series_prefix(latest)
    found, source, flagged = _series(repo, prefix, http, what, line)
    if not found or found[0][1].get("tag_name") != latest:
        top = found[0][1].get("tag_name") if found else "nothing"
        raise ReleaseListDisagrees(f"{what} disagrees about the latest release ({top}, not {latest})")
    out = [Release(x["tag_name"], _body_digest(x), source) for _, x in found]
    out[0].prereleases = flagged
    return out


def latest_line_release(repo: str, like: str, http: httpx.Client, *, proxy: bool = True) -> Release:
    """The highest stable release of repo in the same series and release line as the tag `like`: for
    v0.0.8+b200 the highest <v>X.Y.Z+b200, for v0.0.4 the highest vX.Y.Z without a build suffix. From the
    release list, by version order.

    Used when an enclave runs a build variant (v0.0.10+b200), or when GitHub's single "latest" flag names a
    release of another line: that flag names one release of the whole repo, which may be another variant's, so
    the newest release of the enclave's own line is found among that line's stable releases instead. Releases of
    other lines never count."""
    if not _REPO_RE.match(repo):
        raise ProvenanceError(f"malformed repo {repo!r}")
    prefix, line = _series_prefix(like)
    shown = f"{prefix}X.Y.Z+{line}" if line else f"{prefix}X.Y.Z (no build suffix)"
    what = f"the latest {shown} release of {repo}"
    found, source, _ = _series(repo, prefix, http, what, line, proxy=proxy)
    if not found:
        raise ProvenanceError(f"{repo} has no stable {shown} release")
    x = found[0][1]
    return Release(x["tag_name"], _body_digest(x), source)


def plain_line_release(repo: str, like: str, http: httpx.Client) -> Release:
    """latest_line_release from api.github.com alone, for an enclave on a plain (suffixless) line: the line's
    release list names its latest release by version order, and the same reply, from the cache, then serves
    line_releases, so an attestation makes one request where /releases/latest and the list made two, and the two
    can no longer disagree (ReleaseListDisagrees). Tinfoil's proxy answers HTTP 400 for a model repository's
    list, so it is not asked: when GitHub cannot answer this raises GitHubUnavailable, and the caller asks
    latest_release instead, which the proxy does serve (attestation/tinfoil.py)."""
    if _series_prefix(like)[1]:
        raise ProvenanceError(f"{like[:60]!r} is not on a plain release line")
    return latest_line_release(repo, like, http, proxy=False)


def latest_series_release(repo: str, prefix: str, asset: str, http: httpx.Client, want: str | None = None
                          ) -> Release:
    """The highest stable release tagged <prefix>X.Y.Z in a repo that also cuts other releases, and the
    sha256 GitHub records for its asset named `asset`, with every stable release of the series below it
    (highest first) as .series.

    Tinfoil's cvmimage repo publishes its platform endorsements as platform-vX.Y.Z releases next to the
    runtime image releases, and marks them not-latest, so /releases/latest cannot answer this. GitHub
    lists releases newest first, so the series' newest releases are on the first pages that have any.

    `want` is the release the enclave runs. When a page lists it as a stable release, the pages after it are not
    read (cvmimage has 168 releases, two pages, and every platform release is on page 1). Everything the enclave
    is accepted or refused on comes from its own entry, which is on that page: whether it is listed, stable, and
    has the asset with the enclave's digest. What may differ is only the note about newer releases: one that sat
    on an unread page (published before 100 newer releases of the repo, which GitHub lists newest first) is not
    seen, so the enclave's release can be called the latest, or "older; the latest is" a lower one. When `want`
    is on no page read, the whole list is read as before."""
    if not _REPO_RE.match(repo) or not re.fullmatch(r"[A-Za-z0-9_.-]+", prefix):
        raise ProvenanceError(f"malformed repo or tag prefix {repo!r} {prefix!r}")
    what = f"the latest {prefix}* release of {repo}"
    found, source, flagged = _series(repo, prefix, http, what, want=want)
    if not found:
        raise ProvenanceError(f"{repo} has no stable {prefix}X.Y.Z release")

    def release(x: dict) -> Release:
        tag = x["tag_name"]
        assets = [a for a in x.get("assets") or [] if isinstance(a, dict) and a.get("name") == asset]
        if len(assets) != 1:
            raise ProvenanceError(f"release {tag} of {repo} has no single {asset} asset")
        dg = assets[0].get("digest")
        if not isinstance(dg, str) or not re.fullmatch(r"sha256:[0-9a-fA-F]{64}", dg):
            raise ProvenanceError(f"release {tag} of {repo} records no sha256 for {asset}")
        return Release(tag, dg[7:].lower(), source)

    def listed(x: dict) -> Release:
        try:
            return release(x)
        except ProvenanceError:  # an older release without a usable digest; attestation refuses an enclave on it
            return Release(x["tag_name"], None, source)

    latest = release(found[0][1])
    latest.series = tuple(listed(x) for _, x in found[1:])
    latest.prereleases = flagged
    return latest

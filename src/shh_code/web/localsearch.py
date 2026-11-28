"""Web search from this machine: SearXNG, the Brave Search API or DuckDuckGo.

Which one is webtools' decision (WebBackends.local_search_target): your own SearXNG URL, else Brave with a
key, else a random public SearXNG instance (searxpool.py), else DuckDuckGo. SearXNG (format=json) must be
https, except for an instance on this machine (http://localhost, 127.0.0.1 or [::1]), which is the common
way to run it. The Brave Search API gets its key in the X-Subscription-Token header. DuckDuckGo is the
last resort. It has no web-results API, so its HTML results page is read
(POST https://html.duckduckgo.com/html/, the endpoint its own no-JavaScript form posts to): no cookies,
the same fixed User-Agent as every local request, no redirects followed, the body capped. Ads are
skipped, its /l/?uddg= redirect links are decoded to the real URL, and a rate limit or bot check (HTTP
202/403/429, a CAPTCHA page, or a page without its results structure) is an error, never an empty list.
No other providers exist here on purpose.
"""
from __future__ import annotations

import html
import re
import time
from collections.abc import Callable
from html.parser import HTMLParser
from urllib.parse import parse_qs, urlsplit

import httpx

from .. import jsondepth
from .htmltext import clean_untrusted
from .localfetch import (
    USER_AGENT,
    decode_text,
    policy_refusal,
    proxy_refused,
    read_capped,
    read_limited,
    request_cut,
)
from .types import SearchHit, WebBlocked, WebError

BRAVE_URL = "https://api.search.brave.com/res/v1/web/search"
DDG_URL = "https://html.duckduckgo.com/html/"
DDG_NAME = "DuckDuckGo"
DDG_MAX_BYTES = 1_000_000  # a results page is ~30-60 KB; anything past this is not read
MAX_JSON_BYTES = 2_000_000  # a SearXNG or Brave reply is tens of KB; a larger one (decoded) is refused
DDG_REFUSED = ("DuckDuckGo refused the automated search (rate limit or bot check); set web.searxng_url or add "
               "a BRAVE_API_KEY for a steadier local search")
MAX_RESULTS = 20
TIMEOUT = 20.0
MAX_QUERY_CHARS = 400
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_TAG = re.compile(r"<[^>]{0,200}>")
_WS = re.compile(r"\s+")


def _clean(s) -> str:
    if not isinstance(s, str):
        return ""
    return _WS.sub(" ", clean_untrusted(html.unescape(_TAG.sub("", s)))).strip()[:1000]


def _hit(title, url, snippet) -> SearchHit | None:
    if not isinstance(url, str):
        return None
    try:
        u = httpx.URL(url)
    except (httpx.InvalidURL, ValueError, TypeError):
        return None
    if u.scheme not in ("http", "https") or not u.host:
        return None
    return SearchHit(title=_clean(title) or u.host, url=str(u), snippet=_clean(snippet))


def searxng_base(url: str) -> httpx.URL:
    """The SearXNG base URL, if it is acceptable: https, or http on this machine only."""
    try:
        u = httpx.URL(url.strip())
    except (httpx.InvalidURL, ValueError, TypeError, AttributeError):
        raise WebBlocked("the SearXNG URL is not a valid URL") from None
    if u.userinfo:
        raise WebBlocked("the SearXNG URL must not contain a user name or password")
    if u.scheme == "https" and u.host:
        return u
    if u.scheme == "http" and u.host.lower() in _LOCAL_HOSTS:
        return u
    raise WebBlocked("the SearXNG URL must be https, or http://localhost / http://127.0.0.1 for a local instance")


def _get(http: httpx.Client, url, *, params: dict, headers: dict, provider: str, timeout: float = TIMEOUT,
         clock: Callable[[], float] = time.monotonic) -> dict:
    """GET a JSON object. The reply is streamed and read raw (Accept-Encoding: identity; gzip or deflate sent
    anyway is inflated under the cap), at most MAX_JSON_BYTES decoded, and the whole call has `timeout` as a
    deadline besides the per-read timeout, so a slow drip ends too. Every failure is a WebError."""
    # not httpx's default User-Agent, which names the library and version
    headers = {"User-Agent": USER_AGENT, **headers, "Accept-Encoding": "identity"}
    deadline = clock() + timeout
    try:
        with http.stream("GET", url, params=params, headers=headers, timeout=timeout) as r:
            blocked = policy_refusal(r, deadline=deadline, clock=clock)
            if blocked is not None:  # the proxy's or firewall's 403, not the provider's
                raise blocked
            if r.status_code in (401, 403):
                raise WebError(f"{provider} refused the request (HTTP {r.status_code}); check its configuration or "
                               "key", kind=f"http status {r.status_code}")
            if r.status_code == 429:
                raise WebError(f"{provider} is rate limiting (HTTP 429); try again later", kind="http status 429")
            if r.status_code != 200:
                raise WebError(f"{provider} returned HTTP {r.status_code}", kind=f"http status {r.status_code}")
            body = read_capped(r, MAX_JSON_BYTES, deadline=deadline, clock=clock, what=f"{provider}'s reply")
    except httpx.TimeoutException:
        raise WebError(f"{provider} timed out", kind="timeout") from None
    except httpx.ProxyError as e:
        raise proxy_refused(url, e) from None
    except (httpx.HTTPError, httpx.StreamError, httpx.InvalidURL) as e:
        cut = request_cut(url, e) if isinstance(e, httpx.HTTPError) else None
        if cut is not None:  # refused or reset: maybe a firewall (webtools offers a retry)
            raise cut from None
        raise WebError(f"network error talking to {provider} ({type(e).__name__})", kind="network error") from None
    try:
        data = jsondepth.loads(body)
    except (ValueError, RecursionError):
        hint = " (is format=json enabled in its settings.yml?)" if provider == "SearXNG" else ""
        raise WebError(f"{provider} did not return JSON{hint}") from None
    if not isinstance(data, dict):
        raise WebError(f"{provider} returned an unexpected JSON shape")
    return data


# A public instance's limiter (SearXNG botdetection) turns away requests without the headers every browser
# sends; these fixed values say nothing about this machine or its user.
PUBLIC_HEADERS = {"Accept-Language": "en-US,en;q=0.5"}


def _searxng(http: httpx.Client, base: httpx.URL, query: str, n: int, *, public: bool = False,
             timeout: float = TIMEOUT) -> list[SearchHit]:
    url = base.join("search") if base.path.endswith("/") else base.copy_with(path=base.path.rstrip("/") + "/search")
    headers = {"Accept": "application/json", **(PUBLIC_HEADERS if public else {})}
    data = _get(http, url, params={"q": query, "format": "json"}, headers=headers, provider="SearXNG",
                timeout=timeout)
    results = data.get("results")
    if not isinstance(results, list):
        raise WebError("SearXNG returned no result list")
    hits = [_hit(r.get("title"), r.get("url"), r.get("content")) for r in results if isinstance(r, dict)]
    return [h for h in hits if h][:n]


def probe_searxng(http: httpx.Client, base: str) -> None:
    """searxpool's check of a public instance before its first use: a format=json search for a fixed word
    (searxpool.PROBE_QUERY, nothing of the user's) that has to come back as JSON with at least one result.
    Raises WebError otherwise (JSON switched off, rate limited, every engine blocked, down)."""
    from .searxpool import PROBE_QUERY, PROBE_TIMEOUT

    hits = _searxng(http, searxng_base(base), PROBE_QUERY, 3, public=True, timeout=PROBE_TIMEOUT)
    if not hits:
        raise WebError("SearXNG returned no results for a test search", kind="no results")


def _brave(http: httpx.Client, key: str, query: str, n: int) -> list[SearchHit]:
    data = _get(http, BRAVE_URL, params={"q": query, "count": n},
                headers={"Accept": "application/json", "X-Subscription-Token": key}, provider="Brave Search")
    web = data.get("web") or {}
    results = web.get("results") if isinstance(web, dict) else None
    if results is None:
        return []
    if not isinstance(results, list):
        raise WebError("Brave Search returned an unexpected result list")
    hits = [_hit(r.get("title"), r.get("url"), r.get("description")) for r in results if isinstance(r, dict)]
    return [h for h in hits if h][:n]


class _DdgPage(HTMLParser):
    """The results on a DuckDuckGo HTML page: (title, href, snippet, is_ad) per result block, plus whether the
    page has its results structure at all, says "no results", or is a bot check."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[list] = []  # [title, href, snippet, is_ad]
        self.structure = False   # the results container or a result block was seen
        self.no_results = False  # DuckDuckGo's own "No results." block
        self.challenge = False   # its anomaly / CAPTCHA page
        self._div_depth = 0
        self._result_depth: int | None = None  # div depth the current result block opened at
        self._capture: str | None = None       # "title" or "snippet"
        self._capture_tag = ""
        self._capture_nest = 0
        self._buf: list[str] = []

    def handle_starttag(self, tag, attrs):
        a = {k: (v or "") for k, v in attrs}
        classes = set(a.get("class", "").split())
        ident = a.get("id", "")
        if (any(c.startswith("anomaly") for c in classes) or "challenge-form" in classes
                or ident.startswith("anomaly") or ident == "challenge-form"
                or (tag == "form" and "anomaly" in a.get("action", ""))):
            self.challenge = True
        if ident == "links" or "serp__results" in classes:
            self.structure = True
        if "no-results" in classes or "result--no-result" in classes:
            self.no_results = self.structure = True
        if self._capture is not None:
            if tag == self._capture_tag:
                self._capture_nest += 1
            return
        if tag == "div":
            self._div_depth += 1
            if self._result_depth is None and "result" in classes and "result--no-result" not in classes:
                self.structure = True
                self._result_depth = self._div_depth
                self.results.append(["", "", "", "result--ad" in classes or "result--ads" in classes])
                return
        if self._result_depth is None:
            return
        cur = self.results[-1]
        if "badge--ad" in classes or "result__ad" in classes:
            cur[3] = True
        if tag == "a" and "result__a" in classes and not cur[1]:
            cur[1] = a.get("href", "")
            self._start("title", tag)
        elif "result__snippet" in classes and not cur[2]:
            self._start("snippet", tag)

    def _start(self, what: str, tag: str) -> None:
        self._capture, self._capture_tag, self._capture_nest, self._buf = what, tag, 0, []

    def handle_endtag(self, tag):
        if self._capture is not None:
            if tag != self._capture_tag:
                return
            if self._capture_nest:
                self._capture_nest -= 1
                return
            self.results[-1][0 if self._capture == "title" else 2] = "".join(self._buf)
            self._capture = None
            if tag != "div":
                return  # a snippet <div> was counted when it opened, so its end is counted below
        if tag == "div" and self._div_depth:
            if self._result_depth == self._div_depth:
                self._result_depth = None
            self._div_depth -= 1

    def handle_data(self, data):
        if self._capture is not None and sum(map(len, self._buf)) < 4000:
            self._buf.append(data)


def _ddg_url(href: str) -> str | None:
    """The real target of a result link: DuckDuckGo's //duckduckgo.com/l/?uddg=<url> redirect decoded, a
    direct link as it is; None for its ad links (y.js) and anything unparsable."""
    href = href.strip()
    if href.startswith("//"):
        href = "https:" + href
    try:
        parts = urlsplit(href)
    except ValueError:
        return None
    host = (parts.hostname or "").lower()
    if host == "duckduckgo.com" or host.endswith(".duckduckgo.com"):
        if parts.path == "/l/":
            target = parse_qs(parts.query).get("uddg")
            return target[0] if target else None
        return None  # y.js ad clicks and other DuckDuckGo-internal links
    return href


def _ddg_parse(page: str, n: int) -> list[SearchHit]:
    p = _DdgPage()
    try:
        p.feed(page)
        p.close()
    except Exception:  # noqa: BLE001 - HTMLParser is lenient; anything it still trips over is "not a results page"
        raise WebError(DDG_REFUSED, kind="refused by provider") from None
    if p.challenge:
        raise WebError(DDG_REFUSED, kind="refused by provider")
    hits: list[SearchHit] = []
    for title, href, snippet, is_ad in p.results:
        url = None if is_ad else _ddg_url(href)
        # the text was unescaped by the parser; escape it again so _clean's tag strip cannot eat a literal "<x>"
        hit = _hit(html.escape(title, quote=False), url, html.escape(snippet, quote=False)) if url else None
        if hit:
            hits.append(hit)
    if not hits and not p.no_results and not (p.structure and p.results):
        raise WebError(DDG_REFUSED, kind="refused by provider")  # no recognisable results page
    return hits[:n]


def _duckduckgo(http: httpx.Client, query: str, n: int, *,
                clock: Callable[[], float] = time.monotonic) -> list[SearchHit]:
    headers = {"User-Agent": USER_AGENT, "Accept": "text/html", "Accept-Encoding": "identity"}
    deadline = clock() + TIMEOUT
    try:
        with http.stream("POST", DDG_URL, data={"q": query}, headers=headers, timeout=TIMEOUT) as r:
            blocked = policy_refusal(r, deadline=deadline, clock=clock)
            if blocked is not None:  # not DuckDuckGo's bot check: the network refused the host
                raise blocked
            if r.status_code in (202, 403, 429):
                raise WebError(DDG_REFUSED, kind="refused by provider")
            if r.status_code != 200:
                raise WebError(f"{DDG_NAME} returned HTTP {r.status_code}", kind=f"http status {r.status_code}")
            # raw bytes, inflated here if need be, so a compressed body is capped by its real size; a longer
            # page is cut, not refused (the results come first)
            body, _cut = read_limited(r, DDG_MAX_BYTES, deadline=deadline, clock=clock)
            charset = r.charset_encoding
    except httpx.TimeoutException:
        raise WebError(f"{DDG_NAME} timed out", kind="timeout") from None
    except httpx.ProxyError as e:
        raise proxy_refused(DDG_URL, e) from None
    except (httpx.HTTPError, httpx.StreamError) as e:
        cut = request_cut(DDG_URL, e) if isinstance(e, httpx.HTTPError) else None
        if cut is not None:
            raise cut from None
        raise WebError(f"network error talking to {DDG_NAME} ({type(e).__name__})", kind="network error") from None
    return _ddg_parse(decode_text(body[:DDG_MAX_BYTES], charset), n)


def search(query: str, max_results: int, *, searxng_url: str | None, brave_key: str | None,
           http_factory: Callable[[], httpx.Client] | None = None, public: bool = False) -> list[SearchHit]:
    """Search with SearXNG if a URL is given, else Brave if there is a key, else DuckDuckGo. `public`: the
    SearXNG URL is a public instance from searxpool (sent the browser-like PUBLIC_HEADERS)."""
    query = (query or "").strip()
    if not query:
        raise WebError("empty search query")
    if len(query) > MAX_QUERY_CHARS:
        raise WebError(f"search query longer than {MAX_QUERY_CHARS} characters")
    n = max(1, min(int(max_results), MAX_RESULTS))
    base = searxng_base(searxng_url) if searxng_url else None  # checked before any network access
    # a fresh client per search, so no cookie jar outlives it and none is ever sent
    factory = http_factory or (lambda: httpx.Client(timeout=TIMEOUT, follow_redirects=False))
    try:
        with factory() as http:
            if base is not None:
                return _searxng(http, base, query, n, public=public)
            if brave_key:
                return _brave(http, brave_key, query, n)
            return _duckduckgo(http, query, n)
    except WebError:
        raise
    except (ValueError, TypeError, LookupError, RecursionError, httpx.StreamError) as e:
        # a reply odd enough to slip past the checks above is a failed search, never a traceback
        raise WebError(f"local search failed on a malformed reply ({type(e).__name__})", kind="remote error") from None

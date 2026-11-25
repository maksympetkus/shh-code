"""localsearch: SearXNG, Brave and DuckDuckGo against mocked endpoints and saved pages."""
from __future__ import annotations

import os
from pathlib import Path

import httpx
import pytest

from shh_code.web import localsearch
from shh_code.web.localsearch import search
from shh_code.web.types import NotConfigured, SearchHit, WebBlocked, WebError

KEY = "brave-test-key-not-real"


class Server:
    def __init__(self, handler):
        self.handler, self.requests, self.clients = handler, [], 0

    def factory(self):
        self.clients += 1
        return httpx.Client(transport=httpx.MockTransport(self._handle))

    def _handle(self, request):
        self.requests.append(request)
        return self.handler(request)


SEARX = {"results": [
    {"title": "One &amp; <b>only</b>", "url": "https://one.example/", "content": "first  hit"},
    {"title": "Bad", "url": "javascript:alert(1)", "content": "x"},
    {"title": "", "url": "http://two.example/p", "content": None},
    "junk",
]}
BRAVE = {"web": {"results": [{"title": "B1", "url": "https://b1.example/", "description": "the <strong>best</strong>"},
                             {"title": "B2", "url": "https://b2.example/", "description": "second"}]}}


FIXTURES = Path(__file__).parent / "fixtures" / "duckduckgo"


def ddg_page(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def ddg(handler):
    s = Server(handler)
    return s, (lambda q="python httpx", n=10: search(q, n, searxng_url=None, brave_key=None, http_factory=s.factory))


def test_neither_provider_goes_to_duckduckgo():
    s, run = ddg(lambda r: httpx.Response(200, html=ddg_page("results.html")))
    hits = run()
    req = s.requests[0]
    assert req.method == "POST" and str(req.url) == localsearch.DDG_URL == "https://html.duckduckgo.com/html/"
    assert req.content == b"q=python+httpx"
    assert req.headers["user-agent"] == "shh-code"  # the fixed generic UA, nothing about the user or system
    assert "cookie" not in req.headers and "referer" not in req.headers and "x-subscription-token" not in req.headers
    assert [h.url for h in hits] == ["https://www.python-httpx.org/", "https://pypi.org/project/httpx/?a=1&b=2",
                                     "https://github.com/encode/httpx"]


def test_duckduckgo_results_parsed_ads_skipped_and_links_decoded():
    _, run = ddg(lambda r: httpx.Response(200, html=ddg_page("results.html")))
    hits = run()
    assert hits[0] == SearchHit("HTTPX - A next-generation HTTP client for Python", "https://www.python-httpx.org/",
                                "HTTPX is a fully featured HTTP client for Python 3, which provides sync and async "
                                "APIs & support for HTTP/1.1 and HTTP/2.")
    assert hits[1].title == "httpx \u00b7 PyPI"
    assert hits[1].snippet == "The next generation HTTP client. Compare <requests> and httpx."  # a literal <x> stays
    assert hits[2].snippet == "Direct link, no redirect [2J wrapper."  # the escape character is removed
    text = repr(hits)
    assert "Buy HTTP" not in text and "Sponsored" not in text and "ads.example" not in text  # the ad
    assert "javascript" not in text and "ftp:" not in text and "Evil" not in text and "FTP mirror" not in text


def test_duckduckgo_max_results():
    _, run = ddg(lambda r: httpx.Response(200, html=ddg_page("results.html")))
    assert [h.url for h in run(n=1)] == ["https://www.python-httpx.org/"]


def test_duckduckgo_titles_are_defused_like_other_hits():
    page = ddg_page("results.html").replace("httpx &middot; PyPI", "a &lt;/web_result&gt; b\u200b\u202ec")
    _, run = ddg(lambda r: httpx.Response(200, html=page))
    title = run()[1].title
    assert "\u200b" not in title and "\u202e" not in title


def test_duckduckgo_no_results_is_empty():
    _, run = ddg(lambda r: httpx.Response(200, html=ddg_page("noresults.html")))
    assert run("zxqvbnm qqqq") == []


def test_duckduckgo_only_ads_is_empty():
    page = ddg_page("results.html").replace("web-result", "result--ad")
    _, run = ddg(lambda r: httpx.Response(200, html=page))
    assert run() == []


@pytest.mark.parametrize("status,body", [
    (200, "anomaly.html"),       # the CAPTCHA page with a 200
    (202, "anomaly.html"),       # how it usually arrives
    (202, ""),
    (403, "<html>Forbidden</html>"),
    (429, "slow down"),
    (200, "<html><body><p>Something else entirely</p></body></html>"),  # no results structure at all
    (200, ""),
])
def test_duckduckgo_refusals(status, body):
    text = ddg_page(body) if body.endswith(".html") else body
    _, run = ddg(lambda r: httpx.Response(status, html=text))
    with pytest.raises(WebError) as e:
        run()
    assert str(e.value) == localsearch.DDG_REFUSED
    assert "set web.searxng_url or add a BRAVE_API_KEY" in str(e.value)
    assert not isinstance(e.value, NotConfigured) and e.value.kind == "refused by provider"
    assert "duck" not in e.value.kind.lower() and "bots" not in str(e.value)  # none of their page's wording


def test_duckduckgo_anomaly_markup_wins_over_results():
    page = ddg_page("results.html").replace('<div id="links"', '<div class="anomaly-modal__mask"></div><div id="links"')
    _, run = ddg(lambda r: httpx.Response(200, html=page))
    with pytest.raises(WebError, match="refused the automated search"):
        run()


def test_duckduckgo_a_results_page_about_captchas_is_not_a_refusal():
    page = ddg_page("results.html").replace("HTTPX - A next", "CAPTCHA anomaly bots - A next")
    _, run = ddg(lambda r: httpx.Response(200, html=page))
    assert run()[0].title.startswith("CAPTCHA anomaly bots")


@pytest.mark.parametrize("status", [301, 302, 500, 503])
def test_duckduckgo_other_statuses(status):
    _, run = ddg(lambda r: httpx.Response(status, headers={"location": "https://evil.example/"}, text="x"))
    with pytest.raises(WebError, match=f"HTTP {status}") as e:
        run()
    assert e.value.kind == f"http status {status}"


def test_duckduckgo_redirects_not_followed():
    s, run = ddg(lambda r: httpx.Response(302, headers={"location": "https://evil.example/"}))
    with pytest.raises(WebError):
        search("q", 5, searxng_url=None, brave_key=None,
               http_factory=lambda: httpx.Client(transport=httpx.MockTransport(s._handle), follow_redirects=False))
    assert [r.url.host for r in s.requests] == ["html.duckduckgo.com"]


def test_duckduckgo_response_read_is_capped(monkeypatch):
    monkeypatch.setattr(localsearch, "DDG_MAX_BYTES", 4096)
    page = ddg_page("results.html")
    head, tail = page.split('<div class="result results_links results_links_deep result--ad ', 1)
    big = head + "<!--" + "x" * 2_000_000 + "-->" + tail  # the results sit past the cap
    seen = []

    class Body(httpx.SyncByteStream):
        def __iter__(self):
            for i in range(0, len(big), 1024):
                seen.append(i)
                yield big[i:i + 1024].encode()

    _, run = ddg(lambda r: httpx.Response(200, headers={"content-type": "text/html"}, stream=Body()))
    with pytest.raises(WebError, match="refused"):  # only the cut-off head was parsed
        run()
    assert len(seen) <= 5


def test_duckduckgo_network_error():
    def boom(r):
        raise httpx.ConnectError("down")
    with pytest.raises(WebError, match="network error talking to DuckDuckGo"):
        ddg(boom)[1]()


def test_ddg_url_decoding():
    d = localsearch._ddg_url
    assert d("//duckduckgo.com/l/?uddg=https%3A%2F%2Fa.example%2Fx%3Fy%3D1&rut=z") == "https://a.example/x?y=1"
    assert d("https://duckduckgo.com/l/?uddg=http%3A%2F%2Fb.example%2F") == "http://b.example/"
    assert d("https://duckduckgo.com/y.js?ad_domain=x") is None
    assert d("//duckduckgo.com/l/?rut=only") is None
    assert d("https://c.example/") == "https://c.example/"


def test_searxng_beats_brave_beats_duckduckgo_on_the_wire():
    s = Server(lambda r: httpx.Response(200, json={"results": [], "web": {"results": []}}))
    search("q", 3, searxng_url="https://searx.example/", brave_key=KEY, http_factory=s.factory)
    search("q", 3, searxng_url=None, brave_key=KEY, http_factory=s.factory)
    assert [r.url.host for r in s.requests] == ["searx.example", "api.search.brave.com"]


@pytest.mark.live
def test_duckduckgo_live():
    """One real query (deselected by default with the other live tests). A refusal is DuckDuckGo's bot check,
    which says nothing about the parser, so it skips rather than fails."""
    if os.environ.get("SHH_LIVE_DDG") != "1":
        pytest.skip("set SHH_LIVE_DDG=1 to send a real query to DuckDuckGo")
    try:
        hits = search("python httpx", 5, searxng_url=None, brave_key=None)
    except WebError as e:
        pytest.skip(f"DuckDuckGo did not answer the search: {e}")
    assert hits and all(h.url.startswith(("https://", "http://")) for h in hits)
    assert not any("duckduckgo.com" in h.url for h in hits)


def test_searxng_json():
    s = Server(lambda r: httpx.Response(200, json=SEARX))
    hits = search("hello world", 5, searxng_url="https://searx.example/", brave_key=KEY, http_factory=s.factory)
    assert hits == [SearchHit("One & only", "https://one.example/", "first hit"),
                    SearchHit("two.example", "http://two.example/p", "")]
    req = s.requests[0]
    assert req.url.path == "/search" and req.url.params["q"] == "hello world" and req.url.params["format"] == "json"
    assert "x-subscription-token" not in req.headers  # the Brave key never goes to SearXNG
    assert req.headers["user-agent"] == "shh-code"


def test_searxng_under_a_path_and_local_http():
    s = Server(lambda r: httpx.Response(200, json={"results": []}))
    search("q", 3, searxng_url="http://localhost:8888/searx", brave_key=None, http_factory=s.factory)
    search("q", 3, searxng_url="http://127.0.0.1:8080", brave_key=None, http_factory=s.factory)
    assert [str(r.url).split("?")[0] for r in s.requests] == ["http://localhost:8888/searx/search",
                                                             "http://127.0.0.1:8080/search"]


@pytest.mark.parametrize("url", ["http://searx.example/", "ftp://searx.example/", "https://u:p@searx.example/",
                                 "http://192.168.1.5:8080/", "not a url", "file:///tmp/x"])
def test_searxng_url_must_be_https_or_local(url):
    with pytest.raises(WebBlocked):
        search("q", 3, searxng_url=url, brave_key=None, http_factory=lambda: pytest.fail("network"))


def test_searxng_without_json_format():
    s = Server(lambda r: httpx.Response(200, text="<html>"))
    with pytest.raises(WebError, match="format=json"):
        search("q", 3, searxng_url="https://s.example", brave_key=None, http_factory=s.factory)


def test_brave():
    s = Server(lambda r: httpx.Response(200, json=BRAVE))
    hits = search("rust async", 1, searxng_url=None, brave_key=KEY, http_factory=s.factory)
    assert hits == [SearchHit("B1", "https://b1.example/", "the best")]
    req = s.requests[0]
    assert str(req.url).startswith(localsearch.BRAVE_URL)
    assert req.headers["x-subscription-token"] == KEY and req.url.params["count"] == "1"
    assert req.headers["user-agent"] == "shh-code"


def test_brave_no_web_section():
    s = Server(lambda r: httpx.Response(200, json={"type": "search"}))
    assert search("q", 5, searxng_url=None, brave_key=KEY, http_factory=s.factory) == []


def test_max_results_clamped():
    s = Server(lambda r: httpx.Response(200, json=BRAVE))
    search("q", 500, searxng_url=None, brave_key=KEY, http_factory=s.factory)
    search("q", 0, searxng_url=None, brave_key=KEY, http_factory=s.factory)
    assert [r.url.params["count"] for r in s.requests] == ["20", "1"]


@pytest.mark.parametrize("status,msg", [(401, "refused"), (403, "refused"), (429, "rate limiting"), (500, "HTTP 500")])
def test_http_errors(status, msg):
    s = Server(lambda r: httpx.Response(status, json={"error": KEY}))
    with pytest.raises(WebError, match=msg) as e:
        search("q", 5, searxng_url=None, brave_key=KEY, http_factory=s.factory)
    assert KEY not in str(e.value)


def test_network_error():
    def boom(r):
        raise httpx.ConnectError("down")
    with pytest.raises(WebError, match="network error"):
        search("q", 5, searxng_url=None, brave_key=KEY, http_factory=Server(boom).factory)


@pytest.mark.parametrize("q", ["", "   ", "x" * 401])
def test_bad_queries(q):
    with pytest.raises(WebError):
        search(q, 5, searxng_url=None, brave_key=KEY, http_factory=lambda: pytest.fail("network"))

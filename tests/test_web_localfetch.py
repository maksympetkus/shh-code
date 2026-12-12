"""localfetch: the SSRF guard, resolve-then-connect, redirects, size cap and content types (all offline)."""
from __future__ import annotations

import gzip
import ipaddress
import threading
import time
import zlib
from types import SimpleNamespace

import httpcore
import httpx
import pytest

from shh_code.web import localfetch
from shh_code.web.localfetch import blocked_reason, fetch
from shh_code.web.types import NeedsProxyDNS, RedirectElsewhere, WebBlocked, WebError

PUBLIC = "93.184.215.14"


@pytest.fixture(autouse=True)
def _no_proxy(monkeypatch):
    for k in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(k, raising=False)


class Net:
    """Fake DNS plus a fake web server; records what was resolved and which transports were made."""

    def __init__(self, pages=None, dns=None):
        self.pages = pages or {}
        self.dns = dns or {}
        self.resolved, self.transports, self.requests = [], [], []

    def resolver(self, host, port):
        self.resolved.append(host)
        return self.dns.get(host, [PUBLIC])

    def factory(self, host, address, proxy):
        self.transports.append((host, address, proxy))
        return httpx.MockTransport(self.handle)

    def handle(self, request):
        self.requests.append(request)
        resp = self.pages.get(str(request.url))
        if resp is None:
            return httpx.Response(404)
        return resp() if callable(resp) else resp


def get(net, url, **kw):
    return fetch(url, resolver=net.resolver, transport_factory=net.factory, **kw)


def html(body, **kw):
    return httpx.Response(200, headers={"content-type": "text/html; charset=utf-8"}, text=body, **kw)


# --- happy path -------------------------------------------------------------------------------------

def test_fetches_html_as_text_with_links():
    net = Net({"https://example.org/": html('<p>Hello <a href="/x">there</a></p><script>bad()</script>')})
    page = get(net, "https://example.org/")
    assert page.text == "Hello there [1]" and page.links == ("https://example.org/x",)
    assert (page.url, page.final_url, page.content_type, page.truncated) == (
        "https://example.org/", "https://example.org/", "text/html", False)
    assert net.transports == [("example.org", PUBLIC, None)]


def test_request_headers_are_generic():
    net = Net({"https://example.org/": html("x")})
    get(net, "https://example.org/")
    h = net.requests[0].headers
    assert h["user-agent"] == localfetch.USER_AGENT == "shh-code"
    assert "referer" not in h and "cookie" not in h and "authorization" not in h
    assert h["accept-encoding"] == "identity"


def test_plain_text_and_json():
    net = Net({"https://e.org/t": httpx.Response(200, headers={"content-type": "text/plain"}, text="hi <b>"),
               "https://e.org/j": httpx.Response(200, json={"a": 1})})
    assert get(net, "https://e.org/t").text == "hi <b>"
    assert get(net, "https://e.org/j").text == '{"a":1}'


def test_charset_from_meta():
    body = '<meta charset="iso-8859-1"><p>caf\xe9</p>'.encode("latin-1")
    net = Net({"https://e.org/": httpx.Response(200, headers={"content-type": "text/html"}, content=body)})
    assert get(net, "https://e.org/").text == "café"


# --- scheme, userinfo, names -------------------------------------------------------------------------

@pytest.mark.parametrize("url,why", [
    ("ftp://example.org/", "only https"),
    ("file:///etc/passwd", "only https"),
    ("http://example.org/", "plain http"),
    ("https://user:pw@example.org/", "user name"),
    ("https://user@example.org/", "user name"),
    ("https://localhost/", "local"),
    ("https://foo.localhost/", "local"),
    ("https://printer.local/", "local"),
    ("https://metadata.google.internal/computeMetadata/v1/", "metadata"),
    ("https://instance-data/latest/", "metadata"),
    ("https://intranet/", "single-label"),
    ("https://127.0.0.1/", "loopback"),
    ("https://[::1]/", "loopback"),
    ("https://2130706433/", "loopback"),
    ("https://0x7f.1/", "loopback"),
    ("https://017700000001/", "loopback"),
    ("https://10.0.0.1/", "private"),
    ("https://192.168.1.1:8443/", "private"),
    ("https://169.254.169.254/latest/meta-data/", "metadata"),
    ("https://[fd00:ec2::254]/", "metadata"),
    ("https://100.64.1.1/", "private, shared"),
    ("https://0.0.0.0/", "unspecified"),
    ("https://[::ffff:127.0.0.1]/", "wrapping a loopback"),
    ("https://[::ffff:10.1.2.3]/", "wrapping"),
    ("https://[2002:a00:1::]/", "wrapping"),
    ("https://[64:ff9b::a9fe:a9fe]/", "wrapping"),
    ("https://[fe80::1]/", "link-local"),
    ("https://[fc00::1]/", "private"),
    ("https://224.0.0.1/", "multicast"),
    ("https://240.0.0.1/", "reserved"),
])
def test_guard_refuses_without_touching_the_network(url, why):
    net = Net()
    with pytest.raises(WebBlocked, match=why):
        get(net, url)
    assert net.resolved == [] and net.transports == [] and net.requests == []


def test_http_allowed_when_asked():
    net = Net({"http://example.org/": html("ok")})
    assert get(net, "http://example.org/", allow_http=True).text == "ok"


def test_non_default_port_is_fine():
    net = Net({"https://example.org:8443/": html("ok")})
    assert get(net, "https://example.org:8443/").text == "ok"


def test_public_ip_literal_is_fine_and_not_resolved():
    net = Net({f"https://{PUBLIC}/": html("ok")})
    assert get(net, f"https://{PUBLIC}/").text == "ok"
    assert net.resolved == [] and net.transports == [(PUBLIC, PUBLIC, None)]


# --- resolution ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("answers", [["127.0.0.1"], [PUBLIC, "10.0.0.5"], ["::1"], ["169.254.169.254"],
                                     ["::ffff:192.168.0.1"], ["100.100.100.200"]])
def test_every_resolved_address_must_be_public(answers):
    net = Net(dns={"evil.example": answers})
    with pytest.raises(WebBlocked, match="resolves to"):
        get(net, "https://evil.example/")
    assert net.transports == [] and net.requests == []


def test_resolution_failure_is_a_web_error():
    def bad(host, port):
        raise OSError("nxdomain")
    with pytest.raises(WebError, match="could not resolve") as e:
        fetch("https://nx.example/", resolver=bad, transport_factory=lambda *a: pytest.fail("connected"))
    assert not isinstance(e.value, WebBlocked)


def test_connection_goes_to_the_checked_address():
    """The default transport connects to the address the guard checked, never re-resolving the name."""
    calls = []

    class Inner(httpcore.NetworkBackend):
        def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
            calls.append((host, port))
            raise httpcore.ConnectError("stop here")

    backend = localfetch._CheckedAddressBackend("example.org", ["203.0.113.9", PUBLIC], Inner())
    with pytest.raises(httpcore.ConnectError):
        backend.connect_tcp("example.org", 443)
    assert calls == [("203.0.113.9", 443), (PUBLIC, 443)]
    with pytest.raises(httpcore.ConnectError, match="refusing"):
        backend.connect_tcp("other.example", 443)


def test_default_transport_uses_checked_address(monkeypatch):
    seen = []

    class Inner(httpcore.NetworkBackend):
        def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
            seen.append(host)
            raise httpcore.ConnectError("offline test")

    orig = localfetch._CheckedAddressBackend.__init__
    monkeypatch.setattr(localfetch._CheckedAddressBackend, "__init__",
                        lambda self, host, addrs, inner=None: orig(self, host, addrs, Inner()))
    with pytest.raises(WebError, match="network error"):
        fetch("https://example.org/", resolver=lambda h, p: [PUBLIC])
    assert seen == [PUBLIC]


# --- redirects -----------------------------------------------------------------------------------------

def redirect(to, status=302):
    return httpx.Response(status, headers={"location": to})


def test_same_host_redirects_are_followed_and_rechecked():
    net = Net({"https://a.example/": redirect("/x"), "https://a.example/x": html("there")},
              dns={"a.example": [PUBLIC]})
    page = get(net, "https://a.example/")
    assert page.text == "there" and page.final_url == "https://a.example/x" and page.url == "https://a.example/"
    assert net.resolved == ["a.example", "a.example"]


@pytest.mark.parametrize("target", ["https://b.example/x", "https://A.example.:8443/", "https://sub.a.example/",
                                    "https://a.example:444/", "https://a.example:80/"])
def test_a_redirect_to_another_host_or_port_stops_before_anything_is_sent_there(target):
    net = Net({"https://a.example/": redirect(target), "https://b.example/x": html("there"),
               "https://a.example.:8443/": html("port")})
    with pytest.raises(RedirectElsewhere) as e:
        get(net, "https://a.example/")
    assert e.value.target.lower() == target.lower() and e.value.source == "https://a.example/"
    assert e.value.kind == "redirect to another site"
    assert net.resolved == ["a.example"] and len(net.requests) == 1  # the new host was not even resolved


@pytest.mark.parametrize("target", ["https://127.0.0.1/", "https://localhost/admin", "http://localhost/",
                                    "file:///etc/passwd"])
def test_redirect_to_a_refused_target_is_blocked(target):
    net = Net({"https://a.example/": redirect(target)}, dns={"inner.example": ["192.168.0.10"]})
    with pytest.raises(WebBlocked) as e:
        get(net, "https://a.example/")
    assert len(net.requests) == 1
    assert e.value.sent  # the first request went out: the model is not told "refused before anything was sent"


def test_same_host_and_port_redirects_continue():
    net = Net({"https://a.example/": redirect("https://A.example:443/x"), "https://a.example/x": html("same"),
               "https://a.example:443/x": html("same")})
    assert get(net, "https://a.example/").text == "same"
    net = Net({"http://a.example:8080/": redirect("https://a.example:8443/x")})
    with pytest.raises(RedirectElsewhere):  # an upgrade to TLS on another port is a new service: asked
        get(net, "http://a.example:8080/", allow_http=True)
    net = Net({"http://a.example/": redirect("https://a.example/x"), "https://a.example/x": html("tls")})
    assert get(net, "http://a.example/", allow_http=True).text == "tls"  # 80 -> 443 upgrade: followed


def test_an_approved_http_url_follows_http_redirects_on_its_own_host():
    net = Net({"http://a.example/": redirect("http://a.example/next"), "http://a.example/next": redirect("/last"),
               "http://a.example/last": html("x")})
    page = get(net, "http://a.example/", allow_http=True)
    assert page.text == "x" and page.final_url == "http://a.example/last" and len(net.requests) == 3


@pytest.mark.parametrize("start,target", [
    ("http://a.example/", "http://b.example/"),         # http to another host: asked again
    ("http://a.example/", "http://www.a.example/"),     # the www. rule is for https only
    ("http://a.example/", "http://a.example:8080/"),    # another port
    ("https://a.example/", "http://a.example/next"),    # https -> http: asked again, with the http warning
])
def test_other_redirects_to_plain_http_are_asked_again(start, target):
    net = Net({start: redirect(target)})
    with pytest.raises(RedirectElsewhere) as e:
        get(net, start, allow_http=True)
    assert e.value.http and e.value.target == target and e.value.sent and len(net.requests) == 1


def test_http_to_https_on_the_same_host_is_followed():
    net = Net({"http://a.example/": redirect("https://a.example/next"), "https://a.example/next": html("tls")})
    assert get(net, "http://a.example/", allow_http=True).text == "tls"


def test_http_is_never_allowed_without_the_approval():
    with pytest.raises(WebBlocked, match="plain http"):
        get(Net(), "http://a.example/")


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_deadline_covers_all_hops():
    clock = Clock()

    def slow_redirect(to):
        def r():
            clock.t += 8
            return redirect(to)
        return r
    pages = {f"https://a.example/{i}": slow_redirect(f"/{i + 1}") for i in range(5)}
    pages["https://a.example/5"] = html("late")
    with pytest.raises(WebError, match="timed out") as e:
        get(Net(pages), "https://a.example/0", timeout=20, clock=clock)
    assert e.value.kind == "timeout" and clock.t == 24  # three hops of 8 s, then the deadline stops it


def test_deadline_and_cancel_are_checked_while_reading():
    clock = Clock()

    def body():
        for _ in range(100):
            clock.t += 1
            yield b"x" * 100
    net = Net({"https://e.org/": lambda: httpx.Response(200, headers={"content-type": "text/plain"},
                                                        content=body())})
    with pytest.raises(WebError, match="timed out"):
        get(net, "https://e.org/", timeout=10, clock=clock)
    assert clock.t < 15
    flag = []

    def body2():
        for i in range(100):
            if i == 3:
                flag.append(1)
            yield b"y" * 100
    net = Net({"https://e.org/": lambda: httpx.Response(200, headers={"content-type": "text/plain"},
                                                        content=body2())})
    with pytest.raises(KeyboardInterrupt):
        get(net, "https://e.org/", cancelled=lambda: bool(flag))
    with pytest.raises(KeyboardInterrupt):  # cancelled before anything is sent
        get(Net(), "https://e.org/", cancelled=lambda: True)


def test_per_read_timeout_is_bounded_by_the_deadline():
    seen = []

    def factory(host, address, proxy):
        def handle(request):
            seen.append(request.extensions["timeout"])
            return html("ok")
        return httpx.MockTransport(handle)
    fetch("https://e.org/", resolver=lambda h, p: [PUBLIC], transport_factory=factory, timeout=60)
    fetch("https://e.org/", resolver=lambda h, p: [PUBLIC], transport_factory=factory, timeout=3)
    assert seen[0]["read"] == localfetch.READ_SLICE and seen[1]["read"] <= 3


@pytest.mark.parametrize("url,kind", [
    ("http://169.254.169.254/latest/meta-data/", "blocked: private address"),
    ("https://[::ffff:169.254.169.254]/", "blocked: private address"),
    ("https://[fd00:ec2::254]/", "blocked: private address"),
    ("https://0x7f000001/", "blocked: private address"),
    ("https://localhost/", "blocked: internal host name"),
    ("https://metadata.google.internal/", "blocked: internal host name"),
    ("https://db.internal/", "blocked: internal host name"),
    ("https://printer.local/", "blocked: internal host name"),
    ("https://u:p@example.org/", "blocked: credentials in URL"),
    ("ftp://example.org/", "blocked: scheme"),
])
def test_check_target_needs_no_network(url, kind):
    with pytest.raises(WebBlocked) as e:
        localfetch.check_target(url)
    assert e.value.kind == kind


def test_redirect_cookies_are_not_carried():
    net = Net({"https://a.example/": httpx.Response(302, headers={"location": "/b", "set-cookie": "s=1; Path=/"}),
               "https://a.example/b": html("ok")})
    get(net, "https://a.example/")
    assert "cookie" not in net.requests[1].headers


def test_at_most_five_redirects():
    pages = {f"https://a.example/{i}": redirect(f"/{i + 1}") for i in range(10)}
    pages["https://a.example/5"] = html("five")
    net = Net(pages)
    assert get(net, "https://a.example/0").text == "five"
    pages["https://a.example/5"] = redirect("/6")
    with pytest.raises(WebError, match="redirects"):
        get(Net(pages), "https://a.example/0")


def test_redirect_without_location():
    with pytest.raises(WebError, match="Location"):
        get(Net({"https://a.example/": httpx.Response(301)}), "https://a.example/")


# --- body ------------------------------------------------------------------------------------------------

def test_size_cap_enforced_while_streaming():
    produced = []

    def body():
        for _ in range(1000):
            produced.append(1)
            yield b"x" * 1000

    net = Net({"https://e.org/": lambda: httpx.Response(200, headers={"content-type": "text/plain"},
                                                        content=body())})
    page = get(net, "https://e.org/", max_bytes=5000)
    assert page.truncated and len(page.text) == 5000 and len(produced) < 10


def test_exact_size_is_not_truncated():
    net = Net({"https://e.org/": httpx.Response(200, headers={"content-type": "text/plain"}, text="abc")})
    page = get(net, "https://e.org/", max_bytes=3)
    assert page.text == "abc" and not page.truncated


@pytest.mark.parametrize("ctype,msg", [("application/pdf", "PDF"), ("image/png", "unsupported"),
                                       ("application/octet-stream", "binary data"), ("", "unsupported")])
def test_content_types_refused(ctype, msg):
    net = Net({"https://e.org/": httpx.Response(200, headers={"content-type": ctype} if ctype else {},
                                                content=b"%PDF")})
    with pytest.raises(WebError, match=msg):
        get(net, "https://e.org/")


def test_xhtml_is_read_as_html():
    net = Net({"https://e.org/": httpx.Response(200, headers={"content-type": "application/xhtml+xml"},
                                                text="<p>x<script>y</script></p>")})
    assert get(net, "https://e.org/").text == "x"


def test_http_error_status():
    with pytest.raises(WebError, match="HTTP 404"):
        get(Net(), "https://e.org/missing")


def test_network_errors_become_web_errors():
    def boom(request):
        raise httpx.ConnectError("refused")
    with pytest.raises(WebError, match="network error"):
        fetch("https://e.org/", resolver=lambda h, p: [PUBLIC],
              transport_factory=lambda *a: httpx.MockTransport(boom))



def test_certificate_failure_says_so_and_names_the_proxy(monkeypatch):
    # seen live: a sandbox proxy that blocks a site answers its CONNECT with its own certificate
    monkeypatch.setenv("HTTPS_PROXY", "http://gateway.proxy.example:3128")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)

    def boom(request):
        raise httpx.ConnectError("[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: self-signed "
                                 "certificate in certificate chain (_ssl.c:1081)")
    with pytest.raises(WebError, match=r"issuer this machine does not trust.*possibly a network-policy "
                                       r"interception") as e:
        fetch("https://e.org/", resolver=lambda h, p: [PUBLIC],
              transport_factory=lambda *a: httpx.MockTransport(boom))
    assert "via proxy gateway.proxy.example" in str(e.value) and e.value.kind == "TLS failure: possible interception"

    def expired(request):
        raise httpx.ConnectError("[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: certificate has "
                                 "expired (_ssl.c:1081)")
    with pytest.raises(WebError, match=r"TLS certificate of e\.org or of the proxy gateway\.proxy\.example "
                                       r"could not be verified") as e:
        fetch("https://e.org/", resolver=lambda h, p: [PUBLIC],
              transport_factory=lambda *a: httpx.MockTransport(expired))
    assert e.value.kind == "TLS failure"

# --- proxy mode ----------------------------------------------------------------------------------------------

def test_proxy_mode_without_local_dns(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:3128")
    monkeypatch.setenv("NO_PROXY", "")

    def nodns(host, port):
        raise OSError("no DNS here")
    seen = []

    def factory(host, address, proxy):
        seen.append((host, address, proxy))
        return httpx.MockTransport(lambda r: html("via proxy"))
    with pytest.raises(NeedsProxyDNS, match="proxy_dns") as e:
        fetch("https://example.org/", resolver=nodns, transport_factory=factory)
    assert e.value.kind == "blocked: unresolvable host" and seen == []
    assert e.value.host == "example.org" and e.value.proxy == "proxy.example" and not e.value.sent
    # the user's yes for this host (proxy_dns_hosts) covers that host only
    with pytest.raises(NeedsProxyDNS):
        fetch("https://example.org/", resolver=nodns, transport_factory=factory, proxy_dns_hosts={"other.org"})
    assert fetch("https://example.org/", resolver=nodns, transport_factory=factory,
                 proxy_dns_hosts={"Example.org."}).text == "via proxy"
    seen.clear()
    # the user's opt-in (web.proxy_dns: true) lets the proxy resolve it
    assert fetch("https://example.org/", resolver=nodns, transport_factory=factory, proxy_dns=True).text == "via proxy"
    assert seen == [("example.org", None, "http://proxy.example:3128")]


def test_proxy_mode_resolves_and_checks_locally_first(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:3128")
    monkeypatch.setenv("NO_PROXY", "")
    net = Net({"https://example.org/": html("ok")})
    assert get(net, "https://example.org/").text == "ok"
    assert net.resolved == ["example.org"] and net.transports == [("example.org", PUBLIC, "http://proxy.example:3128")]
    with pytest.raises(WebBlocked):  # proxy_dns does not excuse a private local answer
        fetch("https://evil.example/", resolver=lambda h, p: ["10.0.0.1"], proxy_dns=True,
              transport_factory=lambda *a: pytest.fail("connected"))


def test_proxy_for_names_the_proxy_host(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://user:pw@proxy.example:3128")
    monkeypatch.setenv("NO_PROXY", "skip.example")
    monkeypatch.setenv("no_proxy", "skip.example")
    assert localfetch.proxy_for("https://example.org/") == "proxy.example"
    assert localfetch.proxy_for("https://skip.example/") is None
    monkeypatch.delenv("HTTPS_PROXY")
    assert localfetch.proxy_for("https://example.org/") is None


def test_proxy_mode_still_checks_local_answers_and_literals(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:3128")
    monkeypatch.setenv("NO_PROXY", "")
    with pytest.raises(WebBlocked):
        fetch("https://evil.example/", resolver=lambda h, p: ["10.0.0.1"],
              transport_factory=lambda *a: pytest.fail("connected"))
    with pytest.raises(WebBlocked):
        fetch("https://10.0.0.1/", transport_factory=lambda *a: pytest.fail("connected"))


# --- the address classifier -------------------------------------------------------------------------------

@pytest.mark.parametrize("addr", ["8.8.8.8", "1.1.1.1", "2606:4700:4700::1111", "64:ff9b::808:808"])
def test_public_addresses_pass(addr):
    assert blocked_reason(ipaddress.ip_address(addr)) is None


@pytest.mark.parametrize("addr", ["2001:0:4136:e378:8000:63bf:3fff:fdd2", "::7f00:1", "fec0::1", "ff02::1",
                                  "198.18.0.1", "192.0.0.1", "255.255.255.255", "64:ff9b:1::1"])
def test_odd_addresses_are_blocked(addr):
    assert blocked_reason(ipaddress.ip_address(addr)) is not None


@pytest.mark.live
def test_live_fetch():  # pragma: no cover - network
    page = fetch("https://example.com/")
    assert page.text


def test_idn_hosts_are_checked_and_connected_as_punycode():
    net = Net({"https://xn--bcher-kva.example/": html("books")})
    assert get(net, "https://b\u00fccher.example/").text == "books"
    assert net.resolved == ["xn--bcher-kva.example"] and net.transports[0][0] == "xn--bcher-kva.example"
    backend = localfetch._CheckedAddressBackend("xn--bcher-kva.example", [PUBLIC], inner=None)
    with pytest.raises(httpcore.ConnectError):
        backend.connect_tcp("b\u00fccher.example", 443)




# --- content codings (H1) ---------------------------------------------------------------------------------

def raw(body: bytes, encoding: str | None, ctype: str = "text/plain; charset=utf-8", status: int = 200):
    headers = {"content-type": ctype}
    if encoding is not None:
        headers["content-encoding"] = encoding
    return httpx.Response(status, headers=headers, stream=httpx.ByteStream(body))


def _deflate(data: bytes, wbits: int) -> bytes:
    c = zlib.compressobj(6, zlib.DEFLATED, wbits)
    return c.compress(data) + c.flush()


@pytest.mark.parametrize("encoding,body", [
    ("gzip", gzip.compress(b"hello gzip")), (" GZIP ", gzip.compress(b"hello gzip")),
    ("x-gzip", gzip.compress(b"hello gzip")), ("identity, gzip", gzip.compress(b"hello gzip")),
    ("deflate", _deflate(b"hello gzip", 15)), ("deflate", _deflate(b"hello gzip", -15)),
])
def test_gzip_and_deflate_sent_anyway_are_decoded(encoding, body):
    net = Net({"https://e.org/": raw(body, encoding)})
    assert get(net, "https://e.org/").text == "hello gzip"
    assert net.requests[0].headers["accept-encoding"] == "identity"  # still never asked for


def test_the_size_cap_counts_decoded_bytes_and_stops_a_decompression_bomb(monkeypatch):
    bomb = gzip.compress(b"A" * 30_000_000, compresslevel=9)  # 30 MB from about 30 KB
    steps = []
    real = localfetch._Inflater.step

    def step(self, data, limit):
        out = real(self, data, limit)
        steps.append(len(out))
        return out
    monkeypatch.setattr(localfetch._Inflater, "step", step)
    net = Net({"https://e.org/": raw(bomb, "gzip")})
    page = get(net, "https://e.org/", max_bytes=100_000)
    assert page.truncated and len(page.text) == 100_000
    assert sum(steps) <= 100_001  # never inflated past the cap


def test_a_corrupt_gzip_body_is_a_clear_error():
    net = Net({"https://e.org/": raw(b"\x1f\x8b\x08\x00garbage-garbage", "gzip")})
    with pytest.raises(WebError, match="corrupt") as e:
        get(net, "https://e.org/")
    assert e.value.kind == "bad content encoding"


@pytest.mark.parametrize("encoding", ["utf-8", "identity", "UTF8", "gzip"])
def test_a_bogus_encoding_on_a_plain_text_body_is_ignored(encoding):
    net = Net({"https://e.org/": raw(b"just text, no compression", encoding)})
    assert get(net, "https://e.org/").text == "just text, no compression"


def test_an_unknown_encoding_on_a_binary_body_is_refused():
    net = Net({"https://e.org/": raw(b"\x00\x01\x02\x03binary", "utf-8")})
    with pytest.raises(WebError, match="unknown content encoding") as e:
        get(net, "https://e.org/")
    assert e.value.kind == "unsupported content encoding"


@pytest.mark.parametrize("encoding", ["br", "zstd", "gzip, br"])
def test_codings_without_a_decoder_are_refused_plainly(encoding):
    net = Net({"https://e.org/": raw(b"\x1b\x00\x00binary", encoding)})
    with pytest.raises(WebError, match="gzip and deflate|several content encodings") as e:
        get(net, "https://e.org/")
    assert e.value.kind == "unsupported content encoding"


# --- content types and status (H2, N4) -----------------------------------------------------------------------

@pytest.mark.parametrize("ctype", ["text/markdown", "text/csv", "text/xml", "application/xml", "application/rss+xml",
                                   "application/atom+xml", "application/vnd.api+json", "application/ld+json",
                                   "application/json", "text/x-python"])
def test_text_like_types_are_read_as_plain_text(ctype):
    net = Net({"https://e.org/": httpx.Response(200, headers={"content-type": ctype}, text="<a>x</a> # y")})
    page = get(net, "https://e.org/")
    assert page.text == "<a>x</a> # y" and page.content_type == ctype


def test_a_pdf_refusal_points_to_the_html_page():
    net = Net({"https://arxiv.org/pdf/1": httpx.Response(200, headers={"content-type": "application/pdf"},
                                                          content=b"%PDF")})
    with pytest.raises(WebError, match="HTML page.*/abs/"):
        get(net, "https://arxiv.org/pdf/1")


def test_any_2xx_with_a_body_is_read_and_204_is_an_empty_page():
    net = Net({"https://e.org/a": httpx.Response(203, headers={"content-type": "text/plain"}, text="cdn copy"),
               "https://e.org/b": httpx.Response(204)})
    assert get(net, "https://e.org/a").text == "cdn copy"
    page = get(net, "https://e.org/b")
    assert page.text == "" and not page.truncated


# --- www. redirects (H3) ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("start,target", [("https://python.org/", "https://www.python.org/"),
                                          ("https://www.python.org/x", "https://python.org/x")])
def test_a_redirect_that_only_adds_or_drops_www_is_followed_and_recorded(start, target):
    net = Net({start: redirect(target), target: html("docs")})
    page = get(net, start)
    assert page.text == "docs" and page.final_url == target and page.www_hops == (target,)
    assert net.resolved == [httpx.URL(start).host, httpx.URL(target).host]  # the new host went through the guard


def test_a_www_redirect_still_goes_through_the_guard():
    net = Net({"https://python.org/": redirect("https://www.python.org/")}, dns={"www.python.org": ["10.0.0.7"]})
    with pytest.raises(WebBlocked, match="10.0.0.7") as e:
        get(net, "https://python.org/")
    assert e.value.sent and len(net.requests) == 1


@pytest.mark.parametrize("target", ["https://www.python.org:8443/", "https://wwwpython.org/", "https://ww.python.org/",
                                    "https://www.www.python.org/", "https://docs.python.org/"])
def test_other_host_changes_are_still_asked(target):
    net = Net({"https://python.org/": redirect(target)})
    with pytest.raises(RedirectElsewhere):
        get(net, "https://python.org/")


# --- proxies (H5, N1, N3) ----------------------------------------------------------------------------------------

def _via_proxy(monkeypatch, url="http://proxy.example:3128"):
    for k in ("HTTPS_PROXY", "HTTP_PROXY"):
        monkeypatch.setenv(k, url)
    monkeypatch.setenv("NO_PROXY", "")
    monkeypatch.setenv("no_proxy", "")


def test_a_refused_connect_is_reported_as_a_network_policy(monkeypatch):
    _via_proxy(monkeypatch)

    def refused(request):
        raise httpx.ProxyError("403 Forbidden")
    with pytest.raises(WebError, match=r"the proxy or firewall refused e\.org: a network policy, not shh") as e:
        fetch("https://e.org/", resolver=lambda h, p: [PUBLIC], transport_factory=lambda *a: httpx.MockTransport(refused))
    assert e.value.kind == "blocked by network policy" and "403 Forbidden" in str(e.value)


def test_a_407_is_the_proxy_and_its_first_line_is_shown(monkeypatch):
    _via_proxy(monkeypatch)
    net = Net({"https://e.org/": httpx.Response(407, text="Proxy login needed\nsecond line")})
    with pytest.raises(WebError, match='network policy.*it said: "Proxy login needed"') as e:
        get(net, "https://e.org/")
    assert e.value.kind == "blocked by network policy" and "second line" not in str(e.value)


def test_a_plain_http_403_through_a_proxy_names_the_proxy(monkeypatch):
    _via_proxy(monkeypatch)
    net = Net({"http://e.org/": httpx.Response(403, headers={"content-type": "text/plain"},
                                               text="Forbidden by e.org\n\nmore")})
    with pytest.raises(WebError, match='via proxy proxy.example: the proxy or firewall may have refused it.*'
                                       '"Forbidden by e.org"') as e:
        get(net, "http://e.org/", allow_http=True)
    assert e.value.kind == "http status 403"
    # over plain http the policy body alone proves nothing (a site can write it): without a proxy's own header
    # it is the site's 403, with one (Via) the proxy's refusal (tests/test_web_blocked.py has the rest)
    approval = "Approval required for e.org:80.\n\nmore"
    net = Net({"http://e.org/": httpx.Response(403, headers={"content-type": "text/plain"}, text=approval)})
    with pytest.raises(WebError, match="may have refused it") as e:
        get(net, "http://e.org/", allow_http=True)
    assert e.value.kind == "http status 403" and not hasattr(e.value, "how")
    net = Net({"http://e.org/": httpx.Response(403, headers={"content-type": "text/plain", "via": "1.1 proxy"},
                                               text=approval)})
    with pytest.raises(WebError, match='refused e.org: a network policy.*"Approval required for e.org:80."') as e:
        get(net, "http://e.org/", allow_http=True)
    assert e.value.kind == "blocked by network policy" and getattr(e.value, "how", "") == "approval"
    net = Net({"https://e.org/": httpx.Response(500)})
    with pytest.raises(WebError, match=r"^HTTP 500 from e\.org via proxy proxy\.example$"):
        get(net, "https://e.org/")


def test_a_socks_proxy_without_socksio_is_a_plain_error(monkeypatch):
    try:
        import socksio  # noqa: F401
        pytest.skip("socksio is installed")
    except ImportError:
        pass
    for k in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy", "NO_PROXY", "no_proxy"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ALL_PROXY", "socks5://127.0.0.1:1080")
    with pytest.raises(WebError, match="SOCKS proxies need the socksio package") as e:
        fetch("https://e.org/", resolver=lambda h, p: [PUBLIC])
    assert e.value.kind == "socks proxy unsupported"


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """A CA known only through SSL_CERT_FILE, an HTTPS server for www.fixture.test on loopback, and the guard
    told that this loopback address is public (nothing else changes)."""
    import tls_lab
    ca = tls_lab.CA("shh test root")
    bundle = tmp_path / "bundle.pem"
    bundle.write_bytes(ca.pem())
    monkeypatch.setenv("SSL_CERT_FILE", str(bundle))
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    monkeypatch.setattr(localfetch, "blocked_reason", lambda ip: None)
    server = tls_lab.Server(ca.server_context(tls_lab.HOST, tmp_path))
    yield SimpleNamespace(mod=tls_lab, ca=ca, server=server, tmp=tmp_path,
                          url=f"https://{tls_lab.HOST}:{server.port}/")
    server.close()


def test_a_ca_from_ssl_cert_file_is_trusted_directly_and_through_a_proxy(lab, monkeypatch):
    page = fetch(lab.url, resolver=lambda h, p: ["127.0.0.1"], timeout=10)
    assert page.text == "hello over tls"
    proxy = lab.mod.Proxy(lab.server.port)
    try:
        _via_proxy(monkeypatch, proxy.url)
        page = fetch(lab.url, resolver=lambda h, p: ["127.0.0.1"], timeout=10)
        assert page.text == "hello over tls" and proxy.connects == [f"{lab.mod.HOST}:{lab.server.port}"]
    finally:
        proxy.close()


def test_a_real_connect_refusal_says_network_policy(lab, monkeypatch):
    proxy = lab.mod.Proxy(lab.server.port, mode="refuse")
    try:
        _via_proxy(monkeypatch, proxy.url)
        with pytest.raises(WebError, match="refused www.fixture.test: a network policy, not shh") as e:
            fetch(lab.url, resolver=lambda h, p: ["127.0.0.1"], timeout=10)
        assert e.value.kind == "blocked by network policy"
    finally:
        proxy.close()


def test_an_intercepting_proxys_403_is_a_network_policy(lab, monkeypatch):
    # like this sandbox's proxy: CONNECT accepted, TLS from its own CA (trusted through SSL_CERT_FILE), then 403
    proxy_ca = lab.mod.CA("Example Sandboxes Proxy CA", org="Example Sandboxes")
    (lab.tmp / "bundle.pem").write_bytes(lab.ca.pem() + proxy_ca.pem())
    proxy = lab.mod.Proxy(lab.server.port, mode="intercept",
                          intercept_ctx=proxy_ca.server_context(lab.mod.HOST, lab.tmp))
    try:
        _via_proxy(monkeypatch, proxy.url)
        with pytest.raises(WebError, match=r'network policy, not shh \(proxy 127\.0\.0\.1, HTTP 403; it said: '
                                           r'"Approval required for www\.fixture\.test:\d+\."\)') as e:
            fetch(lab.url, resolver=lambda h, p: ["127.0.0.1"], timeout=10)
        assert e.value.kind == "blocked by network policy"
    finally:
        proxy.close()


# --- Happy Eyeballs-lite (N2) -----------------------------------------------------------------------------------

class SlowNet:
    """An inner network backend: addresses in `dead` hang until their timeout, the rest connect at once."""

    def __init__(self, dead):
        self.dead, self.tried, self.closed, self.lock = set(dead), [], [], threading.Lock()

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        with self.lock:
            self.tried.append((host, timeout))
        if host in self.dead:
            time.sleep(timeout)
            raise httpcore.ConnectTimeout(f"{host} timed out")
        return SimpleNamespace(ip=host, close=lambda: self.closed.append(host))


def test_families_interleave_and_a_dead_ipv6_path_costs_one_stagger():
    inner = SlowNet(dead={"2001:db8::1", "2001:db8::2"})
    b = localfetch._CheckedAddressBackend("e.org", ["2001:db8::1", "2001:db8::2", "93.184.215.14"], inner,
                                          attempt=1.0, stagger=0.05)
    t = time.monotonic()
    stream = b.connect_tcp("e.org", 443, timeout=5)
    assert stream.ip == "93.184.215.14" and time.monotonic() - t < 0.5
    assert [h for h, _ in inner.tried] == ["2001:db8::1", "93.184.215.14"]  # v4 tried second, not third


def test_each_attempt_is_capped_and_all_stay_within_the_deadline():
    inner = SlowNet(dead={"2001:db8::1", "198.51.100.1", "2001:db8::2"})
    b = localfetch._CheckedAddressBackend("e.org", ["2001:db8::1", "2001:db8::2", "198.51.100.1"], inner,
                                          attempt=0.2, stagger=0.05)
    t = time.monotonic()
    with pytest.raises(httpcore.ConnectTimeout):
        b.connect_tcp("e.org", 443, timeout=0.6)
    assert time.monotonic() - t < 1.0
    assert all(limit <= 0.2 for _, limit in inner.tried)
    assert {h for h, _ in inner.tried} <= {"2001:db8::1", "2001:db8::2", "198.51.100.1"}  # checked addresses only


def test_the_losers_of_the_race_are_closed():
    inner = SlowNet(dead=set())
    b = localfetch._CheckedAddressBackend("e.org", ["93.184.215.14", "2606:4700::1"], inner, attempt=1.0, stagger=0)
    assert b.connect_tcp("e.org", 443, timeout=2).ip in ("93.184.215.14", "2606:4700::1")
    end = time.monotonic() + 2
    while len(inner.tried) == 2 and not inner.closed and time.monotonic() < end:
        time.sleep(0.01)
    assert len(inner.tried) == 1 or len(inner.closed) == 1


def test_interleave_order():
    assert localfetch._interleave(["a::1", "a::2", "1.1.1.1", "2.2.2.2", "3.3.3.3"]) == \
        ["a::1", "1.1.1.1", "a::2", "2.2.2.2", "3.3.3.3"]
    assert localfetch._interleave(["1.1.1.1", "a::1"]) == ["1.1.1.1", "a::1"]


# --- what counts as https failing (for the upgrade of an http:// URL, webtools._fetch_from_here) ---------------

def _failing(exc):
    def boom(request):
        raise exc
    return lambda *a: httpx.MockTransport(boom)


def _refused_error():
    try:
        raise ConnectionRefusedError(111, "Connection refused")
    except ConnectionRefusedError as cause:
        try:
            raise httpx.ConnectError("[Errno 111] Connection refused") from cause
        except httpx.ConnectError as e:
            return e


def _tls_error():
    import ssl

    try:
        raise ssl.SSLError(1, "[SSL: WRONG_VERSION_NUMBER] wrong version number (_ssl.c:1000)")
    except ssl.SSLError as cause:
        try:
            raise httpx.ConnectError("[SSL: WRONG_VERSION_NUMBER] wrong version number (_ssl.c:1000)") from cause
        except httpx.ConnectError as e:
            return e


@pytest.mark.parametrize("exc, reason", [
    (_refused_error(), "connection refused"),
    (httpx.ConnectError("[Errno 104] Connection reset by peer"), "connection reset"),
    (_tls_error(), "TLS handshake failed"),
    (httpx.ConnectError("[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: certificate has expired"),
     "certificate not trusted"),
    (httpx.ConnectTimeout("timed out"), "timed out connecting"),
])
def test_transport_and_tls_failures_of_https_are_marked(exc, reason):
    with pytest.raises(WebError) as e:
        fetch("https://e.org/", resolver=lambda h, p: [PUBLIC], transport_factory=_failing(exc))
    assert e.value.https_failed == reason and not e.value.sent
    if reason == "TLS handshake failed":
        assert e.value.kind == "TLS failure" and "WRONG_VERSION_NUMBER" in str(e.value)
    # the same failure on plain http is not an https failure
    with pytest.raises(WebError) as e:
        fetch("http://e.org/", allow_http=True, resolver=lambda h, p: [PUBLIC], transport_factory=_failing(exc))
    assert e.value.https_failed == ""


@pytest.mark.parametrize("exc", [httpx.ReadTimeout("slow"), httpx.ReadError("[Errno 104] Connection reset by peer"),
                                 httpx.ConnectError("refused")])
def test_failures_after_connecting_or_unexplained_are_not_https_failures(exc):
    with pytest.raises(WebError) as e:
        fetch("https://e.org/", resolver=lambda h, p: [PUBLIC], transport_factory=_failing(exc))
    assert e.value.https_failed == ""


def test_an_https_answer_of_any_status_is_https_working():
    for status in (404, 500):
        with pytest.raises(WebError) as e:
            get(Net(pages={"https://e.org/": httpx.Response(status)}), "https://e.org/")
        assert e.value.kind == f"http status {status}" and e.value.sent and e.value.https_failed == ""


def test_a_failure_on_a_redirect_hop_is_not_an_https_failure():
    calls = []

    def factory(host, address, proxy):
        calls.append(host)
        if len(calls) == 1:
            return httpx.MockTransport(lambda r: httpx.Response(301, headers={"location": "https://e.org/b"}))
        return _failing(_tls_error())()
    with pytest.raises(WebError) as e:
        fetch("https://e.org/", resolver=lambda h, p: [PUBLIC], transport_factory=factory)
    assert e.value.sent and e.value.https_failed == "TLS handshake failed"  # sent: webtools does not fall back


def test_a_proxy_that_cannot_reach_the_port_is_an_https_failure(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:3128")
    for status, reason in (("502 Bad Gateway", "the proxy could not connect to it"), ("403 Forbidden", "")):
        with pytest.raises(WebError) as e:
            fetch("https://e.org/", resolver=lambda h, p: [PUBLIC], transport_factory=_failing(httpx.ProxyError(status)))
        assert e.value.https_failed == reason


@pytest.mark.parametrize("url, upgraded", [
    ("http://example.com", "https://example.com"),
    ("http://example.com/a/b?q=1#frag", "https://example.com/a/b?q=1#frag"),
    ("HTTP://Example.com/x", "https://Example.com/x"),
    ("http://example.com:8080/x", "https://example.com:8080/x"),  # the explicit port is kept
    ("http://example.com:80/x", "https://example.com/x"),  # the http default maps to the https default
    ("http://example.com:443/", "https://example.com:443/"),
    ("http://[2001:4860:4860::8888]:80/", "https://[2001:4860:4860::8888]/"),
    ("http://[2001:4860:4860::8888]:8080/", "https://[2001:4860:4860::8888]:8080/"),
    ("https://example.com/", None),
    ("ftp://example.com/", None),
    ("http://example.com:99999/", None),
])
def test_https_upgrade(url, upgraded):
    assert localfetch.https_upgrade(url) == upgraded

"""Local search behind a proxy or firewall that refuses the host (Phase 32: W02-W05, L11, FS02). DuckDuckGo,
SearXNG, Brave and the searx.space list say "the proxy or firewall refused <host>: a network policy, not shh",
as local fetch does, rather than blaming the provider or its configuration; in auto mode a refused pool says so
before falling back to DuckDuckGo. The proxy here answers like the Docker sandbox proxy: a 403 over TLS it
intercepts with its own CA, first line "Approval required for <host>:443."."""
import httpx
import pytest

from shh_code.web import localfetch, localsearch
from shh_code.web.searxpool import PoolBlocked, PoolExhausted
from shh_code.web.types import NETWORK_POLICY, WebError
from test_web_searxpool import Net, backends, pool

PROXY = "http://gateway.example:3128"
POLICY = "the proxy or firewall refused {host}: a network policy, not shh"


@pytest.fixture
def behind_proxy(monkeypatch):
    """Requests go through PROXY, and its TLS certificate comes from the sandbox proxy's CA."""
    monkeypatch.setattr(localfetch, "_env_proxy", lambda scheme, host: PROXY)
    monkeypatch.setattr(localfetch, "_issuer", lambda r: "Docker Sandboxes, Docker Sandboxes Proxy CA")


class Blocked(Net):
    """Net with some hosts refused by the proxy: `how` is "403" (an intercepted 403) or "connect" (a refused
    CONNECT, httpx.ProxyError)."""

    def __init__(self, blocked, how="403", **kw):
        super().__init__(**kw)
        self.blocked, self.how = set(blocked), how

    def handler(self, request):
        host = request.url.host
        if host in self.blocked or "*" in self.blocked:
            self.requests.append(request)
            if self.how == "connect":
                raise httpx.ProxyError("403 Forbidden", request=request)
            return httpx.Response(403, text=f"Approval required for {host}:443.\nAsk your admin.\n")
        return super().handler(request)


def search(net, **kw):
    return localsearch.search("python release notes", 3, http_factory=net.factory(), **kw)


@pytest.mark.parametrize("how", ["403", "connect"])
@pytest.mark.parametrize("provider,kw,host", [
    ("DuckDuckGo", {"searxng_url": None, "brave_key": None}, "html.duckduckgo.com"),
    ("Brave", {"searxng_url": None, "brave_key": "k"}, "api.search.brave.com"),
    ("SearXNG", {"searxng_url": "https://searx.mine.example/", "brave_key": None}, "searx.mine.example"),
])
def test_each_provider_names_the_network_policy(behind_proxy, how, provider, kw, host):
    with pytest.raises(WebError) as e:
        search(Blocked({host}, how), **kw)
    msg = str(e.value)
    assert msg.startswith(POLICY.format(host=host)), msg
    assert e.value.kind == NETWORK_POLICY
    assert "rate limit" not in msg and "bot check" not in msg and "check its configuration" not in msg
    if how == "403":  # the proxy's first line, on screen only (the model gets the kind)
        assert f'it said: "Approval required for {host}:443."' in msg and "Ask your admin" not in msg


def test_the_providers_own_403_is_still_the_providers(monkeypatch):
    # through a proxy, but with the site's own certificate: Brave's 403 is about the key
    monkeypatch.setattr(localfetch, "_env_proxy", lambda scheme, host: PROXY)
    monkeypatch.setattr(localfetch, "_issuer", lambda r: "Let's Encrypt, R11")
    with pytest.raises(WebError, match="Brave Search refused the request|refused the request") as e:
        search(Blocked({"api.search.brave.com"}), searxng_url=None, brave_key="k")
    assert e.value.kind != NETWORK_POLICY


def test_without_a_proxy_a_403_is_the_providers():
    with pytest.raises(WebError) as e:
        search(Blocked({"html.duckduckgo.com"}), searxng_url=None, brave_key=None)
    assert e.value.kind == "refused by provider"


def test_a_407_is_the_proxy(monkeypatch):
    monkeypatch.setattr(localfetch, "_env_proxy", lambda scheme, host: PROXY)

    class Auth(Net):
        def handler(self, request):
            return httpx.Response(407, text="Proxy authentication required\n")

    with pytest.raises(WebError) as e:
        search(Auth(), searxng_url=None, brave_key=None)
    assert e.value.kind == NETWORK_POLICY and "HTTP 407" in str(e.value)


# --- the public pool ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("how", ["403", "connect"])
def test_a_refused_instance_list_is_a_network_block_not_an_empty_pool(behind_proxy, how):
    with pytest.raises(PoolExhausted) as e:
        pool(Blocked({"searx.space"}, how)).pick()
    msg = str(e.value)
    assert msg.startswith("the public SearXNG pool could not be reached: " + POLICY.format(host="searx.space"))
    assert e.value.kind == NETWORK_POLICY and "no public SearXNG instance" not in msg


def test_the_first_refused_instance_stops_the_roll(behind_proxy):
    # rolling on would only meet the same firewall with more hosts: one try, and that one waits to be allowed
    net = Blocked({"beta.example", "gamma.example", "search.alpha.example"})
    told = []
    p = pool(net)
    with pytest.raises(PoolBlocked) as e:
        p.pick(tell=told.append)
    probed = [h for h, _ in net.queries()]
    assert len(probed) == 1 and told == []
    assert str(e.value) == (f"the firewall blocked the public SearXNG instance {probed[0]}. To use it, allow it (in "
                            f"an sbx sandbox: `sbx policy allow network {probed[0]}`) and run `/web searxng retry`. "
                            "Or `/web searxng next` for another.")
    assert e.value.kind == NETWORK_POLICY and isinstance(e.value, PoolExhausted)
    assert p.failed == set() and httpx.URL(p.waiting).host == probed[0]


def test_failures_before_a_refusal_are_failed_and_the_refused_one_waits(behind_proxy):
    for seed in range(8):
        net = Blocked({"beta.example"}, answers={"gamma.example": 500, "search.alpha.example": 500})
        p = pool(net, seed=seed)
        with pytest.raises(PoolExhausted) as e:
            p.pick()
        if e.value.kind == NETWORK_POLICY:
            assert p.waiting == "https://beta.example/searx/" and p.waiting not in p.failed
            assert net.queries()[-1][0] == "beta.example"
        else:  # beta never reached: plain exhaustion
            assert "answered a test search" in str(e.value) and p.waiting is None


def test_auto_says_the_pool_was_refused_then_uses_duckduckgo(behind_proxy):
    t = backends(Blocked({"searx.space"})).local_search_target(None, "auto")
    assert t.name == "DuckDuckGo"
    assert t.note.startswith("the public SearXNG pool could not be reached: the proxy or firewall refused "
                             "searx.space: a network policy, not shh")
    assert t.note.endswith("; using DuckDuckGo for this search")


def test_explicit_searxng_keeps_the_policy_kind(behind_proxy):
    with pytest.raises(WebError) as e:
        backends(Blocked({"searx.space"})).local_search_target(None, "searxng")
    assert e.value.kind == NETWORK_POLICY and "network policy, not shh" in str(e.value)


def test_policy_refusal_ignores_other_statuses(behind_proxy):
    r = httpx.Response(200, request=httpx.Request("GET", "https://x.example/"))
    assert localfetch.policy_refusal(r, deadline=1e18) is None


# --- a refused https CONNECT: what httpx lets us show (FL12) -------------------------------------------------

def test_a_refused_connect_shows_the_status_line_and_httpx_hides_the_body(monkeypatch):
    """A real proxy on 127.0.0.1 refuses the tunnel with a 403 and an explanation. httpcore raises ProxyError
    from the status line and closes the connection unread, so the screen gets "answered 403 Forbidden" and the
    explanation cannot be shown (docs/web.md, "Behind a proxy")."""
    import socket
    import threading

    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)

    def serve():
        conn, _ = srv.accept()
        with conn:
            conn.recv(4096)
            body = b"Denied by corporate policy: category gambling\n"
            conn.sendall(b"HTTP/1.1 403 Forbidden\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s"
                         % (len(body), body))

    t = threading.Thread(target=serve, daemon=True)
    t.start()
    proxy = f"http://127.0.0.1:{srv.getsockname()[1]}"
    monkeypatch.setattr(localfetch, "_env_proxy", lambda scheme, host: proxy)
    try:
        with pytest.raises(WebError) as e:
            localfetch.fetch("https://blocked.example.org/", proxy_dns=True, timeout=10)
    finally:
        srv.close()
        t.join(5)
    msg = str(e.value)
    assert msg == ("the proxy or firewall refused blocked.example.org: a network policy, not shh (proxy 127.0.0.1 "
                   "answered 403 Forbidden)")
    assert e.value.kind == NETWORK_POLICY and "Denied by corporate policy" not in msg

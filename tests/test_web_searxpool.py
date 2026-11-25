"""The public SearXNG pool (web/searxpool.py): parsing and filtering searx.space's list, the random pick, the
probe and its failover, the cache, the local search order with the pool in it, /web searxng, the approval
wording, and the VPN notes for local search and fetch. Everything runs against fixtures; nothing leaves."""
import json
import os
import random
import stat
from pathlib import Path

import httpx
import pytest

from shh_code import settings
from shh_code.web import searxpool
from shh_code.web.localsearch import probe_searxng
from shh_code.web.searxpool import PROBE_QUERY, PoolExhausted, SearxPool, acceptable, parse_instances
from shh_code.web.types import NotConfigured, WebError
from shh_code.web.webtools import (
    VPN_FETCH,
    VPN_SEARCH,
    Routing,
    WebAccess,
    WebBackends,
    resolve_routing,
)
from test_p11_cli_main import PoolBackend, env  # noqa: F401  (env is a fixture)
from web_fakes import FakeWeb, make, tc, tool_results

FIXTURE = Path(__file__).parent / "fixtures" / "searx" / "instances.json"
DDG_PAGE = Path(__file__).parent / "fixtures" / "duckduckgo" / "results.html"
GOOD = ["https://beta.example/searx/", "https://gamma.example/", "https://search.alpha.example/"]


def data():
    return json.loads(FIXTURE.read_text())


class Net:
    """An httpx transport standing in for the internet: searx.space serves the fixture, each instance host
    answers by `answers` (host -> "ok", "html", 429, "empty", ...), DuckDuckGo serves its fixture page.
    `requests` records every request that would have left the machine."""

    def __init__(self, answers=None, *, listing=None):
        self.answers = answers or {}
        self.listing = listing
        self.requests = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        host = request.url.host
        if host == "searx.space":
            if isinstance(self.listing, int):
                return httpx.Response(self.listing)
            return httpx.Response(200, content=self.listing if self.listing is not None else FIXTURE.read_bytes())
        if host == "html.duckduckgo.com":
            return httpx.Response(200, content=DDG_PAGE.read_bytes(), headers={"content-type": "text/html"})
        answer = self.answers.get(host, "ok")
        if answer == "ok":
            q = request.url.params.get("q")
            return httpx.Response(200, json={"results": [{"title": f"{host} on {q}", "url": f"https://{host}/r",
                                                          "content": "snippet"}]})
        if answer == "empty":
            return httpx.Response(200, json={"results": [], "unresponsive_engines": [["google", "CAPTCHA"]]})
        if answer == "html":
            return httpx.Response(200, text="<html>format json is disabled</html>")
        if answer == "probe-only":  # the probe works, a real query is rate-limited
            if request.url.params.get("q") == PROBE_QUERY:
                return httpx.Response(200, json={"results": [{"title": "t", "url": "https://x.example/", "content": ""}]})
            return httpx.Response(429)
        return httpx.Response(int(answer))

    def factory(self):
        return lambda: httpx.Client(transport=httpx.MockTransport(self.handler), follow_redirects=False)

    def hosts(self):
        return [r.url.host for r in self.requests]

    def queries(self):
        return [(r.url.host, r.url.params.get("q")) for r in self.requests if r.url.path.endswith("/search")]


class Clock:
    def __init__(self, t=1_800_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def pool(net=None, *, path=None, seed=1, clock=None, **kw):
    net = net or Net()
    return SearxPool(cache_path=path, http_factory=net.factory(), rng=random.Random(seed), clock=clock or Clock(),
                     **kw)


# ------------------------------------------------------------------ parsing and filtering

def test_the_filter_keeps_only_healthy_https_instances():
    assert parse_instances(data()) == GOOD


@pytest.mark.parametrize("url", ["http://plain.example/", "https://hiddenhttps.onion/", "https://badtls.example/",
                                 "https://flaky.example/", "https://tracker.example/", "https://down.example/",
                                 "https://slow.example/", "https://failing.example/", "https://nouptime.example/",
                                 "https://http500.example/", "https://user:pw@creds.example/", "not a url",
                                 "https://weird.example/", "https://badtypes.example/",
                                 "http://searxexampleonionaddressxxxxxxxxxxxxxxxxxxxxxxxxxxxx.onion/"])
def test_each_rejection_reason(url):
    assert not acceptable(url, data()["instances"][url])


def test_missing_optional_fields_do_not_reject():
    info = data()["instances"]["https://search.alpha.example/"]
    for key in ("timing", "analytics", "network_type"):
        info.pop(key)
    assert acceptable("https://search.alpha.example/", info)


@pytest.mark.parametrize("bad", [None, [], {"instances": []}, {"no": 1}, "x"])
def test_an_unexpected_list_shape_is_an_error(bad):
    with pytest.raises(WebError, match="unexpected shape"):
        parse_instances(bad)


# ------------------------------------------------------------------ the pick and the probe

def test_the_pick_is_random_among_survivors_seeded_and_probed_once():
    net = Net()
    p = pool(net, seed=7)
    first = p.pick()
    assert first == random.Random(7).choice(GOOD)
    assert net.queries() == [(httpx.URL(first).host, PROBE_QUERY)]
    probe = net.requests[-1]
    assert probe.url.params["format"] == "json" and probe.headers["Accept-Language"] == "en-US,en;q=0.5"
    assert "shh-code" in probe.headers["User-Agent"]
    assert p.pick() == first and len(net.queries()) == 1  # kept for the session, not probed again
    picks = {pool(Net(), seed=s).pick() for s in range(20)}
    assert picks == set(GOOD)  # every survivor can come up


def test_the_default_rng_is_systemrandom():
    assert isinstance(SearxPool(cache_path=None).rng, random.SystemRandom)


def test_probe_failover_remembers_failed_instances():
    net = Net({"search.alpha.example": "html", "beta.example": 429})
    told = []
    p = pool(net, seed=3)
    for seed in range(10):  # whatever the order, the one that answers is found and the others are remembered
        p = pool(Net(net.answers), seed=seed)
        assert p.pick() == "https://gamma.example/"
        assert p.failed <= {"https://search.alpha.example/", "https://beta.example/searx/"}
    p = pool(net, seed=3)
    assert p.pick(tell=told.append) == "https://gamma.example/"
    assert len(told) == len(p.failed) and all("did not answer a test search" in t for t in told)
    p.failed |= {"https://search.alpha.example/", "https://beta.example/searx/"}
    p.mark_failed("https://gamma.example/")
    before = len(net.queries())
    with pytest.raises(PoolExhausted, match="no public SearXNG instance answered a test search"):
        p.pick()
    assert len(net.queries()) == before  # failed instances are never tried again this session


def test_at_most_max_tries_probes_per_search(monkeypatch):
    listing = {"instances": {f"https://i{n}.example/": data()["instances"]["https://search.alpha.example/"]
                             for n in range(12)}}
    net = Net({f"i{n}.example": "empty" for n in range(12)}, listing=json.dumps(listing).encode())
    p = pool(net)
    with pytest.raises(PoolExhausted, match=r"\(7 untried left for later searches\)"):
        p.pick()
    assert len(net.queries()) == searxpool.MAX_TRIES == 5


@pytest.mark.parametrize("answer,msg", [("html", "did not return JSON"), (429, "rate limiting"),
                                        ("empty", "no results for a test search"), (503, "HTTP 503")])
def test_probe_errors(answer, msg):
    net = Net({"s.example": answer})
    with net.factory()() as http, pytest.raises(WebError, match=msg):
        probe_searxng(http, "https://s.example/")


def test_reroll_and_reset():
    net = Net()
    p = pool(net, seed=2)
    first = p.pick()
    assert p.reroll() == httpx.URL(first).host
    assert p.pick() != first and first not in p.failed
    p.reset()
    assert p.current is None and not p.failed and not p.skipped


# ------------------------------------------------------------------ the list and its cache

def test_the_list_is_cached_atomically_for_a_day(tmp_path):
    path = tmp_path / "state" / "searx-instances.json"
    clock = Clock()
    net = Net()
    assert pool(net, path=path, clock=clock).instances() == GOOD
    assert net.hosts() == ["searx.space"]
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert json.loads(path.read_text())["instances"] == GOOD
    assert [f.name for f in path.parent.iterdir()] == [path.name]  # no temporary file left behind
    offline = Net(listing=500)
    clock.t += searxpool.CACHE_TTL - 1
    assert pool(offline, path=path, clock=clock).instances() == GOOD and offline.requests == []
    clock.t += 2  # older than a day: fetched again
    fresh = Net()
    assert pool(fresh, path=path, clock=clock).instances() == GOOD and fresh.hosts() == ["searx.space"]
    assert json.loads(path.read_text())["fetched_at"] == clock.t


@pytest.mark.parametrize("content", [b"{not json", b"\xff\xfe", b"[]", b'{"version": 1}',
                                     b'{"version": 99, "fetched_at": 1800000000, "instances": []}',
                                     b'{"version": 1, "fetched_at": "x", "instances": []}',
                                     b'{"version": 1, "fetched_at": 1800000000, "instances": [1]}',
                                     b'{"version": 1, "fetched_at": 1900000000, "instances": []}'])
def test_a_damaged_or_future_cache_is_fetched_again(tmp_path, content):
    path = tmp_path / "searx-instances.json"
    path.write_bytes(content)
    net = Net()
    assert pool(net, path=path).instances() == GOOD and net.hosts() == ["searx.space"]
    assert json.loads(path.read_text())["instances"] == GOOD


def test_incognito_keeps_the_list_in_memory_only(tmp_path, monkeypatch):
    from shh_code import paths

    state = tmp_path / "state"
    monkeypatch.setattr(paths, "state_dir", lambda: state)
    net = Net()
    b = WebBackends(incognito=True, search_options={"http_factory": net.factory()})
    assert b.pool().cache_path is None
    assert b.pool().instances() == GOOD and b.pool().instances() == GOOD
    assert net.hosts() == ["searx.space"] and not state.exists()
    assert WebBackends().pool().cache_path == state / searxpool.CACHE_FILE


def test_a_failed_list_fetch_is_not_retried_at_once():
    clock = Clock()
    net = Net(listing=503)
    p = pool(net, clock=clock)
    with pytest.raises(PoolExhausted, match="searx.space returned HTTP 503"):
        p.pick()
    with pytest.raises(PoolExhausted, match="could not be fetched a moment ago"):
        p.pick()
    assert net.hosts() == ["searx.space"]
    clock.t += searxpool.LIST_RETRY + 1
    net.listing = None
    assert p.pick() in GOOD


@pytest.mark.parametrize("listing,msg", [(b"<html>", "did not return JSON"),
                                         (json.dumps({"instances": {}}).encode(), "passed the health filter")])
def test_an_unusable_list(listing, msg):
    with pytest.raises(PoolExhausted, match=msg):
        pool(Net(listing=listing)).pick()


# ------------------------------------------------------------------ the local search order

def backends(net, brave=None, *, incognito=True):
    b = WebBackends(incognito=incognito, search_options={"http_factory": net.factory()},
                    pool_options={"rng": random.Random(1), "clock": Clock()})
    b._brave_key = lambda: brave
    return b


@pytest.mark.parametrize("url,key,choice,pool_ok,expected", [
    ("https://searx.lan/", "k", "auto", True, ("SearXNG", "searx.lan", False)),
    ("https://searx.lan/", None, "auto", False, ("SearXNG", "searx.lan", False)),
    (None, "k", "auto", True, ("Brave", None, False)),
    (None, None, "auto", True, ("SearXNG", "pick", True)),
    (None, None, "auto", False, ("DuckDuckGo", None, False)),
    ("https://searx.lan/", "k", "searxng", True, ("SearXNG", "searx.lan", False)),
    (None, "k", "searxng", True, ("SearXNG", "pick", True)),
    (None, "k", "brave", True, ("Brave", None, False)),
    ("https://searx.lan/", "k", "duckduckgo", True, ("DuckDuckGo", None, False)),
    (None, None, "duckduckgo", True, ("DuckDuckGo", None, False)),
])
def test_the_order_with_each_combination(url, key, choice, pool_ok, expected):
    net = Net() if pool_ok else Net(listing=500)
    t = backends(net, key).local_search_target(url, choice)
    name, host, public = expected
    assert (t.name, t.public) == (name, public)
    if host == "pick":
        assert t.searxng in GOOD and t.label == f"SearXNG at {httpx.URL(t.searxng).host} (public instance, picked at random)"
    elif host:
        assert httpx.URL(t.searxng).host == host
    if not public and pool_ok:
        assert "searx.space" not in net.hosts()  # the pool is only consulted when it is the route
    if (name, pool_ok, choice) == ("DuckDuckGo", False, "auto"):
        assert "using DuckDuckGo for this search" in t.note


def test_the_pool_is_not_touched_when_something_else_is_configured():
    net = Net()
    b = backends(net, "k")
    for url, choice in (("https://searx.lan/", "auto"), (None, "auto"), (None, "brave"), (None, "duckduckgo")):
        b.local_search_target(url, choice)
    assert net.requests == []  # the pool may be asked whether a URL is a public instance; it sends nothing


def test_explicit_searxng_with_an_exhausted_pool_is_a_plain_error():
    with pytest.raises(WebError, match="no public SearXNG instance.*set web.searxng_url") as e:
        backends(Net(listing=500)).local_search_target(None, "searxng")
    assert not isinstance(e.value, NotConfigured)


def test_brave_without_a_key_is_still_not_configured():
    with pytest.raises(NotConfigured):
        backends(Net()).local_search_target(None, "brave")


def test_auto_and_unset_searxng_url_are_the_same():
    for web in ({"searxng_url": "auto"}, {}):
        path = settings.user_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"web": web}))
        user, _ = settings.web_settings()
        assert resolve_routing(None, None, False, user, "f").searxng_url is None
    assert resolve_routing(None, None, False, {"searxng_url": "auto"}, "f").searxng_source == "f (web.searxng_url)"


# ------------------------------------------------------------------ the approval question and failover

def search(cid, query="tinfoil enclaves"):
    return tc("WebSearch", cid, query=query, question="what is it?")


def test_the_question_names_the_public_instance_and_the_query_goes_there(tmp_path):
    net = Net()
    b = backends(net)
    agent, _, _, prompts, out = make(tmp_path, {"go": [("", [search("c1")]), ("done", [])]},
                                     web=WebAccess(Routing(search="local"), b))
    agent.run_turn("go")
    host = httpx.URL(b.searx_pick()).host
    assert f"WebSearch from this machine via SearXNG at {host} (public instance, picked at random)" in prompts[0]
    assert f"who sees it: the operator of {host}, a public SearXNG instance, sees your query and your IP" in prompts[0]
    assert net.queries() == [(host, PROBE_QUERY), (host, "tinfoil enclaves")]  # the probe carried nothing of ours
    entry = agent.web_log[-1]
    assert (entry["provider"], entry["instance"], entry["status"]) == ("SearXNG", host, "ok")
    assert "searx" not in str(agent.history[0])  # the system prompt does not change


def test_a_failed_search_moves_to_another_instance_and_asks_again(tmp_path):
    net = Net({"search.alpha.example": "probe-only", "beta.example": "probe-only", "gamma.example": "probe-only"})
    b = backends(net)
    agent, _, _, prompts, out = make(tmp_path, {"go": [("", [search("c1")]), ("done", [])]},
                                     web=WebAccess(Routing(search="local"), b))
    agent.run_turn("go")
    hosts = [httpx.URL(u).host for u in GOOD]
    asked = [h for p in prompts for h in hosts if f"via SearXNG at {h}" in p]
    assert len(asked) == 3 and len(set(asked)) == 3  # each instance named before the query went to it
    assert "via DuckDuckGo" in prompts[3]  # auto: the pool ran dry, so DuckDuckGo, asked about too
    assert b.pool().failed == set(GOOD)
    assert "failed the search" in out.getvalue() and "using DuckDuckGo for this search" in out.getvalue()
    assert net.hosts()[-1] == "html.duckduckgo.com"
    assert agent.web_log[-1]["provider"] == "DuckDuckGo"


def test_explicit_searxng_never_falls_back_to_duckduckgo(tmp_path):
    net = Net(listing=500)
    agent, _, _, prompts, out = make(tmp_path, {"go": [("", [search("c1")]), ("done", [])]},
                                     web=WebAccess(Routing(search="local", local_search="searxng"), backends(net)))
    agent.run_turn("go")
    assert prompts == [] and "html.duckduckgo.com" not in net.hosts()
    assert "no public searxng instance" in tool_results(agent)[0]
    assert "set web.searxng_url" in out.getvalue()


def test_a_denied_question_sends_nothing_but_the_probe(tmp_path):
    net = Net()
    agent, *_ = make(tmp_path, {"go": [("", [search("c1")]), ("done", [])]}, answers=["n"],
                     web=WebAccess(Routing(search="local"), backends(net)))
    agent.run_turn("go")
    assert [q for _, q in net.queries()] == [PROBE_QUERY]


# ------------------------------------------------------------------ /web searxng

def test_web_searxng_sets_validates_and_rerolls():
    net = Net()
    web = WebAccess(Routing(search="local"), backends(net))
    assert web.set_searxng("https://mine.example/") == ("searxng: https://mine.example/ (this session only; "
                                                        "`/web searxng keep` saves it)")
    assert web.routing.searxng_url == "https://mine.example/" and web.routing.searxng_source == "/web (this session)"
    assert "searxng:    https://mine.example/  (/web (this session))" in web.describe()
    with pytest.raises(ValueError, match="/web searxng auto switches"):
        web.set_searxng("next")
    for bad, msg in (("http://remote.example/", "must be https"), ("ftp://x.example/", "must be https"),
                     ("https://u:p@x.example/", "user name"), ("https://x.example/\x07", "without spaces")):
        with pytest.raises(ValueError, match=msg):
            web.set_searxng(bad)
    assert web.set_searxng("http://localhost:8888").startswith("searxng: http://localhost:8888 (this session only")
    assert web.set_searxng("auto") == "searxng: a random public instance from searx.space (this session only)"
    assert web.routing.searxng_url is None
    assert "none picked yet" in "\n".join(web.describe())
    assert web.set_searxng("next") == "searxng: no public instance picked yet; the next local search picks one at random"
    first = web.backends.local_search_target(None, "auto").searxng
    host = httpx.URL(first).host
    assert f"using {host}, picked at random" in "\n".join(web.describe())
    assert web.set_searxng("next") == f"searxng: dropped {host}; the next local search picks another public instance"
    assert web.backends.local_search_target(None, "auto").searxng != first
    assert not settings.user_path().exists()  # the session only


def test_web_searxng_when_web_was_off_at_startup():
    web = WebAccess(Routing(search="off", fetch="off"), FakeWeb())
    web.enabled = False
    with pytest.raises(ValueError, match="off when this run started"):
        web.set_searxng("auto")


def test_web_searxng_in_the_repl(env, capsys):
    env.use(PoolBackend())
    code = env.run(lines=["/web searxng https://mine.example/", "/web", "/web searxng ftp://x", "/web searxng",
                          "/web searxng auto x", "/web searxng auto", "/web searxng next", "/exit"])
    assert code == 0
    out = capsys.readouterr().out
    assert "searxng: https://mine.example/ (this session only; `/web searxng keep` saves it)" in out
    assert "searxng:    https://mine.example/  (/web (this session))" in out
    assert "/web searxng: the SearXNG URL must be https" in out
    assert out.count("usage: /web [search tinfoil|local|off]") == 2 and "[searxng URL|auto|next|retry|keep [URL]|forget]" in out
    assert "searxng: a random public instance from searx.space (this session only)" in out
    assert "searxng: no public instance picked yet" in out


# ------------------------------------------------------------------ the VPN notes

def test_vpn_notes_once_per_change():
    web = WebAccess(Routing(search="local", fetch="tinfoil-then-local"), FakeWeb())
    assert web.take_vpn_notes() == [VPN_SEARCH] and web.take_vpn_notes() == []
    web.set_route("fetch", "local")
    assert web.take_vpn_notes() == [VPN_FETCH]
    web.set_route("search", "local", "duckduckgo")
    assert web.take_vpn_notes() == []  # still local: no change
    web.set_route("search", "tinfoil")
    assert web.take_vpn_notes() == []
    web.set_route("search", "local")
    assert web.take_vpn_notes() == [VPN_SEARCH]
    assert [line for line in web.describe() if "VPN" in line] == [VPN_SEARCH, VPN_FETCH]  # /web: every time
    assert WebAccess(Routing(), FakeWeb()).take_vpn_notes() == []  # tinfoil and tinfoil-then-local: none
    assert not [line for line in WebAccess(Routing(), FakeWeb()).describe() if "VPN" in line]
    assert "use a VPN if you don't want the search provider to see it" in VPN_SEARCH
    assert VPN_SEARCH.startswith("local search sends your queries from this machine's IP address")


def test_vpn_note_at_startup_from_settings_and_on_web_changes(env, capsys):
    path = settings.user_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"web": {"search": "local"}}))
    env.use(PoolBackend())
    assert env.run(lines=["/web search local duckduckgo", "/web fetch local", "/web fetch local", "/web",
                          "/exit"]) == 0
    out = capsys.readouterr().out
    assert out.count(VPN_SEARCH) == 2  # the banner once, /web status once (the provider change is no new note)
    assert out.count(VPN_FETCH) == 2   # the /web fetch local change once, /web status once


@pytest.mark.parametrize("flags,expected", [(["--web-search", "local"], [VPN_SEARCH]),
                                            (["--web-fetch", "local"], [VPN_FETCH]),
                                            (["--web-search", "local:duckduckgo", "--web-fetch", "local"],
                                             [VPN_SEARCH, VPN_FETCH]),
                                            ([], []), (["--web-fetch", "tinfoil-then-local"], []),
                                            (["--no-web"], [])])
def test_vpn_note_at_startup_from_flags(env, capsys, flags, expected):
    env.use(PoolBackend())
    assert env.run(*flags, lines=["/exit"]) == 0
    out = capsys.readouterr().out
    assert [n for n in (VPN_SEARCH, VPN_FETCH) if n in out] == expected
    assert all(out.count(n) == 1 for n in expected)


def test_tinfoil_then_local_shows_the_note_only_when_the_fallback_fires(tmp_path):
    from shh_code.web.types import WebError as WE

    fake = FakeWeb(tinfoil_fetch_error=WE("upstream 502"))
    fetch = tc("WebFetch", "c1", url="https://example.org/", question="?")
    fetch2 = tc("WebFetch", "c2", url="https://example.org/b", question="?")
    agent, _, _, prompts, out = make(tmp_path, {"go": [("", [fetch]), ("", [fetch2]), ("done", [])]}, fake=fake)
    assert VPN_FETCH not in out.getvalue()
    agent.run_turn("go")
    text = out.getvalue()
    assert text.count(VPN_FETCH) == 1  # the first fallback of the run, inside its notice
    assert text.index("Tinfoil could not fetch it") < text.index(VPN_FETCH)
    ok = FakeWeb()
    agent, _, _, _, out = make(tmp_path, {"go": [("", [fetch]), ("done", [])]}, fake=ok)
    agent.run_turn("go")
    assert VPN_FETCH not in out.getvalue()  # no fallback, no note


def test_always_for_a_public_instance_covers_that_instance_only(tmp_path):
    # the first instance takes the query; "always" is scoped to its host, so a later failover to another public
    # instance (another operator) is asked again, naming it
    net = Net()
    b = backends(net)
    agent, _, _, prompts, out = make(tmp_path, {"go": [("", [search("c1")]), ("done", []), ("", [search("c2")]),
                                                       ("done", [])]},
                                     web=WebAccess(Routing(search="local"), b), answers=["a", "y"])
    agent.run_turn("go")
    first = httpx.URL(b.searx_pick()).host
    assert len(prompts) == 1 and prompts[0].endswith(f"[a]lways for WebSearch via SearXNG at {first} this session: ")
    b.searx_failed(b.searx_pick())  # the instance goes away: the pool moves on
    b.searx_reroll()
    agent.run_turn("go")
    second = httpx.URL(b.searx_pick()).host
    assert second != first and len(prompts) == 2 and f"via SearXNG at {second}" in prompts[1]


def test_always_for_your_own_searxng_keeps_the_local_scope(tmp_path):
    net = Net()
    agent, _, _, prompts, out = make(tmp_path, {"go": [("", [search("c1")]), ("done", []), ("", [search("c2")]),
                                                       ("done", [])]},
                                     web=WebAccess(Routing(search="local", searxng_url="https://searx.lan/"),
                                                   backends(net)), answers=["a"])
    agent.run_turn("go")
    agent.run_turn("go")
    assert len(prompts) == 1 and prompts[0].endswith("[a]lways for WebSearch via local this session: ")

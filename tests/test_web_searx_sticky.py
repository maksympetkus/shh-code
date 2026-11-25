"""Public SearXNG behind a firewall that blocks hosts until they are allowed (an sbx sandbox): a refused instance
stops the roll and waits, /web searxng retry|keep|forget|next, remembered good instances and
web.searxng_rotate. Everything runs against fixtures; nothing leaves."""
import json
import os
import random
import stat

import httpx
import pytest

from shh_code import settings
from shh_code.paths import state_dir
from shh_code.web.searxpool import CACHE_FILE, GOOD_FILE, PROBE_QUERY, PoolBlocked
from shh_code.web.webtools import Routing, WebAccess, WebBackends, resolve_routing
from test_p11_cli_main import PoolBackend, env  # noqa: F401  (env is a fixture)
from test_web_network_policy import Blocked, behind_proxy  # noqa: F401  (behind_proxy is a fixture)
from test_web_searxpool import GOOD, Clock, Net, backends, pool, search
from web_fakes import make, tool_results

ALL = {httpx.URL(u).host for u in GOOD}


def blocked_text(host, still=False):
    return (f"the firewall {'still blocks' if still else 'blocked'} the public SearXNG instance {host}. To use it, "
            f"allow it (in an sbx sandbox: `sbx policy allow network {host}`) and run `/web searxng retry`. Or "
            "`/web searxng next` for another.")


def probed(net):
    return [h for h, q in net.queries() if q == PROBE_QUERY]


# ------------------------------------------------------------------ the pool

def test_a_firewall_block_stops_after_one_try_and_is_not_failed(behind_proxy):
    net = Blocked(ALL)
    p = pool(net)
    with pytest.raises(PoolBlocked) as e:
        p.pick()
    host = probed(net)[0]
    assert len(probed(net)) == 1 and str(e.value) == blocked_text(host)
    assert p.failed == set() and httpx.URL(p.waiting).host == host


def test_the_next_pick_tries_the_waiting_instance_first(behind_proxy):
    net = Blocked(ALL)
    p = pool(net)
    with pytest.raises(PoolBlocked):
        p.pick()
    waiting = p.waiting
    with pytest.raises(PoolBlocked) as e:  # still blocked: the same host again, no new random one
        p.pick()
    assert str(e.value) == blocked_text(httpx.URL(waiting).host, still=True)
    assert len(set(probed(net))) == 1 and len(probed(net)) == 2
    net.blocked.clear()  # the user allowed it
    assert p.pick() == waiting and p.waiting is None and len(set(probed(net))) == 1


def test_a_waiting_instance_that_now_fails_otherwise_is_failed_and_the_roll_goes_on(behind_proxy):
    net = Blocked(ALL)
    p = pool(net)
    with pytest.raises(PoolBlocked):
        p.pick()
    waiting = p.waiting
    net.blocked.clear()
    net.answers[httpx.URL(waiting).host] = 503
    told = []
    assert p.pick(tell=told.append) != waiting
    assert waiting in p.failed and p.waiting is None and "did not answer a test search" in told[0]


def test_next_drops_the_waiting_instance(behind_proxy):
    p = pool(Blocked(ALL))
    with pytest.raises(PoolBlocked):
        p.pick()
    waiting = p.waiting
    assert p.reroll() == httpx.URL(waiting).host
    assert p.waiting is None and waiting in p.skipped and waiting not in p.failed


# ------------------------------------------------------------------ a search, end to end

def test_auto_falls_back_to_duckduckgo_once_and_the_next_search_retries_the_waiting_one(tmp_path, behind_proxy):
    net = Blocked(ALL)
    b = backends(net)
    agent, _, _, prompts, out = make(tmp_path, {"go": [("", [search("c1")]), ("done", []), ("", [search("c2")]),
                                                       ("done", [])]},
                                     web=WebAccess(Routing(search="local"), b))
    agent.run_turn("go")
    host = probed(net)[0]
    assert len(probed(net)) == 1  # one instance tried, not five
    assert len(prompts) == 1 and "via DuckDuckGo" in prompts[0]
    text = " ".join(out.getvalue().split())
    assert blocked_text(host) + " Using DuckDuckGo for this search." in text
    assert agent.web_log[-1]["provider"] == "DuckDuckGo"
    net.blocked.clear()  # sbx policy allow network <host>
    agent.run_turn("go")
    assert probed(net) == [host, host]  # the waiting one again, first
    assert f"via SearXNG at {host}" in prompts[1] and net.queries()[-1] == (host, "tinfoil enclaves")


def test_explicit_searxng_says_blocked_without_duckduckgo(tmp_path, behind_proxy):
    net = Blocked(ALL)
    agent, _, _, prompts, out = make(tmp_path, {"go": [("", [search("c1")]), ("done", [])]},
                                     web=WebAccess(Routing(search="local", local_search="searxng"), backends(net)))
    agent.run_turn("go")
    assert prompts == [] and "html.duckduckgo.com" not in net.hosts() and len(probed(net)) == 1
    assert "the firewall blocked the public SearXNG instance" in " ".join(out.getvalue().split())


def test_a_search_refused_after_its_probe_waits_too(tmp_path, behind_proxy):
    class LateBlock(Blocked):  # the probe gets through, the real query is refused
        def handler(self, request):
            if request.url.params.get("q") not in (None, PROBE_QUERY):
                self.blocked = ALL
            else:
                self.blocked = set()
            return super().handler(request)

    net = LateBlock(set())
    b = backends(net)
    agent, _, _, prompts, out = make(tmp_path, {"go": [("", [search("c1")]), ("done", [])]},
                                     web=WebAccess(Routing(search="local"), b))
    agent.run_turn("go")
    host = probed(net)[0]
    assert len(probed(net)) == 1 and b.pool().failed == set() and httpx.URL(b.pool().waiting).host == host
    assert "via DuckDuckGo" in prompts[-1] and agent.web_log[-1]["provider"] == "DuckDuckGo"


# ------------------------------------------------------------------ /web searxng retry, keep, forget

def test_retry_probes_the_waiting_instance_now(behind_proxy):
    net = Blocked(ALL)
    web = WebAccess(Routing(search="local"), backends(net))
    with pytest.raises(ValueError, match="no public SearXNG instance has been tried"):
        web.set_searxng("retry")
    assert web.backends.local_search_target(None, "auto").name == "DuckDuckGo"
    waiting = web.backends.pool().waiting
    host = httpx.URL(waiting).host
    assert web.set_searxng("retry") == "searxng: " + blocked_text(host, still=True)
    assert web.backends.pool().waiting == waiting
    assert f"{host} is blocked by the firewall; allow it and `/web searxng retry`" in "\n".join(web.describe())
    net.blocked.clear()
    assert web.set_searxng("retry") == f"searxng: {host} answered a test search; local search uses it in this session"
    assert web.backends.searx_pick() == waiting and web.backends.pool().waiting is None
    net.answers[host] = 503
    msg = web.set_searxng("retry")
    assert msg.startswith(f"searxng: {host} did not answer a test search (") and msg.endswith(
        "`/web searxng next` picks another")
    assert waiting in web.backends.pool().failed


def test_retry_also_clears_a_failed_instance():
    net = Net({h: 503 for h in ALL})
    web = WebAccess(Routing(search="local"), backends(net))
    assert web.backends.local_search_target(None, "auto").name == "DuckDuckGo"
    last = web.backends.pool().last_tried
    net.answers.clear()
    assert web.set_searxng("retry").endswith("answered a test search; local search uses it in this session")
    assert web.backends.searx_pick() == last and last not in web.backends.pool().failed


def test_retry_of_your_own_url_probes_it(behind_proxy):
    net = Blocked({"own.example"})
    web = WebAccess(Routing(search="local", searxng_url="https://own.example/"), backends(net))
    assert web.set_searxng("retry").startswith("searxng: the firewall still blocks own.example. Allow it")
    net.blocked.clear()
    assert web.set_searxng("retry") == "searxng: own.example answered a test search"


def test_keep_writes_the_settings_file_and_forget_removes_it(behind_proxy):
    path = settings.user_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"model": "m-one", "web": {"search": "local", "raw": False}, "future": 1}))
    net = Blocked(ALL)
    web = WebAccess(Routing(search="local"), backends(net))
    assert web.backends.local_search_target(None, "auto").name == "DuckDuckGo"
    waiting = web.backends.pool().waiting
    shown = settings.display_path(path)
    assert web.set_searxng("keep") == (
        f"searxng: kept {waiting} in {shown} (web.searxng_url) for this and later sessions; undo with "
        "`/web searxng auto` for this session or `/web searxng forget` to remove it from settings")
    data = json.loads(path.read_text())
    assert data == {"model": "m-one", "web": {"search": "local", "raw": False, "searxng_url": waiting,
                                              "searxng_public": True}, "future": 1}
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert web.routing.searxng_url == waiting and web.routing.searxng_source == f"{shown} (web.searxng_url)"
    # a new session reads it back like any web.searxng_url
    user, where = settings.web_settings()
    assert resolve_routing(None, None, False, user, where).searxng_url == waiting
    assert resolve_routing(None, None, False, user, where).searxng_public is True
    assert web.set_searxng("forget") == (f"searxng: removed web.searxng_url from {shown}; local search picks a "
                                         "random public instance again")
    assert json.loads(path.read_text()) == {"model": "m-one", "web": {"search": "local", "raw": False}, "future": 1}
    assert web.routing.searxng_url is None
    assert web.set_searxng("forget") == f"searxng: {shown} has no web.searxng_url; nothing to forget"


def test_keep_the_current_pick_a_given_url_or_nothing():
    net = Net()
    web = WebAccess(Routing(search="local"), backends(net))
    with pytest.raises(ValueError, match="no instance to keep yet"):
        web.set_searxng("keep")
    assert not settings.user_path().exists()
    pick = web.backends.local_search_target(None, "auto").searxng
    assert web.set_searxng("keep").startswith(f"searxng: kept {pick} in ")
    assert web.set_searxng("keep", "https://mine.example/").startswith("searxng: kept https://mine.example/ in ")
    assert settings.web_settings()[0]["searxng_url"] == "https://mine.example/"
    with pytest.raises(ValueError, match="must be https"):
        web.set_searxng("keep", "ftp://x.example/")
    with pytest.raises(ValueError, match="usage"):
        web.set_searxng("auto", "x")
    # a session choice survives forget
    web.set_searxng("https://other.example/")
    assert web.set_searxng("forget").endswith("this session keeps https://other.example/")


def test_keep_and_forget_write_nothing_when_incognito():
    web = WebAccess(Routing(search="local"), backends(Net()), incognito=True)
    with pytest.raises(ValueError, match="incognito writes nothing to disk"):
        web.set_searxng("keep", "https://mine.example/")
    with pytest.raises(ValueError, match="incognito writes nothing to disk"):
        web.set_searxng("forget")
    assert not settings.user_path().exists()


def test_keep_refuses_when_web_is_off_in_settings():
    path = settings.user_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"web": false}')
    web = WebAccess(Routing(search="local"), backends(Net()))
    with pytest.raises(ValueError, match="could not save it.*\"web\": false"):
        web.set_searxng("keep", "https://mine.example/")
    assert path.read_text() == '{"web": false}'


def test_keep_forget_and_retry_in_the_repl(env, capsys):
    env.use(PoolBackend())
    code = env.run(lines=["/web searxng keep https://mine.example/", "/web", "/web searxng forget",
                          "/web searxng next x", "/exit"])
    assert code == 0
    out = " ".join(capsys.readouterr().out.split())
    assert "searxng: kept https://mine.example/ in " in out and "`/web searxng forget` to remove it" in out
    assert "searxng: https://mine.example/ (" in out and "(web.searxng_url))" in out
    assert "searxng: removed web.searxng_url from " in out
    assert "usage: /web [search tinfoil|local|off]" in out
    assert "searxng_url" not in settings.load(settings.user_path()).get("web", {})


# ------------------------------------------------------------------ a kept public instance and approvals

def test_a_kept_public_instance_keeps_its_per_host_always(tmp_path):
    net = Net()
    b = WebBackends(incognito=False, search_options={"http_factory": net.factory()},
                    pool_options={"rng": random.Random(1), "clock": Clock()})
    b._brave_key = lambda: None
    web = WebAccess(Routing(search="local"), b)
    agent, _, _, prompts, out = make(tmp_path, {"go": [("", [search("c1")]), ("done", []), ("", [search("c2")]),
                                                       ("done", [])]}, web=web, answers=["a"])
    agent.run_turn("go")
    pick = b.searx_pick()
    host = httpx.URL(pick).host
    assert prompts[0].endswith(f"[a]lways for WebSearch via SearXNG at {host} this session: ")
    web.set_searxng("keep")
    t = b.local_search_target(web.routing.searxng_url, "auto")
    assert (t.public, t.kept, t.label) == (True, True, f"SearXNG at {host} (public instance)")
    agent.run_turn("go")  # the "always" for that host still answers: no second question
    assert len(prompts) == 1 and net.queries()[-1] == (host, "tinfoil enclaves")
    assert agent.web_log[-1]["instance"] == host


# ------------------------------------------------------------------ remembered good instances

def write_good(urls):
    path = state_dir() / GOOD_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"version": 1, "instances": urls}))
    return path


def test_remembered_instances_are_preferred_and_rotate_ignores_them():
    path = write_good(["https://gamma.example/", "https://gone.example/"])  # gone: not on the list any more
    for seed in range(12):
        assert pool(Net(), seed=seed, good_path=path).pick() == "https://gamma.example/"
    picks = {pool(Net(), seed=seed, good_path=path, rotate=True).pick() for seed in range(12)}
    assert picks == set(GOOD)
    picks = {pool(Net(), seed=seed, good_path=None).pick() for seed in range(12)}  # incognito: none read
    assert picks == set(GOOD)


def test_a_remembered_instance_that_fails_falls_back_to_a_random_one():
    path = write_good(["https://gamma.example/"])
    p = pool(Net({"gamma.example": 503}), good_path=path)
    assert p.pick() in set(GOOD) - {"https://gamma.example/"}


def test_rotate_comes_from_settings():
    assert resolve_routing(None, None, False, {"searxng_rotate": True}, "f").searxng_rotate is True
    assert resolve_routing(None, None, False, {}, "f").searxng_rotate is False
    assert WebAccess(Routing(searxng_rotate=True)).backends.pool().rotate is True
    with pytest.raises(settings.SettingsError, match="web.searxng_rotate must be true or false"):
        settings.check_web({"searxng_rotate": "yes"}, "f")


def test_a_search_that_answers_is_remembered_at_0600(tmp_path):
    net = Net()
    b = WebBackends(incognito=False, search_options={"http_factory": net.factory()},
                    pool_options={"rng": random.Random(1), "clock": Clock()})
    b._brave_key = lambda: None
    agent, *_ = make(tmp_path, {"go": [("", [search("c1")]), ("done", [])]},
                     web=WebAccess(Routing(search="local"), b))
    agent.run_turn("go")
    path = state_dir() / GOOD_FILE
    assert json.loads(path.read_text())["instances"] == [b.searx_pick()]
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600


def test_a_probe_alone_is_not_remembered(tmp_path):
    net = Net()
    b = WebBackends(incognito=False, search_options={"http_factory": net.factory()},
                    pool_options={"rng": random.Random(1), "clock": Clock()})
    b._brave_key = lambda: None
    agent, *_ = make(tmp_path, {"go": [("", [search("c1")]), ("done", [])]}, answers=["n"],
                     web=WebAccess(Routing(search="local"), b))
    agent.run_turn("go")
    assert not (state_dir() / GOOD_FILE).exists()


def test_incognito_writes_nothing(tmp_path, behind_proxy):
    net = Blocked(set())
    b = WebBackends(incognito=True, search_options={"http_factory": net.factory()},
                    pool_options={"rng": random.Random(1), "clock": Clock()})
    b._brave_key = lambda: None
    web = WebAccess(Routing(search="local"), b, incognito=True)
    agent, *_ = make(tmp_path, {"go": [("", [search("c1")]), ("done", [])]}, web=web)
    agent.run_turn("go")
    assert agent.web_log[-1]["status"] == "ok"
    net.blocked = ALL
    web.set_searxng("next")
    assert web.backends.local_search_target(None, "auto").name == "DuckDuckGo"  # blocked: waiting, in memory
    for name in (GOOD_FILE, CACHE_FILE):
        assert not (state_dir() / name).exists()
    assert not settings.user_path().exists()


def test_the_blocked_kind_reaches_the_model_not_the_advice(tmp_path, behind_proxy):
    net = Blocked(ALL)
    agent, *_ = make(tmp_path, {"go": [("", [search("c1")]), ("done", [])]},
                     web=WebAccess(Routing(search="local", local_search="searxng"), backends(net)))
    agent.run_turn("go")
    assert "sbx policy allow" not in tool_results(agent)[0]  # advice for the user, on screen only


def test_saving_keeps_the_rest_of_the_file_as_written():
    path = settings.user_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"voice": {"tts_voice": "af_heart"}, "web": {"search": "local"}, "ui": {}}))
    settings.save_user({"effort": "high"})
    settings.save_web({"searxng_url": "https://mine.example/"})
    assert json.loads(path.read_text()) == {"effort": "high", "voice": {"tts_voice": "af_heart"}, "ui": {},
                                            "web": {"search": "local", "searxng_url": "https://mine.example/"}}
    assert settings.voice_settings()["tts_voices"] == {"kokoro": "af_heart"}


# ------------------------------------------------------------------ a kept public instance stays a stranger's server

def test_keep_marks_a_pool_pick_or_a_listed_url_public_and_forget_removes_both():
    web = WebAccess(Routing(search="local"), backends(Net()))
    pick = web.backends.local_search_target(None, "auto").searxng
    web.set_searxng("keep")
    assert settings.web_settings()[0] == {"searxng_url": pick, "searxng_public": True}
    assert web.routing.searxng_public is True
    web.set_searxng("keep", "https://mine.example/")  # not a public instance as far as is known: yours
    assert settings.web_settings()[0] == {"searxng_url": "https://mine.example/"}
    assert web.routing.searxng_public is False
    web.set_searxng("keep", "https://gamma.example/")  # on the public list
    assert settings.web_settings()[0] == {"searxng_url": "https://gamma.example/", "searxng_public": True}
    web.set_searxng("forget")
    assert settings.web_settings()[0] == {} and web.routing.searxng_public is False


@pytest.mark.parametrize("url, flagged, list_at_hand, public", [
    ("https://mine.example/", False, False, True),  # the list can't be checked: a public host may be anyone's
    ("https://mine.example/", False, True, False),  # checked, and not on it: your own SearXNG
    ("https://mine.example/", True, True, True),  # kept from the pool (web.searxng_public)
    ("https://gamma.example/", False, True, True),  # on the list
    ("https://searx.lan/", False, False, False),  # on a private network
    ("http://localhost:8888/", False, False, False),
    ("https://10.0.0.5/", False, False, False),
])
def test_a_searxng_url_counts_as_yours_only_when_known_to_be(url, flagged, list_at_hand, public):
    b = backends(Net())
    if list_at_hand:
        b.pool().pick()  # reads the public instance list
    t = b.local_search_target(url, "auto", public=flagged)
    assert (t.public, t.label.endswith("(public instance)")) == (public, public)
    assert b.local_search_provider(url, "auto", public=flagged).endswith("(public instance)") == public


def test_under_incognito_a_kept_public_url_is_asked_about_as_a_strangers_with_its_own_always(tmp_path):
    # kept before web.searxng_public existed (no flag), and an incognito run reads no cached instance list
    web = WebAccess(Routing(search="local", searxng_url="https://gamma.example/"), backends(Net()), incognito=True)
    agent, _, _, prompts, out = make(tmp_path, {"go": [("", [search("c1")]), ("done", [])]}, web=web, answers=["a"])
    agent.run_turn("go")
    assert "via SearXNG at gamma.example (public instance)" in prompts[0]
    assert prompts[0].endswith("[a]lways for WebSearch via SearXNG at gamma.example this session: ")


def test_searxng_public_comes_from_settings_with_its_url_only():
    assert resolve_routing(None, None, False, {"searxng_url": "https://g.example/", "searxng_public": True},
                           "f").searxng_public is True
    assert resolve_routing(None, None, False, {"searxng_public": True}, "f").searxng_public is False
    with pytest.raises(settings.SettingsError, match="web.searxng_public must be true or false"):
        settings.check_web({"searxng_public": "yes"}, "f")


# --- which SearXNG hosts count as this machine or a private network --------------------------------------

@pytest.mark.parametrize("url, private", [
    ("http://localhost:8080", True), ("http://searx:8080", True), ("http://searx.lan", True),
    ("http://127.0.0.1:8888", True), ("http://10.0.0.5", True), ("http://[::1]:8080", True),
    ("http://searx.example.org", False), ("http://8.8.8.8", False),
    # one label that is all digits or starts with 0x resolves as an IPv4 literal, not a local name
    ("http://134744072", False), ("http://0x08080808", False), ("http://0X08080808:8080", False),
    # an IPv4-mapped IPv6 address is judged by the IPv4 address it maps
    ("http://[::ffff:8.8.8.8]", False), ("http://[::ffff:10.0.0.5]", True), ("http://[::ffff:127.0.0.1]", True),
    ("http://[::ffff:169.254.1.1]", True),
])
def test_private_hosts(url, private):
    from shh_code.web.webtools import _private_host
    assert _private_host(url) is private


def test_a_mapped_public_address_is_public_where_python_calls_it_private(monkeypatch):
    # Python 3.11.0 to 3.11.9 call every ::ffff:0:0/96 address private
    import ipaddress

    from shh_code.web.webtools import _private_host
    mapped = ipaddress.ip_network("::ffff:0:0/96")
    real = ipaddress.IPv6Address.is_private
    monkeypatch.setattr(ipaddress.IPv6Address, "is_private",
                        property(lambda self: self in mapped or real.fget(self)))
    assert _private_host("http://[::ffff:8.8.8.8]:8080") is False
    assert _private_host("http://[::ffff:192.168.1.2]") is True

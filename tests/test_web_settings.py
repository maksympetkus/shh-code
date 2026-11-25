"""Web routing: the "web" object of the user settings file, --web-search/--web-fetch/--no-web, /web for the
session, and the precedence between them."""
import json

import pytest

from shh_code import cli, settings
from shh_code.web.webtools import BUILTIN, Routing, WebAccess, resolve_routing
from test_p11_cli_main import PoolBackend, env  # noqa: F401  (env is a fixture)
from web_fakes import FakeWeb


def write_user(obj):
    p = settings.user_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj))
    return p


# ------------------------------------------------------------------ validation

def test_defaults():
    r = resolve_routing()
    assert (r.search, r.fetch, r.searxng_url, r.raw) == ("tinfoil", "tinfoil-then-local", None, False)
    assert r.search_source == r.fetch_source == BUILTIN


def test_user_file_is_read_and_validated():
    p = write_user({"web": {"search": "local", "fetch": "off", "searxng_url": "http://localhost:8888", "raw": True,
                            "unknown": 1}})
    user, where = settings.web_settings()
    assert user == {"search": "local", "fetch": "off", "searxng_url": "http://localhost:8888", "raw": True}
    assert where == str(p)
    r = resolve_routing(None, None, False, user, "~/settings.json")
    assert (r.search, r.fetch, r.raw) == ("local", "off", True)
    assert r.search_source == "~/settings.json (web.search)"


@pytest.mark.parametrize("web,msg", [
    ({"search": "google"}, "web.search must be one of tinfoil, local, off"),
    ({"fetch": "local-then-tinfoil"}, "web.fetch must be one of tinfoil-then-local, tinfoil, local, off"),
    ({"searxng_url": "ftp://x"}, 'web.searxng_url must be "auto" or an http:// or https:// URL'),
    ({"searxng_url": "http://u:p@host/"}, "web.searxng_url must be"),
    ({"raw": "yes"}, "web.raw must be true or false"),
    ({"proxy_dns": 1}, "web.proxy_dns must be true or false"),
    ({"local_search": "google"}, "web.local_search must be one of auto, duckduckgo, brave, searxng"),
    ("tinfoil", "web must be false or an object")])
def test_bad_values_name_the_file(web, msg):
    p = write_user({"web": web})
    with pytest.raises(settings.SettingsError) as e:
        settings.web_settings()
    assert msg in str(e.value) and str(p) in str(e.value)


def test_proxy_dns_comes_from_the_user_file_only(tmp_path):
    write_user({"web": {"proxy_dns": True}})
    user, _ = settings.web_settings()
    r = resolve_routing(None, None, False, user)
    assert r.proxy_dns is True and resolve_routing().proxy_dns is False
    assert WebAccess(r).backends._fetch_options == {"proxy_dns": True}
    assert WebAccess(Routing()).backends._fetch_options == {"proxy_dns": False}
    proj = settings.project_path(tmp_path)
    proj.parent.mkdir(parents=True)
    proj.write_text(json.dumps({"web": {"proxy_dns": True}}))
    assert "web" not in settings.load(proj)


def test_project_file_cannot_route_the_web(tmp_path):
    proj = settings.project_path(tmp_path)
    proj.parent.mkdir(parents=True)
    proj.write_text(json.dumps({"web": {"search": "nonsense"}}))
    assert "web" not in settings.load(proj)  # ignored unread, so it can neither route nor break anything


# ------------------------------------------------------------------ precedence

def test_flags_beat_the_file_and_no_web_beats_everything():
    user = {"search": "local", "fetch": "local"}
    r = resolve_routing("off", None, False, user, "f")
    assert (r.search, r.search_source, r.fetch, r.fetch_source) == ("off", "--web-search", "local", "f (web.fetch)")
    r = resolve_routing(None, None, True, user, "f")
    assert (r.search, r.fetch, r.search_source) == ("off", "off", "--no-web") and not r.any_on
    with pytest.raises(ValueError):
        resolve_routing("bing", None)


def test_web_command_changes_the_session_only():
    web = WebAccess(Routing(), FakeWeb())
    assert web.set_route("fetch", "off") == "web fetch: off (this session only)"
    assert web.routing.fetch == "off" and web.routing.fetch_source == "/web (this session)"
    assert web.set_route("search", "local").startswith("web search: local")
    assert not settings.user_path().exists()
    with pytest.raises(ValueError):
        web.set_route("fetch", "sometimes")
    with pytest.raises(ValueError):
        web.set_route("browse", "on")
    off = WebAccess(Routing(search="off", fetch="off"), FakeWeb())
    with pytest.raises(ValueError, match="off when this run started"):
        off.set_route("search", "tinfoil")


# ------------------------------------------------------------------ the command line

def test_parser_flags():
    args = cli.build_parser().parse_args(["--web-search", "local", "--web-fetch", "tinfoil"])
    assert (args.web_search, args.web_fetch, args.no_web) == ("local", "tinfoil", False)
    assert cli.build_parser("chat").parse_args(["--no-web"]).no_web
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["--web-search", "bing"])


def test_no_web_with_a_route_is_a_usage_error(env, capsys):
    env.use(PoolBackend())
    assert env.run("--no-web", "--web-search", "local", lines=["/exit"]) == cli.EXIT_USAGE
    assert "--no-web turns web search and fetch off" in capsys.readouterr().err


def test_bad_web_setting_is_a_usage_error(env, capsys):
    write_user({"web": {"fetch": "always"}})
    env.use(PoolBackend())
    assert env.run(lines=["/exit"]) == cli.EXIT_USAGE
    assert "web.fetch must be one of" in capsys.readouterr().err


def test_web_command_in_the_repl(env, capsys):
    write_user({"web": {"search": "local"}})
    env.use(PoolBackend())
    code = env.run("--web-fetch", "tinfoil", lines=["/web", "/web fetch off", "/web", "/web search bing", "/exit"])
    assert code == 0
    out = capsys.readouterr().out
    assert "search: local · fetch: tinfoil · asks each time" in out
    assert "web search: local (a public SearXNG instance (picked at random at the first search))  (" in out
    assert "(web.search)" in out
    assert "web fetch:  tinfoil  (--web-fetch)" in out
    assert "web fetch: off (this session only)" in out
    assert "web fetch:  off  (/web (this session))" in out
    assert "/web search must be one of tinfoil, local, off" in out
    assert "websearch enclave: not attested yet in this run" in out
    assert json.loads(settings.user_path().read_text()) == {"web": {"search": "local"}}  # nothing saved


def test_no_web_gives_the_model_no_web_tools(env, capsys, monkeypatch):
    made = []
    real = cli.__dict__.get("repl")

    def spy(agent, *a, **kw):
        made.append(agent)
        return real(agent, *a, **kw)

    monkeypatch.setattr(cli, "repl", spy)
    env.use(PoolBackend())
    assert env.run("--no-web", lines=["/web", "/web search tinfoil", "/exit"]) == 0
    agent = made[0]
    assert "WebSearch" not in agent.tools and "WebFetch" not in agent.tools
    out = capsys.readouterr().out
    assert "the web tools are not available in this session" in out and "off when this run started" in out
    env.use(PoolBackend())
    assert env.run(lines=["/exit"]) == 0
    assert list(made[1].tools)[-2:] == ["WebSearch", "WebFetch"]


def test_oneshot_without_a_terminal_denies_web_calls(env, capsys, monkeypatch):
    from test_p11_cli_main import call
    sent = []

    class NoNetwork(FakeWeb):
        def tinfoil_search(self, query, max_results):
            sent.append(query)
            return super().tinfoil_search(query, max_results)

    import shh_code.web.webtools as webtools
    monkeypatch.setattr(webtools, "WebBackends", lambda **kw: NoNetwork())
    env.use(PoolBackend([call("WebSearch", query="q", question="?")]))
    assert env.run("-p", "look it up") == cli.EXIT_DENIED
    assert sent == [] and "no terminal to ask the user on" in capsys.readouterr().err
    env.use(PoolBackend([call("WebSearch", query="q", question="?")]))
    assert env.run("-p", "look it up", "--yes") == cli.EXIT_DENIED  # --yes never approves a web call
    err = capsys.readouterr().err
    assert sent == [] and "--yes does not approve web requests" in err


# ------------------------------------------------------------------ web.local_search

def test_local_search_setting_and_flag():
    write_user({"web": {"search": "local", "local_search": "duckduckgo"}})
    user, _ = settings.web_settings()
    assert user["local_search"] == "duckduckgo"
    r = resolve_routing(None, None, False, user, "f")
    assert (r.local_search, r.local_search_source) == ("duckduckgo", "f (web.local_search)")
    assert resolve_routing().local_search == "auto"
    r = resolve_routing("local:brave", None, False, user, "f")
    assert (r.search, r.search_source, r.local_search, r.local_search_source) == (
        "local", "--web-search", "brave", "--web-search")
    with pytest.raises(ValueError, match="local:PROVIDER takes one of auto, duckduckgo, brave, searxng"):
        resolve_routing("local:bing", None)
    args = cli.build_parser().parse_args(["--web-search", "local:duckduckgo"])
    assert args.web_search == "local:duckduckgo"
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["--web-search", "local:bing"])


class Keys(FakeWeb):
    """FakeWeb whose provider choice runs through the real WebBackends.local_search_provider."""

    def __init__(self, brave_key=None):
        super().__init__()
        self.brave = brave_key

    def local_search_provider(self, searxng_url, choice="auto", *, public=False):
        from shh_code.web.webtools import WebBackends

        b = WebBackends()
        b._brave_key = lambda: self.brave
        return b.local_search_provider(searxng_url, choice, public=public)


@pytest.mark.parametrize("url,key,choice,expected", [
    ("https://searx.lan/", "k", "auto", "SearXNG at searx.lan"),
    (None, "k", "auto", "Brave"),
    (None, None, "auto", "a public SearXNG instance (picked at random at the first search)"),
    (None, "k", "searxng", "a public SearXNG instance (picked at random at the first search)"),
    ("https://searx.lan/", "k", "duckduckgo", "DuckDuckGo"),
    ("https://searx.lan/", "k", "brave", "Brave"),
    ("https://searx.lan/", None, "searxng", "SearXNG at searx.lan"),
])
def test_provider_order_and_explicit_choice(url, key, choice, expected):
    assert Keys(key).local_search_provider(url, choice) == expected


@pytest.mark.parametrize("url,choice,msg", [
    ("https://searx.lan/", "brave", "local search is set to brave, but there is no Brave Search API key (BRAVE_API_KEY)"),
])
def test_explicit_provider_not_configured_never_falls_back(url, choice, msg):
    from shh_code.web.types import NotConfigured

    with pytest.raises(NotConfigured) as e:
        Keys(None).local_search_provider(url, choice)
    assert msg in str(e.value)


def test_backends_local_search_sends_only_to_the_chosen_provider(monkeypatch):
    from shh_code.web import localsearch
    from shh_code.web.webtools import WebBackends

    got = []
    monkeypatch.setattr(localsearch, "search", lambda q, n, **kw: got.append(kw) or [])
    b = WebBackends()
    monkeypatch.setattr(b, "_brave_key", lambda: "k")
    b.local_search("q", 3, searxng_url="https://searx.lan/", choice="duckduckgo")
    b.local_search("q", 3, searxng_url="https://searx.lan/", choice="brave")
    b.local_search("q", 3, searxng_url="https://searx.lan/", choice="auto")
    assert got == [{"searxng_url": None, "brave_key": None, "public": False},
                   {"searxng_url": None, "brave_key": "k", "public": False},
                   {"searxng_url": "https://searx.lan/", "brave_key": None, "public": False}]


def test_web_command_sets_the_local_provider_for_the_session():
    web = WebAccess(Routing(), Keys(None))
    assert web.set_route("search", "local", "duckduckgo") == "web search: local (DuckDuckGo) (this session only)"
    assert (web.routing.search, web.routing.local_search, web.routing.local_search_source) == (
        "local", "duckduckgo", "/web (this session)")
    assert web.describe()[:3] == ["web search: local (DuckDuckGo)  (/web (this session))",
                                  "web fetch:  tinfoil-then-local  (built-in default)",
                                  "local search: duckduckgo  (/web (this session))"]
    assert web.set_route("search", "local", "brave") == "web search: local (brave: not configured) (this session only)"
    assert web.describe()[0].startswith("web search: local (brave: not configured)")
    assert web.set_route("search", "local", "auto") == ("web search: local (a public SearXNG instance (picked at "
                                                        "random at the first search)) (this session only)")
    with pytest.raises(ValueError, match="takes one of auto, duckduckgo, brave, searxng"):
        web.set_route("search", "local", "bing")
    with pytest.raises(ValueError, match="usage: /web"):
        web.set_route("fetch", "local", "duckduckgo")
    with pytest.raises(ValueError, match="usage: /web"):
        web.set_route("search", "tinfoil", "duckduckgo")
    off = WebAccess(Routing(search="off", fetch="off"), Keys(None))
    off.enabled = False
    with pytest.raises(ValueError, match="off when this run started"):
        off.set_route("search", "local", "duckduckgo")
    assert not settings.user_path().exists()


def test_web_search_local_provider_in_the_repl(env, capsys):
    env.use(PoolBackend())
    code = env.run(lines=["/web search local duckduckgo", "/web", "/web search local bing", "/web a b c d",
                          "/exit"])
    assert code == 0
    out = capsys.readouterr().out
    assert "web search: local (DuckDuckGo) (this session only)" in out
    assert "web search: local (DuckDuckGo)  (/web (this session))" in out
    assert "local search: duckduckgo  (/web (this session))" in out
    assert "/web search local takes one of auto, duckduckgo, brave, searxng" in out
    assert "usage: /web [search tinfoil|local|off] [search local auto|duckduckgo|brave|searxng]" in out

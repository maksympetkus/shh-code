"""WebSearch and WebFetch: registration, the approval gate (every call, "always" per tool and backend, plain
http:// asked every time, --yes never counts, no terminal means denied), the separately asked local fallback, a failed enclave
attestation, sub-agents asking through the parent, escaping in prompts and incognito."""
import threading

import pytest

from shh_code.agent import Agent
from shh_code.permissions import Permissions
from shh_code.subagent import SubAgent
from shh_code.web.types import EnclaveUnverified, FetchedPage, WebBlocked, WebError
from shh_code.web.webtools import (
    INCOGNITO_LINE,
    LOCAL_ALWAYS_NOTE,
    LOCAL_FETCH_SCOPE,
    SEES_LOCAL_FETCH,
    SEES_TINFOIL_SEARCH,
    WEB_RESULT_OPEN,
    Routing,
    WebAccess,
)
from web_fakes import FakeWeb, Model, emu, make, tc, tool_results


def tls_failure(host="plain.example"):
    """A WebError as localfetch raises it when the https handshake fails (WebError.https_failed set)."""
    e = WebError(f"the TLS handshake with {host} failed (WRONG_VERSION_NUMBER), so nothing was sent",
                 kind="TLS failure")
    e.https_failed = "TLS handshake failed"
    return e


def search(cid, query="tinfoil enclaves", question="what are they?", **kw):
    return tc("WebSearch", cid, query=query, question=question, **kw)


def fetch(cid, url="https://example.org/", question="what does it say?"):
    return tc("WebFetch", cid, url=url, question=question)


# ------------------------------------------------------------------ registration

def test_tools_only_with_web_access(tmp_path):
    plain = Agent(Model({}), Permissions(interactive=False), cwd=tmp_path)
    assert "WebSearch" not in plain.tools and "Web access" not in plain.history[0]["content"]
    agent, *_ = make(tmp_path, {})
    assert list(agent.tools)[-2:] == ["WebSearch", "WebFetch"]  # last: the rest of the list is unchanged
    assert agent.history[0]["content"].endswith(
        "- Say which sources you relied on when you use web results in an answer.\n")
    off = WebAccess(Routing(search="off", fetch="off"), FakeWeb())
    agent, *_ = make(tmp_path, {}, web=off)
    assert "WebSearch" not in agent.tools and "WebFetch" not in agent.tools


def test_chat_mode_and_sub_agents_have_them(tmp_path):
    agent, *_ = make(tmp_path, {}, mode="chat")
    assert {"WebSearch", "WebFetch"} <= set(agent.tools)
    system = agent.history[0]["content"]
    assert "browse the web here" not in system and "WebSearch and WebFetch reach the web" in system
    parent, *_ = make(tmp_path, {})
    for kind in ("explore", "general"):
        sub = SubAgent(parent, kind, f"{kind}#1", None, None, threading.Event())
        assert list(sub.tools)[-2:] == ["WebSearch", "WebFetch"]
        assert sub.web is parent.web and sub.web_log is parent.web_log


def test_prompt_and_schemas_stay_byte_stable(tmp_path):
    a, *_ = make(tmp_path, {})
    b, *_ = make(tmp_path, {})
    assert a.history[0]["content"] == b.history[0]["content"] and a.tool_schemas() == b.tool_schemas()
    a.web.set_route("search", "local")  # /web changes routing, never the prompt
    a.reset()
    assert a.history[0]["content"] == b.history[0]["content"] and a.tool_schemas() == b.tool_schemas()


# ------------------------------------------------------------------ approval

def test_every_search_is_asked_with_the_exact_query_backend_and_who_sees_it(tmp_path):
    agent, model, fake, prompts, _ = make(tmp_path, {
        "go": [("", [search("c1", query="first query"), search("c2", query="second query")]), ("done", [])]})
    assert agent.run_turn("go").status == "done"
    assert len(prompts) == 2  # two calls in one reply: two questions
    assert "query: first query" in prompts[0] and "query: second query" in prompts[1]
    for p in prompts:
        assert "via the Tinfoil websearch enclave (websearch.tinfoil.sh)" in p
        assert f"who sees it: {SEES_TINFOIL_SEARCH}" in p
        assert p.endswith("Send this search? [y]es / [n]o, another way / [s]top / [a]lways for WebSearch via tinfoil this session: ")
    assert [s[1] for s in fake.sent] == ["first query", "second query"]
    assert all(r.startswith(WEB_RESULT_OPEN) for r in tool_results(agent))


def test_exact_tinfoil_search_prompt(tmp_path):
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [search("c1")]), ("done", [])]})
    agent.run_turn("go")
    assert prompts == [
        "WebSearch via the Tinfoil websearch enclave (websearch.tinfoil.sh)\n"
        "  query: tinfoil enclaves\n"
        "  who sees it: Exa sees the redacted query from Tinfoil's IP\n"
        "Send this search? [y]es / [n]o, another way / [s]top / [a]lways for WebSearch via tinfoil this session: "]


def test_denial_ends_the_turn_and_sends_nothing(tmp_path):
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [search("c1"), fetch("c2")])]}, answers=["s"])
    result = agent.run_turn("go")
    assert result.status == "denied" and result.tool == "WebSearch"
    assert fake.sent == [] and len(prompts) == 1
    results = tool_results(agent)
    assert "The user denied WebSearch" in results[0] and "skipped" in results[1]
    assert agent.web_log[0]["approved"] is False and agent.web_log[0]["status"] == "denied"


def test_always_is_scoped_per_tool_and_backend(tmp_path):
    fake = FakeWeb(tinfoil_fetch_error=WebError("exa timed out"))
    agent, model, fake, prompts, _ = make(tmp_path, {
        "go": [("", [fetch("c1")]), ("", [fetch("c2")]), ("", [search("c3")]), ("done", [])]},
        fake=fake, answers=["a", "y", "y", "y", "y"])
    assert agent.run_turn("go").status == "done"
    # c1: tinfoil (always), its fallback (asked); c2: tinfoil covered, fallback asked again; c3: search asked
    assert "[a]lways for WebFetch via tinfoil" in prompts[0]
    assert "Fall back to fetching the page directly from this machine?" in prompts[1]
    assert "Fall back" in prompts[2] and "WebSearch via the Tinfoil" in prompts[3]
    assert len(prompts) == 4
    assert [s[0] for s in fake.sent] == ["local_fetch", "local_fetch", "tinfoil_search"]


def test_always_for_local_fetch_does_not_cover_plain_http(tmp_path):
    fake = FakeWeb(local_errors={"https://plain.example/": tls_failure()})
    agent, model, fake, prompts, _ = make(tmp_path, {
        "go": [("", [fetch("c1"), fetch("c2", url="http://plain.example/"), fetch("c3", url="https://b.example/"),
                     fetch("c4", url="http://plain.example/")]), ("done", [])]},
        routing=Routing(fetch="local"), fake=fake, answers=["a", "y", "y"])
    assert agent.run_turn("go").status == "done"
    # c1 (always); c2 upgraded (covered), https fails, plain http asked; c3 covered; c4 the same as c2
    assert len(prompts) == 3
    assert "[a]lways" not in prompts[1] and prompts[1].endswith("[y]es / [n]o, another way / [s]top: ")
    assert "plain http://" in prompts[1] and f"who sees it: {SEES_LOCAL_FETCH}" in prompts[0]
    assert [(s[1], s[2]) for s in fake.sent] == [
        ("https://example.org/", False), ("https://plain.example/", False), ("http://plain.example/", True),
        ("https://b.example/", False), ("https://plain.example/", False), ("http://plain.example/", True)]


def test_no_terminal_denies_even_with_yes(tmp_path):
    for auto_yes in (False, True):
        agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [search("c1")])]}, interactive=False,
                                              auto_yes=auto_yes)
        result = agent.run_turn("go")
        assert result.status == "denied" and fake.sent == [] and prompts == []
        assert "no terminal" in tool_results(agent)[0] and "--yes does not approve web requests" in tool_results(agent)[0]


@pytest.mark.parametrize("routing", [Routing(), Routing(search="local", fetch="local"), Routing(fetch="tinfoil")])
def test_yes_never_approves_any_web_call(tmp_path, routing):
    # the 2026-10-08 decision: every outgoing query or URL is asked; --yes is not an answer
    for call in (search("c1"), fetch("c1")):
        agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [call])]}, routing=routing,
                                              interactive=False, auto_yes=True)
        assert agent.run_turn("go").status == "denied" and fake.sent == []


def test_yes_with_a_terminal_still_asks_and_always_still_counts(tmp_path):
    agent, model, fake, prompts, _ = make(tmp_path, {
        "go": [("", [search("c1"), search("c2"), fetch("c3")]), ("done", [])]},
        auto_yes=True, answers=["a", "y"])
    assert agent.run_turn("go").status == "done"
    assert len(prompts) == 2 and "query: tinfoil enclaves" in prompts[0] and "url: https://example.org/" in prompts[1]
    assert [s[0] for s in fake.sent] == ["tinfoil_search", "tinfoil_search", "tinfoil_fetch"]


def test_yes_does_not_cover_plain_http_from_this_machine(tmp_path):
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [fetch("c1", url="http://plain.example/")])]},
                                          routing=Routing(fetch="local"), interactive=False, auto_yes=True)
    assert agent.run_turn("go").status == "denied" and fake.sent == []  # not even the https attempt
    assert "--yes does not approve web requests" in tool_results(agent)[0]
    # with an "always" for local fetches the https attempt goes, and plain http is still denied without a terminal
    fake = FakeWeb(local_errors={"https://plain.example/": tls_failure()})
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [fetch("c1", url="http://plain.example/")])]},
                                          routing=Routing(fetch="local"), fake=fake, interactive=False,
                                          auto_yes=True)
    agent.permissions.always.add(LOCAL_FETCH_SCOPE)
    assert agent.run_turn("go").status == "denied" and prompts == []
    assert fake.sent == [("local_fetch", "https://plain.example/", False)]
    assert "--yes does not cover it" in tool_results(agent)[0]


def test_operation_off_is_refused_without_asking(tmp_path):
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [search("c1")]), ("done", [])]},
                                          routing=Routing(search="off"))
    assert agent.run_turn("go").status == "done"
    assert prompts == [] and fake.sent == [] and "web search is off" in tool_results(agent)[0]


def test_bad_arguments_are_refused_before_asking(tmp_path):
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [
        fetch("c1", url="file:///etc/passwd"), fetch("c2", url="https://user:pw@example.org/"),
        tc("WebSearch", "c3", query=""), search("c4", max_results=50)]), ("done", [])]})
    agent.run_turn("go")
    assert prompts == [] and fake.sent == []
    assert all(r.startswith("[error]") for r in tool_results(agent))


def test_local_search_names_the_provider_and_needs_one(tmp_path):
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [search("c1")]), ("done", [])]},
                                          routing=Routing(search="local"))
    agent.run_turn("go")
    assert "who sees it: Brave sees your query and your IP" in prompts[0]
    assert fake.sent[0][0] == "local_search"
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [search("c1")]), ("done", [])]},
                                          routing=Routing(search="local", searxng_url="http://searx.local:8888"))
    agent.run_turn("go")
    assert "SearXNG at searx.local sees your query and your IP" in prompts[0]
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [search("c1")]), ("done", [])]},
                                          routing=Routing(search="local"), fake=FakeWeb(provider=None))
    agent.run_turn("go")
    assert prompts == [] and fake.sent == [] and "not configured" in tool_results(agent)[0]


def test_local_search_via_duckduckgo_asks_names_it_and_audits_it(tmp_path):
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [search("c1")]), ("done", [])]},
                                          routing=Routing(search="local"), fake=FakeWeb(provider="DuckDuckGo"))
    agent.run_turn("go")
    assert "WebSearch from this machine via DuckDuckGo" in prompts[0]
    assert "who sees it: DuckDuckGo sees your query and your IP" in prompts[0]
    entry = agent.web_log[0]
    assert (entry["backend"], entry["provider"], entry["approved"]) == ("local", "DuckDuckGo", True)


def test_explicit_local_provider_reaches_the_backend_and_unconfigured_is_refused_unasked(tmp_path):
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [search("c1")]), ("done", [])]},
                                          routing=Routing(search="local", local_search="duckduckgo",
                                                          searxng_url="http://searx.local:8888"))
    agent.run_turn("go")
    assert "via DuckDuckGo" in prompts[0] and fake.choices == ["duckduckgo"]
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [search("c1")]), ("done", [])]},
                                          routing=Routing(search="local", local_search="searxng"))
    agent.run_turn("go")
    assert prompts == [] and fake.sent == [] and "not configured: no searxng configured" in tool_results(agent)[0]


def test_yes_never_covers_a_duckduckgo_search(tmp_path):
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [search("c1")]), ("done", [])]},
                                          routing=Routing(search="local"), fake=FakeWeb(provider="DuckDuckGo"),
                                          auto_yes=True, interactive=False)
    agent.run_turn("go")
    assert fake.sent == []


def test_control_characters_are_shown_escaped(tmp_path):
    q = "evil\x1b[2J\x1b]0;title\x07 query\nsecond line\u202e"
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [search("c1", query=q)]), ("done", [])]})
    agent.run_turn("go")
    p = prompts[0]
    assert "\x1b" not in p and "\x07" not in p and "\u202e" not in p
    assert "\\x1b" in p or "\\u001b" in p
    assert "query: evil" in p and "\\nsecond line" in p  # the newline is visible, not a new prompt line
    assert fake.sent[0][1] == q.strip()  # what is sent is exactly what the model asked for


# ------------------------------------------------------------------ fallback and attestation

def test_fallback_is_asked_separately_and_a_no_stops(tmp_path):
    fake = FakeWeb(tinfoil_fetch_error=WebError("exa could not reach the site"))
    agent, model, fake, prompts, out = make(tmp_path, {"go": [("", [fetch("c1")])]}, fake=fake,
                                            answers=["y", "s"])
    result = agent.run_turn("go")
    assert result.status == "denied" and fake.sent == []
    assert len(prompts) == 2
    assert prompts[1] == (
        "WebFetch: Tinfoil could not fetch it (exa could not reach the site).\n"
        "Fall back to fetching the page directly from this machine?\n"
        "  url: https://example.org/\n"
        "  who sees it: the site sees the URL and your IP; your DNS resolver sees the host name and your IP\n"
        "Fetch it from this machine? [y]es / [n]o, another way / [s]top / [a]lways for WebFetch from this machine "
        "this session: ")
    entry = agent.web_log[0]
    assert entry["fallback"]["approved"] is False and entry["status"] == "denied"


def test_fallback_yes_fetches_locally(tmp_path):
    fake = FakeWeb(tinfoil_fetch_error=WebError("timeout"))
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [fetch("c1")]), ("done", [])]}, fake=fake)
    assert agent.run_turn("go").status == "done"
    assert fake.sent == [("local_fetch", "https://example.org/", False)]
    assert agent.web_log[0]["fallback"] == {"reason": "timeout", "approved": True}


def test_tinfoil_only_fetch_never_falls_back(tmp_path):
    fake = FakeWeb(tinfoil_fetch_error=WebError("exa timed out", kind="timeout"))
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [fetch("c1")]), ("done", [])]}, fake=fake,
                                          routing=Routing(fetch="tinfoil"))
    assert agent.run_turn("go").status == "done"
    assert len(prompts) == 1 and fake.sent == []
    assert "web request failed: timeout (URL: https://example.org/)" in tool_results(agent)[0]


def test_unverified_enclave_is_an_error_and_search_never_falls_back(tmp_path):
    fake = FakeWeb(verify_error=EnclaveUnverified("measurement mismatch"))
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [search("c1")]), ("done", [])]}, fake=fake)
    assert agent.run_turn("go").status == "done"
    assert fake.sent == [] and len(prompts) == 1
    result = tool_results(agent)[0]
    assert result.startswith("[error]") and "failed attestation" in result and "nothing was sent" in result
    assert agent.web.enclave is None


def test_unverified_enclave_on_fetch_asks_before_any_local_fallback(tmp_path):
    fake = FakeWeb(verify_error=EnclaveUnverified("bad quote"))
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [fetch("c1")])]}, fake=fake, answers=["y", "s"])
    assert agent.run_turn("go").status == "denied"
    assert fake.sent == [] and "the websearch enclave failed attestation (bad quote)" in prompts[1]


def test_local_fetch_refusal_is_an_error(tmp_path):
    class Blocking(FakeWeb):
        def local_fetch(self, url, *, allow_http, cancelled=None):
            raise WebBlocked("intranet.example.com resolves to 10.0.0.1", kind="blocked: private address")

    agent, model, fake, prompts, out = make(tmp_path, {"go": [("", [fetch("c1", url="https://intranet.example.com/")]),
                                                              ("done", [])]},
                                            fake=Blocking(), routing=Routing(fetch="local"))
    agent.run_turn("go")
    result = tool_results(agent)[0]
    assert "refused before anything was sent: blocked: private address (URL: https://intranet.example.com/)" in result
    assert "10.0.0.1" not in result and "resolves to 10.0.0.1" in out.getvalue()


# ------------------------------------------------------------------ sub-agents, emulated tools, incognito

def test_sub_agent_web_calls_are_asked_on_the_main_thread(tmp_path):
    agent, model, fake, prompts, _ = make(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="look it up", prompt="find x"),
                     tc("Agent", "a2", description="look too", prompt="find y")]), ("done", [])],
        "find x": [("", [search("s1", query="x query")]), ("x found", [])],
        "find y": [("", [fetch("s2", url="https://y.example/")]), ("y found", [])]})
    assert agent.run_turn("go").status == "done"
    assert len(prompts) == 2
    assert any(p.startswith("[general#1] WebSearch via") for p in prompts)
    assert any(p.startswith("[general#2] WebFetch via") for p in prompts)
    assert {e["agent"] for e in agent.web_log} == {"general#1", "general#2"}
    assert agent.web_tainted  # a sub-agent's web result taints the main conversation


def test_sub_agent_denial_stops_the_batch(tmp_path):
    agent, model, fake, prompts, _ = make(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="look", prompt="find x")])],
        "find x": [("", [search("s1")])]}, answers=["s"])
    assert agent.run_turn("go").status == "denied" and fake.sent == []


def test_emulated_tool_calls(tmp_path):
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [emu("WebSearch", query="q", question="what?"), "done"]},
                                          native=False)
    assert agent.run_turn("go").status == "done"
    assert len(prompts) == 1 and fake.sent[0][1] == "q"
    assert "## WebSearch" in agent.history[0]["content"]
    assert WEB_RESULT_OPEN in agent.history[-2]["content"]


def test_incognito_says_it_leaves_the_device_and_writes_nothing(tmp_path, monkeypatch):
    import os
    monkeypatch.chdir(tmp_path)
    xdg = [os.environ[k] for k in ("XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME")]
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [search("c1"), fetch("c2")]), ("done", [])]},
                                          incognito=True)
    from shh_code.recorder import SessionRecorder
    from shh_code.ui import UI
    agent.recorder = SessionRecorder(None, str(tmp_path), {"model": "m"}, UI())
    assert agent.run_turn("go").status == "done"
    assert all(INCOGNITO_LINE in p for p in prompts) and len(prompts) == 2
    assert list(tmp_path.iterdir()) == []
    assert all(not os.path.exists(d) or not any(os.scandir(d)) for d in xdg)
    assert agent.recorder.audits[0]["web"]  # kept in memory for /audit only


def test_page_fetched_as_given(tmp_path):
    page = FetchedPage("https://a.example/", "https://b.example/final", "text/html", "moved here")
    agent, model, fake, prompts, out = make(tmp_path, {"go": [("", [fetch("c1", url="https://a.example/")]),
                                                              ("done", [])]}, fake=FakeWeb(page=page))
    agent.run_turn("go")
    assert agent.web_log[0]["sources"] == ["https://b.example/final", "https://a.example/"]
    assert "sources: https://b.example/final, https://a.example/" in out.getvalue()


@pytest.mark.parametrize("answer", ["y", "a"])
def test_enclave_attestation_is_shown_once(tmp_path, answer):
    agent, model, fake, prompts, out = make(tmp_path, {"go": [("", [search("c1"), search("c2")]), ("done", [])]},
                                            answers=lambda q: answer)
    agent.run_turn("go")
    assert out.getvalue().count("✓ attested websearch enclave websearch.tinfoil.sh") == 1
    assert agent.web.enclave is not None


# ------------------------------------------------------------------ internal targets, proxies

@pytest.mark.parametrize("route", ["tinfoil-then-local", "tinfoil", "local"])
@pytest.mark.parametrize("url", ["http://169.254.169.254/latest/meta-data/", "https://[::ffff:a9fe:a9fe]/",
                                 "https://[fd00:ec2::254]/", "http://metadata.google.internal/",
                                 "https://localhost:8080/", "https://db.internal/", "https://nas.local/",
                                 "https://2130706433/", "https://10.0.0.1/"])
def test_internal_targets_are_refused_with_no_question_on_every_route(tmp_path, route, url):
    agent, model, fake, prompts, out = make(tmp_path, {"go": [("", [fetch("c1", url=url)]), ("done", [])]},
                                            routing=Routing(fetch=route))
    assert agent.run_turn("go").status == "done"
    assert prompts == [] and fake.sent == [] and fake.verified == 0 and model.reader_requests == []
    result = tool_results(agent)[0]
    assert result.startswith("[error] refused before anything was sent: blocked")
    assert agent.web_log[0]["approved"] is None and agent.web_log[0]["status"] == "error"


def test_local_fetch_question_names_the_proxy(tmp_path):
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [fetch("c1")]), ("done", [])]},
                                          routing=Routing(fetch="local"), fake=FakeWeb(proxy="gateway.example"))
    agent.run_turn("go")
    assert "  via proxy gateway.example; DNS happens at the proxy" in prompts[0]
    fake = FakeWeb(tinfoil_fetch_error=WebError("timeout"), proxy="gateway.example")
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [fetch("c1")]), ("done", [])]}, fake=fake)
    agent.run_turn("go")
    assert "via proxy" not in prompts[0] and "  via proxy gateway.example; DNS happens at the proxy" in prompts[1]
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [fetch("c1")]), ("done", [])]},
                                          routing=Routing(fetch="local"))
    agent.run_turn("go")
    assert "via proxy" not in prompts[0]


def test_real_backends_pass_proxy_dns_and_the_cancel_flag(tmp_path, monkeypatch):
    from shh_code.web import localfetch
    from shh_code.web.webtools import WebBackends

    seen = {}

    def fake_fetch(url, **kw):
        seen.update(kw, url=url)
        return FetchedPage(url, url, "text/plain", "x")
    monkeypatch.setattr(localfetch, "fetch", fake_fetch)
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [fetch("c1")]), ("done", [])]},
                                          web=WebAccess(Routing(fetch="local", proxy_dns=True)))
    monkeypatch.setattr(WebBackends, "local_proxy", staticmethod(lambda url: None))
    agent.run_turn("go")
    assert seen["proxy_dns"] is True and seen["cancelled"] == agent._cancelled and seen["allow_http"] is False


# ------------------------------------------------------------------ the local fallback is never pre-approved

def test_yes_never_approves_the_local_fallback(tmp_path):
    fake = FakeWeb(tinfoil_fetch_error=WebError("timeout"))
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [fetch("c1")])]}, fake=fake,
                                          interactive=False, auto_yes=True)
    assert agent.run_turn("go").status == "denied"
    # without a terminal the Tinfoil question is already denied: neither the enclave nor this machine is used
    assert fake.sent == [] and prompts == [] and fake.verified == 0
    entry = agent.web_log[0]
    assert "fallback" not in entry and "--yes" in entry["error"] and "no terminal" in entry["error"]


def test_yes_with_a_terminal_still_asks_for_the_fallback(tmp_path):
    fake = FakeWeb(tinfoil_fetch_error=WebError("timeout"))
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [fetch("c1")]), ("", [fetch("c2")]), ("done", [])]},
                                          fake=fake, auto_yes=True, answers=["y", "y", "y", "y"])
    assert agent.run_turn("go").status == "done"
    # --yes answers none of them: Tinfoil and the fallback, for each fetch
    assert len(prompts) == 4 and sum("Fall back to fetching" in p for p in prompts) == 2
    assert fake.sent == [("local_fetch", "https://example.org/", False)] * 2


def test_yes_does_not_cover_an_explicit_local_route(tmp_path):
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [fetch("c1")])]},
                                          routing=Routing(fetch="local"), interactive=False, auto_yes=True)
    assert agent.run_turn("go").status == "denied" and fake.sent == []


# ------------------------------------------------------------------ the enclave summary is never stale

def test_backends_report_the_enclave_actually_in_use_after_re_attestation(tmp_path):
    import dataclasses

    from shh_code.web.types import SearchHit
    from shh_code.web.webtools import WebBackends
    from web_fakes import SUMMARY

    newer = dataclasses.replace(SUMMARY, tag="v1.2.4", measurement="ef" * 24)

    class Enclave:
        current = SUMMARY
        last_search = {}

        def verify(self):
            return self.current

        def search(self, query, max_results):
            return [SearchHit("t", "https://example.org/", "s")]

    backends = WebBackends()
    backends._enclave = enclave = Enclave()
    assert backends.verify() is SUMMARY
    enclave.current = newer  # the enclave dropped its session and attested again (a new release, say)
    assert backends.verify() is newer
    enclave.current = SUMMARY
    agent, model, fake, prompts, out = make(tmp_path, {"go": [("", [search("c1")]), ("", [search("c2")]),
                                                              ("done", [])]},
                                            web=WebAccess(Routing(), backends))
    enclave_ref = backends._enclave

    def flip(question):
        if len(prompts) == 2:  # the second search is approved after the enclave re-attested
            enclave_ref.current = newer
        return "y"
    agent.permissions.input_fn = lambda q: (prompts.append(q), flip(q))[1]
    agent.run_turn("go")
    assert agent.web.enclave == newer
    assert out.getvalue().count("✓ attested websearch enclave") == 2 and "v1.2.4" in out.getvalue()


# ------------------------------------------------------------------ redirects to other hosts are asked again

class Redirecting(FakeWeb):
    """local_fetch of a URL in `hops` stops at a redirect to another host, as localfetch does."""

    def __init__(self, hops, **kw):
        super().__init__(**kw)
        self.hops = hops

    def local_fetch(self, url, *, allow_http, cancelled=None, **kw):
        from shh_code.web.types import RedirectElsewhere
        if url in self.hops:
            self.sent.append(("local_fetch", url, allow_http))
            raise RedirectElsewhere("redirect", self.hops[url], url)
        return super().local_fetch(url, allow_http=allow_http, cancelled=cancelled, **kw)


def test_redirect_to_another_host_is_asked_again_with_the_new_url(tmp_path):
    fake = Redirecting({"https://example.org/": "https://elsewhere.example/page"})
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [fetch("c1")]), ("done", [])]}, fake=fake,
                                          routing=Routing(fetch="local"), answers=["y", "y"])
    assert agent.run_turn("go").status == "done"
    assert len(prompts) == 2
    assert "https://example.org/ redirects to another site" in prompts[1]
    assert "url: https://elsewhere.example/page" in prompts[1] and SEES_LOCAL_FETCH in prompts[1]
    assert prompts[1].endswith("Follow the redirect and fetch this page? [y]es / [n]o, another way / [s]top: ")
    assert [s[1] for s in fake.sent] == ["https://example.org/", "https://elsewhere.example/page"]
    assert agent.web_log[0]["redirects"] == [{"url": "https://elsewhere.example/page", "approved": True}]


def test_a_no_to_the_redirect_sends_nothing_to_the_new_host(tmp_path):
    fake = Redirecting({"https://example.org/": "https://elsewhere.example/page"})
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [fetch("c1")])]}, fake=fake,
                                          routing=Routing(fetch="local"), answers=["y", "s"])
    result = agent.run_turn("go")
    assert result.status == "denied" and [s[1] for s in fake.sent] == ["https://example.org/"]
    assert agent.web_log[0]["status"] == "denied" and agent.web_log[0]["redirects"][0]["approved"] is False


def test_always_for_local_fetch_does_not_cover_a_redirect_elsewhere(tmp_path):
    fake = Redirecting({"https://example.org/": "https://elsewhere.example/page"})
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [fetch("c1")]), ("", [fetch("c2")]),
                                                            ("done", [])]}, fake=fake,
                                          routing=Routing(fetch="local"), answers=["a", "y", "y"])
    assert agent.run_turn("go").status == "done" and len(prompts) == 3  # c1, its redirect; c2's redirect again
    assert all("redirects to another site" in p and "[a]lways" not in p for p in prompts[1:])
    fake = Redirecting({"https://example.org/": "https://elsewhere.example/page"},
                       tinfoil_fetch_error=WebError("timeout"))
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [fetch("c1")]), ("done", [])]}, fake=fake,
                                          answers=["y", "y", "y"])
    assert agent.run_turn("go").status == "done" and len(prompts) == 3
    assert prompts[2].endswith("Follow the redirect and fetch this page? [y]es / [n]o, another way / [s]top: ")


def test_redirect_to_an_internal_host_is_refused_unasked(tmp_path):
    fake = Redirecting({"https://example.org/": "https://169.254.169.254/latest/"})
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [fetch("c1")]), ("done", [])]}, fake=fake,
                                          routing=Routing(fetch="local"))
    assert agent.run_turn("go").status == "done" and len(prompts) == 1
    # the page that redirected was fetched, so the model is not told "refused before anything was sent"
    assert "refused after the first request was sent: blocked: private address" in tool_results(agent)[0]
    assert "169.254" not in tool_results(agent)[0]  # the remote-chosen target never reaches the model


def test_a_redirect_to_plain_http_is_asked_again_with_the_http_warning(tmp_path):
    fake = Redirecting({"https://example.org/": "http://example.org/plain"})
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [fetch("c1")]), ("done", [])]}, fake=fake,
                                          routing=Routing(fetch="local"), answers=["a", "y"])
    assert agent.run_turn("go").status == "done" and len(prompts) == 2  # an earlier "always" does not cover http
    assert "https://example.org/ redirects to plain http://" in prompts[1] and "plain http://: the page" in prompts[1]
    assert prompts[1].endswith("Follow the redirect and fetch this page? [y]es / [n]o, another way / [s]top: ")
    assert fake.sent[-1] == ("local_fetch", "http://example.org/plain", True)


def test_a_redirect_back_to_an_approved_url_is_not_asked_twice(tmp_path):
    fake = Redirecting({"https://example.org/": "https://b.example/", "https://b.example/": "https://example.org/"})
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [fetch("c1")]), ("done", [])]}, fake=fake,
                                          routing=Routing(fetch="local"), answers=["y", "y"])
    agent.run_turn("go")
    assert len(prompts) == 2  # the URL and b.example; the loop back to the first URL is not asked again
    assert "more than" in agent.web_log[0]["error"]


def test_www_redirects_are_in_the_audit_and_the_sources(tmp_path):
    page = FetchedPage("https://python.org/", "https://www.python.org/", "text/html", "docs",
                       www_hops=("https://www.python.org/",))
    agent, model, fake, prompts, out = make(tmp_path, {"go": [("", [fetch("c1", url="https://python.org/")]),
                                                              ("done", [])]},
                                            fake=FakeWeb(page=page), routing=Routing(fetch="local"))
    assert agent.run_turn("go").status == "done" and len(prompts) == 1
    entry = agent.web_log[0]
    assert entry["www_redirects"] == ["https://www.python.org/"]
    assert entry["sources"] == ["https://www.python.org/", "https://python.org/"]
    from shh_code.web.webtools import format_web
    assert "1 www. redirect followed" in format_web(entry)


class NoLocalDNS(FakeWeb):
    """local_fetch as behind a proxy that alone can resolve `hosts` (localfetch raises NeedsProxyDNS)."""

    def __init__(self, hosts, redirect=None, **kw):
        super().__init__(proxy="gateway.proxy.example", **kw)
        self.hosts, self.redirect, self.calls = set(hosts), redirect or {}, []

    def local_fetch(self, url, *, allow_http, cancelled=None, proxy_dns_hosts=frozenset()):
        from urllib.parse import urlsplit

        from shh_code.web.types import NeedsProxyDNS, RedirectElsewhere
        host = urlsplit(url).hostname
        self.calls.append((url, set(proxy_dns_hosts)))
        if host in self.hosts and host not in proxy_dns_hosts:
            raise NeedsProxyDNS(f"{host} can't be resolved", host, "gateway.proxy.example")
        self.sent.append(("local_fetch", url, allow_http))
        if url in self.redirect:
            raise RedirectElsewhere("redirect", self.redirect[url], url)
        return self.page


def test_an_unresolvable_name_behind_a_proxy_is_asked_about(tmp_path):
    fake = NoLocalDNS({"example.org"})
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [fetch("c1")]), ("done", [])]}, fake=fake,
                                          routing=Routing(fetch="local"), answers=["y", "y"])
    assert agent.run_turn("go").status == "done" and len(prompts) == 2
    assert ("example.org can't be resolved on this machine; let the proxy gateway.proxy.example resolve and "
            "connect to it?") in prompts[1]
    assert "The proxy's answer cannot be checked against private addresses." in prompts[1]
    assert prompts[1].endswith("[a]lways for WebFetch proxy DNS for example.org this session: ")
    assert fake.calls[-1] == ("https://example.org/", {"example.org"})
    assert agent.web_log[0]["proxy_dns"] == [{"host": "example.org", "approved": True}]


def test_always_for_proxy_dns_covers_that_host_only(tmp_path):
    fake = NoLocalDNS({"example.org", "other.example"})
    calls = [fetch("c1"), fetch("c2"), fetch("c3", url="https://other.example/")]
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", calls), ("done", [])]}, fake=fake,
                                          routing=Routing(fetch="local"), answers=["a", "a", "y"])
    assert agent.run_turn("go").status == "done"
    dns_questions = [p for p in prompts if "can't be resolved" in p]
    assert len(dns_questions) == 2 and "other.example can't be resolved" in dns_questions[1]


def test_a_no_to_proxy_dns_sends_nothing(tmp_path):
    fake = NoLocalDNS({"example.org"})
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [fetch("c1")])]}, fake=fake,
                                          routing=Routing(fetch="local"), answers=["y", "s"])
    assert agent.run_turn("go").status == "denied" and fake.sent == []
    assert agent.web_log[0]["proxy_dns"] == [{"host": "example.org", "approved": False}]


def test_proxy_dns_without_a_terminal_is_denied_naming_the_setting(tmp_path):
    from shh_code.web import webtools
    from shh_code.web.types import NeedsProxyDNS

    agent, *_ = make(tmp_path, {}, interactive=False, auto_yes=True)
    rec = webtools._Call("main", "WebFetch", "local", "https://example.org/")
    with pytest.raises(webtools.WebDenied) as e:
        webtools._proxy_dns_question(agent, rec, "https://example.org/",
                                     NeedsProxyDNS("x", "example.org", "gateway.proxy.example"))
    assert "web.proxy_dns" in e.value.reason and "without a terminal" in e.value.reason
    assert rec.proxy_dns == [{"host": "example.org", "approved": False}]


def test_the_fallback_asks_proxy_dns_once_per_host(tmp_path):
    fake = NoLocalDNS({"example.org"}, tinfoil_fetch_error=WebError("timeout"))
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [fetch("c1")]), ("done", [])]}, fake=fake,
                                          answers=["y", "y", "y"])
    assert agent.run_turn("go").status == "done"
    assert len(prompts) == 3  # Tinfoil, the local fallback, then proxy DNS for example.org once
    assert "Fall back" in prompts[1] and "can't be resolved" in prompts[2]


# ------------------------------------------------------------------ http:// upgraded to https:// from this machine

PLAIN = "http://plain.example/doc"
UPGRADED = "https://plain.example/doc"


def test_http_is_upgraded_and_no_http_request_is_sent(tmp_path):
    page = FetchedPage(UPGRADED, UPGRADED, "text/html", "hello")
    agent, model, fake, prompts, out = make(tmp_path, {"go": [("", [fetch("c1", url=PLAIN)]), ("done", [])]},
                                            fake=FakeWeb(page=page), routing=Routing(fetch="local"))
    assert agent.run_turn("go").status == "done"
    assert len(prompts) == 1
    assert prompts[0] == (
        "WebFetch from this machine (local fetcher)\n"
        f"  url: {UPGRADED}, upgraded from {PLAIN}\n"
        f"  who sees it: {SEES_LOCAL_FETCH}\n"
        "Fetch this page? [y]es / [n]o, another way / [s]top / [a]lways for WebFetch from this machine this session: ")
    assert fake.sent == [("local_fetch", UPGRADED, False)]  # https only, never allow_http
    result = tool_results(agent)[0]
    assert result.startswith(f"[fetched over https: {UPGRADED} (upgraded from {PLAIN})]\n{WEB_RESULT_OPEN}")
    entry = agent.web_log[0]
    assert entry["upgrade"] == {"from": PLAIN, "to": UPGRADED, "outcome": "upgraded"}
    assert entry["sources"][0] == UPGRADED
    from shh_code.web.webtools import format_web
    assert "upgraded to https ·" in format_web(entry) and "failed" not in format_web(entry)


def test_an_https_404_is_returned_without_a_fallback(tmp_path):
    e = WebError("HTTP 404 from plain.example", kind="http status 404", sent=True)
    fake = FakeWeb(local_errors={UPGRADED: e})
    agent, model, fake, prompts, out = make(tmp_path, {"go": [("", [fetch("c1", url=PLAIN)]), ("done", [])]},
                                            fake=fake, routing=Routing(fetch="local"))
    assert agent.run_turn("go").status == "done"
    assert len(prompts) == 1 and fake.sent == [("local_fetch", UPGRADED, False)]
    assert "web request failed: http status 404" in tool_results(agent)[0]
    assert agent.web_log[0]["upgrade"]["outcome"] == "https failed, no fallback"


@pytest.mark.parametrize("failure, reason", [
    (tls_failure(), "TLS handshake failed"),
    (None, "connection refused"),  # a FirewallBlocked of the GENERIC kind, as localfetch.connection_cut gives
])
def test_an_https_failure_asks_about_plain_http_and_a_yes_fetches_it(tmp_path, failure, reason):
    from shh_code.web.types import GENERIC, FirewallBlocked

    if failure is None:
        failure = FirewallBlocked("couldn't reach plain.example (connection refused); if a firewall blocks it, allow "
                                  "it and retry", "plain.example", GENERIC)
        failure.https_failed = reason
    page = FetchedPage(PLAIN, PLAIN, "text/html", "hello")
    fake = FakeWeb(page=page, local_errors={UPGRADED: failure})
    agent, model, fake, prompts, out = make(tmp_path, {"go": [("", [fetch("c1", url=PLAIN)]), ("done", [])]},
                                            fake=fake, routing=Routing(fetch="local"), answers=["y", "y"])
    assert agent.run_turn("go").status == "done"
    assert len(prompts) == 2 and f"url: {UPGRADED}, upgraded from {PLAIN}" in prompts[0]
    assert prompts[1] == (
        f"WebFetch: https failed: {reason}.\n"
        "Fetch the page over plain http:// from this machine instead?\n"
        f"  url: {PLAIN}\n"
        f"  who sees it: {SEES_LOCAL_FETCH}\n"
        "  plain http://: the page travels unencrypted, so anyone on the way can read or change it; this is asked "
        "every time\n"
        "Fetch it over plain http? [y]es / [n]o, another way / [s]top: ")
    assert fake.sent == [("local_fetch", UPGRADED, False), ("local_fetch", PLAIN, True)]
    assert f"https failed for plain.example: {failure}" in out.getvalue().replace("\n    ", " ")
    assert not any(b for b in agent.web_log[0].get("blocked", []))  # not treated as a firewall block
    entry = agent.web_log[0]
    assert entry["upgrade"]["outcome"] == "fell back to http" and entry["upgrade"]["approved"] is True
    assert entry["upgrade"]["reason"] == reason
    assert tool_results(agent)[0].startswith(f"[https failed ({reason}); fetched over plain http after the user "
                                             f"approved it: {PLAIN}]")
    from shh_code.web.webtools import format_web
    assert f"upgraded to https, which failed ({reason}); plain http approved" in format_web(entry)


@pytest.mark.parametrize("failure", [tls_failure(), None])
def test_a_no_to_plain_http_sends_nothing_over_http(tmp_path, failure):
    from shh_code.web.types import GENERIC, FirewallBlocked

    if failure is None:
        failure = FirewallBlocked("couldn't reach plain.example (connection refused)", "plain.example", GENERIC)
        failure.https_failed = "connection refused"
    fake = FakeWeb(local_errors={UPGRADED: failure})
    agent, model, fake, prompts, out = make(tmp_path, {"go": [("", [fetch("c1", url=PLAIN)])]}, fake=fake,
                                            routing=Routing(fetch="local"), answers=["y", "s"])
    result = agent.run_turn("go")
    assert result.status == "denied" and len(prompts) == 2
    assert fake.sent == [("local_fetch", UPGRADED, False)]  # the https attempt only
    entry = agent.web_log[0]
    assert entry["status"] == "denied" and entry["upgrade"]["approved"] is False
    from shh_code.web.webtools import format_web
    assert "plain http denied" in format_web(entry)


def test_a_redirect_from_the_upgraded_url_to_http_still_asks(tmp_path):
    fake = Redirecting({UPGRADED: PLAIN})
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [fetch("c1", url=PLAIN)]), ("done", [])]},
                                          fake=fake, routing=Routing(fetch="local"), answers=["a", "y"])
    assert agent.run_turn("go").status == "done" and len(prompts) == 2
    assert "redirects to plain http://" in prompts[1] and "[a]lways" not in prompts[1]
    assert fake.sent == [("local_fetch", UPGRADED, False), ("local_fetch", PLAIN, True)]


def test_an_explicit_port_is_kept(tmp_path):
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [fetch("c1", url="http://plain.example:8080/x"),
                                                                 fetch("c2", url="http://plain.example:80/y")]),
                                                            ("done", [])]},
                                          routing=Routing(fetch="local"))
    assert agent.run_turn("go").status == "done"
    assert "url: https://plain.example:8080/x, upgraded from http://plain.example:8080/x" in prompts[0]
    assert [s[1] for s in fake.sent] == ["https://plain.example:8080/x", "https://plain.example/y"]


def test_an_https_failure_on_8080_falls_back_to_http_on_8080(tmp_path):
    fake = FakeWeb(local_errors={"https://plain.example:8080/": tls_failure()})
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [fetch("c1", url="http://plain.example:8080/")]),
                                                            ("done", [])]},
                                          fake=fake, routing=Routing(fetch="local"))
    assert agent.run_turn("go").status == "done" and len(prompts) == 2
    assert fake.sent == [("local_fetch", "https://plain.example:8080/", False),
                         ("local_fetch", "http://plain.example:8080/", True)]


def test_the_fallback_upgrades_too_and_tinfoil_gets_the_url_as_written(tmp_path):
    fake = FakeWeb(tinfoil_fetch_error=WebError("exa timed out"), local_errors={UPGRADED: tls_failure()})
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [fetch("c1", url=PLAIN)]), ("done", [])]},
                                          fake=fake, answers=["y", "y", "y"])
    assert agent.run_turn("go").status == "done"
    assert f"url: {PLAIN}" in prompts[0] and "Tinfoil" in prompts[0]
    assert "Fall back to fetching" in prompts[1] and f"url: {UPGRADED}, upgraded from {PLAIN}" in prompts[1]
    assert "[a]lways for WebFetch from this machine" in prompts[1]
    assert "https failed: TLS handshake failed" in prompts[2] and "[a]lways" not in prompts[2]
    assert fake.sent == [("local_fetch", UPGRADED, False), ("local_fetch", PLAIN, True)]
    entry = agent.web_log[0]
    assert entry["fallback"]["approved"] is True and entry["upgrade"]["outcome"] == "fell back to http"


def test_yes_and_no_terminal_never_reach_the_upgrade(tmp_path):
    for routing in (Routing(), Routing(fetch="local")):
        fake = FakeWeb(tinfoil_fetch_error=WebError("exa timed out"))
        agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [fetch("c1", url=PLAIN)])]}, fake=fake,
                                              routing=routing, interactive=False, auto_yes=True)
        assert agent.run_turn("go").status == "denied" and fake.sent == [] and prompts == []


# ------------------------------------------------------------------ "always" for local fetches, this session only

def test_always_on_the_fallback_covers_later_local_fetches_and_shows_the_note_once(tmp_path):
    fake = FakeWeb(tinfoil_fetch_error=WebError("exa timed out"))
    agent, model, fake, prompts, out = make(tmp_path, {
        "go": [("", [fetch("c1"), fetch("c2", url="https://b.example/")]), ("done", [])]},
        fake=fake, answers=["a", "a"])
    assert agent.run_turn("go").status == "done"
    # c1: Tinfoil (always), fallback (always); c2: both covered
    assert len(prompts) == 2 and "Fall back" in prompts[1]
    assert [s[1] for s in fake.sent] == ["https://example.org/", "https://b.example/"]
    assert out.getvalue().count(LOCAL_ALWAYS_NOTE) == 1
    assert LOCAL_FETCH_SCOPE in agent.permissions.always
    # the same always answers the local route (one scope for both)
    agent.web.set_route("fetch", "local")
    model.script["go"] = [("", [fetch("c3", url="https://c.example/")]), ("done", [])]
    assert agent.run_turn("go").status == "done" and len(prompts) == 2
    assert out.getvalue().count(LOCAL_ALWAYS_NOTE) == 1


def test_always_on_the_local_route_answers_the_fallback(tmp_path):
    fake = FakeWeb(tinfoil_fetch_error=WebError("exa timed out"))
    agent, model, fake, prompts, out = make(tmp_path, {"go": [("", [fetch("c1")]), ("done", [])]}, fake=fake,
                                            routing=Routing(fetch="local"), answers=["a", "y"])
    assert agent.run_turn("go").status == "done" and len(prompts) == 1
    agent.web.set_route("fetch", "tinfoil-then-local")
    model.script["go"] = [("", [fetch("c2")]), ("done", [])]
    assert agent.run_turn("go").status == "done"
    assert len(prompts) == 2 and "Tinfoil" in prompts[1]  # only the Tinfoil question; the fallback is covered
    assert [s[0] for s in fake.sent] == ["local_fetch", "local_fetch"]


def test_always_is_for_this_session_only_and_never_saved(tmp_path):
    fake = FakeWeb(tinfoil_fetch_error=WebError("exa timed out"))
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [fetch("c1")]), ("done", [])]}, fake=fake,
                                          routing=Routing(fetch="local"), answers=["a"])
    assert agent.run_turn("go").status == "done" and len(prompts) == 1
    before = {p for p in tmp_path.rglob("*")}
    # a new session (a new run: fresh permissions and web state) asks again
    agent, model, fake, prompts, out = make(tmp_path, {"go": [("", [fetch("c1")]), ("done", [])]}, fake=FakeWeb(),
                                            routing=Routing(fetch="local"), answers=["y"])
    assert agent.run_turn("go").status == "done" and len(prompts) == 1 and "[a]lways" in prompts[0]
    assert LOCAL_ALWAYS_NOTE not in out.getvalue()
    assert not any("always" in p.name for p in tmp_path.rglob("*") if p not in before)


def test_always_does_not_cover_http_personal_details_or_redirects_elsewhere(tmp_path):
    from shh_code.web import outbound

    personal = "https://example.org/search?q=jq.applebaum%40acmecorp.io"
    ident = outbound.Identity()
    fake = Redirecting({"https://example.org/r": "https://elsewhere.example/"},
                       tinfoil_fetch_error=WebError("exa timed out"),
                       local_errors={UPGRADED: tls_failure()})
    web = WebAccess(Routing(), fake, identity=ident)
    agent, model, fake, prompts, out = make(tmp_path, {
        "go": [("", [fetch("c1"), fetch("c2", url=PLAIN), fetch("c3", url=personal),
                     fetch("c4", url="https://example.org/r")]), ("done", [])]},
        web=web, fake=fake, answers=["a", "a", "y", "y", "y"])
    assert agent.run_turn("go").status == "done"
    # c1: Tinfoil (always) and fallback (always); c2: https covered, plain http asked; c3: personal details asked;
    # c4: the redirect to another host asked
    assert len(prompts) == 5
    assert "https failed: TLS handshake failed" in prompts[2] and "[a]lways" not in prompts[2]
    assert "personal details" in prompts[3] and "[a]lways" not in prompts[3]
    assert "redirects to another site" in prompts[4] and "[a]lways" not in prompts[4]

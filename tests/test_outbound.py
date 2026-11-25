"""The outbound quarantine (web/outbound.py and its use in webtools): the rules over a corpus of real developer
searches that must come through unchanged and queries holding each kind of personal detail, the user's name from
gecos and git, the optional model pass (success, failure and bad replies refuse, PII brought back is scrubbed
again), what the approval question and the audit show, the fetch URL warning and /web scrub."""
import io
import json
import types

import pytest

from shh_code.backends.base import BackendError, Check, ResponseVerification, StreamEvent
from shh_code.settings import SettingsError, check_web
from shh_code.usage import web_agent
from shh_code.web import outbound
from shh_code.web.outbound import (
    CARD,
    EMAIL,
    HOST,
    IBAN,
    IP,
    LOGIN,
    MAC,
    NAME,
    PATH,
    PHONE,
    SCRUB_PROMPT,
    TOKEN,
    Identity,
    make_identity,
    scrub,
    url_findings,
)
from shh_code.web.webtools import Routing, WebAccess, format_web, resolve_routing
from web_fakes import FakeWeb, Model, make, tc, tool_results

ID = make_identity(full_names=["Jonathan Q. Applebaum,,,"], emails=["jq.applebaum@acmecorp.io"], user="japple",
                   home="/Users/japple", hostnames=["japples-mbp.lan", "japples-mbp"])

# real developer searches that must reach the provider exactly as written
SURVIVE = [
    "python 3.12 asyncio TaskGroup error",
    "rust E0502 borrow",
    "nginx 1.25.3 proxy_pass 502",
    "react 18.2 useEffect",
    "localhost:8080 refused",
    "postgres 16 connection refused port 5432",
    "node 20.11.1 ERR_REQUIRE_ESM",
    "git@github.com permission denied (publickey)",
    "docker 172.17.0.0/16 conflicts with vpn",
    "kubectl get pods -n kube-system CrashLoopBackOff",
    "TypeError: Cannot read properties of undefined (reading 'map')",
    "std::io::Error kind NotFound rust",
    "how to use std::vector::emplace_back c++17",
    "django 5.0 migrations squash 2024-01-15",
    "chrome 120.0.6099.109 release notes",
    "release 2023-12-31 changelog",
    "gcc 13.2.0 -Wall -Wextra warnings",
    "http 127.0.0.1:3000 ECONNREFUSED",
    "0.0.0.0:443 bind address already in use",
    "::1 ipv6 localhost resolve",
    "subnet mask 255.255.255.0 meaning",
    "dns 8.8.8.8 vs 1.1.1.1 latency",
    "windows error 0x80070005 access denied",
    "unix timestamp 1700000000000 milliseconds",
    "openssl 3.0.13 CVE-2024-0727",
    "macOS 14.4 Sonoma kernel_task high cpu",
    "python TypeError unhashable type 'list'",
    "golang context deadline exceeded grpc",
    "pip install torch==2.2.1 cuda 12.1",
    "npm ERR! code ERESOLVE react@18.2.0",
    "@types/node 20.11 fetch types",
    "actions/checkout@v4 node20 deprecation",
    "AbstractSingletonProxyFactoryBean spring",
    "ERR_SSL_VERSION_OR_CIPHER_MISMATCH chrome",
    "useEffectCleanupFunctionHandler react hooks",
    "src/components/Button2Group.tsx import error",
    "~/.bashrc not sourced on login",
    "~/.ssh/config Host alias not working",
    "regex lookbehind python re 3.11",
    "sqlite 3.45 json_extract",
    '"user@example.com" placeholder html email input',
    "mysql error 1045 (28000) access denied",
    "http status 418 teapot",
    "time format 12:30:45 strftime",
    "ISO 8601 2024-03-01T12:00:00Z parse",
    "semver ~1.2.3 vs ^1.2.3",
    "version 4.2.0.1 installer",
    "v1.2.3.4 tag",
    "iptables 10.0.0.0/8 drop rule",
    "UUID v4 format 550e8400-e29b-41d4-a716-446655440000",
    "AWS lambda timeout 900 seconds",
    "vite 5.1 HMR websocket failed",
    "java.lang.NullPointerException at com.example.Foo.bar",
    "python -m pip install --upgrade pip",
    "redis 7.2 maxmemory-policy allkeys-lru",
    "terraform 1.7 for_each map of objects",
    "swift 5.9 macro expansion error",
    "rustc 1.76.0 E0277 the trait bound is not satisfied",
    "docker compose v2.24 depends_on condition service_healthy",
    "k8s 1.29 HPA scaling v2",
    "c# .net 8 System.Text.Json source generator",
    "ssh -p 2222 connection reset",
    "ssh://git@github.com/rust-lang/rust.git clone slow",
    "ping 192.0.2.1 documentation address",
    "jwt eyJ header meaning",
    "base64 decode padding error ==",
]

# (query, what must be left, the categories reported)
SCRUBBED = [
    ("error sending to john.doe@gmail.com smtp 550", "error sending to smtp 550", (EMAIL,)),
    ("call me +44 20 7946 0958 vpn", "call me vpn", (PHONE,)),
    ("support line (415) 555-0134 hours", "support line hours", (PHONE,)),
    ("030 12345678 berlin office", "berlin office", (PHONE,)),
    ("nginx 192.168.1.37 upstream timed out", "nginx upstream timed out", (IP,)),
    ("connect 84.17.33.201:5432 refused", "connect port 5432 refused", (IP,)),
    ("fe80::1ff:fe23:4567:890a%eth0 ping", "ping", (IP,)),
    ("ssh [2001:470:1f0b:1::2]:22 timeout", "ssh port 22 timeout", (IP,)),
    ("wifi mac 3c:22:fb:9a:11:0e not allowed", "wifi mac not allowed", (MAC,)),
    ("git clone https://bob:hunter2@git.acmecorp.io/team/repo.git fails",
     "git clone https://git.acmecorp.io/team/repo.git fails", (LOGIN,)),
    ("FileNotFoundError /Users/japple/work/secret-proj/main.py", "FileNotFoundError", (PATH,)),
    ("error in /home/alice/projects/x/build.rs", "error in", (PATH,)),
    ("C:\\Users\\Jonathan\\AppData\\Local\\Temp\\foo.log permission", "permission", (PATH,)),
    ("~japple/notes/todo.txt missing", "missing", (PATH,)),
    ("cannot open /mnt/data/japple/cache.db", "cannot open", (PATH,)),
    ("japples-mbp.lan mdns not resolving", "mdns not resolving", (HOST,)),
    ("Jonathan Applebaum rust crate", "rust crate", (NAME,)),
    ("applebaum python package bug", "python package bug", (NAME,)),
    ("JQ.Applebaum github issues", "github issues", (NAME,)),
    ("token eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U invalid",
     "token invalid", (TOKEN,)),
    ("AKIAIOSFODNN7EXAMPLE aws invalid", "aws invalid", (TOKEN,)),
    ("api key sk-proj-AbCdEf1234567890GhIjKl invalid", "api key invalid", (TOKEN,)),
    ("hash 9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08 mismatch", "hash mismatch", (TOKEN,)),
    ("secret wJalrXUtnFEMI/K7MDENG/bPxRfiCYzz9Kq2mE1 rejected", "secret rejected", (TOKEN,)),
    ("card 4111 1111 1111 1111 declined stripe test", "card declined stripe test", (CARD,)),
    ("pay 5500-0000-0000-0004 error", "pay error", (CARD,)),
    ("iban DE89 3704 0044 0532 0130 00 sepa xml", "iban sepa xml", (IBAN,)),
    ("GB82WEST12345698765432 validation", "validation", (IBAN,)),
    ("jonathan@acmecorp.io from 10.0.0.12 (/Users/japple/x)", "from", (EMAIL, IP, PATH)),
]


def test_corpus_size():
    assert len(SURVIVE) + len(SCRUBBED) >= 60 and len(SURVIVE) >= 60


@pytest.mark.parametrize("query", SURVIVE)
def test_developer_searches_survive_unchanged(query):
    r = scrub(query, ID)
    assert (r.text, r.categories) == (query, ())


def test_false_positive_rate_is_zero():
    changed = [q for q in SURVIVE if scrub(q, ID).changed]
    rate = len(changed) / len(SURVIVE)
    print(f"outbound rules: false positives {len(changed)}/{len(SURVIVE)} = {rate:.1%}")
    assert changed == []


@pytest.mark.parametrize("query,left,categories", SCRUBBED)
def test_personal_details_are_removed(query, left, categories):
    r = scrub(query, ID)
    assert (r.text, r.categories) == (left, categories)
    assert scrub(r.text, ID).text == r.text  # idempotent


def test_luhn_and_iban_checks_keep_lookalikes():
    assert scrub("order 4111 1111 1111 1112 status", ID).text == "order 4111 1111 1111 1112 status"
    assert scrub("ref DE00 3704 0044 0532 0130 00", ID).text == "ref DE00 3704 0044 0532 0130 00"


# ------------------------------------------------------------------ the user's name

def test_identity_from_gecos_git_and_host(monkeypatch):
    pw = types.SimpleNamespace(pw_name="mvandenberg", pw_gecos="Maria van den Berg,Room 4,,",
                               pw_dir="/home/mvandenberg")
    monkeypatch.setattr("pwd.getpwuid", lambda uid: pw)
    git = {"user.name": "Maria vdB", "user.email": "maria.berg+git@mailbox.org"}
    monkeypatch.setattr(outbound, "_git_global", lambda key: git.get(key, ""))
    monkeypatch.setattr("socket.gethostname", lambda: "marias-thinkpad")
    monkeypatch.setattr("socket.getfqdn", lambda: "marias-thinkpad.corp.example.net")
    outbound.local_identity.cache_clear()
    try:
        ident = outbound.local_identity()
    finally:
        outbound.local_identity.cache_clear()
    assert "Maria van den Berg" in ident.names and "Berg" in ident.names and "vdB" in ident.names
    assert "maria.berg+git" in ident.names and "mvandenberg" in ident.names
    assert ident.users == ("mvandenberg",) and ident.homes == ("/home/mvandenberg",)
    assert "marias-thinkpad" in ident.hosts
    cases = {
        "maria van den berg pandas bug": "pandas bug",
        "MARIA BERG sqlalchemy": "sqlalchemy",
        "bergamot tea": "bergamot tea",  # word-bounded: a longer word is not the name
        "github mvandenberg dotfiles": "github dotfiles",
        "marias-thinkpad.corp.example.net dns": "dns",
        "Maria\tvan  den Berg rust": "rust",
    }
    for query, left in cases.items():
        assert scrub(query, ident).text == left, query


def test_name_parts_of_two_letters_and_generic_words_are_not_matched():
    ident = make_identity(full_names=["Docker User", "Al Li"], emails=["admin@example.org"], user="root")
    # the whole names only: each part is generic or too short
    assert ident.names == ("Docker User", "Al Li")
    assert scrub("docker user namespace remap", ident).text == "namespace remap"
    assert scrub("docker build cache", ident).text == "docker build cache"
    assert scrub("al dente li ion battery", ident).text == "al dente li ion battery"


def test_unreadable_sources_give_an_empty_identity(monkeypatch):
    def boom(*a, **k):
        raise KeyError("no entry")
    monkeypatch.setattr("pwd.getpwuid", boom)
    monkeypatch.setattr(outbound, "_git_global", lambda key: "")
    monkeypatch.setattr("socket.gethostname", lambda: "localhost")
    monkeypatch.setattr("socket.getfqdn", lambda: "localhost")
    monkeypatch.setenv("USER", "x")
    outbound.local_identity.cache_clear()
    try:
        ident = outbound.local_identity()
    finally:
        outbound.local_identity.cache_clear()
    assert ident.names == () and ident.hosts == ()


# ------------------------------------------------------------------ in the search call

def search(cid, query, question="what?"):
    return tc("WebSearch", cid, query=query, question=question)


def fetch(cid, url, question="what?"):
    return tc("WebFetch", cid, url=url, question=question)


class ScrubModel(Model):
    """The web fakes' model, answering the outbound scrub's requests with `scrub` (text, or an exception)."""

    def __init__(self, script, scrub_reply="", **kw):
        super().__init__(script, **kw)
        self.scrub_reply = scrub_reply
        self.scrub_requests = []

    def chat_stream(self, messages, *, max_tokens=None, temperature=None, tools=None, top_p=None, effort=None):
        if messages[0]["content"] != SCRUB_PROMPT:
            yield from super().chat_stream(messages, max_tokens=max_tokens, temperature=temperature, tools=tools,
                                           top_p=top_p, effort=effort)
            return
        self.scrub_requests.append(([dict(m) for m in messages], tools, {"max_tokens": max_tokens,
                                                                         "temperature": temperature,
                                                                         "effort": effort}))
        self._last = None
        if isinstance(self.scrub_reply, Exception):
            raise self.scrub_reply
        yield StreamEvent("content", self.scrub_reply)
        self.last_usage = {"prompt_tokens": 60, "completion_tokens": 9}
        self._last = ResponseVerification(True, True, [Check("aead", True)])


def scrub_agent(tmp_path, query, *, reply="", mode="model", answers=None, sessions=None, routing=None, **kw):
    routing = routing or Routing(search="local", outbound_scrub=mode)
    model = ScrubModel({"go": [("", [search("c1", query)]), ("done", [])]}, scrub_reply=reply)
    fake = FakeWeb()
    web = WebAccess(routing, fake, identity=ID)
    agent, _, fake, prompts, out = make(tmp_path, {}, web=web, fake=fake, answers=answers, **kw)
    agent.backend = model  # same fake: the scrub's requests are told apart by their system prompt
    if sessions is not None:
        agent.sessions = sessions
    else:
        routing.outbound_model = agent.model
    return agent, model, fake, prompts


QUERY = "pandas merge error for jonathan@acmecorp.io on japples-mbp"


def test_rules_mode_shows_the_sent_query_and_categories_only(tmp_path):
    agent, model, fake, prompts = scrub_agent(tmp_path, QUERY, mode="rules")
    assert agent.run_turn("go").status == "done"
    assert fake.sent[0][1] == "pandas merge error for on"
    assert "query: pandas merge error for on" in prompts[0]
    assert "personal details removed: email, hostname" in prompts[0]
    assert "jonathan" not in prompts[0] and "japples" not in prompts[0] and "acmecorp" not in prompts[0]
    assert model.scrub_requests == []
    entry = agent.web_log[0]
    assert entry["query"] == "pandas merge error for on"
    assert entry["scrub"] == {"mode": "rules", "removed": ["email", "hostname"]}
    assert "jonathan" not in json.dumps(agent.web_log)
    assert "personal details removed (email, hostname)" in format_web(entry)


def test_unchanged_query_has_no_note(tmp_path):
    agent, model, fake, prompts = scrub_agent(tmp_path, "rust E0502 borrow", mode="rules")
    agent.run_turn("go")
    assert "personal details removed" not in prompts[0] and fake.sent[0][1] == "rust E0502 borrow"
    assert agent.web_log[0]["scrub"] == {"mode": "rules", "removed": []}


def test_the_note_is_dim_with_colour(tmp_path):
    agent, model, fake, prompts = scrub_agent(tmp_path, QUERY, mode="rules")
    agent._preview_target = lambda: ("truecolor", 1000)
    agent.run_turn("go")
    assert "\x1b[2m  personal details removed: email, hostname\x1b[0m" in prompts[0]
    assert "query: pandas merge error for on" in prompts[0]


def test_model_pass_success(tmp_path):
    agent, model, fake, prompts = scrub_agent(tmp_path, QUERY, reply="pandas merge error\n")
    assert agent.run_turn("go").status == "done"
    messages, tools, kw = model.scrub_requests[0]
    assert tools is None and [m["role"] for m in messages] == ["system", "user"]
    assert messages[1]["content"] == "pandas merge error for on"  # the rules ran first; no history
    assert kw == {"max_tokens": outbound.SCRUB_MAX_TOKENS, "temperature": 0, "effort": "off"}
    assert fake.sent[0][1] == "pandas merge error"
    assert "query: pandas merge error" in prompts[0]
    assert "personal details removed: email, hostname, model rewrite" in prompts[0]
    entry = agent.web_log[0]
    assert entry["scrub"] == {"mode": "model", "removed": ["email", "hostname", "model rewrite"],
                              "model": agent.model}
    rows = {r.agent: r for r in agent.usage._requests}
    assert "outbound-scrub#1" in rows and web_agent("outbound-scrub#1") and web_agent("web-reader#1")
    assert any(v["agent"] == "outbound-scrub#1" for v in agent.verification_log)


@pytest.mark.parametrize("reply,why", [
    ("pandas merge error\nhere you go", "more than one line"),
    ("", "empty reply"),
    ("x" * 401, "longer than 400"),
    ("pandas \x1b[31m merge", "control characters"),
])
def test_invalid_model_reply_refuses(tmp_path, reply, why):
    agent, model, fake, prompts = scrub_agent(tmp_path, QUERY, reply=reply)
    assert agent.run_turn("go").status == "done"
    assert fake.sent == [] and prompts == []  # nothing sent, nothing asked
    result = tool_results(agent)[0]
    assert "refused before anything was sent: outbound scrub failed (query: pandas merge error for on)" in result
    assert "here you go" not in result and "xxxxxxxxxx" not in result  # the reply itself is never passed on
    assert "here you go" not in json.dumps(agent.web_log)
    assert why in agent.web_log[0]["error"] and agent.web_log[0]["status"] == "error"


def test_model_failure_refuses_and_never_sends_the_rule_scrubbed_query(tmp_path):
    agent, model, fake, prompts = scrub_agent(tmp_path, QUERY, reply=BackendError("HTTP 500 upstream"))
    assert agent.run_turn("go").status == "done"
    assert fake.sent == [] and prompts == []
    assert "refused before anything was sent" in tool_results(agent)[0]
    assert "HTTP 500" not in tool_results(agent)[0]  # the detail is for the user's screen only
    assert "the request failed: HTTP 500 upstream" in agent.web_log[0]["error"]


def test_reply_that_brings_pii_back_is_scrubbed_again(tmp_path):
    agent, model, fake, prompts = scrub_agent(tmp_path, QUERY, reply="pandas merge error Jonathan Applebaum 10.1.2.3")
    agent.run_turn("go")
    assert fake.sent[0][1] == "pandas merge error"
    assert "personal details removed: email, IP address, hostname, name, model rewrite" in prompts[0]


def test_model_mode_on_another_model_attests_it_through_the_session_pool(tmp_path):
    class Sessions:
        def __init__(self, backend):
            self.backend, self.calls = backend, []

        def backend_for(self, model, on_new=None, **kw):
            self.calls.append(model)
            on_new(types.SimpleNamespace(model=model, ok=True))
            return self.backend

    scrubber = ScrubModel({}, scrub_reply="pandas merge error")
    sessions = Sessions(scrubber)
    agent, model, fake, prompts = scrub_agent(tmp_path, QUERY, sessions=sessions)
    agent.web.routing.outbound_model = "gemma4-31b"
    import shh_code.recorder as recorder
    recorder_facts = recorder.attestation_facts
    try:
        recorder.attestation_facts = lambda r: {"model": r.model}
        agent.run_turn("go")
    finally:
        recorder.attestation_facts = recorder_facts
    assert sessions.calls == ["gemma4-31b"] and scrubber.scrub_requests and not model.scrub_requests
    assert fake.sent[0][1] == "pandas merge error"
    assert {"model": "gemma4-31b", "for": "outbound-scrub#1"} in agent.attested_log
    assert [r.model for r in agent.usage._requests if r.agent == "outbound-scrub#1"] == ["gemma4-31b"]


def test_model_mode_without_a_session_pool_refuses(tmp_path):
    agent, model, fake, prompts = scrub_agent(tmp_path, QUERY, sessions=None)
    agent.sessions = None
    agent.web.routing.outbound_model = "some-other-model"
    agent.run_turn("go")
    assert fake.sent == [] and "refused before anything was sent" in tool_results(agent)[0]


def test_tinfoil_search_gets_the_rules_but_never_the_model_pass(tmp_path):
    routing = Routing(search="tinfoil", outbound_scrub="model")
    agent, model, fake, prompts = scrub_agent(tmp_path, QUERY, reply="never used", routing=routing)
    agent.run_turn("go")
    assert fake.sent[0][:2] == ("tinfoil_search", "pandas merge error for on")
    assert model.scrub_requests == [] and agent.web_log[0]["scrub"]["mode"] == "rules"
    assert "personal details removed: email, hostname" in prompts[0]


def test_query_with_nothing_left_is_refused(tmp_path):
    agent, model, fake, prompts = scrub_agent(tmp_path, "jonathan@acmecorp.io", mode="rules")
    agent.run_turn("go")
    assert fake.sent == [] and prompts == [] and "nothing is left" in agent.web_log[0]["error"]


def test_loaded_secret_still_refuses_outright_and_the_audit_keeps_no_pii(tmp_path, monkeypatch):
    monkeypatch.setattr("shh_code.keyfile._loaded", {"SEKRET-KEY-123"})
    agent, model, fake, prompts = scrub_agent(tmp_path, "SEKRET-KEY-123 jonathan@acmecorp.io", mode="model")
    agent.run_turn("go")
    assert fake.sent == [] and prompts == [] and model.scrub_requests == []
    assert "contains an API key" in tool_results(agent)[0]
    dumped = json.dumps(agent.web_log)
    assert "SEKRET" not in dumped and "jonathan" not in dumped


def test_incognito_writes_nothing_with_the_model_pass(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    agent, model, fake, prompts = scrub_agent(tmp_path, QUERY, reply="pandas merge error", incognito=True)
    agent.web.incognito = True
    assert agent.run_turn("go").status == "done" and fake.sent
    assert list(tmp_path.iterdir()) == []


# ------------------------------------------------------------------ fetch URLs

def test_url_findings():
    assert url_findings("https://github.com/rust-lang/rust/issues/1", ID) == ()
    assert url_findings("https://github.com/rust-lang/rust/commit/" + "ab12" * 10, ID) == ()  # commit hash
    # percent-encoded, the address is also the user's first name to the rules
    assert url_findings("https://example.org/u?email=jonathan%40acmecorp.io", ID) == (EMAIL, NAME)
    assert url_findings("https://example.org/u?email=someone%40mailbox.org", ID) == (EMAIL,)
    assert url_findings("https://github.com/applebaum/dotfiles", ID) == (NAME,)
    assert url_findings("https://84.17.33.201/status", ID) == (IP,)
    assert url_findings("http://japples-mbp.lan:8000/", ID) == (HOST,)
    assert url_findings("https://jonathan-applebaum.dev/", ID) == ()  # the host is the site's, not ours
    assert url_findings("https://x.example/?token=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.abcdefghijk", ID) == (TOKEN,)


PERSONAL_URL = "https://example.org/search?q=jonathan%40acmecorp.io"


def test_local_fetch_with_personal_details_warns_and_always_does_not_cover_it(tmp_path):
    routing = Routing(fetch="local")
    fake = FakeWeb()
    web = WebAccess(routing, fake, identity=ID)
    agent, model, fake, prompts, _ = make(tmp_path, {
        "go": [("", [fetch("c1", "https://example.org/a"), fetch("c2", PERSONAL_URL),
                     fetch("c3", PERSONAL_URL), fetch("c4", "https://example.org/b")]), ("done", [])]},
        web=web, fake=fake, answers=["a", "y", "y"])
    assert agent.run_turn("go").status == "done"
    assert len(prompts) == 3  # c1 (always), c2 and c3 asked every time, c4 covered
    for p in prompts[1:]:
        assert "warning: this URL contains personal details (email, name); the site will see them" in p
        assert "[a]lways" not in p
    assert "url: " + PERSONAL_URL in prompts[1]  # never rewritten
    assert [s[1] for s in fake.sent] == ["https://example.org/a", PERSONAL_URL, PERSONAL_URL,
                                         "https://example.org/b"]
    assert agent.web_log[1]["personal_details"] == ["email", "name"]
    assert "URL has personal details (email, name)" in format_web(agent.web_log[1])


def test_fallback_warns_too(tmp_path):
    from shh_code.web.types import WebError

    web = WebAccess(Routing(), FakeWeb(tinfoil_fetch_error=WebError("exa timed out")), identity=ID)
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [fetch("c1", PERSONAL_URL)]), ("done", [])]},
                                          web=web)
    agent.run_turn("go")
    assert "personal details" not in prompts[0]  # the Tinfoil fetch question is unchanged
    assert "Fall back" in prompts[1] and "this URL contains personal details (email, name)" in prompts[1]


# ------------------------------------------------------------------ settings and /web scrub

def test_settings_and_routing():
    assert check_web({"outbound_scrub": "model", "outbound_model": "glm-5-3"}, "s") == \
        {"outbound_scrub": "model", "outbound_model": "glm-5-3"}
    with pytest.raises(SettingsError):
        check_web({"outbound_scrub": "llm"}, "s")
    with pytest.raises(SettingsError):
        check_web({"outbound_model": "bad model"}, "s")
    r = resolve_routing(user={"outbound_scrub": "model"})
    assert (r.outbound_scrub, r.outbound_model, r.scrub_source) == \
        ("model", "auto", "settings.json (web.outbound_scrub)")
    assert check_web({"outbound_model": "auto"}, "s") == {"outbound_model": "auto"}
    assert Routing().outbound_scrub == "rules"


def test_auto_is_the_default_and_tries_priced_chat_models_cheapest_first():
    from shh_code.pricing import PRICES

    assert outbound.DEFAULT_SCRUB_MODEL == "auto" and Routing().outbound_model == "auto"
    order = outbound.scrub_candidates()
    assert order == ["gemma4-31b", "deepseek-v4-1-flash", "glm-5-3"]  # pinned prices of 2026-11-13
    assert all(PRICES.get(m) is not None for m in order)


def test_web_scrub_command(tmp_path):
    from shh_code.cli import _web_command
    from shh_code.ui import UI

    web = WebAccess(Routing(), FakeWeb(), identity=Identity())
    agent = types.SimpleNamespace(web=web)
    out = io.StringIO()
    ui = UI(out=out, err=out, color=False)
    _web_command("scrub model", agent, ui)
    assert web.routing.outbound_scrub == "model" and web.routing.scrub_source == "/web (this session)"
    assert "outbound scrub: model (auto: the cheapest model that attests;" in out.getvalue()
    web.scrub_auto_model = "deepseek-v4-1-flash"
    _web_command("", agent, ui)
    assert "outbound scrub: model (auto: the cheapest model that attests, deepseek-v4-1-flash this session" \
        in out.getvalue()
    web.routing.outbound_model = "gemma4-31b"
    _web_command("", agent, ui)
    assert "outbound scrub: model (gemma4-31b, attested" in out.getvalue()
    _web_command("scrub rules", agent, ui)
    assert web.routing.outbound_scrub == "rules"
    _web_command("scrub maybe", agent, ui)
    assert "/web scrub takes one of rules, model" in out.getvalue() and web.routing.outbound_scrub == "rules"
    _web_command("scrub", agent, ui)
    assert "usage: /web" in out.getvalue() and "scrub rules|model" in out.getvalue()


# --- web.outbound_model "auto" ----------------------------------------------------------------------

STALE = ("attestation check 'latest release' failed for gemma4-31b-inf16-0.tinfoil.containers.tinfoil.dev: this "
         "enclave runs v0.0.30, older than v0.0.31, the oldest release of tinfoilsh/confidential-gemma4-31b this "
         "version of shh-code accepts; rejected")


class AutoSessions:
    """A session pool where the models in `refuse` fail attestation with the given text."""

    def __init__(self, backend, refuse=None):
        self.backend, self.refuse, self.calls = backend, dict(refuse or {}), []

    def backend_for(self, model, on_new=None, **kw):
        from shh_code.backends.base import VerificationError
        self.calls.append(model)
        if model in self.refuse:
            raise VerificationError(self.refuse[model])
        return self.backend


def auto_agent(tmp_path, refuse=None, *, query=QUERY, model_name="outbound_model", **kw):
    scrubber = ScrubModel({}, scrub_reply="pandas merge error")
    sessions = AutoSessions(scrubber, refuse)
    routing = Routing(search="local", outbound_scrub="model")
    model = ScrubModel({"go": [("", [search("c1", query)]), ("done", [])]}, scrub_reply="never")
    fake = FakeWeb()
    web = WebAccess(routing, fake, identity=ID)
    agent, _, fake, prompts, out = make(tmp_path, {}, web=web, fake=fake, **kw)
    agent.backend = model
    agent.sessions = sessions
    agent._model = "main-model"  # not in the price table, so every candidate goes through the pool
    return agent, sessions, scrubber, fake, prompts, out


def test_auto_uses_the_cheapest_model_that_attests(tmp_path):
    agent, sessions, scrubber, fake, prompts, out = auto_agent(tmp_path)
    agent.run_turn("go")
    assert sessions.calls == ["gemma4-31b"] and scrubber.scrub_requests
    assert fake.sent[0][1] == "pandas merge error"
    assert agent.web_log[0]["scrub"]["model"] == "gemma4-31b"
    assert agent.web.scrub_auto_model == "gemma4-31b"
    assert "skipped" not in out.getvalue()


def test_auto_skips_a_stale_model_with_a_dim_note_naming_it(tmp_path):
    agent, sessions, scrubber, fake, prompts, out = auto_agent(tmp_path, {"gemma4-31b": STALE})
    agent.run_turn("go")
    assert sessions.calls == ["gemma4-31b", "deepseek-v4-1-flash"]
    assert fake.sent[0][1] == "pandas merge error"
    assert agent.web_log[0]["scrub"]["model"] == "deepseek-v4-1-flash"
    text = out.getvalue()
    assert "outbound scrub: skipped gemma4-31b, its enclave did not pass attestation (" in text
    assert "older than v0.0.31, the oldest release of tinfoilsh/confidential-gemma4-31b" in text  # not cut to the width
    assert [r.model for r in agent.usage._requests if r.agent == "outbound-scrub#1"] == ["deepseek-v4-1-flash"]


def test_auto_keeps_the_chosen_model_for_the_session(tmp_path):
    agent, sessions, scrubber, fake, prompts, out = auto_agent(tmp_path, {"gemma4-31b": STALE})
    agent.run_turn("go")
    sessions.calls.clear()
    sessions.refuse = {}  # even if the cheaper one would attest now, the session keeps its choice
    agent.backend.script["go"] = [("", [search("c2", QUERY)]), ("done", [])]
    agent.run_turn("go")
    assert sessions.calls == ["deepseek-v4-1-flash"]
    assert agent.web_log[-1]["scrub"]["model"] == "deepseek-v4-1-flash"


def test_auto_moves_on_when_the_kept_model_later_fails(tmp_path):
    agent, sessions, scrubber, fake, prompts, out = auto_agent(tmp_path)
    agent.web.scrub_auto_model = "deepseek-v4-1-flash"
    sessions.refuse = {"deepseek-v4-1-flash": "attestation check 'measurements' failed"}
    agent.run_turn("go")
    assert sessions.calls == ["deepseek-v4-1-flash", "gemma4-31b"]
    assert agent.web.scrub_auto_model == "gemma4-31b"


def test_auto_refuses_the_search_when_no_model_attests(tmp_path):
    refuse = {m: f"attestation check 'latest release' failed for {m}" for m in outbound.scrub_candidates()}
    agent, sessions, scrubber, fake, prompts, out = auto_agent(tmp_path, refuse)
    agent.run_turn("go")
    assert sessions.calls == outbound.scrub_candidates()
    assert fake.sent == [] and prompts == [] and not scrubber.scrub_requests
    assert "refused before anything was sent" in tool_results(agent)[0]
    error = agent.web_log[0]["error"]
    assert "no model for the outbound scrub passed attestation (tried gemma4-31b, deepseek-v4-1-flash, " \
        "glm-5-3; why is shown above)" in error
    assert "the search was not sent" in error and agent.web.scrub_auto_model is None
    assert "no model for the outbound scrub passed attestation" in out.getvalue()


class WithdrawnSessions(AutoSessions):
    """Models in `withdrawn` run a release the provider withdrew: the pool asks the run's policy, as the real
    attestation does once every other check has passed (attestation/tinfoil.py verify_document)."""

    def __init__(self, backend, policy, withdrawn):
        super().__init__(backend)
        self.policy, self.withdrawn = policy, withdrawn

    def backend_for(self, model, on_new=None, **kw):
        from shh_code.attestation.tinfoil import Withdrawn
        from shh_code.backends.base import VerificationError
        self.calls.append(model)
        if model in self.withdrawn:
            w = Withdrawn(f"{model} (tinfoilsh/x)", "v0.0.7", "v0.0.8")
            if not self.policy.decide(w):
                raise VerificationError(f"attestation failed: {w.text}")
        return self.backend


def withdrawn_agent(tmp_path, withdrawn, answer):
    from shh_code.backends.tinfoil import WithdrawnPolicy
    agent, _, scrubber, fake, prompts, out = auto_agent(tmp_path)
    policy = WithdrawnPolicy()
    asked = []
    policy.asker = lambda text: asked.append(text) or answer
    agent.backend.withdrawn = policy
    agent.sessions = WithdrawnSessions(scrubber, policy, withdrawn)
    return agent, agent.sessions, scrubber, fake, asked, out


def test_auto_skips_a_withdrawn_candidate_silently(tmp_path):
    agent, sessions, scrubber, fake, asked, out = withdrawn_agent(tmp_path, {"gemma4-31b"}, True)
    agent.run_turn("go")
    assert sessions.calls == ["gemma4-31b", "deepseek-v4-1-flash"] and asked == []
    assert agent.web_log[0]["scrub"]["model"] == "deepseek-v4-1-flash"
    assert "skipped" not in out.getvalue() and "withdrawn" not in out.getvalue()


def test_auto_asks_only_when_every_candidate_is_withdrawn(tmp_path):
    every = set(outbound.scrub_candidates())
    agent, sessions, scrubber, fake, asked, out = withdrawn_agent(tmp_path, every, True)
    agent.run_turn("go")
    assert sessions.calls == outbound.scrub_candidates() + ["gemma4-31b"]  # a silent pass, then asking
    assert len(asked) == 1 and "The provider has withdrawn release v0.0.7 of gemma4-31b" in asked[0]
    assert agent.web_log[0]["scrub"]["model"] == "gemma4-31b" and fake.sent[0][1] == "pandas merge error"


def test_auto_refuses_when_every_candidate_is_withdrawn_and_declined(tmp_path):
    every = set(outbound.scrub_candidates())
    agent, sessions, scrubber, fake, asked, out = withdrawn_agent(tmp_path, every, False)
    agent.run_turn("go")
    assert len(asked) == len(every) and fake.sent == [] and not scrubber.scrub_requests
    assert "no model for the outbound scrub passed attestation" in agent.web_log[0]["error"]


def test_a_named_model_has_no_fallback(tmp_path):
    agent, sessions, scrubber, fake, prompts, out = auto_agent(tmp_path, {"gemma4-31b": STALE})
    agent.web.routing.outbound_model = "gemma4-31b"
    agent.run_turn("go")
    assert sessions.calls == ["gemma4-31b"] and fake.sent == [] and not scrubber.scrub_requests
    assert "the outbound scrub model gemma4-31b failed (attestation failed:" in agent.web_log[0]["error"]
    assert "skipped" not in out.getvalue()


def test_auto_uses_the_agents_own_model_without_a_second_session(tmp_path):
    agent, sessions, scrubber, fake, prompts, out = auto_agent(tmp_path)
    agent._model = "gemma4-31b"
    agent.backend.scrub_reply = "pandas merge error"
    agent.run_turn("go")
    assert sessions.calls == [] and agent.web_log[0]["scrub"]["model"] == "gemma4-31b"

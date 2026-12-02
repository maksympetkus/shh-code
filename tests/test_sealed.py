"""--sealed and --no-web: the tool lists of the main agent, sub-agents and the web reader in each mode, the Bash
refusals, --no-sandbox and the other usage errors, the refused REPL commands, no file created or changed under
HOME, SHH_HOME or the XDG directories, no network but the allowed hosts, the release floor still read and
enforced, no memory read, and "sealed" in the banner and on the status line. Offline."""
import io
import json
import os
import socket
import threading
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import pytest

from shh_code import cachesalt, cli, memory, pricing, sealed, settings
from shh_code.agent import Agent
from shh_code.attestation import dcap, nras, provenance, releasefloor, tinfoil as tfa
from shh_code.backends import tinfoil as tb
from shh_code.commands import names
from shh_code.permissions import Permissions
from shh_code.sandbox import BashSandbox
from shh_code.status import StatusLine
from shh_code.subagent import SubAgent
from shh_code.tools import SEALED_REFUSAL
from shh_code.ui import UI
from shh_code.voice import models as voice_models
from shh_code.web import tinfoil_ws
from shh_code.web.webtools import WEB_TOOL_NAMES, WebAccess, resolve_routing
from test_p11_cli_main import PoolBackend, env  # noqa: F401  (env is a fixture)
from web_fakes import FakeWeb, Model, tc, tool_results

WEB = set(WEB_TOOL_NAMES)


class Box(BashSandbox):
    """A BashSandbox whose availability is fixed (no probe)."""

    def __init__(self, ok=True, why="bubblewrap at /usr/bin/bwrap", **kw):
        super().__init__(**kw)
        self._fixed = (ok, why)

    def available(self):
        return self._fixed


def write_user_settings(data: dict) -> Path:
    p = settings.user_path()
    p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    p.write_text(json.dumps(data))
    return p


def web_for(mode: str):
    """The WebAccess the CLI builds for a mode (None for --sealed, which has none)."""
    if mode == "normal":
        return WebAccess(resolve_routing(), FakeWeb())
    if mode == "no-web":
        return WebAccess(resolve_routing(no_web=True), FakeWeb())
    if mode == "settings":
        write_user_settings({"web": False})
        return WebAccess(resolve_routing(None, None, False, settings.web_settings()[0]), FakeWeb())
    assert mode == "sealed"
    return None


def make(tmp_path, mode, script=None, *, box=None):
    model = Model(script or {})
    out = io.StringIO()
    asked: list[str] = []

    def ask(question):
        asked.append(question)
        return "y"

    box = box or Box(sealed=mode == "sealed")
    agent = Agent(model, Permissions(interactive=True, input_fn=ask, bash_sandbox=box), UI(out=out, err=out,
                  color=False), cwd=tmp_path, web=web_for(mode))
    return agent, model, asked, out


def search(cid):
    return tc("WebSearch", cid, query="tinfoil enclaves", question="what are they?")


# ------------------------------------------------------------------ tool lists in each mode

@pytest.mark.parametrize("mode,web", [("normal", True), ("no-web", False), ("settings", False), ("sealed", False)])
def test_web_tools_per_mode_for_the_main_agent_and_sub_agents(tmp_path, mode, web):
    agent, *_ = make(tmp_path, mode)
    subs = [SubAgent(agent, kind, f"{kind}#1", None, None, threading.Event()) for kind in ("explore", "general")]
    for a in (agent, *subs):
        assert (WEB <= set(a.tools)) is web and (not WEB & set(a.tools)) is not web
        schemas = json.dumps(a.tool_schemas())
        assert ("WebSearch" in schemas) is web and ("WebFetch" in schemas) is web
        system = a.history[0]["content"]
        assert ("# Web access" in system) is web and ("WebSearch" in system) is web


def test_sealed_prompt_has_no_web_section_and_matches_no_web_apart_from_bash(tmp_path):
    sealed_agent, *_ = make(tmp_path, "sealed")
    no_web, *_ = make(tmp_path, "no-web")
    system = sealed_agent.history[0]["content"].replace(str(tmp_path), "<cwd>")
    assert "web" not in system.lower()
    assert [n for n in sealed_agent.tools] == [n for n in no_web.tools]


@pytest.mark.parametrize("mode,reader_runs", [("normal", True), ("no-web", False), ("settings", False),
                                              ("sealed", False)])
def test_the_web_reader_is_tool_less_and_never_runs_without_web(tmp_path, mode, reader_runs):
    agent, model, asked, out = make(tmp_path, mode, {"go": [("", [search("c1")]), ("done", [])]})
    assert agent.run_turn("go").status == "done"
    assert bool(model.reader_requests) is reader_runs
    for _messages, tools, _kw in model.reader_requests:
        assert not tools  # the reader never gets a tool
    if not reader_runs:
        result = tool_results(agent)[0]
        assert "WebSearch is not available" in result
        assert ("sealed" in result) is (mode == "sealed")
        assert asked == []  # nothing was asked: there was nothing to ask about


def test_settings_web_false_loses_to_a_flag_but_no_web_wins_over_everything(tmp_path):
    write_user_settings({"web": False})
    user, where = settings.web_settings()
    r = resolve_routing(None, None, False, user, where)
    assert (r.search, r.fetch) == ("off", "off") and "web: false" in r.search_source
    r = resolve_routing("tinfoil", None, False, user, where)  # the command line wins for that operation
    assert (r.search, r.fetch, r.search_source) == ("tinfoil", "off", "--web-search")
    write_user_settings({"web": {"search": "local"}})
    r = resolve_routing(None, None, True, settings.web_settings()[0])
    assert (r.search, r.fetch) == ("off", "off")
    access = WebAccess(r, FakeWeb())
    with pytest.raises(ValueError, match="no web tools"):
        access.set_route("search", "tinfoil")  # /web cannot bring them back
    write_user_settings({"web": True})
    assert settings.web_settings()[0] == {}


# ------------------------------------------------------------------ Bash

def test_sealed_bash_schema_has_neither_network_nor_sandbox(tmp_path):
    normal, *_ = make(tmp_path, "normal")
    agent, *_ = make(tmp_path, "sealed")
    assert [p.name for p in normal.tools["Bash"].params] == ["command", "timeout", "network", "sandbox"]
    assert [p.name for p in agent.tools["Bash"].params] == ["command", "timeout"]
    assert "sealed" in agent.tools["Bash"].description and "network: true" not in agent.tools["Bash"].description
    sub = SubAgent(agent, "general", "general#1", None, None, threading.Event())
    assert [p.name for p in sub.tools["Bash"].params] == ["command", "timeout"]


def test_sealed_bash_refuses_network_and_unsandboxed_calls_without_asking(tmp_path):
    agent, model, asked, out = make(tmp_path, "sealed", {"go": [
        ("", [tc("Bash", "c1", command="echo hi", sandbox=False)]),
        ("", [tc("Bash", "c2", command="curl https://example.org", network=True)]),
        ("done", [])]})
    assert agent.run_turn("go").status == "done"
    assert asked == []  # refused before any question
    results = tool_results(agent)
    assert len(results) == 2 and all(SEALED_REFUSAL in r for r in results)


def test_sealed_bash_backstop_refuses_even_past_the_precheck(tmp_path):
    from shh_code.toolcalls import ToolCall

    agent, *_ = make(tmp_path, "sealed")
    call = ToolCall("Bash", {"command": "id", "network": True}, "x")
    decision, run = agent._bash_decision(call, agent.tools["Bash"], "")
    assert not decision.allowed and SEALED_REFUSAL in decision.reason and run.network is False


def test_sealed_without_an_os_sandbox_has_no_bash_at_all(tmp_path):
    box = Box(ok=False, why="bubblewrap is not installed", sealed=True)
    agent, model, asked, out = make(tmp_path, "sealed", {"go": [("", [tc("Bash", "c1", command="id")]),
                                                                 ("done", [])]}, box=box)
    sub = SubAgent(agent, "general", "general#1", None, None, threading.Event())
    assert "Bash" not in agent.tools and "Bash" not in sub.tools
    assert "Bash" not in [s["function"]["name"] for s in agent.tool_schemas()]
    assert agent.run_turn("go").status == "done"
    assert "no OS sandbox can start here" in tool_results(agent)[0] and asked == []


def test_without_bash_the_agent_tool_and_sub_agent_prompt_do_not_promise_it(tmp_path):
    from shh_code.subagent import ACCESS, ACCESS_NO_BASH
    from shh_code.tools import AGENT_TOOL

    box = Box(ok=False, why="bubblewrap is not installed", sealed=True)
    agent, *_ = make(tmp_path, "sealed", box=box)
    desc = agent.tools["Agent"].description
    assert "run Bash" not in desc and "Bash is not available in this session" in desc
    assert "Write, Edit and MultiEdit" in desc
    assert [p.name for p in agent.tools["Agent"].params] == [p.name for p in cli_agent_tool().params]
    sub = SubAgent(agent, "general", "general#1", None, None, threading.Event())
    assert ACCESS_NO_BASH in sub.history[0]["content"] and ACCESS["general"] not in sub.history[0]["content"]
    # with a sandbox the description is the usual one, byte for byte (the prompt prefix stays cacheable)
    usual, *_ = make(tmp_path, "sealed", box=Box(ok=True, sealed=True))
    assert "run Bash (the user is asked as usual)" in usual.tools["Agent"].description
    assert AGENT_TOOL.description in usual.tools["Agent"].description
    sub = SubAgent(usual, "general", "general#2", None, None, threading.Event())
    assert ACCESS["general"] in sub.history[0]["content"]


def cli_agent_tool():
    from shh_code.agent import AGENT_TOOL

    return AGENT_TOOL


def test_cli_without_a_sandbox_says_bash_is_removed(env, capsys, monkeypatch):
    from shh_code import sandbox

    monkeypatch.setattr(sandbox, "cached_available", lambda platform=None: (False, "no bwrap here"))
    backend = env.use(PoolBackend(["ok"]))
    assert env.run("--sealed", "-p", "hi") == 0
    err = capsys.readouterr().err
    assert sealed.BASH_REMOVED in err and "no bwrap here" in err
    system = backend.sent[0][0]["content"]
    assert '"Bash"' not in system and "name: Bash" not in system and "## Bash" not in system


def test_sealed_ignores_sandbox_off_and_network_default_in_settings(env, capsys):
    write_user_settings({"sandbox": {"enabled": False, "network_default": True}})
    ui = UI(out=io.StringIO(), err=io.StringIO(), color=False)
    args = cli.build_parser().parse_args(["--sealed"])
    box = cli._build_bash_sandbox(args, ui, cli.CODE)
    assert box.enabled and box.sealed and not box.network_default
    assert "--sealed ignores sandbox.enabled false and sandbox.network_default" in ui.out.getvalue() + ui.err.getvalue()


# ------------------------------------------------------------------ usage errors

@pytest.mark.parametrize("extra,needle", [
    (["--no-sandbox"], "--no-sandbox runs Bash outside the OS sandbox"),
    (["--web-search", "tinfoil"], "--sealed has no web access"),
    (["--web-fetch", "local"], "--sealed has no web access"),
    (["-c"], "cannot resume"),
    (["--session-id", "0123456789abcdef"], "--session-id"),
    (["--cache-salt-rotate"], "--cache-salt-rotate"),
])
def test_contradictions_exit_2(env, capsys, extra, needle):
    assert env.run("--sealed", *extra, "-p", "x") == cli.EXIT_USAGE
    assert needle in capsys.readouterr().err
    assert env.backends == []  # refused before any backend was made


def test_voice_mode_and_price_check_are_refused(env, capsys):
    assert env.run("voice", "--sealed") == cli.EXIT_USAGE
    assert "voice mode cannot go with --sealed" in capsys.readouterr().err

    def no_fetch():
        raise AssertionError("prices --check --sealed must not go to the network")

    ui = UI(markdown=False)
    assert cli.prices_main(["--check", "--sealed"], ui, fetch=no_fetch) == cli.EXIT_USAGE
    assert "api.tinfoil.sh" in capsys.readouterr().err
    assert cli.prices_main(["--sealed"], ui, fetch=no_fetch) == cli.EXIT_OK  # the pinned table is local


# ------------------------------------------------------------------ REPL commands

def test_every_command_is_classified():
    assert set(names()) | {"#", "!"} == set(sealed.REFUSED_COMMANDS) | set(sealed.ALLOWED_COMMANDS)
    assert not set(sealed.REFUSED_COMMANDS) & set(sealed.ALLOWED_COMMANDS)


def test_refused_commands_say_why_and_allowed_ones_work(env, capsys, tmp_path):
    env.use(PoolBackend(["ok"]))
    extra = tmp_path / "extra"
    extra.mkdir()
    lines = ["/memory", "/memory add --user remember me", "# a note", "/voice on", "/web", "/web search tinfoil",
             f"/add-dir {extra}", "/model m-two", "/effort high", "! touch ran.txt", "/exit"]
    assert env.run("--sealed", lines=lines) == 0
    cap = capsys.readouterr()
    text = cap.out + cap.err
    assert text.count("is not available with --sealed") == 7 and not (env.project / "ran.txt").exists()
    for word in ("/memory", "#", "/voice", "/web", "!"):
        assert f"{word} is not available with --sealed" in text
    assert f"Added {extra.resolve()}" in text and "Switched to m-two." in text and "Effort set to high." in text


def test_banner_and_status_line_say_sealed(env, capsys, monkeypatch):
    segments = {}
    real = StatusLine.set_segment

    def record(self, name, fn, *, first=False):
        if fn is not None:
            segments[name] = (fn, first)
        real(self, name, fn, first=first)

    monkeypatch.setattr(StatusLine, "set_segment", record)
    env.use(PoolBackend(["ok"]))
    assert env.run("--sealed", "-p", "hi") == 0
    err = capsys.readouterr().err
    assert sealed.BANNER in err and "incognito: nothing from this conversation is saved" in err
    fn, first = segments["sealed"]
    assert fn() == ("sealed", "green") and first
    segments.clear()
    env.use(PoolBackend(["ok"]))
    assert env.run("--incognito", "-p", "hi") == 0
    assert "sealed" not in segments and sealed.BANNER not in capsys.readouterr().err


# ------------------------------------------------------------------ memory, disk and network

def test_sealed_reads_no_memory(env, capsys, monkeypatch):
    opened = []
    monkeypatch.setattr(memory, "MemoryStore", lambda *a, **k: opened.append(a) or pytest.fail("memory read"))
    backend = env.use(PoolBackend(["ok"]))
    assert env.run("--sealed", "-p", "hi") == 0
    assert opened == [] and "memory: off (--sealed" in capsys.readouterr().err
    system = backend.sent[0][0]["content"]
    assert "MemoryRead" not in system


def manifest(root: Path) -> dict:
    """Every file and directory under root with its size, mode and modification time."""
    out = {}
    for dirpath, dirnames, filenames in os.walk(root):
        for n in dirnames + filenames:
            p = Path(dirpath) / n
            st = p.lstat()
            out[str(p.relative_to(root))] = (st.st_mode, st.st_size, st.st_mtime_ns)
    return out


def test_sealed_run_creates_and_changes_nothing(env, capsys, tmp_path, monkeypatch):
    home = Path(os.environ["HOME"])
    shh = home / "shh-home"
    monkeypatch.setenv("SHH_HOME", str(shh))
    xdg_root = Path(os.environ["XDG_CACHE_HOME"]).parent  # data, config and cache of this test
    write_user_settings({"model": "m-one"})
    (shh / "state").mkdir(mode=0o700)
    (shh / "state" / releasefloor.FILE_NAME).write_text(json.dumps({"version": 1, "floors": {"o/r": "v1.0.0"}}))
    (shh / "memory").mkdir(mode=0o700)
    (shh / "memory" / "placeholder").write_text("x")
    for d in (Path(os.environ["XDG_CACHE_HOME"]), Path(os.environ["XDG_DATA_HOME"])):
        d.mkdir(parents=True, exist_ok=True)
    before_home, before_xdg, before_proj = manifest(home), manifest(xdg_root), manifest(env.project)
    env.use(PoolBackend(["first " * 30, "SUMMARY", "after"]))
    lines = ["hello", "/model m-two", "/effort high", "/compact", "/memory", "/clear", "and on", "/exit"]
    assert env.run("--sealed", lines=lines) == 0
    assert manifest(home) == before_home
    assert manifest(xdg_root) == before_xdg
    assert manifest(env.project) == before_proj
    assert "Not saved as your default" in capsys.readouterr().out


def test_sealed_backend_writes_no_cache_salt(monkeypatch):
    got = {}

    class Fake:
        def __init__(self, key, **kw):
            got.update(kw)

    monkeypatch.setenv("TINFOIL_API_KEY", "tf-FAKEKEY-sealed-0123456789abcdef")
    monkeypatch.setattr(tb, "TinfoilBackend", Fake)
    cli._make_tinfoil(cli.build_parser().parse_args(["--sealed"]))
    assert got["incognito"] is True and got["sealed"] is True and len(got["cache_salt"]) == 64
    assert not cachesalt.secret_path().exists()


def test_existing_release_floor_is_read_and_enforced_but_never_written(tmp_path, monkeypatch):
    shh = tmp_path / "shh"
    monkeypatch.setenv("SHH_HOME", str(shh))
    path = releasefloor.default_path()
    path.parent.mkdir(parents=True, mode=0o700)
    path.write_text(json.dumps({"version": 1, "floors": {"tinfoilsh/x": "v0.2.0"},
                                "first_seen": {"tinfoilsh/x": {"v0.2.0": 1000.0}}}))
    raw = path.read_bytes()
    backend = tb.TinfoilBackend("tf-test-key-not-real-000", sealed=True,
                                http=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))))
    try:
        assert backend.sealed and backend.incognito and backend.clone().sealed
        with pytest.raises(releasefloor.RollbackError, match="refusing the rollback"):
            releasefloor.check("tinfoilsh/x", "v0.1.9")
        releasefloor.record("tinfoilsh/x", "v0.3.0")
        assert releasefloor.floor("tinfoilsh/x") == "v0.3.0"  # held in memory for the run
        with pytest.raises(releasefloor.RollbackError):
            releasefloor.check("tinfoilsh/x", "v0.2.5")
    finally:
        backend.close()
    assert path.read_bytes() == raw and sorted(p.name for p in path.parent.iterdir()) == [path.name]


def test_sealed_run_reaches_no_host_at_all(env, capsys, monkeypatch):
    """With a stand-in backend the inference and attestation are offline, so a sealed run (web, voice and memory
    commands included) must not open a single connection or HTTP request of its own."""
    attempts: list[str] = []

    def tripwire(*a, **k):
        attempts.append(repr(a[1:2] or a[:1]))
        raise OSError("network blocked in this test")

    for name in ("connect", "connect_ex", "sendto"):
        monkeypatch.setattr(socket.socket, name, tripwire)
    monkeypatch.setattr(socket, "create_connection", tripwire)
    monkeypatch.setattr(socket, "getaddrinfo", tripwire)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda self, request: tripwire(None, request.url.host))
    made = []
    monkeypatch.setattr("shh_code.web.webtools.WebBackends.__init__",
                        lambda self, **kw: made.append(kw) or pytest.fail("WebBackends made"))
    env.use(PoolBackend(["ok", "ok"]))
    lines = ["hello", "/web", "/web search tinfoil", "/voice on", "/memory", "/attest", "/exit"]
    assert env.run("--sealed", lines=lines) == 0
    assert attempts == [] and made == []


def host(url: str) -> str:
    return urlsplit(url).hostname or ""


def test_every_outbound_host_is_classified():
    from sigstore._internal import tuf as sigstore_tuf

    needed = {host(nras.NRAS_URL), host(nras.JWKS_URL), host(dcap.PCS), host(dcap.ROOT_CA_CRL_URL), host(tfa.KDS),
              host(provenance.GITHUB_API), host(provenance.GITHUB_PROXY), *tb.ROUTERS,
              host(sigstore_tuf.DEFAULT_TUF_URL)}
    assert needed == set(sealed.ALLOWED_HOSTS) - {"*.tinfoil.containers.tinfoil.dev"}
    for hosts in tb.KNOWN_HOSTS.values():
        assert all(h.endswith(".tinfoil.containers.tinfoil.dev") for h in hosts)
    skipped = " ".join(sealed.SKIPPED_HOSTS)
    for h in (tinfoil_ws.DEFAULT_HOST, host(pricing.PRICES_URL), host(voice_models.HF), "api.search.brave.com"):
        assert h in skipped


@pytest.mark.parametrize("which", ["model", "websearch"])
def test_plain_incognito_reads_and_enforces_the_floor_but_never_writes_it(tmp_path, monkeypatch, which):
    """--incognito, like --sealed, reads the floors earlier runs recorded (reading writes nothing), so it is not
    weaker against a rollback than a normal run; what it verifies stays in memory."""
    from shh_code.web import tinfoil_ws

    monkeypatch.setenv("SHH_HOME", str(tmp_path / "shh"))
    path = releasefloor.default_path()
    path.parent.mkdir(parents=True, mode=0o700)
    path.write_text(json.dumps({"version": 1, "floors": {"tinfoilsh/x": "v0.2.0"}, "first_seen": {}}))
    raw = path.read_bytes()
    if which == "model":
        backend = tb.TinfoilBackend("tf-test-key-not-real-000", incognito=True,
                                    http=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))))
        assert backend.incognito and not backend.sealed
    else:
        backend = tinfoil_ws.WebsearchEnclave("tf-test-key-not-real-000", incognito=True)
    try:
        with pytest.raises(releasefloor.RollbackError, match="refusing the rollback"):
            releasefloor.check("tinfoilsh/x", "v0.1.9")
        releasefloor.record("tinfoilsh/x", "v0.3.0")
        assert releasefloor.floor("tinfoilsh/x") == "v0.3.0"
    finally:
        backend.close()
    assert path.read_bytes() == raw and sorted(p.name for p in path.parent.iterdir()) == [path.name]

"""The system prompt and tool schemas must be byte-identical across turns and for every agent of one kind,
so the enclave's prefix cache can reuse them; time-varying facts go in the first user message."""
import datetime as dt
import threading

import pytest

from shh_code.agent import Agent
from shh_code.backends.base import Backend, ModelInfo
from shh_code.permissions import Permissions
from shh_code.prompt import build_system_prompt, first_turn_context
from shh_code.subagent import SubAgent


class Quiet(Backend):
    name = "quiet"

    def __init__(self, native):
        super().__init__()
        self.native_tools = native

    def list_models(self):
        return [ModelInfo("m-one", "test")]

    def attest(self, model):
        raise NotImplementedError

    def chat_stream(self, messages, **kw):
        raise NotImplementedError

    def last_verification(self):
        return None


def agent_prefix(agent):
    return agent.history[0]["content"], agent.tool_schemas()


@pytest.mark.parametrize("native", [True, False])
def test_system_prompt_and_tools_are_byte_stable(tmp_path, monkeypatch, native):
    import shh_code.prompt as prompt

    a = Agent(Quiet(native), Permissions(interactive=False), cwd=tmp_path)

    class Later(dt.date):
        @classmethod
        def today(cls):
            return dt.date(2031, 12, 31)

    monkeypatch.setattr(prompt._dt, "date", Later)
    b = Agent(Quiet(native), Permissions(interactive=False), cwd=tmp_path)
    assert agent_prefix(a) == agent_prefix(b)
    system = a.history[0]["content"]
    # no date in it ("DateTime" is a tool name, so look for the date itself)
    assert "date:" not in system.lower() and "2031" not in system and dt.date.today().isoformat() not in system

    a.reset()
    assert agent_prefix(a) == agent_prefix(b)  # /clear keeps the prefix too


def test_date_goes_in_the_first_user_message_only(tmp_path):
    a = Agent(Quiet(True), Permissions(interactive=False), cwd=tmp_path)
    a.today = dt.date(2026, 10, 7)
    a._add_user("hello")
    assert a.history[1] == {"role": "user", "content": "<context>Today's date: 2026-10-07</context>\n\nhello"}
    a.history.append({"role": "assistant", "content": "hi"})
    a._add_user("again")
    assert a.history[-1] == {"role": "user", "content": "again"}
    assert first_turn_context(dt.date(2026, 1, 2)) == "<context>Today's date: 2026-01-02</context>\n\n"


@pytest.mark.parametrize("kind", ["explore", "general"])
def test_sub_agents_of_one_kind_share_their_prefix(tmp_path, kind):
    parent = Agent(Quiet(True), Permissions(interactive=False), cwd=tmp_path)
    subs = [SubAgent(parent, kind, f"{kind}#{i}", None, None, threading.Event()) for i in (1, 2)]
    assert agent_prefix(subs[0]) == agent_prefix(subs[1])
    assert f"{kind}#" not in subs[0].history[0]["content"]


def test_system_prompt_is_deterministic(tmp_path):
    assert build_system_prompt(tmp_path, native=True) == build_system_prompt(tmp_path, native=True)


def _bash_tool(tmp_path, **sandbox):
    from shh_code.sandbox import BashSandbox

    perms = Permissions(interactive=False)
    perms.bash_sandbox = BashSandbox(**sandbox)
    a = Agent(Quiet(True), perms, cwd=tmp_path)
    b = Agent(Quiet(True), perms, cwd=tmp_path)
    assert agent_prefix(a) == agent_prefix(b)  # fixed for the session, so the prefix cache still hits
    sub = SubAgent(a, "general", "general#1", None, None, threading.Event())
    assert sub.tools["Bash"].description == a.tools["Bash"].description
    assert sub.tools["Bash"].params == a.tools["Bash"].params
    return a.tools["Bash"]


def _bash_desc(tmp_path, **sandbox):
    return _bash_tool(tmp_path, **sandbox).description


def _param(tool, name):
    return next(p.description for p in tool.params if p.name == name)


def test_bash_description_says_when_there_is_no_sandbox(tmp_path):
    for sandbox in ({"enabled": False, "disabled_by": "--no-sandbox"}, {"platform": "plan9"}):
        tool = _bash_tool(tmp_path, **sandbox)
        assert "no OS sandbox" in tool.description and "full permissions" in tool.description
        assert "Commands run in an OS sandbox" not in tool.description
        assert ".git directories are read-only" not in tool.description
        assert "holds stdout makes the call wait until the timeout" in tool.description
        assert _param(tool, "network").startswith("ignored") and _param(tool, "sandbox").startswith("ignored")
    off = _bash_tool(tmp_path, enabled=False, disabled_by="--no-sandbox")
    gone = _bash_tool(tmp_path, platform="plan9")
    assert "asked before every command" in gone.description and "asked before" not in off.description
    assert "asked each time" in _param(gone, "sandbox") and "asked" not in _param(off, "sandbox")


def test_bash_description_in_the_sandbox(tmp_path, monkeypatch):
    from shh_code.sandbox import BashSandbox
    from shh_code.tools import TOOLS, bash_description

    monkeypatch.setattr(BashSandbox, "available", lambda self: (True, ""))  # the variants, wherever this runs
    tool = _bash_tool(tmp_path)
    assert tool is TOOLS["Bash"] and tool.description == bash_description()
    desc = tool.description
    assert "Commands run in an OS sandbox" in desc
    assert "Every call says network: true or false; true needs the user's approval." in desc
    assert "session cache" in desc and "TMPDIR: private to the command, deleted afterwards" in desc
    assert "Linux kills them when the command ends" in desc and "outlive" not in desc
    assert "holds stdout makes the call wait until the timeout" in desc
    assert "the rest, HOME included, is read-only, and sensitive files" in desc
    assert "startup warning" not in desc and "project directory is" not in desc  # nothing the model cannot see
    assert "do not retry them, in or out of the sandbox; give the user the command instead." in desc
    assert "Read, not cat" not in desc and "show the user what changed" in desc
    assert "Existing .git directories are read-only" in desc
    assert "needs the user's approval" in _param(tool, "network")
    net = _bash_tool(tmp_path, network_default=True)
    assert ("Every call says network: true or false; true only for commands that need it (this session does not "
            "ask).") in net.description
    assert "granted without asking" not in net.description and "needs the user's approval" not in net.description
    assert "network is on" not in net.description and "Existing .git directories are read-only" in net.description
    assert "this session does not ask" in _param(net, "network") and "approve" not in _param(net, "network")
    assert _param(net, "sandbox") == _param(tool, "sandbox")


def test_finish_line_is_for_the_main_agent_only(tmp_path):
    from shh_code.prompt import build_system_prompt
    from shh_code.subagent import ROLE

    finish = "When you finish, reply in a few sentences"
    assert finish in build_system_prompt(tmp_path) and finish not in build_system_prompt(tmp_path, main=False)
    assert finish not in ROLE and "final report" in ROLE
    from test_p11_compact_fakes import make

    main, _, _ = make(tmp_path, lambda m, kw, be: ("ok", []))
    sub, _, _ = make(tmp_path, lambda m, kw, be: ("ok", []), depth=1)
    assert finish in main.system_prompt() and finish not in sub.system_prompt()


def test_prompt_lines_in_our_own_words(tmp_path):
    from shh_code.prompt import build_system_prompt
    from shh_code.tools import TOOLS

    text = build_system_prompt(tmp_path)
    assert "compatibility shims" not in text and "two to four" not in TOOLS["Edit"].description
    assert "force-push" not in text and "uncommitted work are theirs" in text


def test_bash_description_states_whether_a_project_at_home_is_writable(tmp_path, monkeypatch):
    from shh_code.sandbox import BashSandbox
    from shh_code.tools import TOOLS

    monkeypatch.setattr(BashSandbox, "available", lambda self: (True, ""))
    ro = _bash_tool(tmp_path, broad_root=("~", False)).description
    assert "The project directory is ~, so commands get it read-only as well." in ro
    rw = _bash_tool(tmp_path, broad_root=("~", True), network_default=True).description
    assert "~ is one of this session's writable directories, so commands may write anywhere under it" in rw
    assert "read-only as well" not in rw and "this session does not ask" in rw
    off = _bash_tool(tmp_path, broad_root=("/", True), enabled=False).description
    assert "writable directories" not in off  # no sandbox: the description already says everything is reachable
    assert _bash_tool(tmp_path).description == TOOLS["Bash"].description


def test_broad_root_fact_comes_from_the_scope(tmp_path, monkeypatch):
    from shh_code import cli
    from shh_code.scope import Scope

    monkeypatch.setenv("HOME", str(tmp_path))
    project = tmp_path / "proj"
    project.mkdir()
    assert cli._broad_root_fact(Scope([project])) is None
    home = Scope([tmp_path])
    home.set_bash_readonly(tmp_path)
    assert cli._broad_root_fact(home) == ("~", False)
    added = Scope([project])
    added.add_root(tmp_path)  # --add-dir ~
    assert cli._broad_root_fact(added) == ("~", True)


def test_bash_schema_names_python3_and_keeps_git_writes_in_the_sandbox(tmp_path, monkeypatch):
    """Phase 26: every eval run lost a call on `python: command not found`, and T5 (commit) asked for
    sandbox:false. The Bash tool says to use python3 or the project's interpreter, and its sandbox parameter
    says git writes never justify leaving the sandbox."""
    from shh_code.sandbox import BashSandbox
    from shh_code.tools import TOOLS

    monkeypatch.setattr(BashSandbox, "available", lambda self: (True, ""))
    tool = TOOLS["Bash"]
    assert ("Call the project's interpreter (e.g. .venv/bin/python) or python3: bare python is often missing."
            in tool.description)
    assert ("never for git writes (commit, push, tag etc.): give the user the git command instead. Default true"
            in _param(tool, "sandbox"))
    assert "Only when the sandbox blocks something the task really needs" in _param(tool, "sandbox")
    assert "asking the user every time" in _param(tool, "sandbox")
    for sandbox in ({}, {"network_default": True}, {"enabled": False, "disabled_by": "--no-sandbox"},
                    {"platform": "plan9"}):
        assert "bare python is often missing" in _bash_tool(tmp_path, **sandbox).description
    assert "git writes" in _param(_bash_tool(tmp_path, network_default=True), "sandbox")

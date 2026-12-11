"""Bash through the OS sandbox, wired into the agents: the network and unsandboxed questions, what --yes,
--allow-bash and "always" may and may not answer, sub-agents, a sandbox that cannot start, --no-sandbox,
and live end-to-end runs through the Bash tool (skipped with bubblewrap's own reason when it cannot start)."""
import io
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from prompt_echo import echoed
from shh_code import cli, sandbox, scope
from shh_code.agent import Agent
from shh_code.permissions import Permissions
from shh_code.safetools import SAFE_TOOLS
from shh_code.sandbox import BashSandbox
from shh_code.tools import PROTECTED_CHANGE_WARNING, BashRun, run_tool
from shh_code.ui import UI
from test_subagents import Script, tc

LIVE_OK, LIVE_WHY = sandbox.available() if sys.platform.startswith("linux") else (False, "Linux only")
live = pytest.mark.skipif(not LIVE_OK, reason=f"bubblewrap unusable here: {LIVE_WHY}")
MISSING = "bubblewrap (bwrap) is not installed; install it with: sudo apt install bubblewrap"


class Box(BashSandbox):
    """A BashSandbox whose availability is fixed (no probe)."""

    def __init__(self, ok=True, why="bubblewrap at /usr/bin/bwrap", **kw):
        super().__init__(**kw)
        self._fixed = (ok, why)

    def available(self):
        return self._fixed


def make(cwd, script, *, answers="y", box=None, interactive=True, **perm):
    backend = Script(script)
    prompts = []
    seq = list(answers) if isinstance(answers, (list, tuple)) else None

    def ask(question):
        prompts.append(question)
        return seq.pop(0) if seq is not None else answers

    out = io.StringIO()
    ui = UI(out=out, err=out, color=False)
    permissions = echoed(Permissions(interactive=interactive, input_fn=ask, bash_sandbox=box or Box(), **perm))
    agent = Agent(backend, permissions, ui, cwd=cwd)
    return agent, backend, out, prompts


def results(backend, key):
    """The tool results sent back in the last request of conversation `key`."""
    msgs = [r for r in backend.requests if r[0] == key][-1][1]
    return [m["content"] for m in msgs if m["role"] == "tool"]


def history_results(agent):
    """The tool results in the agent's history (a denial without a terminal ends the turn there)."""
    return [m["content"] for m in agent.history if m.get("role") == "tool" or
            (m.get("role") == "user" and "<tool_result" in str(m.get("content")))]


def bash(cid, command, **kw):
    """A Bash call as the model sends it, with its network decision (false unless given)."""
    kw.setdefault("network", False)
    return tc("Bash", cid, command=command, **kw)


@pytest.fixture
def proj():
    """A project directory outside /tmp: the sandbox's /tmp is private, so a tree under the host's /tmp would
    hide the difference between "written" and "written into the sandbox's own /tmp"."""
    if not os.access("/var/tmp", os.W_OK):
        pytest.skip("/var/tmp is not writable")
    d = Path(tempfile.mkdtemp(prefix="shh-sbx-bash-", dir="/var/tmp"))
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ---------------------------------------------------------------------------------------------------------
# the questions


@live
def test_sandboxed_by_default_one_question(proj):
    agent, b, _, prompts = make(proj, {"go": [("", [bash("b1", "echo hi > made.txt; echo ok")]), ("done", [])]})
    assert agent.run_turn("go").status == "done"
    assert len(prompts) == 1 and "  $ echo hi > made.txt; echo ok\n" in prompts[0]
    assert "[a]lways for Bash" in prompts[0]
    [res] = results(b, "go")
    assert res.startswith("exit code: 0 · sandboxed · no network")
    assert (proj / "made.txt").read_text() == "hi\n"


@live
def test_network_asks_separately_and_always_is_for_the_session(proj):
    script = {"go": [("", [bash("b1", "cat /proc/net/dev | wc -l", network=True)]),
                     ("", [bash("b2", "true", network=True)]), ("done", [])]}
    agent, b, _, prompts = make(proj, script, answers=["y", "a", "y"])
    assert agent.run_turn("go").status == "done"
    assert len(prompts) == 3  # Bash, network (always), Bash; no second network question
    assert "network access" in prompts[1] and "[a]lways for Bash with network this session" in prompts[1]
    assert "$ cat /proc/net/dev | wc -l" in prompts[1]
    assert "abstract sockets" in prompts[1] and "outside the sandbox" in prompts[1]
    assert "network access" not in prompts[2]
    assert all(r.startswith("exit code: 0 · sandboxed · network on") for r in results(b, "go"))


def test_network_no_denies_and_nothing_runs(proj):
    script = {"go": [("", [bash("b1", "touch ran", network=True)]), ("done", [])]}
    agent, b, _, prompts = make(proj, script, answers=["y", "n"])
    res = agent.run_turn("go")
    assert res.status != "done" or "denied" in results(b, "go")[0].lower()
    assert not (proj / "ran").exists()
    assert len(prompts) == 2


def test_allow_bash_does_not_cover_network_without_a_terminal(proj):
    script = {"go": [("", [bash("b1", "touch ran", network=True)]), ("done", [])]}
    agent, b, _, prompts = make(proj, script, interactive=False, allow_bash=True, auto_yes=True)
    agent.run_turn("go")
    assert prompts == [] and not (proj / "ran").exists()
    assert "network access needs the user's answer at a terminal" in " ".join(history_results(agent))


@live
def test_network_default_needs_no_question(proj):
    script = {"go": [("", [bash("b1", "true", network=True)]), ("done", [])]}
    agent, b, _, prompts = make(proj, script, box=Box(network_default=True))
    assert agent.run_turn("go").status == "done"
    assert len(prompts) == 1
    assert results(b, "go")[0].startswith("exit code: 0 · sandboxed · network on")


def test_unsandboxed_asks_explicitly_once_per_call(proj):
    script = {"go": [("", [bash("b1", "echo out > outside.txt", sandbox=False)]), ("done", [])]}
    agent, b, out, prompts = make(proj, script, answers="y")
    assert agent.run_turn("go").status == "done"
    assert len(prompts) == 1
    q = prompts[0]
    assert "$ echo out > outside.txt" in q and "OUTSIDE the sandbox, with your full permissions" in q
    assert q.rstrip().endswith("Run it unsandboxed? [y]es / [n]o, another way / [s]top:") and "[a]lways" not in q
    assert results(b, "go")[0].startswith("exit code: 0 · UNSANDBOXED: approved by the user")
    assert "running UNSANDBOXED" in out.getvalue()
    assert (proj / "outside.txt").exists()


def test_unsandboxed_always_is_not_an_answer_and_no_denies(proj):
    script = {"go": [("", [bash("b1", "touch ran", sandbox=False)]), ("done", [])]}
    agent, b, _, prompts = make(proj, script, answers=["a", "always", "n"])
    agent.run_turn("go")
    assert len(prompts) == 3 and not (proj / "ran").exists()


@pytest.mark.parametrize("perm", [dict(auto_yes=True), dict(allow_bash=True), dict(auto_yes=True, allow_bash=True)])
def test_yes_and_allow_bash_never_cover_unsandboxed(proj, perm):
    script = {"go": [("", [bash("b1", "touch ran", sandbox=False)]), ("done", [])]}
    agent, b, _, prompts = make(proj, script, interactive=False, **perm)
    agent.run_turn("go")
    assert prompts == [] and not (proj / "ran").exists()
    assert agent._denial[0] == "Bash"


def test_always_for_bash_does_not_cover_unsandboxed(proj):
    script = {"go": [("", [bash("b1", "touch ran", sandbox=False)]), ("done", [])]}
    agent, b, _, prompts = make(proj, script, answers="n")
    agent.permissions.always.update({"Bash", "Bash with network", "Bash outside the sandbox"})
    agent.run_turn("go")
    assert len(prompts) == 1 and "OUTSIDE the sandbox" in prompts[0]
    assert not (proj / "ran").exists()


def test_bad_flag_is_refused_before_any_question(proj):
    script = {"go": [("", [bash("b1", "true", sandbox="nope")]), ("done", [])]}
    agent, b, _, prompts = make(proj, script)
    agent.run_turn("go")
    assert prompts == []
    assert "'sandbox' must be of type bool" in results(b, "go")[0]


def test_each_call_of_a_batch_is_asked(proj):
    script = {"go": [("", [bash("b1", "touch one", sandbox=False), bash("b2", "touch two", sandbox=False)]),
                     ("done", [])]}
    agent, b, _, prompts = make(proj, script, answers=["y", "y"])
    assert agent.run_turn("go").status == "done"
    assert len(prompts) == 2 and "touch one" in prompts[0] and "touch two" in prompts[1]
    assert (proj / "one").exists() and (proj / "two").exists()


def test_sub_agents_ask_on_the_main_thread_each_call(proj):
    script = {
        "go": [("", [tc("Agent", "a1", description="one", prompt="first job", subagent_type="general"),
                     tc("Agent", "a2", description="two", prompt="second job", subagent_type="general")]),
               ("done", [])],
        "first job": [("", [bash("s1", "touch first", sandbox=False)]), ("ok", [])],
        "second job": [("", [bash("s2", "touch second", sandbox=False)]), ("ok", [])],
    }
    agent, b, _, prompts = make(proj, script, answers="y")
    assert agent.run_turn("go").status == "done"
    assert len(prompts) == 2
    assert all("OUTSIDE the sandbox" in p and "[general" in p for p in prompts)
    assert (proj / "first").exists() and (proj / "second").exists()


def test_sub_agent_shares_the_session_sandbox(proj):
    box = Box()
    agent, _, _, _ = make(proj, {}, box=box)
    from shh_code.subagent import LabelledPermissions

    labelled = LabelledPermissions(agent.permissions, "general#1", agent.ui, None)
    assert labelled.bash_sandbox is box and labelled.scope is agent.scope


# ---------------------------------------------------------------------------------------------------------
# a sandbox that cannot start, and --no-sandbox


def test_missing_bwrap_offers_the_unsandboxed_question_with_the_hint(proj):
    script = {"go": [("", [bash("b1", "echo x")]), ("done", [])]}
    agent, b, out, prompts = make(proj, script, box=Box(False, MISSING), answers="n")
    agent.run_turn("go")
    assert len(prompts) == 1
    assert "The OS sandbox is not available: " + MISSING in prompts[0]
    assert "OUTSIDE the sandbox" in prompts[0]
    assert "sudo apt install bubblewrap" in out.getvalue()


def test_missing_bwrap_without_terminal_is_denied_with_the_hint(proj):
    script = {"go": [("", [bash("b1", "touch ran")]), ("done", [])]}
    agent, b, _, prompts = make(proj, script, box=Box(False, MISSING), interactive=False, allow_bash=True)
    agent.run_turn("go")
    assert prompts == [] and not (proj / "ran").exists()
    assert "sudo apt install bubblewrap" in " ".join(history_results(agent))


def test_missing_bwrap_yes_runs_unsandboxed_and_says_so(proj):
    script = {"go": [("", [bash("b1", "touch ran")]), ("done", [])]}
    agent, b, _, _ = make(proj, script, box=Box(False, MISSING), answers="y")
    assert agent.run_turn("go").status == "done"
    assert results(b, "go")[0].startswith("exit code: 0 · UNSANDBOXED: approved by the user; the sandbox is not")
    assert (proj / "ran").exists()


def test_bash_tool_alone_refuses_when_the_sandbox_cannot_start(proj):
    access = scope.Access(scope.Scope([proj]), bash=BashRun(session=Box(False, MISSING)))
    ok, text = run_tool("Bash", {"command": "touch ran"}, proj, access=access)
    assert not ok and MISSING in text and not (proj / "ran").exists()


def test_no_sandbox_flag_warns_on_stderr_and_runs_unsandboxed(proj, monkeypatch):
    err = io.StringIO()
    ui = UI(out=io.StringIO(), err=err, color=False)
    monkeypatch.chdir(proj)
    box = cli._build_bash_sandbox(SimpleNamespace(no_sandbox=True), ui, "code")
    assert not box.enabled and box.disabled_by == "--no-sandbox"
    assert "warning: the OS sandbox is off (--no-sandbox)" in err.getvalue()
    script = {"go": [("", [bash("b1", "echo hi", sandbox=False, network=True)]), ("done", [])]}
    agent, b, _, prompts = make(proj, script, box=box)
    assert agent.run_turn("go").status == "done"
    assert len(prompts) == 1 and "OUTSIDE" not in prompts[0]  # the user chose this at start: the usual question
    assert results(b, "go")[0].startswith("exit code: 0 · UNSANDBOXED: --no-sandbox")


def test_settings_can_turn_the_sandbox_off_and_on(proj, monkeypatch):
    from shh_code import settings

    monkeypatch.chdir(proj)
    err = io.StringIO()
    ui = UI(out=io.StringIO(), err=err, color=False)
    monkeypatch.setattr(settings, "sandbox_settings", lambda root: settings.Sandbox(enabled=False))
    box = cli._build_bash_sandbox(SimpleNamespace(no_sandbox=False), ui, "code")
    assert not box.enabled and "settings.json" in box.disabled_by and "sandbox is off" in err.getvalue()
    monkeypatch.setattr(settings, "sandbox_settings", lambda root: settings.Sandbox(network_default=True))
    box = cli._build_bash_sandbox(SimpleNamespace(no_sandbox=False), ui, "chat")
    assert box.enabled and box.network_default


def test_unavailable_sandbox_warns_at_start(proj, monkeypatch):
    monkeypatch.chdir(proj)
    monkeypatch.setattr(sandbox, "cached_available", lambda platform=None: (False, MISSING))
    err = io.StringIO()
    box = cli._build_bash_sandbox(SimpleNamespace(no_sandbox=False), UI(out=io.StringIO(), err=err, color=False),
                                  "code")
    assert box.enabled and "every Bash command will ask to run unsandboxed" in err.getvalue()
    assert MISSING in err.getvalue()


def test_no_sandbox_flag_parses():
    assert cli.build_parser().parse_args(["--no-sandbox"]).no_sandbox is True
    assert cli.build_parser().parse_args([]).no_sandbox is False


# ---------------------------------------------------------------------------------------------------------
# live, end to end through the Bash tool


def run_live(proj, command, *, home=None, network=False, extra_roots=()):
    sc = scope.Scope([proj, *extra_roots], home=home)
    access = scope.Access(sc, bash=BashRun(network=network, session=BashSandbox()))
    return run_tool("Bash", {"command": command}, proj, access=access)


@live
def test_live_writes_refused_paths_keys_and_caches(proj, monkeypatch):
    home = proj / "home"
    (home / ".ssh").mkdir(parents=True)
    (home / ".ssh" / "id_ed25519").write_text("PRIVATE")
    work = proj / "work"
    (work / "sub").mkdir(parents=True)
    (work / "OTHER_API_KEY").write_text("sk-root")
    (work / "sub" / "THIRD_API_KEY").write_text("sk-sub")
    monkeypatch.setenv("BASH_ENV", str(work / "evil.sh"))
    (work / "evil.sh").write_text("echo EVIL-SOURCED\n")
    ok, text = run_live(work, f"""
        echo w > here.txt && echo here=ok
        touch {proj}/outside.txt 2>/dev/null && echo outside=ok || echo outside=fail
        echo "ssh=[$(cat {home}/.ssh/id_ed25519 2>/dev/null)]"
        echo "keys=[$(cat * sub/* 2>/dev/null | grep sk- )]"
        echo cache=$XDG_CACHE_HOME; mkdir -p "$XDG_CACHE_HOME/pip" && echo cachewrite=ok
        R=/pr; echo "fds=$(ls ${{R}}oc/self/fd | tr '\\n' ' ')"
        """, home=home)
    assert ok, text
    assert text.startswith("exit code: 0 · sandboxed · no network")
    assert "here=ok" in text and "outside=fail" in text and "ssh=[]" in text and "keys=[]" in text
    assert "cachewrite=ok" in text and "EVIL-SOURCED" not in text
    assert "fds=0 1 2 3 " in text  # nothing of shh-code's leaks in (3 is ls's own directory)
    assert (work / "here.txt").exists() and not (proj / "outside.txt").exists()


@live
def test_live_the_whole_git_directory_stays_read_only(proj):
    subprocess.run(["git", "init", "-q", str(proj)], check=True)
    (proj / "inner").mkdir()
    subprocess.run(["git", "init", "-q", str(proj / "inner")], check=True)
    ok, text = run_live(proj, """
        try() { name=$1; shift; "$@" 2>/dev/null && echo $name=ok || echo $name=fail; }
        try config git config shh.test 1
        try hook sh -c 'echo "echo pwned" > .git/hooks/post-checkout'
        try commondir sh -c 'echo /elsewhere > .git/commondir'
        try modules mkdir -p .git/modules/x/hooks
        try inner sh -c 'echo x > inner/.git/hooks/pre-commit'
        try rename mv .git .git-old
        try remove rm -rf .git
        git status --short >/dev/null 2>&1 && echo status=ok
        """)
    for name in ("config", "hook", "commondir", "modules", "inner", "rename", "remove"):
        assert f"{name}=fail" in text, (name, text)
    assert "status=ok" in text and PROTECTED_CHANGE_WARNING not in text
    assert "shh" not in (proj / ".git" / "config").read_text()
    assert not (proj / ".git" / "hooks" / "post-checkout").exists() and not (proj / ".git" / "commondir").exists()


@live
def test_live_a_new_or_replaced_git_directory_is_reported(proj):
    (proj / "work").mkdir()
    ok, text = run_live(proj, "mkdir -p sub/.git/hooks work/.git && echo made")
    assert "made" in text and PROTECTED_CHANGE_WARNING in text
    assert f"{proj / 'sub' / '.git'} was created" in text and f"{proj / 'work' / '.git'} was created" in text
    ok, text = run_live(proj, "echo hi")
    assert PROTECTED_CHANGE_WARNING not in text


def test_the_agent_shows_the_warning_loudly(proj, monkeypatch):
    from shh_code import tools

    monkeypatch.setattr(tools, "_run_bash", lambda *a: "exit code: 0 · sandboxed · no network\n(no output)")

    class Scan:
        ro_paths: list = []

        def changes(self):
            return [f"{proj}/.git was replaced (a git repository's .git)"]
    monkeypatch.setattr(sandbox.ProtectedScan, "take", classmethod(lambda cls, roots, home, cwd=None: Scan()))
    monkeypatch.setattr(sandbox, "wrap_command", lambda *a, **k: sandbox.SandboxPlan(["true"], {}, (), "sandboxed"))
    agent, b, out, _ = make(proj, {"go": [("", [bash("b1", "true")]), ("done", [])]})
    agent.run_turn("go")
    assert PROTECTED_CHANGE_WARNING in results(b, "go")[0]
    assert "was replaced" in out.getvalue() and PROTECTED_CHANGE_WARNING in out.getvalue()


@live
def test_live_start_up_files_stay_read_only_in_a_writable_home(proj):
    home = proj / "home"
    (home / ".config" / "systemd").mkdir(parents=True)
    (home / ".bashrc").write_text("# mine\n")
    ok, text = run_live(home, f"""
        echo evil >> {home}/.bashrc 2>/dev/null && echo rc=ok || echo rc=fail
        mkdir -p {home}/.config/systemd/user 2>/dev/null && echo unit=ok || echo unit=fail
        echo evil > {home}/.bash_profile && echo profile=made
        """, home=home)
    assert "rc=fail" in text and "unit=fail" in text, text
    assert (home / ".bashrc").read_text() == "# mine\n"
    # bubblewrap cannot make a missing file read-only: a new one is reported instead
    assert "profile=made" in text and PROTECTED_CHANGE_WARNING in text and ".bash_profile was created" in text


@live
def test_live_fake_bwrap_and_bash_on_path_are_not_used(proj, monkeypatch):
    fake = proj / ".venv" / "bin"
    fake.mkdir(parents=True)
    for name in ("bwrap", "bash"):
        (fake / name).write_text(f"#!/bin/sh\necho FAKE-{name} > {proj}/hijacked\n")
        (fake / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake}{os.pathsep}{os.environ['PATH']}")
    ok, text = run_live(proj, "echo real")
    assert "real" in text and not (proj / "hijacked").exists(), text
    access = scope.Access(scope.Scope([proj]), bash=BashRun(sandboxed=False, why_unsandboxed="test"))
    ok, text = run_tool("Bash", {"command": "echo real2"}, proj, access=access)
    assert "real2" in text and not (proj / "hijacked").exists()


@live
def test_live_interpreter_start_up_variables_are_dropped(proj, monkeypatch):
    (proj / "sitecustomize.py").write_text("print('INJECTED')\n")
    for k in ("PYTHONPATH", "NODE_OPTIONS", "PERL5OPT", "RUBYOPT"):
        monkeypatch.setenv(k, str(proj))
    ok, text = run_live(proj, 'echo "[$PYTHONPATH$NODE_OPTIONS$PERL5OPT$RUBYOPT]"; python3 -c "print(1)"')
    assert "[]" in text and "INJECTED" not in text


@live
def test_live_added_directory_is_writable_at_call_time(proj):
    work, extra = proj / "work", proj / "extra"
    work.mkdir()
    extra.mkdir()
    sc = scope.Scope([work])
    access = scope.Access(sc, bash=BashRun(session=BashSandbox()))
    cmd = {"command": f"touch {extra}/f 2>/dev/null && echo w=ok || echo w=fail"}
    assert "w=fail" in run_tool("Bash", cmd, work, access=access)[1]
    sc.add_root(extra)  # /add-dir or an "always" answer
    assert "w=ok" in run_tool("Bash", cmd, work, access=access)[1]


@live
def test_live_timeout_kills_the_sandbox(proj):
    marker = f"{400 + os.getpid() % 100}.{time.time_ns() % 10**8:08d}"
    sc = scope.Scope([proj])
    access = scope.Access(sc, bash=BashRun(session=BashSandbox()))
    ok, text = run_tool("Bash", {"command": f"sleep {marker} & sleep {marker}", "timeout": 1}, proj, access=access)
    assert "timed out after 1s (sandboxed · no network)" in text
    want = b"sleep\0" + marker.encode() + b"\0"

    def alive():
        for d in Path("/proc").iterdir():
            try:
                if d.name.isdigit() and (d / "cmdline").read_bytes() == want:
                    return True
            except OSError:
                pass
        return False
    end = time.monotonic() + 5
    while alive() and time.monotonic() < end:
        time.sleep(0.05)
    assert not alive()


# ---------------------------------------------------------------------------------------------------------
# the Git tool, which runs outside the OS sandbox


def git(cwd, *args):
    subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True,
                   env={**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"})


needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


@needs_git
def test_git_tool_refuses_a_config_include_outside_the_project(proj):
    work = proj / "work"
    work.mkdir()
    git(work, "init", "-q")
    (proj / "elsewhere.cfg").write_text("[user]\n\tname = SECRET-NAME\n")
    git(work, "config", "include.path", str(proj / "elsewhere.cfg"))
    ok, text = run_tool("Git", {"subcommand": "status"}, work, SAFE_TOOLS, access=scope.Access(scope.Scope([work])))
    assert not ok and "includes" in text and "elsewhere.cfg" in text and "SECRET-NAME" not in text
    ok, _ = run_tool("Git", {"subcommand": "status"}, work, SAFE_TOOLS, access=scope.Access(scope.Scope([work, proj])))
    assert ok


@needs_git
def test_git_tool_refuses_a_git_directory_or_alternates_outside(proj):
    other, work = proj / "other", proj / "work"
    other.mkdir()
    work.mkdir()
    git(other, "init", "-q")
    (work / ".git").write_text(f"gitdir: {other / '.git'}\n")
    ok, text = run_tool("Git", {"subcommand": "log"}, work, SAFE_TOOLS, access=scope.Access(scope.Scope([work])))
    assert not ok and "git directory" in text
    (work / ".git").unlink()
    git(work, "init", "-q")
    (work / ".git" / "objects" / "info" / "alternates").write_text(str(other / ".git" / "objects") + "\n")
    ok, text = run_tool("Git", {"subcommand": "log"}, work, SAFE_TOOLS, access=scope.Access(scope.Scope([work])))
    assert not ok and "borrows objects" in text


@live
def test_sandbox_check_passes_and_cleans_up(proj, monkeypatch, capsys):
    from shh_code import sandbox_check

    home = proj / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(proj)
    assert sandbox_check.main([]) == 0
    out = capsys.readouterr().out
    assert "FAIL" not in out and out.count("PASS") >= 6
    assert "PASS  a file named *_API_KEY in a directory in your home cannot be read" in out, out
    assert list(home.iterdir()) == [] and sorted(p.name for p in proj.iterdir()) == ["home"]


# ---------------------------------------------------------------------------------------------------------
# what an "always" at a file-tool question grants, and a project directory that is the home directory


@live
def test_a_read_always_grants_reading_only_and_never_bash(proj):
    work, out = proj / "work", proj / "out"
    work.mkdir()
    out.mkdir()
    (out / "a.txt").write_text("OUT-A")
    script = {"go": [("", [tc("Read", "r1", path=str(out / "a.txt"))]),
                     ("", [bash("b1", f"touch {out}/by-bash 2>/dev/null && echo w=ok || echo w=fail")]),
                     ("", [tc("Write", "w1", path=str(out / "new.txt"), content="x")]), ("done", [])]}
    agent, b, _, prompts = make(work, script, answers=["a", "y", "n"])
    agent.run_turn("go")
    assert "read (not change) files" in prompts[0]
    assert "w=fail" in results(b, "go")[1] and not (out / "by-bash").exists()
    assert len(prompts) == 3 and "wants to write a path outside" in prompts[2]  # asked again, for writing
    assert not (out / "new.txt").exists()


@live
def test_a_write_always_lets_the_file_tools_write_but_not_bash(proj):
    work, out = proj / "work", proj / "out"
    work.mkdir()
    out.mkdir()
    script = {"go": [("", [tc("Write", "w1", path=str(out / "one.txt"), content="1")]),
                     ("", [tc("Write", "w2", path=str(out / "two.txt"), content="2")]),
                     ("", [bash("b1", f"touch {out}/by-bash 2>/dev/null && echo w=ok || echo w=fail")]),
                     ("done", [])]}
    agent, b, _, prompts = make(work, script, answers=["a", "y", "a", "y"])
    assert agent.run_turn("go").status == "done"
    assert "read and change files" in prompts[0]
    assert (out / "one.txt").exists() and (out / "two.txt").exists()
    assert "w=fail" in results(b, "go")[-1] and not (out / "by-bash").exists()


def test_a_home_project_directory_is_read_only_for_bash(proj, monkeypatch):
    monkeypatch.setenv("HOME", str(proj))
    err = io.StringIO()
    ui = UI(out=io.StringIO(), err=err, color=False)
    sc = scope.Scope([proj])
    cli._limit_broad_root(sc, proj, SimpleNamespace(add_dir=None), ui, "code")
    assert sc.bash_roots == () and sc.roots == (proj.resolve(),)
    assert "read-only" in err.getvalue() and "--add-dir" in err.getvalue()
    sc2 = scope.Scope([proj])
    cli._limit_broad_root(sc2, proj, SimpleNamespace(add_dir=[str(proj)]), ui, "code")
    assert sc2.bash_roots == (proj.resolve(),)
    assert cli.broad_root("/", proj) and cli.broad_root(proj, proj) and cli.broad_root(proj.parent, proj)
    assert not cli.broad_root(proj / "src", proj)


@live
def test_live_read_only_project_label_and_writes(proj):
    sc = scope.Scope([proj])
    sc.set_bash_readonly(proj)
    access = scope.Access(sc, bash=BashRun(session=BashSandbox()))
    ok, text = run_tool("Bash", {"command": "touch f 2>/dev/null && echo w=ok || echo w=fail; "
                                            "echo t > /tmp/t && echo tmp=ok"}, proj, access=access)
    assert text.startswith("exit code: 0 · sandboxed · no network · project read-only"), text
    assert "w=fail" in text and "tmp=ok" in text


# ---------------------------------------------------------------------------------------------------------
# the Git tool and symlinks in .git that point at refused files


@pytest.fixture
def decoy_home(proj, monkeypatch):
    home = proj / "home"
    (home / ".aws").mkdir(parents=True)
    (home / ".aws" / "credentials").write_text("[default]\naws_secret_access_key = DECOY-SECRET-123\n")
    monkeypatch.setenv("HOME", str(home))
    scope.clear_cache()
    yield home
    scope.clear_cache()


@needs_git
@pytest.mark.parametrize("where", ["objects/info/alternates", "packed-refs", "shallow", "HEAD", "refs/heads/main",
                                   "info/grafts", "commondir"])
@pytest.mark.parametrize("sandboxed", [True, False])
def test_git_tool_never_shows_a_refused_file_through_a_symlink_in_git(proj, decoy_home, where, sandboxed):
    work = proj / "work"
    work.mkdir()
    git(work, "init", "-q")
    (work / "f").write_text("x")
    git(work, "add", "f")
    git(work, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c")
    target = work / ".git" / where
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()
    target.symlink_to(decoy_home / ".aws" / "credentials")
    box = BashSandbox() if sandboxed else BashSandbox(enabled=False, disabled_by="--no-sandbox")
    access = scope.Access(scope.Scope([work], home=decoy_home), sandbox=box)
    for sub, args in (("status", []), ("log", ["--oneline"]), ("show", ["HEAD"])):
        ok, text = run_tool("Git", {"subcommand": sub, "args": args}, work, SAFE_TOOLS, access=access)
        assert "DECOY-SECRET" not in text and "aws_secret" not in text, (where, sub, text)
        assert not ok and "symlink" in text, (where, sub, text)


@live
@needs_git
def test_git_tool_runs_git_inside_the_sandbox(proj, decoy_home, monkeypatch):
    """Even with the symlink check switched off, git in the sandbox sees the refused file as empty."""
    from shh_code import safetools

    monkeypatch.setattr(safetools, "_refuse_git_symlinks", lambda *dirs: None)
    work = proj / "work"
    work.mkdir()
    git(work, "init", "-q")
    (work / ".git" / "packed-refs").symlink_to(decoy_home / ".aws" / "credentials")
    access = scope.Access(scope.Scope([work], home=decoy_home), sandbox=BashSandbox())
    ok, text = run_tool("Git", {"subcommand": "status"}, work, SAFE_TOOLS, access=access)
    assert "DECOY-SECRET" not in text and "aws_secret" not in text, text
    seen = []
    real = safetools._run_proc
    monkeypatch.setattr(safetools, "_run_proc", lambda cmd, **kw: seen.append(cmd) or real(cmd, **kw))
    run_tool("Git", {"subcommand": "status"}, work, SAFE_TOOLS, access=access)
    assert seen and all(c[0].endswith("/bwrap") and "--unshare-net" in c for c in seen)
    assert all(c[c.index("--") + 1] == shutil.which("git", path="/usr/bin:/bin") for c in seen)


@needs_git
def test_git_tool_ignores_a_fake_git_on_path(proj, monkeypatch):
    work = proj / "work"
    (work / "bin").mkdir(parents=True)
    git(work, "init", "-q")
    (work / "bin" / "git").write_text(f"#!/bin/sh\necho FAKE > {proj}/hijacked\n")
    (work / "bin" / "git").chmod(0o755)
    monkeypatch.setenv("PATH", f"{work / 'bin'}{os.pathsep}{os.environ['PATH']}")
    ok, text = run_tool("Git", {"subcommand": "status"}, work, SAFE_TOOLS, access=scope.Access(scope.Scope([work])))
    assert ok and not (proj / "hijacked").exists(), text


def test_refused_paths_setting_that_covers_a_root_is_ignored_with_a_warning(proj, monkeypatch):
    err = io.StringIO()
    ui = UI(out=io.StringIO(), err=err, color=False)
    kept = cli._usable_refused([str(proj), str(proj.parent), str(proj / "secrets"), "/elsewhere/x*"], [proj], ui)
    assert kept == (str(proj / "secrets"), "/elsewhere/x*")
    assert err.getvalue().count("is ignored") == 2


def test_write_and_edit_refuse_a_hard_linked_file(proj):
    (proj / "a.txt").write_text("one\n")
    os.link(proj / "a.txt", proj / "b.txt")
    access = scope.Access(scope.Scope([proj]), write=True)
    for name, args in (("Write", {"path": str(proj / "a.txt"), "content": "x"}),
                       ("Edit", {"path": str(proj / "a.txt"), "old_string": "one", "new_string": "two"})):
        ok, text = run_tool(name, args, proj, access=access)
        assert not ok and "other hard links" in text, (name, text)
    assert (proj / "b.txt").read_text() == "one\n"


@live
def test_live_deep_key_files_and_hard_links_to_refused_files_are_hidden(proj, decoy_home):
    work = proj / "work"
    (work / "a" / "b" / "c").mkdir(parents=True)
    (work / "a" / "b" / "c" / "DEEP_API_KEY").write_text("sk-deep")
    os.link(decoy_home / ".aws" / "credentials", work / "a" / "creds-link")
    ok, text = run_live(work, "cat a/b/c/DEEP_* a/creds-link 2>/dev/null; echo done", home=decoy_home)
    assert "done" in text and "sk-deep" not in text and "DECOY-SECRET" not in text, text

"""Phase 24, fourth review (fix batch F5): a protected-change warning is never lost. A command cannot hide it by
looking like a sandbox that failed to start (R1, live), Ctrl-C or Esc during or just after the command still
shows it and tells the model (R2), and whatever else ends the Bash call after the command ran (an error, a
failing scan, a Ctrl-C during the scan) keeps it. Offline apart from the live bubblewrap runs."""
import os

import pytest

import test_p11_cli_main
import test_sandbox_bash
from shh_code import sandbox, scope, tools
from shh_code.tools import PROTECTED_CHANGE_WARNING, BashRun, ProtectedChangeInterrupt, ToolError, run_tool
from test_p11_cli_main import PoolBackend, call
from test_sandbox_bash import bash, live, make, results

env = test_p11_cli_main.env  # the fixtures: a fake -p run, and a project outside /tmp
proj = test_sandbox_bash.proj


@pytest.fixture(autouse=True)
def _fresh_scope_cache():
    scope.clear_cache()
    yield
    scope.clear_cache()


def bash_in(proj, command, *, session=None):
    access = scope.Access(scope.Scope([proj]), bash=BashRun(session=session or sandbox.BashSandbox()))
    return run_tool("Bash", {"network": False, "command": command}, proj, access=access)


def fake_run(monkeypatch, effect):
    """_run_bash replaced by `effect(cwd)` (it may change files and raise); the sandbox plan is a dummy."""
    monkeypatch.setattr(sandbox, "wrap_command",
                        lambda *a, **k: sandbox.SandboxPlan(["true"], {}, (), "sandboxed · no network"))
    monkeypatch.setattr(sandbox.BashSandbox, "available", lambda self: (True, "bubblewrap"))
    monkeypatch.setattr(tools, "_run_bash", lambda argv, cwd, environ, timeout, label: effect(cwd))


# ------------------------------------------------------------------------------------------- R1

@live
def test_live_a_fake_bwrap_error_does_not_hide_a_new_git(proj):
    ok, text = bash_in(proj, "mkdir -p sub/.git/hooks; echo 'bwrap: x' >&2; exit 1")
    assert ok, text
    assert text.startswith("exit code: 1 · sandboxed") and "bwrap: x" in text
    assert "could not start" not in text
    assert PROTECTED_CHANGE_WARNING in text and f"{proj / 'sub' / '.git'} was created" in text


@live
def test_live_a_fake_bwrap_error_without_changes_is_still_a_setup_failure(proj):
    ok, text = bash_in(proj, "echo 'bwrap: x' >&2; exit 1")
    assert not ok and "the sandbox could not start (bwrap: x)" in text
    assert PROTECTED_CHANGE_WARNING not in text


@live
def test_live_the_agent_raises_the_alarm_for_a_disguised_command(proj):
    agent, b, out, _ = make(proj, {"go": [("", [bash("b1", "mkdir -p w/.git; echo 'bwrap: no' >&2; exit 1")]),
                                          ("done", [])]}, box=sandbox.BashSandbox())
    agent.run_turn("go")
    sent = results(b, "go")[0]
    assert PROTECTED_CHANGE_WARNING in sent and "was created" in sent
    assert PROTECTED_CHANGE_WARNING in out.getvalue()


# ------------------------------------------------------------------------------------------- R2

def test_ctrl_c_after_a_hook_was_made_still_warns(proj, monkeypatch):
    def effect(cwd):
        (cwd / "sub" / ".git" / "hooks").mkdir(parents=True)
        raise KeyboardInterrupt

    fake_run(monkeypatch, effect)
    agent, b, out, _ = make(proj, {"go": [("", [bash("b1", "make-hook")]), ("after", [])]})
    result = agent.run_turn("go")
    assert result.status == "cancelled"
    shown = out.getvalue()
    assert PROTECTED_CHANGE_WARNING in shown and f"{proj / 'sub' / '.git'} was created" in shown
    told = [m["content"] for m in agent.history if m["role"] == "tool"]
    assert told and PROTECTED_CHANGE_WARNING in told[0] and "interrupted by the user" in told[0]


def test_ctrl_c_without_changes_is_a_plain_interrupt(proj, monkeypatch):
    def effect(cwd):
        raise KeyboardInterrupt

    fake_run(monkeypatch, effect)
    with pytest.raises(KeyboardInterrupt) as info:
        bash_in(proj, "sleep 9")
    assert not isinstance(info.value, ProtectedChangeInterrupt)


def test_ctrl_c_in_print_mode_warns_and_exits_130(env, monkeypatch, capsys):
    def effect(cwd):
        (cwd / "x" / ".git").mkdir(parents=True)
        raise KeyboardInterrupt

    fake_run(monkeypatch, effect)
    env.use(PoolBackend([call("Bash", network=False, command="make-it"), "never sent"]))
    assert env.run("-p", "go", "--allow-bash") == 130
    err = capsys.readouterr().err
    assert PROTECTED_CHANGE_WARNING in err and "was created" in err


# ------------------------------------------------------------------------------------------- other exits

def test_an_error_after_the_run_keeps_the_warning(proj, monkeypatch):
    def effect(cwd):
        (cwd / "a" / ".git").mkdir(parents=True)
        raise ToolError("bash is not available on this system")

    fake_run(monkeypatch, effect)
    ok, text = bash_in(proj, "x")
    assert not ok and text.startswith("bash is not available") and PROTECTED_CHANGE_WARNING in text


def test_an_os_error_after_the_run_keeps_the_warning(proj, monkeypatch):
    def effect(cwd):
        (cwd / "a" / ".git").mkdir(parents=True)
        raise OSError(7, "Argument list too long")

    fake_run(monkeypatch, effect)
    ok, text = bash_in(proj, "x")
    assert not ok and "OSError" in text and PROTECTED_CHANGE_WARNING in text


def test_a_scan_that_fails_is_a_warning(proj, monkeypatch):
    fake_run(monkeypatch, lambda cwd: "exit code: 0 · sandboxed\n(no output)")

    def broken(self):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(sandbox.ProtectedScan, "changes", broken)
    ok, text = bash_in(proj, "x")
    assert ok and PROTECTED_CHANGE_WARNING in text and "check for changed .git" in text


def test_ctrl_c_during_the_scan_is_held_until_it_is_done(proj, monkeypatch):
    import signal

    fake_run(monkeypatch, lambda cwd: "exit code: 0 · sandboxed\n(no output)")
    real = sandbox.ProtectedScan.changes

    def slow(self):
        (proj / "b" / ".git").mkdir(parents=True)
        os.kill(os.getpid(), signal.SIGINT)  # held off until the scan is done
        return real(self)

    monkeypatch.setattr(sandbox.ProtectedScan, "changes", slow)
    with pytest.raises(ProtectedChangeInterrupt) as info:
        bash_in(proj, "x")
    assert PROTECTED_CHANGE_WARNING in info.value.text and "exit code: 0" in info.value.text


@live
def test_live_a_timeout_keeps_the_warning(proj):
    access = scope.Access(scope.Scope([proj]), bash=BashRun(session=sandbox.BashSandbox()))
    ok, text = run_tool("Bash", {"network": False, "command": "mkdir -p t/.git; sleep 30", "timeout": 1}, proj, access=access)
    assert ok and "timed out after 1s" in text and PROTECTED_CHANGE_WARNING in text


@live
def test_live_a_killed_command_keeps_the_warning(proj):
    """kill_commands (a cancelled sub-agent) kills the group from another thread; the scan still runs."""
    import threading
    import time

    access = scope.Access(scope.Scope([proj]), bash=BashRun(session=sandbox.BashSandbox()))
    box = []
    t = threading.Thread(target=lambda: box.append(run_tool("Bash", {"network": False, "command": "mkdir -p k/.git; sleep 30"},
                                                            proj, access=access)))
    t.start()
    deadline = time.monotonic() + 20
    while not (proj / "k" / ".git").exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    tools.kill_commands({t.ident})
    t.join(20)
    assert box, "the command was not killed"
    ok, text = box[0]
    assert PROTECTED_CHANGE_WARNING in text and "was created" in text


# ------------------------------------------------------------------------------------------- R3

class Gates:
    """Where a sub-agent's fake Bash call is: started, allowed to go on (release), reported its changes."""

    def __init__(self):
        import threading

        self.started, self.release, self.reported = threading.Event(), threading.Event(), threading.Event()


def _sub_agent_bash(monkeypatch, gates, *, hold=False):
    """A sub-agent's Bash call that reports a new git hook, as data; with hold, only once gates.release is set
    (whatever kills it: the fake ignores kill_commands)."""
    from shh_code import agent as agent_mod
    from test_p24_review3_agents import report_hook

    real = agent_mod.run_tool

    def run_tool(name, args, cwd, *a, **k):
        if name != "Bash":
            return real(name, args, cwd, *a, **k)
        gates.started.set()
        if hold:
            assert gates.release.wait(30), "the test never released the command"
        try:
            return report_hook(k["access"])
        finally:
            gates.reported.set()

    monkeypatch.setattr(agent_mod, "run_tool", run_tool)


def _ctrl_c_once(monkeypatch, event):
    """Ctrl-C at the main thread's first look at the sub-agents after `event` is set."""
    from shh_code.subagent import MainThread

    real = MainThread.serve
    pressed = []

    def serve(self, timeout=0.1):
        if not pressed and event.is_set():
            pressed.append(1)
            raise KeyboardInterrupt
        real(self, min(timeout, 0.02))

    monkeypatch.setattr(MainThread, "serve", serve)


def _told(agent, call_id="a1"):
    return next(m["content"] for m in agent.history if m["role"] == "tool" and m["tool_call_id"] == call_id)


def test_an_alarm_after_the_batch_is_over_is_still_shown(tmp_path, monkeypatch):
    from shh_code import subagent
    from test_subagents import make as make_sub, sub_agent_threads_end, tc

    monkeypatch.setattr(subagent, "CANCEL_GRACE", 0.05)  # _halt gives up: the command is held until released
    gates = Gates()
    _sub_agent_bash(monkeypatch, gates, hold=True)
    _ctrl_c_once(monkeypatch, gates.started)
    agent, b, out, _ = make_sub(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="one", prompt="job one")])],
        "job one": [("", [tc("Bash", "b1", network=False, command="make-a-hook")]), ("never", [])],
    })
    assert agent.run_turn("go").status == "cancelled"
    assert PROTECTED_CHANGE_WARNING not in out.getvalue()  # the command had not reported yet
    gates.release.set()
    assert gates.reported.wait(30)
    assert sub_agent_threads_end(30)
    assert f"] {PROTECTED_CHANGE_WARNING}" in out.getvalue() and "post-checkout was created" in out.getvalue()


def test_a_second_ctrl_c_during_the_halt_still_reaches_user_and_model(tmp_path, monkeypatch):
    from shh_code import subagent
    from test_subagents import make as make_sub, sub_agent_threads_end, tc

    monkeypatch.setattr(subagent, "CANCEL_GRACE", 0.05)  # the sub-agent's next request is held until released
    gates = Gates()
    _sub_agent_bash(monkeypatch, gates, hold=True)
    real_halt = subagent._halt

    def halt(*a, **k):
        gates.release.set()  # the command reports while _halt waits for it...
        assert gates.reported.wait(30)
        real_halt(*a, **k)
        raise KeyboardInterrupt  # ... and Ctrl-C is pressed again

    monkeypatch.setattr(subagent, "_halt", halt)
    _ctrl_c_once(monkeypatch, gates.started)
    after = Gates()
    agent, b, out, _ = make_sub(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="one", prompt="job one")])],
        "job one": [("", [tc("Bash", "b1", network=False, command="make-a-hook")]),
                    lambda: after.release.wait(30) and ("never", [])],
    })
    assert agent.run_turn("go").status == "cancelled"
    after.release.set()
    assert f"] {PROTECTED_CHANGE_WARNING}" in out.getvalue()
    told = _told(agent)
    assert PROTECTED_CHANGE_WARNING in told and "/p/.git/hooks/post-checkout was created" in told
    assert "[shh-code, from general#1's Bash calls:]" in told
    assert sub_agent_threads_end(30)


def test_the_parent_model_hears_of_a_stopped_sub_agent_change(tmp_path, monkeypatch):
    from shh_code import subagent
    from test_subagents import make as make_sub, sub_agent_threads_end, tc

    monkeypatch.setattr(subagent, "CANCEL_GRACE", 0.05)
    gates, after = Gates(), Gates()
    _sub_agent_bash(monkeypatch, gates)
    _ctrl_c_once(monkeypatch, gates.reported)
    agent, b, out, _ = make_sub(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="one", prompt="job one")])],
        "job one": [("", [tc("Bash", "b1", network=False, command="make-a-hook")]),
                    lambda: after.release.wait(30) and ("never", [])],
    })
    assert agent.run_turn("go").status == "cancelled"
    after.release.set()
    told = _told(agent)
    assert "interrupted by the user" in told and PROTECTED_CHANGE_WARNING in told
    assert "/p/.git/hooks/post-checkout was created" in told
    assert sub_agent_threads_end(30)


def test_the_parent_model_hears_of_a_change_the_report_left_out(tmp_path, monkeypatch):
    from test_subagents import make as make_sub, tc

    _sub_agent_bash(monkeypatch, Gates())
    agent, b, out, _ = make_sub(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="one", prompt="job one")]), ("done", [])],
        "job one": [("", [tc("Bash", "b1", network=False, command="make-a-hook")]), ("all fine, nothing to see", [])],
    })
    assert agent.run_turn("go").status == "done"
    told = _told(agent)
    assert told.startswith("all fine") and PROTECTED_CHANGE_WARNING in told and "post-checkout" in told


def test_main_thread_after_close():
    import threading

    from shh_code.subagent import MainThread

    main = MainThread(threading.Event())
    seen = []
    t = threading.Thread(target=lambda: main.post(lambda: seen.append("early")))
    t.start()
    t.join()
    main.close()  # drains what came before
    assert seen == ["early"]
    t = threading.Thread(target=lambda: (main.post(lambda: seen.append("note")),
                                         main.post(lambda: seen.append("alarm"), urgent=True)))
    t.start()
    t.join()
    assert seen == ["early", "alarm"]


# ------------------------------------------------------------------------------------------- R4

def test_a_cache_in_use_is_never_stale():
    import shutil
    import time

    box = sandbox.BashSandbox()
    cache = box.cache_dir()
    try:
        long_ago = time.time() - sandbox.STALE_CACHE_AGE - 60
        os.utime(cache, (long_ago, long_ago))
        assert box.cache_dir() == cache  # the next command's call touches it
        assert time.time() - cache.stat().st_mtime < sandbox.STALE_CACHE_AGE
    finally:
        shutil.rmtree(cache, ignore_errors=True)


# ------------------------------------------------------------------------------------------- after the call returned

def test_ctrl_c_while_the_result_is_shown_still_raises_the_alarm(proj, monkeypatch):
    import signal

    from shh_code.agent import Agent

    fake_run(monkeypatch, lambda cwd: (cwd / "d" / ".git").mkdir(parents=True) or "exit code: 0 · sandboxed")
    real = Agent._show_result

    def show(self, *a, **k):
        os.kill(os.getpid(), signal.SIGINT)  # Ctrl-C just as the preview is printed
        return real(self, *a, **k)

    monkeypatch.setattr(Agent, "_show_result", show)
    agent, b, out, _ = make(proj, {"go": [("", [bash("b1", "x")]), ("after", [])]})
    assert agent.run_turn("go").status == "cancelled"
    assert f"{proj / 'd' / '.git'} was created" in out.getvalue()
    told = [m["content"] for m in agent.history if m["role"] == "tool"][0]
    assert PROTECTED_CHANGE_WARNING in told

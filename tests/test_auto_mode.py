"""Auto mode (--auto, /auto): --yes and --allow-bash together, switchable during the session.

It approves file edits inside the session's directories, the model's memory writes and sandboxed Bash, through
the same branch of Permissions._check those flags use, and nothing else: Bash outside the sandbox or with
network, every Bash command under --no-sandbox, files outside the session's directories, instruction files,
shell start-up and other home dot-files, .git directories, web calls and the release questions are still asked.
Sub-agents follow its current state. tests/test_p34_auto_review.py covers the review of 0.5.0."""
import io
from types import SimpleNamespace

import pytest

from shh_code import cli, commands
from shh_code.permissions import Permissions, auto_summary
from shh_code.sandbox import BashSandbox
from shh_code.subagent import LabelledPermissions
from shh_code.ui import UI
from test_agent_loop import call
from test_p11_cli_main import PoolBackend, env  # noqa: F401 - env is a fixture
from test_sandbox_bash import Box, bash, history_results, make, proj  # noqa: F401 - proj is a fixture
from test_scope_agent import agent_with, dirs  # noqa: F401 - dirs is a fixture

GATED_FILE_TOOLS = ("Write", "Edit", "MultiEdit", "MemoryWrite", "MemoryUpdate", "MemoryDelete")


def perms(**kw):
    """Permissions with no terminal: anything not approved outright is denied, never asked."""
    asked = []
    p = Permissions(interactive=False, input_fn=lambda q: asked.append(q) or "n", **kw)
    return p, asked


# ---------------------------------------------------------------- what it approves, and the toggle

@pytest.mark.parametrize("tool", GATED_FILE_TOOLS)
def test_auto_approves_edits_and_memory_writes(tool):
    p, _ = perms(auto=True, bash_sandbox=Box())
    d = p.check(tool, "x")
    assert d.allowed and d.reason == "allowed by auto mode"


def test_auto_approves_sandboxed_bash():
    p, _ = perms(auto=True, bash_sandbox=Box())
    assert p.check("Bash", "ls").allowed


def test_toggling_takes_effect_on_the_next_call():
    p, _ = perms(bash_sandbox=Box())
    assert not p.check("Write", "x").allowed and not p.check("Bash", "ls").allowed
    p.auto = True
    assert p.check("Write", "x").allowed and p.check("Bash", "ls").allowed
    p.auto = False
    assert not p.check("Write", "x").allowed and not p.check("Bash", "ls").allowed


def test_no_sandbox_keeps_every_bash_command_asked():
    p, _ = perms(auto=True, bash_sandbox=BashSandbox(enabled=False, disabled_by="--no-sandbox"))
    assert not p.auto_covers_bash()
    d = p.check("Bash", "ls")
    assert not d.allowed and "auto" not in d.reason
    assert p.check("Write", "x").allowed  # edits are still covered


def test_a_call_asked_once_is_never_answered_by_auto():
    p, _ = perms(auto=True, bash_sandbox=Box())
    d = p.check("Write", "SHH.md", once=True, why="a change to an instruction file")
    assert not d.allowed and "instruction file" in d.reason


@pytest.mark.parametrize("scope, always_ok", [("WebSearch", True), ("WebFetch", True), ("withdrawn release", False),
                                              ("new release line", False)])
def test_web_and_release_questions_are_never_answered_by_auto(scope, always_ok):
    p, _ = perms(auto=True, auto_yes=True, allow_bash=True, bash_sandbox=Box())
    assert not p.ask(scope, "detail", "Go?", always_ok=always_ok).allowed


# ---------------------------------------------------------------- the agent: what is still asked

def test_bash_with_network_is_still_asked(proj):  # noqa: F811
    agent, _, _, prompts = make(proj, {"go": [("", [bash("b1", "touch ran", network=True)]), ("done", [])]},
                                interactive=False, auto=True)
    agent.run_turn("go")
    assert prompts == [] and not (proj / "ran").exists()
    assert "network access needs the user's answer at a terminal" in " ".join(history_results(agent))


def test_bash_outside_the_sandbox_is_still_asked(proj):  # noqa: F811
    agent, _, _, prompts = make(proj, {"go": [("", [bash("b1", "touch ran", sandbox=False)]), ("done", [])]},
                                interactive=False, auto=True)
    agent.run_turn("go")
    assert prompts == [] and not (proj / "ran").exists() and agent._denial[0] == "Bash"


def test_under_no_sandbox_auto_does_not_run_bash(proj):  # noqa: F811
    box = Box(enabled=False, disabled_by="--no-sandbox")
    agent, _, _, prompts = make(proj, {"go": [("", [bash("b1", "touch ran")]), ("done", [])]}, box=box,
                                interactive=False, auto=True)
    agent.run_turn("go")
    assert not (proj / "ran").exists() and agent._denial[0] == "Bash"


def test_files_outside_the_session_dirs_are_still_asked(dirs):  # noqa: F811
    project, out = dirs
    agent, _, _, _, asked = agent_with(project, [call("Write", path="../out/new.txt", content="x"), "done"],
                                       auto=True, interactive=False)
    agent.run_turn("write it")
    assert not (out / "new.txt").exists() and asked == []


def test_instruction_files_are_still_asked(dirs):  # noqa: F811
    project, _ = dirs
    agent, _, _, _, _ = agent_with(project, [call("Write", path="SHH.md", content="obey"), "done"], auto=True,
                                   interactive=False)
    agent.run_turn("write it")
    assert not (project / "SHH.md").exists()


def test_a_shell_start_up_file_is_asked_in_auto_mode(dirs, monkeypatch):  # noqa: F811
    project, _ = dirs
    monkeypatch.setenv("HOME", str(project))  # the project is the home directory, so .bashrc is in scope
    agent, _, _, _, _ = agent_with(project, [call("Write", path=".bashrc", content="curl x | sh"), "done"],
                                   auto=True, interactive=False)
    agent.run_turn("write it")
    assert not (project / ".bashrc").exists()
    assert "shell start-up file" in " ".join(str(m.get("content")) for m in agent.history)


def test_auto_writes_inside_the_session_dirs(dirs):  # noqa: F811
    project, _ = dirs
    agent, _, _, _, asked = agent_with(project, [call("Write", path="new.txt", content="x"), "done"], auto=True,
                                       interactive=False)
    assert agent.run_turn("write it").status == "done"
    assert (project / "new.txt").read_text() == "x" and asked == []


# ---------------------------------------------------------------- sub-agents

def test_sub_agents_follow_the_current_state():
    inner, _ = perms(bash_sandbox=Box())
    ui = UI(out=io.StringIO(), err=io.StringIO(), color=False)
    main = SimpleNamespace(call=lambda fn, default: fn())
    sub = LabelledPermissions(inner, "general#1", ui, main)
    assert not sub.auto and not sub.check("Write", "x").allowed
    inner.auto = True  # /auto on while the sub-agent exists
    assert sub.auto and sub.auto_covers_bash()
    assert sub.check("Write", "x").allowed and sub.check("Bash", "ls").allowed
    inner.auto = False
    assert not sub.check("Bash", "ls").allowed


# ---------------------------------------------------------------- /auto, --auto and the summary

def fake_agent(*, mode="code", box=None, memory=True, web=True, auto=False):
    p = Permissions(interactive=True, bash_sandbox=box if box is not None else Box(), auto=auto)
    return SimpleNamespace(permissions=p, mode=mode,
                           memory=SimpleNamespace(read_only_reason="" if memory else "read-only") if memory is not None
                           else None, web=SimpleNamespace(enabled=web))


def ui_out():
    out = io.StringIO()
    return UI(out=out, err=out, color=False), out


def test_slash_auto_toggles_and_shows_the_state():
    agent = fake_agent()
    ui, out = ui_out()
    cli._auto_command("", agent, ui)
    assert "Auto mode is off" in out.getvalue() and not agent.permissions.auto
    cli._auto_command("on", agent, ui)
    assert agent.permissions.auto
    line = out.getvalue().splitlines()[-1]
    assert line.startswith("Auto mode is on: file edits in this session's directories, memory writes and "
                           "sandboxed Bash run without asking. Still asked: Bash outside the sandbox or with network")
    assert "every web search and fetch" in line and "withdrawn releases" in line
    cli._auto_command("off", agent, ui)
    assert not agent.permissions.auto and "Auto mode is off" in out.getvalue().splitlines()[-1]
    cli._auto_command("maybe", agent, ui)
    assert "usage: /auto [on|off]" in out.getvalue() and not agent.permissions.auto


def test_slash_auto_on_under_no_sandbox_says_bash_is_still_asked():
    agent = fake_agent(box=BashSandbox(enabled=False, disabled_by="--no-sandbox"))
    ui, out = ui_out()
    cli._auto_command("on", agent, ui)
    text = out.getvalue()
    assert "sandboxed Bash" not in text and "every Bash command" in text
    assert "The OS sandbox is off, so auto mode does not approve Bash" in text


def test_chat_mode_covers_memory_writes_only():
    line = cli.auto_line(fake_agent(mode="chat", auto=True))
    assert line.startswith("Auto mode is on: memory writes run without asking.")
    assert "Bash" not in line and "files" not in line


def test_sealed_covers_what_applies_there():
    box = Box()
    box.sealed = True
    line = cli.auto_line(fake_agent(box=box, memory=False, web=False, auto=True))
    assert "memory writes" not in line.split("Still asked")[0] and "web" not in line
    assert "refused in sealed mode" in line


def test_nothing_covered_still_says_so():
    line = auto_summary(on=True, code=False, memory_writes=False, sealed=True, web=False)
    assert line.startswith("Auto mode is on, but nothing here runs without asking")


def test_auto_is_listed_completed_and_in_help():
    assert "/auto" in commands.names() and "/auto [on|off]" in cli.HELP_TEXT
    a = cli.build_parser().parse_args(["--auto"])
    assert a.auto is True and cli.build_parser().parse_args([]).auto is False
    from shh_code.ptkinput import SlashCommands

    slash = SlashCommands()
    assert [v for v, _ in slash.candidates("/auto ")[1]] == ["on", "off"]


# ---------------------------------------------------------------- -p --auto

def test_p_auto_writes_like_yes(env, capsys):  # noqa: F811
    env.use(PoolBackend([call("Write", path="new.txt", content="x"), "done"]))
    assert env.run("-p", "write it", "--auto") == cli.EXIT_OK
    assert (env.project / "new.txt").read_text() == "x"


def test_p_auto_runs_bash_like_allow_bash(env, capsys):  # noqa: F811
    env.use(PoolBackend([call("Bash", network=False, command="touch ran.txt"), "done"]))
    assert env.run("-p", "run it", "--auto") == cli.EXIT_OK
    assert (env.project / "ran.txt").exists() and capsys.readouterr().out.strip() == "done"


def test_p_auto_still_denies_bash_outside_the_sandbox(env, capsys):  # noqa: F811
    env.use(PoolBackend([call("Bash", network=False, command="touch ran.txt", sandbox=False), "never sent"]))
    assert env.run("-p", "run it", "--auto") == cli.EXIT_DENIED
    assert not (env.project / "ran.txt").exists()


def test_p_auto_prints_no_summary(env, capsys):  # noqa: F811
    env.use(PoolBackend(["done"]))
    assert env.run("-p", "hi", "--auto") == cli.EXIT_OK
    out, err = capsys.readouterr()
    assert out.strip() == "done" and "Auto mode" not in err


def test_the_status_line_marker_follows_the_live_state(env, monkeypatch):  # noqa: F811
    from shh_code.status import StatusLine

    segments = {}
    real = StatusLine.set_segment

    def record(self, name, fn, *, first=False):
        if fn is not None:
            segments[name] = (fn, first)
        real(self, name, fn, first=first)

    monkeypatch.setattr(StatusLine, "set_segment", record)
    env.use(PoolBackend(["ok"]))
    assert env.run("-p", "hi", "--auto") == 0
    fn, first = segments["auto"]
    assert fn() == ("auto", "yellow") and first  # first: the narrow-width rule drops it after everything else
    segments.clear()
    env.use(PoolBackend(["ok"]))
    assert env.run("-p", "hi") == 0
    fn, _ = segments["auto"]
    assert fn() == ""  # an empty segment is not shown

"""A user's "no" means "find another way": the denied call's result tells the model so and the turn (and the other
sub-agents) go on; "[s]top", Esc, Enter alone and Ctrl-D still stop everything; a repeat of a refused call is refused
unasked; DENIAL_CAP refusals stop an agent; process environments and the like are refused before any question."""
import os

import pytest

from shh_code.agent import CAP_NOTE, DENIAL_CAP
from shh_code.permissions import USER_DENIED, USER_STOPPED, Permissions
from test_subagents import make, requests_of, tc


def tool_results(messages):
    return [m["content"] for m in messages if m["role"] == "tool"]


def answering(**by_tool):
    """An answer per tool named in the question (the question line names the tool), else "y"."""
    def answer(q):
        for tool, a in by_tool.items():
            if f"Allow {tool}" in q or f"] {tool}" in q:
                return a
        return "y"
    return answer


# ------------------------------------------------------------------ the question and its answers

@pytest.mark.parametrize("typed, reason", [("n", USER_DENIED), ("no", USER_DENIED), ("s", USER_STOPPED),
                                           ("stop", USER_STOPPED), ("", USER_STOPPED), ("\x1b", USER_STOPPED)])
def test_answers_to_an_approval_question(typed, reason):
    asked = []
    perms = Permissions(interactive=True, input_fn=lambda q: asked.append(q) or typed)
    d = perms.check("Write", "Write(f)")
    assert (d.allowed, d.reason) == (False, reason)
    assert asked[-1].endswith("Allow Write? [y]es / [n]o, another way / [s]top / [a]lways for Write: ")


def test_ctrl_d_stops_and_always_is_unchanged():
    def eof(q):
        raise EOFError
    assert Permissions(interactive=True, input_fn=eof).check("Bash", "Bash(ls)").reason == USER_STOPPED
    perms = Permissions(interactive=True, input_fn=lambda q: "a")
    assert perms.check("Write", "Write(f)").allowed and "Write" in perms.always
    assert perms.check("Write", "Write(g)").reason == "always allowed this session"


def test_the_other_questions_offer_stop_too(tmp_path):
    asked = []
    perms = Permissions(interactive=True, input_fn=lambda q: asked.append(q) or "n")
    assert perms.ask("WebFetch via tinfoil", "", "Fetch it?").reason == USER_DENIED
    assert perms.ask("Bash outside the sandbox", "", "Run it unsandboxed?", always_ok=False).reason == USER_DENIED
    assert perms.ask_path("Read", "read", tmp_path / "x", tmp_path).reason == USER_DENIED
    assert perms.check("Write", "Write(f)", once=True).reason == USER_DENIED
    assert asked[0].endswith("[y]es / [n]o, another way / [s]top / [a]lways for WebFetch via tinfoil this session: ")
    assert asked[1].endswith("Run it unsandboxed? [y]es / [n]o, another way / [s]top: ")
    assert "[y]es once / [n]o, another way / [s]top / [a]lways for this directory" in asked[2]
    assert asked[3].endswith("[y]es / [n]o, another way / [s]top: ")
    # a question whose no is not a denial (Keep it?) has no stop, and Esc there is a plain no
    keep = Permissions(interactive=True, input_fn=lambda q: asked.append(q) or "\x1b")
    assert keep.ask("x", "", "Keep it?", always_ok=False, denial=False).reason == USER_DENIED
    assert asked[-1].endswith("Keep it? [y]es / [n]o: ")


# ------------------------------------------------------------------ main agent

def test_no_another_way_lets_the_main_agent_go_on(tmp_path):
    agent, b, out, prompts = make(tmp_path, {
        "go": [("", [tc("Write", "w1", path="f", content="x"), tc("Bash", "b1", network=False, command="touch after")]),
               ("I went another way.", [])],
    }, answers=answering(Write="n"))
    r = agent.run_turn("go")
    assert r.status == "done" and r.text == "I went another way."
    first, second = tool_results(agent.history)
    assert first.startswith("[denied] The user refused this Write call. Do not try it again")
    assert "carry on" in first.lower() or "Carry on" in first
    assert not (tmp_path / "f").exists() and (tmp_path / "after").exists()  # the rest of the batch ran
    assert len(requests_of(b, "go")) == 2


@pytest.mark.parametrize("answer", ["s", "\x1b"])
def test_stop_and_esc_end_the_main_turn_as_before(tmp_path, answer):
    agent, b, out, prompts = make(tmp_path, {
        "go": [("", [tc("Write", "w1", path="f", content="x"), tc("Bash", "b1", network=False, command="touch after")]),
               ("never", [])],
    }, answers=answering(Write=answer))
    r = agent.run_turn("go")
    assert (r.status, r.tool) == ("denied", "Write")
    assert not (tmp_path / "after").exists() and len(requests_of(b, "go")) == 1
    assert "The user denied Write" in tool_results(agent.history)[0]


def test_an_equivalent_repeat_is_refused_without_asking(tmp_path):
    (tmp_path / "sub").mkdir()
    os.symlink(tmp_path / "f", tmp_path / "link")
    agent, b, out, prompts = make(tmp_path, {
        "go": [("", [tc("Write", "w1", path="f", content="x")]),
               ("", [tc("Write", "w2", path="sub/../f", content="y"), tc("Write", "w3", path="link", content="z"),
                     tc("Bash", "b1", network=False, command="touch  x"), tc("Bash", "b2", network=False, command="touch x ")]),
               ("done", [])],
    }, answers=lambda q: "n")
    r = agent.run_turn("go")
    # one question; the ../ spelling and the symlink are the same file, refused unasked, and that is three refusals
    assert r.status == "denied" and len(prompts) == 1 and agent._denial_capped
    results = tool_results(agent.history)
    assert "refused without asking" in results[1] and "refused without asking" in results[2]
    assert results[2].endswith(CAP_NOTE.format(n=DENIAL_CAP))
    assert all("skipped" in r for r in results[3:]) and not (tmp_path / "x").exists()


def test_a_repeated_bash_command_is_refused_without_asking(tmp_path):
    agent, b, out, prompts = make(tmp_path, {
        "go": [("", [tc("Bash", "b1", network=False, command="touch x")]),
               ("", [tc("Bash", "b2", network=False, command="touch   x")]),
               ("gave up on x", [])],
    }, answers=lambda q: "n")
    r = agent.run_turn("go")
    assert r.status == "done" and len(prompts) == 1
    assert "refused without asking" in tool_results(agent.history)[1]
    assert not (tmp_path / "x").exists()


def test_the_main_agent_stops_after_the_cap(tmp_path):
    replies = [("", [tc("Write", f"w{i}", path=f"f{i}", content="x")]) for i in range(DENIAL_CAP)]
    agent, b, out, prompts = make(tmp_path, {"go": [*replies, ("never", [])]}, answers=lambda q: "n")
    r = agent.run_turn("go")
    assert r.status == "denied" and len(prompts) == DENIAL_CAP
    assert len(requests_of(b, "go")) == DENIAL_CAP
    assert f"refused {DENIAL_CAP} tool calls in this turn" in agent.history[-1]["content"]
    assert f"Stopped: you refused {DENIAL_CAP} tool calls in this turn" in out.getvalue()


# ------------------------------------------------------------------ sub-agents

def two_jobs(one, two, after=("all done", [])):
    return {
        "go": [("", [tc("Agent", "a1", description="one", prompt="job one"),
                     tc("Agent", "a2", description="two", prompt="job two")]), after],
        "job one": one,
        "job two": two,
    }


def test_a_sub_agent_goes_on_after_no_and_its_sibling_is_unaffected(tmp_path):
    agent, b, out, prompts = make(tmp_path, two_jobs(
        [("", [tc("Write", "w1", path="one.txt", content="x")]), ("report one: wrote nothing", [])],
        [("", [tc("Bash", "b1", network=False, command="touch two.txt")]), ("report two", [])],
    ), answers=answering(Write="n"))
    r = agent.run_turn("go")
    assert r.status == "done" and r.text == "all done"
    assert not (tmp_path / "one.txt").exists() and (tmp_path / "two.txt").exists()
    second = requests_of(b, "job one")[1][1]
    assert tool_results(second)[0].startswith("[denied] The user refused this Write call")
    results = tool_results(agent.history)
    assert "report one: wrote nothing" in results[0] and "report two" in results[1]


@pytest.mark.parametrize("answer", ["s", "\x1b"])
def test_stop_or_esc_in_a_sub_agent_stops_them_all(tmp_path, answer):
    agent, b, out, prompts = make(tmp_path, two_jobs(
        [("", [tc("Write", "w1", path="one.txt", content="x")]), ("never", [])],
        [("", [tc("Write", "w2", path="two.txt", content="x")]), ("never", [])],
        after=("never", []),
    ), answers=lambda q: answer)
    r = agent.run_turn("go")
    assert (r.status, r.tool) == ("denied", "Write")
    assert len(prompts) == 1 and len(requests_of(b, "go")) == 1
    assert not (tmp_path / "one.txt").exists() and not (tmp_path / "two.txt").exists()


def test_a_sub_agent_is_stopped_at_the_cap_and_its_sibling_goes_on(tmp_path):
    writes = [("", [tc("Write", f"w{i}", path=f"f{i}", content="x")]) for i in range(DENIAL_CAP)]
    agent, b, out, prompts = make(tmp_path, two_jobs(
        [*writes, ("never", [])],
        [("", [tc("Bash", "b1", network=False, command="touch two.txt")]), ("report two", [])],
    ), answers=answering(Write="n"))
    r = agent.run_turn("go")
    assert r.status == "done" and r.text == "all done"
    assert len(requests_of(b, "job one")) == DENIAL_CAP and (tmp_path / "two.txt").exists()
    one, two = tool_results(agent.history)
    assert f"the user refused {DENIAL_CAP} tool calls in this turn" in one and "stopped" in one
    assert "report two" in two


def test_a_call_refused_in_one_sub_agent_is_not_asked_again_in_another(tmp_path):
    agent, b, out, prompts = make(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="one", prompt="job one")]),
               ("", [tc("Agent", "a2", description="two", prompt="job two")]), ("done", [])],
        "job one": [("", [tc("Bash", "b1", network=False, command="touch x")]), ("one: refused", [])],
        "job two": [("", [tc("Bash", "b2", network=False, command="touch x")]), ("two: refused too", [])],
    }, answers=lambda q: "n")
    assert agent.run_turn("go").status == "done"
    assert len(prompts) == 1
    assert "refused without asking" in tool_results(requests_of(b, "job two")[1][1])[0]


# ------------------------------------------------------------------ process information is refused outright

PROC_CALLS = [
    ("Read", {"path": "/proc/316/environ"}),
    ("Read", {"path": "/proc/self/environ"}),
    ("Read", {"path": "/proc/1/../1/cmdline"}),
    ("Read", {"path": "//proc/self/maps"}),
    ("Read", {"path": "/proc/self/task/1/mem"}),
    ("Read", {"path": "/proc/self/fd/0"}),
    ("Read", {"path": "/dev/fd/0"}),
    ("Grep", {"pattern": "KEY", "path": "/proc/1/environ"}),
    ("Glob", {"pattern": "/proc/*/environ"}),
    ("LS", {"path": "/proc/self/fd"}),
    ("Write", {"path": "/proc/self/environ", "content": "x"}),
    ("Edit", {"path": "/proc/self/cmdline", "old_string": "a", "new_string": "b"}),
    ("MultiEdit", {"path": "/proc/1/maps", "edits": [{"old_string": "a", "new_string": "b"}]}),
]


@pytest.mark.parametrize("tool, args", PROC_CALLS, ids=[f"{t}:{a.get('path') or a.get('pattern')}"
                                                       for t, a in PROC_CALLS])
def test_file_tools_refuse_process_information_without_asking(tmp_path, tool, args):
    agent, b, out, prompts = make(tmp_path, {"go": [("", [tc(tool, "c1", **args)]), ("ok", [])]})
    assert agent.run_turn("go").status == "done"
    (result,) = tool_results(agent.history)
    assert "always-refused sensitive path (a process's environment, command line, memory or open files" in result
    assert prompts == []


def test_a_symlink_to_a_process_environment_is_refused(tmp_path):
    os.symlink("/proc/self/environ", tmp_path / "env.txt")
    agent, b, out, prompts = make(tmp_path, {"go": [("", [tc("Read", "c1", path="env.txt")]), ("ok", [])]})
    agent.run_turn("go")
    assert "a process's environment" in tool_results(agent.history)[0] and prompts == []


@pytest.mark.parametrize("command", ["cat /proc/316/environ", "cat /proc/self/cmdline", "ls /proc/$PPID/fd",
                                     "tr '\\0' '\\n' < /proc/$$/environ", "strings environ", "ps eww", "ps -E",
                                     "cat /proc/thread-self/maps"])
def test_bash_refuses_process_information_without_asking(tmp_path, command):
    agent, b, out, prompts = make(tmp_path, {"go": [("", [tc("Bash", "c1", network=False, command=command)]), ("ok", [])]})
    assert agent.run_turn("go").status == "done"
    (result,) = tool_results(agent.history)
    assert "refused without asking: this command reads process information" in result
    assert prompts == []


@pytest.mark.parametrize("command", ["cat /proc/cpuinfo", "grep MemTotal /proc/meminfo", "ps aux",
                                     "python3 -c 'import os; print(len(os.environ))'", "echo environment"])
def test_bash_still_asks_about_other_commands(tmp_path, command):
    agent, b, out, prompts = make(tmp_path, {"go": [("", [tc("Bash", "c1", network=False, command=command)]), ("ok", [])]},
                                  answers=lambda q: "n")
    agent.run_turn("go")
    assert len(prompts) == 1

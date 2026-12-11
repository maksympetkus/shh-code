"""Ordered steps (the Steps tool): one Steps call carries a list of tool calls that run one at a time, in order,
and the first that fails (an error, a denial, a Bash command that exits non-zero) stops the rest, each of which
says "not run: step N failed (...)". Every step is checked and asked about exactly as on its own. Agent and Steps
cannot be steps. Offered only when the "steps" setting is on. Offline."""
import json
import threading

import pytest

from shh_code import settings
from shh_code.agent import BASE_TOOLS, PARENT_TOOLS, Agent, parse_steps, step_failure
from shh_code.batchbox import start_line
from shh_code.prompt import _STEPS_SECTION as STEPS_SECTION, build_system_prompt
from shh_code.tools import MAX_STEPS, STEPS_TOOL_NAME, Param, Tool, ToolError
from test_p11_compact_fakes import make as make_fake, tc
from test_subagents import make as make_script, requests_of


def emu(name, **args):
    return f'<tool_call>{json.dumps({"name": name, "arguments": args})}</tool_call>'


def probe_tool(behaviour):
    """A no-prompt tool: behaviour(tag) gives its text, or raises ToolError for a failed call."""
    return Tool("Probe", "test probe", [Param("tag", "string", "tag")], lambda args, cwd: behaviour(args["tag"]),
                summary_keys=("tag",))


def steps(*calls):
    """A Steps call of (tool, arguments) pairs, as the model sends it."""
    return (STEPS_TOOL_NAME, {"steps": [{"tool": n, "arguments": a} for n, a in calls]})


def steps_agent(tmp_path, behaviour, batch, *, native, answers=None, steps=True, extra=None):
    """An agent with the Steps tool whose first reply makes the `batch` calls [(name, args)] and whose second
    reply ends the turn."""
    def respond(messages, kw, backend):
        last = messages[-1]
        if last["role"] == "tool" or "<tool_result" in (last.get("content") or ""):
            return ("done", []) if native else "done"
        if native:
            return ("", [tc(name, f"c{i}", **args) for i, (name, args) in enumerate(batch, 1)])
        return "".join(emu(name, **args) for name, args in batch)

    tools = {"Probe": probe_tool(behaviour), "Write": BASE_TOOLS["Write"], "Read": BASE_TOOLS["Read"], **(extra or {})}
    return make_fake(tmp_path, respond, native=native, tools=tools, answers=answers, steps=steps)


def results(agent, native):
    """The result text of every call of the batch, in the order sent back to the model."""
    if native:
        return [m["content"] for m in agent.history if m["role"] == "tool"]
    block = next(m["content"] for m in agent.history if m["role"] == "user" and "<tool_result" in m["content"])
    return [part.split(">", 1)[1].rsplit("\n</tool_result", 1)[0].strip()
            for part in block.split("<tool_result")[1:]]


def sections(text):
    """The per-step sections of a Steps result: [(head, body)]."""
    out = []
    for part in text.split("## step ")[1:]:
        head, _, body = part.partition("\n")
        out.append((head, body.strip()))
    return out


# ------------------------------------------------------------------ order and stop on failure

@pytest.mark.parametrize("native", [True, False])
def test_steps_run_one_at_a_time_in_order(tmp_path, native):
    lock = threading.Lock()
    running, most, order = [0], [0], []

    def behaviour(tag):
        with lock:
            running[0] += 1
            most[0] = max(most[0], running[0])
        threading.Event().wait(0.05)  # long enough for a parallel run to overlap
        with lock:
            running[0] -= 1
            order.append(tag)
        return f"probe {tag}"

    agent, b, out = steps_agent(tmp_path, behaviour, [steps(*[("Probe", {"tag": t}) for t in "123"])], native=native)
    assert agent.run_turn("go").ok
    assert order == ["1", "2", "3"] and most[0] == 1  # never side by side, unlike the same calls without Steps
    assert sections(results(agent, native)[0]) == [("1/3 Probe: ok", "probe 1"), ("2/3 Probe: ok", "probe 2"),
                                                   ("3/3 Probe: ok", "probe 3")]


@pytest.mark.parametrize("native", [True, False])
def test_a_failed_step_stops_the_rest_and_the_turn_goes_on(tmp_path, native):
    ran = []

    def behaviour(tag):
        ran.append(tag)
        if tag == "2":
            raise ToolError("boom")
        return f"probe {tag}"

    agent, b, out = steps_agent(tmp_path, behaviour, [steps(*[("Probe", {"tag": t}) for t in "1234"])], native=native)
    r = agent.run_turn("go")
    assert r.status == "done" and len(b.requests) == 2  # the model sees every result and goes on
    assert ran == ["1", "2"]
    text = results(agent, native)[0]
    if native:
        assert text.startswith("[error] ")
    sec = sections(text)
    assert sec[0] == ("1/4 Probe: ok", "probe 1") and sec[1] == ("2/4 Probe: error", "boom")
    assert sec[2:] == [(f"{n}/4 Probe: skipped", "not run: step 2 failed (Probe error: boom)") for n in (3, 4)]


@pytest.mark.parametrize("native", [True, False])
def test_without_steps_the_same_failure_does_not_stop_the_batch(tmp_path, native):
    ran = []

    def behaviour(tag):
        ran.append(tag)
        if tag == "2":
            raise ToolError("boom")
        return tag

    agent, b, out = steps_agent(tmp_path, behaviour, [("Probe", {"tag": t}) for t in "123"], native=native)
    agent.run_turn("go")
    assert sorted(ran) == ["1", "2", "3"]


@pytest.mark.parametrize("native", [True, False])
def test_steps_next_to_other_calls_of_the_reply(tmp_path, native):
    ran = []

    def behaviour(tag):
        ran.append(tag)
        if tag in ("a", "x"):
            raise ToolError("no")
        return tag

    batch = [("Probe", {"tag": "a"}), steps(("Probe", {"tag": "x"}), ("Probe", {"tag": "y"})), ("Probe", {"tag": "b"})]
    agent, b, out = steps_agent(tmp_path, behaviour, batch, native=native)
    agent.run_turn("go")
    assert ran == ["a", "x", "b"]  # a failure outside Steps stops nothing; one among its steps stops the rest of them
    assert sections(results(agent, native)[1])[1][1] == "not run: step 1 failed (Probe error: no)"


# ------------------------------------------------------------------ approvals

@pytest.mark.parametrize("native", [True, False])
def test_a_denied_step_stops_the_rest_and_ends_the_turn(tmp_path, native):
    ran = []
    batch = [steps(("Write", {"path": "f", "content": "x"}), ("Probe", {"tag": "a"}),
                   ("Write", {"path": "g", "content": "y"})), ("Probe", {"tag": "after"})]
    agent, b, out = steps_agent(tmp_path, lambda tag: ran.append(tag) or tag, batch, native=native,
                                answers=lambda q: "s")
    r = agent.run_turn("go")
    assert r.status == "denied" and r.tool == "Write" and len(b.requests) == 1
    assert ran == [] and not (tmp_path / "f").exists() and not (tmp_path / "g").exists()
    res = results(agent, native)
    sec = sections(res[0])
    assert sec[0][0] == "1/3 Write: denied" and "denied Write" in sec[0][1]
    assert [body for _h, body in sec[1:]] == ["not run: step 1 failed (the user denied Write)"] * 2
    assert res[1] == "skipped: the user denied Write earlier in this turn"  # the rest of the reply as before


@pytest.mark.parametrize("native", [True, False])
def test_each_step_is_asked_about_as_on_its_own(tmp_path, native):
    prompts = []

    def answer(q):
        prompts.append(q)
        return "y"

    batch = [steps(("Write", {"path": "a", "content": "1"}), ("Probe", {"tag": "p"}),
                   ("Write", {"path": "b", "content": "2"}))]
    agent, b, out = steps_agent(tmp_path, lambda tag: tag, batch, native=native, answers=answer)
    assert agent.run_turn("go").ok
    assert prompts == ["Allow Write? [y]es / [n]o, another way / [s]top / [a]lways for Write: "] * 2  # one question per gated step
    assert (tmp_path / "a").read_text() == "1" and (tmp_path / "b").read_text() == "2"


@pytest.mark.parametrize("native", [True, False])
def test_a_step_outside_the_project_is_still_asked_about(tmp_path, native):
    outside = tmp_path.parent / f"{tmp_path.name}-outside.txt"
    outside.write_text("secret-ish\n")
    prompts = []

    def answer(q):
        prompts.append(q)
        return "n"

    ran = []
    batch = [steps(("Read", {"path": str(outside)}), ("Probe", {"tag": "after"}))]
    agent, b, out = steps_agent(tmp_path, lambda tag: ran.append(tag) or tag, batch, native=native, answers=answer)
    agent.permissions.always.add("Read")  # an "always" for the tool does not cover a path outside the project
    agent.run_turn("go")
    assert prompts and ran == []
    assert "secret-ish" not in results(agent, native)[0]


# ------------------------------------------------------------------ what cannot be a step

@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("inner", ["Agent", STEPS_TOOL_NAME])
def test_agent_or_nested_steps_refuse_the_whole_list(tmp_path, native, inner):
    ran = []
    args = {"description": "d", "prompt": "p"} if inner == "Agent" else {"steps": []}
    extra = {"Agent": PARENT_TOOLS["Agent"]}
    agent, b, out = steps_agent(tmp_path, lambda tag: ran.append(tag) or tag,
                                [steps(("Probe", {"tag": "a"}), (inner, args))], native=native, extra=extra)
    agent.run_turn("go")
    assert ran == [] and len(b.requests) == 2  # refused before anything runs; no sub-agent was started
    res = results(agent, native)[0]
    assert res.startswith(("[error] Steps refused: ", "Steps refused: ")) and "None of the steps was run" in res


def test_parse_steps_shapes():
    assert parse_steps({"steps": [{"tool": "Read", "arguments": {"path": "a"}}]}) == ([("Read", {"path": "a"})], "")
    # what a model may send instead: the list as a string, "name", arguments as a string or spread out
    assert parse_steps({"steps": '[{"tool": "Write", "path": "a", "content": "x"}]'}) == \
        ([("Write", {"path": "a", "content": "x"})], "")
    assert parse_steps({"steps": [{"name": "Read", "arguments": '{"path": "b"}'}]}) == ([("Read", {"path": "b"})], "")
    assert parse_steps({"steps": []})[1] and parse_steps({})[1] and parse_steps({"steps": "nope"})[1]
    assert parse_steps({"steps": [{"arguments": {}}]})[1] == "step 1 has no tool name"
    assert parse_steps({"steps": [{"tool": "Read", "arguments": [1]}]})[1] == "step 1: arguments must be an object"
    assert "at most" in parse_steps({"steps": [{"tool": "LS", "arguments": {}}] * (MAX_STEPS + 1)})[1]


@pytest.mark.parametrize("native", [True, False])
def test_an_unknown_tool_step_fails_and_stops_the_rest(tmp_path, native):
    ran = []
    agent, b, out = steps_agent(tmp_path, lambda tag: ran.append(tag) or tag,
                                [steps(("Nope", {}), ("Probe", {"tag": "a"}))], native=native)
    agent.run_turn("go")
    sec = sections(results(agent, native)[0])
    assert ran == [] and sec[0][0] == "1/2 Nope: error" and sec[1][1].startswith("not run: step 1 failed (Nope error")


def test_sub_agents_get_steps_and_their_steps_stop_on_failure(tmp_path):
    agent, b, out, prompts = make_script(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="one", prompt="job one")]), ("done", [])],
        "job one": [("", [tc(STEPS_TOOL_NAME, "s", steps=[{"tool": "Read", "arguments": {"path": "missing.txt"}},
                                                          {"tool": "Write", "arguments": {"path": "f", "content": "x"}}])]),
                    ("report", [])],
    }, steps=True)
    r = agent.run_turn("go")
    assert r.status == "done"
    sub_tools = {t["function"]["name"] for t in requests_of(b, "job one")[0][2]}
    assert STEPS_TOOL_NAME in sub_tools and "Agent" not in sub_tools
    assert prompts == [] and not (tmp_path / "f").exists()  # the Write step was never asked about
    sent = requests_of(b, "job one")[1][1]
    assert any(m.get("role") == "tool" and "not run: step 1 failed (Read error" in str(m.get("content")) for m in sent)


def test_a_denied_step_in_a_sub_agent_ends_the_parent_turn(tmp_path):
    agent, b, out, prompts = make_script(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="one", prompt="job one")]), ("never", [])],
        "job one": [("", [tc(STEPS_TOOL_NAME, "s", steps=[{"tool": "Write", "arguments": {"path": "f", "content": "x"}},
                                                          {"tool": "Write", "arguments": {"path": "g", "content": "y"}}])]),
                    ("never", [])],
    }, answers=lambda q: "s", steps=True)
    r = agent.run_turn("go")
    assert r.status == "denied" and len(prompts) == 1
    assert not (tmp_path / "f").exists() and not (tmp_path / "g").exists()


def test_steps_off_for_the_parent_means_off_for_its_sub_agents(tmp_path):
    agent, b, out, prompts = make_script(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="one", prompt="job one")]), ("done", [])],
        "job one": [("report", [])],
    })
    agent.run_turn("go")
    assert STEPS_TOOL_NAME not in {t["function"]["name"] for t in requests_of(b, "job one")[0][2]}


# ------------------------------------------------------------------ what fails

def test_step_failure_rules():
    assert step_failure("Read", "ok", "text") == ""
    assert step_failure("Read", "error", "no such file\nmore") == "Read error: no such file"
    assert step_failure("Bash", "ok", "exit code: 0 · sandboxed\nstdout:\nfine") == ""
    assert step_failure("Bash", "ok", "exit code: 2 · sandboxed\nstderr:\nbad") == "Bash exited with code 2"
    assert step_failure("Bash", "ok", "Command timed out after 5s (sandboxed).") == "Bash timed out"
    assert step_failure("Probe", "ok", "exit code: 3") == ""  # only Bash reads its exit code
    assert step_failure("Write", "denied", "The user denied Write.").startswith("Write denied")


def test_a_bash_step_that_exits_non_zero_fails(tmp_path, monkeypatch):
    from shh_code import agent as agent_mod

    seen = []

    def fake_execute(self, call):
        seen.append(call.name)
        if call.name == "Bash":
            return "ok", "exit code: 1 · sandboxed\nstderr:\nFAILED test_x"
        return "ok", "fine"

    monkeypatch.setattr(agent_mod.Agent, "_execute", fake_execute)
    agent, b, out = steps_agent(tmp_path, lambda tag: tag, [steps(("Bash", {"network": False, "command": "pytest"}),
                                                                  ("Probe", {"tag": "z"}))], native=True)
    agent.tools = {**agent.tools, "Bash": BASE_TOOLS["Bash"]}
    agent.run_turn("go")
    sec = sections(results(agent, True)[0])
    assert seen == ["Bash"]
    assert sec[0][0] == "1/2 Bash: error" and sec[0][1].startswith("exit code: 1")
    assert sec[1][1] == "not run: step 1 failed (Bash exited with code 1)"


# ------------------------------------------------------------------ display

@pytest.mark.parametrize("native", [True, False])
def test_the_box_says_steps_and_numbers_each_step(tmp_path, native):
    def behaviour(tag):
        if tag == "2":
            raise ToolError("boom")
        return tag

    agent, b, out = steps_agent(tmp_path, behaviour, [steps(*[("Probe", {"tag": t}) for t in "123"])], native=native)
    agent.ui.utf8 = True
    agent.run_turn("go")
    lines = out.getvalue().splitlines()
    assert "╭─ steps · 3" in lines
    assert any(ln.startswith("│  ▸ 1/3 Probe") for ln in lines) and any(ln.startswith("│  ▸ 2/3 Probe") for ln in lines)
    assert not any("3/3 Probe" in ln for ln in lines)  # not run, so never shown as run
    end = next(ln for ln in lines if ln.startswith("╰─ "))
    assert end.startswith("╰─ done · 1 ok · 1 failed · 1 skipped")


def test_start_lines():
    assert start_line(3, utf8=True, ordered=3) == "╭─ steps · 3"
    assert start_line(3, utf8=False, ordered=3) == "+- steps: 3 calls in order"
    assert start_line(4, 2, utf8=True, ordered=2) == "╭─ batch · 4 calls · 2 in parallel · 2 in order"
    assert start_line(4, 2, utf8=False, ordered=2) == "+- batch: 4 calls (2 run in parallel, 2 in order)"
    assert start_line(3, utf8=True) == "╭─ batch · 3 calls"  # unchanged without steps


# ------------------------------------------------------------------ the setting

def test_off_by_setting_no_tool_and_the_prompt_is_unchanged(tmp_path):
    agent, b, out = steps_agent(tmp_path, lambda tag: tag, [("Probe", {"tag": "a"})], native=True, steps=False)
    assert STEPS_TOOL_NAME not in agent.tools
    on, _, _ = steps_agent(tmp_path, lambda tag: tag, [("Probe", {"tag": "a"})], native=True, steps=True)
    assert [n for n in on.tools if n != STEPS_TOOL_NAME] == list(agent.tools) and list(on.tools)[-1] == STEPS_TOOL_NAME
    shell = agent.user_shell_offered()
    without = build_system_prompt(tmp_path, agent.tools, native=True, user_shell=shell)
    assert agent.history[0]["content"] == without and "Steps" not in without
    with_steps = build_system_prompt(tmp_path, on.tools, native=True, user_shell=shell)
    assert with_steps.endswith(STEPS_SECTION)
    assert with_steps[:-len(STEPS_SECTION)].replace(", Steps", "") == without  # only the name list and the section


def test_off_by_setting_a_steps_call_runs_nothing(tmp_path):
    ran = []
    agent, b, out = steps_agent(tmp_path, lambda tag: ran.append(tag) or tag, [steps(("Probe", {"tag": "1"}))],
                                native=True, steps=False)
    agent.run_turn("go")
    assert ran == [] and "unknown tool 'Steps'" in results(agent, True)[0]


def test_chat_mode_never_gets_steps(tmp_path):
    agent, b, out = make_fake(tmp_path, lambda m, kw, b: ("done", []), native=True, mode="chat", steps=True)
    assert STEPS_TOOL_NAME not in agent.tools


def test_setting_precedence_and_validation(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("SHH_HOME", str(home))
    project = tmp_path / "proj"
    (project / ".shh-code").mkdir(parents=True)
    assert settings.steps_enabled(project) is settings.STEPS_DEFAULT
    (home / "settings.json").write_text('{"steps": true}')
    assert settings.steps_enabled(project) is True and settings.steps_enabled(None) is True
    (project / ".shh-code" / "settings.json").write_text('{"steps": false}')
    assert settings.steps_enabled(project) is False  # the project file wins
    (home / "settings.json").write_text('{"steps": "yes"}')
    with pytest.raises(settings.SettingsError, match="steps must be true or false"):
        settings.steps_enabled(None)


def test_agent_default_is_off():
    import inspect

    assert inspect.signature(Agent).parameters["steps"].default is False


def test_an_emulated_sub_agent_can_call_steps(tmp_path):
    agent, b, out, prompts = make_script(tmp_path, {
        "go": [emu("Agent", description="one", prompt="job one"), "done"],
        "job one": [emu(STEPS_TOOL_NAME, steps=[{"tool": "Read", "arguments": {"path": "missing.txt"}},
                                                {"tool": "LS", "arguments": {}}]), "report"],
    }, native=False, steps=True)
    assert agent.run_turn("go").status == "done"
    sent = requests_of(b, "job one")[1][1]
    assert any("not run: step 1 failed (Read error" in str(m.get("content")) for m in sent)

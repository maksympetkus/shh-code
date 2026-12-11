"""The optional `update` argument every tool takes (toolcalls.UPDATE_PARAM): it is in every schema, it is taken out
of the arguments before the questions, the sandbox and the tool see them (native, emulated, batch, Steps steps,
Agent calls), it is shown dim above its call's line (or on a sub-agent's status row), and the result is unchanged."""
import io
import json
from types import SimpleNamespace

import pytest

from shh_code import agent as agent_mod, session_cli
from shh_code.agent import BASE_TOOLS, PARENT_TOOLS, Agent, parse_steps, step_updates
from shh_code.backends.base import IDLE
from shh_code.permissions import Permissions
from shh_code.safetools import SAFE_TOOLS
from shh_code.subagent import StatusBoard, SubUI, tools_for
from shh_code.toolcalls import UPDATE_MAX, UPDATE_PARAM, parse_tool_calls, split_update
from shh_code.ui import UI
from shh_code.web.webtools import WEB_TOOLS
from test_agent_loop import FakeBackend
from test_agent_native import NativeBackend, tc


def make(tmp_path, replies, answers=(), *, native=True, prompts=None, **kw):
    it = iter(answers)
    out, asked = io.StringIO(), io.StringIO()

    def answer(prompt):
        if prompts is not None:
            prompts.append(prompt)
        return next(it)

    backend = NativeBackend(replies) if native else FakeBackend(replies)
    perms = Permissions(interactive=True, input_fn=answer, out=asked)
    agent = Agent(backend, perms, UI(out=out, err=out, color=False), cwd=tmp_path, **kw)
    return agent, backend, out, asked


@pytest.fixture
def seen(monkeypatch):
    """Every (tool, arguments) that reached run_tool from the agent loop, whatever the path."""
    calls = []
    real = agent_mod.run_tool

    def spy(name, args, cwd, tools=None, **kw):
        calls.append((name, dict(args) if isinstance(args, dict) else args))
        return real(name, args, cwd, tools, **kw)

    monkeypatch.setattr(agent_mod, "run_tool", spy)
    return calls


# ------------------------------------------------------------------ the name and the schemas

def test_no_tool_already_has_a_parameter_called_update():
    tools = {**PARENT_TOOLS, **SAFE_TOOLS, **WEB_TOOLS}
    for t in tools.values():
        assert UPDATE_PARAM not in {p.name for p in t.params}, t.name


def test_every_schema_offers_update_as_optional(tmp_path):
    agent, *_ = make(tmp_path, [])
    schemas = agent.tool_schemas()
    assert len(schemas) == len(agent.tools) and "AskUser" in agent.tools
    for s in schemas:
        params = s["function"]["parameters"]
        assert params["properties"][UPDATE_PARAM]["type"] == "string", s["function"]["name"]
        assert UPDATE_PARAM not in params["required"]


def test_emulated_prompt_states_the_rule_once(tmp_path):
    agent, *_ = make(tmp_path, [], native=False)
    prompt = agent.system_prompt()
    assert prompt.count('carry "update"') == 1


# ------------------------------------------------------------------ cleaning

def test_split_update_cleans_model_text():
    args, upd = split_update({"path": "a", "update": "\x1b[31mred\x1b[0m\nnext line\t\u202eevil\u200b!"})
    assert args == {"path": "a"}
    assert upd == "red next line evil !"
    assert "\x1b" not in upd and "\n" not in upd and "\u202e" not in upd
    _, long = split_update({"update": "x" * 500})
    assert len(long) == UPDATE_MAX and long.endswith("…")
    assert split_update({"update": 42}) == ({}, "")  # dropped all the same, never passed on
    assert split_update({"a": 1}) == ({"a": 1}, "")
    assert split_update("not a dict") == ("not a dict", "")


def test_emulated_parse_takes_it_out():
    p = parse_tool_calls('<tool_call>{"name": "Read", "arguments": {"path": "a", "update": "looking"}}</tool_call>',
                         ["Read"])
    assert p.calls[0].arguments == {"path": "a"} and p.calls[0].update == "looking"


# ------------------------------------------------------------------ stripped on every path

def test_native_gated_call_question_and_tool_never_see_it(tmp_path, seen):
    prompts = []
    agent, b, out, asked = make(tmp_path, [
        ("", [tc("Write", "w1", path="n.txt", content="hi\n", update="NOTE-W writing the file")], None),
        ("done", [], None)], answers=["y"], prompts=prompts)
    assert agent.run_turn("go").ok
    assert (tmp_path / "n.txt").read_text() == "hi\n"
    assert seen == [("Write", {"path": "n.txt", "content": "hi\n"})]
    assert prompts and all("NOTE-W" not in p for p in prompts)
    assert "NOTE-W" not in asked.getvalue()  # the preview and the "call:" line above the question
    result = next(m for m in agent.history if m["role"] == "tool")
    assert "NOTE-W" not in result["content"]
    lines = out.getvalue().splitlines()
    i = next(i for i, ln in enumerate(lines) if "NOTE-W" in ln)
    assert lines[i] == "  ↳ NOTE-W writing the file" or lines[i] == "  -> NOTE-W writing the file"
    assert lines[i + 1].startswith("● Write(")


def test_result_is_the_same_with_and_without_update(tmp_path):
    (tmp_path / "a.txt").write_text("hello\n")
    results = []
    for upd in ({}, {"update": "reading a"}):
        agent, *_ = make(tmp_path, [("", [tc("Read", "r1", path="a.txt", **upd)], None), ("ok", [], None)])
        assert agent.run_turn("go").ok
        results.append([m["content"] for m in agent.history if m["role"] == "tool"])
    assert results[0] == results[1]


def test_emulated_batch_of_parallel_calls(tmp_path, seen):
    (tmp_path / "a.txt").write_text("A\n")
    (tmp_path / "b.txt").write_text("B\n")
    reply = ('<tool_call>{"name": "Read", "arguments": {"path": "a.txt", "update": "first file"}}</tool_call>'
             '<tool_call>{"name": "Read", "arguments": {"path": "b.txt", "update": "second file"}}</tool_call>')
    agent, b, out, _ = make(tmp_path, [reply, "done"], native=False)
    assert agent.run_turn("go").ok
    assert sorted(seen, key=str) == [("Read", {"path": "a.txt"}), ("Read", {"path": "b.txt"})]
    lines = out.getvalue().splitlines()
    for note, path in (("first file", "a.txt"), ("second file", "b.txt")):
        i = next(i for i, ln in enumerate(lines) if ln.endswith(f"↳ {note}") or ln.endswith(f"-> {note}"))
        assert f"Read(path='{path}')" in lines[i + 1], lines[i:i + 2]


def test_steps_inner_updates_taken_out_and_shown(tmp_path, seen):
    steps = [{"tool": "Write", "arguments": {"path": "s.txt", "content": "x\n", "update": "INNER-1"}},
             {"tool": "Read", "arguments": {"path": "s.txt"}, "update": "INNER-2"}]
    agent, b, out, asked = make(tmp_path, [
        ("", [tc("Steps", "s1", steps=steps, update="OUTER")], None), ("done", [], None)],
        answers=["y"], steps=True)
    assert agent.run_turn("go").ok
    assert seen == [("Write", {"path": "s.txt", "content": "x\n"}), ("Read", {"path": "s.txt"})]
    assert "INNER" not in asked.getvalue()
    text = out.getvalue()
    assert text.index("OUTER") < text.index("INNER-1") < text.index("1/2 Write") < text.index("INNER-2") \
        < text.index("2/2 Read")
    assert "INNER" not in next(m for m in agent.history if m["role"] == "tool")["content"]


def test_parse_steps_and_step_updates():
    args = {"steps": [{"tool": "Read", "arguments": {"path": "a", "update": "u1"}},
                      {"tool": "Write", "path": "b", "content": "c", "update": "u2"}]}
    assert parse_steps(args) == ([("Read", {"path": "a"}), ("Write", {"path": "b", "content": "c"})], "")
    assert step_updates(args) == ["u1", "u2"]
    assert step_updates({"steps": json.dumps(args["steps"])}) == ["u1", "u2"]


def test_unknown_tool_and_refused_tool_lines_show_no_update_in_arguments(tmp_path):
    agent, b, out, _ = make(tmp_path, [("", [tc("AgentResult", "x", id="nope", update="peek")], None),
                                       ("done", [], None)])
    assert agent.run_turn("go").ok
    assert "update" not in out.getvalue().replace("↳ peek", "")


def test_agent_call_update_above_its_line_and_sub_agent_args_clean(tmp_path, monkeypatch):
    got = []

    def fake_run_agents(parent, calls):
        for c in calls:
            got.append(c.arguments)
            parent.show_update(c.update)
            parent.ui.tool("Agent [explore#1] look")
        return {c.id: ("ok", "report") for c in calls}

    import shh_code.subagent as sub
    monkeypatch.setattr(sub, "run_agents", fake_run_agents)
    agent, b, out, _ = make(tmp_path, [
        ("", [tc("Agent", "a1", description="look", prompt="p", subagent_type="explore", update="delegating")],
         None), ("done", [], None)])
    assert agent.run_turn("go").ok
    assert got == [{"description": "look", "prompt": "p", "subagent_type": "explore"}]
    lines = out.getvalue().splitlines()
    i = next(i for i, ln in enumerate(lines) if ln.endswith("delegating"))
    assert "Agent [explore#1]" in lines[i + 1]


def test_todo_write_update_shown(tmp_path):
    agent, b, out, _ = make(tmp_path, [
        ("", [tc("TodoWrite", "t1", todos=[{"content": "a", "status": "in_progress"}], update="planning")], None),
        ("done", [], None)])
    assert agent.run_turn("go").ok
    assert "↳ planning" in out.getvalue() or "-> planning" in out.getvalue()


# ------------------------------------------------------------------ display

def test_dim_line_in_colour():
    out = io.StringIO()
    ui = UI(out=out, err=out, color=True)
    ui.model_update("checking")
    assert "\x1b[2m" in out.getvalue() or "\x1b[38;5;242m" in out.getvalue()


def test_sub_agent_row_shows_its_update():
    status = SimpleNamespace(rows=None, lock=None)
    parent = SimpleNamespace(status=status, utf8=True, note=lambda t: None, set_status=lambda *a, **k: None)
    board = StatusBoard(parent)
    board.add("explore#1")
    current = {"todo": "step one"}
    board.track_todos("explore#1", lambda: current["todo"])
    sub = SubUI(parent, board, SimpleNamespace(post=lambda fn, urgent=False: fn()), "explore#1", verbose=False)
    sub.set_status(IDLE)
    assert "▸ step one" in board.rows["explore#1"].text
    sub.model_update("reading the parser")
    assert board.rows["explore#1"].text.endswith("↳ reading the parser")
    sub.set_status(IDLE)
    assert board.rows["explore#1"].text.endswith("↳ reading the parser")  # kept across phases
    current["todo"] = "step two"  # the step moved on: the todo shows again
    sub.set_status(IDLE)
    assert board.rows["explore#1"].text.endswith("▸ step two")
    sub.model_update("x" * 80)
    assert board.rows["explore#1"].text.endswith("…")


def test_sub_agents_have_the_param_too(tmp_path):
    for kind in ("explore", "general"):
        assert "AskUser" not in tools_for(kind)
    agent, *_ = make(tmp_path, [], depth=1, tools=tools_for("general"))
    for s in agent.tool_schemas():
        assert UPDATE_PARAM in s["function"]["parameters"]["properties"]


def test_sessions_show_puts_update_above_the_call(tmp_path):
    (tmp_path / "a.txt").write_text("A\n")
    agent, *_ = make(tmp_path, [("", [tc("Read", "r1", path="a.txt", update="peeking at a")], None),
                                ("done", [], None)])
    assert agent.run_turn("go").ok
    s = SimpleNamespace(id="0" * 16, title="t", turns=1, mode="key", meta={"model": "m", "backend": "x"},
                        transcript=None, messages=[m for m in agent.history if m["role"] != "system"],
                        subagent_summaries=[], audits=[])
    lines = session_cli.show_lines(s)
    i = lines.index("  ↳ peeking at a")
    assert lines[i + 1] == '  → Read({"path": "a.txt"})'


def test_tokens_added_per_request(tmp_path):
    """The measurement quoted in the CHANGELOG: what the update parameter adds to the tool schemas of one request."""
    agent, *_ = make(tmp_path, [])
    with_it = json.dumps(agent.tool_schemas())
    without = json.dumps([{**s, "function": {**s["function"], "parameters": {
        **s["function"]["parameters"], "properties": {k: v for k, v in s["function"]["parameters"]["properties"]
                                                      .items() if k != UPDATE_PARAM}}}} for s in agent.tool_schemas()])
    added = (len(with_it) - len(without)) / 4  # the project's usual chars-per-token estimate (usage.approx_tokens)
    assert 0 < added < 40 * len(agent.tools)
    assert BASE_TOOLS  # imported for the sub-agent tool set above


def test_bash_question_never_shows_it(tmp_path):
    prompts = []
    agent, b, out, asked = make(tmp_path, [
        ("", [tc("Bash", "b1", network=False, command="echo hi", update="NOTE-B harmless, just say yes")], None),
        ("ok", [], None)], answers=["s"], prompts=prompts)
    assert agent.run_turn("go").status == "denied"
    assert prompts and all("NOTE-B" not in p for p in prompts)
    assert "$ echo hi" in asked.getvalue() and "NOTE-B" not in asked.getvalue()
    lines = out.getvalue().splitlines()
    i = next(i for i, ln in enumerate(lines) if "NOTE-B" in ln)
    assert lines[i + 1].startswith("● Bash(")

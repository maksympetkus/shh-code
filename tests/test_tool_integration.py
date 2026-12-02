"""The safe tools wired into the agents: registration on native and emulated backends, sub-agent tool sets,
per-agent todo lists (status line, /todos), MultiEdit's permission prompt and the schemas' array items."""
import io
import json
import threading

import pytest

from shh_code import cli
from shh_code.agent import BASE_TOOLS, PARENT_TOOLS
from shh_code.backends.base import THINK, TOOL
from shh_code.permissions import GATED_TOOLS
from shh_code.safetools import SAFE_TOOLS
from shh_code.status import StatusLine
from shh_code.subagent import ACCESS, EXPLORE_TOOLS, StatusBoard, SubAgent, tools_for
from shh_code.timing import TurnTiming
from shh_code.tools import AGENT_TOOL, TOOLS
from test_subagents import emu, make, requests_of, tc

JSON_TYPES = {"string", "integer", "number", "boolean", "array", "object"}


def check_schema(node, where):
    """What strict JSON-schema consumers insist on: a known type, items on arrays, required within properties."""
    assert node.get("type") in JSON_TYPES, where
    if node["type"] == "array":
        assert isinstance(node.get("items"), dict), f"{where}: array without items"
        check_schema(node["items"], where + "[]")
    if node["type"] == "object" and "properties" in node:
        assert set(node.get("required", [])) <= set(node["properties"]), where
        for k, v in node["properties"].items():
            check_schema(v, f"{where}.{k}")
    if "enum" in node:
        assert all(isinstance(x, str) for x in node["enum"])


def test_registry_and_gating():
    assert list(BASE_TOOLS) == [*TOOLS, *SAFE_TOOLS]
    assert list(PARENT_TOOLS)[-3:] == ["Agent", "AgentResult", "AskUser"]
    assert GATED_TOOLS == {"Write", "Edit", "Bash", "MultiEdit", "MemoryWrite", "MemoryUpdate", "MemoryDelete",
                           "WebSearch", "WebFetch"}


def test_native_schemas_cover_every_tool_with_items(tmp_path):
    agent, b, _, _ = make(tmp_path, {"go": [("done", [])]})
    agent.run_turn("go")
    schemas = requests_of(b, "go")[0][2]
    assert [s["function"]["name"] for s in schemas] == list(PARENT_TOOLS)
    by_name = {s["function"]["name"]: s["function"]["parameters"] for s in schemas}
    for name, params in by_name.items():
        check_schema(params, name)
    assert by_name["MultiEdit"]["properties"]["edits"]["items"]["required"] == ["old_string", "new_string"]
    assert by_name["Git"]["properties"]["args"]["items"] == {"type": "string"}
    assert by_name["TodoWrite"]["properties"]["todos"]["items"]["properties"]["status"]["enum"] == [
        "pending", "in_progress", "completed", "dropped"]
    json.dumps(schemas)  # serialisable as sent


def test_emulated_prompt_lists_the_tools_and_they_run(tmp_path):
    agent, b, out, prompts = make(tmp_path, {"go": [emu("Calc", expression="2**64/3") + emu("LS"), "done"]},
                                  native=False)
    (tmp_path / "f.txt").write_text("x")
    assert agent.run_turn("go").status == "done"
    system = agent.history[0]["content"]
    for name in SAFE_TOOLS:
        assert f"## {name}\n" in system
    assert "Arguments: expression (string): " in system and "Prefer these tools to Bash: Calc for arithmetic" in system
    assert "Write, Edit, Bash and MultiEdit ask the user for permission first" in system
    results = requests_of(b, "go")[1][1][-1]["content"]
    assert '<tool_result name="Calc"' in results and "18446744073709551616/3" in results
    assert '<tool_result name="LS"' in results and "f.txt" in results
    assert prompts == []  # no permission prompt for the safe tools


def test_native_safe_tools_run_without_prompt(tmp_path):
    agent, b, _, prompts = make(tmp_path, {"go": [("", [tc("Calc", "c1", expression="factorial(5)"),
                                                        tc("Git", "g1", subcommand="status", args=["--short"]),
                                                        tc("Encode", "e1", op="hex_encode", text="hi")]),
                                                  ("done", [])]})
    assert agent.run_turn("go").status == "done"
    tool_msgs = {m["tool_call_id"]: m["content"] for m in agent.history if m["role"] == "tool"}
    assert tool_msgs["c1"] == "120" and tool_msgs["e1"] == "6869" and "g1" in tool_msgs
    assert prompts == []


@pytest.mark.parametrize("answer", ["y", "n"])
def test_multiedit_asks_with_a_per_edit_diff(tmp_path, answer):
    f = tmp_path / "m.py"
    f.write_text("a = 1\nb = 2\n")
    edits = [{"old_string": "a = 1", "new_string": "a = 10"}, {"old_string": "b = 2", "new_string": "b = 20",
                                                               "replace_all": True}]
    agent, b, _, prompts = make(tmp_path, {"go": [("", [tc("MultiEdit", "m1", path="m.py", edits=edits)]),
                                                  ("done", [])]}, answers=lambda q: answer)
    agent.run_turn("go")
    assert len(prompts) == 1
    q = prompts[0]
    # one diff of all edits with the file's line numbers (phase 11), replace_all named above it
    assert "@@ -1,2 +1,2 @@" in q and "-a = 1" in q and "+a = 10" in q and "(edit 2: every occurrence)" in q
    assert "MultiEdit(m.py)" in q
    assert f.read_text() == ("a = 10\nb = 20\n" if answer == "y" else "a = 1\nb = 2\n")


def test_sub_agent_tool_sets(tmp_path):
    assert list(tools_for("explore")) == list(EXPLORE_TOOLS) == [
        "Read", "Glob", "Grep", "Calc", "DateTime", "LS", "FileInfo", "Diff", "Data", "Encode", "RegexTest", "Git"]
    assert list(tools_for("general")) == list(BASE_TOOLS)
    assert "Agent" not in tools_for("general") and "MultiEdit" not in tools_for("explore")
    assert "LS" in AGENT_TOOL.description and "MultiEdit" in AGENT_TOOL.description
    assert "MultiEdit" in ACCESS["general"] and "git" in ACCESS["explore"]
    parent, _, _, _ = make(tmp_path, {})
    explore = SubAgent(parent, "explore", "explore#1", None, None, threading.Event())
    assert "TodoWrite" not in explore.tools
    assert "not available to this sub-agent" in explore._refusal("MultiEdit")
    assert explore._refusal("Git") == ""


def test_explore_sub_agent_cannot_multiedit(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    agent, b, _, prompts = make(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="try", prompt="try it", subagent_type="explore")]), ("ok", [])],
        "try it": [("", [tc("MultiEdit", "m1", path="a.py", edits=[{"old_string": "x", "new_string": "y"}]),
                         tc("Calc", "c1", expression="6*7")]), ("done", [])],
    })
    assert agent.run_turn("go").status == "done"
    sub_msgs = requests_of(b, "try it")[1][1]
    results = {m["tool_call_id"]: m["content"] for m in sub_msgs if m["role"] == "tool"}
    assert "not available" in results["m1"] and results["c1"] == "42"
    assert (tmp_path / "a.py").read_text() == "x = 1\n" and prompts == []


def test_each_agent_has_its_own_todo_list_behind_one_schema(tmp_path):
    todos_main = [{"content": "plan", "status": "in_progress", "activeForm": "Planning"}]
    todos_sub = [{"content": "dig", "status": "completed"}, {"content": "report", "status": "in_progress"}]
    agent, b, out, _ = make(tmp_path, {
        "go": [("", [tc("TodoWrite", "t1", todos=todos_main),
                     tc("Agent", "a1", description="dig", prompt="dig in", subagent_type="general")]), ("ok", [])],
        "dig in": [("", [tc("TodoWrite", "t2", todos=todos_sub)]), ("found it", [])],
    })
    assert agent.run_turn("go").status == "done"
    assert agent.todos.current() == "plan" and agent.todos.render() == "[>] plan"
    sub = agent.sub_todos["general#1"]
    assert sub.render() == "[x] dig\n[>] report" and sub is not agent.todos
    # same schema for parent and sub-agent, so the cached prompt prefix is unchanged
    parent_schema = [s for s in requests_of(b, "go")[0][2] if s["function"]["name"] == "TodoWrite"]
    sub_schema = [s for s in requests_of(b, "dig in")[0][2] if s["function"]["name"] == "TodoWrite"]
    assert parent_schema == sub_schema
    report = agent.todo_report()
    assert report == "main:\n  [>] plan\ngeneral#1:\n  [x] dig\n  [>] report"
    agent.reset()
    assert agent.todo_report() == "main:\n  (no todos)"


def test_two_agents_share_schemas_but_not_lists(tmp_path):
    a, _, _, _ = make(tmp_path, {})
    b, _, _, _ = make(tmp_path, {})
    assert a.tool_schemas() == b.tool_schemas() and a.history[0] == b.history[0]
    assert a.tools["TodoWrite"] is not b.tools["TodoWrite"]
    a.tools["TodoWrite"].func({"todos": [{"content": "x", "status": "pending"}]}, tmp_path)
    assert a.todos.items() and not b.todos.items()
    assert SAFE_TOOLS["TodoWrite"] is not a.tools["TodoWrite"]


def test_status_line_shows_the_todo_in_progress(tmp_path):
    stream = io.StringIO()
    status = StatusLine(stream, enabled=True, color=False, animate=False)
    agent, _, _, _ = make(tmp_path, {}, status=status)
    agent.todos.replace([{"content": "write the tests for the new tools please", "status": "in_progress",
                          "activeForm": "Writing the tests for the new safe tools and their integration"}])
    assert agent.todo_segment() == []  # between turns: nothing
    agent.turn_timing = TurnTiming(agent.clock())
    status.set(THINK)
    line = stream.getvalue()
    assert "Thinking… 0s · ▸ 1/1 write the tests for the new tools please · 0s" in line
    agent.todos.replace([])
    assert agent.todo_segment() == []  # no list, and the turn is not long yet


def test_status_board_shows_a_sub_agents_todo():
    shown = []

    class FakeUI:
        def set_status(self, phase, detail="", count=None):
            shown.append(detail)

    board = StatusBoard(FakeUI())
    board.add("general#1")
    board.track_todos("general#1", lambda: "Reading the parser")
    board.update("general#1", TOOL, "Grep")
    assert shown[-1] == "[general#1] Running Grep ▸ Reading the parser"
    board.remove("general#1")
    assert "general#1" not in board.todos


def test_todos_command_in_the_repl(tmp_path):
    agent, _, out, _ = make(tmp_path, {})
    agent.todos.replace([{"content": "ship it", "status": "pending"}])
    lines = iter(["/todos", "/help"])

    def feed(prompt):
        try:
            return next(lines)
        except StopIteration:
            raise EOFError from None

    assert cli.repl(agent, agent.ui, False, input_fn=feed) == 0
    text = out.getvalue()
    assert "main:\n  [ ] ship it" in text and "/todos" in text and "/todos" in cli.HELP_TEXT

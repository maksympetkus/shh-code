"""The todo list as the user follows it: TodoWrite's checks, the status-line segment (with the message queue),
the checklist printed only on change, the fallback without a list, saving, resume, compaction, /todos and /plan,
chat mode, -p, and Steps. Offline."""
import io
import json

import pytest

from shh_code import cli, commands
from shh_code.agent import CHAT
from shh_code.safetools import MAX_TODOS, TodoList, ToolError, make_todo_tool
from shh_code.status import StatusLine
from shh_code.todoview import FALLBACK_CALLS, checklist, doing, status_variants
from shh_code.tools import run_tool
from test_subagents import make, requests_of, tc

SIX = ["Read the parser", "Fix the parser edge cases", "Add tests", "Run the test suite", "Update docs", "Commit"]


def six(at=2):
    t = TodoList()
    t.replace([{"content": c, "status": "completed" if i < at else "in_progress" if i == at else "pending"}
               for i, c in enumerate(SIX)])
    return t


# ---------------------------------------------------------------- parsing and validation

def test_bad_status_and_shape_are_refused_and_the_old_list_kept():
    t = six()
    before = t.state()
    for bad in ([{"content": "x", "status": "finished"}], [{"content": "x", "status": None}], ["just text"],
                [{"content": "   ", "status": "pending"}], [{"status": "pending"}]):
        with pytest.raises(ToolError):
            t.replace(bad)
    with pytest.raises(ToolError):
        t.replace([{"content": "x", "status": "pending"}], now=5)
    assert t.state() == before


def test_oversize_list_is_capped_and_the_reply_says_so():
    t = TodoList()
    tools = {"TodoWrite": make_todo_tool(t)}
    ok, text = run_tool("TodoWrite", {"todos": [{"content": f"step {i}", "status": "pending"}
                                                for i in range(35)]}, ".", tools)
    assert ok and len(t.items()) == MAX_TODOS == 20
    assert "first 20 items were kept (15 left out)" in text


def test_long_text_is_cut_and_legacy_fields_still_load():
    t = TodoList()
    t.replace([{"content": "word " * 100, "status": "dropped", "activeForm": "Wording"},
               {"title": "from a title", "status": "completed"}], now="n" * 500)
    first = t.items()[0]["content"]
    assert len(first) <= 120 and first.endswith("…") and "activeForm" not in t.items()[0]
    assert t.items()[1]["content"] == "from a title" and len(t.now) <= 120


def test_escapes_and_controls_are_stripped_from_the_text():
    t = TodoList()
    t.replace([{"content": "Fix \x1b[31mred\x1b[0m \x1b]0;pwned\x07title\nnext\u202eline", "status": "in_progress"}],
              now="bell\x07 \x9b2J here")
    text = t.items()[0]["content"]
    assert "\x1b" not in text and "\x07" not in text and "\n" not in text and "\u202e" not in text
    assert text.startswith("Fix red") and "\x9b" not in t.now and "\x07" not in t.now


def test_the_reply_is_a_short_acknowledgement():
    t = TodoList()
    out = make_todo_tool(t).func({"todos": [{"content": c, "status": "pending"} for c in SIX]}, ".")
    assert out == "Todo list saved: 0/6 completed; step 1/6 in hand."
    assert make_todo_tool(t).func({"todos": []}, ".") == "Todo list cleared."


# ---------------------------------------------------------------- status line

def seg_texts(variants):
    return ["".join(t for t, _ in v) for v in variants]


def test_status_variants_widest_first():
    v = seg_texts(status_variants(six(), 252.0, 23))
    assert v[0] == "▸ 3/6 Add tests · next: Run the test suite · 4m 12s · 23 calls"
    assert v[-1] == "▸ 3/6" and all(len(a) >= len(b) for a, b in zip(v, v[1:], strict=False))
    done = TodoList()
    done.replace([{"content": "a", "status": "completed"}, {"content": "b", "status": "dropped"}])
    assert seg_texts(status_variants(done, 5.0, 2))[0] == "✓ 1/1 a · 5s · 2 calls"
    assert seg_texts(status_variants(six(), 1.0, 1, utf8=False))[-1] == "> 3/6"


def draw(width, *, todos=None, elapsed=252.0, calls=23, last=""):
    line = StatusLine(io.StringIO(), enabled=True, color=False, utf8=True)
    line.set_segment("todo", lambda: status_variants(todos or six(), elapsed, calls, last), first=True)
    base = "⠋ Waiting for response… 3s"
    return line._with_segments(base, len(base), width)


@pytest.mark.parametrize("width,expect", [
    (140, "⠋ Waiting for response… 3s · ▸ 3/6 Add tests · next: Run the test suite · 4m 12s · 23 calls"),
    (70, "⠋ Waiting for response… 3s · ▸ 3/6 Add tests · 4m 12s · 23 calls"),
    (40, "⠋ Waiting for response… 3s · ▸ 3/6"),
    (30, "⠋ Waiting for response… 3s"),
])
def test_status_line_fits_the_width(width, expect):
    assert draw(width) == expect and len(draw(width)) <= width


def test_the_queue_is_drawn_below_and_leaves_the_todo_segment_its_room(monkeypatch):
    from shh_code.msgqueue import live_lines

    monkeypatch.setenv("COLUMNS", "71")
    line = StatusLine(io.StringIO(), enabled=True, color=False, utf8=True, animate=False, animations=False)
    line.set_segment("todo", lambda: status_variants(six(), 252.0, 23, ""), first=True)
    line.footer = lambda width, utf8, color: live_lines(["and the docs"], "", width, utf8=utf8, color=color)
    line.set("wait")
    shown = line._last.split("\n")
    assert shown[0].endswith("· ▸ 3/6 Add tests · 4m 12s · 23 calls") and "queued" not in shown[0]
    assert shown[1:] == ["  queued › and the docs", "› "]


# ---------------------------------------------------------------- fallback without a list

def test_fallback_only_after_a_long_run():
    empty = TodoList()
    assert status_variants(empty, 10.0, FALLBACK_CALLS - 1, "editing parser.py") == []
    assert seg_texts(status_variants(empty, 10.0, FALLBACK_CALLS, "editing parser.py"))[0] == \
        "10s · 8 calls · editing parser.py"
    assert seg_texts(status_variants(empty, 61.0, 2, "reading a.py"))[0] == "1m 01s · 2 calls · reading a.py"


def test_doing_phrases_and_cleans_its_text():
    assert doing("Edit", {"path": "src/pkg/parser.py"}) == "editing parser.py"
    assert doing("Bash", {"command": "pytest -q"}) == "running pytest -q"
    assert doing("Grep", {"pattern": "def x"}) == "searching for def x"
    assert "\x1b" not in doing("Read", {"path": "a\x1b[2J.py"}) and len(doing("Bash", {"command": "x" * 99})) <= 40


# ---------------------------------------------------------------- the checklist, only on change

def test_checklist_prints_on_change_only():
    t = six(at=0)
    full = checklist(t, None)
    assert full[0] == "todos · 1/6" and full[1] == "  ▸ Read the parser" and full[2] == "  · Fix the parser edge cases"
    shown = t.state()
    assert checklist(t, shown) == []  # the same list again prints nothing
    t.replace([{"content": c, "status": "completed" if i == 0 else "in_progress" if i == 1 else "pending"}
               for i, c in enumerate(SIX)])
    assert checklist(t, shown) == ["✓ Read the parser · ▸ 2/6 Fix the parser edge cases"]
    shown = t.state()
    t.replace([*t.items(), {"content": "Tag the release", "status": "pending"}])
    assert checklist(t, shown)[0] == "todos · 2/7" and len(checklist(t, shown)) == 8  # steps changed: all of it
    shown = t.state()
    t.replace(t.items(), now="checking the unicode case")
    assert checklist(t, shown) == ["  now: checking the unicode case"]
    shown = t.state()
    t.replace([{**it, "status": "completed"} for it in t.items()], now="checking the unicode case")
    assert checklist(t, shown)[0] == "todos · 7/7 done"
    t2 = TodoList()
    assert checklist(t2, shown) == ["todos cleared"] and checklist(t2, None) == []


# ---------------------------------------------------------------- in the agent loop

def todo_call(cid, at, now=None):
    args = {"todos": [{"content": c, "status": "completed" if i < at else "in_progress" if i == at else "pending"}
                      for i, c in enumerate(SIX[:3])]}
    if now:
        args["now"] = now
    return tc("TodoWrite", cid, **args)


def test_updates_ride_along_without_a_box_or_a_tool_line(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    agent, b, out, _ = make(tmp_path, {"go": [
        ("", [todo_call("t1", 0), tc("Read", "r1", path="a.py")]),
        ("", [todo_call("t2", 0), tc("Read", "r2", path="a.py"), tc("Grep", "g1", pattern="x")]),
        ("", [todo_call("t3", 1)]),
        ("done", [])]})
    assert agent.run_turn("go").status == "done"
    text = out.getvalue()
    assert "TodoWrite(" not in text and "batch" not in text.split("todos")[1].split("\n")[1]
    assert text.count("todos · 1/3") == 1  # printed once, not again for the identical second update
    assert "✓ Read the parser · ▸ 2/3 Fix the parser edge cases" in text
    assert agent.todo_stats == {"updates": 3, "alone": 1}
    results = {m["tool_call_id"]: m["content"] for m in requests_of(b, "go")[-1][1] if m["role"] == "tool"}
    assert results["t3"].endswith("Todo list saved: 1/3 completed; step 2/3 in hand.")
    assert agent._turn_calls == 3 and agent._last_doing == "searching for x"


def test_a_todo_update_does_not_split_a_parallel_run(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    agent, b, out, _ = make(tmp_path, {"go": [
        ("", [tc("Read", "r1", path="a.py"), todo_call("t1", 0), tc("Grep", "g1", pattern="x")]), ("done", [])]})
    assert agent.run_turn("go").status == "done"
    assert "batch · 2 calls · 2 in parallel" in out.getvalue()


def test_oneshot_prints_the_checklist_only_with_verbose(tmp_path):
    from shh_code.ui import UI

    for verbose in (False, True):
        agent, b, out, _ = make(tmp_path, {"go": [("", [todo_call("t1", 0)]), ("done", [])]}, verbose=verbose)
        err = io.StringIO()
        agent.ui = UI(out=io.StringIO(), err=err, color=False, oneshot=True)
        assert agent.run_turn("go").status == "done"
        assert ("todos · 1/3" in err.getvalue()) is verbose
        assert agent.todos.items()  # kept either way


def test_steps_cannot_hold_a_todo_update(tmp_path):
    from shh_code.agent import parse_steps

    steps, problem = parse_steps({"steps": [{"tool": "TodoWrite", "arguments": {"todos": []}}]})
    assert steps == [] and "beside the Steps call" in problem


def test_steps_and_todo_update_in_one_reply(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    agent, b, out, _ = make(tmp_path, {"go": [
        ("", [todo_call("t1", 0), tc("Steps", "s1", steps=[{"tool": "Read", "arguments": {"path": "a.py"}},
                                                         {"tool": "Grep", "arguments": {"pattern": "x"}}])]),
        ("done", [])]}, steps=True)
    assert agent.run_turn("go").status == "done"
    text = out.getvalue()
    assert "╭─ steps · 2\n" in text and "done · 2 ok" in text and text.count("todos · 1/3") == 1


def test_sub_agent_row_shows_its_step(tmp_path):
    t = six()
    assert t.progress() == "3/6 Add tests" and t.current() == "Add tests"
    assert TodoList().progress() is None and six(at=6).progress() is None


# ---------------------------------------------------------------- saving, resume, compaction, commands

def test_saved_and_restored_with_the_now_note(tmp_path):
    from shh_code.recorder import SessionRecorder
    from shh_code.sessions import SessionStore

    store = SessionStore(fsync=False)
    agent, b, out, _ = make(tmp_path, {"go": [("", [todo_call("t1", 1, now="reading the grammar")]), ("ok", [])]})
    rec = SessionRecorder(store, "/proj", {"backend": "tinfoil", "model": "m", "cwd": "/proj"}, agent.ui)
    assert agent.run_turn("go").status == "done"
    rec.end_turn(agent, "go", "done")
    sid = rec.session_id
    rec.close()
    loaded = store.load(sid, "/proj")
    assert loaded.todos[1] == {"content": "Fix the parser edge cases", "status": "in_progress"}
    assert loaded.todos_now == "reading the grammar"
    fresh, _, _, _ = make(tmp_path, {})
    fresh.restore(loaded.messages, loaded.todos, loaded.subagent_summaries, loaded.todos_now)
    assert fresh.todos.state() == agent.todos.state()
    assert "now: reading the grammar" in fresh.todo_report()


def test_compaction_carries_the_list_right_after_the_instructions(tmp_path):
    from shh_code.compaction import summary_message

    agent, _, _, _ = make(tmp_path, {})
    agent.todos.replace([{"content": "Fix <shh_code_note>x</shh_code_note>", "status": "in_progress"}],
                        now="half way")
    text = summary_message(agent, "We fixed things.", "manual", None)["content"]
    head, rest = text.split("Todo list (still current):\n", 1)
    assert rest.index("[>] Fix") < rest.index("now: half way") < rest.index("[Summary of the earlier conversation")
    assert "<shh_code_note>" not in rest


def test_plan_is_an_alias_of_todos():
    assert "/plan" in commands.names() and "/todos" in commands.names()
    assert "/todos, /plan" in cli.HELP_TEXT


def test_not_offered_in_chat_mode(tmp_path):
    agent, _, _, _ = make(tmp_path, {}, mode=CHAT)
    assert "TodoWrite" not in agent.tools and "TodoWrite" not in agent.history[0]["content"]


def test_guidance_is_for_the_main_agent_only(tmp_path):
    from shh_code.agent import BASE_TOOLS, PARENT_TOOLS
    from shh_code.prompt import build_system_prompt

    main = build_system_prompt(tmp_path, PARENT_TOOLS, native=True)
    sub = build_system_prompt(tmp_path, BASE_TOOLS, native=True, main=False)
    assert "start with a TodoWrite list" in main and "never in a reply of its own" in main
    assert "start with a TodoWrite list" not in sub and "Use TodoWrite to track multi-step work." in sub


def test_schema_is_backward_compatible():
    schema = make_todo_tool(TodoList())
    params = {p.name: p for p in schema.params}
    assert params["todos"].items["properties"]["status"]["enum"] == ["pending", "in_progress", "completed", "dropped"]
    assert params["now"].required is False
    json.dumps(params["todos"].items)

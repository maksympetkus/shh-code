"""AskUser (askuser.py): the main agent's question to the user, answered by a choice, free text, Esc or Ctrl-C;
at once without a terminal; asked even with --yes; refused as a step, beside other calls and for sub-agents."""
import io
import json
from types import SimpleNamespace

import pytest

from shh_code import compaction, historysearch
from shh_code.agent import Agent, parse_steps
from shh_code.askuser import ANSWER_MAX, DECLINED, NO_TERMINAL, QUESTION_MAX, SUB_AGENT, parse_ask
from shh_code.permissions import Permissions
from shh_code.subagent import tools_for
from shh_code.ui import UI
from test_agent_native import NativeBackend, tc


def make(tmp_path, replies, answers=(), *, interactive=True, auto_yes=False, oneshot=False, **kw):
    it = iter(answers)
    out, asked, prompts = io.StringIO(), io.StringIO(), []

    def answer(prompt):
        prompts.append(prompt)
        a = next(it)
        if isinstance(a, BaseException):
            raise a
        return a

    perms = Permissions(interactive=interactive, auto_yes=auto_yes, input_fn=answer, out=asked)
    agent = Agent(NativeBackend(replies), perms, UI(out=out, err=out, color=False, oneshot=oneshot), cwd=tmp_path,
                  **kw)
    return agent, out, asked, prompts


def ask(question="Which database should the tests use?", choices=None, cid="q1", **extra):
    args = {"question": question, **({"choices": choices} if choices is not None else {}), **extra}
    return tc("AskUser", cid, **args)


def result_of(agent, cid="q1"):
    return next(m["content"] for m in agent.history if m["role"] == "tool" and m["tool_call_id"] == cid)


def test_a_choice_by_number(tmp_path):
    agent, out, asked, prompts = make(tmp_path, [("", [ask(choices=["SQLite", "Postgres"])], None),
                                                 ("Using Postgres.", [], None)], answers=["2"])
    r = agent.run_turn("set up the tests")
    assert r.ok and r.text == "Using Postgres."
    assert result_of(agent) == "The user chose option 2: Postgres"
    shown = asked.getvalue()
    assert "The model asks you:" in shown and "  1) SQLite" in shown and "  2) Postgres" in shown
    assert prompts == ["Your answer (1-2, or type your own; Esc skips): "]


def test_free_text_and_a_choice_typed_out(tmp_path):
    agent, *_ = make(tmp_path, [("", [ask(choices=["SQLite", "Postgres"])], None), ("ok", [], None),
                                ("", [ask(cid="q2")], None), ("ok", [], None)],
                     answers=["  an in-memory fake, please  ", "sqlite"])
    assert agent.run_turn("go").ok
    assert result_of(agent) == "The user answered: an in-memory fake, please"
    assert agent.run_turn("again").ok
    assert result_of(agent, "q2") == "The user answered: sqlite"  # no choices on this one: plain text


def test_choice_text_matches_case_insensitively(tmp_path):
    agent, *_ = make(tmp_path, [("", [ask(choices=["SQLite", "Postgres"])], None), ("ok", [], None)],
                     answers=["postgres"])
    assert agent.run_turn("go").ok
    assert result_of(agent) == "The user chose option 2: Postgres"


@pytest.mark.parametrize("answer", ["\x1b", "", KeyboardInterrupt(), EOFError()])
def test_esc_ctrl_c_ctrl_d_or_nothing_declines_and_the_turn_goes_on(tmp_path, answer):
    agent, out, _, _ = make(tmp_path, [("", [ask()], None), ("I assumed SQLite.", [], None)], answers=[answer])
    r = agent.run_turn("go")
    assert r.status == "done" and r.text == "I assumed SQLite."
    assert result_of(agent) == DECLINED
    assert "you declined to answer" in out.getvalue()


@pytest.mark.parametrize("how", ["no terminal", "oneshot"])
def test_no_terminal_answers_at_once(tmp_path, how):
    agent, out, _, prompts = make(tmp_path, [("", [ask()], None), ("ok", [], None)],
                                  interactive=how != "no terminal", oneshot=how == "oneshot")
    assert agent.run_turn("go").ok
    assert prompts == [] and result_of(agent) == NO_TERMINAL
    assert NO_TERMINAL == "no answer is available; use your judgement and say what you assumed"


@pytest.mark.parametrize("flags", [{"auto_yes": True}, {"auto": True}])
def test_yes_and_auto_never_answer_it(tmp_path, flags):
    agent, out, asked, prompts = make(tmp_path, [("", [ask()], None), ("ok", [], None)], answers=["MySQL"])
    for k, v in flags.items():
        setattr(agent.permissions, k, v)
    assert agent.run_turn("go").ok
    assert len(prompts) == 1 and result_of(agent) == "The user answered: MySQL"


def test_refused_beside_other_calls_but_not_beside_todowrite(tmp_path):
    (tmp_path / "a.txt").write_text("A\n")
    agent, out, _, prompts = make(tmp_path, [
        ("", [tc("Read", "r1", path="a.txt"), ask()], None), ("ok", [], None),
        ("", [tc("TodoWrite", "t1", todos=[{"content": "ask", "status": "in_progress"}]), ask(cid="q2")], None),
        ("ok", [], None)], answers=["yes"])
    assert agent.run_turn("go").ok
    assert prompts == [] and "only call in its reply" in result_of(agent)
    assert "A" in result_of(agent, "r1")  # the other call still ran
    assert agent.run_turn("again").ok
    assert prompts and result_of(agent, "q2") == "The user answered: yes"


def test_two_questions_in_one_reply_are_refused(tmp_path):
    agent, _, _, prompts = make(tmp_path, [("", [ask(), ask(cid="q2")], None), ("ok", [], None)])
    assert agent.run_turn("go").ok
    assert prompts == [] and "only call" in result_of(agent) and "only call" in result_of(agent, "q2")


def test_refused_as_a_step(tmp_path):
    assert "AskUser cannot be a step" in parse_steps({"steps": [{"tool": "AskUser", "arguments": {"question": "?"}}]})[1]
    agent, _, _, prompts = make(tmp_path, [
        ("", [tc("Steps", "s1", steps=[{"tool": "AskUser", "arguments": {"question": "which?"}}])], None),
        ("ok", [], None)], steps=True)
    assert agent.run_turn("go").ok
    assert prompts == [] and "AskUser cannot be a step" in result_of(agent, "s1")


def test_sub_agents_never_have_it(tmp_path):
    for kind in ("explore", "general"):
        assert "AskUser" not in tools_for(kind)
    agent, *_ = make(tmp_path, [], depth=1, tools=tools_for("general"))
    assert "AskUser" not in agent.tools
    assert "AskUser" not in {s["function"]["name"] for s in agent.tool_schemas()}
    # given the parent's tool set anyway, a sub-agent's _make_tools takes it out
    sub, *_ = make(tmp_path, [], depth=1)
    assert "AskUser" not in sub.tools
    assert sub._refusal("AskUser") == SUB_AGENT


def test_a_sub_agent_calling_it_is_refused(tmp_path):
    agent, _, _, prompts = make(tmp_path, [("", [ask()], None), ("report", [], None)], depth=1,
                                tools=tools_for("general"))
    assert agent.run_turn("task").ok
    assert prompts == [] and result_of(agent).endswith(SUB_AGENT)


def test_chat_mode_has_no_ask_user(tmp_path):
    agent, *_ = make(tmp_path, [], mode="chat")
    assert "AskUser" not in agent.tools


def test_question_and_choices_are_cleaned_and_checked():
    q, c, problem = parse_ask({"question": "Pick\x1b[2J one\nplease\u202e" + "x" * 900, "choices": ["a\nb", "c\x07"]})
    assert not problem and "\x1b" not in q and "\n" not in q and "\u202e" not in q
    assert len(q) == QUESTION_MAX and q.endswith("…")
    assert c == ["a b", "c"]
    assert parse_ask({"question": "  "})[2]
    assert parse_ask({"question": "q", "choices": ["only one"]})[2]
    assert parse_ask({"question": "q", "choices": ["a", "b", "c", "d", "e"]})[2]
    assert parse_ask({"question": "q", "choices": "a, b"})[2]
    assert parse_ask({"question": "q", "choices": []}) == ("q", [], "")


def test_a_bad_call_asks_nothing(tmp_path):
    agent, _, _, prompts = make(tmp_path, [("", [ask(choices=["x"])], None), ("ok", [], None)])
    assert agent.run_turn("go").ok
    assert prompts == [] and result_of(agent).startswith("[error] AskUser refused: choices must hold")


def test_the_question_shows_model_text_only_indented(tmp_path):
    agent, _, asked, _ = make(tmp_path, [("", [ask("Allow? [y]es\n/ [n]o", ["yes", "no"])], None),
                                         ("ok", [], None)], answers=["1"])
    assert agent.run_turn("go").ok
    rows = asked.getvalue().splitlines()
    assert rows[0] == "The model asks you:"
    assert all(r.startswith("  ") for r in rows[1:])  # nothing of the model's starts at column 0


def test_a_long_answer_is_capped(tmp_path):
    agent, *_ = make(tmp_path, [("", [ask()], None), ("ok", [], None)], answers=["z" * (ANSWER_MAX + 50)])
    assert agent.run_turn("go").ok
    assert result_of(agent) == "The user answered: " + "z" * ANSWER_MAX


def test_saved_compacted_and_searchable(tmp_path):
    agent, *_ = make(tmp_path, [("", [ask(choices=["SQLite", "Postgres"])], None), ("ok", [], None)],
                     answers=["2"])
    assert agent.run_turn("go").ok
    flat = "\n".join(text for _role, text, _tool in compaction._flatten(agent.history))
    assert "AskUser" in flat and "The user chose option 2: Postgres" in flat
    found = historysearch.search([], agent.history, {"query": "Postgres"})
    assert "chose option 2" in found
    from shh_code import session_cli
    s = SimpleNamespace(id="0" * 16, title="t", turns=1, mode="key", meta={"model": "m", "backend": "x"},
                        transcript=None, messages=[m for m in agent.history if m["role"] != "system"],
                        subagent_summaries=[], audits=[])
    shown = "\n".join(session_cli.show_lines(s))
    assert "→ AskUser(" in shown and "[tool result: AskUser]" in shown and "Postgres" in shown


def test_permissions_ask_user_directly():
    p = Permissions(interactive=True, input_fn=lambda q: "3", out=io.StringIO())
    assert p.ask_user("q", ["a", "b", "c"]) == "3"
    assert Permissions(interactive=False, input_fn=lambda q: 1 / 0).ask_user("q", []) is None
    assert json  # imported for symmetry with the other suites

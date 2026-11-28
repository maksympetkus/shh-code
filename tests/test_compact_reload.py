"""Compaction reads the instruction files again: edits made during a session apply from the compaction on, in the
summary message's <context> block, verbatim, ahead of the summary and once only; the dim "instructions reloaded"
line says what changed; startup warnings come back for a bad file; sub-agents started afterwards and a resumed
session see the same text. Offline; conftest.py isolates HOME."""
import json

from shh_code import instructions
from shh_code.compaction import INSTRUCTION
from shh_code.instructions import MAX_CHARS, file_sections, reload_changes
from shh_code.prompt import context_instructions
from test_p11_cli_main import PoolBackend, call, env  # noqa: F401  (env is a fixture)
from test_p11_compact_agent import TODAY, answers, overfill
from test_p11_compact_fakes import is_summary_request, make

RULE_ONE = "# House rules\nRULE-ONE: indent with tabs.\n"
RULE_TWO = "# House rules\nRULE-TWO: indent with four spaces.\nKeep functions short.\n"
SUMMARY_HEAD = "[Summary of the earlier conversation"


def started(tmp_path, *, verbose=False, respond=None):
    """An agent whose instructions were read the way startup reads them, with three turns behind it."""
    infos = []
    found = instructions.load(tmp_path)
    agent, b, out = make(tmp_path, respond or answers(), on_compaction=infos.append,
                         project_instructions=found.text, verbose=verbose)
    agent.today = TODAY
    for q in ("first question", "second question", "third question"):
        assert agent.run_turn(q).ok
    return agent, b, out, infos


def carried_once_before_summary(history, text):
    """The file's text sits verbatim in the summary message, before the summary, and nowhere else."""
    head = history[1]["content"]
    assert head.count(text.strip()) == 1 and head.index(text.strip()) < head.index(SUMMARY_HEAD)
    assert sum(str(m.get("content")).count(text.strip()) for m in history) == 1


def test_manual_compact_picks_up_an_edit_verbatim_before_the_summary(tmp_path):
    (tmp_path / "AGENTS.md").write_text(RULE_ONE)
    agent, b, out, infos = started(tmp_path)
    assert "RULE-ONE" in b.requests[0][0][1]["content"]
    (tmp_path / "AGENTS.md").write_text(RULE_TWO)
    assert agent.compact().ok
    summary_req = b.requests[-1][0]
    # the summariser sees neither copy and is told not to restate them
    assert is_summary_request(summary_req) and "RULE-" not in json.dumps(summary_req)
    assert "Leave out the project instructions" in INSTRUCTION
    carried_once_before_summary(agent.history, RULE_TWO)
    assert "RULE-ONE" not in json.dumps(agent.history)
    assert "instructions reloaded: AGENTS.md changed" in out.getvalue()
    assert infos[-1]["instructions"] == {"files": ["AGENTS.md"], "changes": ["AGENTS.md changed"]}
    # the next request carries the new text; the system prompt is unchanged (and holds no instructions)
    system = agent.history[0]
    assert agent.run_turn("fourth question").ok
    sent = b.requests[-1][0]
    assert sent[0] == system and "RULE-" not in sent[0]["content"]
    assert RULE_TWO.strip() in sent[1]["content"]


def test_auto_compaction_picks_up_an_edit(tmp_path):
    (tmp_path / "AGENTS.md").write_text(RULE_ONE)
    agent, b, out, infos = started(tmp_path)
    (tmp_path / "AGENTS.md").write_text(RULE_TWO)
    overfill(agent)
    n = len(b.requests)
    assert agent.run_turn("fourth question").ok
    summary_req, turn_req = b.requests[n:]
    assert is_summary_request(summary_req[0]) and infos[-1]["trigger"] == "auto"
    assert RULE_TWO.strip() in turn_req[0][1]["content"] and "RULE-ONE" not in json.dumps(turn_req[0])
    carried_once_before_summary(agent.history, RULE_TWO)
    assert "instructions reloaded: AGENTS.md changed" in out.getvalue()


def test_a_file_added_and_one_removed(tmp_path):
    (tmp_path / "AGENTS.md").write_text(RULE_ONE)
    agent, b, out, _ = started(tmp_path)
    (tmp_path / "AGENTS.md").unlink()
    (tmp_path / "SHH.local.md").write_text("LOCAL-NOTE: run make check first.\n")
    assert agent.compact().ok
    assert "instructions reloaded: SHH.local.md added, AGENTS.md removed" in out.getvalue()
    head = agent.history[1]["content"]
    assert "LOCAL-NOTE" in head and "RULE-ONE" not in head
    # all files gone: the block goes too
    (tmp_path / "SHH.local.md").unlink()
    for q in ("x", "y", "z"):
        agent.run_turn(q)
    assert agent.compact().ok
    assert "SHH.local.md removed" in out.getvalue()
    assert context_instructions(agent.history[1]["content"]) is None and agent.project_instructions is None


def test_unchanged_says_nothing_unless_verbose(tmp_path):
    (tmp_path / "AGENTS.md").write_text(RULE_ONE)
    agent, b, out, infos = started(tmp_path)
    assert agent.compact().ok
    assert "instructions reloaded" not in out.getvalue() and infos[-1]["instructions"]["changes"] == []
    carried_once_before_summary(agent.history, RULE_ONE)


def test_unchanged_is_one_dim_line_when_verbose(tmp_path):
    (tmp_path / "AGENTS.md").write_text(RULE_ONE)
    loud, _, loud_out, _ = started(tmp_path, verbose=True)
    assert loud.compact().ok
    assert "instructions reloaded (unchanged)" in loud_out.getvalue()


def test_no_instruction_files_at_all_is_quiet(tmp_path):
    agent, b, out, infos = started(tmp_path)
    assert agent.compact().ok
    assert "instructions" not in out.getvalue().replace("Compacted", "")
    assert infos[-1]["instructions"] == {"files": [], "changes": []}


def test_an_oversize_file_after_an_edit_gets_the_startup_warning(tmp_path):
    (tmp_path / "AGENTS.md").write_text(RULE_ONE)
    agent, b, out, _ = started(tmp_path)
    (tmp_path / "AGENTS.md").write_text("BIG " * (MAX_CHARS // 2))
    assert agent.compact().ok
    text = out.getvalue()
    assert "warning: the instruction files hold" in text and "only the first" in text
    assert "[instructions truncated: showed" in agent.history[1]["content"]
    assert "RULE-ONE" not in agent.history[1]["content"]  # the fresh result, never the old copy
    assert "instructions reloaded: AGENTS.md changed" in text


def test_an_unreadable_file_after_an_edit_warns_and_is_not_kept(tmp_path):
    (tmp_path / "SHH.md").write_text("SHH-RULE\n")
    agent, b, out, _ = started(tmp_path)
    (tmp_path / "SHH.md").unlink()
    (tmp_path / "SHH.md").mkdir()  # no longer a regular file
    assert agent.compact().ok
    text = out.getvalue()
    assert "warning: skipping SHH.md: not a regular file" in text
    assert "SHH-RULE" not in agent.history[1]["content"] and "SHH.md removed" in text


def test_a_bad_import_after_an_edit_warns_as_at_startup(tmp_path):
    (tmp_path / "AGENTS.md").write_text(RULE_ONE)
    agent, b, out, _ = started(tmp_path)
    (tmp_path / "AGENTS.md").write_text(RULE_ONE + "@missing/rules.md\n")
    assert agent.compact().ok
    assert "warning: AGENTS.md: not importing @missing/rules.md: no such file" in out.getvalue()


def test_an_imported_file_is_named_on_its_own(tmp_path):
    (tmp_path / "AGENTS.md").write_text("TOP\n@docs/style.md\n")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "style.md").write_text("STYLE-ONE\n")
    agent, b, out, _ = started(tmp_path)
    (tmp_path / "docs" / "style.md").write_text("STYLE-TWO\n")
    assert agent.compact().ok
    assert "instructions reloaded: docs/style.md changed" in out.getvalue()
    assert "STYLE-TWO" in agent.history[1]["content"]


def test_reload_changes_and_sections():
    old = ("# Instructions from /p/AGENTS.md (later files override earlier ones where they conflict)\n\nA\n"
           "[imported from /p/x.md]\nX\n[end of /p/x.md]\n")
    assert file_sections(old) == {"/p/AGENTS.md": "\n\nA\n[imported from /p/x.md]\n", "/p/x.md": "X"}
    assert reload_changes(old, old, "/p") == []
    assert reload_changes(None, None, "/p") == []
    assert reload_changes(old, old.replace("X", "Y"), "/p") == ["x.md changed"]
    assert reload_changes("odd", "other", "/p") == ["the text changed"]


# ---------------------------------------------------------------- a real session: /compact, a sub-agent, resume

def test_session_compact_then_sub_agent_then_resume(env, capsys):
    agents_md = env.project / "AGENTS.md"
    agents_md.write_text(RULE_ONE)

    def lines():
        yield from ("first question", "second question", "third question")
        agents_md.write_text(RULE_TWO)  # edited mid-session, by the user
        yield "/compact"
        yield "start a helper"
        yield "/exit"

    b = env.use(PoolBackend(["a1", "a2", "a3", "SUMMARY OF EARLIER WORK",
                             call("Agent", description="probe", prompt="SUBTASK-PROBE", subagent_type="explore"),
                             "sub report", "main done"]))
    assert env.run("--yes", lines=lines(), interactive=True) == 0
    out = capsys.readouterr().out
    assert "instructions reloaded: AGENTS.md changed" in out
    after = [m for m in b.sent if not is_summary_request(m)]
    main_next = next(m for m in after if m[-1]["content"].endswith("start a helper"))
    assert RULE_TWO.strip() in main_next[1]["content"] and "RULE-ONE" not in json.dumps(main_next)
    sub = next(m for m in after if "SUBTASK-PROBE" in m[1]["content"])
    assert RULE_TWO.strip() in sub[1]["content"] and "RULE-ONE" not in json.dumps(sub)
    # resume: the saved compaction carries the reloaded text, once, ahead of the summary
    b2 = env.use(PoolBackend(["resumed"]))
    assert env.run("-c", "-p", "follow-up") == 0
    resumed = b2.sent[0]
    assert RULE_TWO.strip() in resumed[1]["content"] and "RULE-ONE" not in json.dumps(resumed)
    head = resumed[1]["content"]
    assert head.count(RULE_TWO.strip()) == 1 and head.index(RULE_TWO.strip()) < head.index(SUMMARY_HEAD)


def test_after_resume_a_compaction_compares_with_what_the_session_held(env, capsys):
    agents_md = env.project / "AGENTS.md"
    agents_md.write_text(RULE_ONE)
    env.use(PoolBackend(["a1"]))
    assert env.run("-p", "first question") == 0
    agents_md.write_text(RULE_TWO)  # the resumed conversation still holds RULE-ONE in its first message
    b = env.use(PoolBackend(["a2", "a3", "SUMMARY", "a4"]))
    lines = ["second question", "third question", "/compact", "fourth", "/exit"]
    assert env.run("-c", "--yes", lines=lines, interactive=True) == 0
    assert "instructions reloaded: AGENTS.md changed" in capsys.readouterr().out
    assert RULE_TWO.strip() in b.sent[-1][1]["content"] and "RULE-ONE" not in json.dumps(b.sent[-1])

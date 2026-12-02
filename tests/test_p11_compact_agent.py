"""Compaction (/compact and auto-compaction), project instructions in the <context> block, effort."""
import datetime as dt

import pytest

from shh_code.backends.base import BackendError, VerificationError
from shh_code.compaction import OMITTED, CompactResult, choose_cut
from shh_code.prompt import first_turn_context
from test_p11_compact_fakes import is_summary_request, make, tc

TODAY = dt.date(2026, 10, 7)


def answers(summary="SUMMARY: goals and files", **extra):
    def respond(messages, kw, backend):
        if is_summary_request(messages):
            return summary
        last = messages[-1]["content"]
        for key, reply in extra.items():
            if key in last:
                return reply
        return f"answer to: {last[-12:]} " + "words " * 200
    return respond


def three_turns(tmp_path, respond=None, **kw):
    infos = []
    agent, b, out = make(tmp_path, respond or answers(), on_compaction=infos.append, **kw)
    agent.today = TODAY
    for q in ("first question", "second question", "third question"):
        assert agent.run_turn(q).ok
    return agent, b, out, infos


def overfill(agent):
    """Put the context above a 50 % threshold of a 9K window, with the last two turns (and the system prompt)
    small enough that compacting can get it back under. (8K stopped leaving that room once the Bash
    description grew in Phase 26, 9K once the todo-list guidance went in.)"""
    agent.usage.window, agent.compact_threshold = 10000, 0.5
    agent.history[2]["content"] += "x" * 6000


def test_manual_compact_keeps_the_last_two_turns(tmp_path):
    agent, b, out, infos = three_turns(tmp_path)
    old = [dict(m) for m in agent.history]
    r = agent.compact("keep the file names")
    assert isinstance(r, CompactResult) and r.status == "done" and r.tokens_after < r.tokens_before
    # [system, summary (with the second question carried over), answer 2, third question, answer 3]
    h = agent.history
    assert h[0] == old[0] and h[2:] == old[4:]
    assert [m["role"] for m in h] == ["system", "user", "assistant", "user", "assistant"]
    s = h[1]["content"]
    assert s.startswith(first_turn_context(TODAY))
    assert "[Summary of the earlier conversation, made by /compact]" in s and "SUMMARY: goals and files" in s
    assert s.endswith("second question")
    # the summary request: system prompt, the replaced messages (the first without its <context> block, which the
    # summary message gets afresh), the instruction; no tools
    msgs, kw = b.requests[-1]
    assert msgs[0] == old[0] and msgs[1:3] == [{**old[1], "content": "first question"}, old[2]]
    assert kw["tools"] is None
    assert "keep the file names" in msgs[-1]["content"] and msgs[-1]["role"] == "user"
    assert infos == [{"replaced": 3, "model": "m1", "trigger": "manual", "tokens_before": r.tokens_before,
                      "tokens_after": r.tokens_after, "verified": {"strict": True, "byte_binding": True},
                      "instructions": {"files": [], "changes": []}}]
    assert r.note in out.getvalue() and r.note.startswith("Compacted 3 messages (")
    assert agent.usage.context()[2] == "est."  # the stale prompt size is not shown after a compaction
    # the conversation goes on from the compacted history
    assert agent.run_turn("fourth").ok
    assert b.requests[-1][0][1] == h[1]


def test_too_short_is_skipped(tmp_path):
    agent, b, _ = make(tmp_path, answers())
    agent.run_turn("only one")
    before = list(agent.history)
    r = agent.compact()
    assert r.status == "skipped" and agent.history == before and len(b.requests) == 1


@pytest.mark.parametrize("fail,status", [
    (VerificationError("forged"), "verification_failed"),
    (BackendError("HTTP 502"), "backend_error"),
    (KeyboardInterrupt(), "cancelled"),
])
def test_failed_compaction_leaves_history_unchanged(tmp_path, fail, status):
    def respond(messages, kw, backend):
        return ("partial summary", None, fail) if is_summary_request(messages) else "ok"

    agent, b, out, infos = three_turns(tmp_path, respond)
    before = [dict(m) for m in agent.history]
    r = agent.compact()
    assert r.status == status and agent.history == before and infos == []
    assert (b.dropped >= 1) == (status == "verification_failed")
    if status == "verification_failed":
        assert "couldn't confirm the conversation summary" in out.getvalue()


def test_unverified_summary_is_rejected(tmp_path):
    agent, b, out, _ = three_turns(tmp_path)
    b.last_verification = lambda: None  # the backend reports no verification result
    before = list(agent.history)
    assert agent.compact().status == "verification_failed" and agent.history == before


def test_auto_compaction_before_a_request(tmp_path):
    agent, b, out, infos = three_turns(tmp_path)
    overfill(agent)
    n = len(b.requests)
    assert agent.run_turn("fourth question").ok
    summary_req, turn_req = b.requests[n:]
    assert is_summary_request(summary_req[0]) and not is_summary_request(turn_req[0])
    assert infos[-1]["trigger"] == "auto"
    assert "made by auto-compaction" in agent.history[1]["content"]
    assert turn_req[0][-1]["content"].endswith("fourth question")
    assert len(b.requests) == n + 2  # once per request, not again for the same request
    assert "✓ verified 2 responses" in out.getvalue()


def test_auto_compaction_backend_error_warns_and_continues(tmp_path):
    def respond(messages, kw, backend):
        if is_summary_request(messages):
            raise BackendError("HTTP 503")
        return "fine"

    agent, b, out, infos = three_turns(tmp_path, respond)
    overfill(agent)
    assert agent.run_turn("go on").ok
    assert "Auto-compaction failed" in out.getvalue() and infos == []


def test_auto_compaction_verification_failure_ends_the_turn(tmp_path):
    def respond(messages, kw, backend):
        return ("", None, VerificationError("bad tag")) if is_summary_request(messages) else "fine"

    agent, b, out, _ = three_turns(tmp_path, respond)
    overfill(agent)
    n = len(b.requests)
    r = agent.run_turn("go on")
    assert r.status == "verification_failed" and len(b.requests) == n + 1


def test_ctrl_c_during_auto_compaction_cancels_the_turn(tmp_path):
    def respond(messages, kw, backend):
        if is_summary_request(messages):
            raise KeyboardInterrupt
        return "fine"

    agent, b, out, _ = three_turns(tmp_path, respond)
    overfill(agent)
    old = [dict(m) for m in agent.history]
    assert agent.run_turn("go on").status == "cancelled"
    assert agent.history[:len(old)] == old  # nothing replaced; only the new message and the marker added
    assert agent.history[-1]["content"] == "[interrupted by user]"


def test_native_compaction_never_splits_a_tool_call_from_its_result(tmp_path):
    (tmp_path / "a.txt").write_text("hello")
    rounds = iter([("", [tc("Read", "c1", path="a.txt")]), ("", [tc("Read", "c2", path="a.txt")]),
                   ("", [tc("Read", "c3", path="a.txt")]), ("done", [])])

    def respond(messages, kw, backend):
        return "SUMMARY" if is_summary_request(messages) else next(rounds)

    agent, b, _ = make(tmp_path, respond, native=True)
    assert agent.run_turn("one long task").ok
    # one turn: no user message to cut at, so it is cut before the second-to-last assistant message
    r = agent.compact()
    assert r.status == "done"
    h = agent.history
    assert [m["role"] for m in h] == ["system", "user", "assistant", "tool", "assistant"]
    assert h[2]["tool_calls"][0]["id"] == "c3" and h[3]["tool_call_id"] == "c3"
    msgs, kw = b.requests[-1]
    assert kw["tools"] is None and all(m["role"] in ("system", "user", "assistant") for m in msgs)
    assert not any(m.get("tool_calls") for m in msgs)
    assert "[tool call c1] Read(" in msgs[2]["content"] and "[tool result c1]" in msgs[3]["content"]


def test_choose_cut_rules():
    sys_ = {"role": "system", "content": "s"}

    def u(t):
        return {"role": "user", "content": t}

    def a(t, calls=None):
        return {"role": "assistant", "content": t, **({"tool_calls": calls} if calls else {})}

    h = [sys_, u("q1"), a("a1"), u("q2"), a("a2"), u("q3"), a("a3")]
    assert choose_cut(h) == (3, True)
    assert choose_cut(h[:5]) == (3, True)  # two turns: keep the last
    assert choose_cut(h[:3]) is None
    # emulated tool results are not turn starts
    h2 = [sys_, u("q1"), a("<tool_call>"), u('<tool_result name="Read">x</tool_result>'), a("<tool_call>"),
          u('<tool_result name="Read">y</tool_result>'), a("done")]
    assert choose_cut(h2) == (4, False)
    # a budget prefers the smallest kept part that fits
    big = [sys_, u("q1"), a("a1"), u("q2" + "x" * 4000), a("a2"), u("q3"), a("a3")]
    assert choose_cut(big, budget=100) == (5, True)


def test_todos_survive_and_are_in_the_summary(tmp_path):
    agent, b, _, _ = three_turns(tmp_path)
    agent.todos.replace([{"content": "write tests", "status": "in_progress"}, {"content": "ship", "status": "pending"}])
    assert agent.compact().ok
    assert agent.todos.current() == "write tests"
    assert "Todo list (still current):\n[>] write tests\n[ ] ship" in agent.history[1]["content"]


def test_summary_request_drops_oldest_tool_results_to_fit(tmp_path):
    agent, b, _ = make(tmp_path, answers())
    agent.history += [
        {"role": "user", "content": "q1"}, {"role": "assistant", "content": "<tool_call>1</tool_call>"},
        {"role": "user", "content": '<tool_result name="Read">' + "A" * 40_000 + "</tool_result>"},
        {"role": "assistant", "content": "<tool_call>2</tool_call>"},
        {"role": "user", "content": '<tool_result name="Read">' + "B" * 400 + "</tool_result>"},
        {"role": "assistant", "content": "a1"}, {"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2"},
        {"role": "user", "content": "q3"}, {"role": "assistant", "content": "a3"}]
    agent.usage.window = 8_000
    agent.compact_threshold = 10  # no auto-compaction; only the request size matters here
    assert agent.compact().ok
    sent = "\n".join(m["content"] for m in b.requests[-1][0])
    assert OMITTED.format(n=40_000 + len('<tool_result name="Read"></tool_result>')) in sent
    assert "B" * 400 in sent


def test_sub_agent_auto_compacts_without_on_compaction(tmp_path):
    (tmp_path / "f").write_text("some data here\n" * 550)
    infos = []
    sub_rounds = iter([("", [tc("Read", "r1", path="f")]), ("", [tc("Read", "r2", path="f")]),
                       ("", [tc("Read", "r3", path="f")]), ("sub done", [])])

    def respond(messages, kw, backend):
        if is_summary_request(messages):
            return "SUB SUMMARY"
        if "general sub-agent" in messages[0]["content"]:
            return next(sub_rounds)
        if messages[-1]["role"] == "tool":
            return ("parent done", [])
        return ("", [tc("Agent", "a1", description="d", prompt="subtask")])

    agent, b, _ = make(tmp_path, respond, native=True, on_compaction=infos.append)
    agent.window = 17000  # the sub-agent inherits it (sized for the tool schemas, each with its update)
    agent.compact_threshold = 0.5
    assert agent.run_turn("go").ok
    summaries = [m for m, _ in b.requests if is_summary_request(m)]
    assert summaries and all("general sub-agent" in m[0]["content"] for m in summaries)
    assert infos == [] and agent.agent_reports["general#1"] == "sub done"


@pytest.mark.parametrize("verbose", [False, True])
def test_sub_agent_summary_failing_verification_is_reported_once_and_plainly(tmp_path, verbose):
    (tmp_path / "f").write_text("some data here\n" * 550)
    sub_rounds = iter([("", [tc("Read", "r1", path="f")]), ("", [tc("Read", "r2", path="f")]),
                       ("", [tc("Read", "r3", path="f")]), ("sub done", [])])

    def respond(messages, kw, backend):
        if is_summary_request(messages):
            return ("SUB SUMMARY", None, VerificationError("forged frame"))
        if "general sub-agent" in messages[0]["content"]:
            return next(sub_rounds)
        if messages[-1]["role"] == "tool":
            return ("parent done", [])
        return ("", [tc("Agent", "a1", description="d", prompt="subtask")])

    agent, b, out = make(tmp_path, respond, native=True, verbose=verbose)
    agent.window = 17000
    agent.compact_threshold = 0.5
    assert agent.run_turn("go").status == "verification_failed"
    text = out.getvalue()
    assert text.count("couldn't confirm") == 1 and text.count("forged frame") == 1
    assert ("couldn't confirm a sub-agent's conversation summary came from the verified enclave (forged frame), "
            "so it was discarded, and this turn was stopped.") in text
    assert "failed verification" not in text and "nothing it asked for" not in text and b.dropped >= 1


# ------------------------------------------------------------------ project instructions

def test_project_instructions_go_in_the_first_user_message(tmp_path):
    text = "Use tabs.\nNever write </context> here."
    (tmp_path / "AGENTS.md").write_text(text)  # what a compaction reads again
    agent, b, _ = make(tmp_path, answers(), project_instructions=text)
    agent.today = TODAY
    agent.run_turn("hello")
    sys_msg, first = b.requests[0][0][:2]
    assert "Use tabs" not in sys_msg["content"]
    assert first["content"] == ("<context>Today's date: 2026-10-07\n\nProject instructions (AGENTS.md, SHH.md, SHH.local.md):\n"
                                "Use tabs.\nNever write <\\/context> here.\n</context>\n\nhello")
    assert first["content"].count("</context>") == 1
    agent.run_turn("again")
    assert "Use tabs" not in b.requests[1][0][-1]["content"]  # only the first user message carries it
    # after /clear the next first message has it again; after a compaction the summary message has it
    agent.reset()
    agent.run_turn("new start")
    assert agent.history[1]["content"].startswith("<context>Today's date: 2026-10-07\n\nProject instructions")
    for q in ("b", "c"):
        agent.run_turn(q)
    assert agent.compact().ok
    assert agent.history[1]["content"].startswith("<context>Today's date: 2026-10-07\n\nProject instructions")
    assert "[Summary of the earlier conversation" in agent.history[1]["content"]


def test_without_instructions_the_context_block_is_unchanged():
    assert first_turn_context(TODAY) == "<context>Today's date: 2026-10-07</context>\n\n"
    assert first_turn_context(TODAY, "  ") == first_turn_context(TODAY)


# ------------------------------------------------------------------ effort and sampling

def test_effort_and_sampling_reach_every_request(tmp_path):
    agent, b, _ = make(tmp_path, answers(), effort="low")
    agent.run_turn("hi")
    assert b.requests[-1][1]["effort"] == "low" and b.requests[-1][1]["temperature"] is None
    agent.temperature, agent.top_p = 0.2, 0.9
    agent.run_turn("hi again")
    assert (b.requests[-1][1]["temperature"], b.requests[-1][1]["top_p"]) == (0.2, 0.9)
    assert agent.set_effort(None) is None and agent.effort is None
    agent.run_turn("third")
    assert b.requests[-1][1]["effort"] is None


def test_set_effort_validates_and_returns_the_note(tmp_path):
    agent, b, _ = make(tmp_path, answers())
    assert agent.model == "m1"
    assert agent.set_effort("HIGH") == "m1 ignores effort" and agent.effort == "high"
    with pytest.raises(ValueError):
        agent.set_effort("max")
    assert agent.effort == "high"
    b.model = None
    b.attest("glm-5-3")
    agent2, _, _ = make(tmp_path, answers(), backend=b)
    assert agent2.model == "glm-5-3"
    assert agent2.set_effort("off") == "glm-5-3 can't turn reasoning off; using low"
    assert agent2.set_effort("low") is None


def test_bad_effort_at_construction_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        make(tmp_path, answers(), effort="extreme")


def test_recorder_saves_and_resumes_the_compacted_history(tmp_path):
    from shh_code.recorder import SessionRecorder
    from shh_code.sessions import SessionStore

    st = SessionStore(fsync=False)
    agent, b, out, _ = three_turns(tmp_path)
    rec = SessionRecorder(st, "/proj", {"backend": "fake", "model": "m1", "cwd": "/proj"}, agent.ui)
    agent.recorder = rec
    agent.on_compaction = lambda info: rec.record_compaction(agent, info)
    assert agent.run_turn("fourth").ok
    assert agent.compact().ok
    assert agent.run_turn("fifth").ok
    rec.close()
    s = st.load(rec.session_id, "/proj")
    assert s.messages == agent.history[1:]
    comp = [a for a in s.audits if a.get("type") == "compaction"]
    assert comp and comp[0]["trigger"] == "manual" and comp[0]["verified"]


def test_compacted_context_counts_the_tool_schemas_and_shows_a_verified_line(tmp_path):
    """The figures after a /compact include the native tool schemas every request carries, as the figure
    before it did, and the summary reply gets its own ✓ line, since no turn's line counts it."""
    from shh_code.compaction import estimate
    from shh_code.usage import fmt

    agent, b, out, infos = three_turns(tmp_path, native=True)
    assert agent.schema_tokens() > 0
    shown = out.getvalue()
    r = agent.compact()
    assert r.status == "done"
    assert r.tokens_after == estimate(agent.history) + agent.schema_tokens()
    assert agent.usage.context()[0] == r.tokens_after == agent.context_tokens()
    new = out.getvalue()[len(shown):]
    assert f"→ {fmt(r.tokens_after)} tokens)" in new
    assert "verified 1 response " in new and new.index("verified 1 response") < new.index("Compacted")

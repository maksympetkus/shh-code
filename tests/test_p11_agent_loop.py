"""Phase 11 agent-loop fixes: sub-agent report cap and AgentResult, final denials, Ctrl-C leaving a
consistent history, tokens of cancelled requests, and one ✓ line per turn."""
import io
import threading
import time

import pytest

from shh_code.agent import MAX_REPORT_CHARS, PERMISSION_EXIT, Agent
from shh_code.permissions import Permissions
from shh_code.ui import UI
from shh_code.usage import UsageTracker
from test_agent_loop import FakeBackend, call, make_agent
from test_status import FakeTTY
from test_subagents import emu, make, requests_of, tc


def tool_results(agent):
    return [m["content"] for m in agent.history if m["role"] == "tool"]


# ------------------------------------------------------------------ 1. report cap and AgentResult

def test_truncated_report_is_kept_and_readable_with_agent_result(tmp_path):
    report = "".join(f"{i:07d}\n" for i in range(5000)) + "END"  # 40,003 characters
    agent, b, _, _ = make(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="big", prompt="big")]),
               ("", [tc("AgentResult", "r1", id="general#1", offset=MAX_REPORT_CHARS)]), ("ok", [])],
        "big": [(report, [])],
    })
    assert agent.run_turn("go").status == "done"
    first, second = tool_results(agent)
    assert first.startswith(report[:MAX_REPORT_CHARS])
    assert first.endswith(f"[report truncated at {MAX_REPORT_CHARS} of {len(report)} chars; full text saved; "
                          f'call AgentResult(id="general#1", offset={MAX_REPORT_CHARS}) to read more]')
    assert agent.agent_reports["general#1"] == report
    assert second == f"{report[MAX_REPORT_CHARS:]}\n\n[chars {MAX_REPORT_CHARS}–{len(report)} of {len(report)}]"


def test_agent_result_slices_and_rejects_unknown_ids(tmp_path):
    agent, _, _, _ = make(tmp_path, {})
    agent.keep_report("explore#3", "abcdefghij")
    tool = agent.tools["AgentResult"]
    assert tool.func({"id": "explore#3", "offset": 2, "limit": 3}, tmp_path) == \
        'cde\n\n[chars 2–5 of 10; call AgentResult(id="explore#3", offset=5) for the rest]'
    from shh_code.tools import ToolError
    with pytest.raises(ToolError, match="known ids: explore#3"):
        tool.func({"id": "nope"}, tmp_path)
    assert not agent.permissions.check("AgentResult", "AgentResult(x)").reason  # no prompt, no gate


@pytest.mark.parametrize("native", [True, False])
def test_agent_result_is_for_the_main_agent_only(tmp_path, native):
    sub_reply = ("", [tc("AgentResult", "x1", id="general#1")]) if native else emu("AgentResult", id="general#1")
    agent, b, _, _ = make(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="d", prompt="job")]) if native
               else emu("Agent", description="d", prompt="job"), ("ok", []) if native else "ok"],
        "job": [sub_reply, ("done", []) if native else "done"],
    }, native=native)
    assert agent.run_turn("go").status == "done"
    main_system = requests_of(b, "go")[0][1][0]["content"]
    sub_system = requests_of(b, "job")[0][1][0]["content"]
    assert "Never start an agent again because its report was truncated" in main_system
    assert "AgentResult" not in sub_system
    assert f"under about {MAX_REPORT_CHARS:,} characters" in sub_system
    assert "only available to the main agent" in str(requests_of(b, "job")[1][1][-1]["content"])
    if native:
        assert "AgentResult" not in {t["function"]["name"] for t in requests_of(b, "job")[0][2]}


def test_prompts_say_a_denial_is_final(tmp_path):
    for native in (True, False):
        agent, b, _, _ = make(tmp_path, {"go": [("ok", []) if native else "ok"]}, native=native)
        agent.run_turn("go")
        assert "A denial is final" in b.requests[0][1][0]["content"]


# ------------------------------------------------------------------ 2/3. a denial is final

def test_native_batch_with_second_call_denied(tmp_path):
    answers = iter(["y", "s"])
    agent, b, out, prompts = make(tmp_path, {
        "go": [("", [tc("Bash", "b1", network=False, command="touch one"), tc("Bash", "b2", network=False, command="touch two"),
                     tc("Bash", "b3", network=False, command="touch three")]), ("never", [])],
    }, answers=lambda q: next(answers))
    r = agent.run_turn("go")
    assert r.status == "denied" and r.tool == "Bash"
    assert len(b.requests) == 1 and len(prompts) == 2
    assert (tmp_path / "one").exists() and not (tmp_path / "two").exists() and not (tmp_path / "three").exists()
    res = tool_results(agent)
    assert res[1] == ("[denied] The user denied Bash. Do not retry this via other tools or sub-agents; "
                      "ask the user how to proceed.")
    assert res[2] == "skipped: the user denied Bash earlier in this turn"
    assert agent.history[-1] == {"role": "assistant", "content": "[stopped: the user denied Bash; waiting for the user]"}
    assert "Stopped: you denied Bash" in out.getvalue()
    # the next turn starts from a well-formed history
    b.script["go"] = [("fine", [])]
    assert agent.run_turn("what now?").status == "done"
    assert [m["role"] for m in b.requests[-1][1][-2:]] == ["assistant", "user"]


def test_emulated_batch_with_second_call_denied(tmp_path):
    replies = [call("Bash", network=False, command="touch one") + call("Bash", network=False, command="touch two")
               + call("Read", path="one"), "never"]
    agent, b, *_ = make_agent(tmp_path, replies, answers=["y", "s"])
    r = agent.run_turn("go")
    assert r.status == "denied" and len(b.requests) == 1
    results = agent.history[-2]["content"]
    assert agent.history[-2]["role"] == "user" and agent.history[-1]["role"] == "assistant"
    assert results.count("<tool_result") == 3 and 'status="denied"' in results
    assert 'status="skipped"' in results and "skipped: the user denied Bash earlier in this turn" in results
    assert (tmp_path / "one").exists() and not (tmp_path / "two").exists()


def test_non_interactive_denial_ends_the_turn_with_its_own_status(tmp_path):
    agent, b, *_ = make_agent(tmp_path, [call("Write", path="f", content="x") + call("Glob", pattern="*"), "x"],
                              interactive=False)
    r = agent.run_turn("go")
    assert (r.status, r.tool) == ("denied", "Write") and not r.ok and len(b.requests) == 1
    assert PERMISSION_EXIT == 4
    assert "[stopped: Write was not allowed; waiting for the user]" == agent.history[-1]["content"]
    assert "skipped: Write was not allowed earlier in this turn" in agent.history[-2]["content"]


def test_denial_in_a_sub_agent_ends_the_parent_turn(tmp_path):
    two_sent = threading.Event()

    def slow():
        two_sent.set()
        time.sleep(0.6)
        return ("late report", [])

    def deny_once_two_is_in_flight():
        # without this wait a slow thread start lets job one's denial cancel the batch before job two has
        # sent anything (correct behaviour, but then there is no request of job two to count)
        assert two_sent.wait(5)
        return ("", [tc("Bash", "b1", network=False, command="touch x")])

    agent, b, out, prompts = make(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="one", prompt="job one"),
                     tc("Agent", "a2", description="two", prompt="job two"),
                     tc("Glob", "g1", pattern="*")]), ("never", [])],
        "job one": [deny_once_two_is_in_flight, ("never", [])],
        "job two": [slow, ("never", [])],
    }, answers=lambda q: "s")
    started = time.monotonic()
    r = agent.run_turn("go")
    assert (r.status, r.tool) == ("denied", "Bash")
    assert len(requests_of(b, "go")) == 1 and len(requests_of(b, "job one")) == 1
    assert len(requests_of(b, "job two")) == 1 and time.monotonic() - started < 3
    one, two, glob = tool_results(agent)
    assert one == "[denied] stopped: the user denied Bash (Bash(touch x))"
    assert two == "[error] stopped: the user denied Bash in general#1"
    assert glob == "skipped: the user denied Bash earlier in this turn"
    assert agent.history[-1]["role"] == "assistant"


# ------------------------------------------------------------------ 6/7. Ctrl-C

def test_ctrl_c_mid_stream_leaves_a_marker_emulated(tmp_path):
    agent, b, *_ = make_agent(tmp_path, [("partial", KeyboardInterrupt())])
    assert agent.run_turn("question").status == "cancelled"
    assert [m["role"] for m in agent.history] == ["system", "user", "assistant"]
    assert agent.history[-1]["content"] == "[interrupted by user]"


def test_ctrl_c_during_native_tools_closes_calls_and_leaves_a_marker(tmp_path):
    def answer(q):
        raise KeyboardInterrupt  # Ctrl-C at the main agent's prompt cancels the turn, it is not a denial

    agent, b, out, _ = make(tmp_path, {
        "go": [("", [tc("Bash", "b1", network=False, command="touch x"), tc("Glob", "g1", pattern="*")])],
    }, answers=answer)
    r = agent.run_turn("go")
    assert r.status == "cancelled" and not (tmp_path / "x").exists()
    assert [m["role"] for m in agent.history[-4:]] == ["assistant", "tool", "tool", "assistant"]
    assert agent.history[-1]["content"] == "[interrupted by user]"
    assert "denied" not in out.getvalue()


def test_ctrl_c_at_a_sub_agent_prompt_leaves_both_histories_consistent(tmp_path):
    def answer(q):
        raise KeyboardInterrupt

    agent, b, _, _ = make(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="one", prompt="job one")])],
        "job one": [("", [tc("Bash", "b1", network=False, command="touch ran")])],
    }, answers=answer)
    assert agent.run_turn("go").status == "cancelled"
    assert agent.history[-1] == {"role": "assistant", "content": "[interrupted by user]"}
    assert tool_results(agent) == ["[error] interrupted by the user"]


def test_recorder_sees_the_marker(tmp_path):
    seen = []

    class Rec:
        def end_turn(self, agent, text, status):
            seen.append((status, agent.history[-1]["content"]))

    agent, *_ = make_agent(tmp_path, [("partial", KeyboardInterrupt())])
    agent.recorder = Rec()
    agent.run_turn("q")
    assert seen == [("cancelled", "[interrupted by user]")]


# ------------------------------------------------------------------ 9. tokens of cancelled requests

def test_cancelled_request_tokens_are_counted_and_marked(tmp_path):
    agent, *_ = make_agent(tmp_path, ["fine", ("x" * 400, KeyboardInterrupt())])
    agent.run_turn("one")
    agent.run_turn("two")
    sess = agent.usage.session()
    assert sess.requests == 2 and sess.cancelled > 100
    assert "from cancelled requests" in agent.usage.session_text()
    assert "from cancelled requests" in agent.usage.table()
    assert agent.usage.last().cancelled is False  # context use stays on the last complete request


def test_usage_tracker_cancelled_note():
    u = UsageTracker()
    u.record("main", 1000, 10)
    u.record("main", 1500, 20, provenance="est.", cancelled=True)
    assert u.session().summary("session").endswith("(incl. 1.5K from cancelled requests)")
    assert u.context()[0] == 1000


def test_nothing_counted_when_the_request_never_answered(tmp_path):
    agent, *_ = make_agent(tmp_path, [([], KeyboardInterrupt())])
    agent.run_turn("x")
    assert agent.usage.session().requests == 0


# ------------------------------------------------------------------ UX: one ✓ line per turn

def test_one_verification_line_per_turn(tmp_path):
    (tmp_path / "a").write_text("a")
    agent, b, out, _ = make_agent(tmp_path, [call("Read", path="a"), call("Read", path="a"), "done"])
    agent.run_turn("go")
    text = out.getvalue()
    assert text.count("✓") == 1 and "◐" not in text
    assert "✓ verified 3 responses · signature ok (0xabcd…ef01)" in text


def test_verbose_keeps_per_response_lines(tmp_path):
    (tmp_path / "a").write_text("a")
    agent, b, out, _ = make_agent(tmp_path, [call("Read", path="a"), "done"], verbose=True)
    agent.run_turn("go")
    assert out.getvalue().count("✓ signature ok") == 2 and "✓ verified 2 responses" in out.getvalue()


def test_sub_agent_replies_count_towards_the_turn(tmp_path):
    agent, b, out, _ = make(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="d", prompt="job")]), ("ok", [])],
        "job": [("", [tc("Glob", "g", pattern="*")]), ("report", [])],
    })
    agent.run_turn("go")
    assert "✓ verified 4 responses · script · strict ✓" in out.getvalue()


def test_no_check_line_after_a_verification_failure(tmp_path):
    from shh_code.backends.base import VerificationError
    agent, b, out, err = make_agent(tmp_path, [call("Glob", pattern="*"), ("x", VerificationError("forged"))])
    assert agent.run_turn("go").status == "verification_failed"
    assert "✓ verified" not in out.getvalue()


def test_check_line_fits_the_terminal(tmp_path, monkeypatch):
    import shutil
    monkeypatch.setattr(shutil, "get_terminal_size", lambda fallback=None: __import__("os").terminal_size((40, 24)))
    out = FakeTTY()
    agent = Agent(FakeBackend(["hi"]), Permissions(interactive=False), UI(out=out, err=io.StringIO(), color=False),
                  cwd=tmp_path, signing_address="0x" + "ab" * 20)
    agent.run_turn("x")
    line = next(ln for ln in out.getvalue().splitlines() if "✓ verified" in ln)
    assert len(line) <= 39 and line.endswith("…")


def test_interrupted_marker_matches_the_recorder():
    from shh_code import agent, recorder
    assert agent.INTERRUPTED == recorder.INTERRUPTED == "[interrupted by user]"


# ------------------------------------------------------------------ permission prompt details

def test_write_prompt_counts_lines_like_an_editor(tmp_path):
    agent, *_ = make_agent(tmp_path, [])
    assert agent._permission_detail("Write", {"path": "f", "content": "a\nb\n"}).split("\n")[0] == "  (2 lines to f)"


def test_edit_and_multiedit_prompts_show_real_line_numbers(tmp_path):
    (tmp_path / "f.py").write_text("".join(f"line{i}\n" for i in range(1, 21)))
    agent, *_ = make_agent(tmp_path, [])
    edit = agent._permission_detail("Edit", {"path": "f.py", "old_string": "line15", "new_string": "LINE15"})
    assert edit.splitlines()[0].startswith("@@ -14,3 +14,3 @@") and "-line15" in edit and "+LINE15" in edit
    multi = agent._permission_detail("MultiEdit", {"path": "f.py", "edits": [
        {"old_string": "line3", "new_string": "L3"}, {"old_string": "line18", "new_string": "L18"}]})
    heads = [ln for ln in multi.splitlines() if ln.startswith("@@")]
    assert heads[0].startswith("@@ -2,") and heads[-1].startswith("@@ -17,")
    # a file that does not exist: the strings alone, as before
    gone = agent._permission_detail("Edit", {"path": "nope.py", "old_string": "a", "new_string": "b"})
    assert "-a" in gone and "+b" in gone

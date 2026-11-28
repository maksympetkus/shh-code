"""A sub-agent that did its work must never leave the parent without a usable report: an empty final reply or the
turn limit gets one more request (without tools) for the report, a reply that came only as reasoning is passed on
marked as such, a failure names the files changed, a crash on the main thread still answers every call, and a
truncated report stays readable through AgentResult after a resume, without ever reading another sub-agent's."""
from shh_code.agent import MAX_REPORT_CHARS
from shh_code.backends.base import Check, ResponseVerification, StreamEvent
from shh_code.prompt import first_turn_context
from shh_code.subagent import REASONING_ONLY
from test_subagents import Script, make, requests_of, tc, without_context


class Reasoning(Script):
    """Script whose replies may also be dicts: {"reasoning", "text", "calls", "raise"}."""

    def chat_stream(self, messages, *, max_tokens=None, temperature=None, tools=None):
        key = without_context(next(m["content"] for m in messages if m["role"] == "user")).split("\n\n")[0]
        with self.lock:
            self.requests.append((key, [dict(m) for m in messages], tools))
            reply = self.script[key].pop(0)
        self._last = None
        self.last_usage = None
        if not isinstance(reply, dict):
            reply = {"text": reply[0], "calls": reply[1]}
        if reply.get("reasoning"):
            yield StreamEvent("reasoning", reply["reasoning"])
        if reply.get("text"):
            yield StreamEvent("content", reply["text"])
        if reply.get("raise"):
            raise reply["raise"]
        self._last = ResponseVerification(True, True, [Check("aead", True)])
        if reply.get("calls"):
            yield StreamEvent("tool_calls", "", reply["calls"])


def run(tmp_path, sub_script, **kw):
    agent, b, out, _ = make(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="write a", prompt="task")]), ("ok", [])],
        "task": sub_script}, **kw)
    _as_reasoning(b)
    r = agent.run_turn("go")
    result = next(m for m in requests_of(b, "go")[1][1] if m["role"] == "tool")["content"]
    return r, b, result, out.getvalue()


def _as_reasoning(b):
    b.__class__ = Reasoning
    return b


WRITE = tc("Write", "w1", path="a.txt", content="alpha")


def test_reasoning_only_reply_after_the_ask_is_the_report_marked(tmp_path):
    r, b, result, _ = run(tmp_path, [("", [WRITE]), {"reasoning": "thinking about it"},
                                     {"reasoning": "Wrote a.txt with alpha."}])
    assert r.status == "done" and (tmp_path / "a.txt").read_text() == "alpha"
    assert result == f"{REASONING_ONLY}\n\nWrote a.txt with alpha.\n\n[shh-code: files this sub-agent changed: a.txt]"
    asked = requests_of(b, "task")[2]
    assert asked[2] is None  # the report request offers no tools
    assert "write your final report now" in asked[1][-1]["content"]


def test_reasoning_of_the_final_reply_is_used_when_the_ask_brings_nothing(tmp_path):
    _, _, result, _ = run(tmp_path, [("", [WRITE]), {"reasoning": "Done: a.txt holds alpha."}, ("", [])])
    assert result == f"{REASONING_ONLY}\n\nDone: a.txt holds alpha.\n\n[shh-code: files this sub-agent changed: a.txt]"


def test_empty_final_reply_gets_one_forced_report(tmp_path):
    _, b, result, _ = run(tmp_path, [("", [WRITE]), ("", []), ("I wrote a.txt (alpha).", [])])
    assert result == "I wrote a.txt (alpha).\n\n[shh-code: files this sub-agent changed: a.txt]"
    assert len(requests_of(b, "task")) == 3


def test_no_report_even_when_asked_says_so_and_names_the_files(tmp_path):
    _, b, result, _ = run(tmp_path, [("", [WRITE]), ("", []), ("", [])])
    assert len(requests_of(b, "task")) == 3  # asked once, not again
    assert result.startswith("[error] failed: it ended without writing a report, also when asked once more")
    assert "Files changed: a.txt" in result and "Tools used: Write x1" in result
    assert "check the files it changed" in result and "Hand the unfinished part" not in result


def test_turn_limit_on_a_tool_call_asks_for_the_report(tmp_path):
    _, b, result, _ = run(tmp_path, [("", [WRITE]), ("", [tc("Glob", "g1", pattern="*")]),
                                     ("a.txt written; did not get to the rest.", [])], max_agent_turns=2)
    assert requests_of(b, "task")[2][2] is None
    assert result.startswith("[error] stopped at turn limit: the sub-agent used all 2 turns without finishing. "
                             "Its report when asked for one:\na.txt written; did not get to the rest.")
    assert "Files changed: a.txt" in result


def test_crash_after_the_work_names_what_failed_and_the_files_changed(tmp_path):
    _, _, result, _ = run(tmp_path, [("", [WRITE]), {"text": "half", "raise": RuntimeError("boom")}])
    assert result.startswith("[error] failed: the sub-agent crashed (RuntimeError: boom).")
    assert "Files changed: a.txt" in result


def test_a_display_bug_on_the_main_thread_keeps_the_report(tmp_path):
    agent, b, out, _ = make(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="w", prompt="task")]), ("ok", [])],
        "task": [("", [WRITE]), ("wrote a.txt", [])]})

    def broken(*_a, **_k):
        raise ValueError("render bug")

    agent._show_result = broken
    assert agent.run_turn("go").status == "done"
    result = next(m for m in requests_of(b, "go")[1][1] if m["role"] == "tool")["content"]
    assert result == "wrote a.txt\n\n[shh-code: files this sub-agent changed: a.txt]"  # the footer is shh-code's, from Write
    assert "could not be shown (ValueError: render bug); their results are unaffected" in out.getvalue()


def test_an_internal_error_in_the_batch_still_answers_every_call(tmp_path, monkeypatch):
    from shh_code import subagent

    agent, b, out, _ = make(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="w", prompt="task")]), ("ok", [])],
        "task": [("", [WRITE]), ("wrote a.txt", [])]})
    real = subagent.MainThread.serve
    calls = {"n": 0}

    def serve(self, timeout=subagent.POLL):
        calls["n"] += 1
        if calls["n"] == 1:
            raise KeyError("bug")
        return real(self, timeout)

    monkeypatch.setattr(subagent.MainThread, "serve", serve)
    assert agent.run_turn("go").status == "done"
    result = next(m for m in requests_of(b, "go")[1][1] if m["role"] == "tool")["content"]
    assert result.startswith("[error] failed: shh-code hit an internal error while running the sub-agents "
                             "(KeyError: 'bug')")
    assert "Internal error while running the sub-agents" in out.getvalue()


def test_truncated_report_stays_readable_after_resume_and_ids_never_collide(tmp_path):
    old_note = (f'[report truncated at {MAX_REPORT_CHARS} of 40000 chars; full text saved; call '
                f'AgentResult(id="general#1", offset={MAX_REPORT_CHARS}) to read more]')
    saved = [{"role": "user", "content": first_turn_context() + "go"},
             {"role": "assistant", "content": "", "tool_calls": [
                 {"id": "a1", "type": "function", "function": {"name": "Agent", "arguments": "{}"}}]},
             {"role": "tool", "tool_call_id": "a1", "content": "OLD" + old_note},
             {"role": "assistant", "content": "ok"}]
    agent, b, _, _ = make(tmp_path, {
        "go": [("", [tc("Agent", "a2", description="w", prompt="small")]), ("ok", [])],
        "small": [("NEW REPORT", [])]})
    agent.restore(saved, reports=[{"label": "general#1", "report": "OLD" + "x" * 40000}])
    assert agent.agent_reports["general#1"].startswith("OLDx")
    agent.run_turn("go")
    assert agent.agent_reports["general#1"].startswith("OLDx")  # the old note still reads the old report
    assert agent.agent_reports["general#2"] == "NEW REPORT"


def test_resume_without_saved_reports_still_numbers_past_old_notes(tmp_path):
    agent, _, _, _ = make(tmp_path, {})
    agent.restore([{"role": "user", "content": first_turn_context() + "x"},
                   {"role": "tool", "tool_call_id": "a1", "content": 'call AgentResult(id="explore#7", offset=1)'}])
    assert agent._agent_seq == 7



def test_lifecycle_log_has_events_and_no_content(tmp_path, monkeypatch):
    import json

    log = tmp_path / "sub.log"
    monkeypatch.setenv("SHH_CODE_SUBAGENT_LOG", str(log))
    work = tmp_path / "w"
    work.mkdir()
    run(work, [("", [WRITE]), {"reasoning": "SECRET-THOUGHT"}, {"reasoning": "SECRET-REPORT"}])
    text = log.read_text()
    assert "SECRET" not in text and "alpha" not in text and "task" not in text
    events = [json.loads(line) for line in text.splitlines()]
    assert [e["event"] for e in events] == ["start", "reply", "reply", "ask_report", "reply", "end"]
    assert events[2]["text_chars"] == 0 and events[2]["reasoning_chars"] == len("SECRET-THOUGHT")
    assert events[4]["tools_offered"] is False
    assert events[-1]["status"] == "ok" and events[-1]["reasoning_only"] is True and events[-1]["error"] is None
    assert oct(log.stat().st_mode & 0o777) == "0o600"

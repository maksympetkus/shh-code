"""Phase 11 session work: local times everywhere, a readable `sessions show`, cancelled turns, compaction and
model-switch records, and no file for a run whose first request fails. Offline; the recorder is driven with a
small fake agent so these tests do not depend on agent.py."""
import time
from types import SimpleNamespace

import pytest

from shh_code import session_cli
from shh_code.backends.base import AttestationReport, BackendError, Check
from shh_code.recorder import INTERRUPTED, SessionRecorder, attestation_facts, format_audit
from shh_code.sessions import SessionError, SessionInfo, SessionStore, default_data_dir, display_time
from test_session_cli import env  # noqa: F401  (the CLI fixture)

CTX = "<context>Today's date: 2026-10-07</context>\n\n"


@pytest.fixture
def berlin(monkeypatch):
    monkeypatch.setenv("TZ", "Europe/Berlin")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


class UI:
    def __init__(self):
        self.lines = []

    def info(self, text):
        self.lines.append(("info", text))

    def warn(self, text):
        self.lines.append(("warn", text))


class Totals:
    prompt = completion = cached = 0
    requests = 1
    provenance = "estimate"


class Usage:
    turn = 1

    def turn_totals(self, label=None):
        return Totals()

    def agents(self):
        return []

    def snapshot(self):
        return {}


def report(model="m-one"):
    return AttestationReport("stub", model, "NEAR", "0xabc", [Check("cpu", True, "ok")],
                             audit={"enclave_host": f"{model}.enclave", "release": "org/repo@v1", "gpus": 8,
                                    "attested_at": 1_760_000_000.0})


def fake_agent(history):
    backend = SimpleNamespace(name="stub", strict=True, last_report=report())
    return SimpleNamespace(backend=backend, history=history, usage=Usage(), subagent_reports=[],
                           verification_log=[{"agent": "main", "byte_binding": True, "line": ""}],
                           todos=SimpleNamespace(items=lambda: []))


def store():
    return SessionStore(fsync=False)


def recorder(st=None, **kw):
    return SessionRecorder(st if st is not None else store(), "/proj", {"backend": "tinfoil", "model": "m-one",
                                                                        "cwd": "/proj"}, UI(), **kw)


def load(rec, reopen=False):
    """Load what `rec` has written so far; the writer's lock is released for it and taken again if asked."""
    st, sid = rec.store, rec.session_id
    rec.close()
    s = st.load(sid, "/proj")
    if reopen:
        rec.writer = st.open_append(sid, "/proj")
    return s


def files():
    d = default_data_dir()
    return sorted(d.rglob("*.vcs")) if d.exists() else []


SYS = {"role": "system", "content": "sys"}


# ---------------------------------------------------------------- 1. time zones

def test_display_time_is_local_with_offset(berlin):
    assert display_time("2026-10-07T12:03:00Z") == "2026-10-07 14:03 +02:00"
    assert display_time("2026-01-07T12:03:00+00:00") == "2026-01-07 13:03 +01:00"
    assert display_time("2026-10-07T12:03:00") == "2026-10-07 14:03 +02:00"  # no offset: stored as UTC
    assert display_time(1_760_000_000.0) == "2025-10-09 10:53 +02:00"
    assert display_time("not a time") == "not a time" and display_time(None) == "?"


def test_every_display_uses_local_time(berlin):
    a = {"type": "audit", "turn": 1, "timestamp": "2026-10-07T12:03:00Z", "backend": "stub", "model": "m",
         "attested_at": "2026-10-07T12:00:00Z", "strict": True, "strict_result": "pass", "replies_verified": 1}
    line = format_audit(a)
    assert "2026-10-07 14:03 +02:00" in line and "attested 2026-10-07 14:00 +02:00" in line and "Z" not in line
    # a session row shows when the session was last used (its file's mtime): the list is in that order
    info = SessionInfo(id="0" * 16, path=None, mtime=1_760_000_000.0, title="t", created="2026-10-07T12:03:00Z",
                       turns=1)
    assert "2025-10-09 10:53 +02:00" in session_cli.session_row(info)

    rec = recorder()
    agent = fake_agent([SYS, {"role": "user", "content": CTX + "hi"}, {"role": "assistant", "content": "yo"}])
    rec.end_turn(agent, "hi", "done")
    stored = rec.audits[0]["timestamp"]
    assert stored.endswith("Z")  # stored in UTC
    s = load(rec)
    assert s.meta["created"].endswith("Z")
    text = "\n".join(session_cli.show_lines(s))
    assert f"created {display_time(s.meta['created'])}" in text and "+02:00" in text


# ---------------------------------------------------------------- 2. sessions show

def _saved(history, rec=None):
    rec = rec or recorder()
    rec.end_turn(fake_agent(history), "q", "done")
    return load(rec)


def test_show_names_native_tools_and_hides_the_context_block():
    ctx = ("<context>Today's date: 2026-10-07\n<project_instructions path=\"AGENTS.md\">\nUse tabs. A literal "
           "<context>nested</context> tag.\n</project_instructions></context>\n\n")
    s = _saved([SYS, {"role": "user", "content": ctx + "fix the bug"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "call_7", "type": "function", "function": {"name": "Read", "arguments": '{"path": "a"}'}}]},
                {"role": "tool", "tool_call_id": "call_7", "content": "file body"},
                {"role": "assistant", "content": "done"},
                {"role": "user", "content": "<context>typed by me</context> later"},
                {"role": "assistant", "content": "ok"}])
    lines = session_cli.show_lines(s)
    text = "\n".join(lines)
    assert "[tool result: Read]" in text and "call_7" not in text
    assert lines[lines.index("[you]") + 1] == "fix the bug"
    assert "Use tabs" not in text and "Today's date" not in text
    assert "<context>typed by me</context> later" in text  # only the first prompt carries the agent's block
    assert "  → Read(" in text


def test_show_names_emulated_tools():
    s = _saved([SYS, {"role": "user", "content": CTX + "look"},
                {"role": "assistant", "content": 'Reading.\n<tool_call>{"name": "Grep", "arguments": '
                                                 '{"pattern": "x"}}</tool_call>'},
                {"role": "user", "content": '<tool_result name="Grep" id="call_1" status="ok">\nhit\n</tool_result>'
                                            '\n\n<tool_result name="Bash" id="call_2" status="error">\nnope\n'
                                            '</tool_result>'},
                {"role": "assistant", "content": "found it"}])
    text = "\n".join(session_cli.show_lines(s))
    assert "[tool result: Grep]\nhit" in text and "[tool result: Bash, error]\nnope" in text
    assert "  → Grep(" in text and "<tool_call>" not in text and "call_1" not in text
    assert s.turns == 1


def test_strip_context_leaves_other_text_alone():
    assert session_cli.strip_context("plain") == "plain"
    assert session_cli.strip_context("<context>unclosed") == "<context>unclosed"
    assert session_cli.strip_context("<context>a</context>\n\nb") == "b"


# ---------------------------------------------------------------- 3. cancelled turns

def test_cancelled_turn_is_saved_with_the_marker_and_shown():
    rec = recorder()
    history = [SYS, {"role": "user", "content": CTX + "first"}, {"role": "assistant", "content": "one"}]
    agent = fake_agent(history)
    rec.end_turn(agent, "first", "done")
    history += [{"role": "user", "content": "second"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "call_2", "type": "function", "function": {"name": "Bash", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "call_2", "content": "cancelled"},
                {"role": "assistant", "content": INTERRUPTED}]
    rec.end_turn(agent, "second", "cancelled")
    s = load(rec, reopen=True)
    assert s.messages == history[1:]  # exactly what a resumed agent re-sends: no unanswered prompt
    assert s.audits[-1]["turn_status"] == "cancelled" and s.turns == 2
    text = "\n".join(session_cli.show_lines(s))
    assert "[tool result: Bash]\ncancelled" in text and "(interrupted by the user; no reply)" in text
    assert "turn ended: cancelled" in text
    # the next turn goes on after the marker without rewriting anything
    history += [{"role": "user", "content": "third"}, {"role": "assistant", "content": "three"}]
    rec.end_turn(agent, "third", "done")
    s = load(rec)
    assert s.messages == history[1:] and not any(r.get("continues") for r in s.records)


def test_cancelled_first_turn_with_a_reply_creates_the_session():
    rec = recorder()
    history = [SYS, {"role": "user", "content": CTX + "go"},
               {"role": "assistant", "content": "", "tool_calls": [
                   {"id": "call_1", "type": "function", "function": {"name": "LS", "arguments": "{}"}}]},
               {"role": "tool", "tool_call_id": "call_1", "content": "cancelled"},
               {"role": "assistant", "content": INTERRUPTED}]
    rec.end_turn(fake_agent(history), "go", "cancelled")
    assert load(rec).messages == history[1:]


# ---------------------------------------------------------------- 4a. compaction

def test_compaction_resumes_exactly_the_compacted_history():
    st = store()
    rec = recorder(st)
    history = [SYS, {"role": "user", "content": CTX + "a"}, {"role": "assistant", "content": "A"},
               {"role": "user", "content": "b"}, {"role": "assistant", "content": "B"}]
    agent = fake_agent(history)
    rec.end_turn(agent, "a", "done")
    # next turn: the prompt goes in, then the agent compacts before the request
    history.append({"role": "user", "content": "c"})
    summary = {"role": "user", "content": "[summary] a/A discussed"}
    history[:] = [SYS, summary] + history[3:]  # kept: b, B, c
    rec.record_compaction(agent, {"replaced": 2, "trigger": "auto", "tokens_before": 9000})
    history.append({"role": "assistant", "content": "C"})
    rec.end_turn(agent, "c", "done")

    s = load(rec)
    assert s.messages == history[1:]
    comp = [r for r in s.records if r["type"] == "compaction"]
    assert len(comp) == 1 and comp[0]["kept_saved"] == 2 and comp[0]["kept"] == history[2:5]
    assert comp[0]["verified"]["strict"] is True and comp[0]["verified"]["byte_binding"] is True
    # the transcript keeps everything once, with a marker where the summary took over
    msgs = [m.get("content") for m in s.transcript if "role" in m]
    assert msgs == [CTX + "a", "A", "b", "B", "c", "C"] and s.turns == 3
    text = "\n".join(session_cli.show_lines(s))
    assert "--- compacted" in text and "[summary] a/A discussed" in text and text.count("\nB\n") == 1
    kinds = [a.get("type", "audit") for a in s.audits]
    assert kinds == ["audit", "compaction", "audit"] and [a["turn"] for a in s.audits if "turn" in a] == [1, 2]
    assert "compaction · " in format_audit(s.audits[1]) and "2 earlier messages summarized, 3 kept" in \
        format_audit(s.audits[1])
    # a resumed recorder appends after the compacted history
    w = st.open_append(rec.session_id, "/proj")
    rec2 = recorder(st, writer=w, loaded=w.loaded)
    history += [{"role": "user", "content": "d"}, {"role": "assistant", "content": "D"}]
    rec2.end_turn(fake_agent(history), "d", "done")
    rec2.close()
    assert st.load(rec.session_id, "/proj").messages == history[1:]


def test_compaction_before_the_file_exists_and_between_turns():
    st = store()
    rec = recorder(st)
    history = [SYS, {"role": "user", "content": CTX + "big"}]
    agent = fake_agent(history)
    history[:] = [SYS, {"role": "user", "content": "[summary] big"}]
    rec.record_compaction(agent, {"replaced": 1})
    assert files() == []  # not before the first answered turn
    history.append({"role": "assistant", "content": "answer"})
    rec.end_turn(agent, "big", "done")
    s = load(rec, reopen=True)
    assert s.messages == history[1:]
    assert [r["type"] for r in s.records[1:3]] == ["compaction", "usage"]
    # /compact between turns is written at once
    history[:] = [SYS, {"role": "user", "content": "[summary 2]"}, {"role": "assistant", "content": "answer"}]
    rec.record_compaction(agent, {"replaced": 1, "verified": {"strict": False, "byte_binding": None}})
    s = load(rec)
    assert s.messages == history[1:]
    assert "summary verified (strict off, byte binding unknown)" in format_audit(s.audits[-1])


def test_compaction_incognito_stays_in_memory():
    rec = SessionRecorder(None, "/proj", {"model": "m-one"}, UI())
    history = [SYS, {"role": "user", "content": "[summary]"}, {"role": "assistant", "content": "x"}]
    rec.record_compaction(fake_agent(history), {"replaced": 4})
    rec.model_switch("m-one", "m-two", report("m-two"))
    assert [a["type"] for a in rec.audits] == ["compaction", "model_switch"] and files() == []


def test_bad_compaction_and_switch_records_are_refused():
    st = store()
    w = st.new_session({"title": "t"}, "/proj")
    for bad in ({"type": "compaction", "summary_message": {"role": "system", "content": "x"}, "kept": []},
                {"type": "compaction", "summary_message": {"role": "user", "content": "x"}, "kept": "no"},
                {"type": "compaction", "summary_message": {"role": "user", "content": "x"}, "kept": [],
                 "kept_saved": 1},
                {"type": "model_switch", "from": "a"}):
        with pytest.raises(SessionError):
            w.append(bad)
    w.close()


# ---------------------------------------------------------------- 4b. model switch

def test_model_switch_is_recorded_shown_and_restored(berlin):
    st = store()
    rec = recorder(st)
    history = [SYS, {"role": "user", "content": CTX + "a"}, {"role": "assistant", "content": "A"}]
    agent = fake_agent(history)
    rec.model_switch("m-one", "m-two", report("m-two"))  # before the file exists: written with the first turn
    assert files() == []
    rec.end_turn(agent, "a", "done")
    rec.model_switch("m-two", "m-three", attestation_facts(report("m-three")), backend="tinfoil")
    assert rec.meta["model"] == "m-three"  # /clear starts the next session on it
    s = load(rec)
    assert s.model == s.meta["model"] == "m-three" and s.meta["started_model"] == "m-one"
    sw = [a for a in s.audits if a.get("type") == "model_switch"]
    assert [(a["from"], a["to"]) for a in sw] == [("m-one", "m-two"), ("m-two", "m-three")]
    assert sw[1]["attestation"]["enclave_host"] == "m-three.enclave" and sw[1]["attestation"]["attestation_ok"]
    line = format_audit(sw[1])
    assert line.startswith("model switch · ") and "m-two → m-three (tinfoil)" in line and "+02:00" in line
    assert "attestation ok" in line
    text = "\n".join(session_cli.show_lines(s))
    assert "--- switched model: m-two → m-three" in text and "m-three (started on m-one)" in text
    info = st.list_sessions("/proj")[0]
    assert info.model == "m-three"


# ---------------------------------------------------------------- 5. no file for a failed first request

def test_failed_first_request_leaves_no_file_then_the_next_turn_saves_it():
    rec = recorder()
    history = [SYS, {"role": "user", "content": CTX + "hello"}]
    agent = fake_agent(history)
    agent.verification_log.clear()
    rec.end_turn(agent, "hello", "backend_error")
    assert files() == [] and rec.session_id is None
    rec.end_turn(agent, "x", "cancelled")  # Ctrl-C before any reply: still nothing
    history[1]["content"] += "\n\nagain"
    history.append({"role": "assistant", "content": "hi"})
    rec.end_turn(agent, "again", "done")
    (f,) = files()
    s = load(rec)
    assert s.messages == history[1:]
    assert [a["turn_status"] for a in s.audits] == ["backend_error", "cancelled", "done"]


def test_bad_api_key_run_writes_no_session(env, capsys):
    env.replies(BackendError("HTTP 401: invalid API key"))
    env.run("-p", "hello")
    assert env.files() == []
    data = default_data_dir()
    assert not data.exists() or not any(p.is_file() for p in data.rglob("*"))

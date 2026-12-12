"""Sub-agents stopped mid-task (a reply failed verification, or their own request failed) are kept and can be
resumed (kept.py). Offline, with the scripted backend of test_subagents."""
import io
import json

from prompt_echo import echoed
from shh_code import kept as kept_mod
from shh_code.agent import Agent
from shh_code.backends.base import ChecksUnavailable, VerificationError
from shh_code.kept import DROPPED_HEAD, MAX_KEPT, RESUMED_HEAD, KeptAgent, KeptAgents, settle
from shh_code.permissions import Permissions
from shh_code.recorder import SessionRecorder
from shh_code.sessions import SessionStore
from shh_code.tools import NOTE_TAG
from shh_code.ui import UI
from test_subagent_resilience import Fake
from test_subagents import Script, requests_of, tc


class Attesting(Script):
    """Script whose ensure_session is logged (and can fail), with every send logged in the same list."""

    def __init__(self, script, log, **kw):
        super().__init__(script, **kw)
        self.log = log
        self.attest_fails = 0  # how many ensure_session calls still fail

    def ensure_session(self):
        self.log.append("attest")
        if self.attest_fails:
            self.attest_fails -= 1
            raise VerificationError("the new attestation did not pass every check")

    def chat_stream(self, messages, **kw):
        self.log.append("send")
        yield from super().chat_stream(messages, **kw)


def build(tmp_path, script, *, answers=("y",), interactive=True, recorder=None, native=True, backend=None):
    log = []
    backend = backend or Attesting(script, log, native=native)
    asked = []
    pending = list(answers)

    def ask(question):
        asked.append(question)
        log.append("ask")
        return pending.pop(0) if pending else "y"

    out = io.StringIO()
    ui = UI(out=out, err=out, color=False)
    agent = Agent(backend, echoed(Permissions(interactive=interactive, input_fn=ask)), ui, cwd=tmp_path)
    if recorder is not None:
        agent.recorder = recorder(ui)
    return agent, backend, out, asked, log


def two_steps(notes):
    """A sub-agent that reads a file, then (its second reply) is forged."""
    return {"go": [("", [tc("Agent", "a1", description="read the notes", prompt="task one")])],
            "task one": [("Reading.", [tc("Read", "r1", path=str(notes))]),
                         ("FORGED TEXT", [], VerificationError("forged frame"))]}


def last_user(messages):
    return next(m["content"] for m in reversed(messages) if m["role"] == "user")


# ---------------------------------------------------------------- keeping

def test_a_verification_failure_keeps_the_sub_agent_minus_the_failed_reply(tmp_path):
    notes = tmp_path / "notes.md"
    notes.write_text("alpha\n")
    agent, b, out, asked, _ = build(tmp_path, two_steps(notes))
    assert agent.run_turn("go").status == "verification_failed"
    [k] = agent.kept.items
    assert (k.label, k.kind, k.prompt, k.call_id) == ("general#1", "general", "task one", "a1")
    roles = [m["role"] for m in k.messages]
    assert roles == ["user", "assistant", "tool"]  # the prompt, the verified reply with its call, the result
    assert "alpha" in k.messages[-1]["content"]
    assert "FORGED" not in json.dumps(k.messages)
    assert k.tools_used == ["Read"] and k.files_read == [str(notes)]
    assert k.needs_note is False  # its next request is the one that failed: it goes on by itself
    # the parent's call says it was kept, not "not run"
    result = next(m["content"] for m in agent.history if m["role"] == "tool" and m["tool_call_id"] == "a1")
    assert "kept this sub-agent's conversation" in result
    assert not asked


def test_siblings_still_running_are_kept_too(tmp_path):
    notes = tmp_path / "notes.md"
    notes.write_text("alpha\n")
    script = {"go": [{"text": "", "calls": [tc("Agent", "a1", description="bad", prompt="bad one"),
                                             tc("Agent", "a2", description="slow", prompt="slow one")]}],
              "bad one": [{"text": "", "calls": [tc("Read", "r1", path=str(notes))]},
                          {"text": "", "hold": 0.3, "raise": VerificationError("forged frame")}],
              "slow one": [{"text": "", "calls": [tc("Read", "r2", path=str(notes))]},
                           {"text": "late", "hold": 1.5}]}
    backend = Fake(script)
    out = io.StringIO()
    agent = Agent(backend, echoed(Permissions(interactive=True, input_fn=lambda q: "y")),
                  UI(out=out, err=out, color=False), cwd=tmp_path)
    assert agent.run_turn("go").status == "verification_failed"
    by_label = {k.label: k for k in agent.kept.items}
    assert set(by_label) == {"general#1", "general#2"}
    assert "sibling" in by_label["general#2"].reason
    assert kept_mod.SIBLING in by_label["general#2"].note
    assert all("late" not in json.dumps(k.messages) for k in agent.kept.items)


def test_checks_unavailable_keeps_the_sub_agent_and_the_turn_goes_on(tmp_path):
    notes = tmp_path / "notes.md"
    notes.write_text("alpha\n")
    script = {"go": [("", [tc("Agent", "a1", description="read", prompt="task one")]), ("parent done", [])],
              "task one": [("Reading.", [tc("Read", "r1", path=str(notes))]),
                           ("", [], ChecksUnavailable("couldn't verify m: AMD's KDS is not answering (HTTP 500)"))]}
    agent, b, out, asked, _ = build(tmp_path, script)
    r = agent.run_turn("go")
    assert r.status == "done" and r.text == "parent done"
    [k] = agent.kept.items
    assert "AMD's KDS" in k.reason and [m["role"] for m in k.messages] == ["user", "assistant", "tool"]
    result = next(m["content"] for m in agent.history if m["role"] == "tool" and m["tool_call_id"] == "a1")
    assert "Files read:" in result and "kept this sub-agent's conversation" in result  # partial work as before


def test_an_incomplete_sequence_is_trimmed():
    native = [{"role": "user", "content": "task"},
              {"role": "assistant", "content": "", "tool_calls": [
                  {"id": "c1", "type": "function", "function": {"name": "Read", "arguments": "{}"}},
                  {"id": "c2", "type": "function", "function": {"name": "Bash", "arguments": "{}"}}]},
              {"role": "tool", "tool_call_id": "c1", "content": "ok"}]
    msgs, cut = settle(native, native=True)
    assert msgs == native[:1] and cut == ["Read", "Bash"]
    emulated = [{"role": "user", "content": "task"},
                {"role": "assistant", "content": '<tool_call>{"name": "Read", "arguments": {"path": "a"}}</tool_call>'}]
    msgs, cut = settle(emulated, native=False)
    assert msgs == emulated[:1] and cut == ["Read"]
    ended = [{"role": "user", "content": "task"}, {"role": "assistant", "content": "[interrupted by user]"}]
    assert settle(ended, native=True) == (ended[:1], [])
    k = KeptAgent("x", "general#1", "general", "m", "task", messages=msgs, note=kept_mod.TRIMMED.format(names="Read"))
    assert "Read" in k.resume_note() and "cut off" in k.resume_note()


def test_the_number_kept_is_capped():
    class Rec:
        records = []

        def kept_change(self, r):
            self.records.append(r)

    owner = type("Owner", (), {"recorder": Rec()})()
    kept = KeptAgents(owner)
    for i in range(MAX_KEPT + 2):
        kept.keep(KeptAgent(f"id{i}", f"general#{i}", "general", "m", "p", messages=[{"role": "user", "content": "p"}]))
    assert [k.id for k in kept.items] == [f"id{i}" for i in range(2, MAX_KEPT + 2)]
    drops = [r for r in owner.recorder.records if r["action"] == "drop"]
    assert [(r["id"], r["why"]) for r in drops] == [("id0", "cap"), ("id1", "cap")]


# ---------------------------------------------------------------- the question and resuming

def resumable(notes):
    script = two_steps(notes)
    script["go"].append(lambda: ("PARENT-REPLY", []))
    script["task one"].append(("SUB-REPORT: alpha found", []))
    return script


def test_nothing_is_sent_or_asked_before_attestation_passes(tmp_path):
    notes = tmp_path / "notes.md"
    notes.write_text("alpha\n")
    agent, b, out, asked, log = build(tmp_path, resumable(notes))
    agent.run_turn("go")
    log.clear()
    b.attest_fails = 1
    assert agent.run_turn("next").status == "verification_failed"
    assert log == ["attest"]  # no question, no request
    assert len(agent.kept.items) == 1
    assert agent.run_turn("again").status == "done"
    assert log[1:4] == ["attest", "ask", "send"]


def test_yes_resumes_from_the_kept_conversation_and_the_parent_gets_a_labelled_report(tmp_path):
    notes = tmp_path / "notes.md"
    notes.write_text("alpha\n")
    agent, b, out, asked, log = build(tmp_path, resumable(notes))
    agent.run_turn("go")
    r = agent.run_turn("what now?")
    assert r.status == "done" and r.text == "PARENT-REPLY"
    [question] = asked
    assert "1 sub-agent was stopped mid-task:" in question
    assert "general#1 (read the notes, ran " in question and "tokens to resend" in question
    assert question.rstrip().endswith("Resume it? [y]es / [n]o:")
    subs = requests_of(b, "task one")
    assert len(subs) == 3  # read, the forged one, then the resumed one
    resumed = subs[2][1]
    assert resumed[1:] == subs[1][1][1:]  # the same conversation as the request that failed: nothing redone
    parent_last = last_user(requests_of(b, "go")[-1][1])
    assert parent_last.startswith("what now?")  # the user's words first, then shh-code's note
    note = parent_last[len("what now?"):]
    assert f"<{NOTE_TAG}>" in note and RESUMED_HEAD in note and "SUB-REPORT: alpha found" in note
    assert "[general#1 (Agent call a1): read the notes; finished]" in note
    assert agent.kept.items == []


def test_no_drops_them_and_hands_on_the_partial_work(tmp_path):
    notes = tmp_path / "notes.md"
    notes.write_text("alpha\n")
    agent, b, out, asked, log = build(tmp_path, resumable(notes), answers=("n",))
    agent.run_turn("go")
    assert agent.run_turn("never mind").status == "done"
    assert len(requests_of(b, "task one")) == 2  # not resumed
    note = last_user(requests_of(b, "go")[-1][1])
    assert DROPPED_HEAD in note and "Files read:" in note and "Tools used: Read x1" in note
    assert agent.kept.items == []


def test_no_answer_keeps_them_for_later(tmp_path):
    notes = tmp_path / "notes.md"
    notes.write_text("alpha\n")
    agent, b, out, asked, log = build(tmp_path, resumable(notes), answers=("", "y"))
    agent.run_turn("go")
    agent.run_turn("hm")
    assert len(agent.kept.items) == 1 and "Kept for now" in out.getvalue()


def test_without_a_terminal_they_are_kept_and_not_asked_about(tmp_path):
    notes = tmp_path / "notes.md"
    notes.write_text("alpha\n")
    agent, b, out, asked, log = build(tmp_path, resumable(notes), interactive=False)
    agent.run_turn("go")
    assert len(agent.kept.items) == 1
    assert "not resumed without a terminal" in out.getvalue()
    out.truncate(0)
    agent.run_turn("next")
    assert not asked and len(agent.kept.items) == 1 and "attest" not in log


# ---------------------------------------------------------------- the session record

def recording(store, tmp_path):
    def make(ui):
        return SessionRecorder(store, str(tmp_path), {"backend": "script", "model": "m"}, ui)
    return make


def test_the_kept_record_survives_a_restart_and_is_offered_again(tmp_path):
    notes = tmp_path / "notes.md"
    notes.write_text("alpha\n")
    store = SessionStore(tmp_path / "data", tmp_path / "config")
    agent, b, out, asked, log = build(tmp_path, resumable(notes), recorder=recording(store, tmp_path))
    agent.run_turn("go")
    sid = agent.recorder.session_id
    agent.recorder.close()
    loaded = store.load(sid, str(tmp_path))
    assert [k["label"] for k in loaded.kept] == ["general#1"]
    assert "FORGED" not in json.dumps(loaded.kept)
    # a new run: -c restores it, and the next message asks
    script = {"go": [("PARENT-REPLY", [])], "task one": [("SUB-REPORT: alpha found", [])]}
    agent2, b2, out2, asked2, _ = build(tmp_path, script)
    agent2.restore(loaded.messages, loaded.todos, loaded.subagent_summaries, loaded.todos_now, kept=loaded.kept)
    assert [k.label for k in agent2.kept.items] == ["general#1"]
    assert agent2.run_turn("continue").status == "done"
    assert asked2 and "Resume it?" in asked2[0]
    assert len(requests_of(b2, "task one")) == 1  # resumed from the kept history, not started over
    assert requests_of(b2, "task one")[0][1][-1]["role"] == "tool"


def test_resumed_and_dropped_are_recorded(tmp_path):
    notes = tmp_path / "notes.md"
    notes.write_text("alpha\n")
    store = SessionStore(tmp_path / "data", tmp_path / "config")
    agent, b, out, asked, log = build(tmp_path, resumable(notes), recorder=recording(store, tmp_path))
    agent.run_turn("go")
    agent.run_turn("next")
    sid = agent.recorder.session_id
    agent.recorder.close()
    assert store.load(sid, str(tmp_path)).kept == []


def test_incognito_keeps_them_in_memory_and_writes_nothing(tmp_path):
    notes = tmp_path / "notes.md"
    notes.write_text("alpha\n")
    data = tmp_path / "data"
    store = SessionStore(data, tmp_path / "config")
    agent, b, out, asked, log = build(
        tmp_path, resumable(notes),
        recorder=lambda ui: SessionRecorder(None, str(tmp_path), {"backend": "script", "model": "m"}, ui))
    agent.run_turn("go")
    assert len(agent.kept.items) == 1
    assert not data.exists() or not any(p.is_file() for p in data.rglob("*"))
    assert store.list_sessions(str(tmp_path)) == []


def test_agents_resume_runs_them_without_asking_and_holds_the_report_for_the_next_message(tmp_path):
    notes = tmp_path / "notes.md"
    notes.write_text("alpha\n")
    agent, b, out, asked, log = build(tmp_path, resumable(notes))
    agent.run_turn("go")
    [k] = agent.kept.items
    r = agent.run_turn("", add=False, kept_only=[k.id])
    assert r.status == "done" and not asked
    assert agent.kept.items == []
    assert len(requests_of(b, "go")) == 1  # no reply of the parent's yet
    assert agent.history[-1]["role"] == "user" and RESUMED_HEAD in agent.history[-1]["content"]
    agent.run_turn("and?")
    last = last_user(requests_of(b, "go")[-1][1])
    assert last.index(RESUMED_HEAD) < last.index("and?")

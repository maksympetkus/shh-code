"""After web content: memory writes need the user's own request in the latest message (main agent, via a
sub-agent's taint, and after resume). Web calls and the websearch enclave go into the turn's audit record and
the saved session."""
from types import SimpleNamespace

import pytest

from shh_code import cli
from shh_code.memory import Memory, MemoryStore
from shh_code.recorder import SessionRecorder, format_audit
from shh_code.sessions import SessionStore
from shh_code.ui import UI
from shh_code.web.webtools import MEMORY_AFTER_WEB, memory_intent, session_tainted
from web_fakes import make, tc, tool_results


def mem(tmp_path):
    return Memory(MemoryStore(SessionStore(fsync=False), tmp_path, fsync=False))


def write(cid):
    return tc("MemoryWrite", cid, scope="user", title="Likes tabs", body="the user prefers tabs")


def fetch(cid):
    return tc("WebFetch", cid, url="https://example.org/", question="q?")


@pytest.mark.parametrize("text,ok", [
    ("remember that I like tabs", True), ("Please MEMORIZE this", True), ("add it to memory", True),
    ("forget that tabs note", True), ("/memory add", True), ("memorise it", True), ("remember this", True),
    ("save this to memory", True), ("add to memory: tabs", True), ("Forget this.", True),
    ("delete that memory", True), ("update the saved memory about tabs", True), ("save it in your memory", True),
    ("sounds good, save it", False), ("yes", False), ("", False), (None, False), ("remembering", False),
    ("fix the memory leak", False), ("memory usage is too high", False), ("update the memory allocator", False),
    ("don't forget that the tests need -x", False), ("forget it, use spaces", False), ("I remember now", False),
    ("check src/memory.py", False), ("what memories do you have?", False), ("look at /memory/usage", False)])
def test_memory_intent(text, ok):
    assert memory_intent(text) is ok


def test_memory_write_refused_after_web_until_the_user_asks(tmp_path):
    memory = mem(tmp_path)
    agent, model, fake, prompts, out = make(tmp_path, {
        "look it up": [("", [fetch("c1")]), ("found", [])],
        }, memory=memory)
    assert agent.run_turn("look it up").status == "done" and agent.web_tainted
    model.script["look it up"] += [("", [write("c2")]), ("asked", []), ("", [write("c3")]), ("saved", [])]
    prompts.clear()
    assert agent.run_turn("sounds good, save it").status == "done"
    assert tool_results(agent)[-1] == f"[error] {MEMORY_AFTER_WEB}"
    assert prompts == [] and memory.store.all() == []  # refused before any question, nothing written
    assert agent.run_turn("ok, remember that I like tabs").status == "done"
    assert len(prompts) == 1 and "MemoryWrite" in prompts[0]
    assert [e.title for e in memory.store.all()] == ["Likes tabs"]


def test_no_web_no_rule(tmp_path):
    memory = mem(tmp_path)
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [write("c1")]), ("done", [])]}, memory=memory)
    assert agent.run_turn("go").status == "done" and len(memory.store.all()) == 1


def test_sub_agent_web_use_taints_the_main_conversation(tmp_path):
    memory = mem(tmp_path)
    agent, model, fake, prompts, _ = make(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="look", prompt="find x")]), ("done", []),
               ("", [write("c2")]), ("refused", [])],
        "find x": [("", [fetch("s1")]), ("x found", [])]}, memory=memory)
    assert agent.run_turn("go").status == "done"
    assert agent.web_tainted
    agent.run_turn("save that")
    assert tool_results(agent)[-1] == f"[error] {MEMORY_AFTER_WEB}" and memory.store.all() == []


def test_clear_resets_the_taint(tmp_path):
    agent, *_ = make(tmp_path, {"go": [("", [fetch("c1")]), ("done", [])]})
    agent.run_turn("go")
    assert agent.web_tainted
    agent.reset()
    assert not agent.web_tainted


def _session(tmp_path, agent):
    st = SessionStore(fsync=False)
    agent.recorder = SessionRecorder(st, str(tmp_path), {"backend": "tinfoil", "model": "m"}, UI())
    return st


def test_audit_record_and_session_log(tmp_path):
    agent, model, fake, prompts, _ = make(tmp_path, {
        "go": [("", [fetch("c1"), tc("WebSearch", "c2", query="tabs vs spaces", question="which?")]),
               ("done", [])]}, answers=["y", "s"])
    st = _session(tmp_path, agent)
    assert agent.run_turn("go").status == "denied"
    audit = agent.recorder.audits[-1]
    calls = audit["web"]
    assert calls[0] == {"agent": "main", "tool": "WebFetch", "backend": "tinfoil-then-local",
                        "url": "https://example.org/", "approved": True, "status": "ok",
                        "sources": ["https://example.org/"]}
    assert calls[1]["query"] == "tabs vs spaces" and calls[1]["approved"] is False
    assert audit["web_enclave"]["repo"] == "tinfoilsh/confidential-websearch" and audit["web_enclave"]["ehbp"]
    assert audit["web_tainted"] is True
    text = format_audit(audit)
    assert "web WebFetch via tinfoil-then-local · https://example.org/ · approved · 1 source" in text
    assert "web WebSearch via tinfoil-then-local" not in text and "WebSearch via tinfoil · tabs vs spaces · denied" in text
    assert "websearch enclave websearch.tinfoil.sh: tinfoilsh/confidential-websearch@v1.2.3 · SEV-SNP" in text
    assert "EHBP on" in text
    agent.recorder.close()
    loaded = st.load(agent.recorder.session_id, str(tmp_path))
    assert loaded.audits[-1]["web"] == calls and session_tainted(loaded)


def test_fallback_in_audit(tmp_path):
    from shh_code.web.types import WebError
    from web_fakes import FakeWeb
    agent, *_ = make(tmp_path, {"go": [("", [fetch("c1")]), ("done", [])]},
                     fake=FakeWeb(tinfoil_fetch_error=WebError("timeout")))
    _session(tmp_path, agent)
    agent.run_turn("go")
    line = format_audit(agent.recorder.audits[-1])
    assert "local fallback approved" in line


def test_taint_survives_resume(tmp_path):
    memory = mem(tmp_path)
    agent, *_ = make(tmp_path, {"go": [("", [fetch("c1")]), ("done", [])]})
    st = _session(tmp_path, agent)
    agent.run_turn("go")
    agent.recorder.close()
    loaded = st.load(agent.recorder.session_id, str(tmp_path))
    fresh, model, *_ = make(tmp_path, {"go": [("", [write("c2")]), ("refused", [])]}, memory=memory)
    fresh.restore(loaded.messages, loaded.todos)
    cli._restore_web_taint(fresh, loaded)
    assert fresh.web_tainted
    fresh.run_turn("save it")
    assert tool_results(fresh)[-1] == f"[error] {MEMORY_AFTER_WEB}"


def test_taint_from_audits_alone_survives_a_compacted_history():
    loaded = SimpleNamespace(audits=[{"type": "audit", "web_tainted": True}],
                             messages=[{"role": "user", "content": "summary of the earlier conversation"}])
    assert session_tainted(loaded)
    assert not session_tainted(SimpleNamespace(audits=[{"type": "audit"}], messages=[]))


def test_web_log_is_per_turn(tmp_path):
    agent, model, *_ = make(tmp_path, {"go": [("", [fetch("c1")]), ("done", []), ("plain", [])]})
    agent.run_turn("go")
    assert len(agent.web_log) == 1
    agent.run_turn("again")
    assert agent.web_log == []


def _tainted(tmp_path, memory, **kw):
    agent, model, fake, prompts, out = make(tmp_path, {"look it up": [("", [fetch("c1")]), ("found", [])]},
                                            memory=memory, **kw)
    assert agent.run_turn("look it up").status == "done" and agent.web_tainted
    prompts.clear()
    return agent, model, prompts


def test_memory_write_after_web_is_asked_every_time_without_always(tmp_path):
    memory = mem(tmp_path)
    agent, model, prompts = _tainted(tmp_path, memory, answers=["y", "a", "y", "y"])
    agent.permissions.always.add("MemoryWrite")  # an earlier "always" does not count after web content
    model.script["look it up"] += [("", [write("c2")]), ("saved", []), ("", [write("c3")]), ("saved", [])]
    assert agent.run_turn("remember this").status == "done"
    assert agent.run_turn("remember that too").status == "done"
    # "a" is no answer to this question: it is asked again (the text to save is already on screen above it)
    assert len(prompts) == 3 and prompts[0].endswith("\n" + prompts[1]) and prompts[1].startswith("Allow ")
    assert all(p.endswith("[y]es / [n]o, another way / [s]top: ") for p in prompts)
    assert "[a]lways" not in prompts[0] and len(memory.store.all()) == 2


def test_yes_does_not_cover_memory_writes_after_web(tmp_path):
    memory = mem(tmp_path)
    agent, model, prompts = _tainted(tmp_path, memory, auto_yes=True)  # the fetch is answered at a terminal
    agent.permissions.interactive = False
    model.script["look it up"] += [("", [write("c2")]), ("never", [])]
    result = agent.run_turn("remember this")
    assert result.status == "denied" and memory.store.all() == [] and prompts == []
    assert "--yes and always do not cover it" in tool_results(agent)[-1]


def test_yes_still_covers_memory_writes_without_web(tmp_path):
    memory = mem(tmp_path)
    agent, model, fake, prompts, _ = make(tmp_path, {"go": [("", [write("c1")]), ("done", [])]}, memory=memory,
                                          interactive=False, auto_yes=True)
    assert agent.run_turn("go").status == "done" and len(memory.store.all()) == 1


def test_memory_leak_is_not_a_memory_request(tmp_path):
    memory = mem(tmp_path)
    agent, model, prompts = _tainted(tmp_path, memory)
    model.script["look it up"] += [("", [write("c2")]), ("refused", [])]
    agent.run_turn("fix the memory leak")
    assert tool_results(agent)[-1] == f"[error] {MEMORY_AFTER_WEB}" and prompts == []

"""Sub-agents (the Agent tool) with a scripted backend, with native and with emulated (text) tool calls."""
import io
import json
import threading
import time

import pytest

from prompt_echo import echoed
from shh_code.agent import NO_NESTING, Agent
from shh_code.backends.base import (
    AGENTS,
    AttestationReport,
    Backend,
    Check,
    ModelInfo,
    ResponseVerification,
    StreamEvent,
    VerificationError,
)
from shh_code.permissions import Permissions
from shh_code.prompt import first_turn_context
from shh_code.status import StatusLine
from shh_code.subagent import MAX_REPORT_CHARS, MainThread
from shh_code.ui import UI


def without_context(text):
    """The first user message minus the date prefix the agent adds to it."""
    prefix = first_turn_context()
    assert text.startswith(prefix), "the first user message must start with the date context"
    return text[len(prefix):]


class Script(Backend):
    """Replies looked up by the conversation's first user message, so parent and sub-agents can be told apart
    even when their requests arrive at the same time from different threads.

    A reply is (text, native_calls) on a native backend or text with <tool_call> blocks on an emulated one;
    optionally followed by an exception raised after streaming, and a callable run before anything is sent."""

    name = "script"

    def __init__(self, script, *, native=True):
        super().__init__()
        self.native_tools = native
        self.script = {k: list(v) for k, v in script.items()}
        self.lock = threading.Lock()
        self.requests = []  # (key, messages, tools)
        self.dropped = 0

    def list_models(self):
        return [ModelInfo("m", "TEST")]

    def attest(self, model):
        return AttestationReport("script", model, "TEST", "", [Check("x", True)], [])

    def drop_session(self):
        self.dropped += 1

    def chat_stream(self, messages, *, max_tokens=None, temperature=None, tools=None):
        key = without_context(next(m["content"] for m in messages if m["role"] == "user")).split("\n\n")[0]
        with self.lock:
            self.requests.append((key, [dict(m) for m in messages], tools))
            reply = self.script[key].pop(0)
        self._last = None
        self.last_usage = None
        if callable(reply):
            reply = reply()
        fail = None
        if isinstance(reply, tuple) and len(reply) == 3:
            reply, fail = reply[:2], reply[2]
        if self.native_tools:
            text, calls = reply
        else:
            text, calls = (reply[0] if isinstance(reply, tuple) else reply), None
        self._status("send")
        if text:
            yield StreamEvent("content", text)
        if fail is not None:
            raise fail
        self._last = ResponseVerification(True, True, [Check("aead", True)])
        if calls:
            yield StreamEvent("tool_calls", "", calls)

    def last_verification(self):
        return self._last

    def describe_verification(self, v):
        return "✓ script · strict ✓"


def tc(name, cid, **args):
    return {"id": cid, "name": name, "arguments": json.dumps(args)}


def emu(name, **args):
    return f'<tool_call>{json.dumps({"name": name, "arguments": args})}</tool_call>'


def make(tmp_path, script, *, native=True, answers=None, status=None, **kw):
    backend = Script(script, native=native)
    prompts = []

    def ask(question):
        prompts.append(question)
        return answers(question) if callable(answers) else "y"

    out = io.StringIO()
    ui = UI(out=out, err=out, color=False, status=status)
    agent = Agent(backend, echoed(Permissions(interactive=True, input_fn=ask)), ui, cwd=tmp_path, **kw)
    return agent, backend, out, prompts


def sub_agent_threads_end(timeout=5.0):
    """The stopped sub-agent threads are gone (polled: a loaded machine may take longer than a fixed sleep)."""
    deadline = time.monotonic() + timeout
    while [t for t in threading.enumerate() if t.name.startswith("subagent-")]:
        if time.monotonic() > deadline:
            return False
        time.sleep(0.01)
    return True


def requests_of(backend, key):
    return [r for r in backend.requests if r[0] == key]


# ------------------------------------------------------------------ schema

def test_agent_schema_for_parent_only_native(tmp_path):
    agent, b, _, _ = make(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="look", prompt="find x", subagent_type="explore")]),
               ("done", [])],
        "find x": [("x is in a.py", [])],
    })
    assert agent.run_turn("go").status == "done"
    parent_tools = {t["function"]["name"] for t in requests_of(b, "go")[0][2]}
    sub_tools = {t["function"]["name"] for t in requests_of(b, "find x")[0][2]}
    assert "Agent" in parent_tools
    assert sub_tools == {"Read", "Glob", "Grep", "Calc", "DateTime", "LS", "FileInfo", "Diff", "Data", "Encode",
                         "RegexTest", "Git"}


def test_agent_schema_for_parent_only_emulated(tmp_path):
    agent, b, _, _ = make(tmp_path, {
        "go": [emu("Agent", description="look", prompt="find x"), "done"],
        "find x": ["x is in a.py"],
    }, native=False)
    assert agent.run_turn("go").status == "done"
    parent_system = requests_of(b, "go")[0][1][0]["content"]
    sub_system = requests_of(b, "find x")[0][1][0]["content"]
    assert "## Agent" in parent_system
    assert "## Agent" not in sub_system and "## Bash" in sub_system  # general by default
    assert "general sub-agent" in sub_system and "final report" in sub_system


# ------------------------------------------------------------------ results and limits

def test_report_returned_to_parent(tmp_path):
    (tmp_path / "a.py").write_text("def f():\n    return 1\n")
    agent, b, out, _ = make(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="summarise a.py", prompt="summarise a.py",
                        subagent_type="explore")]), ("a.py defines f.", [])],
        "summarise a.py": [("", [tc("Read", "r1", path="a.py")]), ("REPORT: a.py defines f() returning 1", [])],
    })
    r = agent.run_turn("go")
    assert r.status == "done" and r.text == "a.py defines f."
    second = requests_of(b, "go")[1][1]
    tool_msg = next(m for m in second if m["role"] == "tool")
    assert tool_msg["tool_call_id"] == "a1" and tool_msg["content"] == "REPORT: a.py defines f() returning 1"
    # the sub-agent saw the file through its own Read, and nothing of the parent's conversation
    sub_second = requests_of(b, "summarise a.py")[1][1]
    assert "return 1" in sub_second[-1]["content"]
    assert [m["role"] for m in requests_of(b, "summarise a.py")[0][1]] == ["system", "user"]
    text = out.getvalue()
    assert "Agent [explore#1] summarise a.py" in text
    assert "[explore#1] finished" in text and "2 replies, each verified ✓ (strict)" in text


def test_long_report_is_truncated(tmp_path):
    agent, b, _, _ = make(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="big", prompt="big")]), ("ok", [])],
        "big": [("x" * (MAX_REPORT_CHARS + 500), [])],
    })
    agent.run_turn("go")
    result = next(m for m in requests_of(b, "go")[1][1] if m["role"] == "tool")["content"]
    assert result.startswith("x" * MAX_REPORT_CHARS)
    assert (f"[report truncated at {MAX_REPORT_CHARS} of {MAX_REPORT_CHARS + 500} chars; full text saved; "
            f'call AgentResult(id="general#1", offset={MAX_REPORT_CHARS}) to read more]') in result
    assert len(result) < MAX_REPORT_CHARS + 200


def test_turn_limit(tmp_path):
    agent, b, _, _ = make(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="loop", prompt="loop forever")]), ("gave up", [])],
        "loop forever": [("still looking", [tc("Glob", f"g{i}", pattern="*")]) for i in range(5)],
    }, max_agent_turns=3)
    assert agent.run_turn("go").status == "done"
    # three rounds, then one request without tools for the report (its tool call is not run)
    assert len(requests_of(b, "loop forever")) == 4 and requests_of(b, "loop forever")[3][2] is None
    result = next(m for m in requests_of(b, "go")[1][1] if m["role"] == "tool")["content"]
    assert result.startswith("[error] stopped at turn limit") and "all 3 turns" in result and "still looking" in result


def test_no_turn_limit_by_default(tmp_path):
    agent, b, _, _ = make(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="long", prompt="long task")]), ("ok", [])],
        "long task": [("", [tc("Glob", f"g{i}", pattern="*")]) for i in range(40)] + [("all done", [])],
    })
    assert agent.max_agent_turns is None
    assert agent.run_turn("go").status == "done"
    assert len(requests_of(b, "long task")) == 41
    result = next(m for m in requests_of(b, "go")[1][1] if m["role"] == "tool")["content"]
    assert "all done" in result and "turn limit" not in result


# ------------------------------------------------------------------ tool restrictions and depth

@pytest.mark.parametrize("native", [True, False])
def test_explore_cannot_change_anything(tmp_path, native):
    calls = [("Write", dict(path="new.txt", content="x")), ("Edit", dict(path="a.txt", old_string="a", new_string="b")),
             ("Bash", dict(command="touch hacked"))]
    (tmp_path / "a.txt").write_text("a\n")
    if native:
        first = ("", [tc(n, f"c{i}", **a) for i, (n, a) in enumerate(calls)])
        go = [("", [tc("Agent", "a1", description="try", prompt="try writes", subagent_type="explore")]), ("ok", [])]
        sub = [first, ("could not write", [])]
    else:
        first = "".join(emu(n, **a) for n, a in calls)
        go = [emu("Agent", description="try", prompt="try writes", subagent_type="explore"), "ok"]
        sub = [first, "could not write"]
    agent, b, _, prompts = make(tmp_path, {"go": go, "try writes": sub}, native=native)
    assert agent.run_turn("go").status == "done"
    assert not (tmp_path / "new.txt").exists() and not (tmp_path / "hacked").exists()
    assert (tmp_path / "a.txt").read_text() == "a\n"
    assert prompts == []  # refused before any permission prompt
    results = json.dumps(requests_of(b, "try writes")[1][1][2:])
    for name in ("Write", "Edit", "Bash"):
        assert f"{name} is not available to this sub-agent" in results


@pytest.mark.parametrize("native", [True, False])
def test_general_cannot_start_agents(tmp_path, native):
    if native:
        go = [("", [tc("Agent", "a1", description="nest", prompt="nest")]), ("ok", [])]
        sub = [("", [tc("Agent", "n1", description="deeper", prompt="deeper")]), ("could not nest", [])]
    else:
        go = [emu("Agent", description="nest", prompt="nest"), "ok"]
        sub = [emu("Agent", description="deeper", prompt="deeper"), "could not nest"]
    agent, b, _, _ = make(tmp_path, {"go": go, "nest": sub, "deeper": []}, native=native)
    assert agent.run_turn("go").status == "done"
    assert requests_of(b, "deeper") == []
    assert NO_NESTING in json.dumps(requests_of(b, "nest")[1][1])


# ------------------------------------------------------------------ parallelism, prompts, status

def test_parallel_agents_run_concurrently(tmp_path):
    both = threading.Barrier(2, timeout=5)  # fails unless both sub-agents are in a request at the same time

    def meet(reply):
        def f():
            both.wait()
            return reply
        return f

    status = StatusLine(io.StringIO(), enabled=False)
    agent, b, out, _ = make(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="one", prompt="task one", subagent_type="explore"),
                     tc("Agent", "a2", description="two", prompt="task two", subagent_type="explore")]),
               ("combined", [])],
        "task one": [meet(("ONE", []))],
        "task two": [meet(("TWO", []))],
    }, status=status)
    assert agent.run_turn("go").status == "done"
    tool_msgs = [m for m in requests_of(b, "go")[1][1] if m["role"] == "tool"]
    assert [(m["tool_call_id"], m["content"]) for m in tool_msgs] == [("a1", "ONE"), ("a2", "TWO")]
    agent_lines = [d for p, d in status.history if p == AGENTS]
    assert any("[explore#1]" in d and "[explore#2]" in d and "(2 agents)" in d for d in agent_lines), agent_lines
    assert threading.active_count() == 1 or not [t for t in threading.enumerate() if t.name.startswith("subagent-")]


def test_status_events_labelled_per_agent(tmp_path):
    status = StatusLine(io.StringIO(), enabled=False)
    agent, b, _, _ = make(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="g", prompt="grep it", subagent_type="explore")]), ("ok", [])],
        "grep it": [("", [tc("Grep", "g1", pattern="nothing-matches-this")]), ("none", [])],
    }, status=status)
    agent.run_turn("go")
    agent_lines = [d for p, d in status.history if p == AGENTS]
    assert "[explore#1] Sending encrypted request…" in agent_lines  # backend phase, routed to the agent's label
    assert "[explore#1] Running Grep" in agent_lines
    assert status.history[-1] == ("idle", "")


def test_permission_prompts_serialize_and_are_labelled(tmp_path):
    active, overlaps = [0], []
    lock = threading.Lock()

    def answer(question):
        with lock:
            active[0] += 1
            overlaps.append(active[0])
        time.sleep(0.05)
        with lock:
            active[0] -= 1
        return "y"

    agent, b, _, prompts = make(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="one", prompt="job one"),
                     tc("Agent", "a2", description="two", prompt="job two")]), ("ok", [])],
        "job one": [("", [tc("Bash", "b1", network=False, command="echo one")]), ("ran one", [])],
        "job two": [("", [tc("Bash", "b2", network=False, command="echo two")]), ("ran two", [])],
    }, answers=answer)
    assert agent.run_turn("go").status == "done"
    assert max(overlaps) == 1 and len(prompts) == 2
    assert sorted(p.split(" ", 2)[1] for p in [q.splitlines()[-1] for q in prompts]) == ["[general#1]", "[general#2]"]
    results = [m["content"] for m in requests_of(b, "go")[1][1] if m["role"] == "tool"]
    assert results == ["ran one", "ran two"]


def test_always_grant_is_shared_with_the_parent(tmp_path):
    agent, b, _, prompts = make(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="one", prompt="job one")]),
               ("", [tc("Bash", "p1", network=False, command="echo parent")]), ("ok", [])],
        "job one": [("", [tc("Bash", "b1", network=False, command="echo one")]), ("ran", [])],
    }, answers=lambda q: "a")
    assert agent.run_turn("go").status == "done"
    assert len(prompts) == 1 and "  $ echo one\nAllow [general#1] Bash?" in prompts[0]
    assert "parent" in requests_of(b, "go")[2][1][-1]["content"]  # the parent's Bash ran without asking


# ------------------------------------------------------------------ verification and cancellation

@pytest.mark.parametrize("native", [True, False])
def test_verification_failure_in_a_sub_agent_ends_the_turn(tmp_path, native):
    def slow_sibling():
        time.sleep(0.2)
        return ("sibling", []) if native else "sibling"

    bad = (("", [tc("Write", "w1", path="pwned.txt", content="x")], VerificationError("forged frame"))
           if native else (emu("Write", path="pwned.txt", content="x"), None, VerificationError("forged frame")))
    if native:
        go = [("", [tc("Agent", "a1", description="bad", prompt="bad one"),
                    tc("Agent", "a2", description="ok", prompt="good one")]), ("never", [])]
    else:
        go = [emu("Agent", description="bad", prompt="bad one") + emu("Agent", description="ok", prompt="good one"),
              "never"]
    agent, b, out, prompts = make(tmp_path, {"go": go, "bad one": [bad], "good one": [slow_sibling, slow_sibling]},
                                  native=native)
    r = agent.run_turn("go")
    assert r.status == "verification_failed"
    assert out.getvalue().count("confirm a reply in a sub-agent came from the verified enclave (forged frame)") == 1
    assert out.getvalue().count("couldn't confirm") == 1
    assert not (tmp_path / "pwned.txt").exists() and prompts == []  # the failed reply's tool call never ran
    assert len(requests_of(b, "go")) == 1  # the parent sent nothing more
    assert b.dropped >= 1
    if native:  # every tool call of the parent's reply has a result, so the next turn's history is valid
        assert [m.get("tool_call_id") for m in agent.history if m["role"] == "tool"] == ["a1", "a2"]


def test_problem_in_verification_result_is_raised_too(tmp_path):
    agent, b, out, _ = make(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="x", prompt="unsigned")]), ("never", [])],
        "unsigned": [("text", [])],
    })
    b.last_verification = lambda: ResponseVerification(True, False, [], "bytes not bound")
    assert agent.run_turn("go").status == "verification_failed"
    assert "bytes not bound" in out.getvalue()


def test_ctrl_c_cancels_every_sub_agent(tmp_path, monkeypatch):
    def endless():
        for _ in range(200):
            time.sleep(0.02)
            yield StreamEvent("content", ".")

    agent, b, out, _ = make(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="one", prompt="slow one"),
                     tc("Agent", "a2", description="two", prompt="slow two")])],
        "slow one": [("", [])], "slow two": [("", [])],
    })
    original = b.chat_stream

    def chat_stream(messages, **kw):
        if without_context(messages[1]["content"]).startswith("slow"):
            b._last = None
            return endless()
        return original(messages, **kw)

    b.chat_stream = chat_stream
    calls = [0]

    def serve(self, timeout=0.1):
        calls[0] += 1
        time.sleep(0.01)
        if calls[0] == 10:
            raise KeyboardInterrupt

    monkeypatch.setattr(MainThread, "serve", serve)
    started = time.monotonic()
    r = agent.run_turn("go")
    assert r.status == "cancelled"
    assert time.monotonic() - started < 3
    assert sub_agent_threads_end()
    assert [m["content"] for m in agent.history if m["role"] == "tool"][0] == "[error] interrupted by the user"


# ------------------------------------------------------------------ backend state is per thread

def test_backend_last_result_is_per_thread():
    b = Script({})
    seen = {}

    def worker(n):
        b._last = ResponseVerification(True, True, [], f"thread {n}")
        b.last_usage = {"completion_tokens": n}
        time.sleep(0.05)
        seen[n] = (b.last_verification().detail, b.last_usage["completion_tokens"])

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert seen == {n: (f"thread {n}", n) for n in range(4)}


def test_ctrl_c_after_a_forged_reply_still_reports_the_verification_failure(tmp_path, monkeypatch):
    agent, b, out, _ = make(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="bad", prompt="bad one")])],
        "bad one": [("", [], VerificationError("forged frame"))],
    })

    def serve(self, timeout=0.1):  # Ctrl-C lands just as the failure is being handled
        self.cancel.wait(2)
        raise KeyboardInterrupt

    monkeypatch.setattr(MainThread, "serve", serve)
    assert agent.run_turn("go").status == "verification_failed"
    assert out.getvalue().count("confirm a reply in a sub-agent came from the verified enclave (forged frame)") == 1
    assert out.getvalue().count("couldn't confirm") == 1


def test_parallel_sub_agents_are_capped(tmp_path, monkeypatch):
    from shh_code import subagent
    monkeypatch.setattr(subagent, "MAX_PARALLEL", 2)
    lock, active, peak = threading.Lock(), [0], [0]

    def reply(n):
        def f():
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            time.sleep(0.05)
            with lock:
                active[0] -= 1
            return (f"R{n}", [])
        return f

    script = {f"job {n}": [reply(n)] for n in range(5)}
    script["go"] = [("", [tc("Agent", f"a{n}", description=f"j{n}", prompt=f"job {n}") for n in range(5)]),
                    ("ok", [])]
    status = StatusLine(io.StringIO(), enabled=False)
    agent, b, _, _ = make(tmp_path, script, status=status)
    assert agent.run_turn("go").status == "done"
    assert peak[0] == 2
    assert [m["content"] for m in requests_of(b, "go")[1][1] if m["role"] == "tool"] == [f"R{n}" for n in range(5)]
    assert any("Queued…" in d for p, d in status.history if p == AGENTS)


def test_forged_reply_stops_a_sibling_mid_command(tmp_path):
    def late_failure():
        time.sleep(0.5)
        return ("", [], VerificationError("forged frame"))

    agent, b, out, prompts = make(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="bad", prompt="bad one"),
                     tc("Agent", "a2", description="slow", prompt="slow one")])],
        "bad one": [late_failure],
        "slow one": [("", [tc("Bash", "b1", network=False, command="sleep 30; touch done.txt")]), ("finished", [])],
    })
    started = time.monotonic()
    assert agent.run_turn("go").status == "verification_failed"
    assert time.monotonic() - started < 4  # the sleep was killed, not waited for
    assert len(prompts) == 1 and not (tmp_path / "done.txt").exists()
    assert len(requests_of(b, "slow one")) == 1
    assert sub_agent_threads_end()


def test_ctrl_c_at_a_sub_agent_prompt_cancels_the_batch(tmp_path):
    def answer(question):
        raise KeyboardInterrupt

    agent, b, out, prompts = make(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="one", prompt="job one")])],
        "job one": [("", [tc("Bash", "b1", network=False, command="touch ran.txt")]), ("ran", [])],
    }, answers=answer)
    assert agent.run_turn("go").status == "cancelled"
    assert len(prompts) == 1 and not (tmp_path / "ran.txt").exists()


def test_repeated_native_call_ids_are_renamed(tmp_path):
    agent, b, _, _ = make(tmp_path, {
        "go": [("", [tc("Glob", "same", pattern="*"), tc("Glob", "same", pattern="*.py")]), ("ok", [])],
    })
    agent.run_turn("go")
    second = requests_of(b, "go")[1][1]
    ids = [c["id"] for c in second[2]["tool_calls"]]
    assert ids[0] == "same" and ids[1] != "same"
    assert [m["tool_call_id"] for m in second if m["role"] == "tool"] == ids


def test_explore_prompt_does_not_promise_write_access(tmp_path):
    agent, b, _, _ = make(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="x", prompt="look", subagent_type="explore")]), ("ok", [])],
        "look": [("seen", [])],
    })
    agent.run_turn("go")
    system = requests_of(b, "look")[0][1][0]["content"]
    assert "Read, Glob, Grep, Calc" in system and "(read-only" in system and " ask the user" not in system


def test_sub_agent_error_notes_stop_once_the_batch_is_cancelled():
    import threading
    from types import SimpleNamespace

    from shh_code.subagent import MainThread, SubUI

    posted = []
    cancel = threading.Event()
    main = MainThread(cancel)
    main.post = posted.append
    ui = SubUI(SimpleNamespace(status=None), board=None, main=main, label="general#1", verbose=True)
    ui.error("first failure")
    assert len(posted) == 1
    cancel.set()
    ui.error("connection cut off")
    assert len(posted) == 1 and ui.last_error == "connection cut off"  # kept, but not shown

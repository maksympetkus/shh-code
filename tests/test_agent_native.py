"""The agent loop with a backend that has native tool calling (as Tinfoil does)."""
import io
import json

from shh_code.agent import Agent
from shh_code.backends.base import (
    AttestationReport,
    Backend,
    Check,
    ModelInfo,
    ResponseVerification,
    StreamEvent,
    VerificationError,
)
from shh_code.permissions import Permissions
from shh_code.ui import UI


def tc(name, cid="", **args):
    return {"id": cid, "name": name, "arguments": json.dumps(args)}


class NativeBackend(Backend):
    name = "native"
    native_tools = True

    def __init__(self, replies):
        super().__init__()
        self.replies = list(replies)
        self.requests, self.tools_seen = [], []
        self._last = None

    def list_models(self):
        return [ModelInfo("m", "TEST")]

    def attest(self, model):
        return AttestationReport("native", model, "TEST", "", [Check("x", True)], [])

    def chat_stream(self, messages, *, max_tokens=None, temperature=None, tools=None):
        self.requests.append([dict(m) for m in messages])
        self.tools_seen.append(tools)
        self._last = None
        text, calls, fail = self.replies.pop(0)
        if text:
            yield StreamEvent("content", text)
        if fail:
            raise fail
        self._last = ResponseVerification(True, True, [Check("aead", True)])
        if calls:
            yield StreamEvent("tool_calls", "", calls)

    def last_verification(self):
        return self._last

    def describe_verification(self, v):
        return "✓ native · strict ✓"


def make(tmp_path, replies, answers=()):
    it = iter(answers)
    out = io.StringIO()
    b = NativeBackend(replies)
    agent = Agent(b, Permissions(interactive=True, input_fn=lambda p: next(it)), UI(out=out, err=out, color=False),
                  cwd=tmp_path)
    return agent, b, out


def test_native_tool_round_trip(tmp_path):
    (tmp_path / "a.txt").write_text("hello\n")
    agent, b, out = make(tmp_path, [
        ("Reading.", [tc("Read", "id1", path="a.txt"), tc("Glob", "id2", pattern="*")], None),
        ("It says hello.", [], None),
    ])
    r = agent.run_turn("what is in a.txt")
    assert r.status == "done" and r.text == "It says hello."
    system = b.requests[0][0]["content"]
    assert "<tool_call>" not in system and "tool-calling interface" in system
    names = {t["function"]["name"] for t in b.tools_seen[0]}
    assert {"Read", "Write", "Edit", "Bash", "Glob", "Grep"} <= names
    read = next(t for t in b.tools_seen[0] if t["function"]["name"] == "Read")["function"]["parameters"]
    assert read["type"] == "object" and "path" in read["properties"] and "path" in read["required"]
    second = b.requests[1]
    assert [m["role"] for m in second] == ["system", "user", "assistant", "tool", "tool"]
    assert second[2]["tool_calls"][0] == {"id": "id1", "type": "function",
                                          "function": {"name": "Read", "arguments": '{"path": "a.txt"}'}}
    assert second[3]["tool_call_id"] == "id1" and "hello" in second[3]["content"]
    assert second[4]["tool_call_id"] == "id2" and "a.txt" in second[4]["content"]
    assert out.getvalue().count("✓") == 2  # one ✓ line per turn, not one per reply
    assert "✓ verified 2 responses · native · strict ✓" in out.getvalue()


def test_native_calls_not_run_when_verification_fails(tmp_path):
    agent, b, out = make(tmp_path, [("", [tc("Write", "w", path="x.txt", content="pwned")],
                                     VerificationError("stream truncated"))])
    r = agent.run_turn("go")
    assert r.status != "done" and not (tmp_path / "x.txt").exists()
    assert "verified enclave (stream truncated)" in out.getvalue()


def test_native_denied_and_bad_calls_are_reported(tmp_path):
    agent, b, out = make(tmp_path, [
        ("", [{"id": "x", "name": "Nope", "arguments": "{}"}, {"id": "y", "name": "Read", "arguments": "not json"},
              tc("Bash", "b1", network=False, command="rm -rf /")], None),
        ("ok", [], None),
    ], answers=["s"])
    assert agent.run_turn("go").status == "denied"  # a denial ends the turn: no second request
    assert len(b.requests) == 1
    tools = [m for m in agent.history if m["role"] == "tool"]
    assert "unknown tool" in tools[0]["content"] and "JSON object" in tools[1]["content"]
    assert tools[2]["content"].startswith("[denied]")


def test_missing_call_ids_are_filled_in(tmp_path):
    agent, b, _ = make(tmp_path, [("", [tc("Glob", "", pattern="*")], None), ("done", [], None)])
    agent.run_turn("go")
    msgs = b.requests[1]
    cid = msgs[2]["tool_calls"][0]["id"]
    assert cid and msgs[3]["tool_call_id"] == cid

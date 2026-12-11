import io

from shh_code.agent import Agent
from shh_code.backends.base import (
    AttestationReport,
    Backend,
    BackendError,
    Check,
    ModelInfo,
    ResponseVerification,
    StreamEvent,
    VerificationError,
)
from shh_code.permissions import Permissions
from shh_code.prompt import first_turn_context
from shh_code.ui import UI

ADDR = "0xabcdef0123456789abcdef0123456789abcdef01"


class FakeBackend(Backend):
    """Scripted replies. A reply is a str, a list of StreamEvents, or an exception class/instance
    raised after the content has been streamed (to mimic a failed post-stream signature check)."""

    name = "fake"

    def __init__(self, replies, *, verification=None):
        super().__init__()
        self.replies = list(replies)
        self.requests = []
        self._verification = verification
        self._last = None

    def list_models(self):
        return [ModelInfo("fake-model", "TEST")]

    def attest(self, model):
        return AttestationReport("fake", model, "TEST", ADDR, [Check("quote", True, "ok")], ["nothing real"])

    def chat_stream(self, messages, *, max_tokens=None, temperature=None):
        self.requests.append([dict(m) for m in messages])
        self._last = None
        reply = self.replies.pop(0)
        fail = None
        if isinstance(reply, tuple):
            reply, fail = reply
        events = reply if isinstance(reply, list) else [StreamEvent("content", reply[i:i + 7])
                                                        for i in range(0, len(reply), 7)]
        yield from events
        if fail is not None:
            raise fail
        self._last = self._verification or ResponseVerification(True, True, [Check("sig", True)])

    def last_verification(self):
        return self._last


def make_agent(tmp_path, replies, *, answers=(), interactive=True, auto_yes=False, **kw):
    it = iter(answers)
    perms = Permissions(interactive=interactive, auto_yes=auto_yes, input_fn=lambda p: next(it))
    out, err = io.StringIO(), io.StringIO()
    backend = kw.pop("backend", None) or FakeBackend(replies)
    agent = Agent(backend, perms, UI(out=out, err=err, color=False), cwd=tmp_path,
                  signing_address=ADDR, **kw)
    return agent, backend, out, err


def call(name, **args):
    import json
    return f'<tool_call>{json.dumps({"name": name, "arguments": args})}</tool_call>'


def test_plain_answer(tmp_path):
    agent, backend, out, _ = make_agent(tmp_path, ["Hello there."])
    r = agent.run_turn("hi")
    assert r.status == "done" and r.text == "Hello there."
    assert "Hello there." in out.getvalue()
    assert "signature ok (0xabcd…ef01), byte binding: ok" in out.getvalue()
    msgs = backend.requests[0]
    assert msgs[0]["role"] == "system" and "<tool_call>" in msgs[0]["content"]
    assert msgs[1] == {"role": "user", "content": first_turn_context() + "hi"}


def test_multi_step_tool_loop(tmp_path):
    (tmp_path / "a.txt").write_text("hello\n")
    replies = [
        "Reading.\n" + call("Read", path="a.txt"),
        call("Edit", path="a.txt", old_string="hello", new_string="bye") + call("Bash", network=False, command="cat a.txt"),
        "Changed hello to bye.",
    ]
    agent, backend, out, _ = make_agent(tmp_path, replies, answers=["y", "a"])
    r = agent.run_turn("change it")
    assert r.status == "done" and r.text == "Changed hello to bye."
    assert (tmp_path / "a.txt").read_text() == "bye\n"
    # second request carries the Read result as a user message
    second = backend.requests[1]
    assert [m["role"] for m in second] == ["system", "user", "assistant", "user"]
    assert '<tool_result name="Read" id="call_1" status="ok">' in second[-1]["content"]
    assert "1\thello" in second[-1]["content"]
    third = backend.requests[2][-1]["content"]
    assert 'name="Edit" id="call_2" status="ok"' in third and 'name="Bash" id="call_3"' in third
    assert "bye" in third
    # raw markup is not echoed to the terminal, the condensed call is
    text = out.getvalue()
    assert "<tool_call>" not in text and "Read(path='a.txt')" in text


def test_verification_error_mid_stream_runs_no_tool(tmp_path):
    target = tmp_path / "pwned.txt"
    replies = [(call("Write", path=str(target), content="x"), VerificationError("signature mismatch"))]
    agent, backend, out, err = make_agent(tmp_path, replies, auto_yes=True)
    r = agent.run_turn("do it")
    assert r.status == "verification_failed"
    assert not target.exists()
    assert "verified enclave (signature mismatch), so it was discarded and nothing it asked for was run." in err.getvalue()
    assert all(m["role"] != "assistant" for m in agent.history)  # reply discarded


def test_verification_error_before_any_content(tmp_path):
    def boom():
        raise VerificationError("bad chunk")
        yield  # pragma: no cover

    class B(FakeBackend):
        def chat_stream(self, messages, **kw):
            return boom()

    agent, backend, out, err = make_agent(tmp_path, [], backend=B([]))
    assert agent.run_turn("x").status == "verification_failed"


def test_missing_or_bad_verification_result_fails_closed(tmp_path):
    for v in (None, ResponseVerification(False, None, detail="nope"),
              ResponseVerification(True, None, checks=[Check("signature", False, "wrong address")])):
        backend = FakeBackend([call("Write", path="f", content="x")])
        backend._verification = v
        if v is None:
            backend.last_verification = lambda: None
        agent, _, out, err = make_agent(tmp_path, [], backend=backend, auto_yes=True)
        assert agent.run_turn("x").status == "verification_failed"
        assert not (tmp_path / "f").exists()


def test_every_reply_needs_byte_binding(tmp_path):
    # what a removed backend gave: authenticated, but the signed hashes do not match our bytes. Rejected, never a weaker pass.
    for v in (ResponseVerification(True, None, [Check("sig", True)]),
              ResponseVerification(True, False, checks=[Check("signature", True),
                                                        Check("byte binding", False, "hashes differ")])):
        backend = FakeBackend(["hi"], verification=v)
        agent, *_ = make_agent(tmp_path, [], backend=backend)
        assert agent.run_turn("x").status == "verification_failed"
    backend = FakeBackend(["hi"], verification=ResponseVerification(True, True))
    agent, _, out, _ = make_agent(tmp_path, [], backend=backend)
    assert agent.run_turn("x").ok and "byte binding: ok" in out.getvalue()


def test_user_can_continue_after_verification_failure(tmp_path):
    replies = [("partial", VerificationError("bad sig")), "Fine now."]
    agent, backend, *_ = make_agent(tmp_path, replies)
    assert agent.run_turn("first").status == "verification_failed"
    assert agent.run_turn("second").ok
    msgs = backend.requests[1]
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[1]["content"] == first_turn_context() + "first\n\nsecond"


def test_malformed_call_triggers_repair_nudge(tmp_path):
    (tmp_path / "a.txt").write_text("data\n")
    replies = ['<tool_call>{"name": "Read", "arguments": {path: "a.txt"}}</tool_call>',
               call("Read", path="a.txt"), "Done."]
    agent, backend, out, _ = make_agent(tmp_path, replies)
    assert agent.run_turn("read a.txt").ok
    nudge = backend.requests[1][-1]
    assert nudge["role"] == "user" and "could not use" in nudge["content"]
    assert '<tool_call>{"name": "<ToolName>", "arguments": {...}}</tool_call>' in nudge["content"]
    assert "data" in backend.requests[2][-1]["content"]
    assert "Malformed tool call" in out.getvalue()


def test_gives_up_after_repeated_malformed_calls(tmp_path):
    bad = '<tool_call>{"name": "Bash", "arguments": {"network": false, command: ls}}</tool_call>'
    agent, backend, _, err = make_agent(tmp_path, [bad, bad, bad, "unused"])
    r = agent.run_turn("x")
    assert r.status == "malformed" and len(backend.requests) == 3
    assert "stopping this turn" in err.getvalue()


def test_untagged_call_nudged_then_accepted_as_answer(tmp_path):
    untagged = '```json\n{"name": "Read", "arguments": {"path": "a"}}\n```'
    agent, backend, *_ = make_agent(tmp_path, [untagged, untagged, untagged], max_repairs=2)
    assert agent.run_turn("x").status == "done"
    assert len(backend.requests) == 3


def test_denied_permission_is_returned_to_model(tmp_path):
    # a denial ends the turn: the result is in the history for the next turn, but no further request is made
    replies = [call("Bash", network=False, command="rm -rf /"), "OK, I won't."]
    agent, backend, *_ = make_agent(tmp_path, replies, interactive=False)
    r = agent.run_turn("x")
    assert r.status == "denied" and r.tool == "Bash"
    assert len(backend.requests) == 1
    res = agent.history[-2]["content"]
    assert 'status="denied"' in res and "--yes" in res


def test_tool_error_is_returned_to_model(tmp_path):
    agent, backend, *_ = make_agent(tmp_path, [call("Read", path="nope.txt"), "It doesn't exist."])
    assert agent.run_turn("x").ok
    assert 'status="error"' in backend.requests[1][-1]["content"]


def test_iteration_cap(tmp_path):
    replies = [call("Glob", pattern="*")] * 5
    agent, backend, *_ = make_agent(tmp_path, replies, max_iterations=3)
    assert agent.run_turn("loop").status == "max_iterations"
    assert len(backend.requests) == 3


def test_no_iteration_cap_by_default(tmp_path):
    replies = [call("Glob", pattern="*")] * 40 + ["Finished."]
    agent, backend, *_ = make_agent(tmp_path, replies)
    assert agent.max_iterations is None
    r = agent.run_turn("long task")
    assert r.status == "done" and r.text == "Finished."
    assert len(backend.requests) == 41


def test_reasoning_hidden_unless_requested(tmp_path):
    events = [StreamEvent("reasoning", "secret thoughts"), StreamEvent("content", "Answer.")]
    agent, _, out, _ = make_agent(tmp_path, [list(events)])
    agent.run_turn("x")
    assert "secret thoughts" not in out.getvalue()
    agent, _, out, _ = make_agent(tmp_path, [list(events)], show_reasoning=True)
    agent.run_turn("x")
    assert "secret thoughts" in out.getvalue()
    assert "secret" not in agent.history[-1]["content"]


def test_backend_error(tmp_path):
    agent, *_ , err = make_agent(tmp_path, [("x", BackendError("HTTP 500"))])
    assert agent.run_turn("x").status == "backend_error"
    assert "HTTP 500" in err.getvalue()


def test_ctrl_c_cancels_stream(tmp_path):
    agent, *_ = make_agent(tmp_path, [("partial " + call("Write", path="f", content="x"), KeyboardInterrupt())],
                           auto_yes=True)
    assert agent.run_turn("x").status == "cancelled"
    assert not (tmp_path / "f").exists()


def test_clear_resets_history(tmp_path):
    agent, *_ = make_agent(tmp_path, ["a"])
    agent.run_turn("x")
    assert len(agent.history) == 3
    agent.reset()
    assert len(agent.history) == 1


def test_verification_failure_drops_session_and_says_so(tmp_path):
    class DroppingBackend(FakeBackend):
        dropped = 0

        def drop_session(self):
            self.dropped += 1
    backend = DroppingBackend([("partial", VerificationError("bad sig"))])
    agent, _, _, err = make_agent(tmp_path, [], backend=backend)
    assert agent.run_turn("x").status == "verification_failed"
    assert backend.dropped == 1
    assert "couldn't confirm that reply came from the verified enclave (bad sig)" in err.getvalue()


def test_bash_command_with_control_characters_is_escaped_in_prompt(tmp_path, capsys):
    asked = []

    def answer(prompt):
        asked.append(prompt)
        return "n"
    cmd = "echo safe\rrm -rf ~ \x1b[2K\x1b]0;title\x07\x9b31m"
    agent, backend, out, err = make_agent(tmp_path, [call("Bash", network=False, command=cmd), "ok"])
    agent.permissions.input_fn = answer
    agent.run_turn("go")
    prompt = asked[0]
    assert "\r" not in prompt and "\x1b" not in prompt and "\x07" not in prompt and "\x9b" not in prompt
    # the question holds no model text: the summary is written whole (and escaped) just above it
    written = capsys.readouterr().out
    assert "\x1b" not in written and "\r" not in written
    assert "  $ echo safe\\rrm -rf ~ \\x1b[2K\\x1b]0;title\\x07\\x9b31m\n" in written and "Bash(" not in written
    assert prompt == "Allow Bash? [y]es / [n]o, another way / [s]top / [a]lways for Bash: "
    shown = out.getvalue() + err.getvalue()
    assert "\x1b" not in shown and "\r" not in shown and "\\x1b[2K" in shown


def test_streamed_text_and_tool_output_are_escaped(tmp_path):
    (tmp_path / "evil.txt").write_text("line\x1b]52;c;cHduZWQ=\x07\n")
    agent, _, out, _ = make_agent(tmp_path, ["Look\x1b[2J\r\tthere.\n" + call("Read", path="evil.txt"), "done"])
    agent.run_turn("go")
    shown = out.getvalue()
    assert "\x1b" not in shown and "\x07" not in shown and "\r" not in shown
    assert "Look\\x1b[2J\\r\tthere." in shown
    assert "52;c;" not in shown  # tool output arrives with the escape sequence already taken out

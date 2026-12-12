"""PTY check of the question about sub-agents kept after a verification failure, on the real repl(), Agent,
Permissions, Esc watcher and StatusLine under a pseudo-terminal, with a scripted native-tools backend; the screen is
rebuilt with pyte. Offline.

- a forged sub-agent reply stops the turn and the sub-agent is kept;
- at the next message the enclave is attested first, and only then the question appears; a key typed while the
  attestation ran does not answer it (it stays type-ahead for the next prompt);
- y resumes the sub-agent from where it stopped and the main agent gets its report in shh-code's own note."""
import os
import sys
import textwrap
import time

import pytest

from shh_code.escwatch import PROMPT_GRACE

SCRIPT = textwrap.dedent("""
    import json, sys, time
    from shh_code import cli
    from shh_code.agent import Agent
    from shh_code.backends.base import (AttestationReport, Backend, Check, ModelInfo,
                                           ResponseVerification, StreamEvent, VerificationError)
    from shh_code.permissions import Permissions
    from shh_code.status import StatusLine
    from shh_code.ui import UI

    def call(cid, name, **args):
        return {"id": cid, "name": name, "arguments": json.dumps(args)}

    class Fake(Backend):
        name = "fake"
        native_tools = True
        def __init__(self):
            super().__init__()
            self._last = None
            self.sub_requests = 0
            self.attests = 0
        def list_models(self):
            return [ModelInfo("fake-model", "TEST")]
        def attest(self, model):
            return AttestationReport("fake", model, "TEST", "", [Check("quote", True, "ok")], [])
        def ensure_session(self):
            self.attests += 1
            time.sleep(1.5)  # the test types ahead meanwhile
        def chat_stream(self, messages, *, tools=None, **kw):
            self._last = None
            first = next(m["content"] for m in messages if m["role"] == "user")
            last = messages[-1]
            calls, reply = [], ""
            if "TASK-ONE" in first:
                self.sub_requests += 1
                if self.sub_requests == 1:
                    calls = [call("r1", "Read", path="notes.txt")]
                elif self.sub_requests == 2:
                    raise VerificationError("forged frame")
                else:
                    reply = "SUBREPORT steps=" + str(sum(m["role"] == "tool" for m in messages))
            elif last["role"] == "tool":
                reply = "parent saw the tool result"
            elif "SUBREPORT" in (last.get("content") or ""):
                reply = "PARENT GOT " + last["content"].split("SUBREPORT", 1)[1].split()[0]
            else:
                calls = [call("a1", "Agent", description="read the notes", prompt="TASK-ONE read notes.txt")]
            if reply:
                yield StreamEvent("content", reply)
            self._last = ResponseVerification(True, True, [Check("aead", True)])
            if calls:
                yield StreamEvent("tool_calls", "", calls)
        def last_verification(self):
            return self._last

    status = StatusLine(sys.stderr, animations=False)
    ui = UI(color=True, status=status, markdown=False)
    agent = Agent(Fake(), Permissions(interactive=True), ui, cwd=".")
    sys.exit(cli.repl(agent, ui, interactive=True))
""")


def test_the_resume_question_on_a_real_terminal(tmp_path):
    pexpect = pytest.importorskip("pexpect")
    pyte = pytest.importorskip("pyte")
    (tmp_path / "notes.txt").write_text("NOTES-BODY\n")
    script = tmp_path / "repl.py"
    script.write_text(SCRIPT)
    screen = pyte.Screen(110, 50)
    stream = pyte.ByteStream(screen)
    env = {**os.environ, "TERM": "xterm-256color", "HOME": str(tmp_path), "INPUTRC": os.devnull,
           "PYTHONIOENCODING": "utf-8", "LANG": "C.UTF-8"}
    env.pop("NO_COLOR", None)
    p = pexpect.spawn(sys.executable, [str(script)], dimensions=(50, 110), env=env, cwd=str(tmp_path))
    p.delaybeforesend = None

    def text():
        return "\n".join(r.rstrip() for r in screen.display)

    def pump(until, timeout=15.0):
        end = time.time() + timeout
        while time.time() < end:
            try:
                stream.feed(p.read_nonblocking(65536, timeout=0.02))
            except pexpect.TIMEOUT:
                pass
            except pexpect.EOF:
                break
            if until(text()):
                return
        raise AssertionError("timed out; screen:\n" + text())

    try:
        pump(lambda s: "/help commands" in s and s.rstrip().endswith("\n\n›"))
        p.send("go\r")
        pump(lambda s: "Kept general#1: stopped mid-task." in s and s.rstrip().endswith("›"))
        p.send("next\r")
        time.sleep(0.4)
        p.send("n")  # typed while the enclave is being attested again: never the answer to the question
        pump(lambda s: s.rstrip().endswith("Resume it? [y]es / [n]o:"))
        s = text()
        assert "1 sub-agent was stopped mid-task:" in s and "general#1 (read the notes, ran " in s
        assert "tokens to resend" in s
        time.sleep(PROMPT_GRACE + 0.1)
        p.send("y\r")
        # steps=1: the resumed sub-agent sent its kept conversation with its one Read result; nothing was redone
        pump(lambda s: "PARENT GOT steps=1" in s and s.rstrip().endswith("› n"))
    finally:
        p.sendcontrol("c")
        p.sendcontrol("d")
        p.close(force=True)

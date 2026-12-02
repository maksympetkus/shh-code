"""PTY check of the two ways the model talks to the user during a turn, on the real repl(), Agent, Permissions, the
Esc watcher and StatusLine under a pseudo-terminal, with a scripted native-tools backend; the screen is rebuilt
with pyte. Offline.

- a tool call's update shows as a dim "↳" line just above that call's own line;
- an AskUser question is shown with its numbered choices; a key typed before it appeared does not answer it (it
  stays type-ahead for the next prompt), Esc declines it and the turn goes on;
- a choice picked by its number comes back as the tool's result."""
import json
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
                                           ResponseVerification, StreamEvent)
    from shh_code.permissions import Permissions
    from shh_code.status import StatusLine
    from shh_code.ui import UI

    def call(cid, name, **args):
        return {"id": cid, "name": name, "arguments": json.dumps(args)}

    ASK = dict(question="Which store should the cache use?", choices=["memory", "disk"])

    class Fake(Backend):
        name = "fake"
        native_tools = True
        def __init__(self):
            super().__init__()
            self._last = None
        def list_models(self):
            return [ModelInfo("fake-model", "TEST")]
        def attest(self, model):
            return AttestationReport("fake", model, "TEST", "", [Check("quote", True, "ok")], [])
        def chat_stream(self, messages, *, tools=None, **kw):
            self._last = None
            last = messages[-1]
            text = last.get("content") or ""
            calls, reply = [], ""
            if last["role"] == "tool" and "NOTES-BODY" in text:
                time.sleep(1.5)  # the test types ahead meanwhile
                calls = [call("q1", "AskUser", **ASK)]
            elif last["role"] == "tool":
                reply = "GOT[" + text + "]"
            elif text.endswith("again"):
                calls = [call("q2", "AskUser", **ASK)]
            else:
                calls = [call("r1", "Read", path="notes.txt", update="peeking at the notes first")]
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


def test_update_line_and_ask_user_on_a_real_terminal(tmp_path):
    pexpect = pytest.importorskip("pexpect")
    pyte = pytest.importorskip("pyte")
    (tmp_path / "notes.txt").write_text("NOTES-BODY\n")
    script = tmp_path / "repl.py"
    script.write_text(SCRIPT)
    screen = pyte.Screen(100, 40)
    stream = pyte.ByteStream(screen)
    env = {**os.environ, "TERM": "xterm-256color", "HOME": str(tmp_path), "INPUTRC": os.devnull,
           "PYTHONIOENCODING": "utf-8", "LANG": "C.UTF-8"}
    env.pop("NO_COLOR", None)
    p = pexpect.spawn(sys.executable, [str(script)], dimensions=(40, 100), env=env, cwd=str(tmp_path))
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

    def question_shown(s, times):
        return s.count("Esc skips):") == times and s.rstrip().endswith("Esc skips):")

    try:
        pump(lambda s: "/help commands" in s and s.rstrip().endswith("\n\n›"))
        p.send("go\r")
        pump(lambda s: "Read(path='notes.txt')" in s)
        p.send("1")  # typed while the model is still working: type-ahead, never the answer to what comes next
        pump(lambda s: question_shown(s, 1))
        time.sleep(PROMPT_GRACE + 0.1)
        p.send("\x1b")
        pump(lambda s: "GOT[" in s and s.rstrip().endswith("› 1"))
        rows = [r.rstrip() for r in screen.display]
        # the update: dim, on the row just above its call's row
        i = rows.index("  ↳ peeking at the notes first")
        assert rows[i + 1].startswith("● Read(path='notes.txt')")
        # the question, the choices under our own heading, and the Esc that declined it
        assert "The model asks you:" in rows and "  Which store should the cache use?" in rows
        assert "  1) memory" in rows and "  2) disk" in rows
        assert "you declined to answer" in text()
        assert "GOT[the user declined to answer; use your judgement and say what you assumed]" in text()
        # the typed-ahead "1" waited on the next prompt; clear it and ask again, answering by number this time
        p.send("\x15again\r")
        pump(lambda s: question_shown(s, 2))
        time.sleep(PROMPT_GRACE + 0.1)
        p.send("2\r")
        pump(lambda s: "GOT[The user chose option 2: disk]" in s)
    finally:
        p.close(force=True)
    assert json  # the script builds its calls with json too

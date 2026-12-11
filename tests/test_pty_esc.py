"""PTY check: Esc stops a turn the way Ctrl-C does. Runs the real repl(), Agent, Permissions and StatusLine
under a pseudo-terminal with a scripted backend that streams slowly; the screen is rebuilt with pyte. Offline.

- Esc while a reply streams: the turn stops within a few hundred milliseconds, "⏹ interrupted (Esc)" is
  shown, the prompt comes back and typing works.
- an arrow key while a reply streams is not an interrupt, and is not echoed.
- text typed while a reply streams is not echoed and starts the next prompt.
- Esc at a permission question does not stop the turn; it answers no."""
import os
import sys
import textwrap
import time

import pytest

from shh_code.escwatch import PROMPT_GRACE

SCRIPT = textwrap.dedent("""
    import sys, time
    from shh_code import cli
    from shh_code.agent import Agent
    from shh_code.backends.base import (AttestationReport, Backend, Check, ModelInfo,
                                           ResponseVerification, StreamEvent)
    from shh_code.permissions import Permissions
    from shh_code.status import StatusLine
    from shh_code.ui import UI

    ADDR = "0xabcdef0123456789abcdef0123456789abcdef01"

    class Slow(Backend):
        name = "fake"
        def __init__(self):
            super().__init__()
            self._last = None
        def list_models(self):
            return [ModelInfo("fake-model", "TEST")]
        def attest(self, model):
            return AttestationReport("fake", model, "TEST", ADDR, [Check("quote", True, "ok")], [])
        def chat_stream(self, messages, *, max_tokens=None, temperature=None):
            self._last = None
            last = messages[-1]["content"]
            if "<tool_result" in last:
                chunks = ["AFTER-TOOL"]
            elif "runbash" in last:
                chunks = ['<tool_call>{"name": "Bash", "arguments": {"network": false, "command": "echo hi"}}</tool_call>']
            elif "slow" in last:
                chunks = [f"t{i} " for i in range(400)]  # 20 s if nothing stops it
            elif "short" in last:
                chunks = [f"s{i} " for i in range(16)] + ["END-SHORT"]
            else:
                chunks = ["QUICK-" + last.split()[-1].upper()]
            for c in chunks:
                time.sleep(0.05)
                yield StreamEvent("content", c)
            self._last = ResponseVerification(True, True, [Check("sig", True)])
        def last_verification(self):
            return self._last

    status = StatusLine(sys.stderr, animations=False)
    ui = UI(color=True, status=status, markdown=False)
    agent = Agent(Slow(), Permissions(interactive=True), ui, cwd=".", signing_address=ADDR)
    sys.exit(cli.repl(agent, ui, interactive=True))
""")


@pytest.fixture
def term(tmp_path):
    pexpect = pytest.importorskip("pexpect")
    pyte = pytest.importorskip("pyte")
    try:
        import readline  # noqa: F401
    except ImportError:
        pytest.skip("no readline")
    script = tmp_path / "repl.py"
    script.write_text(SCRIPT)
    screen = pyte.Screen(100, 30)
    stream = pyte.ByteStream(screen)
    env = {**os.environ, "TERM": "xterm-256color", "HOME": str(tmp_path), "INPUTRC": os.devnull,
           "PYTHONIOENCODING": "utf-8", "LANG": "C.UTF-8"}
    env.pop("NO_COLOR", None)
    p = pexpect.spawn(sys.executable, [str(script)], dimensions=(30, 100), env=env, cwd=str(tmp_path))
    p.delaybeforesend = None

    class T:
        def text(self):
            return "\n".join(r.rstrip() for r in screen.display)

        def pump(self, until, timeout=10.0):
            end = time.time() + timeout
            while time.time() < end:
                try:
                    stream.feed(p.read_nonblocking(65536, timeout=0.02))
                except pexpect.TIMEOUT:
                    pass
                except pexpect.EOF:
                    break
                if until(self.text()):
                    return time.time()
            raise AssertionError("timed out; screen:\n" + self.text())

        def settle(self, secs):
            end = time.time() + secs
            while time.time() < end:
                try:
                    stream.feed(p.read_nonblocking(65536, timeout=0.02))
                except (pexpect.TIMEOUT, pexpect.EOF):
                    pass

        def send(self, s):
            p.send(s)

        def prompt_row(self):
            rows = [r.rstrip() for r in screen.display if r.startswith("› ")]
            return rows[-1] if rows else None

    t = T()
    try:  # the child is killed even when it never gets as far as the prompt
        t.pump(lambda s: "/help commands" in s and s.rstrip().endswith("\n\n›"))
        yield t
    finally:
        p.close(force=True)


def asked(s, times=1):
    """The permission question is on screen `times` times and the last one is whole, up to its final ': '. Its
    first words are not enough: keys sent before the rest has arrived can reach the Esc watcher, not the
    question."""
    shown = s.count("[y]es") == times and s[s.rindex("[y]es"):].rstrip().endswith(":")
    if shown:  # a question reads only keys pressed after it was shown (escwatch.PROMPT_GRACE)
        time.sleep(PROMPT_GRACE + 0.1)
    return shown


def test_esc_stops_a_streaming_reply_and_the_prompt_works_again(term):
    term.send("go slow\r")
    term.pump(lambda s: "t3 " in s)
    sent = time.time()
    term.send("\x1b")
    stopped = term.pump(lambda s: "interrupted (Esc)" in s)
    assert stopped - sent < 0.4, f"took {stopped - sent:.3f}s"
    term.pump(lambda s: s.rstrip().endswith("\n\n›"))
    assert "t30 " not in term.text()  # the stream really stopped
    term.send("\x1b")  # Esc at the prompt belongs to the line editor; it interrupts nothing
    term.send("\x15hello again\r")
    term.pump(lambda s: "QUICK-AGAIN" in s)
    assert term.text().count("interrupted (Esc)") == 1


def test_arrow_key_and_typed_text_during_a_reply(term):
    term.send("go short\r")
    term.pump(lambda s: "s2 " in s)
    term.send("\x1b[A")  # up arrow: a sequence, not an Esc
    term.send("\x1bOB")  # down arrow in application mode
    term.send("\x1bx")  # Alt-x
    term.send("type ahead")
    term.settle(0.2)
    assert "type ahead" not in term.text()  # not echoed over the reply
    term.pump(lambda s: "END-SHORT" in s)
    term.pump(lambda s: term.prompt_row() == "› type ahead")
    assert "interrupted" not in term.text()
    term.send(" more\r")
    term.pump(lambda s: "QUICK-MORE" in s)


def test_esc_at_a_permission_question_answers_no_and_does_not_interrupt(term):
    term.send("runbash\r")
    term.pump(lambda s: "Allow" in s and asked(s))
    term.send("\x1b[D")  # an arrow key is ignored
    term.send("\x1b")  # Esc answers "no, and stop", at once: the turn stops as after [s]top, not as an interrupt
    term.pump(lambda s: "denied" in s.lower() and "Stopped:" in s)
    term.pump(lambda s: s.rstrip().endswith("\n\n›"))
    assert "interrupted (Esc)" not in term.text() and "AFTER-TOOL" not in term.text()
    term.send("ok then\r")
    term.pump(lambda s: "QUICK-THEN" in s)


def test_no_another_way_at_a_permission_question_lets_the_model_go_on(term):
    term.send("runbash\r")
    term.pump(lambda s: "Allow" in s and asked(s))
    assert "[y]es/[n]o,anotherway/[s]top/[a]lwaysforBash" in "".join(term.text().split())
    term.send("n\r")
    term.pump(lambda s: "AFTER-TOOL" in s)  # the refusal went back as the result and the model replied
    term.pump(lambda s: s.rstrip().endswith("\n\n›"))
    assert "Stopped:" not in term.text() and "interrupted" not in term.text()


def test_stop_at_a_permission_question_ends_the_turn(term):
    term.send("runbash\r")
    term.pump(lambda s: "Allow" in s and asked(s))
    term.send("s\r")
    term.pump(lambda s: "Stopped:" in s)
    term.pump(lambda s: s.rstrip().endswith("\n\n›"))
    assert "AFTER-TOOL" not in term.text()


def test_yes_at_a_permission_question_still_works_and_ctrl_c_there_cancels(term):
    term.send("runbash\r")
    term.pump(lambda s: "Allow" in s and asked(s))
    term.send("y\r")
    term.pump(lambda s: "AFTER-TOOL" in s)
    term.pump(lambda s: s.rstrip().endswith("\n\n›"))
    term.send("runbash\r")
    term.pump(lambda s: asked(s, times=2))
    term.send("\x03")  # Ctrl-C at the question cancels the whole turn, as before
    term.pump(lambda s: "Cancelled" in s or "interrupted by" in s.lower() or s.rstrip().endswith("\n\n›"))
    term.pump(lambda s: s.rstrip().endswith("\n\n›"))
    assert "interrupted (Esc)" not in term.text()
    term.send("fine\r")
    term.pump(lambda s: "QUICK-FINE" in s)

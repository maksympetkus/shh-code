"""PTY check of the unsandboxed-run question with the real repl(), Agent, Permissions and StatusLine and the
slow offline backend of test_pty_esc.py (screen rebuilt with pyte). Offline.

The question shows the exact command and says it runs with the user's full permissions; it offers only
[y]es / [n]o, another way / [s]top; "y" runs it and the result line says UNSANDBOXED; asked again for the next
call; "s" denies and stops the turn."""
import os
import sys
import time

import pytest

from shh_code.escwatch import PROMPT_GRACE
from test_pty_esc import SCRIPT as ESC_SCRIPT

SCRIPT = ESC_SCRIPT.replace(
    '''        elif "runbash" in last:''',
    '''        elif "rununsafe" in last:
            chunks = ['<tool_call>{"name": "Bash", "arguments": {"network": false, "command": "echo UNSBX-$((6*7))", '
                      '"sandbox": false}}</tool_call>']
        elif "runbash" in last:''')
assert SCRIPT.count("rununsafe") == 1


@pytest.fixture
def term(tmp_path):
    pexpect = pytest.importorskip("pexpect")
    pyte = pytest.importorskip("pyte")
    try:
        import readline  # noqa: F401
    except ImportError:
        pytest.skip("no readline")
    proj = tmp_path / "proj"
    proj.mkdir()
    script = tmp_path / "repl.py"
    script.write_text(SCRIPT)
    screen = pyte.Screen(160, 40)
    stream = pyte.ByteStream(screen)
    env = {**os.environ, "TERM": "xterm-256color", "HOME": str(tmp_path / "home"), "INPUTRC": os.devnull,
           "PYTHONIOENCODING": "utf-8", "LANG": "C.UTF-8"}
    (tmp_path / "home").mkdir()
    env.pop("NO_COLOR", None)
    p = pexpect.spawn(sys.executable, [str(script)], dimensions=(40, 160), env=env, cwd=str(proj))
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
                    return
            raise AssertionError("timed out; screen:\n" + self.text())

        def send(self, s):
            p.send(s)

    t = T()
    try:
        t.pump(lambda s: "/help commands" in s and s.rstrip().endswith("\n\n›"))
        yield t
    finally:
        p.close(force=True)


def asked(s, times=1):
    """The permission question is on screen `times` times and the last one is whole, up to its final ': '. Its
    first words are not enough: keys sent before the rest has arrived can reach the Esc watcher, not the
    question."""
    shown = s.count("Run it unsandboxed?") == times and s.rstrip().endswith("[y]es / [n]o, another way / [s]top:")
    if shown:  # a question reads only keys pressed after it was shown (escwatch.PROMPT_GRACE)
        time.sleep(PROMPT_GRACE + 0.1)
    return shown


def test_unsandboxed_question_yes_then_asked_again_and_no(term):
    term.send("rununsafe\r")
    term.pump(lambda s: asked(s))
    screen = term.text()
    assert "$ echo UNSBX-$((6*7))" in screen
    assert "OUTSIDE the sandbox, with your full permissions" in screen
    assert "Run it unsandboxed? [y]es / [n]o, another way / [s]top:" in screen and "[a]lways" not in screen
    term.send("a\r")  # not an answer here: asked again
    term.pump(lambda s: asked(s, times=2))
    term.send("y\r")
    term.pump(lambda s: "AFTER-TOOL" in s)
    assert "UNSANDBOXED" in term.text() and "UNSBX-42" in term.text()
    term.pump(lambda s: s.rstrip().endswith("\n\n›"))
    term.send("rununsafe\r")
    term.pump(lambda s: asked(s, times=3))
    term.send("s\r")  # "stop": the turn ends
    term.pump(lambda s: "denied" in s.lower())
    term.pump(lambda s: s.rstrip().endswith("\n\n›"))
    assert term.text().count("AFTER-TOOL") == 1

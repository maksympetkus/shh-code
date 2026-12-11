"""PTY check of the outside-path question with the real repl(), Agent, Permissions and StatusLine and the slow
offline backend of test_pty_esc.py (screen rebuilt with pyte). Offline.

- a Read of a file outside the project shows the exact real path and [y]es once / [n]o, another way / [s]top /
  [a]lways for its directory; "a" lets it run and the next Read there is not asked again; /add-dir lists the new
  directory.
- "n" refuses it, nothing of the file reaches the screen, and the model goes on (its next reply is shown).
- "s" refuses it and stops the turn; the prompt works on."""
import os
import re
import sys
import time

import pytest

from shh_code.escwatch import PROMPT_GRACE
from test_pty_esc import SCRIPT as ESC_SCRIPT

SCRIPT = ESC_SCRIPT.replace(
    '''        elif "runbash" in last:''',
    '''        elif "readout" in last:
            chunks = ['<tool_call>{"name": "Read", "arguments": {"path": "../out/a.txt"}}</tool_call>']
        elif "runbash" in last:''')
assert SCRIPT.count("readout") == 1


@pytest.fixture
def term(tmp_path):
    pexpect = pytest.importorskip("pexpect")
    pyte = pytest.importorskip("pyte")
    try:
        import readline  # noqa: F401
    except ImportError:
        pytest.skip("no readline")
    proj, out = tmp_path / "proj", tmp_path / "out"
    proj.mkdir()
    out.mkdir()
    (out / "a.txt").write_text("OUTSIDE-CONTENT\n")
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
        outside = str(out.resolve())

        def text(self):
            return "\n".join(r.rstrip() for r in screen.display)

        def flat(self):
            """The screen as one line: the rows joined back up unstripped (a row the terminal wrapped is full width,
            so a space at its last column stays) and each run of spaces as one. Joining the rstripped rows with ""
            dropped that space whenever the wrap fell on it, which depends on the length of the temp path."""
            return re.sub(r" +", " ", "".join(screen.display))

        def squashed(self):
            """The screen with every space and every row break gone, and the "↪ " that starts a row the question's
            detail was wrapped onto (permissions.Permissions._show_detail) taken off: a wrap may fall anywhere,
            between words or inside one."""
            return "".join(re.sub(r"^↪ ", "", r).replace(" ", "") for r in screen.display)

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


def question_shown(term):
    """The whole outside-path question is on screen, up to its last character ("... this session: "). Waiting
    for less (just "[a]lways for") can read the screen before the rest of the question has arrived. Checked on
    the flattened screen: the line carries the temp path, so the wrap can fall inside "this session:"."""
    def shown(_s):
        if "[a]lways for" in term.flat() and term.flat().rstrip().endswith("this session:"):
            time.sleep(PROMPT_GRACE + 0.1)  # a question reads only keys pressed after it was shown
            return True
        return False

    return shown


def test_always_for_the_directory(term):
    term.send("readout\r")
    term.pump(question_shown(term))
    screen = term.squashed()  # the detail lines carry the temp path and may wrap anywhere
    for shown in ["Read wants to read a path outside the directories this session may use",
                  os.path.join(term.outside, "a.txt"), "[y]es once / [n]o, another way / [s]top / [a]lways for this directory this session",
                  "[a]lways lets the file tools read (not change) files in this directory for the rest of the session",
                  f"(Bash commands still cannot write there):  {term.outside}  Allow?"]:
        assert shown.replace(" ", "") in screen, shown
    term.send("a\r")
    term.pump(lambda s: "AFTER-TOOL" in s)
    term.pump(lambda s: s.rstrip().endswith("\n\n›"))
    term.send("readout\r")
    term.pump(lambda s: s.count("AFTER-TOOL") == 2)
    assert term.text().count("[a]lways for") == 1  # not asked again
    term.pump(lambda s: s.rstrip().endswith("\n\n›"))
    term.send("/add-dir\r")
    # the listing is several lines written one by one: wait for the prompt after it, not just its first line
    term.pump(lambda s: "The file tools may use:" in s and s.rstrip().endswith("\n\n›"))
    listing = term.flat().split("The file tools may use:")[-1]
    assert term.outside + " (read)" in listing  # the line may wrap


def test_no_refuses_and_the_model_goes_on(term):
    term.send("readout\r")
    term.pump(question_shown(term))
    term.send("n\r")
    term.pump(lambda s: "denied" in s.lower())
    term.pump(lambda s: "AFTER-TOOL" in s)  # the model got the refusal as its result and replied
    term.pump(lambda s: s.rstrip().endswith("\n\n›"))
    assert "OUTSIDE-CONTENT" not in term.text() and "Stopped:" not in term.text()
    term.send("ok then\r")
    term.pump(lambda s: "QUICK-THEN" in s)


def test_stop_ends_the_turn(term):
    term.send("readout\r")
    term.pump(question_shown(term))
    term.send("s\r")
    term.pump(lambda s: "Stopped:" in s)
    term.pump(lambda s: s.rstrip().endswith("\n\n›"))
    assert "OUTSIDE-CONTENT" not in term.text() and "AFTER-TOOL" not in term.text()
    term.send("ok then\r")
    term.pump(lambda s: "QUICK-THEN" in s)

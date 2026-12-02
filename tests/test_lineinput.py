"""The REPL prompt: readline-safe prompts and multi-line messages (backslash continuation, pastes).
Offline; the PTY test runs the real repl() under a pseudo-terminal with a fake agent (no backend at all)."""
import io
import os
import sys
import textwrap
import time
from types import SimpleNamespace

import pytest

from shh_code import cli, lineinput
from shh_code.lineinput import CONTINUATION, GNU, LIBEDIT, PLAIN, read_message, rl_safe
from shh_code.ui import UI

BOLD = "\033[1m› \033[0m"


# ---------------------------------------------------------------- prompts

def test_rl_safe_wraps_every_escape_for_gnu_readline():
    assert rl_safe(BOLD, GNU) == "\001\033[1m\002› \001\033[0m\002"
    assert rl_safe("plain? ", GNU) == "plain? "


def test_rl_safe_drops_colour_under_libedit_and_keeps_it_without_readline():
    assert rl_safe(BOLD, LIBEDIT) == "› "
    assert rl_safe(BOLD, PLAIN) == BOLD


def test_readline_kind(monkeypatch):
    monkeypatch.delitem(sys.modules, "readline", raising=False)
    assert lineinput.readline_kind() == PLAIN
    monkeypatch.setitem(sys.modules, "readline", SimpleNamespace(__doc__="GNU readline", backend="readline"))
    assert lineinput.readline_kind() == GNU
    monkeypatch.setitem(sys.modules, "readline", SimpleNamespace(__doc__="x", backend="editline"))
    assert lineinput.readline_kind() == LIBEDIT
    monkeypatch.setitem(sys.modules, "readline", SimpleNamespace(__doc__="uses libedit"))
    assert lineinput.readline_kind() == LIBEDIT


def test_prompt_input_passes_a_safe_prompt(monkeypatch):
    seen = []
    monkeypatch.setitem(sys.modules, "readline", SimpleNamespace(__doc__="GNU readline"))
    monkeypatch.setattr("builtins.input", lambda p: seen.append(p) or "ok")
    assert lineinput.prompt_input(BOLD) == "ok"
    assert seen == ["\001\033[1m\002› \001\033[0m\002"]


# ---------------------------------------------------------------- multi-line messages

class Keys:
    """Fake input(): each entry is (text, seconds the user took) or an exception to raise."""

    def __init__(self, *entries, waiting=()):
        self.entries = list(entries)
        self.prompts = []
        self.now = 0.0
        self.waiting = list(waiting)  # what pending() answers, in order (False once used up)

    def input(self, prompt):
        self.prompts.append(prompt)
        e = self.entries.pop(0)
        if isinstance(e, BaseException):
            raise e
        text, took = e if isinstance(e, tuple) else (e, 1.0)
        self.now += took
        return text

    def clock(self):
        return self.now

    def pending(self):
        return self.waiting.pop(0) if self.waiting else False


def read(keys, paste=True):
    return read_message(keys.input, "› ", CONTINUATION, pending=keys.pending if paste else None, clock=keys.clock)


def test_single_line():
    k = Keys("hello")
    assert read(k) == "hello" and k.prompts == ["› "]


def test_backslash_continues_and_is_dropped():
    k = Keys("first \\", "second\\", "third")
    assert read(k) == "first \nsecond\nthird"
    assert k.prompts == ["› ", CONTINUATION, CONTINUATION]


def test_ctrl_d_at_continuation_sends_what_is_there():
    k = Keys("first\\", EOFError())
    assert read(k) == "first"


def test_ctrl_c_at_continuation_drops_the_message():
    with pytest.raises(KeyboardInterrupt):
        read(Keys("first\\", KeyboardInterrupt()))


def test_eof_at_first_prompt_propagates():
    with pytest.raises(EOFError):
        read(Keys(EOFError()))


def test_paste_burst_is_joined_and_sent_by_the_users_enter():
    # three pasted lines (the rest waits on stdin once the first is read), then the user presses Enter
    k = Keys("one", ("two", 0.0), ("", 0.0), ("four \\", 0.0), ("", 2.0), waiting=[True])
    assert read(k) == "one\ntwo\n\nfour \\"  # pasted backslashes are kept
    assert k.prompts == ["› "] + [CONTINUATION] * 4


def test_paste_whose_last_line_the_user_finishes():
    # the paste ends without a newline: its last line sits on the prompt until the user's Enter
    k = Keys("one", ("two plus typed", 3.0), waiting=[True])
    assert read(k) == "one\ntwo plus typed"


def test_backslash_after_a_paste_keeps_going():
    k = Keys("one", ("typed \\", 3.0), "more", waiting=[True])
    assert read(k) == "one\ntyped \nmore"


def test_no_paste_detection_without_pending():
    k = Keys("one", "two", waiting=[True])
    assert read(k, paste=False) == "one" and k.entries == ["two"]


def test_carriage_returns_become_newlines():
    assert read(Keys("a\r\nb\rc")) == "a\nb\nc"


# ---------------------------------------------------------------- the REPL

class FakeAgent:
    memory = memory_off = recorder = None

    def __init__(self, ui):
        self.ui, self.turns = ui, []

    def run_turn(self, text):
        self.turns.append(text)
        return SimpleNamespace(status="done")


def test_repl_multi_line_is_one_turn_and_never_a_command(capsys):
    ui = UI(color=False)
    agent = FakeAgent(ui)
    keys = iter(["/help\\", "explain this", "# not a memory\\", "x", "/exit"])
    assert cli.repl(agent, ui, interactive=True, input_fn=lambda p: next(keys)) == 0
    assert agent.turns == ["/help\nexplain this", "# not a memory\nx"]
    assert "Commands:" not in capsys.readouterr().out


def test_repl_piped_input_is_unchanged():
    ui = UI(color=False)
    agent = FakeAgent(ui)
    keys = iter(["one\\", "two", "/exit"])
    assert cli.repl(agent, ui, interactive=False, input_fn=lambda p: next(keys)) == 0
    assert agent.turns == ["one\\", "two"]


# ---------------------------------------------------------------- PTY: what the terminal shows

REPL_SCRIPT = textwrap.dedent("""
    import sys
    from types import SimpleNamespace
    from shh_code import cli
    from shh_code.ui import UI

    class Agent:
        memory = memory_off = recorder = None
        def __init__(self, ui): self.ui, self.n = ui, 0
        def run_turn(self, text):
            self.n += 1
            self.ui.line(f"TURN{self.n} {text.count(chr(10)) + 1} lines {len(text)} chars")
            return SimpleNamespace(status="done")

    if "--readline" in sys.argv:  # the fallback prompt, as where prompt_toolkit is missing
        from shh_code import ptkinput
        ptkinput.usable = lambda *a: False
    ui = UI(color=True)
    sys.exit(cli.repl(Agent(ui), ui, interactive=True))
""")


@pytest.mark.parametrize("editor", ["prompt_toolkit", "readline"])
def test_pty_long_line_and_continuation_keep_every_row(tmp_path, editor):
    pexpect = pytest.importorskip("pexpect")
    pyte = pytest.importorskip("pyte")
    try:
        import readline  # noqa: F401
    except ImportError:
        pytest.skip("no readline")
    script = tmp_path / "repl.py"
    script.write_text(REPL_SCRIPT)
    screen = pyte.Screen(80, 24)
    stream = pyte.ByteStream(screen)
    env = {**os.environ, "TERM": "xterm-256color", "HOME": str(tmp_path), "INPUTRC": os.devnull}
    env.pop("NO_COLOR", None)
    argv = [str(script)] + (["--readline"] if editor == "readline" else [])
    p = pexpect.spawn(sys.executable, argv, dimensions=(24, 80), env=env, cwd=str(tmp_path))
    p.delaybeforesend = None  # pexpect waits 50 ms before every send by default

    def pump(until, timeout=10.0):
        end = time.time() + timeout
        while time.time() < end:
            try:
                stream.feed(p.read_nonblocking(65536, timeout=0.1))
            except pexpect.TIMEOUT:
                pass
            except pexpect.EOF:
                break
            if until(screen.display):
                return
        raise AssertionError("timed out; screen:\n" + "\n".join(screen.display))

    try:
        pump(lambda d: any(r.startswith("› ") for r in d))
        long = "a" * 100 + "b" * 100
        for ch in long:  # typed key by key, as fast as a person types, so readline redraws as the line wraps
            p.send(ch)
            try:
                stream.feed(p.read_nonblocking(65536, timeout=0.01))
            except pexpect.TIMEOUT:
                pass
        p.send("\r")
        # wait for the next prompt: typed during the turn, the Enter would only be a space in the type-ahead
        pump(lambda d: any("TURN1" in r for r in d) and "\n".join(r.rstrip() for r in d).rstrip().endswith("\n\n›"))
        p.send("first row\\\r")
        pump(lambda d: any(r.startswith("… ") for r in d))
        p.send("second row\r")
        pump(lambda d: any("TURN2" in r for r in d))
    finally:
        p.close(force=True)
    rows = [r.rstrip() for r in screen.display]
    text = "\n".join(rows)
    assert "TURN1 1 lines 200 chars" in text
    if editor == "readline":
        # readline leaves the typed message on screen, every wrapped row of it, backslash included
        i = rows.index("› " + "a" * 78)
        assert rows[i + 1] == "a" * 22 + "b" * 58 and rows[i + 2] == "b" * 42
        assert "› first row\\" in rows and "… second row" in rows
    else:
        # prompt_toolkit erases it on Enter and the REPL shows it again as a block (ui.user_message), wrapped
        # inside its 79-cell band with the "›" bar on every row, once
        i = rows.index("› " + "a" * 77)
        assert rows[i + 1] == "› " + "a" * 23 + "b" * 54 and rows[i + 2] == "› " + "b" * 46
        assert rows.count("› " + "a" * 77) == 1
        assert "› first row" in rows and "› second row" in rows and "… second row" not in rows
    assert "TURN2 2 lines 20 chars" in text and "TURN3" not in text


# --- history: in memory only, cleared on /clear and at exit ---------------------------------------------

class FakeReadline:
    def __init__(self):
        self.cleared = 0

    def clear_history(self):
        self.cleared += 1


def test_clear_history_uses_readline_when_loaded(monkeypatch):
    fake = FakeReadline()
    monkeypatch.setitem(sys.modules, "readline", fake)
    lineinput.clear_history()
    assert fake.cleared == 1


def test_clear_history_is_guarded(monkeypatch):
    monkeypatch.delitem(sys.modules, "readline", raising=False)
    lineinput.clear_history()  # never imported: nothing to do

    class NoClear:  # some libedit builds lack it
        pass

    monkeypatch.setitem(sys.modules, "readline", NoClear())
    lineinput.clear_history()

    class Broken:
        def clear_history(self):
            raise RuntimeError("quirk")

    monkeypatch.setitem(sys.modules, "readline", Broken())
    lineinput.clear_history()


def test_setup_readline_disarms_pythons_history_hook(monkeypatch):
    pytest.importorskip("readline")
    monkeypatch.setattr(sys, "__interactivehook__", lambda: pytest.fail("site.py's hook must not run"),
                        raising=False)
    lineinput.setup_readline()
    assert sys.__interactivehook__ is lineinput._no_history_hook
    sys.__interactivehook__()  # a no-op: reads and writes nothing


def test_no_code_reads_or_writes_a_history_file():
    import re
    from pathlib import Path

    import shh_code

    root = Path(shh_code.__file__).parent
    bad = re.compile(r"(write|append|read)_history_file|set_history_length|PYTHONSTARTUP|register_readline")
    hits = [f"{p.relative_to(root)}:{n}" for p in root.rglob("*.py")
            for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) if bad.search(line)]
    assert hits == []


def test_repl_clears_history_on_clear_and_at_exit(monkeypatch):
    fake = FakeReadline()
    monkeypatch.setitem(sys.modules, "readline", fake)

    class Agent:
        recorder = None
        memory = memory_off = None

        def reset(self):
            pass

    lines = iter(["/clear", "/exit"])
    ui = UI(out=io.StringIO(), err=io.StringIO(), color=False)
    assert cli.repl(Agent(), ui, False, input_fn=lambda prompt: next(lines)) == cli.EXIT_OK
    assert fake.cleared == 2

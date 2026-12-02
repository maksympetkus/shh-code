"""How a turn is laid out on screen (ui.py): the user's message as a "›" block on a background band, the reply
under a "●" marker with its text indented two cells, and one blank line between turns. Offline unit tests here;
a PTY test with a fake backend at the end checks the real REPL screen with pyte."""
import io
import os
import re
import sys
import textwrap
import time

import pytest
from rich.cells import cell_len

from shh_code import cli
from shh_code.markdown import make_console, render_block
from shh_code.ui import ACCENT, BAND_DARK, BAND_FG_DARK, BAND_FG_LIGHT, BAND_LIGHT, UI, user_block

ANSI = re.compile(r"\x1b\[[0-9;]*m")


class TTY(io.StringIO):
    def isatty(self):
        return True


def plain(text):
    return ANSI.sub("", text)


def stream(ui, text, size=3):
    for i in range(0, len(text), size):
        ui.reply(text[i:i + size])


# ---------------------------------------------------------------- the user block

def test_plain_block_has_the_bar_on_every_line_and_no_escape_codes():
    assert user_block("first\n\nthird  ", None, color=False) == "› first\n›\n› third\n"


def test_colour_block_is_a_band_of_the_given_width_with_the_bar_on_every_row():
    out = user_block("short\nsecond line", 30, color=True)
    rows = out.splitlines()
    assert len(rows) == 2
    for row in rows:
        assert row.startswith(BAND_DARK + ACCENT + "›") and row.endswith("\x1b[0m")
        assert cell_len(plain(row)) == 30  # padded to the band's width, never wider
    assert [plain(r).rstrip() for r in rows] == ["› short", "› second line"]
    assert user_block("x", 10, color=True, light=True).startswith(BAND_LIGHT)


def text_on_a_background_without_a_foreground(rendered):
    """Every piece of visible text that sits on a background colour set by an escape code while the foreground is
    still the terminal's default (unreadable when the terminal's theme is the opposite of the background), and
    the lines that end with a colour still set (it would bleed into the next line)."""
    bad, bleeding = [], []
    fg = bg = None
    for n, line in enumerate(rendered.split("\n")):
        pos = 0
        for m in [*ANSI.finditer(line), None]:
            text = line[pos:m.start() if m else len(line)]
            if text.strip() and bg is not None and fg is None:
                bad.append(text)
            if m is None:
                break
            pos = m.end()
            codes = [int(c) for c in m.group()[2:-1].split(";") if c] or [0]
            i = 0
            while i < len(codes):
                c = codes[i]
                if c in (38, 48):
                    step = 3 if codes[i + 1] == 5 else 5
                    value = tuple(codes[i:i + step])
                    fg, bg = (value, bg) if c == 38 else (fg, value)
                    i += step
                    continue
                if c == 0:
                    fg = bg = None
                elif 30 <= c <= 37 or 90 <= c <= 97:
                    fg = c
                elif c == 39:
                    fg = None
                elif 40 <= c <= 47 or 100 <= c <= 107:
                    bg = c
                elif c == 49:
                    bg = None
                i += 1
        if fg is not None or bg is not None:
            bleeding.append(n)
    return bad, bleeding


def test_the_band_always_brings_its_own_text_colour_and_resets_both_at_each_line_end():
    for light, fg in ((False, BAND_FG_DARK), (True, BAND_FG_LIGHT)):
        out = user_block("the quick brown fox jumps over the lazy dog\nsecond", 16, color=True, light=light)
        rows = out.splitlines()
        assert all(fg in r for r in rows)
        # the bar's bold is switched off without falling back to the default foreground
        assert all("\x1b[22;39m" not in r and "\x1b[39m" not in r for r in rows)
        assert text_on_a_background_without_a_foreground(out) == ([], [])
        assert all(r.endswith("\x1b[0m") for r in rows)
    assert text_on_a_background_without_a_foreground(user_block("no width", None, color=True)) == ([], [])
    assert BAND_FG_DARK == "\x1b[38;5;252m" and BAND_FG_LIGHT == "\x1b[38;5;235m"


def test_the_checker_catches_a_band_with_the_default_foreground():
    assert text_on_a_background_without_a_foreground("\x1b[48;5;236mhi\x1b[0m") == (["hi"], [])
    assert text_on_a_background_without_a_foreground("\x1b[48;5;236;38;5;252mhi") == ([], [0])
    assert text_on_a_background_without_a_foreground("\x1b[41m  \x1b[0m") == ([], [])  # only spaces


def test_rendered_markdown_never_puts_default_coloured_text_on_a_background():
    text = ("# Title\n\nSome `inline code`, **bold** and *italic*.\n\n```python\ndef f(x):\n    return x  # note\n```"
            "\n\n```\nplain fenced text\n```\n\n```diff\n-old\n+new\n```\n\n> a quote with `code`\n\n"
            "| a | b |\n|---|---|\n| `1` | 2 |\n\n- item with `code`\n")
    for block in text.split("\n\n"):
        rendered = render_block(make_console(io.StringIO(), 60), block)
        assert text_on_a_background_without_a_foreground(rendered) == ([], []), (block, rendered)


def test_user_message_with_no_color_has_no_band_or_escape_codes(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("COLORFGBG", "0;15")
    out = TTY()
    UI(out=out, err=io.StringIO()).user_message("hello there")
    assert out.getvalue() == "› hello there\n\n"


def test_long_lines_wrap_inside_the_band_at_a_space_or_between_characters():
    rows = [plain(r) for r in user_block("the quick brown fox jumps over the lazy dog", 16, color=True).splitlines()]
    assert [r.rstrip() for r in rows] == ["› the quick", "› brown fox", "› jumps over the", "› lazy dog"]
    assert all(cell_len(r) == 16 for r in rows)
    rows = [plain(r) for r in user_block("x" * 30, 12, color=True).splitlines()]
    assert [r.rstrip() for r in rows] == ["› " + "x" * 10] * 3


def test_wide_characters_never_straddle_rows_or_overflow():
    rows = [plain(r) for r in user_block("漢字かな" * 5, 11, color=True).splitlines()]
    assert all(cell_len(r) == 11 for r in rows)  # 9 cells inside: four wide characters and one cell of padding
    assert "".join(r[2:].rstrip() for r in rows) == "漢字かな" * 5
    assert all(cell_len(r[2:].rstrip()) == 8 for r in rows[:-1])


def test_a_very_narrow_terminal_still_fits():
    for width in (3, 4, 5, 8):
        rows = [plain(r) for r in user_block("hello world", width, color=True).splitlines()]
        assert all(cell_len(r) == width for r in rows), (width, rows)
        assert "".join(r[2:].strip() for r in rows) == "helloworld"


def test_user_message_on_a_terminal_is_padded_to_its_width_and_followed_by_a_blank_line(monkeypatch):
    monkeypatch.setenv("COLUMNS", "40")
    out = TTY()
    ui = UI(out=out, err=io.StringIO(), color=True, markdown=True)
    ui.user_message("hello\nthere")
    rows = out.getvalue().split("\n")
    assert [cell_len(plain(r)) for r in rows[:2]] == [39, 39]  # one cell short of the edge
    assert rows[2:] == ["", ""]  # the blank line after the block


def test_user_message_with_no_color_keeps_the_markers(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    out = TTY()
    ui = UI(out=out, err=io.StringIO())
    ui.user_message("one\ntwo\x1b[2J")
    assert out.getvalue() == "› one\n› two\\x1b[2J\n\n"  # sanitised, no escape codes of our own either


def test_user_message_and_gap_add_nothing_in_one_shot_mode():
    out, err = io.StringIO(), io.StringIO()
    ui = UI(out=out, err=err, oneshot=True)
    ui.user_message("hi")
    ui.gap()
    ui.reply("streamed")
    ui.result("The answer.")
    assert out.getvalue() == "The answer.\n" and err.getvalue() == ""


# ---------------------------------------------------------------- the reply

def test_raw_reply_starts_with_the_marker_and_is_indented_across_chunks():
    out = io.StringIO()
    ui = UI(out=out, err=io.StringIO(), color=False)
    for chunk in ["\n", "Hel", "lo\nwor", "ld\n", "\n", "end"]:
        ui.reply(chunk)
    ui.end_reply()
    ui.tool("Read a.txt")
    ui.reply("Again.\n")
    assert out.getvalue() == "● Hello\n  world\n\n  end\n● Read a.txt\n● Again.\n"
    assert "\x1b" not in out.getvalue()


def test_markdown_reply_is_marked_indented_and_wrapped_two_cells_narrower(monkeypatch):
    monkeypatch.setenv("COLUMNS", "40")
    out = TTY()
    ui = UI(out=out, err=io.StringIO(), color=True, markdown=True)
    text = ("A paragraph long enough that it has to wrap at least once here.\n\n"
            "- first item\n- second item\n\n```python\nx = 1\n```\n\nThe end.\n")
    stream(ui, text, size=4)
    ui.end_reply()
    rows = plain(out.getvalue()).split("\n")
    shown = [r for r in rows if r.strip()]
    assert shown[0].startswith("● A paragraph")
    assert all(r.startswith("  ") for r in shown[1:]), shown
    assert all(cell_len(r) <= 40 for r in rows), rows
    assert len([r for r in shown if "paragraph" in r or "wrap" in r]) >= 2  # it wrapped, under the indent
    assert any("• first item" in r for r in shown) and any("x = 1" in r for r in shown)
    assert shown[-1] == "  The end."
    # a line that shows nothing is empty: the indent is not added to it (a code block's rows have a background)
    assert all(r == "" or "\x1b[48" in r for r in out.getvalue().split("\n") if not plain(r).strip())


def test_a_reply_after_a_tool_line_gets_its_own_marker():
    out = TTY()
    ui = UI(out=out, err=io.StringIO(), color=True, markdown=True)
    stream(ui, "Looking.\n")
    ui.end_reply()
    ui.tool("Glob *.py")
    stream(ui, "Found two.\n\nDone.\n")
    ui.end_reply()
    rows = [r for r in plain(out.getvalue()).split("\n") if r]
    assert rows == ["● Looking.", "● Glob *.py", "● Found two.", "  Done."]


def test_gap_keeps_exactly_one_blank_line():
    out = io.StringIO()
    ui = UI(out=out, err=io.StringIO(), color=False)
    ui.gap()  # nothing on screen yet: no blank line at the top
    ui.line("a")
    ui.gap()
    ui.gap()
    ui.reply("b")
    ui.gap()
    ui.user_message("c")
    ui.gap()
    assert out.getvalue() == "a\n\n● b\n\n› c\n\n"


# ---------------------------------------------------------------- the REPL

class FakeAgent:
    memory = memory_off = recorder = None

    def __init__(self, ui):
        self.ui, self.turns = ui, []

    def run_turn(self, text):
        self.turns.append(text)
        self.ui.reply(f"reply to {text}")
        self.ui.end_reply()
        self.ui.line("✓ verified")
        return type("R", (), {"status": "done"})()


def test_repl_with_an_erasing_prompt_shows_the_block_and_echoes_commands(monkeypatch):
    out = io.StringIO()
    ui = UI(out=out, err=io.StringIO(), color=False)
    keys = iter(["two\nlines", "/todos", "/tmp/x is a path", ""])

    class Reader:
        erases = True

        def __call__(self, prompt, continuation):
            try:
                return next(keys)
            except StopIteration:
                raise EOFError from None

    agent = FakeAgent(ui)
    agent.todo_report = lambda: "no todos"
    assert cli._repl_loop(agent, ui, True, input, None, None, False, Reader()) == 0
    assert agent.turns == ["two\nlines", "/tmp/x is a path"]
    assert out.getvalue().split("\n", 1)[1] == (
        "\n› two\n› lines\n\n● reply to two\n  lines\n✓ verified\n"
        "\n› /todos\nno todos\n"
        "\n› /tmp/x is a path\n\n● reply to /tmp/x is a path\n✓ verified\n\n")


def test_repl_on_readline_leaves_the_typed_text_and_adds_the_spacing(monkeypatch):
    out = io.StringIO()
    ui = UI(out=out, err=io.StringIO(), color=False)
    keys = iter(["hello", "/todos"])

    def read(input_fn, prompt, continuation, pending=None):
        try:
            return next(keys)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr(cli, "read_message", read)
    agent = FakeAgent(ui)
    agent.todo_report = lambda: "no todos"
    assert cli._repl_loop(agent, ui, True, input, None, None, False, None) == 0
    # the typed "› hello" is readline's echo (not in this captured stream); no block is drawn over it
    assert out.getvalue().split("\n", 1)[1] == "\n\n● reply to hello\n✓ verified\n\nno todos\n\n"


def test_is_command():
    assert cli._is_command("/help") and cli._is_command("/model x --session-only") and cli._is_command("# note")
    assert not cli._is_command("/tmp/x is a path") and not cli._is_command("hello")
    assert not cli._is_command("/help\nmore")


# ---------------------------------------------------------------- PTY: the real REPL screen

PTY_SCRIPT = textwrap.dedent("""
    import sys, time
    from shh_code import cli
    from shh_code.agent import Agent
    from shh_code.backends.base import (AttestationReport, Backend, Check, ModelInfo,
                                           ResponseVerification, StreamEvent)
    from shh_code.permissions import Permissions
    from shh_code.status import StatusLine
    from shh_code.ui import UI

    ADDR = "0xabcdef0123456789abcdef0123456789abcdef01"
    REPLY = ("Here is the answer, in a sentence long enough to wrap at the width of this terminal.\\n\\n"
             "- one item\\n- another item\\n")

    class Fake(Backend):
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
            for i in range(0, len(REPLY), 5):
                time.sleep(0.01)
                yield StreamEvent("content", REPLY[i:i + 5])
            self._last = ResponseVerification(True, True, [Check("sig", True)])
        def last_verification(self):
            return self._last

    status = StatusLine(sys.stderr, animations=False)
    ui = UI(color=True, status=status)
    agent = Agent(Fake(), Permissions(interactive=True), ui, cwd=".", signing_address=ADDR)
    sys.exit(cli.repl(agent, ui, interactive=True))
""")


def test_pty_two_line_message_block_reply_and_spacing(tmp_path):
    pexpect = pytest.importorskip("pexpect")
    pyte = pytest.importorskip("pyte")
    pytest.importorskip("prompt_toolkit")
    script = tmp_path / "repl.py"
    script.write_text(PTY_SCRIPT)
    screen = pyte.Screen(80, 40)
    stream_ = pyte.ByteStream(screen)
    env = {**os.environ, "TERM": "xterm-256color", "HOME": str(tmp_path), "INPUTRC": os.devnull,
           "PYTHONIOENCODING": "utf-8", "LANG": "C.UTF-8"}
    env.pop("NO_COLOR", None)
    env.pop("COLORFGBG", None)
    p = pexpect.spawn(sys.executable, [str(script)], dimensions=(40, 80), env=env, cwd=str(tmp_path))
    p.delaybeforesend = None

    def text():
        return "\n".join(r.rstrip() for r in screen.display)

    def pump(until, timeout=10.0):
        end = time.time() + timeout
        while time.time() < end:
            try:
                stream_.feed(p.read_nonblocking(65536, timeout=0.05))
            except pexpect.TIMEOUT:
                pass
            except pexpect.EOF:
                break
            if until(text()):
                return
        raise AssertionError("timed out; screen:\n" + text())

    try:
        pump(lambda s: "/help commands" in s and any(r.startswith("› ") for r in screen.display))
        time.sleep(0.2)
        p.send("first line of mine\x1b\rsecond line\r")  # Alt-Enter makes it two lines
        pump(lambda s: "turn in" in s and s.rstrip().endswith("\n\n›"))
        time.sleep(0.2)
        pump(lambda s: True, timeout=0.2)
        rows = [r.rstrip() for r in screen.display]
        buffer = screen.buffer
    finally:
        p.close(force=True)

    # the message is shown once, as the block (the prompt's own "… " continuation was erased)
    assert rows.count("› first line of mine") == 1 and rows.count("› second line") == 1
    assert "… second line" not in rows
    i = rows.index("› first line of mine")
    assert rows[i + 1] == "› second line" and rows[i - 1] == "" and rows[i + 2] == ""
    # the band: every cell of both rows (padded to 79 columns) has the grey background, the 80th has not
    for y in (i, i + 1):
        assert {buffer[y][x].bg for x in range(79)} == {"303030"}, y
        assert buffer[y][79].bg == "default"
    assert buffer[i][0].fg != "default" and buffer[i][0].bold  # the accent bar
    # the reply: "●" then its text, indented under it, wrapped inside the width
    j = rows.index("● Here is the answer, in a sentence long enough to wrap at the width of this")
    assert rows[j + 1] == "  terminal." and rows[j + 2] == ""
    assert rows[j + 3].startswith("   • one item") and rows[j + 4].startswith("   • another item")
    # then the verified and durations lines, a blank line, and the next prompt
    assert rows[j + 5].startswith("✓ verified 1 response")
    assert rows[j + 6].startswith("  reply ")
    last = max(n for n, r in enumerate(rows) if r)
    assert rows[last] == "›" and rows[last - 1] == ""
    assert any(r.startswith("turn in ") for r in rows[j + 7:last - 1])

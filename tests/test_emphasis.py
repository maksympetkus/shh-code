"""Bold for shh's own fixed words (ui.emph): on a colour terminal only, and never switched on by model text."""
import io

import pytest

from shh_code import agent as agent_mod
from shh_code.permissions import Permissions
from shh_code.ui import BOLD_END, UI, Bold, Marked, emph

BOLD = "\033[1m"


class Tty(io.StringIO):
    encoding = "utf-8"

    def isatty(self):
        return True


@pytest.fixture
def colour(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")


def test_emph_marks_only_bold_parts():
    m = emph("a ", Bold("b"), " c")
    assert isinstance(m, Marked)
    out = Tty()
    UI(out=out, err=out, color=True).line(m)
    assert out.getvalue() == f"a {BOLD}b{BOLD_END} c\n"


def test_no_colour_means_no_escapes():
    out = io.StringIO()
    UI(out=out, err=out, color=False).paragraph(emph("a ", Bold("b"), " c"), "yellow")
    assert out.getvalue() == "a b c\n"


def test_bold_inside_a_coloured_line_puts_the_colour_back():
    out = Tty()
    UI(out=out, err=out, color=True).line(emph("x ", Bold("y"), " z"), "dim")
    assert out.getvalue() == f"\033[2mx {BOLD}y{BOLD_END}\033[2m z\033[0m\n"


@pytest.mark.parametrize("hostile", ["\x0eboom\x0f", "\033[1mboom\033[0m", "\x0e\033[1m"])
def test_model_text_cannot_turn_bold_on(hostile):
    out = Tty()
    ui = UI(out=out, err=out, color=True)
    ui.line(emph(hostile, " then ", Bold("ours")))
    ui.line(hostile)  # a plain str is sanitised as always
    ui.paragraph(hostile)
    text = out.getvalue()
    assert text.count(BOLD) == 1 and "\x0e" not in text and "\x0f" not in text and "\033[0m" not in text
    assert "\\x0e" in text or "\\x1b" in text


def test_a_plain_str_built_from_marked_text_shows_the_marks_as_escapes():
    out = Tty()
    UI(out=out, err=out, color=True).line(str(emph(Bold("x"))) + "!")  # not Marked any more: sanitised
    assert BOLD not in out.getvalue() and "\\x0e" in out.getvalue()


def test_a_bold_part_wrapped_over_rows_is_bold_on_each(monkeypatch):
    monkeypatch.setattr("shutil.get_terminal_size", lambda *a: __import__("os").terminal_size((30, 24)))
    out = Tty()
    ui = UI(out=out, err=out, color=True)
    ui.check(True, emph("lead ", Bold("one two three four five six seven eight"), " end"))
    rows = out.getvalue().rstrip("\n").split("\n")
    assert len(rows) >= 2 and all(BOLD in r for r in rows[:2])
    assert all(len(r.replace(BOLD, "").replace(BOLD_END, "").replace("\033[32m", "").replace("\033[0m", "")) < 30
               for r in rows)
    ui.box_prefix = "│ "
    out.seek(0)
    out.truncate()
    ui.check(True, emph("lead ", Bold("one two three four five six seven eight"), " end"))
    rows = out.getvalue().rstrip("\n").split("\n")
    assert len(rows) >= 2 and all(r.count(BOLD) == r.count(BOLD_END) for r in rows)


def _question(detail, out):
    p = Permissions(interactive=True, input_fn=lambda q: "n", out=out)
    p.ask("Bash outside the sandbox", detail, "Run it unsandboxed?", always_ok=False)
    return out.getvalue()


def test_the_unsandboxed_warning_is_bold_on_a_terminal(colour):
    detail = emph("  $ rm -rf build", Marked("\n"), "  This command runs ", Bold("OUTSIDE the sandbox"), ", with")
    text = _question(detail, Tty())
    assert f"{BOLD}OUTSIDE the sandbox{BOLD_END}" in text and text.count(BOLD) == 1


def test_the_unsandboxed_warning_is_plain_with_no_colour(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    detail = emph("  This command runs ", Bold("OUTSIDE the sandbox"), ", with")
    assert _question(detail, Tty()) == "  This command runs OUTSIDE the sandbox, with\n"
    monkeypatch.delenv("NO_COLOR")
    assert _question(detail, io.StringIO()) == "  This command runs OUTSIDE the sandbox, with\n"  # not a terminal


def test_a_command_holding_the_marks_or_escapes_stays_plain(colour):
    command = "echo \x0ebold?\x0f \033[1mbold?\033[0m"
    detail = emph(f"  $ {command}", Marked("\n"), "  This command runs ", Bold("OUTSIDE the sandbox"), ".")
    text = _question(detail, Tty())
    assert text.count(BOLD) == 1 and "\x0e" not in text and "\\x0e" in text and "\\x1b[1m" in text
    # an unmarked detail (what every other question passes) is sanitised whole, the marks included
    text = _question(f"  $ {command} \x0e", Tty())
    assert BOLD not in text and "\x0e" not in text


def test_network_warning_is_shown_above_a_short_question():
    assert agent_mod.NETWORK_QUESTION == "Allow network access?"
    assert "\x0enetwork access\x0f" in agent_mod._NETWORK_WARNING_LINUX
    assert "\x0estart programs outside the sandbox\x0f" in agent_mod._NETWORK_WARNING_LINUX

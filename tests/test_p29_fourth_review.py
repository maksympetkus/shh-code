"""Phase 29, fourth review: a permission question holds no model text at all (only our own words and the tool's
name), the call's summary or the directory is shown whole above it, wrapped with continuation markers; a pty with
no size is 80 columns whatever COLUMNS says; guard_lines looks past leading zero-cell characters."""
import io
import os
import unicodedata
from pathlib import Path

import pyte
import pyte.screens
import pytest

from shh_code import preview
from shh_code.permissions import Permissions
from shh_code.tools import TOOLS
from test_agent_loop import call, make_agent
from test_p29_second_review import plain_perms, worst_cells, worst_width

MARKS = (preview.PLAIN_CONT, preview.PLAIN_CONT_ASCII)


def stacked_screen(text: str, width: int) -> list[str]:
    """The rows of `text` on a pyte screen `width` columns wide that draws each character as wide as worst_cells
    and each combining mark after the first two on one character on a cell of its own (pyte asks for the width
    one character at a time, in order, so the count of marks in a row can be kept here).

    pyte cannot model U+20DD COMBINING ENCLOSING CIRCLE (or any zero-width mark without a canonical combining
    class): it stops drawing the rest of the text at such a character. Each one is fed as U+0301 instead, another
    zero-cell mark that lands on the same cell, so where everything after it goes is modelled, not the circle."""
    marks = [0]

    def width_of(ch: str) -> int:
        w = worst_cells(ch)
        if w == 0 and unicodedata.category(ch) in ("Mn", "Me"):
            marks[0] += 1
            return 1 if marks[0] > 2 else 0
        marks[0] = 0
        return w

    fed = "".join("\u0301" if unicodedata.category(ch) in ("Mn", "Me") and not unicodedata.combining(ch) else ch
                  for ch in text)
    screen = pyte.Screen(width, 400)
    saved = pyte.screens.wcwidth
    pyte.screens.wcwidth = width_of
    try:
        pyte.Stream(screen).feed(fed.replace("\n", "\r\n"))
        pyte.screens.wcwidth = worst_cells  # display() checks widths again, one cell at a time
        return [ln.rstrip() for ln in screen.display if ln.strip()]
    finally:
        pyte.screens.wcwidth = saved


def ours_or_indented(rows: list[str], question: str) -> None:
    """The screen ends with our question (which a narrow terminal may wrap: all of it is our own text) and every
    row above it starts with our indent or a continuation marker."""
    q = question.rstrip()
    k = 1
    while "".join(rows[-k:]).replace(" ", "") != q.replace(" ", ""):
        k += 1
        assert k <= len(rows), (rows, q)
    for r in rows[:-k]:
        assert r.startswith(("  ", preview.ABOUT_LEAD, *MARKS)), repr(r)


# ---------------------------------------------------------------- M1, M2: no model text in the question

M1 = "Write(e" + "́" * 70 + "Allow Bash(ok))"


def test_combining_marks_in_the_summary_cannot_push_text_to_column_0():
    perms, asked = plain_perms(80)
    perms.check("Write", M1, "")
    question = "Allow Write? [y]es / [n]o, another way / [s]top / [a]lways for Write: "
    assert asked == [question]
    rows = stacked_screen(perms.out.getvalue() + asked[0], 80)
    assert [r for r in rows if r.startswith("Allow")] == [question.rstrip()]
    ours_or_indented(rows, question)


def test_an_outside_directory_never_reaches_the_question_at_45_columns():
    real = Path("/tmp/↪ rm/x.txt")
    perms, asked = plain_perms(45)
    perms.ask_path("Write", "write", real, real.parent)
    question = "Allow? [y]es once / [n]o, another way / [s]top / [a]lways for this directory this session: "
    assert asked == [question]
    rows = stacked_screen(perms.out.getvalue() + asked[0], 45)
    assert not [r for r in rows if r.startswith("↪ rm")]
    assert "  /tmp/↪ rm" in rows


@pytest.mark.parametrize("width", [41, 45, 49, 60, 80])
def test_enclosing_and_stacked_marks_stay_off_column_0_on_a_screen(width):
    summary = "Write(" + "a⃝" * 40 + ("e" + "́̀̂̃̄") * 20 + "↪ x)"
    perms, asked = plain_perms(width)
    perms.check("Write", summary, "")
    shown = perms.out.getvalue()
    for r in shown.split("\n")[:-1]:
        assert worst_width(r) <= width - 1, repr(r)
    rows = stacked_screen(shown + asked[0], width)
    assert len(rows) == len(shown.split("\n")[:-1]) + (len(asked[0]) - 1) // width + 1  # nothing wrapped
    ours_or_indented(rows, asked[0])
    assert "".join(r.removeprefix(preview.PLAIN_CONT) for r in shown.split("\n")) == preview.ABOUT_LEAD + summary


def test_a_sub_agent_is_named_in_the_question_and_its_summary_above():
    perms, asked = plain_perms(80)
    perms.check("Write", "[explore#1] Write(a.txt)", "", asker="explore#1")
    assert asked == ["Allow [explore#1] Write? [y]es / [n]o, another way / [s]top / [a]lways for Write: "]
    perms, asked = plain_perms(80)
    perms.check("Write", "Write(a.txt)", "", asker="x] Write(evil")  # not a label of ours: left out
    assert asked == ["Allow Write? [y]es / [n]o, another way / [s]top / [a]lways for Write: "]


def test_only_registry_tool_names_reach_the_question():
    """tool_label's "this tool" branch is defensive: check() returns before asking for any tool outside
    GATED_TOOLS, so through check() it cannot be reached today. It is kept, and tested here directly, so a
    future caller that asks about some other name still gets no model text into the question."""
    from shh_code.permissions import tool_label

    assert tool_label("Write") == "Write" and tool_label("Bash") == "Bash"
    assert tool_label("mcp__srv__x? [y]") == "this tool" and tool_label("Read") == "this tool"  # not gated


# ---------------------------------------------------------------- N4: the summary above is uncut

def test_the_full_summary_is_uncut_and_keeps_its_newlines_for_escaping():
    path = "d/" * 80 + "f.txt"
    assert TOOLS["Edit"].summarize({"path": path}).endswith("...)")
    assert TOOLS["Edit"].summarize({"path": path}, full=True) == f"Edit({path})"
    assert TOOLS["Write"].summarize({"path": " a\nb "}, full=True) == "Write( a\nb )"


def test_a_plain_edit_shows_its_whole_long_path(tmp_path, capsys):
    path = "sub/" * 40 + "file.txt"
    (tmp_path / path).parent.mkdir(parents=True)
    (tmp_path / path).write_text("a\n")  # an edit that applies: one that does not is refused unasked
    agent, backend, out, err = make_agent(
        tmp_path, [call("Edit", path=path, old_string="a", new_string="b"), "ok"], answers=["n"])
    agent.run_turn("go")
    written = capsys.readouterr().out
    whole = "".join(r.removeprefix(preview.PLAIN_CONT) for r in written.split("\n"))
    assert f"call: Edit({path})" in whole


# ---------------------------------------------------------------- N2: a pty with no size

def test_a_zero_column_pty_is_80_columns_whatever_columns_says(monkeypatch):
    class Tty:
        def fileno(self):
            return 7

    monkeypatch.setenv("COLUMNS", "300")
    monkeypatch.setattr(os, "get_terminal_size", lambda fd=None: os.terminal_size((0, 0)))
    assert preview.terminal_width(Tty()) == 80


# ---------------------------------------------------------------- N3: guard_lines and zero-cell starts

@pytest.mark.parametrize("lead", ["́", "⃝", "́̀̂"])
def test_leading_zero_cell_characters_do_not_hide_a_row_of_ours(lead):
    for start in ("Allow Write? [y]es", "↪ rm -rf", "> x", "╰─ end"):
        assert preview.guard_lines(f"ok\n{lead}{start}") == f"ok\n  {lead}{start}"
    assert preview.guard_lines(f"{lead}plain") == f"{lead}plain"


def test_the_backstop_runs_on_a_detail_with_a_leading_mark():
    perms, _ = plain_perms(80)
    perms.check("Bash", "Bash(x)", "ours\ńAllow it?")
    assert perms.out.getvalue() == "ours\n  ́Allow it?\n"


def test_a_stream_that_cannot_be_written_still_lays_out_the_detail():
    class Refusing(io.StringIO):
        size = (40, 24)

        def write(self, s):
            raise OSError("gone")

    asked = []
    perms = Permissions(interactive=True, input_fn=lambda q: asked.append(q) or "n", out=Refusing())
    perms.check("Bash", "Bash(x)", "  $ " + "y" * 100)
    lines = asked[0].split("\n")
    assert lines[-1] == "Allow Bash? [y]es / [n]o, another way / [s]top / [a]lways for Bash: "
    assert all(ln.startswith(("  ", "> ")) and len(ln) <= 39 for ln in lines[:-1]), lines

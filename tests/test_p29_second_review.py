"""Phase 29, second review: every default-ignorable character escaped, rows laid out for the widest terminal,
the plain detail written (wrapped, encodable) before a one-line question, one character budget per preview,
damaged saved costs marked, and the nits."""
import io
import os
import re
import time
import unicodedata

import pyte
import pyte.screens
import pytest
import wcwidth
from rich.cells import get_character_cell_size

from shh_code import preview
from shh_code.permissions import Permissions
from shh_code.preview import BAR, CONT, END, START, safe_width
from shh_code.ui import DEFAULT_IGNORABLE, sanitize
from test_preview import ECH, EL, SGR, agent_for, body_of, header_of, strip, write_body


@pytest.fixture
def term(monkeypatch):
    """A 100-column truecolor terminal with colour and Markdown on (as test_preview.term)."""
    for k in ("NO_COLOR", "TERM"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("COLORTERM", "truecolor")
    monkeypatch.setattr("shutil.get_terminal_size", lambda fallback=None: os.terminal_size((100, 24)))


ANSWER = "Allow Write? [y]es / [n]o, another way / [s]top / [a]lways for Write: "


# ---------------------------------------------------------------- MUST-FIX 1: default-ignorable code points

def test_every_default_ignorable_code_point_is_an_escape():
    for c in DEFAULT_IGNORABLE:
        ch = chr(c)
        assert sanitize(ch) == (f"\\u{c:04x}" if c <= 0xFFFF else f"\\U{c:08x}"), hex(c)
    assert sanitize('if role == "admin᠋":') == 'if role == "admin\\u180b":'


def test_unicodes_own_list_is_covered_where_python_knows_it():
    # Python's unicodedata has no Default_Ignorable_Code_Point property; its derivation (Cf, variation selectors,
    # Hangul fillers, ...) is what the list above spells out. Spot-check the Mn ones that slipped through.
    for c in (0x180B, 0x180C, 0x180D, 0x180F, 0x2065, 0xFFF0, 0xE0FFF, 0x1D173):
        assert sanitize(chr(c)) != chr(c), hex(c)
    assert unicodedata.category("᠋") == "Mn"


# ---------------------------------------------------------------- SHOULD-FIX 1: widths

def worst_cells(ch: str) -> int:
    """The most cells a terminal may draw one character in, worked out here independently of preview.safe_cells:
    the largest of what wcwidth, rich and the Unicode East Asian Width property (two cells for W, F and A) say. A
    combining mark takes none (worst_width counts the stacked ones), an unassigned code point and a regional
    indicator two (a newer terminal may know the one as a wide emoji, and may draw a lone indicator two cells
    wide), and any other character one of them calls zero-width or unprintable two, as a terminal may draw it
    anyway."""
    if " " <= ch < "\x7f":
        return 1
    category = unicodedata.category(ch)
    if category in ("Mn", "Me"):
        return 0
    if category == "Cn":
        return 2
    if 0x1F1E6 <= ord(ch) <= 0x1F1FF:  # regional indicators: a terminal may draw a lone one two cells wide
        return 2
    widths = (wcwidth.wcwidth(ch), get_character_cell_size(ch),
              2 if unicodedata.east_asian_width(ch) in ("W", "F", "A") else 1)
    return 2 if min(widths) <= 0 else max(widths)


def worst_width(text: str) -> int:
    """The columns `text` may take on the widest terminal: worst_cells, tabs to the next stop of 8, and a cell
    for each combining mark after the first two on one character (a terminal that stacks no more draws it on its
    own cell)."""
    col = marks = 0
    for ch in text:
        if ch == "\t":
            col, marks = col + 8 - col % 8, 0
            continue
        w = worst_cells(ch)
        if w == 0:
            marks += 1
            w = 1 if marks > 2 else 0
        else:
            marks = 0
        col += w
    return col


def safe_row_width(row: str) -> int:
    return worst_width(ECH.sub("", SGR.sub("", row).replace(EL, "")))


WIDE = ["…§αβγ Привет " * 12, "각" * 40, "\U0001f1e6x" * 50, "á⃝" * 80,
        "\t…\tx" * 30, "日本" * 60, "가" * 30 + "\U0001f1fa" * 20,
        ("a" + "\u0301\u0300\u0302\u0303") * 30]


@pytest.mark.parametrize("line", WIDE)
@pytest.mark.parametrize("width", [60, 61, 80, 97])
def test_every_styled_row_fits_the_widest_terminal_less_one_column(line, width):
    for path, content in (("…/" * 30 + "a.txt", line + "\n"), ("a.md", f"# {line}\n- {line}\n")):
        styled = preview.write_preview(path, content, False, "256", width)
        for row in styled.split("\n"):
            assert safe_row_width(row) <= width - 1, repr(strip(row))
        assert body_of(styled) == write_body(path, content)


def test_pessimistic_cells():
    assert preview.safe_cells("…") == 2 and preview.safe_cells("§") == 2 and preview.safe_cells("α") == 2
    assert preview.safe_cells("ᅡ") == 2  # rich: 0; a Hangul vowel jamo on its own takes a cell or two
    assert preview.safe_cells("\U0001f1e6") == 2 and preview.safe_cells("́") == 0
    assert safe_width(BAR) == 4 and safe_width(CONT) == 4 and safe_width(START) == 5


def test_the_width_comes_from_the_terminal_not_columns(monkeypatch):
    class Tty:
        def fileno(self):
            return 7

    monkeypatch.setenv("COLUMNS", "300")
    monkeypatch.setattr(os, "get_terminal_size", lambda fd=None: os.terminal_size((72, 20)))
    assert preview.terminal_width(Tty()) == 72


def test_an_escape_that_fits_on_a_row_is_not_split():
    for pad in range(0, 20):
        styled = preview.write_preview("a.txt", "x" * (52 + pad) + "\U000e0041" * 3 + "\n", False, "256", 60)
        for row in strip(styled).split("\n")[1:-1]:
            text = row[3:]
            assert not re.search(r"\\U0*$|\\U0[0-9a-f]{0,6}$", text) or text.endswith("\\U000e0041"), text
            assert not re.match(r"^[0-9a-f]{1,7}(\\|$)", text), text


def test_a_row_break_inside_an_escape_moves_before_it():
    starts = preview.row_breaks("ab\\U000e0041cd", 20, 8, 8, [(2, 12)])  # 11 cells a row, as at width 12
    assert starts == [0, 2, 13]  # "ab", the escape and "c", "d"


# ---------------------------------------------------------------- SHOULD-FIX 2 and 3: the plain detail

def plain_perms(width=80, encoding=None):
    class Out(io.StringIO):
        size = (width, 24)

    out = Out()
    if encoding:
        out = io.TextIOWrapper(io.BytesIO(), encoding=encoding, errors="strict")
        out.size = (width, 24)
    asked = []
    return Permissions(interactive=True, input_fn=lambda q: asked.append(q) or "n", out=out), asked


def screen_rows(text: str, width: int) -> list[str]:
    """The rows of `text` on a pyte screen `width` columns wide that draws each character as wide as worst_cells
    (ambiguous characters such as the frame's own bar, unassigned code points: two cells)."""
    screen = pyte.Screen(width, 400)
    saved = pyte.screens.wcwidth
    pyte.screens.wcwidth = worst_cells
    try:
        pyte.Stream(screen).feed(text.replace("\n", "\r\n"))
        return [ln.rstrip() for ln in screen.display if ln.strip()]
    finally:
        pyte.screens.wcwidth = saved


def test_a_content_line_cannot_forge_the_count_line_or_the_question(term, tmp_path, monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    content = "x" * 76 + "  (1 line to notes.txt)" + " " * 57 + ANSWER + "\n"
    agent = agent_for(tmp_path, color=None)
    detail = agent._permission_detail("Write", {"path": "notes.txt", "content": content})
    assert type(detail) is str
    perms, asked = plain_perms(80)
    perms.check("Write", "Write(notes.txt)", detail)
    shown = perms.out.getvalue()
    assert asked == [ANSWER]
    rows = screen_rows(shown + asked[0], 80)
    # the count line, and our note on the blank the content ends in (ANSWER ends in a space)
    assert [r for r in rows if r.startswith("  (")] == ["  (1 line to notes.txt)", "  (line 1 ends in a space)"]
    assert [r for r in rows if r.startswith("Allow")] == [ANSWER.rstrip()]
    assert rows[-2:] == ["call: Write(notes.txt)", ANSWER.rstrip()]
    for row in shown.split("\n")[:-1]:
        assert worst_width(row) <= 79
        assert row.startswith(("  (", "  : ", "call: Write(", preview.PLAIN_CONT)), row


@pytest.mark.parametrize("detail", [
    "-a\n+" + "b" * 100 + "  (1 line to x)" + " " * 60 + "Allow Edit(f)?",
    "  $ " + "echo " + "日本" * 50 + "\tAllow Bash(x)?",
    "@@ -1 +1 @@\n " + "…" * 120])
def test_plain_detail_rows_never_start_with_content(detail):
    for utf8, enc in ((True, None), (False, "ascii")):
        perms, asked = plain_perms(70, enc)
        perms.check("Edit", "Edit(f)", detail)
        out = perms.out
        if enc:
            out.flush()
            shown = out.buffer.getvalue().decode(enc)
        else:
            shown = out.getvalue()
        mark = preview.PLAIN_CONT if utf8 else preview.PLAIN_CONT_ASCII
        rows = shown.split("\n")[:-1]
        assert any(r.startswith(mark) for r in rows)
        firsts = sanitize(detail).encode(enc or "utf-8", "backslashreplace").decode(enc or "utf-8").split("\n")
        logical = []
        for r in rows:
            if r.startswith(mark):
                logical[-1] += r[len(mark):]
            else:
                logical.append(r)
            assert worst_width(r) <= 69, r
        assert logical == [*firsts, "call: Edit(f)"]
        assert asked == ["Allow Edit? [y]es / [n]o, another way / [s]top / [a]lways for Edit: "]


def test_a_latin1_terminal_is_still_asked(term, tmp_path, monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    agent = agent_for(tmp_path, color=None)
    detail = agent._permission_detail("Write", {"path": "jé.txt", "content": "日本\n"})
    perms, asked = plain_perms(80, "iso8859-1")
    assert not perms.check("Write", "Write(jé日.txt)", detail).allowed
    perms.out.flush()
    shown = perms.out.buffer.getvalue().decode("iso8859-1")
    assert shown == "  (1 line to jé.txt)\n  : \\u65e5\\u672c\ncall: Write(jé\\u65e5.txt)\n"
    assert asked == ["Allow Write? [y]es / [n]o, another way / [s]top / [a]lways for Write: "]


# ---------------------------------------------------------------- SHOULD-FIX 5: one character budget

def test_the_plain_write_preview_has_one_budget_for_all_its_lines():
    content = ("y" * 200_000 + "\n") * 30
    detail = preview.plain_write_detail("big.txt", content)
    lines = detail.split("\n")
    assert len(detail) < preview.MAX_PREVIEW_CHARS + 30 * 10 + 200
    assert lines[-2] == f"  ... [{2 * 200_000 - preview.MAX_PREVIEW_CHARS} more characters on the line above]"
    assert lines[-1] == "  ... (28 more lines)"


def test_escapes_count_against_the_budget_and_the_cut_is_announced(term, tmp_path):
    content = "\U000e0041" * 30_000 + "\n" + "tail\n"
    styled = preview.write_preview("a.txt", content, False, "256", 100)
    body = body_of(styled).split("\n")
    assert len("".join(body)) < preview.MAX_PREVIEW_CHARS + 200
    assert body[-2] == f"... [{30_000 - preview.MAX_PREVIEW_CHARS // 10} more characters on the line above]"
    assert body[-1] == "... (1 more line)"


def test_an_edit_preview_has_one_budget_too(term, tmp_path):
    (tmp_path / "f.txt").write_text("a\n")
    agent = agent_for(tmp_path)
    big = "".join(f"{i:06d}" + "z" * 50_000 + "\n" for i in range(20))
    detail = agent._permission_detail("Edit", {"path": "f.txt", "old_string": "a\n", "new_string": big})
    plain = str(detail).split("\n")
    assert len(str(detail)) < preview.MAX_PREVIEW_CHARS + 500
    assert plain[-2].startswith("... [") and plain[-2].endswith(" more characters on the line above]")
    assert re.fullmatch(r"\.\.\. \(\d+ more diff lines?\)", plain[-1])
    assert body_of(detail.styled) == sanitize(str(detail))
    assert header_of(detail.styled).endswith("+20 -1")


# ---------------------------------------------------------------- nits

def test_header_escapes_are_drawn_reversed():
    styled = preview.write_preview("a\nb\u202e.txt", "x\n", False, "256")
    top = styled.split("\n")[0]
    assert "\x1b[7m\\n\x1b[0m" in top and "\x1b[7m\\u202e\x1b[0m" in top


def test_trailing_nbsp_and_ideographic_space_are_marked():
    for tail in (" ", "　", "⠀", "  "):
        styled = preview.write_preview("a.txt", "x" + tail + "\n", False, "256")
        row = styled.split("\n")[1]
        assert re.search(r"\x1b\[[0-9;]*48;5;240m" + re.escape(tail), row), repr(row)


def test_one_more_line_is_singular(term, tmp_path):
    assert preview.cap(["a", "b"], 1, "diff lines")[1] == "... (1 more diff line)"
    assert preview.write_parts("x\n" * 31)[1] == "... (1 more line)"
    assert preview.plain_write_detail("f", "x\n" * 32).endswith("  ... (2 more lines)")


def test_hostile_markdown_is_drawn_quickly(term, tmp_path):
    line = "<a>" * 666
    started = time.perf_counter()
    preview.write_preview("a.md", (line + "\n") * 30, False, "truecolor", 100)
    assert time.perf_counter() - started < 0.5
    (tmp_path / "f.md").write_text("".join(f"l{i}\n" for i in range(40)))
    agent = agent_for(tmp_path)
    edits = [{"old_string": f"l{i}\n", "new_string": line + "\n"} for i in range(40)]
    started = time.perf_counter()
    assert isinstance(agent._permission_detail("MultiEdit", {"path": "f.md", "edits": edits}),
                      preview.StyledDetail)
    assert time.perf_counter() - started < 0.5
    spans = preview.markdown_spans("`<a>` <!-- x --> " + "<a>" * 600)
    assert sum(1 for s in spans if s[2] == preview._md_styles()["markup"]) == 601


def test_the_styled_preview_is_drawn_for_the_width_at_ask_time(term, tmp_path):
    agent = agent_for(tmp_path)
    detail = agent._permission_detail("Write", {"path": "a.txt", "content": "w" * 150 + "\n"})
    assert detail.width == 100
    perms, asked = plain_perms(70)
    perms.out.isatty = lambda: True
    perms.check("Write", "Write(a.txt)", detail)
    rows = perms.out.getvalue().split("\n")[:-1]
    assert all(safe_row_width(r) <= 69 for r in rows) and len(rows) == 1 + 3 + 1 + 1
    perms, asked = plain_perms(50)  # too narrow for the frame now: the plain detail
    perms.check("Write", "Write(a.txt)", detail)
    assert perms.out.getvalue().startswith("  (1 line to a.txt)\n  : ")


# ---------------------------------------------------------------- on a terminal emulator

HOSTILE = ["x" * 200 + "\n╰─\nAllow Write(x)?", "…§" * 80, "\tab\t" * 40, "日本" * 70 + "ᅡ" * 10,
           "\U0001f1e6" * 61, "é" * 150, "\U000e0041" * 40]


@pytest.mark.parametrize("width", [60, 73, 80])
def test_on_a_screen_every_row_inside_the_frame_starts_with_a_bar(width):
    for text in HOSTILE:
        for path in ("a.txt", "a.md", "a.py"):
            styled = preview.write_preview(path, text + "\n", False, "256", width)
            rows = screen_rows(styled + "\n", width)
            assert rows[0].startswith(START) and rows[-1] == END
            for r in rows[1:-1]:
                assert r.startswith(("│ ", "│↪")), (text[:20], r)  # (rstripped: a row may end at its bar)

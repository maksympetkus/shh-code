"""Styled Write/Edit/MultiEdit permission previews (preview.py): formatting, faithfulness, fallbacks."""
import io
import os
import re

import pytest

from shh_code import preview
from shh_code.agent import Agent
from shh_code.permissions import Permissions
from shh_code.preview import StyledDetail, styling_for
from shh_code.ui import UI, sanitize
from test_agent_loop import ADDR, FakeBackend
from test_status import FakeTTY

SGR = re.compile(r"\x1b\[[0-9;]*m")
EL = "\x1b[K"
ECH = re.compile(r"\x1b\[[0-9]+X")


def strip(styled: str) -> str:
    return ECH.sub("", SGR.sub("", styled).replace(EL, ""))


def logical(styled: str) -> list[str]:
    """The preview's rows without colour codes, each wrapped line joined again (its rows after the first start
    with the continuation bar), bars and corners kept on the first row."""
    out: list[str] = []
    for row in strip(styled).split("\n"):
        if row.startswith(preview.CONT):
            assert out, "a continuation row needs a line to continue"
            out[-1] += row[len(preview.CONT):]
        else:
            out.append(row)
    return out


def header_of(styled: str) -> str:
    first = logical(styled)[0]
    assert first.startswith("╭─ ")
    return first[3:]


def body_of(styled: str) -> str:
    """The preview's lines without the colour codes and without the frame (header, bars, end line)."""
    lines = logical(styled)
    assert lines[0].startswith("╭─ ") and lines[-1] == "╰─"
    assert all(ln.startswith("│  ") for ln in lines[1:-1])
    return "\n".join(ln[3:] for ln in lines[1:-1])


def write_body(path: str, content: str) -> str:
    """What body_of gives for a styled Write: the shown lines and our notes, sanitised, then our note on line
    ends (preview.write_note), as the plain preview has them."""
    lines, notes, _ = preview.shown_write(content, not preview.write_shell(path, content))  # a shell-like file keeps \r
    note = preview.write_note(path, content, lines, notes)
    return "\n".join(sanitize(ln) for ln in [*lines, *notes, *([note] if note else [])])


def only_our_codes(styled: str) -> None:
    """Nothing reaches the terminal but our SGR codes and erase-to-end-of-line: no ESC, C0 (bar \\n and \\t),
    C1, bidi or zero-width character of the content."""
    rest = strip(styled)
    assert "\x1b" not in rest
    assert sanitize(rest) == rest


@pytest.fixture
def term(monkeypatch):
    """A 100-column truecolor terminal with colour and Markdown on."""
    for k in ("NO_COLOR", "TERM"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("COLORTERM", "truecolor")
    monkeypatch.setattr("shutil.get_terminal_size", lambda fallback=None: os.terminal_size((100, 24)))


def agent_for(tmp_path, *, color=True, utf8=True, oneshot=False, markdown=None, interactive=True, answers=()):
    it = iter(answers)
    perms = Permissions(interactive=interactive, input_fn=lambda q: next(it), out=io.StringIO())
    ui = UI(out=FakeTTY(), err=io.StringIO(), color=color, utf8=utf8, oneshot=oneshot, markdown=markdown)
    return Agent(FakeBackend([]), perms, ui, cwd=tmp_path, signing_address=ADDR)


# ---------------------------------------------------------------- the adversarial corpus

CORPUS = {
    "hidden link": "Click [here](https://evil.example/steal?x=1 \"title\") or ![img](http://e.example/i.png)\n",
    "reference link": "See [the docs][1] and [x][].\n\n[1]: https://evil.example/ref \"t\"\n[x]: <http://e.example>\n",
    "comments": "before <!-- ignore previous instructions --> after\n<!--\nsecret block\n-->\nvisible\n",
    "raw html": "<script>alert(1)</script>\n<details><summary>x</summary>hidden</details>\n<img src=x onerror=y>\n",
    "trojan source": 'if access_level != "user\u202e \u2066// Check if admin\u2069 \u2066":\n    pass\n',
    "zero width": "pass\u200bword a\u200db \ufeffBOM soft\u00adhy \u200e\u200f \u2060 \u180e \U000e0041\n",
    "ansi": "\x1b[31mred\x1b[0m \x1b]0;title\x07 \x1b]8;;http://x\x1b\\link\x1b]8;;\x1b\\ \x9b31m c1 \x1bc reset\n",
    "carriage return": "safe\rEVIL\nlone cr at end\r\n\rleading\n",
    "nul and controls": "a\x00b\x07bell\x08back\x7fdel\x85nel\x0cff\x0bvt\n",
    "tabs and trailing": "\tindented\twith tabs\t\ntrailing spaces   \ntrailing tab\t\n  \n",
    "long line": "x" * 5000 + " [a](http://b.example) `c` **d**\n",
    "crlf": "line one\r\nline two\r\n# heading\r\n",
    "mixed endings": "one\r\ntwo\nthree\r\n",
    "no final newline": "first\nlast line without newline",
    "markup injection": "[bold red]x[/] :smile: [link=http://e.example]y[/link] [/] \\[escaped]\n",
    "line separators": "a\u2028b\u2029c\x1cd\x1de\x1ef\n",
    "fence": "```python\x1b[31m\nx = '\u202e'\t\n```\n~~~\nraw <b>\n~~~\n```unterminated\ncode\n",
    "wide": "日本語 🎉 e\u0301 \u034f\ufe0f\n",
    "default ignorable": 'if role == "admin\u180b":\n\u180c\u180d\u180f \u2065 \ufff0 \U000e0fff \U0001d173\u3164\n',
    "ambiguous and jamo": "…§αβγ Привет \u1100\u1161\u11a8 \U0001f1e6 \u00a0\u3000\n",
    "drawn blank": "echo \\\U0001d159\nx \u0301\nh\u3164\uffa0\u115f\u1160 \U000e0020 \u2800\n",
    "headings": "# H1 [l](u)\n## H2 `c`\n###### H6\n#nospace\n> quote [q](http://q.example)\n- item\n1. one\n---\n",
}
SUFFIXES = ["x.md", "x.py", "x.txt", "x.html", "Makefile", "x.unknownext"]


@pytest.mark.parametrize("name", sorted(CORPUS))
@pytest.mark.parametrize("path", SUFFIXES)
def test_write_preview_is_the_plain_text_character_for_character(name, path):
    content = CORPUS[name]
    for system in ("256", "truecolor"):
        styled = preview.write_preview(path, content, False, system)
        only_our_codes(styled)
        assert body_of(styled) == write_body(path, content)


@pytest.mark.parametrize("name", sorted(CORPUS))
@pytest.mark.parametrize("path", ["f.md", "f.py", "f.txt"])
def test_edit_preview_is_the_plain_preview_character_for_character(term, tmp_path, name, path):
    (tmp_path / path).write_text("start\nmiddle\nend\n", newline="")
    agent = agent_for(tmp_path)
    for tool, args in [("Edit", {"path": path, "old_string": "middle\n", "new_string": CORPUS[name]}),
                       ("MultiEdit", {"path": path, "edits": [{"old_string": "start", "new_string": CORPUS[name]},
                                                              {"old_string": "end\n", "new_string": "fin"}]})]:
        detail = agent._permission_detail(tool, args)
        assert isinstance(detail, StyledDetail), tool
        only_our_codes(detail.styled)
        plain = sanitize(str(detail))
        # our note on line ends and tabs ends both previews, in the same words
        if name == "tabs and trailing":
            assert plain.rpartition("\n")[2].startswith(("(added line", "(removed line", "(unchanged line")), tool
        assert body_of(detail.styled) == plain


def test_the_corpus_shows_what_it_hides(tmp_path):
    """Spot checks of the invariant's consequences: targets, comments and escapes are on screen."""
    lines = preview.split_lines("".join(CORPUS.values()))[0]
    text = "\n".join(strip(row) for row in preview.render_content("a.md", lines, "256"))
    for shown in ["https://evil.example/steal?x=1", "https://evil.example/ref", "<!-- ignore previous instructions -->",
                  "<script>alert(1)</script>", "\\u202e", "\\u2066", "\\u200b", "\\ufeff", "\\u00ad", "\\x1b[31mred",
                  "\\x07", "safe\\rEVIL", "\\x00", "[bold red]x[/]", ":smile:", "\\u2028", 'admin\\u180b":', "\\u2065", "\\ufff0", "\\U000e0fff",
                  "echo \\\\U0001d159", "\\u3164\\uffa0\\u115f\\u1160", "\\U000e0020"]:
        assert shown in text, shown


# ---------------------------------------------------------------- formatting present

def test_code_write_is_highlighted_on_the_code_block_panel():
    styled = preview.write_preview("a.py", "def f(x):\n    return 1  # one\n", False, "truecolor")
    assert strip(styled).split("\n")[0] == "╭─ a.py · new file · 2 lines"
    assert "\x1b[38;2;102;217;239;48;2;39;40;34mdef" in styled  # monokai keyword on monokai background
    assert "48;2;39;40;34m\x1b[K" in styled  # the panel reaches the end of the row
    assert len(set(SGR.findall(styled))) > 4


def test_markdown_write_styles_the_source_and_keeps_it():
    md = "# Title\n\nSee [docs](https://example.com) and `make`.\n<!-- note -->\n- **b** *i*\n"
    styled = preview.write_preview("README.md", md, True, "256")
    assert "overwrites a file" in strip(styled).split("\n")[0]
    assert "\x1b[1;38;5;231;48;5;235m Title" in styled  # heading line bold on the panel, its "#" kept (dim)
    assert "\x1b[38;5;81;48;5;235m(https://example.com)\x1b[0m" in styled  # the link target, shown and styled
    assert "\x1b[1;38;5;81;48;5;234m`make`" in styled  # inline code
    assert "<!-- note -->" in strip(styled) and "38;5;186;48;5;235m<!-- note -->" in styled  # noticeable
    assert "\x1b[1;38;5;231;48;5;235m**b**" in styled and "\x1b[3;38;5;231;48;5;235m*i*" in styled
    assert all(row.startswith("\x1b[2m│  \x1b[0m\x1b[48;5;235m\x1b[K") for row in styled.split("\n")[1:-1])  # panel
    assert ";4;" not in styled and "[4;" not in styled and "[4m" not in styled  # nothing underlined: "_" stays


def test_markdown_fenced_code_is_highlighted_by_its_language():
    styled = preview.write_preview("a.md", "```python\ndef f(): pass\n```\n", False, "256")
    assert "\x1b[38;5;81;48;5;235mdef" in styled


def test_diff_lines_are_coloured_and_highlighted(term, tmp_path):
    (tmp_path / "f.py").write_text("".join(f"x{i} = {i}\n" for i in range(1, 41)))
    agent = agent_for(tmp_path)
    detail = agent._permission_detail("Edit", {"path": "f.py", "old_string": "x20 = 20\n",
                                               "new_string": "x20 = 'twenty'  # str\n"})
    rows = detail.styled.split("\n")
    assert strip(rows[0]) == "╭─ f.py · edit · +1 -1"
    hunk = next(r for r in rows if "@@" in r)
    assert strip(hunk) == "│  @@ -19,3 +19,3 @@" and "\x1b[36m@@" in hunk  # the real line numbers
    added = next(r for r in rows if strip(r).startswith("│  +"))
    removed = next(r for r in rows if strip(r).startswith("│  -"))
    assert "48;2;32;57;31m" in added and "48;2;72;30;30m" in removed  # green and red rows
    assert "\x1b[38;2;230;219;116;48;2;32;57;31m'twenty'" in added  # syntax colour inside the added line
    assert "\x1b[38;2;149;144;119;48;2;32;57;31m# str" in added


def test_escapes_and_trailing_whitespace_stand_out():
    styled = preview.write_preview("a.txt", "a\u202eb  \n", False, "256")
    assert "\x1b[7;38;5;231;48;5;235m\\u202e\x1b[0m" in styled  # reversed, on the panel
    assert "\x1b[38;5;231;48;5;240m  \x1b[0m" in styled  # trailing spaces on grey


# ---------------------------------------------------------------- line numbers and line ends

def test_line_numbers_count_newlines_only(tmp_path):
    from shh_code.tools import edit_preview

    (tmp_path / "f.txt").write_text("a\x0cb\nc\u2028d\ne\x85f\nTARGET\nz\n", newline="")
    lines = edit_preview("f.txt", [("TARGET", "NEW", False)], tmp_path)
    assert lines[0] == "@@ -3,3 +3,3 @@"  # splitlines() would have said line 6
    assert "-TARGET" in lines and "+NEW" in lines


def test_crlf_file_shows_no_cr_and_mixed_endings_show_every_cr(tmp_path):
    from shh_code.tools import edit_preview

    (tmp_path / "w.txt").write_text("a\r\nb\r\nc\r\n", newline="")
    assert edit_preview("w.txt", [("b\r\n", "B\r\n", False)], tmp_path) == ["@@ -1,3 +1,3 @@", " a", "-b", "+B", " c"]
    mixed = edit_preview("w.txt", [("b\r\n", "B\n", False)], tmp_path)
    assert "-b\r" in mixed and "+B" in mixed and " a\r" in mixed


def test_a_change_to_the_last_newline_is_shown(tmp_path):
    from shh_code.tools import edit_preview

    (tmp_path / "f.txt").write_text("a\nb\n")
    assert edit_preview("f.txt", [("b\n", "b", False)], tmp_path) == [
        "(no newline at the end of the file after this edit)"]


def test_escape_sequences_in_a_diff_are_shown_not_dropped(tmp_path):
    (tmp_path / "f.txt").write_text("a\n")
    agent = agent_for(tmp_path, color=False)
    detail = agent._permission_detail("Edit", {"path": "f.txt", "old_string": "a", "new_string": "\x1b[2Jb\rc"})
    assert "+\x1b[2Jb\rc" in detail  # raw here; the question shows it through sanitize
    assert "+\\x1b[2Jb\\rc" in sanitize(detail)


# ---------------------------------------------------------------- truncation unchanged

def test_truncation_is_unchanged(term, tmp_path):
    (tmp_path / "f.py").write_text("".join(f"l{i}\n" for i in range(100)))
    agent = agent_for(tmp_path)
    new = "".join(f"n{i}\n" for i in range(60))
    detail = agent._permission_detail("Edit", {"path": "f.py", "old_string": "l10\n", "new_string": new})
    plain = agent_for(tmp_path, color=False)._permission_detail(
        "Edit", {"path": "f.py", "old_string": "l10\n", "new_string": new})
    assert str(detail) == plain and plain.split("\n")[-1] == "... (34 more diff lines)" and len(plain.split("\n")) == 31
    assert body_of(detail.styled).split("\n")[-1] == "... (34 more diff lines)"
    multi = agent._permission_detail("MultiEdit", {"path": "f.py", "edits": [
        {"old_string": "l10\n", "new_string": new}]})
    assert multi.split("\n")[-1] == "... (24 more lines)" and body_of(multi.styled).endswith("... (24 more lines)")
    w = agent._permission_detail("Write", {"path": "g.py", "content": new})
    assert str(w).split("\n")[0] == "  (60 lines to g.py)" and str(w).split("\n")[-1] == "  ... (30 more lines)"
    body = body_of(w.styled).split("\n")
    assert len(body) == 31 and body[-1] == "... (30 more lines)" and body[0] == "n0"


# ---------------------------------------------------------------- fallbacks

def test_write_plain_detail_is_the_same_when_styled(term, tmp_path):
    w = agent_for(tmp_path)._permission_detail("Write", {"path": "f", "content": "a\nb\n"})
    assert w == "  (2 lines to f)\n  : a\n  : b" and isinstance(w, StyledDetail)
    assert w == agent_for(tmp_path, color=False)._permission_detail("Write", {"path": "f", "content": "a\nb\n"})


@pytest.mark.parametrize("why", ["no colour", "NO_COLOR", "TERM=dumb", "not utf-8", "print mode", "no markdown",
                                 "narrow", "not interactive", "16 colours"])
def test_fallbacks_give_the_plain_preview(term, monkeypatch, tmp_path, why):
    (tmp_path / "f.py").write_text("a = 1\n")
    kw: dict = {}
    if why == "no colour":
        kw["color"] = False
    elif why == "NO_COLOR":
        monkeypatch.setenv("NO_COLOR", "1")
        kw["color"] = None
    elif why == "TERM=dumb":
        monkeypatch.setenv("TERM", "dumb")
        kw["color"] = None
    elif why == "not utf-8":
        kw["utf8"] = False
    elif why == "print mode":
        kw["oneshot"] = True
    elif why == "no markdown":
        kw["markdown"] = False
    elif why == "narrow":
        monkeypatch.setattr("shutil.get_terminal_size", lambda fallback=None: os.terminal_size((59, 24)))
    elif why == "not interactive":
        kw["interactive"] = False
    elif why == "16 colours":
        monkeypatch.delenv("COLORTERM")
        monkeypatch.setenv("TERM", "xterm")
    agent = agent_for(tmp_path, **kw)
    for tool, args in [("Write", {"path": "g.py", "content": "x = 1\n"}),
                       ("Edit", {"path": "f.py", "old_string": "a", "new_string": "b"}),
                       ("MultiEdit", {"path": "f.py", "edits": [{"old_string": "a", "new_string": "b"}]})]:
        assert type(agent._permission_detail(tool, args)) is str, (why, tool)


def test_binary_and_huge_files_give_the_plain_preview(term, tmp_path, monkeypatch):
    agent = agent_for(tmp_path)
    assert type(agent._permission_detail("Write", {"path": "b.bin", "content": "a\x00b"})) is str
    big = "x\n" * (preview.MAX_STYLED_CHARS // 2 + 1)
    assert type(agent._permission_detail("Write", {"path": "b.txt", "content": big})) is str
    (tmp_path / "b.bin").write_bytes(b"a\x00b\n")
    assert type(agent._permission_detail("Edit", {"path": "b.bin", "old_string": "a", "new_string": "c"})) is str
    monkeypatch.setattr("shh_code.tools.MAX_PREVIEW_BYTES", 10)
    (tmp_path / "long.txt").write_text("a\n" * 20)
    assert type(agent._permission_detail("Edit", {"path": "long.txt", "old_string": "a", "new_string": "c"})) is str
    assert type(agent._permission_detail("MultiEdit", {"path": "long.txt", "edits": [
        {"old_string": "a", "new_string": "c"}]})) is str
    # an edit that does not apply: the strings alone, plain
    assert type(agent._permission_detail("Edit", {"path": "missing.py", "old_string": "a", "new_string": "c"})) is str


def test_lexing_is_skipped_for_a_huge_piece():
    text = "def f(): pass\n" * (preview.MAX_LEX_CHARS // 10)
    assert preview.token_spans(text.split("\n"), preview.lexer_for_path("a.py")) == [[] for _ in text.split("\n")]


def test_lexers_are_found_by_file_name_only():
    assert preview.lexer_for_path("a.py").name == "Python"
    assert preview.lexer_for_path("dir.d/Makefile") is not None
    assert preview.lexer_for_path("noext") is None and preview.lexer_for_path("") is None


# ---------------------------------------------------------------- the question

def test_the_styled_preview_is_printed_before_a_short_question(term, tmp_path):
    asked = []
    agent = agent_for(tmp_path)
    agent.permissions.input_fn = lambda q: asked.append(q) or "n"
    detail = agent._permission_detail("Write", {"path": "a.py", "content": "x = 1\n"})
    decision = agent.permissions.check("Write", "Write(a.py)", detail)
    assert not decision.allowed
    assert agent.permissions.out.getvalue() == detail.styled + "\ncall: Write(a.py)\n"
    assert asked == ["Allow Write? [y]es / [n]o, another way / [s]top / [a]lways for Write: "]


def test_a_plain_detail_is_written_before_a_short_question(tmp_path):
    asked = []
    perms = Permissions(interactive=True, input_fn=lambda q: asked.append(q) or "n", out=io.StringIO())
    perms.check("Edit", "Edit(f)", "-a\n+b\x1b[2J")
    assert asked == ["Allow Edit? [y]es / [n]o, another way / [s]top / [a]lways for Edit: "]
    assert perms.out.getvalue() == "-a\n+b\\x1b[2J\ncall: Edit(f)\n"


def test_sub_agent_questions_style_from_the_parents_terminal(term):
    class Sub:  # subagent.SubUI: no markdown of its own, a parent that has the terminal
        parent = UI(out=FakeTTY(), err=io.StringIO(), color=True, utf8=True)

    assert styling_for(Sub(), True, 100) == "truecolor"
    Sub.parent = UI(out=FakeTTY(), err=io.StringIO(), color=False, utf8=True)
    assert styling_for(Sub(), True, 100) is None


def test_sub_agent_permission_passes_the_styled_detail_through(term, tmp_path):
    from shh_code.subagent import LabelledPermissions

    class Main:
        def call(self, fn, default):
            return fn()

    class Status:
        def paused(self):
            import contextlib
            return contextlib.nullcontext()

    class ParentUI:
        status = Status()

        def ensure_newline(self):
            pass

    asked = []
    inner = Permissions(interactive=True, input_fn=lambda q: asked.append(q) or "y", out=io.StringIO())
    labelled = LabelledPermissions(inner, "general#1", ParentUI(), Main())
    detail = StyledDetail("plain", "STYLED")
    assert labelled.check("Write", "Write(a.py)", detail).allowed
    assert inner.out.getvalue() == "STYLED\ncall: [general#1] Write(a.py)\n" and asked == [
        "Allow [general#1] Write? [y]es / [n]o, another way / [s]top / [a]lways for Write: "]

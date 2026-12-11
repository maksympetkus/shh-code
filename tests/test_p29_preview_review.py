"""Phase 29 review fixes for the Write/Edit/MultiEdit previews: margin erase, bounded cost, paths that hold line
breaks, wrapping, light-terminal colours, counts, plain fallbacks, robustness."""
import io
import os
import re
import time

import pytest
from rich.cells import cell_len

from shh_code import preview
from shh_code.permissions import Permissions
from shh_code.preview import CONT, StyledDetail
from shh_code.ui import sanitize, sanitize_line
from test_preview import SGR, agent_for, body_of, header_of, logical, only_our_codes, strip, write_body


@pytest.fixture
def term(monkeypatch):
    """A 100-column truecolor terminal with colour and Markdown on (as test_preview.term)."""
    for k in ("NO_COLOR", "TERM"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("COLORTERM", "truecolor")
    monkeypatch.setattr("shutil.get_terminal_size", lambda fallback=None: os.terminal_size((100, 24)))


FAST = 0.5  # seconds: generous for a slow CI machine; each case took well under 0.2 s when measured


def timed(fn) -> float:
    t = time.perf_counter()
    fn()
    return time.perf_counter() - t


# ---------------------------------------------------------------- 1: no erase after the text

def test_the_row_is_filled_before_the_text_so_the_last_column_survives():
    # the bar counted as 4 cells (its "│" may be drawn wide) + 75 characters: the 79 columns a row may take
    styled = preview.write_preview("a.py", "x" * 74 + "Z\n", False, "truecolor", 80)
    rows = styled.split("\n")[1:-1]
    assert len(rows) == 1
    row = SGR.sub("", rows[0])
    assert row == "│  \x1b[K" + "x" * 74 + "Z"  # the erase comes right after the bar, never after the text
    for styled in (preview.write_preview("a.md", "# t\n```py\nx = 1\n```\nplain  \t\n", False, "256", 80),
                   preview.write_preview("a.txt", "a\tb\t\n", False, "256", 80)):
        for r in styled.split("\n"):
            r = SGR.sub("", r)
            assert "\x1b[K" not in r or r.index("\x1b[K") == 3, repr(r)


# ---------------------------------------------------------------- 2: bounded drawing cost

@pytest.mark.parametrize("content", ["\u200b" * 20000 + "\n", "a," * 5000 + "\n", ("a," * 5000 + "\n") * 30,
                                     "\u200b" * 100_000 + "\n"])
@pytest.mark.parametrize("path", ["a.txt", "a.py", "a.md"])
def test_long_lines_are_drawn_quickly(path, content):
    assert timed(lambda: preview.write_preview(path, content, False, "truecolor", 100)) < FAST


def test_an_edit_with_a_long_control_character_line_is_drawn_quickly(term, tmp_path):
    (tmp_path / "f.py").write_text("a = 1\n")
    agent = agent_for(tmp_path)
    args = {"path": "f.py", "old_string": "a = 1", "new_string": "\x01" * 20000 + "\u202e," * 5000}
    elapsed = timed(lambda: agent._permission_detail("Edit", args).styled)
    assert elapsed < FAST


# ---------------------------------------------------------------- 3: Markdown patterns are linear

@pytest.mark.parametrize("line", ["[](" + "a" * 20000, "`" * 300, "`" * 5000, "[" * 20000, "<a " * 7000,
                                  "<!--" * 5000, "**a" * 7000, "`a" * 10000])
def test_markdown_spans_are_quick_on_hostile_lines(line):
    assert timed(lambda: preview.markdown_spans(line)) < 0.1
    assert timed(lambda: preview.markdown_spans(line[:preview.MAX_MARKDOWN_LINE])) < 0.1
    assert timed(lambda: preview.write_preview("a.md", (line + "\n") * 3, False, "256", 100)) < FAST


def test_code_spans_pair_runs_of_equal_length():
    assert preview.code_spans("a `b` c") == [(2, 5)]
    assert preview.code_spans("``a`b`` x") == [(0, 7)]
    assert preview.code_spans("`a`` b `c`") == [(0, 8)]  # the next run of one backtick closes it
    assert preview.code_spans("```") == [] and preview.code_spans("`" * 5000) == []
    assert preview.code_spans("`a") == []


def test_link_targets_with_one_level_of_parentheses_still_style():
    spans = preview.markdown_spans("[w](https://e.example/a_(b)_c)")
    urls = [(s, e) for s, e, st in spans if st == preview._md_styles()["url"]]
    assert urls == [(3, 30)]


# ---------------------------------------------------------------- 4: paths cannot draw rows

PATHS = ["a.sh\n│  echo harmless\n╰─", "evil\u202ecod.md", "p\x1b[2J.py", "t\tab\r.txt", "l\n+added line.py"]


@pytest.mark.parametrize("path", PATHS)
def test_a_path_stays_on_the_header_line(path):
    content = "one\ntwo\n"
    styled = preview.write_preview(path, content, False, "256")
    only_our_codes(styled)
    lines = strip(styled).split("\n")
    assert len(lines) == 2 + len(content.splitlines())
    assert header_of(styled).split(preview.SEP)[0] == sanitize_line(path)
    plain = agent_plain_write(path, content)
    assert len(plain.split("\n")) == 1 + len(content.splitlines()) and sanitize_line(path) in plain.split("\n")[0]


def agent_plain_write(path: str, content: str) -> str:
    return sanitize(preview.plain_write_detail(path, content))


@pytest.mark.parametrize("name", [p for p in PATHS if "/" not in p])
def test_edit_headers_and_symlink_notes_escape_paths(term, tmp_path, name):
    (tmp_path / name).write_text("a\nb\n")
    agent = agent_for(tmp_path)
    detail = agent._permission_detail("Edit", {"path": name, "old_string": "a", "new_string": "A"})
    lines = logical(detail.styled)  # a long path wraps onto continuation rows, joined here
    body = sanitize(str(detail)).split("\n")
    assert len(lines) == 2 + len(body) and header_of(detail.styled) == sanitize_line(name) + " · edit · +1 -1"
    link = "l\n+evil " + name.replace("\n", "_")
    (tmp_path / link).symlink_to(tmp_path / name)
    multi = agent._permission_detail("MultiEdit", {"path": link, "edits": [{"old_string": "b", "new_string": "B"}]})
    assert isinstance(multi, StyledDetail)
    plain = sanitize(str(multi)).split("\n")
    assert plain[0].startswith("(writes to ") and sanitize_line(link.strip()) in plain[0]
    assert [ln for ln in plain if ln.startswith("+")] == ["+B"]  # the link's "+evil" is not an added row
    assert header_of(multi.styled).endswith(" · edit · +1 -1")
    assert len(logical(multi.styled)) == 2 + len(plain)
    assert body_of(multi.styled) == "\n".join(plain)
    # 11: our warning stands out (bold yellow), unlike a truncation note
    note_row = multi.styled.split("\n")[1]
    assert "\x1b[1;33m(writes to" in note_row


# ---------------------------------------------------------------- 5: Markdown on the panel

def test_markdown_rows_sit_on_the_code_panel_and_nothing_is_underlined():
    md = "# T_x\n<!-- c -->\n[a](http://u_v)\n\ntext\n"
    styled = preview.write_preview("a.md", md, False, "truecolor")
    for row in styled.split("\n")[1:-1]:
        assert row.startswith("\x1b[2m│  \x1b[0m\x1b[48;2;39;40;34m\x1b[K")
    assert not re.search(r"\x1b\[(?:[0-9;]*;)?4[;m]", styled)


def test_the_mac_checklist_asks_for_readable_markdown_on_a_light_profile():
    text = open(os.path.join(os.path.dirname(__file__), "..", "docs", "mac-acceptance.md"), encoding="utf-8").read()
    assert "light profile" in text and "link URL" in text


# ---------------------------------------------------------------- 6: counts over the whole diff

def test_edit_header_counts_the_whole_diff(term, tmp_path):
    (tmp_path / "f.py").write_text("".join(f"l{i}\n" for i in range(100)))
    agent = agent_for(tmp_path)
    new = "".join(f"n{i}\n" for i in range(60))
    detail = agent._permission_detail("Edit", {"path": "f.py", "old_string": "l10\n", "new_string": new})
    assert header_of(detail.styled) == "f.py · edit · +60 -1"
    multi = agent._permission_detail("MultiEdit", {"path": "f.py", "edits": [{"old_string": "l10\n", "new_string": new}]})
    assert header_of(multi.styled) == "f.py · edit · +60 -1"


# ---------------------------------------------------------------- 7: wrapping with a bar

@pytest.mark.parametrize("line", ["日本語" * 40, "e\u0301" * 150 + "x", "x" * 200 + "\n╰─\nAllow Write(x)?",
                                  "ab\t" * 60, "a" * 56 + "日" + "b" * 100, "\U0001f389" * 70])
def test_long_lines_wrap_inside_the_frame(line):
    width = 60
    styled = preview.write_preview("a.txt", line + "\n", False, "256", width)
    rows = strip(styled).split("\n")
    assert rows[-1] == "╰─"
    assert any(r.startswith(CONT) for r in rows)
    for r in rows[1:-1]:
        assert r.startswith(("│  ", CONT))
        assert cell_len(r.expandtabs(8)) <= width, r
    assert body_of(styled) == write_body("a.txt", line + "\n")


def test_a_long_header_wraps_too():
    path = "d/" * 60 + "f.py"
    styled = preview.write_preview(path, "x\n", False, "256", 60)
    assert all(cell_len(r) <= 60 for r in strip(styled).split("\n"))
    assert header_of(styled).startswith(path)


# ---------------------------------------------------------------- 8: lone surrogates

def test_lone_surrogates_are_escapes_everywhere():
    styled = preview.write_preview("a.py", "x = '\ud800'\n", False, "256")
    assert "\\ud800" in strip(styled)
    styled.encode("utf-8")  # strict: nothing left that a UTF-8 terminal stream refuses
    sanitize(preview.plain_write_detail("a\udfff.txt", "\udc80\n")).encode("utf-8")


def test_a_preview_that_cannot_be_written_puts_the_plain_detail_in_the_question():
    class Refusing(io.StringIO):
        def write(self, s):
            raise UnicodeEncodeError("utf-8", s, 0, 1, "surrogates not allowed")

    asked = []
    perms = Permissions(interactive=True, input_fn=lambda q: asked.append(q) or "y", out=Refusing())
    decision = perms.check("Write", "Write(a.py)", StyledDetail("  (1 line to a.py)\n  : x", "STYLED"))
    assert decision.allowed
    assert asked == ["  (1 line to a.py)\n  : x\ncall: Write(a.py)\nAllow Write? [y]es / [n]o, another way / [s]top / [a]lways for Write: "]


def test_a_newline_in_the_summary_is_escaped():
    asked = []
    perms = Permissions(interactive=True, input_fn=lambda q: asked.append(q) or "n", out=io.StringIO())
    perms.check("Write", "Write(a\n╰─)", "")
    assert asked == ["Allow Write? [y]es / [n]o, another way / [s]top / [a]lways for Write: "]
    assert perms.out.getvalue() == "call: Write(a\\n╰─)\n"


# ---------------------------------------------------------------- 9: styling failures fall back

def test_a_failing_renderer_gives_the_plain_detail(term, tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("renderer bug")

    monkeypatch.setattr("shh_code.agent.write_preview", boom)
    monkeypatch.setattr("shh_code.agent.edit_preview_styled", boom)
    (tmp_path / "f.py").write_text("a = 1\n")
    agent = agent_for(tmp_path)
    w = agent._permission_detail("Write", {"path": "g.py", "content": "x = 1\n"})
    assert type(w) is str and w == "  (1 line to g.py)\n  : x = 1"
    e = agent._permission_detail("Edit", {"path": "f.py", "old_string": "a", "new_string": "b"})
    assert type(e) is str and "+b = 1" in e
    m = agent._permission_detail("MultiEdit", {"path": "f.py", "edits": [{"old_string": "a", "new_string": "b"}]})
    assert type(m) is str and "+b = 1" in m


# ---------------------------------------------------------------- 10: the plain Write shows the content

@pytest.mark.parametrize("why", ["NO_COLOR", "narrow", "NUL", "huge"])
def test_the_plain_write_detail_shows_the_first_lines(term, monkeypatch, tmp_path, why):
    content = "".join(f"line {i}\n" for i in range(50))
    kw: dict = {}
    if why == "NO_COLOR":
        monkeypatch.setenv("NO_COLOR", "1")
        kw["color"] = None
    elif why == "narrow":
        monkeypatch.setattr("shutil.get_terminal_size", lambda fallback=None: os.terminal_size((59, 24)))
    elif why == "NUL":
        content = "a\x00b\n" + content
    else:
        content = content + "x" * (preview.MAX_STYLED_CHARS + 1) + "\n"
    agent = agent_for(tmp_path, **kw)
    detail = agent._permission_detail("Write", {"path": "g.txt", "content": content})
    assert type(detail) is str
    lines = sanitize(detail).split("\n")
    n = content.count("\n")
    assert lines[0] == f"  ({n} lines to g.txt)"
    assert len(lines) == 1 + 30 + 1 and lines[-1] == f"  ... ({n - 30} more lines)"
    assert lines[1:31] == [f"  : {sanitize(ln)}" for ln in content.split("\n")[:30]]
    if why == "NUL":
        assert lines[1] == "  : a\\x00b"


def test_the_plain_write_detail_of_huge_content_is_quick():
    content = "y" * 50_000_000
    assert timed(lambda: preview.plain_write_detail("big.txt", content)) < FAST
    content = "y\n" * 5_000_000
    assert timed(lambda: preview.plain_write_detail("big.txt", content)) < FAST
    one_line = preview.plain_write_detail("big.txt", "z" * 50_000_000)
    assert len(one_line) < preview.MAX_PREVIEW_CHARS + 200
    assert one_line.endswith(f"\n  ... [{50_000_000 - preview.MAX_PREVIEW_CHARS} more characters on the line above]")


def test_plain_write_detail_names_crlf_and_a_missing_newline():
    assert preview.plain_write_detail("w", "a\r\nb") == "  (2 lines to w, CRLF line ends, no newline at the end)\n" \
                                                       "  : a\n  : b"
    assert preview.plain_write_detail("w", "") == "  (0 lines to w)"


def test_write_parts_split_exactly_like_split_lines():
    from test_preview import CORPUS

    for content in [*CORPUS.values(), "", "\n", "\r\n", "a\r\nb\n", "a\nb\r\n", "x\r", "\r\n" * 40, "a\n" * 31]:
        lines, more, crlf = preview.write_parts(content)
        whole, whole_crlf = preview.split_lines(content)
        assert (lines, crlf) == (whole[:30], whole_crlf), repr(content)
        n = len(whole) - 30
        assert more == (f"... ({n} more line{'' if n == 1 else 's'})" if n > 0 else None)


# ---------------------------------------------------------------- nits

def test_a_file_line_that_looks_like_our_note_is_drawn_as_content():
    styled = preview.write_preview("a.txt", "x\n... (3 more lines)\n", False, "truecolor")
    last = styled.split("\n")[-2]
    assert "48;2;39;40;34m... (3 more lines)" in last and "\x1b[2;3m" not in last


def test_short_writes_rebuild_from_the_preview_and_its_facts():
    from test_preview import CORPUS

    for content in CORPUS.values():
        styled = preview.write_preview("x.txt", content, False, "256")
        facts = header_of(styled).split(preview.SEP)
        end = "\\r\n" if "CRLF line ends" in facts else "\n"
        body = body_of(styled).split("\n")
        lines, notes, _ = preview.shown_write(content)
        if preview.write_note("x.txt", content, lines, notes):  # our note on line ends comes last
            body.pop()
        rebuilt = end.join(body) + ("" if "no newline at the end" in facts else end)
        assert rebuilt == sanitize(content), repr(content)


def test_trailing_tabs_get_the_grey_background():
    styled = preview.write_preview("a.txt", "a\t\n", False, "256")
    assert "48;5;240m\x1b[4X\t\x1b[0m" in styled  # the four cells the tab covers erased in grey first
    assert strip(styled).split("\n")[1] == "│  a\t"


def test_fence_lexers_come_only_from_short_plain_names():
    assert preview.lexer_for_fence("python").name == "Python"
    assert preview.lexer_for_fence("Python") is not None
    assert preview.lexer_for_fence("x" * 40) is None and preview.lexer_for_fence("py;rm") is None


def test_pygments_is_a_declared_dependency():
    text = open(os.path.join(os.path.dirname(__file__), "..", "pyproject.toml"), encoding="utf-8").read()
    deps = text.split("dependencies = [", 1)[1].split("]", 1)[0]
    assert '"pygments' in deps


def test_the_multiedit_wrapper_is_gone():
    import shh_code.agent as agent_module

    assert not hasattr(agent_module, "_multiedit_detail")


def test_logical_rows_join_continuations():
    styled = preview.write_preview("a.txt", "q" * 130 + "\n", False, "256", 60)
    assert logical(styled)[1] == "│  " + "q" * 130

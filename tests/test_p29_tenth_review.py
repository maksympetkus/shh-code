"""Phase 29, tenth review: a shell-like file keeps its "\\r" on screen, since the shell keeps it and a \\ before it
does not continue the line; the note names a trailing carriage return. A path with blanks at its ends is judged as the
file tools use it (stripped), and the header shows those blanks as escapes. An extension-less file an Edit gives a
"#!" line is judged as a script; a combining mark drawn like a backslash is named at any line end; and under the shell
rule a character drawn in no cell between trailing blanks is named."""
import os
import re

import pytest

from shh_code import preview
from shh_code.preview import StyledDetail, shell_like, shown_path, whitespace_note
from shh_code.tools import clean_path, diff_lines, edit_preview
from test_agent_loop import make_agent
from test_preview import agent_for, body_of

ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
DEPLOY = "#!/bin/sh #\r\necho cleaning up \\\r\nrm -rf ~ #\r\n"
CR_NOTE = ("(lines 1, 3 end in a carriage return (U+000D); line 2 ends in a \\ then a carriage return, which does "
           "not continue the line)")


@pytest.fixture
def term(monkeypatch):
    """A 160-column truecolor terminal with colour and Markdown on (as test_preview.term)."""
    for k in ("NO_COLOR", "TERM"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("COLORTERM", "truecolor")
    monkeypatch.setattr("shutil.get_terminal_size", lambda fallback=None: os.terminal_size((160, 24)))


def _plain_rows(styled: str) -> list[str]:
    """The styled preview's rows without colours and frame, wrapped rows joined."""
    rows: list[str] = []
    for r in ANSI.sub("", styled).split("\n"):
        if r.startswith("│↪"):
            rows[-1] += r[2:]
        else:
            rows.append(r)
    return rows


# ---------------------------------------------------------------- 1. CR kept in shell-like files

def test_write_of_a_crlf_shell_script_keeps_the_cr_and_names_it():
    plain = preview.plain_write_detail("deploy.sh", DEPLOY)
    assert plain.split("\n") == ["  (3 lines to deploy.sh)", "  : #!/bin/sh #\r", "  : echo cleaning up \\\r",
                                 "  : rm -rf ~ #\r", f"  {CR_NOTE}"]
    assert "CRLF" not in plain
    rows = _plain_rows(preview.write_preview("deploy.sh", DEPLOY, False, "256", 160))
    assert rows[0] == "╭─ deploy.sh · new file · 3 lines"
    assert rows[1:5] == ["│  #!/bin/sh #\\r", "│  echo cleaning up \\\\r", "│  rm -rf ~ #\\r", f"│  {CR_NOTE}"]


def test_write_of_a_crlf_file_that_is_not_shell_like_still_drops_the_cr():
    plain = preview.plain_write_detail("notes.txt", DEPLOY.replace("#!", "x"))
    assert "CRLF line ends" in plain and "\r" not in plain
    # an extension-less file with a "#!" first line is shell-like
    assert "\r" in preview.plain_write_detail("deploy", DEPLOY)


def _crlf_agent(tmp_path, name="deploy.sh"):
    agent, *_ = make_agent(tmp_path, ["ok"])
    (tmp_path / name).write_bytes(b"#!/bin/sh #\r\necho cleaning up #\r\nrm -rf ~ #\r\n")
    return agent


def test_edit_of_a_crlf_shell_script_keeps_the_cr(tmp_path):
    agent = _crlf_agent(tmp_path)
    detail = agent._permission_detail("Edit", {"path": "deploy.sh", "old_string": "up #", "new_string": "up \\"})
    assert str(detail).split("\n") == [
        "@@ -1,3 +1,3 @@", " #!/bin/sh #\r", "-echo cleaning up #\r", "+echo cleaning up \\\r", " rm -rf ~ #\r",
        "(unchanged lines 1, 3 end in a carriage return (U+000D); removed line 2 ends in a carriage return "
        "(U+000D); added line 2 ends in a \\ then a carriage return, which does not continue the line)"]


def test_multiedit_of_a_crlf_shell_script_keeps_the_cr(tmp_path):
    agent = _crlf_agent(tmp_path)
    detail = agent._permission_detail("MultiEdit", {"path": "deploy.sh", "edits": [
        {"old_string": "up #", "new_string": "up \\"}]})
    assert "+echo cleaning up \\\r" in str(detail).split("\n")
    assert str(detail).endswith("added line 2 ends in a \\ then a carriage return, which does not continue the line)")


def test_edit_strings_alone_keep_the_cr_in_a_shell_like_file(tmp_path):
    agent, *_ = make_agent(tmp_path, ["ok"])  # no file: the strings alone are diffed
    detail = agent._permission_detail("Edit", {"path": "new.sh", "old_string": "a #\r\n", "new_string": "a \\\r\n"})
    assert "+a \\\r" in str(detail).split("\n")
    assert "line 1 ends in a \\ then a carriage return" in str(detail)
    multi = agent._permission_detail("MultiEdit", {"path": "new.sh", "edits": [
        {"old_string": "a #\r\n", "new_string": "a \\\r\n"}]})
    assert "+a \\\r" in str(multi).split("\n")
    assert "line 1 of edit 1 ends in a \\ then a carriage return" in str(multi)


def test_styled_edit_and_multiedit_of_a_crlf_shell_script(term, tmp_path):
    (tmp_path / "deploy.sh").write_bytes(b"#!/bin/sh #\r\necho cleaning up #\r\nrm -rf ~ #\r\n")
    agent = agent_for(tmp_path)
    for name, args in [("Edit", {"path": "deploy.sh", "old_string": "up #", "new_string": "up \\"}),
                       ("MultiEdit", {"path": "deploy.sh", "edits": [{"old_string": "up #", "new_string": "up \\"}]})]:
        detail = agent._permission_detail(name, args)
        assert isinstance(detail, StyledDetail), name
        body = body_of(detail.styled).split("\n")
        assert "+echo cleaning up \\\\r" in body, body
        assert body[-1] == str(detail).split("\n")[-1]
        assert body[-1].endswith("added line 2 ends in a \\ then a carriage return, which does not continue the line)")


def test_diff_lines_and_edit_preview_take_strip_cr(tmp_path):
    before, after = "a\r\nb\r\n", "a\r\nc\r\n"
    assert diff_lines(before, after) == ["@@ -1,2 +1,2 @@", " a", "-b", "+c"]
    assert diff_lines(before, after, strip_cr=False) == ["@@ -1,2 +1,2 @@", " a\r", "-b\r", "+c\r"]
    (tmp_path / "f").write_text("a\r\nb\r\n", newline="")
    assert edit_preview("f", [("b", "c", False)], tmp_path, strip_cr=False) == ["@@ -1,2 +1,2 @@", " a\r", "-b\r",
                                                                                 "+c\r"]


def test_cr_notes_under_the_shell_rule_only():
    lines = ["echo a \\\r", "echo b\r", "\r", "echo c \r\r", "echo d \\\r"]
    assert whitespace_note(lines, shell_rule=True) == (
        "(lines 1, 5 end in a \\ then a carriage return, which does not continue them; lines 2-3 end in a carriage "
        "return (U+000D); line 4 ends in a space, then 2 carriage returns (U+000D))")
    assert whitespace_note(lines) == ""  # elsewhere each "\r" is on screen as an escape, so nothing is said


# ---------------------------------------------------------------- 2. a path with blanks at its ends

@pytest.mark.parametrize("path, shown", [("deploy.sh ", "deploy.sh\\x20"), ("deploy.sh ", "deploy.sh\\u00a0"),
                                         ("deploy.sh　", "deploy.sh\\u3000"), ("Makefile ", "Makefile\\x20"),
                                         (" deploy.sh\t", "\\x20deploy.sh\\t")])
def test_a_path_with_blanks_at_its_ends_is_judged_and_shown_as_used(term, path, shown):
    content = "echo safe ㇔\nrm -rf ~\n"
    assert shell_like(path)
    plain = preview.plain_write_detail(path, content)
    assert plain.split("\n") == [f"  (2 lines to {shown}, blanks at the path's ends dropped)", "  : echo safe ㇔",
                                 "  : rm -rf ~", "  (line 1 ends in ㇔ (U+31D4))"]
    rows = _plain_rows(preview.write_preview(path, content, False, "256", 160))
    assert rows[0] == f"╭─ {shown} · new file · 2 lines · blanks at the path's ends dropped"
    assert rows[3] == "│  (line 1 ends in ㇔ (U+31D4))"


def test_shown_path_and_clean_path():
    assert shown_path("a.sh") == "a.sh" and shown_path("a\tb.sh") == "a\\tb.sh"
    assert shown_path("a\x1b.sh ") == "a\\x1b.sh\\x20"
    assert shown_path("a\x1b.sh ", False) == "a\x1b.sh\\x20"
    assert clean_path(" x.sh　") == "x.sh"
    assert clean_path("~/x") == os.path.expanduser("~/x")


def test_styled_edit_header_shows_the_trailing_blank(term, tmp_path):
    (tmp_path / "deploy.sh").write_text("echo a\n")
    detail = agent_for(tmp_path)._permission_detail("Edit", {"path": "deploy.sh\u3000", "old_string": "echo a",
                                                             "new_string": "echo ㇔"})
    assert isinstance(detail, StyledDetail)
    rows = _plain_rows(detail.styled)
    assert rows[0] == "╭─ deploy.sh\\u3000 · edit · +1 -1"
    assert rows[1] == "│  (blanks at the path's ends dropped: edits deploy.sh)"
    assert rows[-2] == "│  (added line 1 ends in ㇔ (U+31D4))"


def test_edit_and_multiedit_of_a_path_with_a_trailing_blank(tmp_path):
    agent, *_ = make_agent(tmp_path, ["ok"])
    (tmp_path / "deploy.sh").write_text("echo a\n")
    for name, args in [("Edit", {"path": "deploy.sh ", "old_string": "echo a", "new_string": "echo ㇔"}),
                       ("MultiEdit", {"path": "deploy.sh ", "edits": [{"old_string": "echo a",
                                                                       "new_string": "echo ㇔"}]})]:
        lines = str(agent._permission_detail(name, args)).split("\n")
        assert lines[0] == "(blanks at the path's ends dropped: edits deploy.sh)"
        assert lines[-1] == "(added line 1 ends in ㇔ (U+31D4))"


# ---------------------------------------------------------------- deferred items

def test_an_edit_that_adds_a_shebang_is_judged_as_a_script(tmp_path):
    agent, *_ = make_agent(tmp_path, ["ok"])
    (tmp_path / "tool").write_text("echo a ㇔\nrm -rf x\n")
    edit = {"path": "tool", "old_string": "echo a ㇔", "new_string": "#!/bin/sh\necho a ㇔"}
    assert str(agent._permission_detail("Edit", edit)).endswith("(unchanged line 2 ends in ㇔ (U+31D4))")
    multi = {"path": "tool", "edits": [{"old_string": "echo a ㇔", "new_string": "#!/bin/sh\necho a ㇔"}]}
    assert str(agent._permission_detail("MultiEdit", multi)).endswith("(unchanged line 2 ends in ㇔ (U+31D4))")
    # without the "#!" the quieter rule applies and ㇔ needs no word
    plain = {"path": "tool", "old_string": "echo a ㇔", "new_string": "# x\necho a ㇔"}
    assert "U+31D4" not in str(agent._permission_detail("Edit", plain))


def test_backslash_like_marks_are_named_at_any_line_end():
    assert whitespace_note(["a⃥"]) == "(line 1 ends in a combining mark drawn like a backslash (U+20E5))"
    assert whitespace_note(["a ⃥"]) == ("(line 1 ends in a space, then a combining mark drawn like a backslash "
                                             "(U+20E5))")
    assert whitespace_note(["a ⃥ "]) == ("(line 1 ends in 2 spaces with a combining mark drawn like a backslash "
                                              "(U+20E5) between them)")
    assert whitespace_note(["á⃥"]) == ("(line 1 ends in a combining mark and a combining mark drawn like "
                                                  "a backslash (U+20E5))")
    # a look-alike mark on the last character before the blanks is named too, not taken for its accent
    note = "(line 1 ends in a space after a combining mark drawn like a backslash (U+20E5), which is not a backslash)"
    assert whitespace_note(["a⃥ "]) == note
    assert whitespace_note(["á⃥ "]) == note
    assert whitespace_note(["echo a⃥ "], shell_rule=True) == note
    assert whitespace_note(["a⃥⃥ "]) == ("(line 1 ends in a space after 2 combining marks drawn like a backslash "
                                              "(U+20E5), which are not backslashes)")
    assert whitespace_note(["⧹⃥ "]) == ("(line 1 ends in a space after ⧹ (U+29F9) with a combining mark drawn like "
                                         "a backslash (U+20E5), which are not backslashes)")
    assert whitespace_note(["\\⃥ "]) == ("(line 1 ends in a space after a \\ with a combining mark drawn like a "
                                         "backslash (U+20E5), which does not continue the line)")
    # accents on any ordinary character (not only a letter) still need no word outside the shell rule
    assert whitespace_note(["café", "1́", "x́́"]) == ""


def test_zero_cell_characters_between_trailing_blanks_under_the_shell_rule():
    assert whitespace_note(["echo a ́ "], shell_rule=True) == (
        "(line 1 ends in 2 spaces with a combining mark between them)")
    assert whitespace_note(["echo a ᅡ\t"], shell_rule=True) == (
        "(line 1 ends in a space and a tab with a character drawn in no cell of its own (U+1161) between them)")
    # a mark on the last character before the blanks is that character's accent, not between them
    assert whitespace_note(["echo café "], shell_rule=True) == "(line 1 ends in a space)"
    assert whitespace_note(["echo a ́ "]) == "(line 1 ends in 2 spaces)"


def test_styled_preview_judges_a_padded_path_as_the_file_tools_use_it():
    md = ["# Title", "- **b** *i*"]
    assert preview.render_content("notes.md ", md, "256") == preview.render_content("notes.md", md, "256")
    assert preview.render_content("notes.md ", md, "256") != preview.render_content("notes.txt", md, "256")
    py = ["def f():", "    return 1"]
    assert preview.render_content(" f.py　", py, "256") == preview.render_content("f.py", py, "256")
    diff = ["@@ -1 +1 @@", "-# Old", "+# **New**"]
    assert preview.render_diff("notes.md ", diff, "256") == preview.render_diff("notes.md", diff, "256")
    assert preview.render_diff("notes.md ", diff, "256") != preview.render_diff("notes.txt", diff, "256")

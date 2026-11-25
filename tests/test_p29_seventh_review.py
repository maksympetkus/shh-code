"""Phase 29, seventh review: the whitespace note names every flagged line (runs as ranges), so padding cannot push
a dangerous line out of it; diff rows are named by the file line numbers the diff carries; characters fonts draw
blank are escaped; a line cut at the budget is not said to end in a blank; marks after a blank are seen."""
from rich.style import Style

from shh_code import preview
from shh_code.preview import EditParts, plain_write_detail, style_runs, whitespace_note
from shh_code.tools import diff_lines
from shh_code.ui import sanitize
from test_agent_loop import make_agent

PADDED = "cat <<'EOF' >notes.md\n" + "a  \n" * 10 + "EOF\necho \\ \nrm -rf src"


def test_padding_cannot_push_the_dangerous_line_out_of_the_note(tmp_path):
    agent, *_ = make_agent(tmp_path, ["ok"])
    detail = agent._permission_detail("Bash", {"command": PADDED})
    assert detail.endswith("\n    rm -rf src\n  (lines 2-11 end in 2 spaces; line 13 ends in a space after a \\, "
                           "which does not continue the line)")


def test_a_thousand_padded_lines_still_name_the_last_one(tmp_path):
    agent, *_ = make_agent(tmp_path, ["ok"])
    command = "cat <<'EOF' >notes.md\n" + "a  \n" * 1000 + "EOF\necho \\ \nrm -rf src"
    detail = agent._permission_detail("Bash", {"command": command})
    assert detail.endswith("\n  (lines 2-1001 end in 2 spaces; line 1003 ends in a space after a \\, "
                           "which does not continue the line)")


def test_diff_rows_are_named_by_their_file_line_numbers():
    plain = EditParts([], diff_lines("a\nb\n", "a \nb\t\n")).plain()
    assert plain.endswith("\n(added line 1 ends in a space; added line 2 ends in a tab)")
    lines = ["@@ -2,3 +4,3 @@", " ctx ", "-old ", "+new ", " end\t"]
    assert EditParts([], lines).whitespace() == (
        "(unchanged line 4 ends in a space; removed line 3 ends in a space; added line 5 ends in a space; "
        "unchanged line 6 ends in a tab)")


def test_a_replace_all_multiedit_names_the_real_lines(tmp_path):
    (tmp_path / "f.txt").write_text("keep\nx\nx\nx\n")
    agent, *_ = make_agent(tmp_path, ["ok"])
    detail = agent._permission_detail("MultiEdit", {"path": "f.txt", "edits": [
        {"old_string": "x", "new_string": "x ", "replace_all": True}]})
    plain = str(detail).split("\n")
    assert plain[0] == "(edit 1: every occurrence)"
    assert plain[-1] == "(added lines 2-4 end in a space)"


def test_multiedit_sections_say_which_edit(tmp_path):
    agent, *_ = make_agent(tmp_path, ["ok"])
    detail = agent._permission_detail("MultiEdit", {"path": "missing.py", "edits": [
        {"old_string": "a", "new_string": "a "}, {"old_string": "b ", "new_string": "c"}]})
    assert detail.split("\n")[-1] == "(added line 1 of edit 1 ends in a space; removed line 1 of edit 2 ends in a space)"


def test_the_musical_null_notehead_is_escaped(tmp_path):
    assert sanitize("echo \\\U0001d159") == "echo \\\\U0001d159"
    agent, *_ = make_agent(tmp_path, ["ok"])
    detail = agent._permission_detail("Bash", {"command": "echo \\\U0001d159\nrm -rf src"})
    assert detail == "  $ echo \\\U0001d159\n    rm -rf src"  # the question escapes it: "echo \\U0001d159"
    for ch in "ㅤﾠᅟᅠ\U000e0020":
        assert sanitize(ch) != ch


def test_the_note_and_the_grey_background_agree_on_trailing_blanks():
    for text in ["a  ", "a⠀", "a ́", "é", "a　\t", "x", "", " ⃝"]:
        start = preview.trailing_blanks(text)[0]
        grey = [r for r in style_runs(text, [], [], Style.null()) if r[2] == Style.null() + preview._style(preview.TRAILING)]
        assert (grey[0][0] if grey else len(text)) == start, text
        assert bool(whitespace_note([text])) == (start < len(text)), text


def test_blanks_before_combining_marks_are_named():
    assert whitespace_note(["echo \\ ́", "rm -rf src"]) == (
        "(line 1 ends in a space, then a combining mark, after a \\, which does not continue the line)")
    assert whitespace_note(["café"]) == ""


def test_a_line_cut_after_a_space_is_not_said_to_end_in_one():
    content = "x" * (preview.MAX_PREVIEW_CHARS - 1) + " " + "y" * 10 + "\n"
    text = plain_write_detail("a.txt", content)
    assert "more characters on the line above" in text
    assert "ends in" not in text
    cut = "x" * (preview.MAX_PREVIEW_CHARS - 14) + "\t "  # the hunk header and "+" take 12 of the budget
    parts = preview.edit_parts(["@@ -1 +1 @@", "+" + cut + "zz"], 30, "diff lines")
    assert parts.cut is not None
    assert parts.whitespace() == "(added line 1 has a tab)"

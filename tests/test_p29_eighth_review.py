"""Phase 29, eighth review: the whitespace note has no cap and names every flagged line; a \\ followed by combining
marks alone is flagged; a \\ before the blanks is said in the text; backslash look-alikes at a line's end are named."""
from shh_code import preview
from shh_code.preview import whitespace_note
from test_agent_loop import make_agent

ALTERNATING = "cat <<'EOF' >notes.md\n" + "".join("x\\ \n" if i % 2 == 0 else "x\\\t\n" for i in range(1000)) \
    + "EOF\necho \\ \nrm -rf src"


def test_a_pattern_that_defeats_ranges_still_names_every_line(tmp_path):
    assert not hasattr(preview, "MAX_NOTE_CHARS")
    agent, *_ = make_agent(tmp_path, ["ok"])
    detail = agent._permission_detail("Bash", {"command": ALTERNATING})
    note = detail.split("\n")[-1]
    assert "not named here" not in note
    assert note.startswith("  (lines 2, 4, 6, ")
    assert ", 998, 1000, 1003 end in a space after a \\, which does not continue them; lines 3, 5, " in note
    assert "lines 3, 5, 7, " in note and ", 1001 end in a tab after a \\" in note
    # the note grows in proportion to the command
    assert len(note) <= 3 * len(ALTERNATING)


def test_the_note_stays_proportional_to_the_shown_text():
    for lines in ([" " if i % 2 else "\t" for i in range(20_000)],
                  ["x" + " " * (i % 7 + 1) + "\t" * (i % 3) for i in range(20_000)],
                  ["　" if i % 2 else "⠀" for i in range(20_000)]):
        note = whitespace_note(lines)
        assert len(note) <= 12 * len("\n".join(lines)), lines[:3]


def test_a_backslash_followed_only_by_a_combining_mark_is_flagged(tmp_path):
    assert whitespace_note(["echo \\̲", "rm -rf src"]) == (
        "(line 1 ends in a combining mark after a \\, which does not continue the line)")
    assert whitespace_note(["a\\̲́", "b\\̲"]) == (
        "(line 1 ends in 2 combining marks after a \\, which does not continue the line; "
        "line 2 ends in a combining mark after a \\, which does not continue the line)")
    agent, *_ = make_agent(tmp_path, ["ok"])
    detail = agent._permission_detail("Bash", {"command": "echo \\̲\nrm -rf src"})
    assert detail.endswith("\n    rm -rf src\n  (line 1 ends in a combining mark after a \\, which does not continue "
                           "the line)")
    assert whitespace_note(["café", "café"]) == ""  # marks on a letter are not news


def test_marks_between_the_backslash_and_the_blanks_still_count_as_after_a_backslash():
    assert whitespace_note(["echo \\́ "]) == "(line 1 ends in a space after a \\, which does not continue the line)"
    assert whitespace_note(["echo \\ ́"]) == (
        "(line 1 ends in a space, then a combining mark, after a \\, which does not continue the line)")


def test_the_backslash_is_said_in_the_text():
    note = whitespace_note(["echo \\ ", "echo a ", "b\\  ", "c\\  "])
    assert note == ("(line 1 ends in a space after a \\, which does not continue the line; line 2 ends in a space; "
                    "lines 3-4 end in 2 spaces after a \\, which does not continue them)")
    assert whitespace_note(["\ta\\ "]) == (
        "(line 1 ends in a space after a \\, which does not continue the line, and has a tab)")


def test_backslash_look_alikes_at_a_line_end_are_named():
    assert whitespace_note(["echo ⧵", "rm -rf src"]) == "(line 1 ends in ⧵ (U+29F5), not a backslash)"
    assert whitespace_note(["a﹨", "b＼", "c∖", "d＼"]) == (
        "(line 1 ends in ﹨ (U+FE68), not a backslash; lines 2, 4 end in ＼ (U+FF3C), not a backslash; "
        "line 3 ends in ∖ (U+2216), not a backslash)")
    assert whitespace_note(["echo ⧵ "]) == "(line 1 ends in a space after ⧵ (U+29F5), which is not a backslash)"
    assert whitespace_note(["echo ⧵̲"]) == (
        "(line 1 ends in a combining mark after ⧵ (U+29F5), which is not a backslash)")
    assert whitespace_note(["a ⧵ b", "∖x"]) == ""  # only at a line's end

"""Phase 29, ninth review: the note on line ends is an allow-list rule, not a list of characters. Under a Bash command
and in shell-like files a line's end is plain only when the line is empty or its last character, once sanitised, is
printable ASCII other than \\; every other end is named. The styled Write, Edit and MultiEdit previews carry the same
note, and a line cut at the character budget is never said to end in anything."""
import os
import unicodedata

import pytest

from shh_code import preview
from shh_code.preview import StyledDetail, plain_end, shell_like, whitespace_note
from shh_code.ui import sanitize
from test_agent_loop import make_agent
from test_preview import agent_for, body_of


@pytest.fixture
def term(monkeypatch):
    """A 100-column truecolor terminal with colour and Markdown on (as test_preview.term)."""
    for k in ("NO_COLOR", "TERM"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("COLORTERM", "truecolor")
    monkeypatch.setattr("shutil.get_terminal_size", lambda fallback=None: os.terminal_size((100, 24)))


COMMAND = "echo X{}\nrm -rf src"
BMP_BLOCKS = [range(lo, lo + 0x1000) for lo in range(0x0000, 0x10000, 0x1000)]
ASTRAL = [*range(0x10000, 0x110000, 0x1F3), 0x1D159, 0x1F1E6, 0x1F3FB, 0x1F600, 0x20000, 0xE0001, 0xE0041,
          0xE0100, 0x10FFFF]


def _named(note: str, ch: str) -> bool:
    """Whether `note` names line 1 and says what its end is: the code point, or "combining mark" for a mark."""
    if not note.startswith("(line 1 ") or "line 2" in note:
        return False
    return f"U+{ord(ch):04X}" in note or ("combining mark" in note and unicodedata.category(ch) in ("Mn", "Me"))


def _check(chars, agent) -> None:
    for cp in chars:
        if not 0x80 <= cp or 0xD800 <= cp <= 0xDFFF and cp % 64:  # lone surrogates: a sample is enough
            continue
        ch = chr(cp)
        command = COMMAND.format(ch)
        last = sanitize(f"echo X{ch}")[-1]
        bash = agent._permission_detail("Bash", {"command": command})
        content = command + "\n"
        plain = preview.plain_write_detail("run.sh", content)
        styled = body_of(preview.write_preview("run.sh", content, False, "256", 100))
        notes = [bash.split("\n")[-1].strip(), plain.split("\n")[-1].strip(), styled.split("\n")[-1]]
        if plain_end(last):  # shown as an escape (a C1 control, a bidi control, ...): on screen already
            assert "(line" not in bash and "(line" not in plain, hex(cp)
            continue
        for note in notes:
            assert _named(note, ch), (hex(cp), note)
        assert notes[0] == notes[1] == notes[2], hex(cp)


@pytest.mark.parametrize("block", BMP_BLOCKS, ids=[f"U+{b.start:04X}" for b in BMP_BLOCKS])
def test_every_bmp_character_at_a_line_end_is_plain_ascii_or_named(tmp_path, block):
    agent, *_ = make_agent(tmp_path, ["ok"])
    _check(block, agent)


def test_astral_characters_at_a_line_end_are_named(tmp_path):
    agent, *_ = make_agent(tmp_path, ["ok"])
    _check(ASTRAL, agent)


def test_review_nine_inputs(tmp_path):
    agent, *_ = make_agent(tmp_path, ["ok"])

    def note(cmd):
        return agent._permission_detail("Bash", {"command": cmd + "\nrm -rf src"}).split("\n")[-1].strip()

    assert note("echo ⧹") == "(line 1 ends in ⧹ (U+29F9), not a backslash)"
    assert note("echo ⟍") == "(line 1 ends in ⟍ (U+27CD), not a backslash)"
    assert note("echo ╲") == "(line 1 ends in ╲ (U+2572), not a backslash)"
    assert note("echo \\ ᅡ") == ("(line 1 ends in a space, then a character drawn in no cell of its own (U+1161), "
                                 "after a \\, which does not continue the line)")
    assert note("echo \\ᅡ") == ("(line 1 ends in a character drawn in no cell of its own (U+1161) after a \\, "
                                "which does not continue the line)")
    assert note("echo \\ힰ") == ("(line 1 ends in a character drawn in no cell of its own (U+D7B0) after a \\, "
                                     "which does not continue the line)")
    # a look-alike no name gives away, a trailing \ and a letter all fall to the generic rule
    assert note("echo ㇔") == "(line 1 ends in ㇔ (U+31D4))"
    assert note("echo a \\") == "(line 1 ends in a \\)"
    assert note("echo café") == "(line 1 ends in é (U+00E9))"
    assert note("echo א") == "(line 1 ends in U+05D0)"  # right-to-left: not drawn inside our note


def test_other_files_keep_the_quieter_rule_but_name_look_alikes_and_zero_cell_trailers():
    assert whitespace_note(["echo ⧹", "echo ⟍", "echo ╲"]) == (
        "(line 1 ends in ⧹ (U+29F9), not a backslash; line 2 ends in ⟍ (U+27CD), not a backslash; "
        "line 3 ends in ╲ (U+2572), not a backslash)")
    assert whitespace_note(["echo \\ᅡ"]) == (
        "(line 1 ends in a character drawn in no cell of its own (U+1161) after a \\, which does not continue "
        "the line)")
    assert whitespace_note(["xᅡ"]) == "(line 1 ends in a character drawn in no cell of its own (U+1161))"
    # ordinary text is not news there: accents on a letter, a letter, a trailing \ in a C macro
    assert whitespace_note(["café", "café", "naïve…", "#define X \\", "日本語"]) == ""


def test_the_scope_of_the_shell_rule():
    for path in ("run.sh", "a/b.BASH", "x.zsh", "Makefile", "GNUmakefile", "rules.mk", "build.ps1", "Dockerfile",
                 "Dockerfile.dev", "app.dockerfile", ".bashrc", ".zshrc"):
        assert shell_like(path), path
    assert shell_like("deploy", "#!/bin/sh") and shell_like("tool", "#!/usr/bin/env python3")
    for path, first in (("a.py", "#!/usr/bin/env python3"), ("notes.md", None), ("deploy", "echo hi"),
                        ("README", None)):
        assert not shell_like(path, first), path
    content = "echo é\n"
    assert "(line 1 ends in é (U+00E9))" in preview.plain_write_detail("run.sh", content)
    assert "(line 1 ends in é (U+00E9))" in preview.plain_write_detail("deploy", "#!/bin/sh\n" + content).replace(
        "line 2", "line 1")
    assert "(line" not in preview.plain_write_detail("notes.txt", content)


def test_styled_write_and_edit_previews_carry_the_note(term, tmp_path):
    styled = preview.write_preview("run.sh", "echo \\ \nrm -rf src\n", False, "256", 100)
    assert body_of(styled).split("\n")[-1] == "(line 1 ends in a space after a \\, which does not continue the line)"
    styled = preview.write_preview("a.py", "x = 1 \n", False, "truecolor", 100)
    assert body_of(styled).split("\n")[-1] == "(line 1 ends in a space)"

    (tmp_path / "run.sh").write_text("echo start\nrm -rf build\n")
    (tmp_path / "deploy").write_text("#!/bin/sh\necho start\n")
    agent = agent_for(tmp_path)
    for path, old in (("run.sh", "echo start"), ("deploy", "echo start")):
        for tool, args in (("Edit", {"path": path, "old_string": old, "new_string": "echo ⧹"}),
                           ("MultiEdit", {"path": path, "edits": [{"old_string": old, "new_string": "echo ⧹"}]})):
            detail = agent._permission_detail(tool, args)
            assert isinstance(detail, StyledDetail), (path, tool)
            note = str(detail).split("\n")[-1]
            assert note.startswith("(added line ") and note.endswith(" ends in ⧹ (U+29F9), not a backslash)"), note
            assert body_of(detail.styled).split("\n")[-1] == note  # the same words, inside the frame
    # the shell rule follows the shebang of a file without a suffix: é is named there, not in a .txt
    (tmp_path / "notes.txt").write_text("echo start\n")
    for path in ("deploy", "notes.txt"):
        detail = agent._permission_detail("Edit", {"path": path, "old_string": "echo start", "new_string": "echo é"})
        assert ("ends in é (U+00E9)" in str(detail)) == (path == "deploy"), path


@pytest.mark.parametrize("ch", ["⧹", "é", " ", "\\", "ᅡ"])
def test_a_line_cut_at_the_budget_is_not_said_to_end_in_anything(ch):
    assert whitespace_note([f"echo {ch}"], cut=True) == ""
    assert whitespace_note([f"echo {ch}"], cut=True, shell_rule=True) == ""
    assert whitespace_note([f"\techo {ch}"], cut=True, shell_rule=True) == "(line 1 has a tab)"
    # a real Write whose one line is cut just after that character: the cut is announced, its end is not
    content = "x" * (preview.MAX_PREVIEW_CHARS - 1) + ch + "tail\n"
    for detail in (preview.plain_write_detail("run.sh", content),
                   body_of(preview.write_preview("run.sh", content, False, "256", 100))):
        assert "more characters on the line above" in detail
        assert "ends in" not in detail and "(line" not in detail


def test_the_look_alike_set_is_gone_and_the_name_rule_covers_it():
    assert not hasattr(preview, "BACKSLASH_LOOK_ALIKES")
    for ch in "⧵﹨＼∖⧹⟍╲\U0001f67d":
        assert preview.backslash_like(ch), hex(ord(ch))
    for ch in "\\/aé…|∕⁄":
        assert not preview.backslash_like(ch), ch

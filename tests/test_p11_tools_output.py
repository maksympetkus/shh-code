"""Write line counts, edit previews with real line numbers, and plain-text tool output."""
import shutil
import subprocess
from pathlib import Path

import pytest

from shh_code import safetools as S, tools as T
from shh_code.tools import count_lines, edit_preview, plain_text, run_tool


def run(name, args, cwd):
    return run_tool(name, args, Path(cwd), {**T.TOOLS, **S.SAFE_TOOLS})


# ------------------------------------------------------------ Write line count

@pytest.mark.parametrize("content,n", [("a\nb\n", 2), ("a\nb", 2), ("", 0), ("\n", 1), ("x", 1), ("a\n\n", 2)])
def test_count_lines(content, n):
    assert count_lines(content) == n


def test_write_reports_the_real_line_count(tmp_path):
    ok, out = run("Write", {"path": "a.txt", "content": "a\nb\n"}, tmp_path)
    assert ok and "(2 lines, 4 bytes)" in out
    ok, out = run("Write", {"path": "a.txt", "content": "a\nb"}, tmp_path)
    assert ok and "Overwrote" in out and "(2 lines, 3 bytes)" in out
    ok, out = run("Write", {"path": "b.txt", "content": "solo\n"}, tmp_path)
    assert ok and "(1 line, 5 bytes)" in out
    ok, out = run("Write", {"path": "c.txt", "content": ""}, tmp_path)
    assert ok and "(0 lines, 0 bytes)" in out


# ------------------------------------------------------------ edit_preview

def test_edit_preview_uses_real_line_numbers_deep_in_a_file(tmp_path):
    (tmp_path / "f.py").write_text("".join(f"line {i}\n" for i in range(1, 1001)))
    lines = edit_preview("f.py", [("line 500\n", "line five hundred\nextra\n", False)], tmp_path)
    assert lines[0] == "@@ -499,3 +499,4 @@"
    assert lines[1:] == [" line 499", "-line 500", "+line five hundred", "+extra", " line 501"]


def test_edit_preview_multiedit_and_replace_all(tmp_path):
    (tmp_path / "f.txt").write_text("".join(f"{'x' if i in (10, 700) else i}\n" for i in range(1, 801)))
    lines = edit_preview(str(tmp_path / "f.txt"), [("x\n", "y\n", True), ("5\n", "five\n", False)], tmp_path)
    hunks = [ln for ln in lines if ln.startswith("@@")]
    assert hunks == ["@@ -4,3 +4,3 @@", "@@ -9,3 +9,3 @@", "@@ -699,3 +699,3 @@"]


def test_edit_preview_returns_none_when_it_cannot_tell(tmp_path):
    (tmp_path / "f.txt").write_text("abc\n")
    assert edit_preview("f.txt", [("zzz", "y", False)], tmp_path) is None
    assert edit_preview("missing.txt", [("a", "b", False)], tmp_path) is None
    assert edit_preview("f.txt", [("", "b", False)], tmp_path) is None
    (tmp_path / "TINFOIL_API_KEY").write_text("tk-secret\n")
    assert edit_preview("TINFOIL_API_KEY", [("tk", "x", False)], tmp_path) is None
    (tmp_path / "b.bin").write_bytes(b"a\x00b")
    assert edit_preview("b.bin", [("a", "c", False)], tmp_path) is None


# ------------------------------------------------------------ plain text

@pytest.mark.parametrize("raw,clean", [
    ("a\x1b[31mred\x1b[0m b", "ared b"),
    ("x\x1b[38;5;196;1mbold\x1b[K", "xbold"),
    ("x\x1b]0;title\x07y", "xy"),
    ("x\x1b]52;c;cHduZWQ=\x1b\\y", "xy"),
    ("\x1b]8;;http://e.x\x1b\\link\x1b]8;;\x1b\\", "link"),
    ("\x1bP1$r0m\x1b\\after", "after"),
    ("\x9b31mz", "z"),
    ("\x1b(Bk\x1b=m\x1b7n", "kmn"),
    ("bell\x07 back\x08 nul\x00 del\x7f", "bell back nul del"),
    ("tab\tand\nnewline", "tab\tand\nnewline"),
    ("10%\r50%\r100%\ndone", "100%\ndone"),
    ("a\r\nb\r\n", "a\nb\n"),
    ("ok\r\n50%\r", "ok\n50%"),
    ("unterminated \x1b]0;title\nnext", "unterminated \nnext"),
    ("café ✓", "café ✓"),
])
def test_plain_text(raw, clean):
    assert plain_text(raw) == clean


@pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")
def test_bash_output_reaches_the_model_as_plain_text(tmp_path):
    ok, out = run("Bash", {"command": r"printf '\033[1;32mgreen\033[0m\n'; printf '1%%\r50%%\r100%%\n';"
                                      r" printf '\033]0;pwned\007err\n' >&2"}, tmp_path)
    assert ok and "\x1b" not in out and "\r" not in out and "\x07" not in out
    assert "stdout:\ngreen\n100%" in out and "stderr:\nerr" in out and "pwned" not in out


def test_read_and_grep_of_a_file_with_escapes(tmp_path):
    (tmp_path / "evil.txt").write_text("safe\x1b[2J\x1b]52;c;cHduZWQ=\x07 text\n")
    ok, out = run("Read", {"path": "evil.txt"}, tmp_path)
    assert ok and out == "     1\tsafe text"
    ok, out = run("Grep", {"pattern": "safe"}, tmp_path)
    assert ok and out == "evil.txt:1:safe text"


def test_errors_are_plain_too(tmp_path):
    ok, out = run("Read", {"path": "no\x1b[31msuch.txt"}, tmp_path)
    assert not ok and "\x1b" not in out and "nosuch.txt" in out


@pytest.mark.skipif(not shutil.which("git"), reason="needs git")
def test_git_output_is_plain(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "a\x1b[31m.txt").write_text("x\n")
    ok, out = run("Git", {"subcommand": "status", "args": ["--porcelain"]}, tmp_path)
    assert ok and "\x1b" not in out


def test_encode_shows_decoded_control_characters_escaped(tmp_path):
    ok, out = run("Encode", {"op": "base64_decode", "text": "G1szMW1yZWQ="}, tmp_path)  # "\x1b[31mred"
    assert ok and "shown escaped" in out and "\\x1b[31mred" in out
    ok, out = run("Encode", {"op": "base64_decode", "text": "aGVsbG8="}, tmp_path)
    assert ok and out == "hello"


def test_custom_tools_go_through_the_same_path(tmp_path):
    tool = T.Tool("Echo", "", [], lambda a, c: "\x1b[1mhi\x1b[0m\r\n")
    assert run_tool("Echo", {}, tmp_path, {"Echo": tool}) == (True, "hi\n")

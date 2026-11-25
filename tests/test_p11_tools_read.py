"""Read: line-based paging with offset/limit, cat -n numbering, clipped long lines and a char cap."""
from pathlib import Path

from shh_code import safetools as S, tools as T
from shh_code.prompt import describe_tool
from shh_code.tools import TOOLS, run_tool


def run(name, args, cwd):
    return run_tool(name, args, Path(cwd), {**T.TOOLS, **S.SAFE_TOOLS})


def numbered(n, text):
    return f"{n:>6}\t{text}"


def test_whole_small_file_has_no_trailing_note(tmp_path):
    (tmp_path / "a.txt").write_text("one\ntwo\n")
    ok, out = run("Read", {"path": "a.txt"}, tmp_path)
    assert ok and out == numbered(1, "one") + "\n" + numbered(2, "two")


def test_default_limit_and_continuation_note(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "DEFAULT_READ_LIMIT", 2000)
    (tmp_path / "big.txt").write_text("".join(f"l{i}\n" for i in range(1, 2501)))
    ok, out = run("Read", {"path": "big.txt"}, tmp_path)
    lines = out.splitlines()
    assert ok and lines[0] == numbered(1, "l1") and lines[1999] == numbered(2000, "l2000")
    assert lines[-1] == "[showing lines 1–2000 of 2500; use offset=2001 to continue]"
    ok, out = run("Read", {"path": "big.txt", "offset": 2001}, tmp_path)
    lines = out.splitlines()
    assert lines[0] == numbered(2001, "l2001") and lines[-2] == numbered(2500, "l2500")
    assert lines[-1] == "[showing lines 2001–2500 of 2500]"


def test_offset_and_limit_select_a_window(tmp_path):
    (tmp_path / "a.txt").write_text("".join(f"x{i}\n" for i in range(1, 11)))
    ok, out = run("Read", {"path": "a.txt", "offset": "4", "limit": 3}, tmp_path)
    assert ok and out.splitlines() == [numbered(4, "x4"), numbered(5, "x5"), numbered(6, "x6"),
                                       "[showing lines 4–6 of 10; use offset=7 to continue]"]


def test_offset_past_end_and_bad_limit(tmp_path):
    (tmp_path / "a.txt").write_text("a\nb\n")
    ok, out = run("Read", {"path": "a.txt", "offset": 5}, tmp_path)
    assert not ok and "past the end" in out and "2 lines" in out
    ok, out = run("Read", {"path": "a.txt", "limit": 0}, tmp_path)
    assert not ok and "limit" in out


def test_long_lines_are_clipped_with_a_marker(tmp_path):
    (tmp_path / "a.txt").write_text("x" * (T.MAX_LINE_CHARS + 500) + "\nshort\n")
    ok, out = run("Read", {"path": "a.txt"}, tmp_path)
    first, second = out.splitlines()
    assert ok and first.endswith("... [line truncated, 500 more characters]")
    assert first.count("x") == T.MAX_LINE_CHARS and second == numbered(2, "short")


def test_char_cap_stops_at_a_line_boundary_and_says_where_to_continue(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "READ_MAX_CHARS", 1000)
    (tmp_path / "a.txt").write_text("".join(f"{'y' * 90}\n" for _ in range(100)))
    ok, out = run("Read", {"path": "a.txt"}, tmp_path)
    lines = out.splitlines()
    shown = len(lines) - 1
    assert ok and 5 < shown < 15 and all(ln.endswith("y" * 90) for ln in lines[:-1])
    assert lines[-1] == f"[showing lines 1–{shown} of 100; use offset={shown + 1} to continue]"


def test_char_cap_always_shows_at_least_one_line(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "READ_MAX_CHARS", 10)
    (tmp_path / "a.txt").write_text("a" * 100 + "\nb\n")
    ok, out = run("Read", {"path": "a.txt"}, tmp_path)
    assert ok and out.splitlines()[0] == numbered(1, "a" * 100)
    assert "use offset=2 to continue" in out


def test_byte_cap_note_and_guards_still_hold(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "MAX_READ_BYTES", 100)
    (tmp_path / "big.txt").write_text("line\n" * 100)
    ok, out = run("Read", {"path": "big.txt", "limit": 10}, tmp_path)
    assert ok and "of at least 20; use offset=11" in out and "first 100 bytes" in out
    (tmp_path / "b.bin").write_bytes(b"ab\x00cd")
    assert "binary" in run("Read", {"path": "b.bin"}, tmp_path)[1]
    (tmp_path / "LEFTOVER_API_KEY").write_text("sk-secret\n")
    ok, out = run("Read", {"path": "LEFTOVER_API_KEY"}, tmp_path)
    assert not ok and "sk-secret" not in out
    (tmp_path / "empty.txt").write_text("")
    assert "empty" in run("Read", {"path": "empty.txt"}, tmp_path)[1]


def test_text_copied_from_read_works_in_edit_and_multiedit(tmp_path):
    src = "def f():\n\treturn 1\n\n\ndef g():\n    return 2\n"
    (tmp_path / "m.py").write_text(src)
    ok, out = run("Read", {"path": "m.py", "offset": 5}, tmp_path)
    copied = "\n".join(ln.split("\t", 1)[1] for ln in out.splitlines() if not ln.startswith("["))
    assert copied == "def g():\n    return 2"
    ok, msg = run("Edit", {"path": "m.py", "old_string": copied, "new_string": "def g():\n    return 3"}, tmp_path)
    assert ok, msg
    ok, out = run("Read", {"path": "m.py", "limit": 2}, tmp_path)
    tab_line = out.splitlines()[1].split("\t", 1)[1]
    assert tab_line == "\treturn 1"  # a tab inside the line survives the number prefix split
    ok, msg = run("MultiEdit", {"path": "m.py", "edits": [{"old_string": tab_line, "new_string": "\treturn 0"}]},
                  tmp_path)
    assert ok, msg
    assert (tmp_path / "m.py").read_text() == "def f():\n\treturn 0\n\n\ndef g():\n    return 3\n"


def test_schema_text_explains_paging_and_the_prefix():
    tool = TOOLS["Read"]
    for text in (tool.description, describe_tool(tool)):
        assert "not part of the file" in text and "use offset=b+1 to continue" in text
    params = {p.name: p for p in tool.params}
    assert "1-based" in params["offset"].description and not params["offset"].required
    assert "number of lines" in params["limit"].description and not params["limit"].required

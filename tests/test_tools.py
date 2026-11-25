from pathlib import Path

from shh_code import tools as T
from shh_code.tools import run_tool


def run(name, args, cwd):
    return run_tool(name, args, Path(cwd))


def test_read_numbers_lines_and_supports_offset_limit(tmp_path):
    (tmp_path / "a.txt").write_text("one\ntwo\nthree\nfour\n")
    ok, out = run("Read", {"path": "a.txt"}, tmp_path)
    assert ok and out.splitlines()[0] == "     1\tone" and "     4\tfour" in out
    ok, out = run("Read", {"path": "a.txt", "offset": 2, "limit": "2"}, tmp_path)
    assert ok
    assert out.splitlines()[:2] == ["     2\ttwo", "     3\tthree"]
    assert "[showing lines 2\u20133 of 4; use offset=4 to continue]" in out


def test_read_errors(tmp_path):
    ok, out = run("Read", {"path": "missing.txt"}, tmp_path)
    assert not ok and "not found" in out
    ok, out = run("Read", {}, tmp_path)
    assert not ok and "path" in out
    (tmp_path / "b.bin").write_bytes(b"\x00\x01\x02")
    ok, out = run("Read", {"path": "b.bin"}, tmp_path)
    assert ok and "binary" in out


def test_write_creates_parents(tmp_path):
    ok, out = run("Write", {"path": "d/e/f.py", "content": "x = 1\n"}, tmp_path)
    assert ok and "Created" in out
    assert (tmp_path / "d/e/f.py").read_text() == "x = 1\n"
    ok, out = run("Write", {"path": "d/e/f.py", "content": "y"}, tmp_path)
    assert ok and "Overwrote" in out


def test_edit_exact_unique_and_replace_all(tmp_path):
    f = tmp_path / "c.py"
    f.write_text("a = 1\nb = 1\n")
    ok, out = run("Edit", {"path": "c.py", "old_string": "a = 1", "new_string": "a = 2"}, tmp_path)
    assert ok and f.read_text() == "a = 2\nb = 1\n"
    ok, out = run("Edit", {"path": "c.py", "old_string": "zzz", "new_string": "q"}, tmp_path)
    assert not ok and "not found" in out
    ok, out = run("Edit", {"path": "c.py", "old_string": " = ", "new_string": "="}, tmp_path)
    assert not ok and "2 times" in out and f.read_text() == "a = 2\nb = 1\n"
    ok, out = run("Edit", {"path": "c.py", "old_string": " = ", "new_string": "=", "replace_all": True}, tmp_path)
    assert ok and f.read_text() == "a=2\nb=1\n"
    ok, out = run("Edit", {"path": "c.py", "old_string": "", "new_string": "x"}, tmp_path)
    assert not ok


def test_bash_captures_output_and_exit_code(tmp_path):
    ok, out = run("Bash", {"command": "echo hi; echo oops >&2; exit 3"}, tmp_path)
    assert ok
    assert "exit code: 3" in out and "hi" in out and "oops" in out


def test_bash_runs_in_cwd_and_times_out(tmp_path):
    ok, out = run("Bash", {"command": "pwd"}, tmp_path)
    assert str(tmp_path) in out
    ok, out = run("Bash", {"command": "sleep 5", "timeout": 1}, tmp_path)
    assert "timed out after 1s" in out


def test_bash_timeout_returns_when_an_escaped_process_holds_the_pipe(tmp_path, monkeypatch):
    """A process that left the group survives the kill and keeps stdout open; the tool must not wait for it."""
    import shutil
    import time

    import pytest

    if not shutil.which("setsid"):
        pytest.skip("no setsid")
    monkeypatch.setattr(T, "PIPE_DRAIN_SECONDS", 0.5)
    started = time.monotonic()
    ok, out = run("Bash", {"command": "setsid sleep 8 & sleep 5", "timeout": 1}, tmp_path)
    assert "timed out after 1s" in out and time.monotonic() - started < 4


def test_bash_truncates_long_output(tmp_path):
    ok, out = run("Bash", {"command": "python3 -c 'print(\"x\" * 100000)'"}, tmp_path)
    assert ok and "truncated" in out and len(out) < 40_000


def test_glob(tmp_path):
    (tmp_path / "src/pkg").mkdir(parents=True)
    (tmp_path / "src/pkg/m.py").write_text("")
    (tmp_path / "top.py").write_text("")
    (tmp_path / "notes.md").write_text("")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git/x.py").write_text("")
    ok, out = run("Glob", {"pattern": "**/*.py"}, tmp_path)
    assert sorted(out.splitlines()) == ["src/pkg/m.py", "top.py"]
    ok, out = run("Glob", {"pattern": "src/*/*.py"}, tmp_path)
    assert out.strip() == "src/pkg/m.py"
    ok, out = run("Glob", {"pattern": "*.{md,txt}"}, tmp_path)
    assert out.strip() == "notes.md"
    ok, out = run("Glob", {"pattern": "*.rs"}, tmp_path)
    assert "No files" in out


def test_grep(tmp_path):
    (tmp_path / "a.py").write_text("def foo():\n    return 1\n")
    (tmp_path / "b.txt").write_text("FOO here\n")
    ok, out = run("Grep", {"pattern": "foo"}, tmp_path)
    assert out.strip() == "a.py:1:def foo():"
    ok, out = run("Grep", {"pattern": "foo", "ignore_case": True, "glob": "*.txt"}, tmp_path)
    assert out.strip() == "b.txt:1:FOO here"
    ok, out = run("Grep", {"pattern": "("}, tmp_path)
    assert not ok and "regular expression" in out


def test_unknown_tool_and_bad_args(tmp_path):
    ok, out = run("Nope", {}, tmp_path)
    assert not ok and "unknown tool" in out
    ok, out = run_tool("Read", "notadict", tmp_path)
    assert not ok


def test_truncate_keeps_head_and_tail():
    s = "A" * 100 + "B" * 100
    t = T.truncate(s, 60)
    assert t.startswith("A") and t.endswith("B") and "truncated" in t


def test_gated_flags():
    assert {n for n, t in T.TOOLS.items() if t.gated} == {"Write", "Edit", "Bash"}


def test_tools_refuse_the_api_key_file(tmp_path, monkeypatch):
    from shh_code import keyfile

    secret = "sk-test-not-a-real-key"
    (tmp_path / "LEFTOVER_API_KEY").write_text(secret + "\n")
    elsewhere = tmp_path / "conf" / "key.txt"  # a configured key-file location under another name
    elsewhere.parent.mkdir()
    elsewhere.write_text(secret + "\n")
    (tmp_path / "link").symlink_to(elsewhere)
    (tmp_path / "notes.txt").write_text("nothing secret\n")
    monkeypatch.setattr(keyfile, "candidate_paths", lambda: [elsewhere])
    for path in ("LEFTOVER_API_KEY", str(tmp_path / "LEFTOVER_API_KEY"), "./leftover_api_key", str(elsewhere), "link"):
        ok, out = run("Read", {"path": path}, tmp_path)
        assert not ok and "API key" in out and secret not in out, path
        ok, out = run("Grep", {"pattern": "sk-", "path": path}, tmp_path)
        assert secret not in out, path
    ok, out = run("Grep", {"pattern": "sk-test"}, tmp_path)
    assert secret not in out and "No matches" in out
    ok, out = run("Grep", {"pattern": "."}, tmp_path)
    assert "nothing secret" in out and secret not in out
    ok, out = run("Glob", {"pattern": "**/*"}, tmp_path)
    assert ok and "notes.txt" in out and "LEFTOVER_API_KEY" not in out and "key.txt" not in out
    ok, out = run("Edit", {"path": "LEFTOVER_API_KEY", "old_string": "sk", "new_string": "x"}, tmp_path)
    assert not ok and (tmp_path / "LEFTOVER_API_KEY").read_text() == secret + "\n"

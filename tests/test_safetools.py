import json
import os
import shutil
import stat
import subprocess
import threading
import time
from pathlib import Path

import pytest

from shh_code import safetools as S
from shh_code.tools import run_tool


def run(name, args, cwd):
    return run_tool(name, args, Path(cwd), S.SAFE_TOOLS)


def calc(expr, **kw):
    return run_tool("Calc", {"expression": expr, **kw}, Path("."), S.SAFE_TOOLS)


def test_registry_order_and_gating():
    assert list(S.SAFE_TOOLS) == ["LS", "FileInfo", "Diff", "MultiEdit", "Data", "Git", "Calc", "DateTime",
                                  "Encode", "RegexTest", "TodoWrite"]
    assert [n for n, t in S.SAFE_TOOLS.items() if t.gated] == ["MultiEdit"]
    for t in S.SAFE_TOOLS.values():
        assert len(t.description) < 260


# ---------------------------------------------------------------- Calc

@pytest.mark.parametrize("expr,expected", [
    ("1 + 2 * 3", "7"), ("0.1 + 0.2", "0.3"), ("7 // 2", "3"), ("-7 % 3", "2"), ("2**-2", "0.25"),
    ("2**64/3", "18446744073709551616/3 ≈ 6148914691236517205.333333333333333"),
    ("sqrt(16/9)", "4/3 ≈ 1.333333333333333333333333333333333"), ("8**(1/3)", "2"), ("isqrt(17)", "4"),
    ("gcd(12, 18)", "6"), ("lcm(4, 6)", "12"), ("factorial(20)", "2432902008176640000"), ("comb(10, 3)", "120"),
    ("0xff + 0b1 + 0o10", "264"), ("1 < 2 <= 2", "True"), ("3 > 4", "False"), ("1e3", "1000"),
    ("round(2/3, 3)", "0.667"), ("floor(-2.5)", "-3"), ("abs(-3)", "3"), ("1 << 10", "1024"),
])
def test_calc_exact_results(expr, expected):
    assert calc(expr) == (True, expected)


def test_calc_floats_marked_approximate():
    ok, out = calc("sqrt(2) * pi")
    assert ok and out.startswith("≈ 4.44")
    ok, out = calc("log(8, 2)")
    assert ok and out.startswith("≈ 3")


@pytest.mark.parametrize("expr", [
    "(1).__class__", "__import__('os')", "open('x')", "x", "'a'", "[1][0]", "lambda: 1", "[i for i in (1,)]",
    "(1).real", "abs.__call__(1)", "f'{1}'", "True", "1 if 1 else 2", "exec('1')", "eval('1')", "(-8)**0.5",
    "1/0", "factorial(10**6)", "comb(10**6, 3)", "sqrt(-1)",
])
def test_calc_rejects_unsafe_or_invalid(expr):
    ok, out = calc(expr)
    assert not ok, out


@pytest.mark.parametrize("expr", ["9**9**9", "2**10**8", "10**10**10", "(2**60000)*(2**60000)", "1 << 10**9",
                                  "abs(" * 70 + "1" + ")" * 70, "-" * 900 + "1", "1+" * 600 + "1", "1e100000000"])
def test_calc_dos_caps_are_fast(expr):
    t = time.monotonic()
    ok, out = calc(expr)
    assert not ok, out
    assert time.monotonic() - t < 1.0


def test_calc_huge_but_allowed_int_is_summarised():
    ok, out = calc("10**5000")
    assert ok and "(5001 digits)" in out


def test_calc_bases_and_units():
    assert calc("255", to_base="hex") == (True, "0xff (decimal 255)")
    assert calc("hex(255)") == (True, "0xff (decimal 255)")
    assert calc("5", to_base="bin") == (True, "0b101 (decimal 5)")
    assert calc("35", to_base=36) == (True, "z (decimal 35)")
    assert not calc("1/2", to_base="hex")[0]
    assert calc("100", from_unit="C", to_unit="F") == (True, "212 F")
    assert calc("0", from_unit="K", to_unit="C") == (True, "-273.15 C")
    assert calc("1", from_unit="GiB", to_unit="MB") == (True, "1073.741824 MB")
    assert calc("1", from_unit="KiB", to_unit="KB") == (True, "1.024 KB")
    assert calc("1", from_unit="mi", to_unit="km") == (True, "1.609344 km")
    assert calc("2", from_unit="hours", to_unit="min") == (True, "120 min")
    assert calc("1", from_unit="lb", to_unit="g") == (True, "453.59237 g")
    ok, out = calc("1", from_unit="km", to_unit="kg")
    assert not ok and "cannot convert" in out


# ---------------------------------------------------------------- DateTime

def test_datetime_basics():
    ok, out = run("DateTime", {"tz": "UTC"}, ".")
    assert ok and "+00:00" in out and "Unix time" in out
    ok, out = run("DateTime", {"action": "convert", "datetime": "2026-10-07T12:00", "tz": "Europe/Berlin",
                               "to_tz": "America/New_York"}, ".")
    assert ok and "2026-10-07T06:00:00-04:00" in out
    ok, out = run("DateTime", {"action": "add", "datetime": "2026-01-31", "days": 30}, ".")
    assert ok and out.startswith("2026-03-02")
    ok, out = run("DateTime", {"action": "subtract", "datetime": "2026-01-01T00:00:00+00:00", "hours": 1}, ".")
    assert ok and out.startswith("2025-12-31T23:00:00+00:00")
    ok, out = run("DateTime", {"action": "diff", "datetime": "2026-01-01", "end": "2026-10-07"}, ".")
    assert ok and out.startswith("279 days")
    ok, out = run("DateTime", {"action": "diff", "datetime": "2026-01-01T00:00Z", "end": "2026-01-02T01:30Z"}, ".")
    assert ok and out.startswith("1d 1h 30m 0s")
    ok, out = run("DateTime", {"tz": "Mars/Base"}, ".")
    assert not ok and "unknown time zone" in out
    ok, out = run("DateTime", {"tz": "../../etc/passwd"}, ".")
    assert not ok and "unknown time zone" in out
    ok, out = run("DateTime", {"action": "add", "datetime": "9999-12-31", "days": 5}, ".")
    assert not ok and "out of range" in out


# ---------------------------------------------------------------- LS, FileInfo, Diff

@pytest.fixture
def tree(tmp_path):
    (tmp_path / ".gitignore").write_text("build/\n*.log\n!keep.log\n/top_only.txt\n")
    (tmp_path / "a.log").write_text("x")
    (tmp_path / "keep.log").write_text("y")
    (tmp_path / "top_only.txt").write_text("t")
    (tmp_path / "build").mkdir()
    (tmp_path / "build" / "out.bin").write_text("b")
    (tmp_path / "src" / "sub").mkdir(parents=True)
    (tmp_path / "src" / "m.py").write_text("print(1)\n")
    (tmp_path / "src" / "top_only.txt").write_text("not anchored here")
    (tmp_path / "src" / ".gitignore").write_text("*.tmp\n")
    (tmp_path / "src" / "x.tmp").write_text("t")
    (tmp_path / "src" / "sub" / "deep.txt").write_text("z")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "TINFOIL_API_KEY").write_text("sk-secret-value-1234567890\n")
    return tmp_path


def test_ls_gitignore_depth_and_keyfile(tree):
    ok, out = run("LS", {}, tree)
    assert ok
    assert "keep.log" in out and "a.log" not in out and "build" not in out and "x.tmp" not in out
    assert "top_only.txt" in out.split("src/")[1]  # anchored pattern only hides the root one
    assert out.count("top_only.txt") == 1
    assert "node_modules/  (not listed)" in out and "sub/  (not listed)" in out
    assert "TINFOIL_API_KEY  (API key file)" in out and "sk-secret" not in out
    assert "hidden by .gitignore" in out
    ok, out = run("LS", {"depth": 3}, tree)
    assert "deep.txt" in out
    ok, out = run("LS", {"show_ignored": True}, tree)
    assert "a.log" in out and "x.tmp" in out


def test_ls_parent_gitignore_applies_to_subdirectory(tree):
    (tree / ".git").mkdir()
    (tree / "src" / "debug.log").write_text("d")
    ok, out = run("LS", {"path": "src"}, tree)
    assert ok and "debug.log" not in out and "m.py" in out


def test_ls_entry_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "MAX_LS_ENTRIES", 10)
    for i in range(25):
        (tmp_path / f"f{i:02}.txt").write_text("x")
    ok, out = run("LS", {}, tmp_path)
    assert ok and "15 more entries not shown" in out


def test_fileinfo(tree):
    ok, out = run("FileInfo", {"path": "src/m.py"}, tree)
    assert ok and "size: 9 bytes" in out and "lines: 1" in out and "content: text, UTF-8" in out
    import hashlib
    assert hashlib.sha256(b"print(1)\n").hexdigest() in out
    (tree / "b.bin").write_bytes(b"\x00\x01\xff")
    ok, out = run("FileInfo", {"path": "b.bin"}, tree)
    assert ok and "content: binary" in out
    ok, out = run("FileInfo", {"path": "src"}, tree)
    assert ok and "type: directory" in out
    assert not run("FileInfo", {"path": "nope"}, tree)[0]


def test_diff(tree):
    (tree / "b.py").write_text("print(2)\n")
    ok, out = run("Diff", {"path": "src/m.py", "other_path": "b.py"}, tree)
    assert ok and "-print(1)" in out and "+print(2)" in out
    ok, out = run("Diff", {"path": "src/m.py", "text": "print(1)\n"}, tree)
    assert ok and out == "No differences."
    ok, out = run("Diff", {"path": "src/m.py", "text": "print(1)"}, tree)
    assert ok and "No newline at end of file" in out
    assert not run("Diff", {"path": "src/m.py"}, tree)[0]


# ---------------------------------------------------------------- key files everywhere

def test_key_files_refused_by_every_path_tool(tree):
    (tree / "link").symlink_to(tree / "TINFOIL_API_KEY")
    calls = [
        ("LS", {"path": "TINFOIL_API_KEY"}), ("FileInfo", {"path": "TINFOIL_API_KEY"}),
        ("FileInfo", {"path": "link"}), ("Diff", {"path": "TINFOIL_API_KEY", "text": "x"}),
        ("Diff", {"path": "src/m.py", "other_path": "TINFOIL_API_KEY"}), ("Diff", {"path": "link", "text": ""}),
        ("Data", {"path": "TINFOIL_API_KEY"}), ("Data", {"path": "link", "format": "csv"}),
        ("MultiEdit", {"path": "TINFOIL_API_KEY", "edits": [{"old_string": "sk", "new_string": "x"}]}),
        ("MultiEdit", {"path": "link", "edits": [{"old_string": "sk", "new_string": "x"}]}),
        ("Git", {"subcommand": "diff", "args": ["--", "TINFOIL_API_KEY"]}),
        ("Git", {"subcommand": "show", "args": ["HEAD:TINFOIL_API_KEY"]}),
        ("Git", {"subcommand": "log", "args": ["-p", "--", "link"]}),
        ("Git", {"subcommand": "blame", "args": ["LEFTOVER_API_KEY"]}),
    ]
    for name, args in calls:
        ok, out = run(name, args, tree)
        assert not ok, (name, args, out)
        assert "sk-secret" not in out
    assert (tree / "TINFOIL_API_KEY").read_text() == "sk-secret-value-1234567890\n"


# ---------------------------------------------------------------- Data

def test_data_json_queries():
    doc = json.dumps({"items": [{"name": "a", "n": 1}, {"name": "b"}], "k y": {"z": [1, 2, 3]}})
    assert run("Data", {"text": doc, "query": ".items[0].name"}, ".") == (True, '"a"')
    ok, out = run("Data", {"text": doc, "query": ".items[*].name"}, ".")
    assert ok and out.startswith("2 results") and json.loads(out.split("\n", 1)[1]) == ["a", "b"]
    ok, out = run("Data", {"text": doc, "query": '["k y"].z[-1]'}, ".")
    assert (ok, out) == (True, "3")
    ok, out = run("Data", {"text": doc, "query": '["k y"].z[1:]'}, ".")
    assert ok and json.loads(out) == [2, 3]
    ok, out = run("Data", {"text": doc, "query": "items[*].n"}, ".")
    assert ok and json.loads(out.split("\n", 1)[1]) == [1, None]
    ok, out = run("Data", {"text": doc, "query": ".missing"}, ".")
    assert not ok and "keys: items, k y" in out
    assert not run("Data", {"text": doc, "query": ".items[9]"}, ".")[0]
    assert not run("Data", {"text": doc, "query": ".items[?]"}, ".")[0]
    assert not run("Data", {"text": "[" * 100_000, "format": "json"}, ".")[0]


def test_data_toml_csv_and_no_yaml(tmp_path):
    (tmp_path / "p.toml").write_text('[project]\nname = "x"\ndeps = ["a", "b"]\n')
    assert run("Data", {"path": "p.toml", "query": ".project.deps[*]"}, tmp_path)[1].startswith("2 results")
    assert run("Data", {"text": "[tool]\nx = [1, 2]", "query": "tool.x[1]"}, ".") == (True, "2")
    (tmp_path / "t.csv").write_text("name,age\nann,30\nbob,41\n")
    assert run("Data", {"path": "t.csv", "query": ".[*].name"}, tmp_path)[1].endswith('"ann",\n  "bob"\n]')
    ok, out = run("Data", {"path": "t.csv", "header": False, "query": "[0]"}, tmp_path)
    assert ok and json.loads(out) == ["name", "age"]
    ok, out = run("Data", {"text": "a: 1", "format": "yaml"}, ".")
    assert not ok and "YAML is not supported" in out


# ---------------------------------------------------------------- Encode

@pytest.mark.parametrize("scheme", ["base64", "base64url", "hex", "url"])
def test_encode_round_trips(scheme):
    text = "héllo wörld/?&=+~ ✓"
    ok, enc = run("Encode", {"op": f"{scheme}_encode", "text": text}, ".")
    assert ok
    assert run("Encode", {"op": f"{scheme}_decode", "text": enc}, ".") == (True, text)


def test_encode_hashes_and_errors():
    assert run("Encode", {"op": "sha256", "text": "abc"}, ".")[1].startswith("ba7816bf")
    assert run("Encode", {"op": "md5", "text": ""}, ".")[1] == "d41d8cd98f00b204e9800998ecf8427e"
    assert run("Encode", {"op": "sha1", "text": "abc"}, ".")[1].startswith("a9993e36")
    assert run("Encode", {"op": "base64_decode", "text": "aGVsbG8"}, ".") == (True, "hello")
    assert "not UTF-8" in run("Encode", {"op": "hex_decode", "text": "ff00"}, ".")[1]
    assert not run("Encode", {"op": "base64_decode", "text": "!!!"}, ".")[0]
    assert not run("Encode", {"op": "rot13", "text": "x"}, ".")[0]


# ---------------------------------------------------------------- RegexTest

def test_regex_matches_and_groups():
    ok, out = run("RegexTest", {"pattern": r"(?P<w>\w)(\d)?", "text": "a1 b"}, ".")
    assert ok and out.startswith("2 matches")
    assert "[0:2] 'a1'" in out and "group 1 <w>: [0:1] 'a'" in out and "group 2: (no match)" in out
    assert run("RegexTest", {"pattern": "X", "text": "abc"}, ".") == (True, "No matches.")
    assert run("RegexTest", {"pattern": "B", "text": "abc", "flags": "i"}, ".")[1].startswith("1 match")
    assert "invalid regular expression" in run("RegexTest", {"pattern": "(", "text": "a"}, ".")[1]
    assert not run("RegexTest", {"pattern": "a", "text": "a", "flags": "q"}, ".")[0]
    assert not run("RegexTest", {"pattern": "a", "text": "a" * (S.MAX_REGEX_TEXT + 1)}, ".")[0]


def test_regex_catastrophic_backtracking_times_out():
    t = time.monotonic()
    ok, out = run("RegexTest", {"pattern": "(a+)+$", "text": "a" * 30 + "b"}, ".")
    assert not ok and "longer than" in out
    assert time.monotonic() - t < 3.5


def test_regex_worker_env_is_scrubbed(monkeypatch):
    monkeypatch.setenv("LEFTOVER_API_KEY", "sk-should-not-leak")
    monkeypatch.setenv("SOME_API_KEY", "x")
    monkeypatch.setenv("OTHER_SECRET", "y")
    seen = {}
    real = subprocess.Popen

    def spy(argv, **kw):
        seen.update(argv=argv, env=kw["env"])
        return real(argv, **kw)

    monkeypatch.setattr(S.subprocess, "Popen", spy)
    assert run("RegexTest", {"pattern": "a", "text": "a"}, ".")[0]
    assert seen["argv"][1:3] == ["-I", "-S"]
    assert not any("API_KEY" in k or k == "OTHER_SECRET" for k in seen["env"])


# ---------------------------------------------------------------- Git

FORBIDDEN = [
    ("diff", ["--output=/tmp/x"]), ("diff", ["--output", "/tmp/x"]), ("log", ["-o", "x"]), ("show", ["--output=x"]),
    ("diff", ["--out=x"]), ("diff", ["--ext-diff"]), ("diff", ["--textconv"]), ("log", ["--textconv"]),
    ("diff", ["--no-index", "/etc/passwd", "x"]), ("diff", ["-O/etc/passwd"]), ("log", ["--show-signature"]),
    ("log", ["--format=%G?"]), ("log", ["--pretty=%GS"]), ("log", ["-c", "core.pager=sh"]), ("log", ["-C"]),
    ("status", ["--exec=x"]), ("log", ["--exec=sh"]), ("log", ["--upload-pack=x"]), ("log", ["--config=x"]),
    ("status", ["--git-dir=/x"]), ("status", ["--work-tree=/x"]), ("rev-parse", ["--git-dir"]),
    ("diff", ["-C", "/tmp"]), ("show", ["--open-files-in-pager"]), ("blame", ["--contents", "x"]),
    ("blame", ["-S", "revs"]), ("blame", ["--ignore-revs-file=x"]), ("log", ["--stdin"]),
    ("branch", ["-d", "main"]), ("branch", ["-D", "main"]), ("branch", ["-m", "a", "b"]), ("branch", ["-M", "x"]),
    ("branch", ["-c", "x"]), ("branch", ["-C", "x"]), ("branch", ["--set-upstream-to=origin/x"]),
    ("branch", ["-u", "origin/x"]), ("branch", ["--unset-upstream"]), ("branch", ["--edit-description"]),
    ("branch", ["-f", "x"]), ("branch", ["--track", "x"]), ("branch", ["--show-current", "newbranch"]),
    ("ls-files", ["--exclude-from=x"]), ("ls-files", ["-X", "x"]), ("status", ["--porcelain", "-cfoo"]),
    ("fetch", []), ("push", []), ("config", ["x"]), ("checkout", ["x"]),
]


@pytest.mark.parametrize("sub,args", FORBIDDEN)
def test_git_rejects_unsafe_arguments(tmp_path, sub, args, monkeypatch):
    monkeypatch.setattr(S.subprocess, "Popen", lambda *a, **k: pytest.fail("git must not run"))
    ok, out = run("Git", {"subcommand": sub, "args": args}, tmp_path)
    assert not ok, out


def test_git_allowlist_accepts_common_reads(tmp_path):
    def v(sub, *a):
        return S.git_validate(sub, list(a), tmp_path)

    assert v("log", "--oneline", "-n", "5", "--", "src") == ["--oneline", "-n", "5", "--", "src"]
    assert v("log", "-5", "--stat", "--format=%h %s", "HEAD~3..HEAD")
    assert v("status", "-sb", "-uno")
    assert v("diff", "--cached", "-U5", "--stat=100", "HEAD")
    assert v("blame", "-L", "1,5", "f.py")
    assert v("branch", "-a", "-vv") == ["--list", "-a", "-vv"]
    assert v("branch", "feat*") == ["--list", "feat*"]  # a pattern, never a new branch
    assert v("branch", "--show-current") == ["--show-current"]
    assert v("rev-parse", "--abbrev-ref", "HEAD")
    assert v("ls-files", "-s", "--others", "--exclude-standard")


def test_git_hardened_argv_and_env(tmp_path, monkeypatch):
    monkeypatch.setenv("LEFTOVER_API_KEY", "sk-nope")
    monkeypatch.setenv("GIT_DIR", "/evil")
    monkeypatch.setenv("GIT_EXEC_PATH", "/evil")
    monkeypatch.setenv("GIT_EXTERNAL_DIFF", "/evil")
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    seen, calls = {}, []

    def fake(argv, **kw):  # the pre-flight calls (work tree, config, object types), then the command
        calls.append(argv[1 + len(S.GIT_HARDENING)])
        seen.update(argv=argv, **kw)
        if "rev-parse" in argv:
            return 0, f"true\n{tmp_path}\n".encode(), b""
        if "cat-file" in argv:
            return 0, b"commit\n", b""
        return 0, (b"" if "config" in argv else b"ok\n"), b""

    monkeypatch.setattr(S, "_run_proc", fake)
    monkeypatch.setattr(S, "_git_sandbox", lambda git, cwd, env: None)  # the argv as git gets it, unwrapped
    assert run("Git", {"subcommand": "diff", "args": ["HEAD"]}, tmp_path) == (True, "ok")
    assert calls == ["rev-parse", "rev-parse", "config", "ls-files", "cat-file", "diff"]
    argv, env = seen["argv"], seen["env"]
    assert os.path.isabs(argv[0]) and argv[1] == "--no-pager"
    for cfg in ("core.fsmonitor=false", f"core.hooksPath={os.devnull}", "diff.external=", "core.pager=cat",
                "protocol.allow=never", "log.showSignature=false", f"gpg.program={os.devnull}",
                f"gpg.ssh.program={os.devnull}", f"gpg.x509.program={os.devnull}"):
        assert argv[argv.index(cfg) - 1] == "-c"
    sub = argv.index("diff")
    assert argv[sub + 1:] == ["--no-ext-diff", "--no-textconv", "--no-color", "--ignore-submodules=all", "HEAD"]
    assert seen["cwd"] == tmp_path and seen["max_out"] == S.MAX_GIT_OUTPUT
    assert env["GIT_CONFIG_NOSYSTEM"] == "1" and env["GIT_CONFIG_GLOBAL"] == os.devnull
    assert env["GIT_TERMINAL_PROMPT"] == "0" and env["GIT_PAGER"] == "cat" and env["PAGER"] == "cat"
    assert env["GIT_OPTIONAL_LOCKS"] == "0" and env["GIT_ASKPASS"] == "" and env["GIT_ATTR_SOURCE"]
    for k in ("LEFTOVER_API_KEY", "GIT_DIR", "GIT_EXEC_PATH", "GIT_EXTERNAL_DIFF", "GIT_CONFIG_COUNT", "GIT_WORK_TREE"):
        assert k not in env
    run("Git", {"subcommand": "blame", "args": ["f"]}, tmp_path)
    assert "--no-textconv" in seen["argv"]


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_git_real_repo(tmp_path):
    def g(*a):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=tmp_path,
                              check=True, capture_output=True)

    g("init", "-q")
    (tmp_path / "a.py").write_text("x = 1\n")
    (tmp_path / "TINFOIL_API_KEY").write_text("sk-secret-value\n")
    (tmp_path / ".gitattributes").write_text("*.py filter=evil diff=evil\n")  # names drivers nobody defines
    g("add", "-A")
    g("commit", "-qm", "first commit")
    (tmp_path / "a.py").write_text("x = 2\n")
    ok, out = run("Git", {"subcommand": "status", "args": ["--short"]}, tmp_path)
    assert ok and "M a.py" in out
    ok, out = run("Git", {"subcommand": "log", "args": ["--oneline"]}, tmp_path)
    assert ok and "first commit" in out
    ok, out = run("Git", {"subcommand": "diff", "args": []}, tmp_path)
    assert ok and "+x = 2" in out
    ok, out = run("Git", {"subcommand": "show", "args": ["HEAD"]}, tmp_path)
    assert ok and "sk-secret" not in out and "[content of an API key file hidden]" in out
    ok, out = run("Git", {"subcommand": "ls-files", "args": ["-s"]}, tmp_path)
    assert ok and "<hash hidden> 0\tTINFOIL_API_KEY" in out
    ok, out = run("Git", {"subcommand": "branch", "args": ["newbranch"]}, tmp_path)
    assert ok
    assert "newbranch" not in subprocess.run(["git", "branch"], cwd=tmp_path, capture_output=True, text=True).stdout
    ok, out = run("Git", {"subcommand": "status", "args": "--short --branch"}, tmp_path)  # string args
    assert ok and "##" in out
    g("config", "filter.evil.clean", f"touch {tmp_path}/PWNED; cat")
    g("config", "diff.evil.textconv", f"touch {tmp_path}/PWNED; cat")
    for sub in ("status", "diff", "show"):
        ok, out = run("Git", {"subcommand": sub, "args": []}, tmp_path)
        assert not ok and "filter.evil.clean" in out
    assert not (tmp_path / "PWNED").exists()  # no clean filter or textconv ran


# ---------------------------------------------------------------- TodoWrite

def test_todo_validation_and_render():
    tl = S.TodoList()
    tool = S.make_todo_tool(tl)
    tools = {"TodoWrite": tool}
    todos = [{"content": "read code", "status": "completed"},
             {"content": "write tests", "status": "in_progress", "activeForm": "Writing tests"},
             {"content": "commit", "status": "pending"}]
    ok, out = run_tool("TodoWrite", {"todos": todos}, Path("."), tools)
    assert ok and out == "Todo list saved: 1/3 completed; step 2/3 in hand."
    assert tl.render() == "[x] read code\n[>] write tests\n[ ] commit"
    assert tl.current() == "write tests"  # an old activeForm is ignored
    ok, out = run_tool("TodoWrite", {"todos": json.dumps(todos[:1])}, Path("."), tools)  # JSON string form
    assert ok and tl.current() is None
    bad = [[{"content": "x", "status": "done"}], [{"content": "", "status": "pending"}], ["x"],
           [{"content": "a", "status": "in_progress"}, {"content": "b", "status": "in_progress"}]]
    for b in bad:
        assert not run_tool("TodoWrite", {"todos": b}, Path("."), tools)[0]
    assert tl.render() == "[x] read code"  # a rejected call leaves the list alone


def test_todo_thread_safety_smoke():
    tl = S.TodoList()
    errors = []

    def worker(i):
        try:
            for j in range(200):
                tl.replace([{"content": f"t{i}-{j}", "status": "in_progress"}, {"content": "x", "status": "pending"}])
                assert tl.render().count("\n") == 1
                assert tl.current().startswith("t")
        except Exception as e:  # noqa: BLE001 - collected and asserted on  # pragma: no cover
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and len(tl.items()) == 2


# ---------------------------------------------------------------- MultiEdit

def test_multiedit_success_and_mode_preserved(tmp_path):
    f = tmp_path / "m.py"
    f.write_text("a = 1\nb = 2\nb = 2\n")
    f.chmod(0o751)
    edits = [{"old_string": "a = 1", "new_string": "a = 10"},
             {"old_string": "b = 2", "new_string": "b = 3", "replace_all": True},
             {"old_string": "a = 10\n", "new_string": "a = 11\n"}]
    ok, out = run("MultiEdit", {"path": "m.py", "edits": edits}, tmp_path)
    assert ok and "3 edit(s), 4 replacement(s)" in out
    assert f.read_text() == "a = 11\nb = 3\nb = 3\n"
    assert stat.S_IMODE(f.stat().st_mode) == 0o751
    assert sorted(p.name for p in tmp_path.iterdir()) == ["m.py"]  # no temp file left behind


def test_multiedit_is_all_or_nothing(tmp_path):
    f = tmp_path / "m.py"
    f.write_text("x = 1\ny = 1\ny = 1\n")
    before = f.stat().st_mtime_ns
    cases = [
        [{"old_string": "x = 1", "new_string": "x = 2"}, {"old_string": "zzz", "new_string": "q"}],
        [{"old_string": "x = 1", "new_string": "x = 2"}, {"old_string": "y = 1", "new_string": "y = 2"}],
        [{"old_string": "x = 1", "new_string": "x = 1"}],
        [{"old_string": "", "new_string": "q"}],
        [{"old_string": "x = 1", "new_string": "x = 2"}, {"old_string": "x = 1", "new_string": "x = 3"}],
        ["not an edit"], [],
    ]
    for edits in cases:
        ok, out = run("MultiEdit", {"path": "m.py", "edits": edits}, tmp_path)
        assert not ok, edits
    assert f.read_text() == "x = 1\ny = 1\ny = 1\n" and f.stat().st_mtime_ns == before
    ok, out = run("MultiEdit", {"path": "m.py", "edits": cases[0]}, tmp_path)
    assert "edit 2: old_string not found" in out and "Nothing was written" in out
    ok, out = run("MultiEdit", {"path": "m.py", "edits": cases[1]}, tmp_path)
    assert "edit 2: old_string occurs 2 times" in out


def test_multiedit_writes_through_symlink(tmp_path):
    real = tmp_path / "real.txt"
    real.write_text("hello\n")
    (tmp_path / "ln.txt").symlink_to(real)
    ok, _ = run("MultiEdit", {"path": "ln.txt", "edits": [{"old_string": "hello", "new_string": "bye"}]}, tmp_path)
    assert ok and real.read_text() == "bye\n" and (tmp_path / "ln.txt").is_symlink()

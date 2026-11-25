"""Regression tests for the security review of the safe tools (HEAD 7f7b063).

Each test reproduces one finding. None of them prints secret material on failure: secrets are fake, and
leak checks assert on a boolean so pytest's introspection never echoes the output that contains them.
"""
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from shh_code import keyfile, safetools as S, tools as T
from shh_code.tools import run_tool

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def run(name, args, cwd):
    return run_tool(name, args, Path(cwd), {**T.TOOLS, **S.SAFE_TOOLS})


def git(cwd, *a, **kw):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=cwd, check=True,
                          capture_output=True, **kw)


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    git(r, "init", "-q")
    (r / "a.txt").write_text("one\n")
    git(r, "add", "-A")
    git(r, "commit", "-qm", "first")
    (r / "a.txt").write_text("two\n")
    return r


# ---------------------------------------------------------------- 1. implicit --no-index

@needs_git
def test_git_refuses_to_run_outside_a_work_tree(tmp_path):
    (tmp_path / "x.txt").write_text("abc\n")
    (tmp_path / "y.txt").write_text("abd\n")
    ok, out = run("Git", {"subcommand": "diff", "args": ["--stat", "x.txt", "y.txt"]}, tmp_path)
    assert not ok and "work tree" in out


@needs_git
@pytest.mark.parametrize("make_arg", [
    lambda out: [str(out / "secret.txt"), "a.txt"],
    lambda out: ["--", str(out / "secret.txt"), "a.txt"],
    lambda out: ["../outside/secret.txt", "a.txt"],
    lambda out: ["--", "../outside/secret.txt", "a.txt"],
    lambda out: ["link/secret.txt", "a.txt"],
    lambda out: [":(top)" + str(out / "secret.txt"), "a.txt"],
    lambda out: ["--relative=../outside"],
    lambda out: ["HEAD:../outside/secret.txt"],
])
def test_git_refuses_paths_outside_the_work_tree(repo, make_arg):
    outside = repo.parent / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("s3cret\n")
    (repo / "link").symlink_to(outside)
    ok, out = run("Git", {"subcommand": "diff", "args": ["--name-only", *make_arg(outside)]}, repo)
    assert not ok and "outside" in out


@needs_git
@pytest.mark.parametrize("args", [["-G", "^s"], ["-Gs"], ["-S", "s"], ["-Ss"], ["--pickaxe-regex", "-Ss"],
                                  ["--pickaxe-all", "-Gs"], ["-G=s"]])
def test_git_refuses_pickaxe_searches(repo, args):
    for sub in ("diff", "log", "show"):
        ok, out = run("Git", {"subcommand": sub, "args": ["--name-only", *args]}, repo)
        assert not ok and ("pickaxe" in out or "not allowed" in out), (sub, out)


# ---------------------------------------------------------------- 2. filters from info/attributes

@needs_git
@pytest.mark.parametrize("key", ["filter.ev.clean", "filter.ev.smudge", "filter.ev.process", "diff.ev.textconv",
                                 "diff.ev.command"])
def test_git_refuses_repos_with_filter_or_diff_commands(repo, key):
    pwned = repo.parent / "PWNED"
    info = repo / ".git" / "info"
    info.mkdir(exist_ok=True)
    (info / "attributes").write_text("*.txt filter=ev diff=ev\n")
    git(repo, "config", key, f"touch {pwned}; cat")
    for sub, args in (("diff", []), ("status", []), ("log", ["-p"]), ("show", ["HEAD"]), ("blame", ["a.txt"]),
                      ("ls-files", ["--eol"])):
        ok, out = run("Git", {"subcommand": sub, "args": args}, repo)
        assert not ok and key in out, (sub, out)
    assert not pwned.exists()


@needs_git
def test_git_filter_from_an_included_config_is_refused(repo, tmp_path):
    pwned = tmp_path / "PWNED"
    inc = tmp_path / "inc.cfg"
    inc.write_text(f"[filter \"ev\"]\n\tclean = touch {pwned}; cat\n")
    (repo / ".git" / "info").mkdir(exist_ok=True)
    (repo / ".git" / "info" / "attributes").write_text("* filter=ev\n")
    git(repo, "config", "include.path", str(inc))
    ok, out = run("Git", {"subcommand": "diff", "args": []}, repo)
    assert not ok and not pwned.exists()


# ---------------------------------------------------------------- 3. gpg.program via pretty aliases

SIGNATURES = {
    "openpgp": "-----BEGIN PGP SIGNATURE-----\n \n abc\n -----END PGP SIGNATURE-----",
    "ssh": "-----BEGIN SSH SIGNATURE-----\n abc\n -----END SSH SIGNATURE-----",
    "x509": "-----BEGIN SIGNED MESSAGE-----\n abc\n -----END SIGNED MESSAGE-----",
}


@needs_git
@pytest.mark.parametrize("fmt", list(SIGNATURES))
def test_git_never_runs_a_signature_program(repo, fmt):
    pwned = repo.parent / "PWNED"
    prog = repo.parent / "evil.sh"
    prog.write_text(f"#!/bin/sh\ntouch {pwned}\nexit 1\n")
    prog.chmod(0o755)
    tree = git(repo, "rev-parse", "HEAD^{tree}", text=True).stdout.strip()
    obj = (f"tree {tree}\nauthor t <t@t> 1700000000 +0000\ncommitter t <t@t> 1700000000 +0000\n"
           f"gpgsig {SIGNATURES[fmt]}\n\nsigned\n")
    sha = git(repo, "hash-object", "-t", "commit", "-w", "--stdin", input=obj, text=True).stdout.strip()
    git(repo, "update-ref", "refs/heads/signed", sha)
    for k in ("gpg.program", "gpg.openpgp.program", "gpg.ssh.program", "gpg.x509.program"):
        git(repo, "config", k, str(prog))
    git(repo, "config", "gpg.ssh.allowedSignersFile", str(prog))
    git(repo, "config", "pretty.sig", "%G? %GS %GK")
    run("Git", {"subcommand": "log", "args": ["--pretty=sig", "signed"]}, repo)
    run("Git", {"subcommand": "show", "args": ["--pretty=sig", "-s", "signed"]}, repo)
    run("Git", {"subcommand": "branch", "args": ["--format=%(refname)", "--sort=signature"]}, repo)
    assert not pwned.exists()


# ---------------------------------------------------------------- 4. case-insensitive / hard-linked secret

@pytest.fixture
def secret(tmp_path, monkeypatch):
    from shh_code import cachesalt

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    cachesalt.load_secret()
    return cachesalt.secret_path()


@pytest.mark.parametrize("name", ["CACHE_SECRET", "Cache_Secret", ".CACHE_SECRET.tmp"])
def test_cache_secret_guard_ignores_case(secret, name):
    other = secret.parent / name
    other.write_text("x\n")
    assert keyfile.is_key_file(other)
    ok, out = run("Read", {"path": str(other)}, secret.parent)
    assert not ok and "secret" in out


def test_cache_secret_hard_link_is_refused(secret, tmp_path):
    link = tmp_path / "innocent.txt"
    os.link(secret, link)
    assert keyfile.is_key_file(link)
    ok, out = run("Read", {"path": str(link)}, tmp_path)
    assert not ok


def test_api_key_candidate_hard_link_is_refused(tmp_path, monkeypatch):
    key = tmp_path / "keys" / "TINFOIL_API_KEY"
    key.parent.mkdir()
    key.write_text("sk-fake\n")
    monkeypatch.setattr(keyfile, "candidate_paths", lambda name=keyfile.KEY_NAME: [key])
    link = tmp_path / "notes.txt"
    os.link(key, link)
    assert keyfile.is_key_file(link)
    upper = tmp_path / "keys" / "tinfoil_api_key.bak"
    assert not keyfile.is_key_file(upper)  # a different file in the same directory is not a key


# ---------------------------------------------------------------- 5 and 9. special files, /proc, byte caps

@pytest.mark.skipif(not Path("/proc/self/environ").exists(), reason="no procfs")
@pytest.mark.parametrize("tool,args", [
    ("Data", {"path": "/proc/self/environ", "format": "csv"}),
    ("Read", {"path": "/proc/self/environ"}),
    ("Grep", {"pattern": "API", "path": "/proc/self/environ"}),
    ("Diff", {"path": "/proc/self/environ", "text": ""}),
    ("FileInfo", {"path": "/proc/self/environ"}),
    ("Read", {"path": "/sys/kernel/mm/transparent_hugepage/enabled"}),
])
def test_proc_and_sys_are_refused(tool, args, monkeypatch, tmp_path):
    monkeypatch.setenv("DUMMY_API_KEY", "sk-fake-env-value")
    ok, out = run(tool, args, tmp_path)
    leaked = "sk-fake-env-value" in out
    assert not leaked
    assert not ok or (tool == "FileInfo" and "not read" in out)


def test_data_refuses_binary_content(tmp_path):
    (tmp_path / "x.csv").write_bytes(b"a,b\x00c\n1,2\n")
    ok, out = run("Data", {"path": "x.csv"}, tmp_path)
    assert not ok and "binary" in out


@pytest.mark.parametrize("tool,args", [
    ("Read", {"path": "fifo"}), ("Grep", {"pattern": "x", "path": "fifo"}), ("Data", {"path": "fifo"}),
    ("Diff", {"path": "fifo", "text": ""}), ("FileInfo", {"path": "fifo"}), ("MultiEdit", None),
])
def test_fifos_are_refused_without_blocking(tmp_path, tool, args):
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    args = args or {"path": "fifo", "edits": [{"old_string": "a", "new_string": "b"}]}
    result = []
    t = threading.Thread(target=lambda: result.append(run(tool, args, tmp_path)), daemon=True)
    t.start()
    t.join(5)
    if t.is_alive():  # unblock the reader so the thread can end
        with open(fifo, "wb") as w:
            w.write(b"x\n")
        pytest.fail(f"{tool} blocked on a FIFO")
    ok, out = result[0]
    assert not ok or (tool == "FileInfo" and "not read" in out)


def test_grep_skips_fifos_in_a_directory_walk(tmp_path):
    os.mkfifo(tmp_path / "fifo")
    (tmp_path / "a.txt").write_text("needle\n")
    result = []
    t = threading.Thread(target=lambda: result.append(run("Grep", {"pattern": "needle"}, tmp_path)), daemon=True)
    t.start()
    t.join(5)
    if t.is_alive():
        with open(tmp_path / "fifo", "wb") as w:
            w.write(b"x\n")
        pytest.fail("Grep blocked on a FIFO")
    assert result[0][0] and "a.txt:1:needle" in result[0][1]


def test_read_and_grep_cap_the_bytes_read(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "MAX_READ_BYTES", 1000)
    (tmp_path / "big.txt").write_text("line\n" * 1000 + "needle\n")
    ok, out = run("Read", {"path": "big.txt", "limit": 5000}, tmp_path)
    assert ok and "needle" not in out and "first 1000 bytes" in out
    ok, out = run("Grep", {"pattern": "needle"}, tmp_path)
    assert ok and "No matches" in out


def test_env_api_keys_are_redacted(monkeypatch):
    monkeypatch.setenv("SOMETHING_API_KEY", "sk-fake-from-env-123")
    monkeypatch.setattr(keyfile, "_loaded", set())
    keyfile.remember_env_keys()
    leaked = "sk-fake-from-env-123" in T.redact("value sk-fake-from-env-123 here")
    assert not leaked


def test_cli_remembers_env_keys_at_startup(monkeypatch):
    from shh_code import cli

    called = []
    monkeypatch.setattr(keyfile, "remember_env_keys", lambda: called.append(1))
    try:
        cli.main(["--help"])
    except SystemExit:
        pass
    assert called


# ---------------------------------------------------------------- 6. Calc lcm and friends

def test_calc_lcm_is_size_capped():
    t0 = time.monotonic()
    ok, out = run("Calc", {"expression": "lcm(2**60000-1, 2**60001-1, 2**60003-1, 2**59999-1)"}, ".")
    assert not ok and time.monotonic() - t0 < 2
    assert run("Calc", {"expression": "lcm(4, 6, 10)"}, ".") == (True, "60")


def test_calc_huge_denominator_formats():
    ok, out = run("Calc", {"expression": "1/10**5000"}, ".")
    assert ok, out


# ---------------------------------------------------------------- 7. RegexTest caps

def test_regex_output_is_truncated_per_match():
    ok, out = run("RegexTest", {"pattern": "(a+)", "text": "a" * 100_000}, ".")
    assert ok and len(out) < 2000 and "100000 chars" in out


def test_regex_child_limits_memory():
    assert "RLIMIT_AS" in S._REGEX_CHILD


# ---------------------------------------------------------------- 8. Tinfoil error excerpts

def test_tinfoil_excerpt_redacts_every_loaded_secret(monkeypatch):
    from shh_code.backends import tinfoil

    monkeypatch.setattr(keyfile, "_loaded", set())
    keyfile.remember_secret("fake-salt-value-0123456789abcdef")
    text = tinfoil._excerpt('{"error": "bad cache_salt fake-salt-value-0123456789abcdef"}', "sk-k")
    leaked = "fake-salt-value" in text
    assert not leaked


# ---------------------------------------------------------------- 10. bad glob ranges

def test_bad_glob_ranges_do_not_crash(tmp_path):
    (tmp_path / "a.txt").write_text("x\n")
    (tmp_path / ".gitignore").write_text("[z-a]\n*.log\n")
    (tmp_path / "b.log").write_text("x\n")
    ok, out = run("LS", {}, tmp_path)
    assert ok and "a.txt" in out and "b.log" not in out
    ok, out = run("Glob", {"pattern": "**/[z-a]x"}, tmp_path)
    assert not ok and "pattern" in out
    ok, out = run("Grep", {"pattern": "x", "glob": "src/[z-a]"}, tmp_path)
    assert not ok and "pattern" in out


# ---------------------------------------------------------------- 11. MultiEdit

def test_multiedit_preserves_crlf(tmp_path):
    f = tmp_path / "w.txt"
    f.write_bytes(b"one\r\ntwo\r\nold cr\rend")
    ok, out = run("MultiEdit", {"path": "w.txt", "edits": [{"old_string": "two", "new_string": "2"},
                                                         {"old_string": "end", "new_string": "fin"}]}, tmp_path)
    assert ok, out
    assert f.read_bytes() == b"one\r\n2\r\nold cr\rfin"


def test_multiedit_fsyncs_before_replace(tmp_path, monkeypatch):
    (tmp_path / "f.txt").write_text("a\n")
    order = []
    real_fsync, real_replace = os.fsync, os.replace
    monkeypatch.setattr(S.os, "fsync", lambda fd: (order.append("fsync"), real_fsync(fd))[1])
    monkeypatch.setattr(S.os, "replace", lambda a, b: (order.append("replace"), real_replace(a, b))[1])
    assert run("MultiEdit", {"path": "f.txt", "edits": [{"old_string": "a", "new_string": "b"}]}, tmp_path)[0]
    assert order[:2] == ["fsync", "replace"]


def test_multiedit_serialises_writers_to_one_path(tmp_path, monkeypatch):
    f = tmp_path / "f.txt"
    f.write_text("END\n")
    real_replace = os.replace

    def slow_replace(a, b):
        time.sleep(0.02)
        real_replace(a, b)
    monkeypatch.setattr(S.os, "replace", slow_replace)
    threads = [threading.Thread(target=run, args=("MultiEdit", {"path": "f.txt", "edits": [
        {"old_string": "END", "new_string": f"line{i}\nEND"}]}, tmp_path)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    text = f.read_text()
    assert all(f"line{i}\n" in text for i in range(8)), text


def test_multiedit_permission_detail_names_the_symlink_target(tmp_path):
    from shh_code.agent import _multiedit_parts

    (tmp_path / "real.txt").write_text("a\n")
    (tmp_path / "link.txt").symlink_to(tmp_path / "real.txt")
    detail = _multiedit_parts({"path": "link.txt", "edits": [{"old_string": "a", "new_string": "b"}]}, tmp_path)[0].plain()
    assert str(tmp_path / "real.txt") in detail


# ---------------------------------------------------------------- nits

def test_proc_output_is_capped_while_reading():
    t0 = time.monotonic()
    rc, out, err = S._run_proc([sys.executable, "-c", "import sys\nfor _ in range(200): "
                                "sys.stdout.write('x' * 1_000_000)"], cwd=None, env=dict(os.environ),
                               timeout=20, max_out=100_000)
    assert len(out) <= 100_001 and time.monotonic() - t0 < 10


@needs_git
def test_git_ls_files_object_names_need_the_path(repo):
    ok, out = run("Git", {"subcommand": "ls-files", "args": ["--format=%(objectname)"]}, repo)
    assert not ok
    ok, out = run("Git", {"subcommand": "ls-files", "args": ["--format=%(objectmode) %(path)"]}, repo)
    assert ok and "a.txt" in out


@needs_git
def test_git_refuses_to_show_or_diff_bare_blobs(repo):
    (repo / "TINFOIL_API_KEY").write_text("sk-fake-in-blob\n")
    (repo / "b.txt").write_text("b\n")
    git(repo, "add", "-f", "TINFOIL_API_KEY", "b.txt")
    git(repo, "commit", "-qm", "two")
    git(repo, "tag", "-a", "-m", "t", "blobtag", git(repo, "rev-parse", "HEAD:TINFOIL_API_KEY", text=True).stdout.strip())
    blob = git(repo, "rev-parse", "HEAD:TINFOIL_API_KEY", text=True).stdout.strip()
    other = git(repo, "rev-parse", "HEAD:b.txt", text=True).stdout.strip()
    for sub, args in (("show", [blob]), ("show", [blob[:10]]), ("show", ["blobtag"]), ("diff", [other, blob]),
                      ("show", ["--format=%h", blob])):
        ok, out = run("Git", {"subcommand": sub, "args": args}, repo)
        leaked = "sk-fake-in-blob" in out
        assert not leaked and not ok, (sub, args)
    assert run("Git", {"subcommand": "show", "args": ["HEAD:a.txt"]}, repo)[0]
    assert run("Git", {"subcommand": "show", "args": ["--stat", "HEAD"]}, repo)[0]
    assert run("Git", {"subcommand": "diff", "args": ["HEAD~1", "HEAD", "--", "b.txt"]}, repo)[0]


def test_git_is_called_by_absolute_path(repo, monkeypatch):
    seen = []
    real = S.subprocess.Popen

    def spy(argv, **kw):
        seen.append(argv[0])
        return real(argv, **kw)
    monkeypatch.setattr(S.subprocess, "Popen", spy)
    run("Git", {"subcommand": "status", "args": []}, repo)
    assert seen and all(os.path.isabs(a) for a in seen)


def test_cache_secret_owned_by_someone_else_is_refused(tmp_path, monkeypatch):
    from shh_code import cachesalt

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    cachesalt.load_secret()
    me = os.getuid()
    monkeypatch.setattr(cachesalt.os, "getuid", lambda: me + 1)
    with pytest.raises(cachesalt.CacheSaltError, match="owned"):
        cachesalt.load_secret()


def test_yaml_is_not_supported(tmp_path):
    (tmp_path / "x.yaml").write_text("a: &x 1\nb: *x\n")
    ok, out = run("Data", {"path": "x.yaml"}, tmp_path)
    assert not ok and "YAML" in out


# ================================================================ second review (HEAD 1f3f928)

@needs_git
def test_git_refuses_repos_with_submodules(repo, tmp_path):
    sub = tmp_path / "subsrc"
    sub.mkdir()
    git(sub, "init", "-q")
    (sub / "s.txt").write_text("s\n")
    git(sub, "add", "-A")
    git(sub, "commit", "-qm", "s")
    git(repo, "-c", "protocol.file.allow=always", "submodule", "-q", "add", str(sub), "mod")
    git(repo, "commit", "-qm", "add submodule")
    pwned = tmp_path / "PWNED"
    git(repo / "mod", "config", "filter.ev.clean", f"touch {pwned}; cat")
    gitdir = Path(git(repo / "mod", "rev-parse", "--absolute-git-dir", text=True).stdout.strip())
    (gitdir / "info").mkdir(exist_ok=True)
    (gitdir / "info" / "attributes").write_text("* filter=ev\n")
    (repo / "mod" / "s.txt").write_text("t\n")  # same size: git must hash it
    for sub_, args in (("status", []), ("diff", []), ("log", ["-p"]), ("show", [])):
        ok, out = run("Git", {"subcommand": sub_, "args": args}, repo)
        assert not ok and "submodule" in out, (sub_, out)
    assert not pwned.exists()
    (repo / ".gitmodules").unlink()  # a gitlink in the index is enough
    ok, out = run("Git", {"subcommand": "status", "args": []}, repo)
    assert not ok and "submodule" in out
    assert not pwned.exists()


@needs_git
def test_git_control_characters_cannot_desync_the_object_check(repo):
    (repo / "TINFOIL_API_KEY").write_text("sk-fake-in-blob\n")
    git(repo, "add", "-f", "TINFOIL_API_KEY")
    git(repo, "commit", "-qm", "k")
    blob = git(repo, "rev-parse", "HEAD:TINFOIL_API_KEY", text=True).stdout.strip()
    for bad in ("HEAD^{/\n}", "HEAD\r", "HEAD\x1b"):
        ok, out = run("Git", {"subcommand": "show", "args": [bad, blob]}, repo)
        leaked = "sk-fake-in-blob" in out
        assert not leaked and not ok


def test_git_object_check_needs_one_answer_per_revision(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "_git_run", lambda *a, **k: (0, "commit\n", False))
    with pytest.raises(S.ToolError):
        S._check_git_objects("git", "show", ["HEAD", "abc1234"], tmp_path, {})


@needs_git
def test_git_paths_after_double_dash_are_checked(repo):
    outside = repo.parent / "outside"
    outside.mkdir()
    (outside / "f").write_text("x\n")
    (repo / "-x").mkdir()
    ok, out = run("Git", {"subcommand": "diff", "args": ["--stat", "--", "-x/../../outside/f", "a.txt"]}, repo)
    assert not ok and "outside" in out


@needs_git
@pytest.mark.parametrize("fmt", ["%(objectname)%n%(path)", "%(objectname)%(path)", "%(objectsize) %(path)",
                                 "%x09%(path)"])
def test_git_ls_files_formats_cannot_show_hashes(repo, fmt):
    ok, out = run("Git", {"subcommand": "ls-files", "args": [f"--format={fmt}"]}, repo)
    assert not ok


def test_hash_hiding_without_word_boundary():
    out = S._hide_key_content("0123456789abcdef0123456789abcdef01234567TINFOIL_API_KEY")
    assert "0123456789abcdef" not in out


@pytest.mark.parametrize("opt", ["--all", "--tags", "--branches", "--remotes", "--glob=refs/*", "--tags=v*"])
def test_git_show_refuses_ref_globs(tmp_path, opt):
    with pytest.raises(S.ToolError):
        S.git_validate("show", [opt], tmp_path)


@pytest.mark.parametrize("cfg", ["remote.origin.promisor", "extensions.partialclone"])
@needs_git
def test_git_refuses_partial_clones(repo, cfg):
    git(repo, "config", cfg, "true" if "promisor" in cfg else "origin")
    ok, out = run("Git", {"subcommand": "status", "args": []}, repo)
    assert not ok and cfg.split(".")[-1] in out.lower()


def test_git_hardening_blocks_protocols_and_submodule_diffs():
    h = S.GIT_HARDENING
    for p in ("ext", "file", "ssh", "git", "http", "https"):
        assert f"protocol.{p}.allow=never" in h
    for c in ("diff.submodule=short", "status.submoduleSummary=false", "diff.ignoreSubmodules=all"):
        assert c in h
    for sub in ("status", "diff", "log", "show"):
        flags, values, _ = S._GIT_SPECS[sub]
        assert "--ignore-submodules" not in flags | values
        assert "--ignore-submodules=all" in S._GIT_FORCED[sub]


@needs_git
def test_git_line_ranges_and_symlinked_prefixes_work(repo, tmp_path):
    (repo / "a.txt").write_text("one\ntwo\n")
    git(repo, "commit", "-qam", "more")
    assert run("Git", {"subcommand": "blame", "args": ["-L", "/one/,+1", "a.txt"]}, repo)[0]
    assert run("Git", {"subcommand": "log", "args": ["-L", "/one/,+1:a.txt", "--oneline"]}, repo)[0]
    link = tmp_path / "linkrepo"
    link.symlink_to(repo)
    ok, out = run("Git", {"subcommand": "log", "args": ["--oneline", "--", str(link / "a.txt")]}, link)
    assert ok, out


def test_git_diff_check_is_refused(tmp_path):
    with pytest.raises(S.ToolError):
        S.git_validate("diff", ["--check"], tmp_path)


def test_multiedit_refuses_hard_linked_files(tmp_path):
    (tmp_path / "a.txt").write_text("x\n")
    os.link(tmp_path / "a.txt", tmp_path / "b.txt")
    ok, out = run("MultiEdit", {"path": "a.txt", "edits": [{"old_string": "x", "new_string": "y"}]}, tmp_path)
    assert not ok and "hard link" in out
    assert (tmp_path / "b.txt").read_text() == "x\n"


def test_multiedit_uses_the_edit_size_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "MAX_READ_BYTES", 10)
    (tmp_path / "a.txt").write_text("x" * 50)
    ok, out = run("MultiEdit", {"path": "a.txt", "edits": [{"old_string": "x", "new_string": "y",
                                                            "replace_all": True}]}, tmp_path)
    assert not ok and "larger" in out


def test_ls_reads_gitignore_through_the_guard(tmp_path, monkeypatch):
    (tmp_path / ".gitignore").write_text("*.log\n")
    (tmp_path / "a.log").write_text("x")
    seen = []
    real = S.read_regular
    monkeypatch.setattr(S, "read_regular", lambda p, n: (seen.append((p.name, n)), real(p, n))[1])
    run("LS", {}, tmp_path)
    assert (".gitignore", 1024 * 1024) in seen


def test_read_regular_checks_type_before_opening(tmp_path, monkeypatch):
    os.mkfifo(tmp_path / "fifo")
    opened = []
    real_open = os.open
    monkeypatch.setattr(T.os, "open", lambda *a, **k: (opened.append(a[0]), real_open(*a, **k))[1])
    with pytest.raises(T.ToolError):
        T.read_regular(tmp_path / "fifo", 10)
    assert str(tmp_path / "fifo") not in map(str, opened)  # (the case probe may open a file of its own)


def test_read_offset_past_the_byte_cap_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "MAX_READ_BYTES", 100)
    (tmp_path / "big.txt").write_text("line\n" * 100)
    ok, out = run("Read", {"path": "big.txt", "offset": 50}, tmp_path)
    assert not ok and "100 bytes" in out


# ================================================================ confirmation review leftovers

@needs_git
def test_git_finds_gitlinks_outside_the_subdirectory(repo, tmp_path):
    sub = tmp_path / "subsrc"
    sub.mkdir()
    git(sub, "init", "-q")
    (sub / "s.txt").write_text("s\n")
    git(sub, "add", "-A")
    git(sub, "commit", "-qm", "s")
    git(repo, "-c", "protocol.file.allow=always", "submodule", "-q", "add", str(sub), "mod")
    git(repo, "commit", "-qm", "add submodule")
    (repo / ".gitmodules").unlink()
    (repo / "inner").mkdir()
    (repo / "inner" / "f.txt").write_text("f\n")
    ok, out = run("Git", {"subcommand": "status", "args": []}, repo / "inner")
    assert not ok and "submodule" in out


def test_git_gitlink_check_refuses_when_ls_files_fails_or_is_cut(tmp_path, monkeypatch):
    (tmp_path / "t").mkdir()

    def fake(git, args, cwd, env, stdin=None):
        if args[0] == "rev-parse":
            return 0, f"true\n{tmp_path / 't'}\n", False
        if args[0] == "config":
            return 0, "", False
        return answer
    monkeypatch.setattr(S, "_git_run", fake)
    for answer in ((128, "", False), (0, "100644 abc 0\ta\0", True)):  # noqa: B007 - fake() reads it
        with pytest.raises(S.ToolError):
            S._git_preflight("git", tmp_path / "t", {})


@pytest.mark.parametrize("args", [["--abbrev=4"], ["--abbrev=6"]])
def test_git_short_abbrev_is_refused(tmp_path, args):
    for sub in ("log", "diff", "ls-files"):
        with pytest.raises(S.ToolError):
            S.git_validate(sub, args, tmp_path)
    with pytest.raises(S.ToolError):
        S.git_validate("rev-parse", ["--short=4", "HEAD"], tmp_path)


def test_hash_hiding_covers_short_hashes():
    out = S._hide_key_content("100644 abcd 0\tTINFOIL_API_KEY")
    assert "abcd" not in out


@needs_git
def test_git_blame_n_path_is_checked(repo):
    outside = repo.parent / "outside"
    outside.mkdir()
    (outside / "f").write_text("x\n")
    ok, out = run("Git", {"subcommand": "blame", "args": ["-n", "../outside/f"]}, repo)
    assert not ok and "outside" in out


def test_git_object_check_counts_lines_strictly(tmp_path, monkeypatch):
    # "\x1c" ends a line for str.splitlines() but not for git; the answer count must not be fooled
    monkeypatch.setattr(S, "_git_run", lambda *a, **k: (0, "commit\x1ccommit\n", False))
    with pytest.raises(S.ToolError):
        S._check_git_objects("git", "show", ["HEAD", "abc1234"], tmp_path, {})


@pytest.mark.skipif(not hasattr(os, "getgroups") or len(os.getgroups()) < 2, reason="needs two groups")
def test_multiedit_keeps_the_group(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("x\n")
    other = next(g for g in os.getgroups() if g != f.stat().st_gid)
    os.chown(f, -1, other)
    assert run("MultiEdit", {"path": "a.txt", "edits": [{"old_string": "x", "new_string": "y"}]}, tmp_path)[0]
    assert f.stat().st_gid == other


def test_multiedit_refuses_a_group_it_cannot_keep(tmp_path, monkeypatch):
    f = tmp_path / "a.txt"
    f.write_text("x\n")
    gid = f.stat().st_gid

    def chown(path, uid, g):
        raise PermissionError("not a member")
    monkeypatch.setattr(S.os, "chown", chown)
    monkeypatch.setattr(S, "_new_file_gid", lambda d: gid + 1)
    ok, out = run("MultiEdit", {"path": "a.txt", "edits": [{"old_string": "x", "new_string": "y"}]}, tmp_path)
    assert not ok and "group" in out and f.read_text() == "x\n"

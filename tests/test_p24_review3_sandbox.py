"""Phase 24, third review (fix batch F4): the sandbox and the home directories. The password database's home gets
the start-up file protection and the broad-root rule too (Q3), stale sandbox caches must also be old (Q6), the
key-file look above the roots is bounded (Q7), and the real passwd_home() runs (Q8). Offline; the passwd home is
always a temporary directory, except in the one read-only call of the real function."""
import os
import time
from pathlib import Path

import pytest

from shh_code import paths, sandbox, scope, tools


@pytest.fixture(autouse=True)
def _fresh_scope_cache():
    scope.clear_cache()
    yield
    scope.clear_cache()


# ------------------------------------------------------------------------------------------- Q3

def test_passwd_home_start_up_files_stay_read_only(tmp_path, monkeypatch):
    pw = tmp_path / "pw-home"
    pw.mkdir()
    (pw / ".bashrc").write_text("# mine\n")
    monkeypatch.setattr(paths, "passwd_home", lambda: pw)
    home = Path(os.environ["HOME"])
    assert home != pw
    scan = sandbox.ProtectedScan.take([pw], home)
    assert str(pw / ".bashrc") in scan.ro_paths and str(pw / ".gitconfig") in scan.ro_paths
    assert str(pw / ".bashrc") in scan.snapshot  # a replaced one is reported
    assert str(home / ".bashrc") in scan.ro_paths  # $HOME's as before
    (pw / "new").write_text("evil\n")
    os.replace(pw / "new", pw / ".bashrc")  # a new inode, as an editor's save-by-rename gives
    assert any(".bashrc was replaced" in str(c) for c in scan.changes())


def test_passwd_home_is_a_broad_root(tmp_path, monkeypatch):
    from shh_code.cli import broad_root

    pw = tmp_path / "pw-home"
    (pw / "work").mkdir(parents=True)
    monkeypatch.setattr(paths, "passwd_home", lambda: pw)
    assert broad_root(pw) and broad_root(tmp_path) and not broad_root(pw / "work")
    monkeypatch.setattr(paths, "passwd_home", lambda: None)
    assert not broad_root(pw)


def test_add_dir_of_the_passwd_home_warns(tmp_path, monkeypatch):
    from shh_code import cli

    pw = tmp_path / "pw-home"
    pw.mkdir()
    monkeypatch.setattr(paths, "passwd_home", lambda: pw)
    work = tmp_path / "work"
    work.mkdir()
    warned = []
    ui = type("U", (), {"warn": lambda self, t: warned.append(t), "info": lambda self, t: None,
                        "line": lambda self, t: None})()
    ag = type("A", (), {"scope": scope.Scope([work]), "cwd": work})()
    cli._add_dir_command(str(pw), ag, ui)
    assert warned and "start-up files" in warned[0]


# ------------------------------------------------------------------------------------------- Q6

def test_a_fresh_cache_of_a_gone_pid_is_kept(tmp_path):
    import subprocess
    import sys

    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    fresh = tmp_path / f"{sandbox.CACHE_PREFIX}{gone.pid}-new"
    old = tmp_path / f"{sandbox.CACHE_PREFIX}{gone.pid}-old"
    fresh.mkdir()
    old.mkdir()
    long_ago = time.time() - sandbox.STALE_CACHE_AGE - 60
    os.utime(old, (long_ago, long_ago))
    assert sandbox.sweep_stale_caches(tmp_path) == 1
    assert fresh.exists() and not old.exists()
    assert sandbox.sweep_stale_caches(tmp_path, min_age=0, keep=[fresh.name]) == 0 and fresh.exists()
    assert sandbox.sweep_stale_caches(tmp_path, min_age=0) == 1 and not fresh.exists()


# ------------------------------------------------------------------------------------------- Q7

def test_the_look_above_the_roots_is_bounded(tmp_path, monkeypatch):
    above = tmp_path / "above"
    work = above / "work"
    work.mkdir(parents=True)
    for i in range(30):
        (work / f"f{i}.txt").write_text("x")  # a project larger than the limit
    (above / "OTHER_API_KEY").write_text("k")
    monkeypatch.setattr(tools, "_KEY_SCAN_LIMIT", 3)
    # the walk of the project used up its limit; the look above it has its own
    assert above / "OTHER_API_KEY" in tools._key_files_in([work])
    calls = []
    real = os.scandir

    def counting(d):
        calls.append(d)
        return real(d)

    monkeypatch.setattr(tools, "_KEY_SCAN_LIMIT", 0)
    monkeypatch.setattr(tools.os, "scandir", counting)
    assert above / "OTHER_API_KEY" not in tools._key_files_in([work])
    assert calls == []  # past the limit, no ancestor is listed at all


# ------------------------------------------------------------------------------------------- Q8

def test_the_real_passwd_home_reads_the_password_database():
    real = paths.passwd_home.real  # conftest keeps the original; it only asks pwd, nothing is read or written
    got = real()
    try:
        import pwd

        expected = pwd.getpwuid(os.getuid()).pw_dir
    except (ImportError, KeyError):
        assert got is None
        return
    if expected and os.path.isabs(expected) and os.path.normpath(expected) != "/":
        assert got == Path(expected)
    else:
        assert got is None

"""Phase 24, second review (fix batch F3): the Bash sandbox and the file tools. The password database's home
directory stays refused and hidden from Bash whatever $HOME says, so a run with a temporary HOME cannot reach the
real ~/.shh or ~/.ssh (P5); Bash's environment holds no keys, tokens or secrets; key files directly above the
project are hidden; and the sandbox caches of processes that were killed outright are swept (P16). The passwd
home is always a temporary directory here, never the real one. Offline, apart from the bubblewrap runs."""
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

from shh_code import paths, sandbox, scope
from shh_code.tools import BashRun, run_tool, sandbox_deny_paths

LIVE_OK, LIVE_WHY = sandbox.available() if sys.platform.startswith("linux") else (False, "Linux only")
live = pytest.mark.skipif(not LIVE_OK, reason=f"bubblewrap unusable here: {LIVE_WHY}")


@pytest.fixture
def var_tmp():
    """A directory outside /tmp: the sandbox's /tmp is private, so files under the host's /tmp prove nothing."""
    if not os.access("/var/tmp", os.W_OK):
        pytest.skip("/var/tmp is not writable")
    d = Path(tempfile.mkdtemp(prefix="shh-f3-", dir="/var/tmp"))
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


def fake_passwd_home(monkeypatch, d: Path) -> Path:
    """Point the password database's home at a temporary directory (never the real one) and fill a .shh there."""
    pw = d / "pw-home"
    for sub in ("keys", "sessions"):
        (pw / ".shh" / sub).mkdir(parents=True)
    (pw / ".shh" / "keys" / "session_key").write_text("REAL-SESSION-KEY")
    (pw / ".shh" / "settings.json").write_text('{"model": "real"}')
    (pw / ".ssh").mkdir()
    (pw / ".ssh" / "id_ed25519").write_text("REAL-SSH-KEY")
    monkeypatch.setattr(paths, "passwd_home", lambda: pw)
    scope.clear_cache()
    return pw


# ------------------------------------------------------------------------------------------- P5

def test_passwd_home_is_refused_whatever_home_says(tmp_path, monkeypatch):
    pw = fake_passwd_home(monkeypatch, tmp_path)
    assert Path(os.environ["HOME"]) != pw
    work = tmp_path / "work"
    work.mkdir()
    for target in (pw / ".shh" / "keys" / "session_key", pw / ".shh" / "settings.json",
                   pw / ".ssh" / "id_ed25519"):
        ok, out = run_tool("Read", {"path": str(target)}, work)
        assert not ok and "always-refused" in out and "REAL" not in out, target
    deny = {str(p) for p in sandbox_deny_paths(scope.Scope([work]))}
    assert {str(pw / ".shh"), str(pw / ".ssh")} <= deny
    # Seatbelt gets the same list
    profile, params = sandbox.seatbelt_profile(write_paths=[str(work)], deny_paths=sorted(deny), network=False)
    assert str(pw / ".shh") in params.values()


def test_the_same_home_adds_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "passwd_home", lambda: Path(os.environ["HOME"]))
    assert paths.other_homes() == []


def test_bash_names_of_the_passwd_home_shh_are_refused(tmp_path, monkeypatch):
    pw = fake_passwd_home(monkeypatch, tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    ok, out = run_tool("Bash", {"command": f"cat {pw}/.shh/keys/session_key"}, work)
    assert not ok and "refused" in out


@live
@pytest.mark.timeout(60)
def test_live_bwrap_cannot_read_the_passwd_home_shh_with_another_home(var_tmp, monkeypatch):
    home = var_tmp / "home"
    work = home / "work"
    work.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    pw = fake_passwd_home(monkeypatch, var_tmp)
    (pw / "readable.txt").write_text("the rest reads")
    sc = scope.Scope([work], home=str(home))
    access = scope.Access(sc, bash=BashRun(session=sandbox.BashSandbox()))
    # spelled so that the command-text check does not see it: only the sandbox stops it
    cmd = (f"p=\"{pw}/.s\"; p=\"${{p}}hh\"; cat \"$p/keys/session_key\"; cat \"$p/settings.json\"; "
           f"echo listed=$(ls -A \"$p\" | wc -l); q=\"{pw}/.ss\"; cat \"${{q}}h/id_ed25519\"; cat {pw}/readable.txt")
    ok, out = run_tool("Bash", {"command": cmd}, work, access=access)
    assert "sandboxed" in out, out
    assert "REAL-SESSION-KEY" not in out and '"real"' not in out and "REAL-SSH-KEY" not in out
    assert "listed=0" in out and "the rest reads" in out


@live
@pytest.mark.timeout(60)
def test_live_bash_environment_has_no_keys_or_tokens(var_tmp, monkeypatch):
    work = var_tmp / "work"
    work.mkdir()
    secrets = {"TINFOIL_API_KEY": "tk_live_fake_value_1", "GITHUB_TOKEN": "ghp_fake_value_2",
               "CLIENT_SECRET": "fake_value_3", "MY_SECRET_VALUE": "fake_value_4", "SECRET_THING": "fake_value_5"}
    for k, v in secrets.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("F3_PLAIN", "plain-ok")
    access = scope.Access(scope.Scope([work]), bash=BashRun(session=sandbox.BashSandbox()))
    ok, out = run_tool("Bash", {"command": "env"}, work, access=access)
    assert ok and "sandboxed" in out and "F3_PLAIN=plain-ok" in out
    for k, v in secrets.items():
        assert k not in out and v not in out, k


@live
@pytest.mark.timeout(60)
def test_live_a_key_file_beside_the_project_is_hidden(var_tmp):
    work = var_tmp / "checkout" / "sub"
    work.mkdir(parents=True)
    (var_tmp / "checkout" / "OTHER_API_KEY").write_text("sk-beside-the-project")
    (var_tmp / "checkout" / "notes.txt").write_text("notes read")
    access = scope.Access(scope.Scope([work]), bash=BashRun(session=sandbox.BashSandbox()))
    ok, out = run_tool("Bash", {"command": "cat ../OTHER_A* ../notes.txt"}, work, access=access)
    assert "sandboxed" in out and "sk-beside" not in out and "notes read" in out


# ------------------------------------------------------------------------------------------- P16

def test_stale_sandbox_caches_of_gone_processes_are_swept(tmp_path):
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    dead = tmp_path / f"{sandbox.CACHE_PREFIX}{gone.pid}-abc"
    mine = tmp_path / f"{sandbox.CACHE_PREFIX}{os.getpid()}-def"
    alive = tmp_path / f"{sandbox.CACHE_PREFIX}1-ghi"  # pid 1 always runs
    old_style = tmp_path / f"{sandbox.CACHE_PREFIX}x1y2z3"
    long_ago = time.time() - sandbox.STALE_CACHE_AGE - 60  # and unchanged for long enough (Q6 of the third review)
    for d in (dead, mine, alive, old_style):
        d.mkdir()
        os.utime(d, (long_ago, long_ago))
    assert sandbox.sweep_stale_caches(tmp_path) == 1
    assert not dead.exists() and mine.exists() and alive.exists() and old_style.exists()


def test_the_cache_name_carries_the_process_id(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox.tempfile, "tempdir", str(tmp_path))
    box = sandbox.BashSandbox()
    d = box.cache_dir()
    assert d.parent == tmp_path and d.name.startswith(f"{sandbox.CACHE_PREFIX}{os.getpid()}-")
    shutil.rmtree(d)

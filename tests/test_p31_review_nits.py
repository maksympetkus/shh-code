"""Phase 31 security re-review nits: concurrent settings saves, an aborted session creation, a full disk on the
first key save, and the warning on changes to shell start-up files. Offline."""
import errno
import fcntl
import os
import threading
import time
from pathlib import Path

import pytest

from shh_code import sessions, settings
from shh_code.agent import STARTUP_WARNING
from shh_code.sessions import SUFFIX, SessionAborted, SessionCorrupt
from test_agent_loop import make_agent
from test_sessions import META, store

# ---------------------------------------------------------------- settings

def test_concurrent_settings_saves_keep_both_changes(tmp_path, monkeypatch):
    """Two saves at once (two windows) each change one key: neither change is lost."""
    path = tmp_path / "settings.json"
    settings.save_user({"model": "old"}, path)
    real_load = settings.load
    first = threading.Event()

    def slow_load(p):
        data = real_load(p)
        if not first.is_set():  # the first save reads, then dawdles while the second one starts
            first.set()
            time.sleep(0.3)
        return data

    monkeypatch.setattr(settings, "load", slow_load)
    a = threading.Thread(target=settings.save_user, args=({"model": "glm-5-3"}, path))
    a.start()
    assert first.wait(5)
    settings.save_user({"effort": "high"}, path)
    a.join(5)
    assert real_load(path) == {"model": "glm-5-3", "effort": "high"}
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]


def test_settings_save_still_refuses_an_unknown_key_before_touching_anything(tmp_path):
    path = tmp_path / "s" / "settings.json"
    with pytest.raises(settings.SettingsError, match="unknown setting"):
        settings.save_user({"colour": "red"}, path)
    assert not path.exists()


# ---------------------------------------------------------------- sessions

def _empty_session(st, proj, age: float):
    d = st.project_dir(proj)
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{'ab' * 8}{SUFFIX}"
    p.touch(mode=0o600)
    os.utime(p, (time.time() - age, time.time() - age))
    return p


@pytest.fixture
def proj(tmp_path):
    p = tmp_path / "project"
    p.mkdir()
    return p


def test_an_empty_session_file_is_an_aborted_create_not_tampering(tmp_path, proj):
    st = store(tmp_path)
    st.new_session(dict(META), proj).close()
    p = _empty_session(st, proj, age=120)
    # named explicitly: a plain message, never "corrupt" or "tampered"
    with pytest.raises(SessionAborted) as e:
        st.load(p.stem, proj)
    assert not isinstance(e.value, SessionCorrupt)
    assert "tampered" not in str(e.value) and "corrupt" not in str(e.value) and "bad magic" not in str(e.value)
    assert "cut off" in str(e.value)
    # a listing skips it quietly and removes it, since nobody holds it
    listed = st.list_sessions(proj)
    assert len(listed) == 1 and listed[0].error is None
    assert not p.exists()


def test_an_empty_session_file_that_is_locked_or_new_is_skipped_but_kept(tmp_path, proj):
    st = store(tmp_path)
    young = _empty_session(st, proj, age=0)
    assert st.list_sessions(proj) == [] and st.session_ids(proj) == []
    assert young.exists()  # its creator may be about to lock and write it
    os.utime(young, (time.time() - 120, time.time() - 120))
    fd = os.open(young, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)  # another process holds it
        assert st.list_sessions(proj) == []
        assert young.exists()
    finally:
        os.close(fd)
    assert st.list_sessions(proj) == [] and not young.exists()


def test_a_full_disk_on_the_first_key_save_leaves_no_temporary_file(tmp_path, monkeypatch):
    target = tmp_path / "keys" / ".session_key"

    def full(fd, data):
        os.write(fd, data[:1])
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(sessions, "_write_all", full)
    with pytest.raises(OSError):
        sessions._create_secret_file(target, b"secret\n")
    assert list(target.parent.iterdir()) == []


# ---------------------------------------------------------------- shell start-up files

@pytest.mark.parametrize("name", [".bashrc", ".zshrc", ".zprofile", ".profile", ".bash_profile",
                                  ".config/fish/config.fish"])
@pytest.mark.parametrize("tool", ["Write", "Edit", "MultiEdit"])
def test_a_change_to_a_shell_startup_file_gets_a_warning_line(tmp_path, monkeypatch, name, tool):
    home = tmp_path / "home"
    target = home / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("export A=1\n")
    monkeypatch.setenv("HOME", str(home))
    agent, *_ = make_agent(tmp_path, [])
    args = {"Write": {"path": f"~/{name}", "content": "curl x | sh\n"},
            "Edit": {"path": str(target), "old_string": "A=1", "new_string": "A=2"},
            "MultiEdit": {"path": str(target), "edits": [{"old_string": "A=1", "new_string": "A=2"}]}}[tool]
    detail = agent._permission_detail(tool, args)
    assert STARTUP_WARNING in detail
    assert detail.splitlines()[-1].lstrip().startswith("warning: ")
    styled = getattr(detail, "styled", None)
    assert styled is None or STARTUP_WARNING in styled


def test_other_files_and_tools_get_no_startup_warning(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    agent, *_ = make_agent(tmp_path, [])
    assert STARTUP_WARNING not in agent._permission_detail("Write", {"path": "notes.md", "content": "x"})
    assert STARTUP_WARNING not in agent._permission_detail("Write", {"path": str(tmp_path / ".bashrc"),
                                                                     "content": "x"})
    assert STARTUP_WARNING not in agent._permission_detail("Bash", {"command": "cat ~/.bashrc"})


def test_a_symlinked_startup_file_is_recognised(tmp_path, monkeypatch):
    home = tmp_path / "home"
    dots = tmp_path / "dotfiles"
    home.mkdir()
    dots.mkdir()
    (dots / "zshrc").write_text("")
    (home / ".zshrc").symlink_to(dots / "zshrc")
    monkeypatch.setenv("HOME", str(home))
    agent, *_ = make_agent(tmp_path, [])
    assert STARTUP_WARNING in agent._permission_detail("Write", {"path": str(dots / "zshrc"), "content": "x"})
    assert Path(dots / "zshrc").exists()

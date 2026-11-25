"""Case-insensitive file systems are found by probing, not by the OS (campaign finding SBX01: a Mac folder
shared into a Linux VM ignores case, so ~/.NETRC reached ~/.netrc through bubblewrap's exact-name mask).

The probe itself runs for real on this machine's /tmp (case-sensitive here); everything that depends on it is
tested with the probe replaced. Set SHH_TEST_CASE_INSENSITIVE_DIR to a writable directory on a file system that
ignores case to also run bubblewrap against the real thing."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from shh_code import instructions, paths, sandbox, scope
from shh_code.sandbox import Mask, SandboxError, Shadow, any_case_regexes, bwrap_argv, case_shadows


@pytest.fixture(autouse=True)
def _fresh_cache():
    scope.clear_case_cache()
    yield
    scope.clear_case_cache()


def fold_under(monkeypatch, *dirs: Path) -> None:
    """Make the probe say that the file systems of `dirs` (and everything below) ignore case."""
    real = [os.path.realpath(d) for d in dirs]
    monkeypatch.setattr(scope, "probe_case_insensitive",
                        lambda d: any(d == r or d.startswith(r + "/") for r in real))
    scope.clear_case_cache()


# --- the probe ----------------------------------------------------------------------------------

def test_real_probe_on_this_tmp_is_case_sensitive(tmp_path):
    if sys.platform == "darwin":
        pytest.skip("macOS temporary directories are usually on a volume that ignores case")
    assert scope.probe_case_insensitive(str(tmp_path)) is False  # empty: the probe makes its own file
    (tmp_path / "Readme").write_text("x")
    assert scope.probe_case_insensitive(str(tmp_path)) is False  # an existing entry
    assert not list(tmp_path.glob(".shh-case-probe-*"))  # its own file is removed again


def test_two_spellings_of_one_file_read_as_case_insensitive(tmp_path):
    # what a file system that ignores case looks like to lstat: both spellings are the same entry
    (tmp_path / "Readme").write_text("x")
    os.link(tmp_path / "Readme", tmp_path / "rEADME")
    assert scope.probe_case_insensitive(str(tmp_path)) is True


def test_probe_that_cannot_run_fails_closed(tmp_path):
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o555)
    try:
        if os.access(locked, os.W_OK):
            pytest.skip("running as a user who can write anywhere")
        assert scope.probe_case_insensitive(str(locked)) is True
    finally:
        locked.chmod(0o755)


def test_answers_are_cached_and_missing_paths_use_the_nearest_directory(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(scope, "probe_case_insensitive", lambda d: calls.append(d) or True)
    assert scope.case_insensitive_at(tmp_path / "not" / "there")
    assert scope.case_insensitive_at(tmp_path)
    assert calls == [os.path.realpath(tmp_path)]


def test_platform_argument_keeps_the_os_rule():
    assert scope.default_case_insensitive("darwin") and not scope.default_case_insensitive("linux")


# --- file-tool refusals -------------------------------------------------------------------------

def test_scope_folds_where_the_home_ignores_case(tmp_path, monkeypatch):
    home, proj = tmp_path / "home", tmp_path / "proj"
    home.mkdir()
    proj.mkdir()
    fold_under(monkeypatch, home)
    sc = scope.Scope([proj], home=home)
    assert sc.case_insensitive
    assert sc.refused_reason(str(home / ".NETRC")) and sc.refused_reason(str(home / ".SSH" / "id_ed25519"))


def test_scope_stays_exact_on_a_case_sensitive_linux_fs(tmp_path, monkeypatch):
    if sys.platform == "darwin":
        pytest.skip("macOS temporary directories are usually on a volume that ignores case")
    home, proj = tmp_path / "home", tmp_path / "proj"
    home.mkdir()
    proj.mkdir()
    sc = scope.Scope([proj], home=home)
    assert not sc.case_insensitive  # the real probe
    assert sc.refused_reason(str(home / ".netrc")) and not sc.refused_reason(str(home / ".NETRC"))


def test_a_root_that_ignores_case_folds_the_scope(tmp_path, monkeypatch):
    home, proj = tmp_path / "home", tmp_path / "proj"
    home.mkdir()
    proj.mkdir()
    fold_under(monkeypatch, proj)
    assert scope.Scope([proj], home=home).case_insensitive


def test_shh_home_overlap_uses_the_probe(tmp_path, monkeypatch):
    monkeypatch.setattr(scope, "case_insensitive_at", lambda p: True)
    assert paths._case_insensitive()
    monkeypatch.setattr(scope, "case_insensitive_at", lambda p: False)
    assert not paths._case_insensitive()


# --- instruction files --------------------------------------------------------------------------

def test_instruction_file_in_another_case(tmp_path, monkeypatch):
    fold_under(monkeypatch, tmp_path)
    assert instructions.is_instruction_file("agents.MD", tmp_path)
    assert instructions.is_instruction_file("Shh.Local.md", tmp_path)
    if sys.platform != "darwin":
        monkeypatch.setattr(scope, "probe_case_insensitive", lambda d: False)
        scope.clear_case_cache()
        assert not instructions.is_instruction_file("agents.MD", tmp_path)
        assert instructions.is_instruction_file("AGENTS.md", tmp_path)


def test_sandbox_scan_finds_instruction_files_in_any_case_per_root(tmp_path, monkeypatch):
    folded, exact = tmp_path / "folded", tmp_path / "exact"
    for d in (folded, exact):
        d.mkdir()
        (d / "Agents.md").write_text("x")
        (d / "SHH.md").write_text("x")
    fold_under(monkeypatch, folded)
    _, found = sandbox._scan_roots([folded, exact])
    assert str(folded / "Agents.md") in found and str(folded / "SHH.md") in found
    assert str(exact / "SHH.md") in found and str(exact / "Agents.md") not in found


# --- bubblewrap ---------------------------------------------------------------------------------

def test_case_shadow_lists_the_other_entries(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True)
    (home / ".netrc").write_text("secret")
    (home / "notes.txt").write_text("x")
    (home / "link").symlink_to("notes.txt")
    fold_under(monkeypatch, home)
    shadows = case_shadows([Mask(str(home / ".netrc"), False), Mask(str(home / ".ssh"), True)], [])
    assert shadows == [Shadow(str(home), ((".ssh", "dir", ""), ("link", "link", "notes.txt"),
                                          ("notes.txt", "other", "")))]


def test_no_shadow_on_a_case_sensitive_fs_or_for_directories(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True)
    (home / ".netrc").write_text("secret")
    monkeypatch.setattr(scope, "probe_case_insensitive", lambda d: False)
    assert case_shadows([Mask(str(home / ".netrc"), False)], []) == []
    fold_under(monkeypatch, home)
    assert case_shadows([Mask(str(home / ".ssh"), True)], []) == []  # one dentry per directory: the mask holds


def test_refused_file_in_a_writable_case_insensitive_dir_refuses_the_command(tmp_path, monkeypatch):
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "DEMO_API_KEY").write_text("k")
    fold_under(monkeypatch, proj)
    with pytest.raises(SandboxError, match="ignores case.*Move it out of"):
        case_shadows([Mask(str(proj / "DEMO_API_KEY"), False)], [str(proj)])


def test_shadow_under_the_private_tmp_is_skipped(monkeypatch):
    monkeypatch.setattr(scope, "probe_case_insensitive", lambda d: True)
    assert case_shadows([Mask("/tmp/x/KEY_API_KEY", False)], [], hidden=["/tmp"]) == []


def test_bwrap_argv_replaces_the_directory_and_rebinds_by_exact_name():
    shadow = Shadow("/home/u", ((".ssh", "dir", ""), ("link", "link", "notes.txt"), ("notes.txt", "other", ""),
                                ("proj", "dir", "")))
    argv = bwrap_argv(["true"], cwd="/home/u/proj", rw_roots=["/home/u/proj"],
                      masks=[Mask("/home/u/.netrc", False), Mask("/home/u/.ssh", True)], network=False,
                      tmp_source="/var/tmp/t", empty_file="/var/tmp/empty", shadows=[shadow])
    s = " ".join(argv)
    tmpfs = s.index("--tmpfs /home/u ")
    assert tmpfs < s.index("--ro-bind /home/u/notes.txt /home/u/notes.txt")
    assert "--symlink notes.txt /home/u/link" in s
    # the writable root comes after the read-only rebind of the same directory, so it wins
    assert s.index("--ro-bind /home/u/proj /home/u/proj") < s.index("--bind /home/u/proj /home/u/proj")
    # the refused file is not rebound; the usual empty-file mask goes on top, and the tmpfs ends read-only
    assert "/home/u/.netrc /home/u/.netrc" not in s
    assert s.index("--ro-bind /var/tmp/empty /home/u/.netrc") < s.index("--remount-ro /home/u ") < s.index("--chdir")


# --- Seatbelt -----------------------------------------------------------------------------------

def test_seatbelt_refuses_any_spelling_of_paths_on_a_case_insensitive_volume():
    profile, params = sandbox.seatbelt_profile(write_paths=["/Users/u/p"], deny_paths=["/Users/u/.netrc"],
                                               network=False, any_case=["/Users/u/.netrc"])
    exact, below = any_case_regexes("/Users/u/.netrc")
    assert exact == "^/[uU][sS][eE][rR][sS]/[uU]/.[nN][eE][tT][rR][cC]$" and below == exact[:-1] + "/"
    assert f'(regex #"{exact}")' in profile and f'(regex #"{below}")' in profile
    assert "/Users/u/.netrc" in params.values()


@pytest.mark.parametrize("path", ['/a/b"c', "/a/b\\c", "/a/b]c", "/Users/josé/.netrc", "/a/(b)|c*"])
def test_any_case_regex_uses_a_fixed_alphabet(path):
    for r in any_case_regexes(path):
        assert set(r) <= set("^$/[]aAbBcCdDeEfFgGhHiIjJkKlLmMnNoOpPqQrRsStTuUvVwWxXyYzZ0123456789_-~,=@%: .+")


# --- the real thing, where a directory that ignores case is available ---------------------------------

def test_live_bwrap_hides_other_spellings_on_a_case_insensitive_fs(tmp_path):
    base = os.environ.get("SHH_TEST_CASE_INSENSITIVE_DIR")
    if not base or not sys.platform.startswith("linux"):
        pytest.skip("set SHH_TEST_CASE_INSENSITIVE_DIR to a directory on a file system that ignores case")
    ok, why = sandbox.available("linux")
    if not ok:
        pytest.skip(f"bubblewrap unusable here: {why}")
    home = Path(tempfile.mkdtemp(prefix="shh-ci-", dir=base))
    try:
        assert scope.probe_case_insensitive(str(home)), "the directory given does not ignore case"
        (home / ".netrc").write_text("NETRC-SECRET\n")
        (home / "notes.txt").write_text("readable\n")
        proj = Path(tempfile.mkdtemp(prefix="shh-ci-proj-", dir="/var/tmp"))
        plan = sandbox.wrap_command(["bash", "-c", 'cat ~/.NETRC ~/.Netrc ~/.netrc; cat ~/notes.txt'], cwd=proj,
                                    rw_roots=[proj], deny_paths=[home / ".netrc"], network=False, home=home,
                                    platform="linux", env={**os.environ, "HOME": str(home)})
        try:
            r = subprocess.run(plan.argv, env=plan.environ({**os.environ, "HOME": str(home)}), capture_output=True,
                               text=True, timeout=20)
        finally:
            plan.cleanup()
            shutil.rmtree(proj, ignore_errors=True)
        assert "NETRC-SECRET" not in r.stdout + r.stderr
        assert "readable" in r.stdout
    finally:
        shutil.rmtree(home, ignore_errors=True)

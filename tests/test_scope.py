"""App-level path scoping (scope.py) in the file tools: realpath checks against the allowed directories,
symlink and .. escapes, a path swapped after its check (TOCTOU), hard links, case folding on macOS, walk bounds
of Glob, Grep and LS, the Git tool's paths, the sandbox settings and the --add-dir and /add-dir plumbing."""
import argparse
import io
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from shh_code import scope, settings
from shh_code.safetools import SAFE_TOOLS
from shh_code.scope import Access, Scope
from shh_code.tools import TOOLS, ToolError, read_regular, run_tool
from shh_code.ui import UI

ALL = {**TOOLS, **SAFE_TOOLS}


@pytest.fixture
def tree(tmp_path):
    """proj/ (the project) and out/ (outside it), with links from inside to outside."""
    proj, out = tmp_path / "proj", tmp_path / "out"
    proj.mkdir()
    out.mkdir()
    (proj / "in.txt").write_text("inside\n")
    (out / "secret.txt").write_text("OUTSIDE-SECRET\n")
    (out / "sub").mkdir()
    (out / "sub" / "deep.txt").write_text("OUTSIDE-DEEP\n")
    (proj / "file_link.txt").symlink_to(out / "secret.txt")
    (proj / "dir_link").symlink_to(out)
    return proj, out


def run(name, args, cwd, access=None):
    return run_tool(name, args, cwd, ALL, access=access)


# ------------------------------------------------------------------ escapes


@pytest.mark.parametrize("path", ["file_link.txt", "dir_link/secret.txt", "dir_link/sub/deep.txt", "../out/secret.txt",
                                  "sub/../../out/secret.txt"])
@pytest.mark.parametrize("tool", ["Read", "FileInfo", "Data", "Diff"])
def test_reads_do_not_escape_the_project(tree, path, tool):
    proj, out = tree
    (proj / "sub").mkdir(exist_ok=True)
    args = {"path": path, "text": "x"} if tool == "Diff" else {"path": path, "format": "csv"} if tool == "Data" \
        else {"path": path}
    ok, text = run(tool, args, proj)
    assert not ok and "outside the directories this session may use" in text, text
    assert "OUTSIDE" not in text


@pytest.mark.parametrize("tool,args", [
    ("Write", {"path": "file_link.txt", "content": "pwned"}),
    ("Write", {"path": "dir_link/new.txt", "content": "pwned"}),
    ("Write", {"path": "../out/new.txt", "content": "pwned"}),
    ("Edit", {"path": "file_link.txt", "old_string": "OUTSIDE", "new_string": "pwned"}),
    ("MultiEdit", {"path": "dir_link/secret.txt", "edits": [{"old_string": "OUTSIDE", "new_string": "pwned"}]}),
])
def test_writes_do_not_escape_the_project(tree, tool, args):
    proj, out = tree
    ok, text = run(tool, args, proj)
    assert not ok and "outside the directories" in text
    assert (out / "secret.txt").read_text() == "OUTSIDE-SECRET\n"
    assert not (out / "new.txt").exists()


def test_diff_other_path_outside_is_refused(tree):
    proj, _ = tree
    ok, text = run("Diff", {"path": "in.txt", "other_path": "../out/secret.txt"}, proj)
    assert not ok and "outside" in text and "OUTSIDE" not in text


def test_inside_links_still_work(tree):
    proj, _ = tree
    (proj / "inner_link.txt").symlink_to(proj / "in.txt")
    assert run("Read", {"path": "inner_link.txt"}, proj) == (True, "     1\tinside")
    ok, text = run("Write", {"path": "inner_link.txt", "content": "new\n"}, proj)
    assert ok and (proj / "in.txt").read_text() == "new\n" and (proj / "inner_link.txt").is_symlink()


def test_a_grant_or_an_added_root_opens_the_outside_path(tree):
    proj, out = tree
    sc = Scope([proj])
    assert run("Read", {"path": "../out/secret.txt"}, proj, Access(sc))[0] is False
    once = Access(sc, ((out / "secret.txt", False),))
    assert run("Read", {"path": "../out/secret.txt"}, proj, once) == (True, "     1\tOUTSIDE-SECRET")
    assert run("Read", {"path": "../out/sub/deep.txt"}, proj, once)[0] is False  # a file grant is that file only
    sc.add_root(out)
    assert run("Read", {"path": "dir_link/sub/deep.txt"}, proj, Access(sc)) == (True, "     1\tOUTSIDE-DEEP")


def test_classify(tree, monkeypatch):
    proj, out = tree
    sc = Scope([proj])
    assert sc.classify(proj / "in.txt")[0] == "ok"
    assert sc.classify(proj / "missing" / "new.txt")[0] == "ok"
    state, real, _ = sc.classify(proj / "file_link.txt")
    assert state == "outside" and real == (out / "secret.txt").resolve()
    home = Path(os.environ["HOME"])
    (home / ".ssh").mkdir()
    state, real, reason = sc.classify(home / ".ssh" / "id_ed25519")
    assert state == "refused" and "SSH" in reason


# ------------------------------------------------------------------ TOCTOU


def test_a_file_swapped_for_a_symlink_after_the_check_is_not_opened(tree, monkeypatch):
    proj, out = tree
    target = proj / "in.txt"
    real_guard = scope.guard

    def guard_then_swap(path, **kw):
        result = real_guard(path, **kw)
        if Path(path) == target and not target.is_symlink():
            target.unlink()
            target.symlink_to(out / "secret.txt")
        return result

    monkeypatch.setattr(scope, "guard", guard_then_swap)
    ok, text = run("Read", {"path": "in.txt"}, proj)
    assert not ok and "OUTSIDE" not in text
    assert "symlink" in text or "outside" in text


def test_open_checked_does_not_follow_a_last_part_swapped_for_a_symlink(tree, monkeypatch):
    proj, out = tree
    target = proj / "in.txt"
    real_guard = scope.guard

    def guard_then_swap(path, **kw):
        result = real_guard(path, **kw)
        target.unlink()
        target.symlink_to(out / "secret.txt")
        return result

    monkeypatch.setattr(scope, "guard", guard_then_swap)
    with scope.using(Access(Scope([proj]))):
        with pytest.raises(ToolError, match="replaced by a symlink"):
            scope.open_checked(target, os.O_RDONLY)


def test_a_directory_swapped_for_a_symlink_after_the_check_is_caught_after_open(tree, monkeypatch):
    """O_NOFOLLOW only covers the last part of the path; the open file's real location is checked again."""
    proj, out = tree
    (proj / "sub").mkdir()
    (proj / "sub" / "secret.txt").write_text("harmless\n")
    swapped = []
    real_guard = scope.guard

    def guard_then_swap(path, **kw):
        result = real_guard(path, **kw)
        if not swapped and Path(path).name == "secret.txt":
            shutil.rmtree(proj / "sub")
            (proj / "sub").symlink_to(out)  # sub/secret.txt now leads to out/secret.txt
            swapped.append(True)
        return result

    monkeypatch.setattr(scope, "guard", guard_then_swap)
    with scope.using(Access(Scope([proj]))):
        with pytest.raises(ToolError) as e:
            fd, _ = scope.open_checked(proj / "sub" / "secret.txt", os.O_RDONLY)
            os.close(fd)
    assert "changed after it was checked" in str(e.value) or "outside" in str(e.value)


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd") and not hasattr(__import__("fcntl"), "F_GETPATH"),
                    reason="no way to ask the kernel where an open file is")
def test_fd_path_reports_the_real_location(tree):
    proj, out = tree
    fd = os.open(proj / "file_link.txt", os.O_RDONLY)
    try:
        assert scope.fd_path(fd) == os.path.realpath(out / "secret.txt")
    finally:
        os.close(fd)


def test_without_fd_path_the_inode_must_match(tree, monkeypatch):
    proj, _ = tree
    monkeypatch.setattr(scope, "fd_path", lambda fd: None)
    with scope.using(Access(Scope([proj]))):
        assert read_regular(proj / "in.txt", 100) == (b"inside\n", False)


# ------------------------------------------------------------------ hard links


def test_hard_link_to_a_refused_file_is_caught_by_inode(tmp_path):
    home = Path(os.environ["HOME"])
    (home / ".netrc").write_text("machine x login me password HUNTER2\n")
    proj = tmp_path / "proj"
    proj.mkdir()
    os.link(home / ".netrc", proj / "notes.txt")
    scope.clear_cache()
    ok, text = run("Read", {"path": "notes.txt"}, proj)
    assert not ok and "hard link" in text and "HUNTER2" not in text


def test_hard_link_one_level_inside_a_refused_directory_is_caught(tmp_path):
    home = Path(os.environ["HOME"])
    (home / ".ssh").mkdir()
    (home / ".ssh" / "id_ed25519").write_text("PRIVATE KEY\n")
    proj = tmp_path / "proj"
    proj.mkdir()
    os.link(home / ".ssh" / "id_ed25519", proj / "x")
    scope.clear_cache()
    ok, text = run("Read", {"path": "x"}, proj)
    assert not ok and "PRIVATE" not in text


def test_hard_link_deeper_inside_a_refused_directory_is_not_detected(tmp_path):
    """Documented limit (scope.py): a path check cannot see where a hard link's other names are; only the
    refused files and the files directly inside refused directories are compared by inode."""
    home = Path(os.environ["HOME"])
    profile = home / ".mozilla" / "firefox" / "abc.default"
    profile.mkdir(parents=True)
    (profile / "cookies.txt").write_text("COOKIE\n")
    proj = tmp_path / "proj"
    proj.mkdir()
    os.link(profile / "cookies.txt", proj / "c.txt")
    scope.clear_cache()
    assert run("Read", {"path": "c.txt"}, proj) == (True, "     1\tCOOKIE")
    # the refused path itself stays refused
    ok, _ = run("Read", {"path": str(profile / "cookies.txt")}, proj, Access(Scope([proj, home])))
    assert not ok


# ------------------------------------------------------------------ case folding (macOS)


def test_case_insensitive_compare_is_injectable(tmp_path):
    proj = tmp_path / "Proj"
    proj.mkdir()
    folded = Scope([proj], case_insensitive=True)
    exact = Scope([proj], case_insensitive=False)
    other_case = tmp_path / "PROJ" / "x.txt"  # the same directory on a case-insensitive file system
    assert folded.contains(str(other_case)) and not exact.contains(str(other_case))
    home = os.environ["HOME"]
    assert folded.refused_reason(f"{home}/.SSH/id_rsa") is not None
    assert exact.refused_reason(f"{home}/.SSH/id_rsa") is None
    assert folded.refused_reason(f"{home}/Library/keychains/login.keychain-db") is None  # a Linux-table scope
    mac = Scope([proj], platform="darwin")
    assert mac.case_insensitive
    assert mac.refused_reason(f"{home}/library/KEYCHAINS/login.keychain-db") == "keychain"


def test_macos_folds_unicode_normalisation_too(tmp_path):
    proj = tmp_path / "café"  # NFC
    sc = Scope([proj], case_insensitive=True)
    assert sc.contains(str(tmp_path / "café" / "x"))  # NFD spelling of the same name


def test_platform_default():
    assert scope.default_case_insensitive("darwin") and not scope.default_case_insensitive("linux")


# ------------------------------------------------------------------ walks


def test_glob_and_grep_stay_inside_and_say_what_they_skipped(tree):
    proj, _ = tree
    ok, text = run("Glob", {"pattern": "**/*"}, proj)
    assert ok and "in.txt" in text and "secret" not in text and "deep" not in text
    assert "skipped" in text  # file_link.txt
    ok, text = run("Grep", {"pattern": "OUTSIDE"}, proj)
    assert ok and "No matches" in text and "OUTSIDE-" not in text
    ok, text = run("Grep", {"pattern": "OUTSIDE", "path": "dir_link"}, proj)
    assert not ok and "outside" in text


def test_ls_does_not_descend_symlinked_directories(tree):
    proj, _ = tree
    ok, text = run("LS", {"depth": 4}, proj)
    assert ok and "dir_link@ ->" in text and "deep.txt" not in text and "secret.txt" not in text.replace(
        "file_link.txt@ -> " + str(tree[1] / "secret.txt"), "")


def test_glob_pattern_that_climbs_out_is_a_path_outside(tree):
    proj, out = tree
    ok, text = run("Glob", {"pattern": "../out/*.txt"}, proj)
    assert not ok and str(out) in text and "outside" in text
    granted = Access(Scope([proj]), ((out.resolve(), True),))
    ok, text = run("Glob", {"pattern": "../out/*.txt"}, proj, granted)
    assert ok and "secret.txt" in text
    assert scope.split_glob("../out/**/*.py") == ("../out", "**/*.py")
    assert scope.split_glob("src/**/*.py") == ("", "src/**/*.py")
    assert scope.split_glob("*/../x") == ("", "*/../x")


def test_walks_inside_an_allowed_home_skip_refused_directories(tmp_path):
    home = Path(os.environ["HOME"])
    (home / ".ssh").mkdir()
    (home / ".ssh" / "id_rsa").write_text("PRIVATE KEY\n")
    (home / ".bash_history").write_text("export TOKEN=abc\n")
    (home / "notes.txt").write_text("PRIVATE notes\n")
    acc = Access(Scope([home]))
    ok, text = run("Glob", {"pattern": "**/*"}, home, acc)
    assert ok and "notes.txt" in text and "id_rsa" not in text and "bash_history" not in text
    ok, text = run("Grep", {"pattern": "PRIVATE|TOKEN"}, home, acc)
    assert ok and "notes.txt" in text and "id_rsa" not in text and "TOKEN" not in text
    ok, text = run("LS", {"show_ignored": True}, home, acc)
    assert ok and ".ssh/  (always refused: not listed)" in text and "id_rsa" not in text
    assert ".bash_history  (always refused: not listed)" in text


# ------------------------------------------------------------------ Git


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_git_reads_only_inside_the_allowed_directories(tmp_path):
    repo = tmp_path / "repo"
    sub = repo / "sub"
    sub.mkdir(parents=True)
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    subprocess.run(["git", "init", "-q", str(repo)], check=True, env=env)
    (sub / "a.txt").write_text("a\n")
    (repo / "top.txt").write_text("top\n")
    # the project is the repository: fine
    ok, text = run("Git", {"subcommand": "status", "args": ["--short"]}, repo)
    assert ok, text
    # the project is a subdirectory: the work tree's top (and so status of the whole tree) is outside
    ok, text = run("Git", {"subcommand": "status", "args": ["--short"]}, sub)
    assert not ok and "outside the directories" in text
    targets = scope.call_targets("Git", {"subcommand": "diff", "args": ["--", "../top.txt"]}, sub)
    assert repo in [t.path for t in targets] and sub / "../top.txt" in [t.path for t in targets]
    ok, text = run("Git", {"subcommand": "status", "args": []}, sub, Access(Scope([sub]), ((repo, True),)))
    assert ok, text


# ------------------------------------------------------------------ settings


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def test_sandbox_settings_defaults_and_user_values(tmp_path):
    sb = settings.sandbox_settings(tmp_path)
    assert sb.enabled is True and sb.network_default is False and sb.additional_dirs == () and sb.refused_paths == ()
    write_json(settings.user_path(), {"sandbox": {"enabled": False, "network_default": True,
                                                  "additional_dirs": ["~/lib", "/opt/x"],
                                                  "refused_paths": ["~/private", "/srv/keys/*.pem"]}})
    sb = settings.sandbox_settings(tmp_path)
    assert (sb.enabled, sb.network_default) == (False, True)
    assert sb.additional_dirs == ("~/lib", "/opt/x") and sb.refused_paths == ("~/private", "/srv/keys/*.pem")


def test_project_settings_can_only_add_refused_paths(tmp_path):
    write_json(settings.project_path(tmp_path), {"sandbox": {"enabled": False, "network_default": True,
                                                             "additional_dirs": ["/"],
                                                             "refused_paths": ["~/project-says-no"]}})
    sb = settings.sandbox_settings(tmp_path)
    assert sb.enabled is True and sb.network_default is False and sb.additional_dirs == ()
    assert sb.refused_paths == ("~/project-says-no",)


@pytest.mark.parametrize("bad", [{"enabled": "yes"}, {"network_default": 1}, {"additional_dirs": "~/x"},
                                 {"additional_dirs": ["relative/dir"]}, {"refused_paths": ["relative"]},
                                 {"refused_paths": ["/a/*/b"]}, {"refused_paths": [3]}, []])
def test_bad_sandbox_settings_are_errors(bad):
    write_json(settings.user_path(), {"sandbox": bad})
    with pytest.raises(settings.SettingsError):
        settings.sandbox_settings(None)


def test_settings_cannot_remove_a_built_in_refused_path(tmp_path):
    """There is no key that takes an entry away: an empty list, or one naming ~/.ssh, leaves ~/.ssh refused."""
    write_json(settings.user_path(), {"sandbox": {"refused_paths": [], "allowed_paths": ["~/.ssh"],
                                                  "additional_dirs": ["~/.ssh"]}})
    sb = settings.sandbox_settings(None)
    home = os.environ["HOME"]
    sc = Scope([tmp_path, os.path.join(home, ".ssh")], extra_refused=sb.refused_paths)
    assert sc.refused_reason(os.path.join(home, ".ssh", "id_rsa"))
    extra = Scope([tmp_path], extra_refused=["~/private"])
    assert extra.refused_reason(os.path.join(home, "private", "x")) == scope.SETTINGS_REASON


# ------------------------------------------------------------------ --add-dir, sandbox.additional_dirs, /add-dir


def cli_ui():
    out = io.StringIO()
    return UI(out=out, err=out, color=False), out


def test_build_scope_from_flags_and_settings(tmp_path, monkeypatch):
    from shh_code import cli

    proj, lib, other = tmp_path / "proj", tmp_path / "lib", tmp_path / "other"
    for d in (proj, lib, other):
        d.mkdir()
    monkeypatch.chdir(proj)
    write_json(settings.user_path(), {"sandbox": {"additional_dirs": [str(other), str(tmp_path / "missing")],
                                                  "refused_paths": ["~/nope"]}})
    ui, out = cli_ui()
    sc = cli._build_scope(argparse.Namespace(add_dir=[str(lib)]), ui, cli.CODE)
    assert list(sc.roots) == [proj.resolve(), lib.resolve(), other.resolve()]
    assert "missing is not a directory; skipped" in out.getvalue()
    assert sc.extra_refused == ("~/nope",)
    ui, out = cli_ui()
    assert cli._build_scope(argparse.Namespace(add_dir=[str(tmp_path / "missing")]), ui, cli.CODE) == cli.EXIT_USAGE
    home = Path(os.environ["HOME"])
    (home / ".aws").mkdir()
    ui, out = cli_ui()
    assert cli._build_scope(argparse.Namespace(add_dir=[str(home / ".aws")]), ui, cli.CODE) == cli.EXIT_USAGE
    assert "always-refused" in out.getvalue()


def test_add_dir_flag_is_parsed():
    from shh_code import cli

    assert cli.build_parser().parse_args(["--add-dir", "/a", "--add-dir", "~/b"]).add_dir == ["/a", "~/b"]
    assert cli.build_parser().parse_args([]).add_dir == []


def test_add_dir_command(tmp_path):
    from shh_code import cli

    proj, lib = tmp_path / "proj", tmp_path / "lib"
    proj.mkdir()
    lib.mkdir()

    class A:
        cwd = proj
        scope = Scope([proj])

    agent = A()
    ui, out = cli_ui()
    cli._add_dir_command("", agent, ui)
    assert str(proj) in out.getvalue()
    cli._add_dir_command("../lib", agent, ui)
    assert agent.scope.contains(str(lib.resolve())) and "Added" in out.getvalue()
    cli._add_dir_command(str(lib), agent, ui)
    assert "already allowed" in out.getvalue()
    cli._add_dir_command(str(tmp_path / "nope"), agent, ui)
    assert "is not a directory" in out.getvalue()
    home = Path(os.environ["HOME"])
    (home / ".gnupg").mkdir()
    cli._add_dir_command(str(home / ".gnupg"), agent, ui)
    assert "always-refused" in out.getvalue() and not agent.scope.contains(str(home / ".gnupg"))

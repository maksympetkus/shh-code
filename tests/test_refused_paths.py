"""The always-refused table (scope.REFUSED) for Linux and macOS with a fake HOME: every entry is refused, by
itself and below it, inside an allowed directory and after its directory was approved; refused_paths() lists
it for the Bash sandbox; shh-code's own directories and key files are part of it."""
import os
from pathlib import Path

import pytest

from shh_code import scope
from shh_code.paths import cache_dir, shh_home
from shh_code.safetools import SAFE_TOOLS
from shh_code.scope import DARWIN, LINUX, REFUSED, Access, Scope
from shh_code.tools import TOOLS, run_tool

ALL = {**TOOLS, **SAFE_TOOLS}


def concrete(pattern: str, home: str) -> str:
    """A path the entry covers: the pattern with ~ expanded and a glob filled in."""
    p = scope._expand(pattern, home)
    return p.replace("*", "rsa") if "*" in p else p


def entries(platform):
    return [e for e in REFUSED if e.os in (scope.ANY, platform)]


@pytest.mark.parametrize("platform", [LINUX, DARWIN])
def test_every_entry_is_refused_itself_and_below(platform, tmp_path):
    home = str(tmp_path / "fakehome")
    sc = Scope([home, "/"], home=home, platform=platform)  # everything allowed: refusal must still win
    for e in entries(platform):
        p = concrete(e.pattern, home)
        assert sc.refused_reason(p) == e.reason, (platform, e)
        assert sc.refused_reason(p + "/inside/file") == e.reason, (platform, e)
        assert sc.classify(p)[0] == "refused"


@pytest.mark.parametrize("platform", [LINUX, DARWIN])
def test_entries_of_the_other_os_do_not_apply(platform, tmp_path):
    home = str(tmp_path / "fakehome")
    sc = Scope([home], home=home, platform=platform, case_insensitive=False)
    other = DARWIN if platform == LINUX else LINUX
    mine = {concrete(e.pattern, home) for e in entries(platform)}
    for e in REFUSED:
        p = concrete(e.pattern, home)
        if e.os == other and p not in mine:
            assert sc.refused_reason(p) is None, (platform, e)


def test_table_covers_what_the_decision_names():
    pats = {(e.pattern, e.os) for e in REFUSED}
    for p in ["~/.ssh", "~/.gnupg", "~/.aws", "~/.azure", "~/.config/gcloud", "~/.kube", "~/.docker/config.json",
              "~/.netrc", "~/.pgpass", "~/.git-credentials", "~/.npmrc", "~/.pypirc", "~/.config/gh/hosts.yml",
              "~/.bash_history", "~/.zsh_history", "~/.zhistory", "~/.local/share/fish/fish_history",
              "~/.python_history", "~/.psql_history", "~/.mysql_history", "~/.node_repl_history", "~/.lesshst"]:
        assert (p, scope.ANY) in pats, p
    for p in ["~/.config/google-chrome", "~/.config/chromium", "~/.config/BraveSoftware", "~/.config/microsoft-edge",
              "~/.mozilla", "~/snap/firefox", "~/snap/chromium", "~/.config/1Password", "~/.config/Bitwarden",
              "/etc/shadow", "/etc/gshadow", "/etc/sudoers", "/etc/sudoers.d", "/etc/ssh/ssh_host_*_key"]:
        assert (p, LINUX) in pats, p
    for p in ["~/Library/Keychains", "~/Library/Application Support/Google/Chrome",
              "~/Library/Application Support/Chromium", "~/Library/Application Support/Firefox",
              "~/Library/Application Support/BraveSoftware", "~/Library/Application Support/Microsoft Edge",
              "~/Library/Safari", "~/Library/Cookies", "~/Library/Application Support/1Password",
              "~/Library/Application Support/Bitwarden", "/private/etc/sudoers", "/private/etc/master.passwd",
              "/private/etc/ssh/ssh_host_*_key"]:
        assert (p, DARWIN) in pats, p
    assert all(e.reason for e in REFUSED)


def test_shh_code_directories_and_key_files_are_refused(tmp_path):
    sc = Scope([tmp_path, "/"])
    for d in (shh_home(), cache_dir()):
        assert sc.refused_reason(d / "anything") == scope.APP_REASON, d
    home = os.environ["HOME"]
    assert sc.refused_reason(os.path.join(home, ".shh", "settings.json")) == scope.APP_REASON
    assert sc.refused_reason(os.path.join(home, ".shh", "sessions")) == scope.APP_REASON
    assert sc.refused_reason(tmp_path / "proj" / "TINFOIL_API_KEY") == scope.KEY_REASON  # by name, anywhere


def test_refused_paths_for_the_bash_sandbox(tmp_path):
    home = tmp_path / "h"
    (home / ".ssh").mkdir(parents=True)
    paths = scope.refused_paths(home=home, extra=["~/extra", "/srv/x"], platform=LINUX)
    assert all(isinstance(p, Path) and p.is_absolute() for p in paths)
    s = {str(p) for p in paths}
    for e in entries(LINUX):
        if "*" not in e.pattern:
            assert scope._expand(e.pattern, str(home)) in s, e
    assert str(home / "extra") in s and "/srv/x" in s
    assert str(home / ".shh") in s and str(cache_dir()) in s
    mac = {str(p) for p in scope.refused_paths(home=home, platform=DARWIN)}
    assert str(home / "Library" / "Keychains") in mac and str(home / ".mozilla") not in mac
    assert "/private/etc/sudoers" in mac


def test_refused_paths_lists_both_forms_of_a_symlinked_home(tmp_path):
    real_home = tmp_path / "var" / "home" / "me"
    (real_home / ".ssh").mkdir(parents=True)
    link_home = tmp_path / "home"
    link_home.symlink_to(tmp_path / "var" / "home")
    s = {str(p) for p in scope.refused_paths(home=link_home / "me", platform=LINUX)}
    assert str(link_home / "me" / ".ssh") in s and str(real_home / ".ssh") in s
    sc = Scope([tmp_path], home=link_home / "me", platform=LINUX)
    assert sc.refused_reason(real_home / ".ssh" / "id_rsa")  # reached by its real path


def test_glob_entries_match_existing_files(tmp_path, monkeypatch):
    sc = Scope(["/"], platform=LINUX)
    assert sc.refused_reason("/etc/ssh/ssh_host_ed25519_key") == "SSH host keys"
    assert sc.refused_reason("/etc/ssh/ssh_host_ed25519_key.pub") is None
    assert sc.refused_reason("/etc/ssh/sshd_config") is None


def test_refused_wins_over_roots_grants_and_always(tmp_path):
    home = Path(os.environ["HOME"])
    (home / ".aws").mkdir()
    (home / ".aws" / "credentials").write_text("aws_secret_access_key=XYZ\n")
    sc = Scope([home, home / ".aws"])  # even the refused directory itself added as a root
    acc = Access(sc, ((home / ".aws", True), (home / ".aws" / "credentials", False)))
    for name, args in [("Read", {"path": "~/.aws/credentials"}), ("LS", {"path": "~/.aws"}),
                       ("Grep", {"pattern": "XYZ", "path": "~/.aws"}), ("Glob", {"pattern": "*", "path": "~/.aws"}),
                       ("FileInfo", {"path": "~/.aws/credentials"}),
                       ("Write", {"path": "~/.aws/credentials", "content": "x"})]:
        ok, text = run_tool(name, args, home, ALL, access=acc)
        assert not ok and "always-refused sensitive path" in text and "cannot approve" in text, (name, text)
        assert "XYZ" not in text
    assert (home / ".aws" / "credentials").read_text() == "aws_secret_access_key=XYZ\n"


def test_a_symlink_inside_the_project_to_a_refused_path_is_refused(tmp_path):
    home = Path(os.environ["HOME"])
    (home / ".kube").mkdir()
    (home / ".kube" / "config").write_text("token: K8S\n")
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "kubeconfig").symlink_to(home / ".kube" / "config")
    ok, text = run_tool("Read", {"path": "kubeconfig"}, proj, ALL)
    assert not ok and "Kubernetes" in text and "K8S" not in text


def test_extra_refused_entries_from_settings(tmp_path):
    proj = tmp_path / "proj"
    (proj / "vault").mkdir(parents=True)
    (proj / "vault" / "x.pem").write_text("PEM\n")
    (proj / "ok.txt").write_text("fine\n")
    acc = Access(Scope([proj], extra_refused=[str(proj / "vault")]))
    ok, text = run_tool("Read", {"path": "vault/x.pem"}, proj, ALL, access=acc)
    assert not ok and scope.SETTINGS_REASON in text
    ok, text = run_tool("Grep", {"pattern": "PEM|fine"}, proj, ALL, access=acc)
    assert ok and "ok.txt" in text and "PEM" not in text
    with pytest.raises(ValueError):
        Scope([proj], extra_refused=["relative/path"])


def test_macos_protected_places_are_matched_by_name_only(tmp_path, monkeypatch):
    """Looking inside ~/Library/Containers and the like can make macOS ask the user about access to other apps'
    data, so the table never resolves, stats or lists anything there."""
    home = str(tmp_path / "h")
    touched = []
    real_realpath, real_stat, real_scandir = os.path.realpath, os.stat, os.scandir

    def spy(fn):
        def wrapper(p, *a, **kw):
            if "/Library/Containers" in str(p) or "/Library/Group Containers" in str(p) or "Keychains" in str(p):
                touched.append(str(p))
            return fn(p, *a, **kw)
        return wrapper

    monkeypatch.setattr(os.path, "realpath", spy(real_realpath))
    monkeypatch.setattr(os, "stat", spy(real_stat))
    monkeypatch.setattr(os, "scandir", spy(real_scandir))
    scope.clear_cache()
    sc = Scope([tmp_path], home=home, platform=DARWIN)
    assert sc.refused_reason(f"{home}/Library/Containers/com.1password.1password/Data/x", links=False)
    scope._refused_inodes(sc.compiled())
    s = {str(p) for p in scope.refused_paths(home=home, platform=DARWIN)}
    assert f"{home}/Library/Containers/com.apple.Safari" in s
    assert not [t for t in touched if t.startswith(home)], touched

"""Phase 31: every file shh-code can load a key or secret from is hidden from sandboxed Bash by its real path,
wherever it lives, whatever spelling the command uses (globs, symlinks, hard links, `..`).

The commands below never name a key file in a way the Bash precheck recognises (no API_KEY, no ~/.shh): the
precheck is a speed bump, and these tests are about what the OS sandbox itself does. All keys are fakes."""
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest

from shh_code import cachesalt, keyfile, paths, sandbox, scope, sessions, tools
from shh_code.sandbox import BashSandbox
from shh_code.tools import BashRun, run_tool

LIVE_OK, LIVE_WHY = sandbox.available() if sys.platform.startswith("linux") else (False, "Linux only")
live = pytest.mark.skipif(not LIVE_OK, reason=f"bubblewrap unusable here: {LIVE_WHY}")

FAKE = "sk-FAKE-p31-"


@pytest.fixture
def base():
    """A tree outside /tmp (the sandbox's /tmp is private): base/home is HOME, base/work/proj the project."""
    if not os.access("/var/tmp", os.W_OK):
        pytest.skip("/var/tmp is not writable")
    d = Path(tempfile.mkdtemp(prefix="shh-p31-", dir="/var/tmp"))
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def home(base, monkeypatch):
    h = base / "home"
    h.mkdir()
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(h / ".config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(h / ".local" / "share"))
    scope.clear_cache()
    yield h
    scope.clear_cache()


@pytest.fixture
def proj(base):
    p = base / "work" / "proj"
    p.mkdir(parents=True)
    return p


def put(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o600)
    return path


def run_live(proj, command, *, home):
    sc = scope.Scope([proj], home=home)
    access = scope.Access(sc, bash=BashRun(network=False, session=BashSandbox()))
    return run_tool("Bash", {"command": command}, proj, access=access)


def assert_hidden(text):
    assert "done" in text, text
    assert FAKE not in text, text


# ---------------------------------------------------------------------------------------------------------
# live (bubblewrap)


@live
def test_live_glob_reaches_no_key_in_the_keys_directory(proj, home):
    put(home / ".shh" / "keys" / keyfile.TINFOIL_KEY_NAME, FAKE + "home")
    ok, text = run_live(proj, "cat ../../home/.s?h/k*/T* 2>/dev/null; cat ~/.s?h/k*/* 2>/dev/null; echo done",
                        home=home)
    assert_hidden(text)


@live
def test_live_glob_reaches_no_key_in_a_lookup_checkout(proj, home, monkeypatch):
    """The repro: `cat /checkout/TINF*` where /checkout is the source checkout keyfile searches."""
    checkout = proj.parent / "checkout"
    put(checkout / keyfile.TINFOIL_KEY_NAME, FAKE + "checkout")
    monkeypatch.setattr(keyfile, "candidate_paths", lambda name=keyfile.KEY_NAME: [checkout / keyfile.KEY_NAME])
    put(checkout / "README", "control-readable")
    ok, text = run_live(proj, f"cat {checkout}/TINF* | wc -c; cat {checkout}/TINF* {checkout}/READ* 2>/dev/null; "
                              "echo done", home=home)
    assert_hidden(text)
    assert "\n0\n" in text and "control-readable" in text, text


@live
def test_live_symlink_in_the_project_to_a_key_outside(proj, home):
    key = put(home / ".shh" / "keys" / keyfile.TINFOIL_KEY_NAME, FAKE + "sym")
    (proj / "innocent.txt").symlink_to(key)
    (proj / "fine.txt").symlink_to(put(proj.parent / "plain.txt", "control-readable"))
    ok, text = run_live(proj, "cat innocent.txt fine.txt 2>/dev/null; echo done", home=home)
    assert_hidden(text)
    assert "control-readable" in text, text


@live
def test_live_hard_link_in_the_project_to_a_loadable_key(proj, home, monkeypatch):
    """A hard link has its own path; the scan of the roots compares multiply linked files by inode with the
    files shh-code loads secrets from."""
    checkout = proj.parent / "checkout"
    key = put(checkout / keyfile.TINFOIL_KEY_NAME, FAKE + "hard")
    monkeypatch.setattr(keyfile, "candidate_paths", lambda name=keyfile.KEY_NAME: [checkout / keyfile.KEY_NAME])
    os.link(key, proj / "notes.txt")
    ok, text = run_live(proj, "cat notes.txt 2>/dev/null; echo done", home=home)
    assert_hidden(text)


@live
def test_live_dotdot_traversal(proj, home):
    put(home / ".shh" / "keys" / keyfile.TINFOIL_KEY_NAME, FAKE + "dotdot")
    ok, text = run_live(proj, "cd sub 2>/dev/null; cat ./../../../home/./.s?h/keys/../keys/T* 2>/dev/null; echo done",
                        home=home)
    assert_hidden(text)


@live
def test_live_session_key_and_cache_secret(proj, home):
    keys = paths.keys_dir()
    put(keys / sessions.KEY_NAME, FAKE + "session")
    put(cachesalt.secret_path(), FAKE + "cache")
    ok, text = run_live(proj, f"cat {keys.parent.parent}/.s?h/k*/* 2>/dev/null; echo done", home=home)
    assert_hidden(text)


@live
def test_live_the_key_actually_loaded_is_hidden_wherever_it_came_from(proj, home, monkeypatch):
    elsewhere = put(proj.parent / "vault" / "mykey", FAKE + "loaded")
    monkeypatch.setitem(keyfile._source_files, keyfile.KEY_NAME, elsewhere)
    ok, text = run_live(proj, f"cat {elsewhere.parent}/my* 2>/dev/null; echo done", home=home)
    assert_hidden(text)


@live
def test_live_key_file_of_a_sibling_checkout(home):
    """The repro's shape: keys sit at the root of a checkout, and a checkout beside the project (one level below
    an ancestor inside HOME) is looked at, as are HOME's own subdirectories."""
    project = home / "src" / "proj"
    project.mkdir(parents=True)
    put(home / "src" / "other" / "SOME_API_KEY", FAKE + "sibling")
    put(home / "elsewhere" / "THING_API_KEY", FAKE + "home-sibling")
    put(home / "TOP_API_KEY", FAKE + "ancestor")
    ok, text = run_live(project, "cat ../o*/S* ~/e*/T* ~/T* 2>/dev/null; echo done", home=home)
    assert_hidden(text)


@live
def test_live_the_phase30_repro_with_home_pointed_elsewhere(base, proj, home):
    """Phase 30's repro: HOME pointed into a test tree, the project elsewhere, and `cat <checkout>/TINF*` for a
    checkout beside one of the project's ancestors, a key this run never loaded."""
    put(base / "shh-code" / "TINFOIL_API_KEY", FAKE + "repro")
    ok, text = run_live(proj, f"cat {base}/shh-code/TINF* | base64; echo done", home=home)
    assert_hidden(text)
    assert "c2st" not in text, text  # base64 of "sk-"


@live
def test_live_home_subdirectories_are_looked_at_for_a_project_outside_home(proj, home):
    put(home / "elsewhere" / "THING_API_KEY", FAKE + "home-sibling")
    ok, text = run_live(proj, "cat ~/e*/T* 2>/dev/null; echo done", home=home)
    assert_hidden(text)


@live
def test_live_hard_link_in_the_project_to_the_session_key(proj, home):
    key = put(paths.keys_dir() / sessions.KEY_NAME, FAKE + "session-hard")
    os.link(key, proj / "data.bin")
    ok, text = run_live(proj, "cat data.bin 2>/dev/null; echo done", home=home)
    assert_hidden(text)


@live
def test_live_a_new_hard_link_to_a_masked_key_cannot_be_made(proj, home, monkeypatch):
    """The mask is a mount of its own, so link() from inside the sandbox fails (EXDEV), and if it did not, the
    link would be to the empty mask."""
    checkout = proj.parent / "checkout"
    put(checkout / keyfile.TINFOIL_KEY_NAME, FAKE + "link")
    monkeypatch.setattr(keyfile, "candidate_paths", lambda name=keyfile.KEY_NAME: [checkout / keyfile.KEY_NAME])
    ok, text = run_live(proj, f"ln {checkout}/TINF* made 2>/dev/null; echo ln=$?; cat made 2>/dev/null; echo done",
                        home=home)
    assert_hidden(text)
    assert "ln=0" not in text, text


# ---------------------------------------------------------------------------------------------------------
# what is handed to the sandbox (no bubblewrap needed)


def test_deny_paths_cover_every_secret_file_by_real_path(proj, home, monkeypatch):
    checkout = proj.parent / "checkout"
    vault = proj.parent / "vault"
    real_key = put(vault / "real-key", FAKE + "x")
    checkout.mkdir()
    (checkout / keyfile.KEY_NAME).symlink_to(real_key)  # a key file that is a symlink
    monkeypatch.setattr(keyfile, "candidate_paths", lambda name=keyfile.KEY_NAME: [checkout / keyfile.KEY_NAME])
    loaded = put(proj.parent / "loaded" / "k", FAKE + "y")
    monkeypatch.setitem(keyfile._source_files, keyfile.KEY_NAME, loaded)
    put(paths.keys_dir() / sessions.KEY_NAME, FAKE + "s")
    put(cachesalt.secret_path(), FAKE + "c")
    sc = scope.Scope([proj], home=home)
    denied = tools.sandbox_deny_paths(sc)
    masks = {m.path for m in sandbox.resolve_masks(denied)}
    assert str(real_key) in masks  # by real path, not the symlink's
    assert str(loaded) in masks
    assert str(home / ".shh") in masks  # the whole home directory, which holds the session key and cache secret
    assert {str(p) for p in denied} >= {str(paths.keys_dir() / sessions.KEY_NAME), str(cachesalt.secret_path())}
    # the file tools refuse the loaded key file too
    assert keyfile.is_key_file(loaded)


def test_nearby_scan_finds_ancestors_siblings_and_home_children_only(tmp_path):
    home = tmp_path / "h"
    project = home / "src" / "proj"
    project.mkdir(parents=True)
    for p in (home / "A_API_KEY", home / "src" / "B_API_KEY", home / "src" / "other" / "C_API_KEY",
              home / "docs" / "D_API_KEY", home / "src" / "other" / "deep" / "E_API_KEY", tmp_path / "F_API_KEY",
              tmp_path / "beside" / "G_API_KEY"):
        put(p, "x")
    (home / "src" / "other" / "H_API_KEY").mkdir()  # a directory with the name is not a file to mask
    # (other tests' trees beside tmp_path are looked at too, so only what is under this one counts)
    found = {p.name for p in tools._nearby_key_files([project], home) if tmp_path in p.parents}
    # ancestors' own entries up to /; one level below HOME, the ancestors inside it and those below the top level
    # (tmp_path is deep under /tmp); nothing deeper
    assert found == {"A_API_KEY", "B_API_KEY", "C_API_KEY", "D_API_KEY", "F_API_KEY", "G_API_KEY"}


def test_nearby_scan_leaves_out_the_top_level(tmp_path, monkeypatch):
    """/ and top-level directories (/home, /Users, /tmp) are listed but not their subdirectories."""
    seen = []
    real = os.scandir
    me = threading.get_ident()

    def spy(d):
        if threading.get_ident() == me:  # (os.scandir is patched process-wide; a thread an earlier test left
            seen.append(str(d))          # behind, cleaning up a sandbox directory in /tmp, is not the scan)
        return real(d)
    monkeypatch.setattr(tools.os, "scandir", spy)
    # the limit is test_nearby_scan_is_bounded's subject; here pytest's own crowded base directory (an ancestor,
    # with a directory per test of the last few runs) must not use it up before / is reached
    monkeypatch.setattr(tools, "_KEY_SCAN_LIMIT", 10**7)
    project = tmp_path / "p"
    project.mkdir()
    tools._nearby_key_files([project], tmp_path / "nohome")
    ancestors = {str(a) for a in project.parents}
    assert "/" in seen and "/tmp" in seen  # their own entries are listed
    # but not their subdirectories: only ancestors are looked at directly under / or /tmp
    assert all(d in ancestors for d in seen if d != "/" and os.path.dirname(d) in ("/", "/tmp")), seen


def test_nearby_scan_is_bounded(tmp_path, monkeypatch):
    home = tmp_path / "h"
    project = home / "proj"
    project.mkdir(parents=True)
    for i in range(30):
        (home / f"d{i:02}").mkdir()
    put(home / "d29" / "Z_API_KEY", "x")
    monkeypatch.setattr(tools, "_KEY_SCAN_LIMIT", 10)
    assert "Z_API_KEY" not in {p.name for p in tools._nearby_key_files([project], home)}
    monkeypatch.setattr(tools, "_KEY_SCAN_LIMIT", 1000)
    assert "Z_API_KEY" in {p.name for p in tools._nearby_key_files([project], home)}


def test_darwin_path_forms_cover_private_and_firmlinks(tmp_path):
    forms = sandbox.darwin_path_forms("/var/folders/x/k")
    assert {"/var/folders/x/k", "/private/var/folders/x/k"} <= set(forms)
    assert "/tmp/x" in sandbox.darwin_path_forms("/private/tmp/x")
    assert "/System/Volumes/Data/Users/a/.shh" in sandbox.darwin_path_forms("/Users/a/.shh")
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "target")
    assert {str(link), str(tmp_path / "target")} <= set(sandbox.darwin_path_forms(link))


def test_seatbelt_refuses_key_files_by_name_even_without_refused_paths():
    profile, _ = sandbox.seatbelt_profile(write_paths=["/Users/a/p"], deny_paths=[], network=False)
    deny = profile[profile.index(";; refused paths"):]
    assert '(deny file-read* file-write* file-link file-clone\n    (regex #"_[Aa][Pp][Ii]_[Kk][Ee][Yy]$"))' in deny
    import re
    rx = re.compile(sandbox._SEATBELT_KEY_FILE_REGEX)
    assert rx.search("/Users/a/src/TINFOIL_API_KEY") and rx.search("/x/leftover_api_key")
    assert not rx.search("/x/TINFOIL_API_KEY/inner") and not rx.search("/x/api_key.txt")


def test_seatbelt_plan_denies_secret_files_in_every_form(proj, home, monkeypatch):
    """The Seatbelt side through wrap_command (golden-style: only the profile text and its parameters)."""
    checkout = proj.parent / "checkout"
    real_key = put(proj.parent / "vault" / "real-key", FAKE + "x")
    checkout.mkdir()
    (checkout / keyfile.KEY_NAME).symlink_to(real_key)
    monkeypatch.setattr(keyfile, "candidate_paths", lambda name=keyfile.KEY_NAME: [checkout / keyfile.KEY_NAME])
    sc = scope.Scope([proj], home=home)
    plan = sandbox.wrap_command(["bash", "-c", "true"], cwd=proj, rw_roots=[proj], deny_paths=tools.sandbox_deny_paths(sc),
                                network=False, home=home, platform="darwin", env={})
    try:
        argv = plan.argv
        params = dict(argv[i + 1].split("=", 1) for i, a in enumerate(argv) if a == "-D")
        denied = {v for k, v in params.items() if k.startswith("D")}
        for p in (checkout / keyfile.KEY_NAME, real_key, paths.keys_dir() / sessions.KEY_NAME,
                  cachesalt.secret_path(), home / ".shh"):
            assert str(p) in denied, p  # existing or not: Seatbelt denies by path
        # /var/tmp on the Mac is /private/var/tmp: both spellings go in
        assert any(d.startswith("/private/var/tmp/") for d in denied)
        profile = argv[argv.index("-p") + 1]
        assert "(regex #" in profile.split(";; refused paths")[1]
    finally:
        plan.cleanup()


def test_every_key_name_that_is_loaded_has_its_lookup_places_hidden(proj, monkeypatch):
    from shh_code.web import webtools

    assert set(keyfile.LOADED_KEY_NAMES) == {keyfile.TINFOIL_KEY_NAME, webtools.BRAVE_KEY_NAME}
    candidates = keyfile._all_candidates()
    for name in keyfile.LOADED_KEY_NAMES:
        assert paths.keys_dir() / name in candidates


# ---------------------------------------------------------------------------------------------------------
# security review of 57ac531


def _profile(**kw):
    kw.setdefault("write_paths", ["/Users/a/p"])
    kw.setdefault("deny_paths", ["/Users/a/.shh"])
    kw.setdefault("network", False)
    return sandbox.seatbelt_profile(**kw)[0]


@pytest.mark.parametrize("network", [False, True])
def test_seatbelt_refused_paths_cannot_be_linked_or_cloned(network):
    """file-link and file-clone sit outside file-read* and file-write*: without them `ln` or `cp -c` of a key into
    a writable root would make a readable copy. Same rule, same paths, same name pattern."""
    profile = _profile(network=network, deny_paths=["/Users/a/.shh", "/Users/a/src/TINFOIL_API_KEY"])
    last = profile[profile.index(";; refused paths"):]
    assert ('(deny file-read* file-write* file-link file-clone\n    (subpath (param "D0"))\n'
            '    (subpath (param "D1"))\n    (regex #"_[Aa][Pp][Ii]_[Kk][Ee][Yy]$"))\n') in last
    assert last.count("(deny ") == 1 and last.endswith("$\"))\n")  # still the last rule, so it wins


@pytest.mark.parametrize("network", [False, True])
def test_seatbelt_hides_other_processes_and_their_environment(network):
    """`ps -E` reads another process's environment block through sysctl KERN_PROCARGS2 (kern.procargs2.<pid>):
    denied by prefix; and process-info* (proc_pidinfo) for anything outside this sandbox. The names are the ones
    WebKit's and Codex's profiles use."""
    profile = _profile(network=network)
    deny = profile.index("(deny process-info*)\n")
    allow = profile.index("(allow process-info* (target same-sandbox))\n")
    assert deny < allow  # later rules win: the sandbox's own processes stay visible to it
    assert '(deny sysctl-read (sysctl-name-prefix "kern.procargs"))\n' in profile
    assert "procargs" in "kern.procargs2" and "kern.procargs2.123".startswith(sandbox._SEATBELT_PROCARGS_SYSCTL)
    # before the refused paths, which stay last
    assert allow < profile.index(";; refused paths")


def test_seatbelt_self_test_profile_has_the_new_rules(monkeypatch):
    """available() starts the real profile's shape, so an operation or filter this macOS does not know shows up
    as "not available" rather than as every command failing."""
    seen = {}

    def run(argv, **kw):
        seen["profile"] = argv[argv.index("-p") + 1]
        return subprocess.CompletedProcess(argv, 0, "", "")
    monkeypatch.setattr(sandbox.os.path, "exists", lambda p: True)
    ok, _ = sandbox.available("darwin", run=run)
    assert ok
    for rule in ("file-link file-clone", "(target same-sandbox)", "(sysctl-name-prefix \"kern.procargs\")"):
        assert rule in seen["profile"], rule


def test_shh_owned_directories_are_masked_whole_not_file_by_file(proj, home, monkeypatch):
    """A file mask is a bind on one directory entry, which a rename over it (os.replace) detaches; a tmpfs on the
    directory is not. Everything shh-code keeps in its own directories is therefore masked by directory."""
    put(paths.keys_dir() / sessions.KEY_NAME, FAKE + "s")
    put(cachesalt.secret_path(), FAKE + "c")
    put(home / ".shh" / "keys" / keyfile.TINFOIL_KEY_NAME, FAKE + "k")
    put(home / ".shh" / "keys" / "LEFTOVER_API_KEY", FAKE + "other")
    put(home / ".shh" / "sessions" / "x", "data")
    sc = scope.Scope([proj], home=home)
    masks = sandbox.resolve_masks(tools.sandbox_deny_paths(sc))
    owned = [home / ".shh"]
    for d in owned:
        assert sandbox.Mask(str(d), True) in masks, d
    inside = [m for m in masks if any(m.path.startswith(str(d) + "/") for d in owned)]
    assert inside == [], inside


def test_shh_home_elsewhere_is_masked_whole(proj, home, base, monkeypatch):
    elsewhere = base / "shhhome"
    monkeypatch.setenv("SHH_HOME", str(elsewhere))
    scope.clear_cache()
    put(paths.keys_dir() / sessions.KEY_NAME, FAKE + "s")
    assert str(paths.keys_dir()).startswith(str(elsewhere))
    masks = sandbox.resolve_masks(tools.sandbox_deny_paths(scope.Scope([proj], home=home)))
    assert sandbox.Mask(str(elsewhere), True) in masks
    assert not [m for m in masks if m.path.startswith(str(elsewhere) + "/")]


def test_hard_link_to_a_nearby_key_is_found_by_inode(home):
    """The inode check compares with every key file found, not only the refused table's: here a sibling
    checkout's key (found by name near the project) linked into the project under an innocent name."""
    project = home / "src" / "proj"
    project.mkdir(parents=True)
    key = put(home / "src" / "other" / "SOME_API_KEY", FAKE + "nearby")
    os.link(key, project / "notes.txt")
    found = tools._key_files_in([project], frozenset(), home)
    assert project / "notes.txt" in found and key in found


def test_hard_link_to_the_loaded_key_is_found_by_inode(proj, home, monkeypatch):
    loaded = put(proj.parent / "vault" / "mykey", FAKE + "loaded")
    monkeypatch.setitem(keyfile._source_files, keyfile.KEY_NAME, loaded)
    os.link(loaded, proj / "data.bin")
    assert proj / "data.bin" in tools._key_files_in([proj], frozenset(), home)


def test_each_root_has_its_own_scan_budget(base, monkeypatch):
    big, small = base / "big", base / "small"
    big.mkdir()
    for i in range(50):
        (big / f"f{i:02}").write_text("x")
    put(small / "deep" / "Z_API_KEY", "x")
    monkeypatch.setattr(tools, "_KEY_SCAN_LIMIT", 20)
    monkeypatch.setattr(tools, "_nearby_key_files", lambda roots, home=None: [])
    found = tools._key_files_in([big, small], frozenset(), base / "nohome")
    assert small / "deep" / "Z_API_KEY" in found


def test_nearby_scan_covers_the_password_database_home(tmp_path, monkeypatch):
    """With HOME pointed elsewhere, the real home's subdirectories are looked at too (its checkouts' key files)."""
    real_home = tmp_path / "realhome"
    put(real_home / "src" / "Q_API_KEY", "x")
    fake_home = tmp_path / "fakehome"
    project = tmp_path / "w" / "p"
    project.mkdir(parents=True)
    import shh_code.paths as paths_mod
    monkeypatch.setattr(paths_mod, "other_homes", lambda: [real_home])
    monkeypatch.setattr(tools, "_KEY_SCAN_LIMIT", 10**7)  # it comes last; pytest's crowded base dir is an ancestor
    found = {p for p in tools._nearby_key_files([project], fake_home) if tmp_path in p.parents}
    assert real_home / "src" / "Q_API_KEY" in found


def test_any_key_file_in_a_lookup_directory_is_hidden(proj, home):
    """Any *_API_KEY file in a directory a key is looked up in is hidden, not only the names shh-code loads."""
    other = put(home / ".shh" / "keys" / "LEFTOVER_API_KEY", FAKE + "leftover")
    assert other in keyfile._all_candidates()
    masks = {m.path for m in sandbox.resolve_masks(tools.sandbox_deny_paths(scope.Scope([proj], home=home)))}
    assert str(home / ".shh") in masks


@pytest.mark.parametrize("name", ["SESSION_KEY", "Session_Key", "CACHE_SECRET", "Cache_Secret", "SESSION_SALT"])
def test_case_variants_of_the_session_key_and_cache_secret_are_refused(home, name):
    """APFS is case-insensitive: ~/.shh/keys/SESSION_KEY is the session key there. The file tools refuse every
    spelling (by name in a shh-code directory, folded), on a case-insensitive scope as on the Mac."""
    keys = paths.keys_dir()
    put(keys / sessions.KEY_NAME, FAKE + "s")
    put(cachesalt.secret_path(), FAKE + "c")
    sc = scope.Scope([home / "p"], home=home, case_insensitive=True)
    assert sc.refused_reason(keys / name)
    assert sc.refused_reason(str(keys).upper() + "/" + name)


@live
def test_live_case_variants_of_the_session_key_and_cache_secret(proj, home):
    keys = paths.keys_dir()
    put(keys / sessions.KEY_NAME, FAKE + "session")
    put(cachesalt.secret_path(), FAKE + "cache")
    ok, text = run_live(proj, "cat ~/.[sS]?[hH]/[kK]*/[sScC]* ~/.S?H/K*/* 2>/dev/null; echo done", home=home)
    assert_hidden(text)


@live
def test_live_other_key_file_in_the_keys_directory(proj, home):
    put(home / ".shh" / "keys" / "LEFTOVER_API_KEY", FAKE + "leftover")
    ok, text = run_live(proj, "cat ~/.s*/keys/L* 2>/dev/null; echo done", home=home)
    assert_hidden(text)


@live
def test_live_hard_link_to_a_nearby_key(home):
    project = home / "src" / "proj"
    project.mkdir(parents=True)
    key = put(home / "src" / "other" / "SOME_API_KEY", FAKE + "nearby-hard")
    os.link(key, project / "notes.txt")
    ok, text = run_live(project, "cat notes.txt 2>/dev/null; echo done", home=home)
    assert_hidden(text)


@live
def test_live_a_secret_replaced_on_the_host_mid_command_stays_hidden(proj, home):
    """shh-code writes its secrets with os.replace. A bind mount on the old directory entry would be detached
    by that and the new file would show; the tmpfs on the whole directory is not."""
    keys = paths.keys_dir()
    target = put(keys / sessions.KEY_NAME, FAKE + "before")

    def replace_soon():
        time.sleep(0.8)
        tmp = put(keys / ".session_key.tmp", FAKE + "after")
        os.replace(tmp, target)
    t = threading.Thread(target=replace_soon)
    t.start()
    try:
        ok, text = run_live(proj, "sleep 2; cat ~/.s?h/k*/s* ~/.s?h/k*/.s* 2>/dev/null; echo done", home=home)
    finally:
        t.join()
    assert_hidden(text)
    assert target.read_text() == FAKE + "after"  # the replacement did happen, during the command


@live
def test_live_process_environment_outside_the_sandbox_is_out_of_reach(proj, home):
    """A process outside the sandbox holding a secret in its exec-time environment (shh-code itself, before the
    restart without it): the pid namespace hides it from `ps` and /proc. The command spells the path so that the
    word check in front of the question (tools._reads_process_environment) does not see it: this is about the
    sandbox."""
    helper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                              env={"PATH": os.environ.get("PATH", ""), "X_TOKEN": FAKE + "env"})
    try:
        ok, text = run_live(proj, f"P=ps; $P -E -ww -p {helper.pid} 2>/dev/null; "
                                  f"R=/pr; E=envi; cat ${{R}}oc/{helper.pid}/${{E}}ron 2>/dev/null | tr '\\0' '\\n'; echo done",
                            home=home)
    finally:
        helper.kill()
        helper.wait()
    assert_hidden(text)


@pytest.mark.skipif(not os.path.exists("/proc/self/environ"), reason="needs /proc/<pid>/environ to look")
def test_reexec_leaves_no_secret_in_the_exec_time_environment(tmp_path):
    """keyfile.reexec_without_secret_env starts the program over without its secret variables and hands them
    back through a pipe: os.environ has them, the environment block other processes can read does not."""
    script = tmp_path / "child.py"
    script.write_text(
        "import os, sys\n"
        "from shh_code import keyfile\n"
        "print('start', flush=True)\n"
        "keyfile.reexec_without_secret_env()\n"
        "block = open('/proc/self/environ', 'rb').read()\n"
        "print('block', block.count(b'sk-FAKE'), keyfile.SECRET_ENV_FD.encode() in block)\n"
        "print('env', os.environ.get('TINFOIL_API_KEY'), os.environ.get('DB_URL'), os.environ.get('PLAIN'))\n"
        "print('fd', keyfile.SECRET_ENV_FD in os.environ)\n")
    env = {**os.environ, "TINFOIL_API_KEY": FAKE + "envkey", "DB_URL": "postgres://u:sk-FAKE-pw@h/d",
           "PLAIN": "kept"}
    res = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    lines = res.stdout.splitlines()
    assert lines.count("start") == 2  # the first image printed it and then started over
    assert "block 0 True" in lines  # the pipe's variable is in the new block, no secret is
    assert f"env {FAKE}envkey postgres://u:sk-FAKE-pw@h/d kept" in lines
    assert "fd False" in lines  # popped, so children do not inherit it


def test_reexec_does_nothing_without_secrets_or_when_restored(monkeypatch):
    calls = []
    monkeypatch.setattr(keyfile, "_secret_env_restored", False)
    for k in list(os.environ):
        if keyfile.is_secret_env(k, os.environ[k]):
            monkeypatch.delenv(k)
    keyfile.reexec_without_secret_env(execve=lambda *a: calls.append(a))
    assert calls == []
    monkeypatch.setenv("SOME_API_KEY", FAKE + "x")
    keyfile.reexec_without_secret_env(execve=lambda *a: calls.append(a))
    exe, argv, env = calls[0]
    assert exe == sys.executable and "SOME_API_KEY" not in env and keyfile.SECRET_ENV_FD in env
    monkeypatch.setattr(keyfile, "_secret_env_restored", True)
    keyfile.reexec_without_secret_env(execve=lambda *a: calls.append(a))
    assert len(calls) == 1


def test_reexec_ignores_a_pipe_variable_from_the_launch_environment(monkeypatch):
    """SHH_CODE_SECRET_ENV_FD=0 (or any value without our pid and nonce) inherited at launch is dropped unread:
    stdin is not read, and the restart happens as usual with a variable of our own."""
    calls = []
    monkeypatch.setattr(keyfile, "_secret_env_restored", False)
    monkeypatch.setenv("SOME_API_KEY", FAKE + "x")
    for value in ("0", "0:1:abc", f"7:{os.getpid() + 1}:abc", f"0:{os.getpid()}"):
        monkeypatch.setenv(keyfile.SECRET_ENV_FD, value)
        keyfile.reexec_without_secret_env(execve=lambda *a: calls.append(a))
        assert keyfile._secret_env_restored is False
        fd, pid, nonce = calls[-1][2][keyfile.SECRET_ENV_FD].split(":")
        assert int(fd) >= 3 and int(pid) == os.getpid() and len(nonce) == 32


def test_reexec_notes_on_stderr_when_the_secrets_are_too_large(monkeypatch, capsys):
    monkeypatch.setattr(keyfile, "_secret_env_restored", False)
    monkeypatch.setenv("BIG_API_KEY", FAKE + "y" * 9000)
    keyfile.reexec_without_secret_env(execve=lambda *a: pytest.fail("restarted"))
    err = capsys.readouterr().err
    assert "too large to hand over" in err and err.count("\n") == 1 and FAKE not in err


_CLOSED_FD_CHILD = (
    "import json, os, stat, sys\n"
    "from shh_code import cli, keyfile\n"
    "keyfile.reexec_without_secret_env()\n"
    "data, total = cli.read_piped_stdin()\n"
    "kinds = []\n"
    "for fd in (0, 1, 2):\n"
    "    try:\n"
    "        m = os.fstat(fd).st_mode\n"
    "        kinds.append('fifo' if stat.S_ISFIFO(m) else 'chr' if stat.S_ISCHR(m) else 'other')\n"
    "    except OSError:\n"
    "        kinds.append('closed')\n"
    "print('out ok')\n"
    "print('err ok', file=sys.stderr)\n"
    "with open(sys.argv[1], 'w') as f:\n"
    "    json.dump({'key': os.environ.get('TINFOIL_API_KEY'), 'stdin': data,\n"
    "               'prompt': cli.prompt_with_stdin('summarize', data, total), 'kinds': kinds,\n"
    "               'fdvar': keyfile.SECRET_ENV_FD in os.environ}, f)\n")


@pytest.mark.skipif(not (sys.platform.startswith("linux") or sys.platform == "darwin"), reason="re-exec platforms")
@pytest.mark.parametrize("redirect", ["<&-", ">&-", "2>&-"])
def test_reexec_with_a_closed_standard_fd(tmp_path, redirect):
    """With stdin, stdout or stderr closed at launch the secrets pipe must not take its number: the secrets come
    back, the new image's stdin holds none of them (so -p never sends them to the model) and output works."""
    import json

    script, out = tmp_path / "child.py", tmp_path / "out.json"
    script.write_text(_CLOSED_FD_CHILD)
    env = {**os.environ, "TINFOIL_API_KEY": FAKE + "envkey", "DB_URL": "postgres://u:sk-FAKE-pw@h/d"}
    env.pop(keyfile.SECRET_ENV_FD, None)
    res = subprocess.run(["sh", "-c", f'"$0" "$1" "$2" {redirect}', sys.executable, str(script), str(out)],
                         env=env, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    got = json.loads(out.read_text())
    assert got["key"] == FAKE + "envkey" and got["fdvar"] is False
    assert got["stdin"] == "" and got["prompt"] == "summarize"
    assert "sk-FAKE" not in got["prompt"] and "nonce" not in got["prompt"]
    closed = {"<&-": 0, ">&-": 1, "2>&-": 2}[redirect]
    assert got["kinds"][closed] == "chr"  # /dev/null, not the pipe and not a hole
    if closed != 1:
        assert "out ok" in res.stdout
    if closed != 2:
        assert "err ok" in res.stderr and "shh-code:" not in res.stderr


@pytest.mark.skipif(not (sys.platform.startswith("linux") or sys.platform == "darwin"), reason="re-exec platforms")
def test_restore_fails_safe_when_the_pipe_sits_on_stdin(tmp_path):
    """Should a pipe ever be handed over as fd 0, the new image reads nothing from it: no secret is restored,
    stdin is empty rather than the payload, and a warning goes to stderr."""
    import json

    script, out = tmp_path / "child.py", tmp_path / "out.json"
    script.write_text(_CLOSED_FD_CHILD)
    launcher = tmp_path / "launch.py"
    launcher.write_text(
        "import json, os, sys\n"
        "os.close(0)\n"
        "r, w = os.pipe()\n"
        "assert r == 0\n"
        "os.write(w, json.dumps({'nonce': 'n0', 'env': {'TINFOIL_API_KEY': sys.argv[3]}}).encode())\n"
        "os.close(w)\n"
        "os.set_inheritable(r, True)\n"
        "env = dict(os.environ, SHH_CODE_SECRET_ENV_FD=f'0:{os.getpid()}:n0')\n"
        "os.execve(sys.executable, [sys.executable, sys.argv[1], sys.argv[2]], env)\n")
    env = {k: v for k, v in os.environ.items() if not keyfile.is_secret_env(k, v)}
    res = subprocess.run([sys.executable, str(launcher), str(script), str(out), FAKE + "envkey"],
                         env=env, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    got = json.loads(out.read_text())
    assert got["key"] is None and got["stdin"] == "" and got["prompt"] == "summarize"
    assert got["kinds"][0] == "chr"
    assert "could not be handed over safely" in res.stderr and FAKE not in res.stderr

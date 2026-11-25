"""The OS sandbox planner (sandbox.py): bubblewrap argv and Seatbelt profile generation, path resolution,
availability checks and failure messages. Nothing here starts a sandbox; test_sandbox_live.py does."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from shh_code import sandbox
from shh_code.sandbox import Mask, bwrap_argv, sbpl_string, seatbelt_argv, seatbelt_profile, wrap_command

GOLDEN = Path(__file__).parent / "golden" / "sandbox"


def golden(name: str, text: str) -> None:
    """Compare with tests/golden/sandbox/<name>; SHH_UPDATE_GOLDEN=1 rewrites the file instead."""
    path = GOLDEN / name
    if os.environ.get("SHH_UPDATE_GOLDEN"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    assert path.read_text() == text


def pairs(argv: list[str], flag: str) -> list[tuple[str, str]]:
    return [(argv[i + 1], argv[i + 2]) for i, a in enumerate(argv) if a == flag]


def flag_args(argv: list[str], flag: str) -> list[str]:
    return [argv[i + 1] for i, a in enumerate(argv) if a == flag]


def options(argv: list[str]) -> list[str]:
    return argv[:argv.index("--")]


# ---------------------------------------------------------------------------------------------------------
# bubblewrap: the pure builder

BASIC = dict(cwd="/home/alice/proj", rw_roots=["/home/alice/proj", "/home/alice/notes"],
             masks=[Mask("/home/alice/.ssh", True), Mask("/home/alice/proj/.env", False),
                    Mask("/run/docker.sock", False)],
             network=False, tmp_source="/var/tmp/shh-code-sbx-x")


def test_bwrap_golden():
    argv = bwrap_argv(["bash", "-c", "make test"], **BASIC)
    golden("bwrap_offline.txt", "\n".join(argv) + "\n")


def test_bwrap_namespaces_and_session_flags():
    argv = options(bwrap_argv(["true"], **BASIC))
    for flag in ("--die-with-parent", "--new-session", "--unshare-pid", "--unshare-ipc", "--unshare-uts",
                 "--unshare-net"):
        assert flag in argv
    assert "--share-net" not in argv


def test_bwrap_network_flag():
    argv = options(bwrap_argv(["true"], **{**BASIC, "network": True}))
    assert "--unshare-net" not in argv
    assert "--unshare-pid" in argv


def test_bwrap_command_after_double_dash_untouched():
    cmd = ["bash", "-c", "--bind / / ; echo '--unshare-net'"]
    argv = bwrap_argv(cmd, **BASIC)
    assert argv[argv.index("--") + 1:] == cmd
    assert argv[argv.index("--") - 2:argv.index("--")] == ["--chdir", "/home/alice/proj"]


def test_bwrap_mount_order_root_first_masks_last():
    argv = options(bwrap_argv(["true"], **BASIC))
    i_root = argv.index("--ro-bind")
    assert argv[i_root:i_root + 3] == ["--ro-bind", "/", "/"]
    i_dev, i_proc = argv.index("--dev"), argv.index("--proc")
    i_tmp = argv.index("/var/tmp/shh-code-sbx-x") - 1
    i_proj = argv.index("--bind", i_tmp + 1)
    assert i_root < i_dev < i_proc < i_tmp < i_proj
    # every mask after every writable root, so the .env inside the project is covered
    last_root = max(i for i, a in enumerate(argv) if a == "--bind")
    first_mask = min(argv.index("--tmpfs"), argv.index("/dev/null") - 1)
    assert last_root < first_mask
    assert pairs(argv, "--bind") == [("/var/tmp/shh-code-sbx-x", "/tmp"), ("/home/alice/notes", "/home/alice/notes"),
                                      ("/home/alice/proj", "/home/alice/proj")]


def test_bwrap_masks_dirs_with_readonly_tmpfs_and_files_with_dev_null():
    argv = options(bwrap_argv(["true"], **BASIC))
    assert flag_args(argv, "--tmpfs") == ["/home/alice/.ssh"]
    assert flag_args(argv, "--remount-ro") == ["/home/alice/.ssh"]
    nulls = [d for s, d in pairs(argv, "--ro-bind") if s == "/dev/null"]
    assert nulls == ["/home/alice/proj/.env", "/run/docker.sock"]


def test_bwrap_parent_mounted_before_child_whatever_the_input_order():
    argv = bwrap_argv(["true"], cwd="/tmp/t/a/b", rw_roots=["/tmp/t/a/b/c", "/tmp/t/a"], masks=[],
                      network=False, tmp_source="/x")
    binds = [d for _, d in pairs(argv, "--bind")]
    assert binds == ["/tmp", "/tmp/t/a", "/tmp/t/a/b/c"]


def test_bwrap_root_slash_is_writable_and_comes_first():
    argv = options(bwrap_argv(["true"], cwd="/", rw_roots=["/"], masks=[Mask("/etc/shadow", False)],
                              network=False, tmp_source="/x"))
    assert argv[argv.index("--bind"):argv.index("--bind") + 3] == ["--bind", "/", "/"]
    assert ("/", "/") not in pairs(argv, "--ro-bind")
    assert argv.index("--bind") < argv.index("--dev") < argv.index("--proc")
    assert ("/x", "/tmp") in pairs(argv, "--bind")
    assert ("/dev/null", "/etc/shadow") in pairs(argv, "--ro-bind")


def test_bwrap_tmp_as_root_shares_host_tmp():
    argv = bwrap_argv(["true"], cwd="/tmp", rw_roots=["/tmp"], masks=[], network=False, tmp_source="/x")
    assert pairs(argv, "--bind") == [("/tmp", "/tmp")]


def test_bwrap_masks_under_private_tmp_dev_proc_skipped():
    argv = bwrap_argv(["true"], cwd="/p", rw_roots=["/p", "/tmp/proj"], network=False, tmp_source="/x",
                      masks=[Mask("/tmp/hostfile", False), Mask("/tmp/proj/.env", False),
                             Mask("/proc/1/environ", False), Mask("/dev/shm/x", False)])
    nulls = [d for s, d in pairs(argv, "--ro-bind") if s == "/dev/null"]
    assert nulls == ["/tmp/proj/.env"]


def test_bwrap_cwd_hidden_by_private_tmp_is_bound_readonly():
    argv = bwrap_argv(["true"], cwd="/tmp/elsewhere", rw_roots=["/p"], masks=[], network=False, tmp_source="/x")
    assert ("/tmp/elsewhere", "/tmp/elsewhere") in pairs(argv, "--ro-bind")
    assert argv.index("/x") < argv.index("/tmp/elsewhere")
    argv = bwrap_argv(["true"], cwd="/p/sub", rw_roots=["/p"], masks=[], network=False, tmp_source="/x")
    assert ("/p/sub", "/p/sub") not in pairs(argv, "--ro-bind")


def test_bwrap_rejects_empty_command():
    with pytest.raises(ValueError):
        bwrap_argv([], **BASIC)


# ---------------------------------------------------------------------------------------------------------
# path resolution


def test_resolve_roots_realpaths_skips_missing_and_nested(tmp_path):
    real = tmp_path / "real"
    (real / "sub").mkdir(parents=True)
    link = tmp_path / "link"
    link.symlink_to(real)
    roots, notes = sandbox.resolve_roots([link, real / "sub", tmp_path / "missing", tmp_path / "file"])
    assert roots == [str(real)]
    assert any("missing" in n for n in notes)


def test_resolve_masks_realpaths_kinds_missing_and_nested(tmp_path):
    ssh = tmp_path / "home" / ".ssh"
    ssh.mkdir(parents=True)
    (ssh / "config").write_text("x")
    netrc = tmp_path / "home" / ".netrc"
    netrc.write_text("x")
    alias = tmp_path / "alias-ssh"
    alias.symlink_to(ssh)
    masks = sandbox.resolve_masks([ssh / "config", alias, netrc, tmp_path / "home" / ".aws"])
    assert masks == [Mask(str(netrc), False), Mask(str(ssh), True)]


def test_find_sockets_finds_connectable_sockets(tmp_path):
    import socket
    d = tmp_path / "run" / "deep"
    d.mkdir(parents=True)
    path = d / "d.sock"
    s = socket.socket(socket.AF_UNIX)
    try:
        s.bind(str(path))
        (tmp_path / "run" / "plain").write_text("x")
        assert sandbox.find_sockets([str(tmp_path / "run")]) == [str(path)]
        assert sandbox.find_sockets([str(tmp_path / "run")], max_depth=0) == []
    finally:
        s.close()


def test_sensitive_sockets_from_environment(tmp_path):
    env = {"SSH_AUTH_SOCK": "/tmp/ssh-x/agent.1", "DOCKER_HOST": "unix:///srv/docker.sock",
           "DBUS_SESSION_BUS_ADDRESS": "unix:path=/run/user/7/bus,guid=abc;unix:abstract=/tmp/dbus-x",
           "XDG_RUNTIME_DIR": "/run/user/7"}
    socks = sandbox.sensitive_sockets(home=tmp_path, env=env, platform="linux", uid=7)
    for p in ("/tmp/ssh-x/agent.1", "/srv/docker.sock", "/run/user/7/bus", "/run/user/7"):
        assert os.path.realpath(p) in socks
    mac = sandbox.sensitive_sockets(home=Path("/Users/a"), env={"SSH_AUTH_SOCK": "/s/agent"}, platform="darwin")
    assert os.path.realpath("/Users/a/.docker/run/docker.sock") in mac and "/s/agent" in mac


# ---------------------------------------------------------------------------------------------------------
# wrap_command on Linux, against real directories


@pytest.fixture
def tree(tmp_path):
    home = tmp_path / "home"
    proj = home / "proj"
    (proj / "secrets").mkdir(parents=True)
    (proj / ".env").write_text("TOKEN=1")
    (home / ".ssh").mkdir()
    (home / ".ssh" / "config").write_text("Host x")
    return home, proj


def test_wrap_linux_masks_inside_root_and_cleans_up(tree, tmp_path):
    home, proj = tree
    link = tmp_path / "proj-link"
    link.symlink_to(proj)
    plan = wrap_command(["bash", "-c", "ls"], cwd=link, rw_roots=[link, tmp_path / "nope"],
                        deny_paths=[home / ".ssh", proj / ".env", proj / "secrets", home / ".gnupg"],
                        network=False, home=home, platform="linux", env={}, temp_parent=tmp_path)
    try:
        argv = options(plan.argv)
        assert os.path.isabs(plan.argv[0]) and plan.argv[0].endswith("/bwrap")
        assert (str(proj), str(proj)) in pairs(argv, "--bind")  # realpath'd, not the link
        assert flag_args(argv, "--chdir") == [str(proj)]
        empty = str(plan.temp_dir / "empty")
        assert (empty, str(proj / ".env")) in pairs(argv, "--ro-bind")  # an empty regular file, read-only
        assert os.path.getsize(empty) == 0 and not os.access(empty, os.W_OK) or os.geteuid() == 0
        assert str(proj / "secrets") in flag_args(argv, "--tmpfs")
        # home is under the host's /tmp here, which the private /tmp hides anyway: no mask needed
        assert str(home / ".ssh") not in argv
        assert not any(".gnupg" in a for a in argv)  # does not exist: skipped
        assert (str(plan.temp_dir / "tmp"), "/tmp") in pairs(argv, "--bind")
        assert plan.temp_dir.is_dir() and plan.temp_dir.parent == tmp_path
        assert plan.env == {"TMPDIR": "/tmp"}
        assert "SSH_AUTH_SOCK" in plan.unset_env
        assert plan.description == "sandboxed · no network"
        assert any("nope" in n for n in plan.notes)
        assert argv.index("--unshare-net") < argv.index("--chdir")
    finally:
        plan.cleanup()
    assert not plan.temp_dir.exists()


def test_wrap_linux_masks_env_sockets(tree, tmp_path):
    home, proj = tree
    sock = home / "agent.sock"
    sock.write_text("")  # resolve_masks only needs it to exist; a real socket is tested live
    plan = wrap_command(["true"], cwd=proj, rw_roots=[home], deny_paths=[], network=True, home=home,
                        platform="linux", env={"SSH_AUTH_SOCK": str(sock)}, temp_parent=tmp_path)
    try:
        assert (str(plan.temp_dir / "empty"), str(sock)) in pairs(plan.argv, "--ro-bind")
        assert "--unshare-net" not in plan.argv
        assert plan.description == "sandboxed · network on"
    finally:
        plan.cleanup()


def test_wrap_environ_applies_changes():
    plan = sandbox.SandboxPlan(argv=["x"], env={"TMPDIR": "/tmp"}, unset_env=("SSH_AUTH_SOCK",), description="d")
    assert plan.environ({"SSH_AUTH_SOCK": "/s", "HOME": "/h", "TMPDIR": "/var"}) == {"HOME": "/h", "TMPDIR": "/tmp"}
    plan.cleanup()  # no temp dir: nothing to do


def test_wrap_unsupported_platform(tmp_path):
    with pytest.raises(sandbox.SandboxError, match="win32"):
        wrap_command(["true"], cwd=tmp_path, rw_roots=[tmp_path], deny_paths=[], network=False, home=tmp_path,
                     platform="win32", env={})


# ---------------------------------------------------------------------------------------------------------
# Seatbelt


MAC = dict(write_paths=["/Users/alice/proj", "/private/tmp", "/private/var/folders/ab/xyz/T",
                        "/Users/alice/proj"],
           deny_paths=["/Users/alice/.ssh", "/Users/alice/proj/.env", "/Users/alice/Library/Keychains"],
           deny_sockets=["/private/var/run/docker.sock", "/Users/alice/.docker/run/docker.sock"])


def _golden_text(profile: str, params: dict) -> str:
    return profile + "\n;; parameters\n" + "".join(f";; {k}={v}\n" for k, v in sorted(params.items()))


def test_seatbelt_golden_offline():
    profile, params = seatbelt_profile(network=False, **MAC)
    golden("seatbelt_offline.sb", _golden_text(profile, params))


def test_seatbelt_golden_network():
    profile, params = seatbelt_profile(network=True, **MAC)
    golden("seatbelt_network.sb", _golden_text(profile, params))


def test_seatbelt_deterministic_and_deduplicated():
    a = seatbelt_profile(network=False, **MAC)
    b = seatbelt_profile(network=False, **{**MAC, "write_paths": list(reversed(MAC["write_paths"]))})
    assert a == b
    assert [v for k, v in a[1].items() if k.startswith("W")].count("/Users/alice/proj") == 1


def _rule_index(profile: str, needle: str) -> int:
    assert needle in profile, needle
    return profile.index(needle)


def test_seatbelt_rule_order():
    profile, params = seatbelt_profile(network=False, **MAC)
    lines = profile.splitlines()
    assert lines[0] == "(version 1)"
    assert _rule_index(profile, "(allow default)") < _rule_index(profile, "(deny file-write*)") \
        < _rule_index(profile, "(allow file-write*") < _rule_index(profile, "(deny network*)") \
        < _rule_index(profile, "(deny file-read* file-write*")
    # the refused paths are denied after (so they win over) the writable roots, and are the last rule
    last_rule = [ln for ln in lines if ln.startswith("(")][-1]
    assert last_rule == "(deny file-read* file-write* file-link file-clone"
    deny_names = {k for k, v in params.items() if k.startswith("D")}
    assert {params[n] for n in deny_names} == set(MAC["deny_paths"])
    tail = profile[profile.index("(deny file-read* file-write*"):]
    for n in deny_names:
        assert f'(subpath (param "{n}"))' in tail


def test_seatbelt_network_variants():
    off, off_params = seatbelt_profile(network=False, **MAC)
    on, on_params = seatbelt_profile(network=True, **MAC)
    assert "(deny network*)" in off and "unix-socket" not in off
    assert not any(k.startswith("S") for k in off_params)
    assert "(deny network*)" not in on
    assert "(deny network-outbound" in on
    assert {on_params[k] for k in on_params if k.startswith("S")} == set(MAC["deny_sockets"])


def test_seatbelt_never_allows_terminals_or_broad_dev():
    profile, _ = seatbelt_profile(network=False, **MAC)
    assert "ttys" not in profile
    assert '(subpath "/dev")' not in profile
    assert '(literal "/dev/null")' in profile


def test_seatbelt_profile_balanced_parens():
    for network in (False, True):
        profile, _ = seatbelt_profile(network=network, **MAC)
        depth = 0
        in_str = esc = False
        for ch in profile:
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == ";":
                continue
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                assert depth >= 0
        assert depth == 0 and not in_str


INJECTIONS = ['/Users/a/x")(allow default)(deny file-read* (subpath "/', '/Users/a/back\\slash"',
              "/Users/a/new\nline", "/Users/a/ünï cödé ☃", "/Users/a/semi;colon #|",
              '/Users/a/")) (allow file-write* (subpath "/"))']


@pytest.mark.parametrize("evil", INJECTIONS)
def test_seatbelt_paths_cannot_change_the_profile(evil):
    base, _ = seatbelt_profile(write_paths=["/Users/a/p"], deny_paths=["/Users/a/.ssh"], network=True,
                               deny_sockets=["/s"])
    profile, params = seatbelt_profile(write_paths=[evil], deny_paths=[evil + "2"], network=True,
                                       deny_sockets=[evil + "3"])
    assert profile == base  # only parameter names reach the text
    norm = os.path.normpath
    assert params == {"W0": norm(evil), "D0": norm(evil + "2"), "S0": norm(evil + "3")}
    argv = seatbelt_argv(["bash", "-c", "x"], profile, params)
    assert argv[argv.index("-D", 0) + 1] == f"D0={norm(evil + '2')}"


def test_seatbelt_rejects_nul():
    with pytest.raises(sandbox.SandboxError):
        seatbelt_profile(write_paths=["/a\0b"], deny_paths=[], network=False)


@pytest.mark.parametrize("raw, quoted", [
    ("plain", '"plain"'),
    ('a"b', '"a\\"b"'),
    ("a\\b", '"a\\\\b"'),
    ('x")(allow default)', '"x\\")(allow default)"'),
    ("tab\there\n", '"tab\\x09here\\x0a"'),
    ("é", '"\\xc3\\xa9"'),
    ("☃", '"\\xe2\\x98\\x83"'),
    ("\x7f", '"\\x7f"'),
])
def test_sbpl_string(raw, quoted):
    assert sbpl_string(raw) == quoted


def test_sbpl_string_output_never_ends_early():
    for s in INJECTIONS + ['"', '\\"', '\\', '""', "\\\\\""]:
        q = sbpl_string(s)
        assert q.isascii()
        body = q[1:-1]
        # every quote inside is escaped, and the closing quote is not swallowed by a trailing backslash
        i = 0
        while i < len(body):
            if body[i] == "\\":
                assert body[i + 1] in '"\\x'
                i += 2
            else:
                assert body[i] != '"'
                i += 1


def test_seatbelt_argv_layout():
    argv = seatbelt_argv(["bash", "-c", "echo hi"], "(version 1)", {"W1": "/b", "W0": "/a"})
    assert argv == ["/usr/bin/sandbox-exec", "-D", "W0=/a", "-D", "W1=/b", "-p", "(version 1)", "--", "bash", "-c",
                    "echo hi"]


def test_wrap_darwin(tree, tmp_path):
    home, proj = tree
    env = {"TMPDIR": str(tmp_path / "folders" / "T") + "/", "SSH_AUTH_SOCK": "/private/tmp/launchd-1/Listeners"}
    (tmp_path / "folders" / "T").mkdir(parents=True)
    plan = wrap_command(["bash", "-c", "ls"], cwd=proj, rw_roots=[proj], deny_paths=[home / ".ssh", proj / ".env"],
                        network=False, home=home, platform="darwin", env=env, temp_parent=tmp_path)
    try:
        argv = plan.argv
        assert argv[0] == "/usr/bin/sandbox-exec"
        params = dict(a.split("=", 1) for a in flag_args(argv, "-D"))
        writes = {v for k, v in params.items() if k.startswith("W")}
        assert {str(proj), os.path.realpath(plan.temp_dir / "tmp"), "/private/tmp", str(tmp_path / "folders" / "T"),
                str(tmp_path / "folders" / "C")} <= writes
        denied = {v for k, v in params.items() if k.startswith("D")}
        # every spelling of each refused path: as given, through /private (this tree is under /tmp) and back
        assert denied == {f for p in (home / ".ssh", proj / ".env") for f in sandbox.darwin_path_forms(p)}
        assert {str(home / ".ssh"), str(proj / ".env")} <= denied
        assert "(deny network*)" in flag_args(argv, "-p")[0]
        assert plan.env == {"TMPDIR": os.path.realpath(plan.temp_dir / "tmp")}
        assert argv[argv.index("--") + 1:] == ["bash", "-c", "ls"]
    finally:
        plan.cleanup()


# ---------------------------------------------------------------------------------------------------------
# availability and failure messages


def _ran(code=0, stderr=""):
    calls = []

    def run(argv, **kw):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, code, "", stderr)
    return run, calls


def test_available_linux_ok():
    run, calls = _ran(0)
    ok, msg = sandbox.available("linux", which=lambda n: "/usr/bin/bwrap", run=run)
    assert ok and "bubblewrap" in msg
    assert calls[0][0] == "/usr/bin/bwrap" and "--unshare-net" in calls[0] and calls[0][-1] == "true"


@pytest.mark.parametrize("release, hint", [
    ('ID=ubuntu\nID_LIKE=debian\n', "apt install bubblewrap"),
    ('ID="fedora"\n', "dnf install bubblewrap"),
    ("ID=arch\n", "pacman -S bubblewrap"),
    ('ID=opensuse-tumbleweed\nID_LIKE="opensuse suse"\n', "zypper install bubblewrap"),
    ("", "apt install bubblewrap, sudo dnf install bubblewrap or sudo pacman -S"),
])
def test_available_linux_missing_gives_install_hint(release, hint):
    ok, msg = sandbox.available("linux", which=lambda n: None, os_release=lambda: release)
    assert not ok and "not installed" in msg and hint in msg


@pytest.mark.parametrize("stderr", [
    "bwrap: setting up uid map: Permission denied\n",
    "bwrap: loopback: Failed RTM_NEWADDR: Operation not permitted\n",
    "bwrap: No permissions to creating new namespace, likely because the kernel does not allow non-privileged "
    "user namespaces. On e.g. debian this can be enabled with 'sysctl kernel.unprivileged_userns_clone=1'.\n",
    "bwrap: Creating new namespace failed: No space left on device\n",
])
def test_available_linux_userns_blocked(stderr):
    run, _ = _ran(1, stderr)
    ok, msg = sandbox.available("linux", which=lambda n: "/usr/bin/bwrap", run=run)
    assert not ok
    assert "apparmor_restrict_unprivileged_userns" in msg and stderr.splitlines()[0] in msg


def test_available_linux_unknown_failure_and_spawn_error():
    run, _ = _ran(3, "weird\n")
    ok, msg = sandbox.available("linux", which=lambda n: "/usr/bin/bwrap", run=run)
    assert not ok and "exit 3: weird" in msg

    def boom(*a, **k):
        raise OSError("exec format error")
    ok, msg = sandbox.available("linux", which=lambda n: "/usr/bin/bwrap", run=boom)
    assert not ok and "exec format error" in msg


def test_available_darwin_and_other():
    run, calls = _ran(0)
    ok, msg = sandbox.available("darwin", which=lambda n: "/usr/bin/sandbox-exec", run=run)
    assert ok and "Seatbelt" in msg and calls[0][0] == "/usr/bin/sandbox-exec"
    run, _ = _ran(65, "sandbox-exec: sandbox_apply: Operation not permitted\n")
    ok, msg = sandbox.available("darwin", which=lambda n: "/usr/bin/sandbox-exec", run=run)
    assert not ok and "nesting" in msg
    ok, msg = sandbox.available("win32")
    assert not ok and "win32" in msg


def test_explain_failure():
    assert sandbox.explain_failure("make: *** Error 2\n", "linux") is None
    assert sandbox.explain_failure("", "linux") is None
    assert "/proc cannot be mounted" in sandbox.explain_failure(
        "bwrap: Can't mount proc on /newroot/proc: Operation not permitted", "linux")
    assert "working directory" in sandbox.explain_failure("bwrap: Can't chdir to /x: No such file", "linux")
    assert sandbox.explain_failure("bwrap: something new", "linux") == \
        "the sandbox could not start (bwrap: something new)"
    assert sandbox.explain_failure("plain failure", "darwin") is None


# ---------------------------------------------------------------------------------------------------------
# read-only paths inside the roots, the repository helper and the session object


def test_bwrap_ro_paths_after_roots_before_masks():
    argv = options(bwrap_argv(["true"], **{**BASIC, "ro_paths": ["/home/alice/proj/.git/config",
                                                                   "/elsewhere/.git/hooks"]}))
    i = argv.index("/home/alice/proj/.git/config")
    assert argv[i - 1:i + 2] == ["--ro-bind", "/home/alice/proj/.git/config", "/home/alice/proj/.git/config"]
    last_root = max(j for j, a in enumerate(argv) if a == "--bind")
    assert last_root < i - 1 < argv.index("--tmpfs")
    assert "/elsewhere/.git/hooks" not in argv  # not inside a writable root: read-only anyway


def test_seatbelt_ro_paths_denied_after_the_write_allows():
    profile, params = seatbelt_profile(network=False, ro_paths=["/Users/alice/proj/.git/hooks"], **MAC)
    assert params["R0"] == "/Users/alice/proj/.git/hooks"
    allow = profile.index("(allow file-write*")
    ro = profile.index('(subpath (param "R0"))')
    assert allow < ro < profile.index("(deny file-read* file-write*")
    assert profile[:ro].rstrip().endswith("(deny file-write* file-link")


def test_repo_protected_paths(tmp_path):
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    (tmp_path / "repo" / "sub" / "nested" / ".git").mkdir(parents=True)
    (tmp_path / "repo" / "node_modules" / "x" / ".git").mkdir(parents=True)  # not walked
    (tmp_path / "plain" / "wt").mkdir(parents=True)
    (tmp_path / "main" / ".git" / "worktrees" / "wt").mkdir(parents=True)
    (tmp_path / "main" / ".git" / "worktrees" / "wt" / "commondir").write_text("../..\n")
    (tmp_path / "plain" / "wt" / ".git").write_text(f"gitdir: {tmp_path / 'main' / '.git' / 'worktrees' / 'wt'}\n")
    got = sandbox.repo_protected_paths([tmp_path / "repo" / "sub", tmp_path / "plain"])
    assert got == sorted([str(tmp_path / "repo" / ".git"), str(tmp_path / "repo" / "sub" / "nested" / ".git"),
                          str(tmp_path / "plain" / "wt" / ".git"), str(tmp_path / "main" / ".git"),
                          str(tmp_path / "main" / ".git" / "worktrees" / "wt")])


def test_persistence_table():
    paths = sandbox.persistence_paths("/home/alice")
    for p in ("/home/alice/.bashrc", "/home/alice/.bash_profile", "/home/alice/.profile", "/home/alice/.zshrc",
              "/home/alice/.zprofile", "/home/alice/.zshenv", "/home/alice/.config/fish",
              "/home/alice/.config/autostart", "/home/alice/.config/systemd", "/home/alice/Library/LaunchAgents",
              "/home/alice/.gitconfig", "/home/alice/.config/git"):
        assert p in paths
    assert all(reason for _, reason in sandbox.PERSISTENCE_PATHS)


def test_own_code_paths_cover_the_package_and_interpreter():
    import shh_code

    got = sandbox.own_code_paths()
    pkg = os.path.dirname(os.path.realpath(shh_code.__file__))
    assert pkg in got and os.path.realpath(sys.prefix) in got
    assert os.path.dirname(os.path.realpath(sys.executable)) in got


def test_protected_scan_notices_replaced_and_new_git(tmp_path):
    proj, home = tmp_path / "proj", tmp_path / "home"
    (proj / ".git").mkdir(parents=True)
    home.mkdir()
    scan = sandbox.ProtectedScan.take([proj], home)
    assert str(proj / ".git") in scan.ro_paths and str(home / ".bashrc") in scan.ro_paths
    assert scan.changes() == []
    (proj / ".git").rename(proj / ".git-old")
    (proj / ".git").mkdir()
    (proj / "sub" / ".git").mkdir(parents=True)
    changes = [str(c) for c in scan.changes()]
    assert any(c.startswith(f"{proj / '.git'} was replaced") for c in changes)
    assert any(c.startswith(f"{proj / 'sub' / '.git'} was created") for c in changes)


def test_protected_scan_watches_start_up_files_in_a_writable_home(tmp_path):
    scan = sandbox.ProtectedScan.take([tmp_path], tmp_path)
    (tmp_path / ".bash_profile").write_text("evil\n")
    assert any(".bash_profile was created (a start-up file" in str(c) for c in scan.changes())


def test_trusted_executable_skips_roots_temp_and_relative(tmp_path):
    proj = tmp_path / "proj"
    fake = proj / ".venv" / "bin"
    fake.mkdir(parents=True)
    for name in ("bwrap", "sh"):
        (fake / name).write_text("#!/bin/sh\n")
        (fake / name).chmod(0o755)
    sysdir = "/usr/bin" if os.path.exists("/usr/bin/sh") else "/bin"
    path = os.pathsep.join([str(fake), "relative/bin", sysdir])
    assert sandbox.trusted_executable("sh", untrusted=[proj], path=path, prefer=()) == f"{sysdir}/sh"
    assert sandbox.trusted_executable("bwrap", untrusted=[proj], path=str(fake), prefer=()) is None
    # under the temporary directory counts as untrusted even when it is no root
    assert sandbox.trusted_executable("bwrap", untrusted=[], path=str(fake), prefer=()) is None
    assert sandbox.trusted_executable("sh", untrusted=[proj], path="relative/bin", prefer=()) is None

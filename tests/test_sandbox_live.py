"""Live bubblewrap runs: what sandbox.wrap_command plans must actually hold on this machine.

Skipped (with bubblewrap's own reason) off Linux, when bwrap is missing, or when the kernel refuses the user
namespaces it needs. The test directories live under /var/tmp, not /tmp, because the sandbox replaces /tmp
with a private one and a test tree under the host's /tmp would simply be invisible inside."""
import json
import os
import random
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

from shh_code import sandbox

if not sys.platform.startswith("linux"):
    pytest.skip("bubblewrap sandbox tests run on Linux only", allow_module_level=True)
_OK, _WHY = sandbox.available("linux")
if not _OK:
    pytest.skip(f"bubblewrap unusable here: {_WHY}", allow_module_level=True)

pytestmark = pytest.mark.timeout(30)


@pytest.fixture
def host_dir():
    base = "/var/tmp"
    if not os.access(base, os.W_OK):
        pytest.skip("/var/tmp is not writable; the live sandbox tests need a host directory outside /tmp")
    d = Path(tempfile.mkdtemp(prefix="shh-sbx-test-", dir=base))
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def layout(host_dir):
    home = host_dir / "home"
    proj = home / "proj"
    (proj / "secrets").mkdir(parents=True)
    (proj / "secrets" / "token").write_text("s3cret")
    (proj / ".env").write_text("TOKEN=s3cret\n")
    (home / ".ssh").mkdir()
    (home / ".ssh" / "config").write_text("Host prod\n")
    (home / "notes.txt").write_text("readable\n")
    (host_dir / "outside").mkdir()
    return home, proj


def run(script: str, *, cwd, rw_roots, deny_paths=(), network=False, home, env=None, timeout=20):
    plan = sandbox.wrap_command(["bash", "-c", script], cwd=cwd, rw_roots=rw_roots, deny_paths=deny_paths,
                                network=network, home=home, platform="linux",
                                env=os.environ if env is None else env)
    try:
        res = subprocess.run(plan.argv, env=plan.environ(os.environ if env is None else env),
                             stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout,
                             start_new_session=True)
    finally:
        plan.cleanup()
    assert sandbox.explain_failure(res.stderr, "linux") is None, res.stderr
    return res


def lines(res) -> dict[str, str]:
    """key=value lines printed by a test script."""
    return dict(ln.split("=", 1) for ln in res.stdout.splitlines() if "=" in ln)


def test_writes_only_inside_roots(layout, host_dir):
    home, proj = layout
    res = run(f"""
        echo a > {proj}/made.txt && echo proj=ok || echo proj=fail
        echo b > {host_dir}/outside/x.txt 2>/dev/null && echo outside=ok || echo outside=fail
        echo c > {home}/x.txt 2>/dev/null && echo home=ok || echo home=fail
        touch /usr/shh-sbx-x 2>/dev/null && echo usr=ok || echo usr=fail
        """, cwd=proj, rw_roots=[proj], home=home)
    assert lines(res) == {"proj": "ok", "outside": "fail", "home": "fail", "usr": "fail"}
    assert (proj / "made.txt").read_text() == "a\n"
    assert not (host_dir / "outside" / "x.txt").exists() and not (home / "x.txt").exists()


def test_symlinked_root_is_writable(layout, host_dir):
    home, proj = layout
    link = host_dir / "proj-link"
    link.symlink_to(proj)
    res = run("echo z > via-link.txt && echo w=ok", cwd=link, rw_roots=[link], home=home)
    assert lines(res) == {"w": "ok"}
    assert (proj / "via-link.txt").read_text() == "z\n"


def test_refused_paths_unreadable_also_inside_root(layout):
    home, proj = layout
    res = run(f"""
        echo "ssh=[$(cat {home}/.ssh/config 2>/dev/null)]"
        echo "sshls=[$(ls -A {home}/.ssh)]"
        echo "notes=[$(cat {home}/notes.txt)]"
        echo "env=[$(cat .env 2>/dev/null)]"
        echo hacked > .env 2>/dev/null && echo envwrite=ok || echo envwrite=fail
        echo "secrets=[$(ls -A secrets)]"
        touch secrets/new 2>/dev/null && echo secretswrite=ok || echo secretswrite=fail
        echo "token=[$(cat secrets/token 2>/dev/null)]"
        """, cwd=proj, rw_roots=[proj], deny_paths=[home / ".ssh", proj / ".env", proj / "secrets"], home=home)
    assert lines(res) == {"ssh": "[]", "sshls": "[]", "notes": "[readable]", "env": "[]", "envwrite": "fail",
                          "secrets": "[]", "secretswrite": "fail", "token": "[]"}
    assert (proj / ".env").read_text() == "TOKEN=s3cret\n"


def test_no_network(layout):
    home, proj = layout
    probe = ("import socket\n"
             "try:\n"
             "    socket.create_connection(('1.1.1.1', 443), timeout=3); print('connect=ok')\n"
             "except OSError as e:\n"
             "    print('connect=fail')\n")
    res = run(f"cat /proc/net/dev; {sys.executable} -c \"{probe}\"", cwd=proj, rw_roots=[proj], home=home)
    ifaces = {ln.split(":")[0].strip() for ln in res.stdout.splitlines() if ":" in ln and "|" not in ln}
    assert ifaces == {"lo"}
    assert lines(res)["connect"] == "fail"


def test_network_on_shares_host_interfaces(layout):
    home, proj = layout
    res = run("cat /proc/net/dev", cwd=proj, rw_roots=[proj], network=True, home=home)
    inside = {ln.split(":")[0].strip() for ln in res.stdout.splitlines() if ":" in ln and "|" not in ln}
    host = {ln.split(":")[0].strip() for ln in Path("/proc/net/dev").read_text().splitlines()
            if ":" in ln and "|" not in ln}
    assert inside == host


def test_private_tmp(layout):
    home, proj = layout
    token = f"shh-sbx-{os.getpid()}-{random.randrange(10**9)}"
    host_file = Path("/tmp") / f"{token}-host"
    host_file.write_text("host")
    try:
        res = run(f"""
            test -e /tmp/{token}-host && echo seehost=yes || echo seehost=no
            echo inside > /tmp/{token}-inside && echo write=ok
            echo tmpdir=$TMPDIR
            """, cwd=proj, rw_roots=[proj], home=home)
        assert lines(res) == {"seehost": "no", "write": "ok", "tmpdir": "/tmp"}
        assert not (Path("/tmp") / f"{token}-inside").exists()
    finally:
        host_file.unlink()


def test_proc_shows_only_the_sandbox(layout):
    home, proj = layout
    res = run("""
        echo root=$(readlink /proc/self/root)
        echo init=$(xargs -0 -n1 < /proc/1/cmdline | head -1)
        echo pids=$(ls /proc | grep '^[0-9]*$' | tr '\n' ' ')
        echo nnp=$(awk '/NoNewPrivs/ {print $2}' /proc/self/status)
        echo capeff=$(awk '/CapEff/ {print $2}' /proc/self/status)
        """, cwd=proj, rw_roots=[proj], home=home)
    got = lines(res)
    assert got["root"] == "/"
    assert os.path.basename(got["init"]) == "bwrap"  # pid 1 is bubblewrap's reaper, not the host's init
    pids = [int(p) for p in got["pids"].split()]
    assert 1 in pids and len(pids) < 10
    assert os.getpid() not in pids and os.getppid() not in pids  # the host's processes are not visible
    assert got["nnp"] == "1" and int(got["capeff"], 16) == 0


def _sleeps(marker: str) -> list[int]:
    """Host pids of the processes running exactly `sleep <marker>`."""
    want = b"sleep\0" + marker.encode() + b"\0"
    out = []
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                if (d / "cmdline").read_bytes() == want:
                    out.append(int(d.name))
            except OSError:
                continue
    return out


def _wait_until(pred, seconds: float) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.05)
    return pred()


def _sleep_marker() -> str:
    return f"{300 + random.randrange(100)}.{random.randrange(10**8):08d}"


def test_child_dies_with_parent(layout):
    home, proj = layout
    marker = _sleep_marker()
    plan = sandbox.wrap_command(["sleep", marker], cwd=proj, rw_roots=[proj], deny_paths=[], network=False,
                                home=home, platform="linux")
    helper = ("import json, subprocess, sys, time\n"
              "p = subprocess.Popen(json.loads(sys.argv[1]))\n"
              "print('ready', flush=True)\n"
              "time.sleep(60)\n")
    parent = subprocess.Popen([sys.executable, "-c", helper, json.dumps(plan.argv)], stdout=subprocess.PIPE,
                              env=plan.environ(os.environ), start_new_session=True)
    try:
        assert parent.stdout.readline().strip() == b"ready"
        assert _wait_until(lambda: any(_sleeps(marker)), 5)
        parent.kill()  # SIGKILL: no chance to clean up; the kernel's parent-death signal has to do it
        parent.wait()
        assert _wait_until(lambda: not _sleeps(marker), 5), "sandboxed sleep outlived its parent"
    finally:
        try:
            os.killpg(parent.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        parent.wait()
        plan.cleanup()


def test_process_group_kill_takes_everything(layout):
    """What the Bash tool does on timeout or Ctrl-C (killpg of the group it started) still ends every process
    in the sandbox, although --new-session moved the command into a session of its own."""
    home, proj = layout
    marker = _sleep_marker()
    plan = sandbox.wrap_command(["bash", "-c", f"sleep {marker} & sleep {marker}"], cwd=proj, rw_roots=[proj],
                                deny_paths=[], network=False, home=home, platform="linux")
    proc = subprocess.Popen(plan.argv, env=plan.environ(os.environ), start_new_session=True,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        assert _wait_until(lambda: len(_sleeps(marker)) == 2, 5)
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        assert _wait_until(lambda: not _sleeps(marker), 5)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        plan.cleanup()


def test_background_jobs_end_with_the_command(layout):
    home, proj = layout
    marker = _sleep_marker()
    run(f"sleep {marker} & echo started", cwd=proj, rw_roots=[proj], home=home)
    assert _wait_until(lambda: not _sleeps(marker), 5)


def test_daemon_sockets_unreachable(layout, host_dir):
    home, proj = layout
    path = host_dir / "agent.sock"
    server = socket.socket(socket.AF_UNIX)
    server.bind(str(path))
    server.listen()
    probe = ("import socket, sys\n"
             "for p in sys.argv[1:]:\n"
             "    s = socket.socket(socket.AF_UNIX)\n"
             "    try:\n"
             "        s.connect(p); print(p + '=connected')\n"
             "    except OSError:\n"
             "        print(p + '=refused')\n")
    targets = [str(path)] + [p for p in ("/run/docker.sock", "/var/run/docker.sock")
                             if os.path.exists(p) and os.access(p, os.W_OK)]
    env = {**os.environ, "SSH_AUTH_SOCK": str(path)}
    try:
        res = run(f"echo sock=${{SSH_AUTH_SOCK:-unset}}; {sys.executable} -c \"{probe}\" {' '.join(targets)}",
                  cwd=proj, rw_roots=[proj], home=home, env=env)
        got = lines(res)
        assert got.pop("sock") == "unset"
        assert got == {t: "refused" for t in targets}
        # and the same check from outside proves the socket is live
        c = socket.socket(socket.AF_UNIX)
        c.connect(str(path))
        c.close()
    finally:
        server.close()


def test_daemon_sockets_unreachable_with_network(layout, host_dir):
    """Turning the network on must not hand out the Docker socket or the ssh agent."""
    home, proj = layout
    path = host_dir / "agent.sock"
    server = socket.socket(socket.AF_UNIX)
    server.bind(str(path))
    server.listen()
    try:
        res = run(f"{sys.executable} -c \"import socket; s = socket.socket(socket.AF_UNIX); s.connect('{path}')\" "
                  "2>/dev/null && echo c=connected || echo c=refused", cwd=proj, rw_roots=[proj], home=home,
                  network=True, env={**os.environ, "SSH_AUTH_SOCK": str(path)})
        assert lines(res) == {"c": "refused"}
    finally:
        server.close()

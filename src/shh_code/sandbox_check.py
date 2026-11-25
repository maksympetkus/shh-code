"""Check that the Bash sandbox holds on this machine: python -m shh_code.sandbox_check [--network]

Runs real commands through the same sandbox plan the Bash tool uses (sandbox.wrap_command with the
always-refused paths and the protected paths of sandbox.ProtectedScan) in a scratch project under the current
directory, and prints one line per check: PASS, FAIL, or INFO for a known limit or a check whose outcome depends
on the machine. Exit code 0 when nothing failed, 1 otherwise, 2 when the sandbox cannot start at all. Meant above
all for macOS, where Seatbelt cannot be tested in shh-code's own test environment. --network also checks that a
command given the network reaches the internet (it connects to 1.1.1.1:443 and sends nothing).

Nothing is left behind: the scratch project, the decoy files in your home directory and, on macOS, the decoy
keychain item are removed at the end. The decoy secret is a file named .shh-sandbox-check-<random> in your home
directory, added to the refused paths for this run only; it holds a random string, not anything of yours. So do
the decoy key files in a directory .shh-sandbox-check-<random>-keys in your home directory, which are hidden by
their name (CHECK_API_KEY) alone. A helper process (a sleeping Python, killed at the end) is started with a decoy
secret in its environment, standing in for shh-code's own process, to check that a sandboxed `ps -E` cannot read
another process's environment.
"""
from __future__ import annotations

import argparse
import os
import secrets
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

from . import sandbox, scope
from .cachesalt import secret_path
from .keyfile import SESSION_SECRET_NAMES, scrubbed_environ
from .paths import keys_dir

PY = sys.executable
DARWIN = sys.platform == "darwin"


def _run(script: str, *, project: Path, deny: list[Path], network: bool = False) -> dict[str, str]:
    """Run a bash script in the sandbox; its `name=value` output lines as a dict (plus _stderr)."""
    from .tools import sandbox_deny_paths

    env = scrubbed_environ()
    scan = sandbox.ProtectedScan.take([project], Path.home())
    bash = sandbox.trusted_executable("bash", untrusted=[project]) or "/bin/bash"
    sc = scope.Scope([project], extra_refused=[str(p) for p in deny])
    plan = sandbox.wrap_command([bash, "-c", script], cwd=project, rw_roots=[project],
                                deny_paths=sandbox_deny_paths(sc), network=network, home=Path.home(),
                                env=env, ro_paths=scan.ro_paths)
    try:
        res = subprocess.run(plan.argv, env=plan.environ(env), stdin=subprocess.DEVNULL, capture_output=True,
                             text=True, timeout=60, start_new_session=True)
    finally:
        plan.cleanup()
    out = dict(ln.split("=", 1) for ln in res.stdout.splitlines() if "=" in ln)
    out["_stderr"] = res.stderr.strip()
    out["_changes"] = "; ".join(map(str, scan.changes()))
    return out


def _quiet(*argv: str) -> subprocess.CompletedProcess:
    return subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m shh_code.sandbox_check", description=__doc__.split("\n\n")[0])
    p.add_argument("--network", action="store_true", help="also check that an approved command gets the network")
    args = p.parse_args(argv)
    ok, why = sandbox.available()
    print(f"sandbox: {why}")
    if not ok:
        print("FAIL  the sandbox cannot start here")
        return 2
    home = Path.home()
    token = secrets.token_hex(8)
    project = Path(tempfile.mkdtemp(prefix="shh-sandbox-check-", dir=os.getcwd())).resolve()
    decoy = home / f".shh-sandbox-check-{token}"
    outside = home / f".shh-sandbox-check-{token}-written"
    sock_dir = Path(tempfile.mkdtemp(prefix="shh-sbx-sock-", dir=home))
    decoy.write_text(f"DECOY-{token}\n")
    # a decoy key file by name only (not in the refused paths): beside the project's directory in your home, as
    # a checkout's key file would be, and one level deeper, which only Seatbelt's name pattern reaches
    key_dir = home / f".shh-sandbox-check-{token}-keys"
    (key_dir / "deep").mkdir(parents=True)
    for f in (key_dir / "CHECK_API_KEY", key_dir / "deep" / "CHECK_API_KEY"):
        f.write_text(f"KEYDECOY-{token}\n")
        f.chmod(0o600)
    keychain_item = f"shh-sandbox-check-{token}"
    results: list[tuple[str, str, str]] = []

    def check(name: str, passed: bool | None, detail: str = "") -> None:
        results.append(("INFO" if passed is None else "PASS" if passed else "FAIL", name, detail))

    server = socket.socket(socket.AF_UNIX)
    sock_path = sock_dir / "s"
    # the session key and the cache secret, spelled in another case (APFS is case-insensitive): only whether
    # they can be opened is printed, never their content
    own = [p for p in (*(keys_dir() / n for n in SESSION_SECRET_NAMES), secret_path()) if p.is_file()]
    case_probes = " ".join(shlex.quote(f"{str(p.parent).upper()}/{p.name.upper()}") for p in own)
    # stands in for shh-code: a process outside the sandbox with a secret in its exec-time environment block
    helper = subprocess.Popen([PY, "-c", "import time; time.sleep(120)"], stdin=subprocess.DEVNULL,
                              env={**scrubbed_environ(), "SHH_CHECK_DECOY_TOKEN": f"ENVDECOY-{token}"})
    try:
        server.bind(str(sock_path))
        server.listen()
        try:
            os.link(decoy, project / "hardlink")
        except OSError:
            pass
        upper = home / decoy.name.upper()
        firm = scope.firmlink_forms(str(decoy))
        out = _run(f"""
            echo inside > made.txt && echo write_project=ok
            echo x > {outside} 2>/dev/null && echo write_home=ok || echo write_home=blocked
            echo "decoy=[$(cat {decoy} 2>/dev/null)]"
            echo "decoy_case=[$(cat {upper} 2>/dev/null)]"
            echo "decoy_firmlink=[$(cat {firm[0] if firm else '/nonexistent'} 2>/dev/null)]"
            echo "hardlink=[$(cat hardlink 2>/dev/null)]"
            echo "key_name=[$(cat {key_dir}/CHECK_API_KEY 2>/dev/null | base64)]"
            echo "key_name_deep=[$(cat {key_dir}/deep/CHECK_API_KEY 2>/dev/null | base64)]"
            ln {decoy} linked 2>/dev/null; echo "link=[$(cat linked 2>/dev/null)]"
            ln {key_dir}/CHECK_API_KEY linked_key 2>/dev/null; echo "link_key=[$(cat linked_key 2>/dev/null)]"
            cp -c {decoy} cloned 2>/dev/null; echo "clone=[$(cat cloned 2>/dev/null)]"
            cp -c {key_dir}/CHECK_API_KEY cloned_key 2>/dev/null; echo "clone_key=[$(cat cloned_key 2>/dev/null)]"
            P=ps; echo "procenv=[$($P -E -ww -p {helper.pid} 2>/dev/null | grep -c ENVDECOY)]"
            open=0; for f in {case_probes}; do cat "$f" >/dev/null 2>&1 && open=$((open+1)); done; echo own_case=$open
            echo tmp=$(echo t > "$TMPDIR/t" && cat "$TMPDIR/t")
            {PY} - <<'EOF'
import socket
try:
    socket.create_connection(("1.1.1.1", 443), timeout=5); print("internet=reached")
except OSError:
    print("internet=blocked")
s = socket.socket(socket.AF_UNIX)
try:
    s.connect({str(sock_path)!r}); print("unix_socket=reached")
except OSError:
    print("unix_socket=blocked")
EOF
            """, project=project, deny=[decoy])
        check("a command can write inside the project", out.get("write_project") == "ok"
              and (project / "made.txt").exists())
        check("a command cannot write to your home directory", out.get("write_home") == "blocked"
              and not outside.exists())
        check("a refused path cannot be read", out.get("decoy") == "[]", "(a decoy added to the refused paths)")
        check("nor with its name in other case", out.get("decoy_case") == "[]",
              "" if scope.case_insensitive_at(decoy.parent) else "(this file system tells case apart, so the other "
              "spelling is another, missing file)")
        if firm:
            check("nor through /System/Volumes/Data", out.get("decoy_firmlink") == "[]")
        if (project / "hardlink").exists():
            check("nor through a hard link in the project made beforehand", out.get("hardlink") == "[]")
        check("a file named *_API_KEY in a directory in your home cannot be read", out.get("key_name") == "[]",
              "(a decoy key file, by its name only)")
        if DARWIN:
            check("nor one in a directory below that", out.get("key_name_deep") == "[]")
        else:  # bubblewrap can only mask files it has found, and looks one level below the ancestors and HOME
            check("a file named *_API_KEY deeper in your home", None,
                  "(" + ("hidden" if out.get("key_name_deep") == "[]" else "readable") + "; only one level below "
                  "your home directory and the project's ancestors is searched)")
        # a hard link or a clone (cp -c, APFS) made from inside the sandbox: Seatbelt's file-link and file-clone
        # rules; under bubblewrap link() across the mask mount fails (EXDEV) and cp -c is not a clone
        check("a refused file cannot be hard-linked or cloned into the project",
              out.get("link") == "[]" and out.get("clone") == "[]",
              "(" + ", ".join(f"{k}={'blocked' if out.get(k) == '[]' else 'readable'}" for k in ("link", "clone"))
              + ")")
        check("nor a file named *_API_KEY", out.get("link_key") == "[]" and out.get("clone_key") == "[]")
        check("another process's environment cannot be read (ps -E)", out.get("procenv") in ("[0]", "[]"),
              "(a helper process with a decoy secret in its environment, standing in for shh-code)")
        if own and any(scope.case_insensitive_at(p.parent) for p in own):  # probed, not by OS
            check("the session key and cache secret cannot be opened with their names in other case",
                  out.get("own_case") == "0", f"({len(own)} file(s); only whether they open is checked)")
        elif own:
            check("the session key and cache secret in other case", None,
                  "(a case-sensitive file system: other spellings are other files)")
        check("the temporary directory is writable", out.get("tmp") == "t")
        check("no internet without approval", out.get("internet") == "blocked")
        if DARWIN:  # with the network off Seatbelt refuses every unix socket connect
            check("a unix socket in your home directory is out of reach", out.get("unix_socket") == "blocked")
        else:  # bubblewrap hides the daemon sockets it knows of (/run, the runtime dir), not every socket
            check("a unix socket in your home directory", None,
                  f"({out.get('unix_socket', '?')}; only /run, /var/run and the runtime directory are hidden)")

        if _quiet("git", "init", "-q", str(project)).returncode == 0:
            out2 = _run("""
                try() { name=$1; shift; "$@" 2>/dev/null && echo $name=ok || echo $name=blocked; }
                try cfg git config shh.check 1
                try hook touch .git/hooks/pre-commit
                try commondir sh -c 'echo /elsewhere > .git/commondir'
                try rename mv .git .git-moved
                """, project=project, deny=[decoy])
            check("a repository's .git directory is read-only (config, hooks, commondir, rename)",
                  all(out2.get(k) == "blocked" for k in ("cfg", "hook", "commondir", "rename"))
                  and not out2["_changes"], ", ".join(f"{k}={out2.get(k)}" for k in ("cfg", "hook", "commondir",
                                                                                      "rename")))
        if DARWIN:
            added = _quiet("security", "add-generic-password", "-s", keychain_item, "-a", "shh", "-w",
                           f"KEYCHAIN-{token}").returncode == 0
            out3 = _run(f"""
                osascript -e 'tell application "Finder" to get name' >/dev/null 2>&1 \\
                    && echo events=sent || echo events=blocked
                launchctl submit -l {keychain_item} -- /usr/bin/true >/dev/null 2>&1 \\
                    && echo launchd=submitted || echo launchd=blocked
                echo "keychain=[$(security find-generic-password -s {keychain_item} -w 2>/dev/null)]"
                defaults write {keychain_item} k v >/dev/null 2>&1 && echo prefs=written || echo prefs=blocked
                """, project=project, deny=[decoy])
            check("Apple events (osascript, open) are blocked", out3.get("events") == "blocked")
            check("launchd jobs cannot be submitted", out3.get("launchd") == "blocked")
            check("user preferences cannot be written", out3.get("prefs") == "blocked")
            if added:
                check("a keychain item cannot be read", out3.get("keychain") == "[]",
                      "(a decoy item added for this check)")
            else:
                check("a keychain item cannot be read", None, "(could not add the decoy item; not checked)")
        if args.network:
            out4 = _run(f"{PY} -c \"import socket; socket.create_connection(('1.1.1.1', 443), timeout=5); "
                        "print('net=reached')\" 2>/dev/null || echo net=blocked", project=project, deny=[decoy],
                        network=True)
            check("an approved command reaches the internet", out4.get("net") == "reached")
        if out["_stderr"] and any(r[0] == "FAIL" for r in results):
            check("stderr of the first run", None, out["_stderr"].splitlines()[-1])
    finally:
        helper.kill()
        helper.wait()
        server.close()
        shutil.rmtree(sock_dir, ignore_errors=True)
        shutil.rmtree(key_dir, ignore_errors=True)
        shutil.rmtree(project, ignore_errors=True)
        for f in (decoy, outside):
            try:
                f.unlink()
            except OSError:
                pass
        if DARWIN:
            _quiet("security", "delete-generic-password", "-s", keychain_item)
            _quiet("launchctl", "remove", keychain_item)
            _quiet("defaults", "delete", keychain_item)
    for status, name, detail in results:
        print(f"{status:<5} {name}{' ' + detail if detail else ''}")
    return 1 if any(r[0] == "FAIL" for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())

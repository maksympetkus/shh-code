"""Failure modes of the installed CLI, each run as a real subprocess (tests/cli_child.py: cli.main() with an
offline fake backend, or the real Tinfoil backend on a network that fails): the documented exit code, a clear
message, and never a Python traceback. Then Ctrl-C under a pseudo-terminal at each phase of a run. Every run
has its own HOME and SHH_HOME under tmp_path and a fake key; nothing touches the network or the real ~/.shh.

The subprocess cases are started all at once in a thread pool (one module fixture) and the parametrised tests
check their results, so the matrix costs about as long as its slowest case."""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from shh_code import cli
from shh_code.escwatch import PROMPT_GRACE

CHILD = str(Path(__file__).with_name("cli_child.py"))
FAKE_KEY = "tf-FAKEKEY-exit-codes-0123456789abcdef"
SID = "0123456789abcdef"
ROOT = os.geteuid() == 0 if hasattr(os, "geteuid") else False


def child_env(root: Path, conf: dict | None = None, *, key: bool = True, shh: str | None = None) -> dict:
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("SHH_", "XDG_", "TINFOIL_", "NO_COLOR")) and "proxy" not in k.lower()}
    env.update(HOME=str(root / "home"), SHH_HOME=str(root / "shh") if shh is None else shh, LANG="C.UTF-8",
               PYTHONIOENCODING="utf-8", SHH_TEST_CHILD=json.dumps(conf or {}))
    if key:
        env["TINFOIL_API_KEY"] = FAKE_KEY
    return env


def make_session(root: Path, *extra: str) -> str:
    """A real saved session (one turn with the fake backend); its id."""
    subprocess.run([sys.executable, CHILD, "-p", "hello", *extra], cwd=root / "proj", env=child_env(root),
                   stdin=subprocess.DEVNULL, capture_output=True, timeout=60, check=True)
    return next((root / "shh" / "sessions").glob("*/*.vcs")).stem


def session_file(root: Path) -> Path:
    return next((root / "shh" / "sessions").glob("*/*.vcs"))


def damage_session(root: Path) -> None:
    make_session(root)
    p = session_file(root)
    p.write_bytes(os.urandom(p.stat().st_size))


def wrong_session_key(root: Path) -> None:
    make_session(root)
    k = root / "shh" / "keys" / "session_key"
    k.write_bytes(os.urandom(k.stat().st_size))


def memory_file(root: Path, how: str) -> None:
    code = ("import os, sys; os.chdir(sys.argv[1]); from shh_code.memory import MemoryStore; "
            "from shh_code.sessions import SessionStore; from shh_code.recorder import project_root; "
            "MemoryStore(SessionStore(), project_root()).add('user', 'a title', 'a body', 'user')")
    subprocess.run([sys.executable, "-c", code, str(root / "proj")], env=child_env(root), capture_output=True,
                   timeout=60, check=True)
    p = root / "shh" / "memory" / "user.vcm"
    if how == "garbage":
        p.write_bytes(os.urandom(p.stat().st_size))
    elif how == "000":
        p.chmod(0)


def settings_file(content: str | None, mode: int | None = None):
    def setup(root: Path) -> None:
        p = root / "shh" / "settings.json"
        p.parent.mkdir(mode=0o700)
        if content is None:
            p.mkdir()
        else:
            p.write_text(content)
        if mode is not None:
            p.chmod(mode)
    return setup


def many_sessions(root: Path) -> None:
    """Enough sessions for `sessions list` to fill a pipe (copies of one under other ids: listed as unreadable)."""
    make_session(root)
    src = session_file(root)
    for i in range(1200):
        shutil.copyfile(src, src.with_name(f"{0xa000000000000000 + i:016x}.vcs"))


def read_only_home(root: Path) -> None:
    (root / "shh").mkdir(mode=0o500)


def under_a_file(root: Path) -> None:
    (root / "afile").write_text("x")


# id -> (argv, expected exit code, message substring, options)
#   setup(root), conf (SHH_TEST_CHILD), key=False, shh=SHH_HOME (with {root}), stdin text, shell pipeline
#   (with {child}), skip_root
CASES = {
    "unknown-flag": (["--bogus"], 2, "unrecognized arguments: --bogus", {}),
    "unknown-word": (["bogus"], 2, "unrecognized arguments: bogus", {}),
    "unknown-subcommand": (["sessions", "bogus"], 2, "invalid choice: 'bogus'", {}),
    "memory-unknown-subcommand": (["memory", "bogus"], 2, "invalid choice: 'bogus'", {}),
    "chat-unknown-flag": (["chat", "--bogus"], 2, "unrecognized arguments: --bogus", {}),
    "bad-model": (["--model", "nope", "-p", "hi"], 2, "model 'nope' (from --model) is not allowed", {}),
    "bad-model-env": (["-p", "hi"], 2, "(from SHH_CODE_MODEL) is not allowed", {"env": {"SHH_CODE_MODEL": "nope"}}),
    "empty-model": (["--model", "", "-p", "hi"], 2, "model must be a model id", {}),
    "session-id-malformed": (["--session-id", "XYZ", "-p", "hi"], 2, "16 lowercase hex digits", {}),
    "session-id-nonexistent": (["-r", SID, "-p", "hi"], 2, f"no session matches '{SID}'", {}),
    "session-id-path": (["-r", "../../etc", "-p", "hi"], 2, "not a session id", {}),
    "session-id-taken": (["--session-id", SID, "-p", "hi"], 2, "that session already exists",
                         {"setup": lambda r: make_session(r, "--session-id", SID)}),
    "empty-prompt": (["-p", ""], 2, "-p needs a prompt", {}),
    "missing-key": (["-p", "hi"], 2, "no Tinfoil API key found", {"key": False}),
    "missing-key-repl": ([], 2, "no Tinfoil API key found", {"key": False}),
    "settings-bad-json": (["-p", "hi"], 2, "is not valid JSON", {"setup": settings_file("{bad")}),
    "settings-wrong-type": (["-p", "hi"], 2, "model must be a model id such as glm-5-3 (got 5)",
                            {"setup": settings_file('{"model": 5}')}),
    "settings-not-object": (["-p", "hi"], 2, "must hold a JSON object", {"setup": settings_file("[1, 2]")}),
    "settings-directory": (["-p", "hi"], 2, "is not a regular file", {"setup": settings_file(None)}),
    "settings-mode-000": (["-p", "hi"], 2, "Permission denied", {"setup": settings_file("{}", 0), "skip_root": True}),
    "session-damaged-c": (["-c", "-p", "hi"], 2, "the file is damaged or was tampered with",
                          {"setup": damage_session}),
    "session-damaged-show": (["sessions", "show", "SID"], 2, "cannot read the session: the file is damaged",
                             {"setup": damage_session}),
    "session-damaged-list": (["sessions", "list"], 0, "unreadable: session", {"setup": damage_session}),
    "session-wrong-key-r": (["-r", "SID", "-p", "hi"], 2, "session_key is corrupt", {"setup": wrong_session_key}),
    "session-truncated-c": (["-c", "-p", "hi"], 0, "incomplete record",
                            {"setup": lambda r: (make_session(r), session_file(r).write_bytes(
                                session_file(r).read_bytes()[:-40]))}),
    "memory-damaged-p": (["-p", "hi"], 0, "memory is off for this run", {"setup": lambda r: memory_file(r, "garbage")}),
    "memory-damaged-list": (["memory", "list"], 2, "the user memory file is corrupt",
                            {"setup": lambda r: memory_file(r, "garbage")}),
    "memory-mode-000": (["memory", "list"], 2, "Permission denied",
                        {"setup": lambda r: memory_file(r, "000"), "skip_root": True, "absent": "symlink"}),
    "home-relative": (["-p", "hi"], 2, "SHH_HOME must be an absolute path", {"shh": "rel/dir"}),
    "home-relative-subcommand": (["sessions", "list"], 2, "SHH_HOME must be an absolute path", {"shh": "rel/dir"}),
    "home-root": (["-p", "hi"], 2, "SHH_HOME must be a directory of its own", {"shh": "/"}),
    "home-under-a-file": (["-p", "hi"], 2, "Not a directory", {"shh": "{root}/afile/shh", "setup": under_a_file}),
    "home-missing-parents": (["-p", "hi"], 0, "saved encrypted", {"shh": "{root}/no/such/dir/shh"}),
    "home-read-only": (["-p", "hi"], 0, "Could not save this turn",
                       {"setup": read_only_home, "skip_root": True}),
    "salt-rotate-read-only": (["--cache-salt-rotate", "-p", "hi"], 2, "could not rotate the cache salt",
                              {"setup": read_only_home, "skip_root": True}),
    "no-tty-repl": ([], 0, "/help commands", {}),
    "no-tty-pipe-repl": ([], 0, "QUICK-HELLO", {"stdin": "hello\n"}),
    "no-tty-pipe-p": (["-p", "summarise"], 0, "QUICK-</STDIN>", {"stdin": "piped stdin\n"}),
    "no-tty-resume-picker": (["-r"], 2, "needs a terminal to pick from", {}),
    "no-tty-bash-denied": (["-p", "runbash"], 4, "no terminal to ask the user on", {}),
    "no-tty-bash-yes": (["-p", "runbash", "--yes"], 4, "--yes does not cover Bash", {}),
    "voice-with-p": (["voice", "-p", "x"], 2, "voice mode is interactive", {}),
    "key-out-of-credit-p": (["-p", "hi"], 5, "out of credit", {"conf": {"key_error": 402}}),
    "key-rejected-p": (["-p", "hi"], 5, "rejected the API key", {"conf": {"key_error": 401}}),
    "key-rate-limited-p": (["-p", "hi"], 5, "rate limiting", {"conf": {"key_error": 429}}),
    "key-rejected-repl": ([], 2, "rejected the API key", {"conf": {"key_error": 401}}),
    "network-refused": (["-p", "hi"], 3, "connection refused",
                        {"conf": {"backend": "tinfoil", "net": "refused", "no_retry": True}}),
    "network-refused-repl": ([], 3, "Check the network connection",
                             {"conf": {"backend": "tinfoil", "net": "refused", "no_retry": True}}),
    "network-dns": (["-p", "hi"], 3, "could not be resolved (DNS)",
                    {"conf": {"backend": "tinfoil", "net": "dns", "no_retry": True}}),
    "internal-error": (["-p", "hi"], 3, "unexpected internal error (RuntimeError: simulated bug)",
                       {"conf": {"crash": True}}),
    "sigpipe-help": ([], 0, "usage: shh-code", {"shell": "{child} --help | head -1"}),
    "sigpipe-answer": ([], 141, "", {"shell": "{child} -p big </dev/null | head -c 10"}),
    "sigpipe-json": ([], 141, "", {"shell": "{child} -p big --output-format json </dev/null | head -c 10"}),
    "sigpipe-stderr": ([], 141, "", {"shell": "{child} -p hi </dev/null 2>&1 | head -c 10"}),
    "sigpipe-repl": ([], 141, "", {"shell": "printf 'big\\nhello\\n' | {child} | head -c 10"}),
    "sigpipe-sessions-list": ([], 141, "", {"shell": "{child} sessions list | head -1", "setup": many_sessions}),
}


def run_case(name: str, base: Path) -> tuple[int, str]:
    argv, _, _, opt = CASES[name]
    root = base / name
    (root / "home").mkdir(parents=True)
    (root / "proj").mkdir()
    if "setup" in opt:
        opt["setup"](root)
    shh = opt["shh"].format(root=root) if "shh" in opt else None
    env = child_env(root, opt.get("conf"), key=opt.get("key", True), shh=shh)
    env.update(opt.get("env", {}))
    if "SID" in argv:
        argv = [session_file(root).stem if a == "SID" else a for a in argv]
    if "shell" in opt:
        cmd = ["bash", "-c", "set -o pipefail; " + opt["shell"].format(child=f"{sys.executable} {CHILD}")]
    else:
        cmd = [sys.executable, CHILD, *argv]
    stdin = opt.get("stdin")
    r = subprocess.run(cmd, cwd=root / "proj", env=env, capture_output=True, text=True, timeout=60,
                       **({"input": stdin} if stdin is not None else {"stdin": subprocess.DEVNULL}))
    return r.returncode, r.stdout + "\n" + r.stderr


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    base = tmp_path_factory.mktemp("exit-codes")
    try:
        with ThreadPoolExecutor(max_workers=12) as pool:
            futures = {n: pool.submit(run_case, n, base) for n in CASES if not (ROOT and CASES[n][3].get("skip_root"))}
            yield {n: f.result() for n, f in futures.items()}
    finally:
        for d, _, _ in os.walk(base):  # the read-only and mode-000 cases, so tmp_path can be cleaned up
            os.chmod(d, 0o700)


@pytest.mark.parametrize("name", list(CASES))
def test_failure_mode(results, name):
    argv, code, needle, opt = CASES[name]
    if name not in results:
        pytest.skip("permission bits do not stop root")
    got, out = results[name]
    assert "Traceback" not in out, out
    assert "Exception ignored" not in out, out
    assert got == code, out
    assert needle in out, out
    if "absent" in opt:
        assert opt["absent"] not in out, out
    assert FAKE_KEY not in out


def test_internal_error_shows_the_traceback_with_verbose(tmp_path):
    (tmp_path / "home").mkdir()
    (tmp_path / "proj").mkdir()
    r = subprocess.run([sys.executable, CHILD, "-p", "hi", "--verbose"], cwd=tmp_path / "proj",
                       env=child_env(tmp_path, {"crash": True}), capture_output=True, text=True, timeout=60,
                       stdin=subprocess.DEVNULL)
    assert r.returncode == 1 and "Traceback" in r.stderr and "RuntimeError: simulated bug" in r.stderr


def test_an_abbreviated_verbose_shows_the_traceback_too(tmp_path):
    """argparse takes --verb for --verbose, so the crash handler does too (cli.wants_verbose)."""
    (tmp_path / "home").mkdir()
    (tmp_path / "proj").mkdir()
    r = subprocess.run([sys.executable, CHILD, "-p", "hi", "--verb"], cwd=tmp_path / "proj",
                       env=child_env(tmp_path, {"crash": True}), capture_output=True, text=True, timeout=60,
                       stdin=subprocess.DEVNULL)
    assert "Traceback" in r.stderr and "RuntimeError: simulated bug" in r.stderr
    assert cli.wants_verbose(["--verbo", "-p", "x"]) and cli.wants_verbose(["--verbose"])
    assert not cli.wants_verbose(["--ver"]) and not cli.wants_verbose(["--", "--verbose"])
    assert not cli.wants_verbose(["--verbosely"])


def test_every_exit_code_is_documented_alike():
    """The codes cli.py uses are the ones its docstring, EXIT_CODES_HELP and the table in docs/usage.md list."""
    codes = {cli.EXIT_OK, cli.EXIT_VERIFY, cli.EXIT_USAGE, cli.EXIT_INCOMPLETE, cli.EXIT_DENIED, cli.EXIT_REFUSED,
             cli.EXIT_INTERRUPTED, cli.EXIT_PIPE}
    doc = {int(m) for m in re.findall(r"^  (\d+) {2,}", cli.__doc__ or "", re.M)}
    helped = {int(m) for m in re.findall(r"(?:^|; )(\d+) ", cli.EXIT_CODES_HELP.removeprefix("exit codes: "))}
    usage = (Path(__file__).parent.parent / "docs" / "usage.md").read_text()
    table = {int(m) for m in re.findall(r"^\| (\d+) \|", usage, re.M)}
    assert doc == helped == table == codes


# ---------------------------------------------------------------- Ctrl-C under a pseudo-terminal

@pytest.fixture
def pty(tmp_path):
    pexpect = pytest.importorskip("pexpect")
    pyte = pytest.importorskip("pyte")
    spawned = []

    def spawn(*argv, conf=None, cols=120, rows=40):
        (tmp_path / "home").mkdir(exist_ok=True)
        (tmp_path / "proj").mkdir(exist_ok=True)
        env = {**child_env(tmp_path, conf), "TERM": "xterm-256color", "INPUTRC": os.devnull}
        screen = pyte.Screen(cols, rows)
        stream = pyte.ByteStream(screen)
        p = pexpect.spawn(sys.executable, [CHILD, *argv], dimensions=(rows, cols), env=env,
                          cwd=str(tmp_path / "proj"))
        p.delaybeforesend = None
        spawned.append(p)

        class T:
            raw = b""

            def text(self):
                return "\n".join(r.rstrip() for r in screen.display)

            def last_row(self):
                rows = [r.rstrip() for r in screen.display if r.strip()]
                return rows[-1] if rows else ""

            def pump(self, until, timeout=15.0):
                end = time.time() + timeout
                while time.time() < end:
                    try:
                        chunk = p.read_nonblocking(65536, timeout=0.02)
                        self.raw += chunk
                        stream.feed(chunk)
                    except pexpect.TIMEOUT:
                        pass
                    except pexpect.EOF:
                        if until(self.text()):
                            return
                        break
                    if until(self.text()):
                        return
                raise AssertionError("timed out; screen:\n" + self.text())

            def at_prompt(self, s=None):
                # the idle prompt has a blank row above it; the input row drawn while a turn runs has the
                # status line there (msgqueue.live_lines)
                return self.text().rstrip().endswith("\n\n›")

            def send(self, s):
                p.send(s)

            def wait_exit(self) -> int:
                self.pump(lambda s: not p.isalive())
                p.expect(pexpect.EOF, timeout=15)
                p.close()
                assert b"Traceback" not in self.raw, self.text()
                return p.exitstatus

        return T()

    yield spawn
    for p in spawned:
        p.close(force=True)


def repl(spawn, conf=None):
    t = spawn(conf=conf)
    t.pump(lambda s: "/help commands" in s and t.at_prompt())
    return t


def asked(t):
    """The whole permission question is on screen, up to its final ':'."""
    shown = "[y]es" in t.text() and t.last_row().endswith(":")
    if shown:  # a question reads only keys pressed after it was shown (escwatch.PROMPT_GRACE)
        time.sleep(PROMPT_GRACE + 0.1)
    return shown


def test_ctrl_c_during_startup_attestation_with_p(pty):
    t = pty("-p", "hi", conf={"attest_delay": 30})
    t.pump(lambda s: "fake attestation step" in s)
    t.send("\x03")
    assert t.wait_exit() == 130
    assert "Interrupted." in t.text()


def test_ctrl_c_during_the_logo_animation(pty):
    t = pty(conf={"attest_delay": 30})
    t.pump(lambda s: "fake attestation step" in s)  # the logo animates above the attestation's progress
    t.send("\x03")
    assert t.wait_exit() == 130
    assert "Interrupted." in t.text()
    assert b"\x1b[?25h" in t.raw  # the cursor is shown again


def test_ctrl_c_at_the_prompt_clears_the_line_and_ctrl_d_exits(pty):
    t = repl(pty)
    t.send("half typed")
    t.pump(lambda s: "› half typed" in s)
    t.send("\x03")
    t.pump(lambda s: t.at_prompt())
    t.send("\x03")  # on an empty prompt too: nothing happens, the REPL stays
    t.send("\x04")
    assert t.wait_exit() == 0


def test_ctrl_c_while_a_reply_streams(pty):
    t = repl(pty)
    t.send("go slow\r")
    t.pump(lambda s: "Writing…" in s)  # the reply streams (shown block by block, so its text is still held)
    t.send("\x03")
    t.pump(lambda s: "Cancelled" in s and t.at_prompt())
    t.send("\x04")
    assert t.wait_exit() == 0


def test_ctrl_c_at_a_permission_question(pty):
    t = repl(pty)
    t.send("runbash\r")
    t.pump(lambda s: asked(t))
    t.send("\x03")
    t.pump(lambda s: "Cancelled; the tool calls were stopped." in s and t.at_prompt())
    t.send("hello again\r")  # the REPL goes on
    t.pump(lambda s: "QUICK-AGAIN" in s and t.at_prompt())
    t.send("\x04")
    assert t.wait_exit() == 0


def test_ctrl_c_while_a_tool_runs(pty):
    t = repl(pty)
    t.send("runbash\r")
    t.pump(lambda s: asked(t))
    t.send("y\r")
    t.pump(lambda s: "Running Bash" in s)
    t.send("\x03")
    t.pump(lambda s: "Cancelled; the tool calls were stopped." in s and t.at_prompt())
    assert "AFTER-TOOL" not in t.text()
    t.send("\x04")
    assert t.wait_exit() == 0


def test_esc_while_a_tool_runs_says_so_once(pty):
    t = repl(pty)
    t.send("runbash\r")
    t.pump(lambda s: asked(t))
    t.send("y\r")
    t.pump(lambda s: "Running Bash" in s)
    t.send("\x1b")
    t.pump(lambda s: "the tool calls were stopped." in s and t.at_prompt())
    assert t.text().count("interrupted (Esc)") == 1 and "Interrupted." not in t.text()
    t.send("\x04")
    assert t.wait_exit() == 0


def test_ctrl_c_while_a_sub_agent_works(pty):
    t = repl(pty)
    t.send("subagent\r")
    t.pump(lambda s: "[explore#1 · fake-model] Writing" in s)
    t.send("\x03")
    t.pump(lambda s: "Cancelled; the tool calls were stopped." in s and t.at_prompt())
    t.send("\x04")
    assert t.wait_exit() == 0


# -p shows no status line during the turn: "slow" is caught after the banner's last line, as its 20 s reply begins
@pytest.mark.parametrize("prompt,shown", [("go slow", "web: search"), ("runbash", "[y]es"), ("subagent", "explore#1")])
def test_ctrl_c_during_the_p_turn_exits_130(pty, prompt, shown):
    t = pty("-p", prompt)
    t.pump(lambda s: shown in s and (prompt != "runbash" or asked(t)))
    t.send("\x03")
    assert t.wait_exit() == 130


def test_ctrl_d_at_the_startup_passphrase_prompt(pty):
    """Ctrl-D at the session-passphrase prompt is "no passphrase given", exit code 2, not an internal error."""
    t = pty("sessions", "--set-passphrase")
    for prompt in ("New session passphrase:", "Repeat the passphrase:"):
        t.pump(lambda s, prompt=prompt: t.last_row() == prompt)
        t.send("pw-correct-horse\r")
    assert t.wait_exit() == 0
    t = pty()
    t.pump(lambda s: t.last_row() == "Session passphrase:")
    t.send("\x04")
    assert t.wait_exit() == 2
    assert "cannot open the saved sessions: no passphrase given" in t.text()
    assert "internal error" not in t.text()

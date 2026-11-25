"""PTY checks that the REPL leaves the terminal sane and the disk untouched. Offline.

- After Ctrl-C at the prompt then Ctrl-D, and after Ctrl-C in the middle of a turn then Ctrl-D, the output
  ends with bracketed paste switched off and the cursor shown (the last ?2004 toggle is "l", the last ?25
  toggle, if any, is "h"), and `stty -a` run in the same terminal afterwards shows echo and icanon on.
- A whole prompt_toolkit session of the real CLI (`shh-code --incognito` with a scripted backend: a few
  messages, the "/" menu, /exit) creates no file at all under the HOME and XDG directories it is given, nor
  in the project directory."""
import os
import re
import sys
import textwrap
import time
from pathlib import Path

import pytest

from test_pty_prompt import spawn  # noqa: F401  (a fixture)

TOGGLE = re.compile(rb"\x1b\[\?(2004|25)([hl])")


def last_toggles(raw: bytes) -> dict[bytes, bytes]:
    last = {}
    for mode, state in TOGGLE.findall(raw):
        last[mode] = state
    return last


def assert_sane(t):
    t.pump(lambda s: "STTY:" in s and "icanon" in s, timeout=15)
    t.settle(0.3)
    before, _, after = t.raw.partition(b"STTY:")
    last = last_toggles(before)
    assert last.get(b"2004") == b"l", f"bracketed paste left on: {last}"
    assert last.get(b"25", b"h") == b"h", f"cursor left hidden: {last}"
    modes = after.decode("utf-8", "replace").split()
    assert "echo" in modes and "icanon" in modes and "-echo" not in modes and "-icanon" not in modes


def test_terminal_sane_after_ctrl_c_at_the_prompt_and_ctrl_d(spawn):  # noqa: F811
    t = spawn(shell_after=True)
    t.send("half typed")
    t.send("\x03")
    t.pump(lambda s: t.prompt_row() == "›")
    t.send("\x04")
    assert_sane(t)


def test_terminal_sane_after_ctrl_c_in_a_turn_and_ctrl_d(spawn):  # noqa: F811
    t = spawn(shell_after=True)
    t.send("go slow\r")
    t.pump(lambda s: "t3 " in s)
    t.send("\x03")
    t.pump(lambda s: "Cancelled" in s)
    t.pump(lambda s: t.prompt_row() == "›")
    t.send("\x04")
    assert_sane(t)


# ---------------------------------------------------------------- incognito writes nothing

CLI_SCRIPT = textwrap.dedent("""
    import sys
    from shh_code import cli
    from shh_code.backends.base import (AttestationReport, Backend, Check, ModelInfo, ResponseVerification,
                                           StreamEvent)

    class Scripted(Backend):
        name = "stub"
        native_tools = False

        def __init__(self):
            super().__init__()
            self.last_report = None

        def list_models(self):
            return [ModelInfo(m, "Tinfoil", 32000, platform="TDX") for m in ("m-one", "m-two")]

        def attest(self, model, phase=None):
            self.last_report = AttestationReport("stub", model, "Tinfoil", "", [Check("cpu", True, "ok")], [])
            return self.last_report

        def check_api_key(self):
            pass

        def clone(self):
            return Scripted()

        def chat_stream(self, messages, *, max_tokens=None, temperature=None, **kw):
            yield StreamEvent("content", "REPLY-" + str(sum(m["role"] == "user" for m in messages)))

        def last_verification(self):
            return ResponseVerification(True, True)

    cli.BACKENDS[cli.DEFAULT_BACKEND] = lambda args: Scripted()
    sys.exit(cli.main(["--incognito"]))
""")


def files_under(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if not p.is_dir())


def test_a_full_incognito_prompt_toolkit_session_writes_no_file(tmp_path):
    pexpect = pytest.importorskip("pexpect")
    pyte = pytest.importorskip("pyte")
    pytest.importorskip("prompt_toolkit")
    script = tmp_path / "cli_child.py"
    script.write_text(CLI_SCRIPT)
    home, project = tmp_path / "home", tmp_path / "project"
    project.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("XDG_") and not k.startswith("SHH_CODE")}
    env.update({"TERM": "xterm-256color", "HOME": str(home), "INPUTRC": os.devnull, "PYTHONIOENCODING": "utf-8",
                "LANG": "C.UTF-8", "TINFOIL_API_KEY": "tf-FAKEKEY-pty-0123456789abcdef"})
    env.pop("NO_COLOR", None)
    for var in ("XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME", "XDG_RUNTIME_DIR"):
        d = home / var.lower()
        d.mkdir(parents=True)
        env[var] = str(d)
    before_home = files_under(home)
    screen = pyte.Screen(100, 30)
    stream = pyte.ByteStream(screen)
    p = pexpect.spawn(sys.executable, [str(script)], dimensions=(30, 100), env=env, cwd=str(project))
    p.delaybeforesend = None

    def text():
        return "\n".join(r.rstrip() for r in screen.display)

    def pump(until, timeout=15.0):
        end = time.time() + timeout
        while time.time() < end:
            try:
                stream.feed(p.read_nonblocking(65536, timeout=0.02))
            except pexpect.TIMEOUT:
                pass
            except pexpect.EOF:
                return until(text())
            if until(text()):
                return True
        raise AssertionError("timed out; screen:\n" + text())

    def send(s, pause=0.15):
        p.send(s)
        end = time.time() + pause
        while time.time() < end:
            try:
                stream.feed(p.read_nonblocking(65536, timeout=0.02))
            except (pexpect.TIMEOUT, pexpect.EOF):
                pass

    def idle(s):  # the turn is over and the next prompt is up, empty: what is typed now is typed at the prompt
        rows = [r for r in s.splitlines() if r.strip()]
        return bool(rows) and rows[-1] == "›" and "billed in" in rows[-2]

    try:
        pump(lambda s: "/help commands" in s and any(r.startswith("› ") for r in screen.display))
        assert "incognito" in text().lower()
        send("a secret first message\r")
        pump(lambda s: "REPLY-1" in s and idle(s))
        send("/")
        pump(lambda s: "show the commands" in s)
        send("\x15")  # clear the "/" again
        send("and a second one\r")
        pump(lambda s: "REPLY-2" in s and idle(s))
        send("/mo")
        pump(lambda s: "/model" in s)
        send("\x15/exit\r")
        p.expect(pexpect.EOF, timeout=15)
    finally:
        p.close(force=True)
    assert p.exitstatus == 0, text()
    assert files_under(home) == before_home == []
    assert files_under(project) == []

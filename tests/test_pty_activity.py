"""PTY check: the secure-activity animation never corrupts the prompt row, wrapped input or lines printed
during a turn. Runs the real repl() and the real StatusLine (animations on, ten frames a second) under a
pseudo-terminal with a fake agent and no backend; the screen is reconstructed with pyte. Offline."""
import os
import sys
import textwrap
import time

import pytest

SCRIPT = textwrap.dedent("""
    import sys, time
    from types import SimpleNamespace
    from shh_code import cli
    from shh_code.activity import SEALED, Activity
    from shh_code.backends.base import IDLE, THINK
    from shh_code.status import StatusLine
    from shh_code.ui import UI

    class Agent:
        memory = memory_off = recorder = None
        def __init__(self, ui): self.ui, self.n = ui, 0
        def run_turn(self, text):
            self.n += 1
            self.ui.set_status(THINK, count=10)
            time.sleep(0.5)                      # several animation frames
            self.ui.line("MIDLINE " + "x" * 60)  # a line printed while the animation runs
            self.ui.set_status(THINK, count=20)
            time.sleep(0.5)
            self.ui.set_status(IDLE)
            self.ui.line(f"TURN{self.n} {len(text)} chars")
            return SimpleNamespace(status="done")

    status = StatusLine(sys.stderr, animations=True)
    status.activity = lambda p, d, c: Activity(SEALED, "thinking", "sealed to SEV-SNP enclave (glm-5-3, 8 GPUs)")
    ui = UI(color=True, status=status, markdown=False)
    sys.exit(cli.repl(Agent(ui), ui, interactive=True))
""")


def test_animation_keeps_prompt_and_wrapped_input_intact(tmp_path):
    pexpect = pytest.importorskip("pexpect")
    pyte = pytest.importorskip("pyte")
    try:
        import readline  # noqa: F401
    except ImportError:
        pytest.skip("no readline")
    script = tmp_path / "repl.py"
    script.write_text(SCRIPT)
    screen = pyte.Screen(80, 24)
    stream = pyte.ByteStream(screen)
    env = {**os.environ, "TERM": "xterm-256color", "HOME": str(tmp_path), "INPUTRC": os.devnull,
           "PYTHONIOENCODING": "utf-8", "LANG": "C.UTF-8"}
    env.pop("NO_COLOR", None)
    p = pexpect.spawn(sys.executable, [str(script)], dimensions=(24, 80), env=env, cwd=str(tmp_path))
    p.delaybeforesend = None
    saw_lock = []

    def feed(timeout):
        try:
            stream.feed(p.read_nonblocking(65536, timeout=timeout))
        except pexpect.TIMEOUT:
            pass

    def pump(until, timeout=10.0):
        end = time.time() + timeout
        while time.time() < end:
            try:
                stream.feed(p.read_nonblocking(65536, timeout=0.05))
            except pexpect.TIMEOUT:
                pass
            except pexpect.EOF:
                break
            if any("sealed to SEV-SNP" in r for r in screen.display):
                saw_lock.append(True)
            if until(screen.display):
                return
        raise AssertionError("timed out; screen:\n" + "\n".join(screen.display))

    try:
        pump(lambda d: any(r.startswith("› ") for r in d))
        p.send("hello\r")
        pump(lambda d: any("TURN1" in r for r in d))
        assert saw_lock, "the animation was never drawn during the turn"
        # type at the prompt, not into the gap before it (type-ahead has its own test in test_pty_prompt.py)
        pump(lambda d: "\n".join(r.rstrip() for r in d).rstrip().endswith("\n\n›"))  # not the busy input row
        long = "a" * 100 + "b" * 100
        for ch in long:  # typed key by key so readline redraws as the line wraps
            p.send(ch)
            feed(0.005)
        # under load the echo can lag behind the keys: wait for all 200 to be on screen first
        pump(lambda d: any(r.rstrip() == "b" * 42 for r in d))
        end = time.time() + 0.6  # a few animation ticks' worth: nothing may draw over the prompt
        while time.time() < end:
            feed(0.05)
        before_enter = [r.rstrip() for r in screen.display]
        p.send("\r")
        pump(lambda d: any("TURN2" in r for r in d))
    finally:
        p.close(force=True)
    assert "› " + "a" * 78 in before_enter, "\n".join(before_enter)
    i = before_enter.index("› " + "a" * 78)
    assert before_enter[i + 1] == "a" * 22 + "b" * 58 and before_enter[i + 2] == "b" * 42
    assert not any("sealed" in r or "🔒" in r for r in before_enter)  # the line is off while you type
    rows = [r.rstrip() for r in screen.display]
    assert rows.count("MIDLINE " + "x" * 60) == 2  # printed whole, once per turn, never overdrawn
    assert "TURN1 5 chars" in rows and "TURN2 200 chars" in rows
    assert not any("sealed to" in r for r in rows)  # erased at the end of each turn

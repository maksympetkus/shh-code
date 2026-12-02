"""PTY check: parallel sub-agents each get their own status row, animated, and the block leaves nothing behind.

Runs the real repl(), Agent, run_agents, StatusBoard and StatusLine (animations on, ten frames a second) under a
pseudo-terminal, with a scripted offline backend: the main agent starts two sub-agents in one reply, one on the
parent's model and one on a second model whose (fake) session never reports itself live. The screen is rebuilt
with pyte. The first sub-agent's row must show the lock and change between snapshots; the other row must never
claim "sealed"; when the turn ends, the prompt is intact and no fragment of a status row is left. Offline."""
import os
import sys
import textwrap
import time

import pytest

SCRIPT = textwrap.dedent("""
    import json, sys, time
    from shh_code import cli
    from shh_code.agent import Agent
    from shh_code.backends.base import (THINK, WAIT, AttestationReport, Backend, Check, ModelInfo,
                                           ResponseVerification, StreamEvent)
    from shh_code.backends.pool import ModelSessions
    from shh_code.permissions import Permissions
    from shh_code.status import StatusLine
    from shh_code.ui import UI

    class Fake(Backend):
        name = "fake"
        native_tools = True
        def __init__(self, live=True):
            super().__init__()
            self.live = live
            self.last_report = None
        @property
        def session_active(self):
            return self.live and self.last_report is not None
        def list_models(self):
            return [ModelInfo("m-one", "TEST"), ModelInfo("m-two", "TEST")]
        def attest(self, model, phase=None):
            self.last_report = AttestationReport("fake", model, "TEST", "", [Check("quote", True, "ok")], [],
                                                 audit={"platform": "SEV-SNP", "gpus": 8})
            return self.last_report
        def clone(self):
            return Fake(live=False)  # the second model's enclave: its session never reports itself live
        def chat_stream(self, messages, *, tools=None, **kw):
            self._last = None
            last = messages[-1]
            text = last.get("content") or ""
            calls = []
            if last["role"] == "user" and "JOB-" in text:
                self._status(WAIT)
                time.sleep(0.4)
                for i in range(20):  # two seconds of thinking: about twenty animation frames
                    self._status(THINK, count=i * 50)
                    time.sleep(0.1)
                reply = "report " + ("A" if "JOB-A" in text else "B")
            elif last["role"] == "user":
                calls = [{"id": "a1", "name": "Agent", "arguments": json.dumps(
                             {"description": "first one", "prompt": "JOB-A", "subagent_type": "explore"})},
                         {"id": "a2", "name": "Agent", "arguments": json.dumps(
                             {"description": "second one", "prompt": "JOB-B", "subagent_type": "explore",
                              "model": "m-two"})}]
                reply = ""
            else:
                reply = "ALL-DONE"
            if reply:
                yield StreamEvent("content", reply)
            self._last = ResponseVerification(True, True, [Check("aead", True)])
            if calls:
                yield StreamEvent("tool_calls", "", calls)
        def last_verification(self):
            return self._last

    main = Fake()
    report = main.attest("m-one")
    status = StatusLine(sys.stderr, animations=True)
    ui = UI(color=True, status=status, markdown=False)
    sessions = ModelSessions(main, "m-one", report)
    agent = Agent(main, Permissions(interactive=True), ui, cwd=".", sessions=sessions)
    sys.exit(cli.repl(agent, ui, interactive=True))
""")

def is_row(r: str) -> bool:
    """A sub-agent's status row (not the "● Agent [explore#1] …" tool line or an indented result line, which
    in a batch of two Agent calls sit behind the batch's "│  " bar, the tool line as "│  ▸ Agent …")."""
    return "[explore#" in r and not r.removeprefix("│  ").removeprefix("| ").startswith(("●", "▸", " "))


ROW_BITS = ("sealed", "🔒", "Thinking", "thinking", "Waiting", "Starting", "Queued")


def test_parallel_sub_agent_rows_animate_and_leave_no_trace(tmp_path):
    pexpect = pytest.importorskip("pexpect")
    pyte = pytest.importorskip("pyte")
    script = tmp_path / "repl.py"
    script.write_text(SCRIPT)
    screen = pyte.Screen(100, 30)
    stream = pyte.ByteStream(screen)
    env = {**os.environ, "TERM": "xterm-256color", "HOME": str(tmp_path), "INPUTRC": os.devnull,
           "PYTHONIOENCODING": "utf-8", "LANG": "C.UTF-8", "XDG_CONFIG_HOME": str(tmp_path / "cfg"),
           "XDG_DATA_HOME": str(tmp_path / "data"), "XDG_CACHE_HOME": str(tmp_path / "cache")}
    env.pop("NO_COLOR", None)
    p = pexpect.spawn(sys.executable, [str(script)], dimensions=(30, 100), env=env, cwd=str(tmp_path))
    p.delaybeforesend = None
    snapshots: list[tuple[str, ...]] = []

    def pump(until, timeout=15.0):
        end = time.time() + timeout
        while time.time() < end:
            try:
                stream.feed(p.read_nonblocking(65536, timeout=0.05))
            except pexpect.TIMEOUT:
                pass
            except pexpect.EOF:
                break
            rows = tuple(r.rstrip() for r in screen.display)
            if any(is_row(r) for r in rows):
                snapshots.append(rows)
            if until(screen.display):
                return
        raise AssertionError("timed out; screen:\n" + "\n".join(screen.display))

    try:
        pump(lambda d: any(r.startswith("› ") for r in d))
        p.send("go\r")
        pump(lambda d: "\n".join(r.rstrip() for r in d).rstrip().endswith("\n\n›") and any("ALL-DONE" in r for r in d))
        time.sleep(0.3)
        try:
            stream.feed(p.read_nonblocking(65536, timeout=0.2))
        except pexpect.TIMEOUT:
            pass
        final = [r.rstrip() for r in screen.display]
    finally:
        p.close(force=True)

    # both rows were on screen at the same time, one row each
    both = [s for s in snapshots if sum(is_row(r) for r in s) == 2]
    assert both, "the two sub-agents never had a row each at the same time"
    sealed_rows = [r for s in both for r in s if is_row(r) and "sealed to" in r]
    assert sealed_rows, "the first sub-agent's row never showed the sealed animation"
    assert all("🔒" in r and "SEV-SNP" in r for r in sealed_rows)
    # only the first sub-agent's row may claim it; the other one's session is not live
    sealed_label = sealed_rows[0].split("[")[1].split("]")[0]
    for s in both:
        for r in s:
            if is_row(r) and f"[{sealed_label}]" not in r:
                assert "sealed" not in r and "🔒" not in r, r
    # the rows animate: the block changed between snapshots while both were running
    blocks = {tuple(r for r in s if is_row(r)) for s in both}
    assert len(blocks) >= 3, "the sub-agent rows did not change between frames"
    # no row ever wrapped onto a second line, and no row was ever drawn twice; under the block only the input
    # row the message queue draws while a turn runs (msgqueue.live_lines), empty as nothing was typed
    for s in both:
        rows = [i for i, r in enumerate(s) if is_row(r)]
        rest = list(s[rows[1] + 1:])
        assert rows[1] == rows[0] + 1 and rest[:1] in (["›"], [""]) and all(r == "" for r in rest[1:]), s

    # the end: the prompt is back and nothing of the status block is left on screen
    shown = [r for r in final if r]
    assert shown[-1] == "›", final
    for r in final:
        assert not any(bit in r for bit in ROW_BITS), final
        assert not any(c in r for c in "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏•"), final  # no spinner frame left behind
    # the printed lines came through whole, once each
    assert sum("● ALL-DONE" == r for r in final) == 1  # the reply, with its marker
    # the two Agent calls are one batch: its lines sit behind the "│  " bar between a start and an end line
    assert sum(r.startswith("│    [explore#") and "finished in" in r for r in final) == 2
    start = final.index("╭─ batch · 2 calls · 2 in parallel")
    end = next(i for i, r in enumerate(final) if r.startswith("╰─ done · 2 ok · "))
    assert start < end and all(r.startswith("│  ") for r in final[start + 1:end] if r), final
    assert any(r.startswith("✓ verified 4 responses") for r in final)

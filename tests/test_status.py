"""The status line: off without a terminal, phase order on mocked Tinfoil turns,
cleared before permission prompts, never on stdout."""
import argparse
import io

from shh_code import ehbp
from shh_code.agent import Agent
from shh_code.backends.base import ATTEST, IDLE, REATTEST, SEND, THINK, TOOL, VERIFY, WAIT, WRITE
from shh_code.cli import make_status
from shh_code.permissions import Permissions
from shh_code.status import CLEAR, FRAMES, StatusLine
from shh_code.ui import UI
from test_agent_native import NativeBackend, tc
from test_tinfoil_backend import Enclave, chunk, make_backend, sse


class FakeTTY(io.StringIO):
    def isatty(self):
        return True


def tty_ui(out=None):
    err = FakeTTY()
    status = StatusLine(err, enabled=True, color=False, animate=False)
    return UI(out=out or io.StringIO(), err=err, color=False, status=status), err


def phases(status):
    seq = []
    for phase, _ in status.history:
        if not seq or seq[-1] != phase:
            seq.append(phase)
    return seq


def test_disabled_without_a_terminal():
    err = io.StringIO()
    st = StatusLine(err)
    assert not st.enabled
    for p in (ATTEST, SEND, WAIT, THINK, WRITE, VERIFY, IDLE):
        st.set(p, "x")
    assert err.getvalue() == "" and not st.visible
    assert not make_status(argparse.Namespace(verbose=False), io.StringIO()).enabled


def test_verbose_prints_one_plain_line_per_phase_change():
    err = io.StringIO()
    st = StatusLine(err, verbose=True)
    st.set(ATTEST, "fetching attestation")
    st.set(THINK, count=10)
    st.set(THINK, count=20)  # count updates are not phase changes
    st.set(IDLE)
    assert err.getvalue().splitlines() == ["[status] Attesting enclave · fetching attestation…",
                                          "[status] Thinking…"]
    assert "\033" not in err.getvalue()


def test_tty_draws_and_clears_on_stderr_only(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    err = FakeTTY()
    st = make_status(argparse.Namespace(verbose=False), err)
    assert st.enabled and not st.color
    st._animate = False
    st.set(WAIT)
    assert "Waiting for response… 0s" in err.getvalue() and st.visible
    assert "\033[2m" not in err.getvalue()  # NO_COLOR: no dim attribute
    st.set(WRITE)
    assert not st.visible and err.getvalue().endswith(CLEAR + "\033[?25h")


def test_tinfoil_turn_phase_sequence(monkeypatch):
    server = ehbp.ServerForTests()
    reply = sse(chunk({"reasoning": "hmm, "}), chunk({"reasoning": "let me see"}), chunk({"content": "Hi"}),
                chunk(finish="stop"))
    b = make_backend(Enclave(server, reply), monkeypatch)
    ui, err = tty_ui()
    agent = Agent(b, Permissions(interactive=False), ui)
    assert b.on_status == ui.set_status
    b.attest("glm-5-3")
    result = agent.run_turn("hi")
    assert result.ok
    assert phases(ui.status) == [ATTEST, SEND, WAIT, THINK, WRITE, VERIFY, IDLE]
    assert ("Attesting enclave · pinning TLS to the attested key…" in err.getvalue())
    out = ui.out.getvalue()
    assert "hmm" not in out  # reasoning stays hidden without --show-thinking
    assert out.startswith("● Hi\n✓ verified 1 response · tinfoil · ")  # one ✓ line per turn, cut to the width
    assert not any(f in out for f in FRAMES) and "\033" not in out and "Thinking" not in out
    assert not ui.status.visible


def test_tinfoil_reattest_after_failure_is_reported(monkeypatch):
    server = ehbp.ServerForTests()
    b = make_backend(Enclave(server, sse(chunk({"content": "ok"}), chunk(finish="stop"))), monkeypatch)
    ui, _ = tty_ui()
    Agent(b, Permissions(interactive=False), ui).backend.drop_session()
    list(b.chat_stream([{"role": "user", "content": "hi"}]))
    assert phases(ui.status)[:2] == [REATTEST, SEND]


def test_status_cleared_before_permission_prompt(tmp_path):
    ui, err = tty_ui()
    seen = []

    def answer(prompt):
        seen.append((ui.status.visible, ui.status.phase, err.getvalue().endswith(CLEAR + "\033[?25h")))
        return "n"

    b = NativeBackend([("", [tc("Bash", "c1", command="echo hi")], None), ("done", [], None)])
    agent = Agent(b, Permissions(interactive=True, input_fn=answer), ui, cwd=tmp_path)
    b.on_status(WAIT)  # as a real backend would while the request is out
    assert ui.status.visible
    agent.run_turn("go")
    assert seen == [(False, IDLE, True)]
    assert not ui.status.visible


def test_tool_phase_shown_while_tool_runs(tmp_path):
    ui, _ = tty_ui()
    b = NativeBackend([("", [tc("Glob", "c1", pattern="*")], None), ("done", [], None)])
    Agent(b, Permissions(interactive=False), ui, cwd=tmp_path).run_turn("go")
    assert (TOOL, "Glob") in ui.status.history


def test_spinner_finishes_a_partial_stdout_line_first():
    out = FakeTTY()
    ui, err = tty_ui(out)
    ui.write("partial")
    assert not ui.status.visible
    ui.set_status(VERIFY)
    assert out.getvalue() == "partial\n" and ui.status.visible

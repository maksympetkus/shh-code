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
    def __init__(self):
        super().__init__()
        self.writes: list[str] = []  # each write() on its own: a frame is one write

    def write(self, text):
        self.writes.append(text)
        return super().write(text)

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

    b = NativeBackend([("", [tc("Bash", "c1", network=False, command="echo hi")], None), ("done", [], None)])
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


# ---------------------------------------------------------------- footer rows (the message queue's input row)

def _footer_line(monkeypatch, cols=40, lines=24):
    from shh_code.msgqueue import live_lines

    monkeypatch.setenv("COLUMNS", str(cols))
    monkeypatch.setenv("LINES", str(lines))
    err = FakeTTY()
    st = StatusLine(err, enabled=True, color=False, animate=False, animations=False)
    queued, draft = ["first", "second"], ["half typ"]
    st.footer = lambda width, utf8, color: live_lines(queued, draft[0], width, utf8=utf8, color=color)
    return st, err, queued, draft


def test_footer_rows_sit_under_the_line_in_one_write_and_go_with_it(monkeypatch):
    st, err, queued, draft = _footer_line(monkeypatch)
    st.set(WAIT)
    frame = err.getvalue()
    assert frame.count("\n") == 3  # the status line, two queued rows and the input row: one write
    assert st._last.split("\n")[1:] == ["  queued › first", "  queued › second", "› half typ"]
    draft[0] = "half typed"
    st.refresh()  # a key: redrawn at once, the rows overwritten in place from the top (cursor off meanwhile)
    assert err.getvalue()[len(frame):].startswith("\033[?25l\r\033[3A") and st._last.endswith("› half typed")
    queued.clear()
    st.refresh()  # shorter now: the rows left below are erased
    assert err.getvalue().endswith("› half typed\033[J\033[?25h") and len(st._last.split("\n")) == 2
    st.set(IDLE)  # the whole frame goes, from its first row down
    assert err.getvalue().endswith("\r\033[1A\033[J\033[?25h") and not st.visible


def test_the_cursor_shows_at_the_end_of_the_input_row_after_every_frame(monkeypatch):
    """With a footer, every frame is written with the cursor off and ends by showing it after the draft, in the
    same write; without one the cursor stays off while the line shows, as before."""
    st, err, queued, draft = _footer_line(monkeypatch)
    st.set(WAIT)
    writes = [w for w in err.writes if w]
    assert writes[-1].startswith("\033[?25l") and writes[-1].endswith("› half typ\033[K\033[?25h")
    for change in (lambda: draft.__setitem__(0, "half typed"), lambda: queued.append("third"), queued.clear):
        change()
        st.refresh()
        last = err.writes[-1]
        assert last.startswith("\033[?25l\r") and last.endswith("\033[?25h") and last.count("\033[?25h") == 1
    n = len(err.writes)
    st._frame += 1
    st._draw()  # a tick: the same frame again (animations off) is not rewritten, the cursor stays where it is
    assert len(err.writes) == n
    st.footer = None  # the footer goes (a question took the terminal): hidden for the frame and left hidden
    st._draw()
    assert err.writes[-1].startswith("\033[?25l") and "\033[?25h" not in err.writes[-1]
    st._draw()  # already hidden: not hidden again
    st.set(IDLE)
    assert err.getvalue().endswith("\033[?25h") and not st.visible


def test_the_cursor_is_never_shown_without_a_footer(monkeypatch):
    monkeypatch.setenv("COLUMNS", "40")
    err = FakeTTY()
    st = StatusLine(err, enabled=True, color=False, animate=False, animations=False)
    st.set(WAIT)
    st.set(THINK)
    assert err.getvalue().count("\033[?25l") == 1 and "\033[?25h" not in err.getvalue()
    st.close()  # at exit the cursor comes back
    assert err.getvalue().endswith("\033[?25h")


def test_refresh_never_draws_a_hidden_line_or_waits_for_the_lock(monkeypatch):
    import threading

    st, err, _, _ = _footer_line(monkeypatch)
    st.refresh()
    assert err.getvalue() == ""  # nothing on screen: a key never brings the line back over streamed text
    st.set(WAIT)
    st.suppress()
    before = err.getvalue()
    st.refresh()
    assert err.getvalue() == before
    st.set(WAIT, "x")
    held = threading.Event()
    done = threading.Event()

    def hold():
        with st.lock:
            held.set()
            done.wait(2)

    t = threading.Thread(target=hold)
    t.start()
    held.wait(2)
    before = err.getvalue()
    st.refresh()  # the lock is busy: give up at once rather than wait (the next tick draws the change)
    assert err.getvalue() == before
    done.set()
    t.join()


def test_footer_under_the_sub_agent_block_within_the_height(monkeypatch):
    from shh_code.backends.base import AGENTS
    from shh_code.status import Row

    st, err, queued, _ = _footer_line(monkeypatch, cols=50, lines=10)
    rows = [Row(f"explore#{i}", THINK, "Thinking…", started=st._clock()) for i in range(1, 9)]
    st.rows = lambda: rows
    st.set(AGENTS)
    shown = st._last.split("\n")
    assert len(shown) <= 10 - 2  # never taller than the terminal less two
    assert shown[-3:] == ["  queued › first", "  queued › second", "› half typ"]  # the input row is last
    assert "[explore#1]" in shown[0] and any("more" in r for r in shown[:-3])
    assert all(len(r) <= 49 for r in shown)
    queued.extend(f"m{i}" for i in range(10))
    st.refresh()
    shown = st._last.split("\n")
    assert len(shown) <= 10 - 2 and shown[-1] == "› half typ" and "[explore#1]" in shown[0]

"""Sub-agent rows in the status block: each row's sealed claim comes from that sub-agent's own backend, the
fallbacks match the main line, and the whole block is drawn in one write per frame without clearing first."""
import io
import os
import re
import shutil
from types import SimpleNamespace

import pytest

from shh_code.activity import cells
from shh_code.backends.base import THINK, TOOL, WAIT
from shh_code.status import ERASE_DOWN, ERASE_END, StatusLine
from shh_code.subagent import StatusBoard
from shh_code.ui import UI

SGR = re.compile(r"\033\[[0-9;]*m")
CSI = re.compile(r"\033\[[0-9;?]*[A-Za-z]")


class Recorder(io.StringIO):
    """A terminal stream that keeps every write() apart."""

    def __init__(self, encoding="utf-8"):
        super().__init__()
        self.writes: list[str] = []
        self._enc = encoding

    @property
    def encoding(self):
        return self._enc

    def isatty(self):
        return True

    def write(self, s):
        self.writes.append(s)
        return super().write(s)


def backend(*, active=True, ok=True, model="glm-5-3", platform="SEV-SNP", gpus=4):
    report = SimpleNamespace(ok=ok, model=model, audit={"platform": platform, "gpus": gpus})
    return SimpleNamespace(last_report=report, session_active=active, name="tinfoil")


def setup(*, color=False, utf8=True, animations=True, parent=None, size=(100, 24), monkeypatch=None):
    if monkeypatch is not None:
        monkeypatch.setattr(shutil, "get_terminal_size", lambda fallback=None: os.terminal_size(size))
    err = Recorder("utf-8" if utf8 else "ascii")
    clock = [100.0]
    st = StatusLine(err, enabled=True, color=color, animate=False, animations=animations, utf8=utf8,
                    clock=lambda: clock[0])
    # the main agent's own claim (as agent.py sets it): sealed for the parent, whatever the sub-agents run on
    parent = parent or backend()
    from shh_code.activity import activity_for
    st.activity = lambda p, d, c: activity_for(parent, p, d, c)
    ui = UI(out=io.StringIO(), err=err, color=color, status=st, markdown=False)
    return StatusBoard(ui), st, err, clock


def frame_rows(err) -> list[str]:
    """The rows of the last frame, without escape codes."""
    last = err.writes[-1]
    return [CSI.sub("", r).replace("\r", "") for r in last.split("\n")]


def two_agents(board, a, b, phase=THINK):
    board.add("explore#1")
    board.add("general#2")
    board.set_backend("explore#1", a)
    board.set_backend("general#2", b)
    board.update("explore#1", phase, count=10)
    board.update("general#2", phase, count=10)


# ---------------------------------------------------------------- what a row may claim

def test_row_is_sealed_only_with_its_own_attested_session(monkeypatch):
    board, st, err, _ = setup(monkeypatch=monkeypatch)
    two_agents(board, backend(), backend(active=False, model="gemma4-31b"))
    rows = frame_rows(err)
    assert len(rows) == 2
    assert rows[0].startswith("🔒 ") and "[explore#1] thinking" in rows[0]
    assert "sealed to SEV-SNP enclave (glm-5-3, 4 GPUs)" in rows[0]
    # the parent's session is live, but this sub-agent's own one is not (yet): no lock, no "sealed", the spinner
    assert "[general#2] Thinking… 0s" in rows[1]
    assert "🔒" not in rows[1] and "sealed" not in rows[1] and "encrypted" not in rows[1]


@pytest.mark.parametrize("sub", [backend(active=False), backend(ok=False), None])
def test_no_claim_without_a_verified_session(monkeypatch, sub):
    board, st, err, _ = setup(monkeypatch=monkeypatch)
    two_agents(board, sub, sub)
    assert not any("sealed" in r or "🔒" in r for r in frame_rows(err))


def test_claim_follows_the_sub_agents_own_model_not_the_parents(monkeypatch):
    """A sub-agent on another model: its row names that model's enclave, and says nothing while it attests."""
    board, st, err, _ = setup(monkeypatch=monkeypatch, parent=backend(model="glm-5-3"))
    board.add("explore#1")
    board.set_backend("explore#1", None)  # as _work does before attesting the other model
    board.update("explore#1", WAIT)
    assert "sealed" not in frame_rows(err)[0]
    board.set_backend("explore#1", backend(model="gemma4-31b", platform="TDX", gpus=1))
    board.update("explore#1", THINK)
    row = frame_rows(err)[0]
    assert "sealed to TDX enclave (gemma4-31b, 1 GPU)" in row and "glm-5-3" not in row


def test_non_model_phase_is_plain(monkeypatch):
    board, st, err, _ = setup(monkeypatch=monkeypatch)
    board.add("explore#1")
    board.set_backend("explore#1", backend())
    board.update("explore#1", TOOL, "Grep")
    assert frame_rows(err)[0].endswith("[explore#1] Running Grep 0s")


def test_plain_without_the_main_agents_animation(monkeypatch):
    """-p (no activity callable) keeps the plain spinner on every row, as on the main line."""
    board, st, err, _ = setup(monkeypatch=monkeypatch)
    st.activity = None
    two_agents(board, backend(), backend())
    assert not any("🔒" in r for r in frame_rows(err))


# ---------------------------------------------------------------- fallbacks

def test_ascii_terminal(monkeypatch):
    board, st, err, _ = setup(monkeypatch=monkeypatch, utf8=False)
    two_agents(board, backend(), backend(active=False))
    rows = frame_rows(err)
    assert rows[0].startswith("[#] ") and "sealed to SEV-SNP enclave" in rows[0]
    assert all(r.isascii() for r in rows), rows
    assert "".join(err.writes).isascii()


def test_no_color(monkeypatch):
    board, st, err, _ = setup(monkeypatch=monkeypatch, color=False)
    two_agents(board, backend(), backend(active=False))
    st._frame += 3
    st._draw()
    assert not SGR.search("".join(err.writes))  # cursor movement only, no colour or dim
    assert "🔒" in "".join(err.writes)


def test_colour_shimmer_only_on_sealed_row(monkeypatch):
    board, st, err, _ = setup(monkeypatch=monkeypatch, color=True)
    two_agents(board, backend(), backend(active=False))
    sealed, plain = err.writes[-1].split("\n")
    assert "\033[32m" in sealed and "\033[32m" not in plain and "\033[33m" not in plain


@pytest.mark.parametrize("columns", [12, 30, 50])
def test_narrow_rows_never_wrap(monkeypatch, columns):
    board, st, err, _ = setup(monkeypatch=monkeypatch, size=(columns, 24))
    two_agents(board, backend(), backend(active=False))
    st.set_segment("ctx", lambda: "ctx 12.3K/128K (10%)")
    st._frame += 1
    st._draw()
    for r in frame_rows(err):
        assert cells(r) <= columns - 1, (columns, r)


def test_too_many_rows_for_the_terminal_are_summed_up(monkeypatch):
    board, st, err, _ = setup(monkeypatch=monkeypatch, size=(80, 5))
    for i in range(5):
        board.add(f"explore#{i}")
    rows = frame_rows(err)
    assert len(rows) == 3 and rows[-1].strip() == "… and 3 more"


def test_no_animations_is_static(monkeypatch):
    board, st, err, clock = setup(monkeypatch=monkeypatch, animations=False)
    two_agents(board, backend(), backend())
    rows = frame_rows(err)
    assert all(r.startswith("• ") for r in rows) and not any("🔒" in r for r in rows)
    n = len(err.writes)
    for _ in range(5):
        st._frame += 1
        st._draw()
    assert len(err.writes) == n  # nothing moves, so nothing is written again


# ---------------------------------------------------------------- drawing the block

def test_animation_moves_and_each_frame_is_one_write(monkeypatch):
    board, st, err, _ = setup(monkeypatch=monkeypatch)
    two_agents(board, backend(), backend())
    first = err.writes[-1]
    n = len(err.writes)
    st._frame += 3
    st._draw()
    assert len(err.writes) == n + 1  # the whole block in one write
    frame = err.writes[-1]
    assert frame != first
    # back to the first row, then every row overwritten in place and erased to its end; no clear before drawing
    assert frame.startswith("\r\033[1A") and frame.count(ERASE_END) == 2 and frame.endswith(ERASE_END)
    head = frame.removeprefix("\r\033[1A")
    assert not head.startswith(("\033[K", "\033[2K", ERASE_DOWN)) and ERASE_DOWN not in frame
    assert "\033[2K" not in frame and "\033[H" not in frame


def test_block_grows_shrinks_and_clears_on_a_real_screen(monkeypatch):
    pyte = pytest.importorskip("pyte")
    board, st, err, _ = setup(monkeypatch=monkeypatch, size=(60, 10))
    screen = pyte.Screen(60, 10)
    stream = pyte.Stream(screen)
    shown = 0

    def screen_rows():
        nonlocal shown
        stream.feed("".join(err.writes[shown:]).replace("\n", "\r\n"))  # the tty's ONLCR
        shown = len(err.writes)
        return [r.rstrip() for r in screen.display]

    stream.feed("$ before\r\n")
    board.add("explore#1")
    board.set_backend("explore#1", backend())
    board.update("explore#1", THINK)
    assert "sealed to" in screen_rows()[1]
    board.add("general#2")
    board.add("general#3")
    rows = screen_rows()
    assert [r.split("]")[0][-9:] for r in rows[1:4]] == ["explore#1", "general#2", "general#3"]
    board.remove("general#2")  # the block gets shorter: the old last row must go
    rows = screen_rows()
    assert "general#3" in rows[2] and rows[3] == ""
    st._frame += 4
    st._draw()
    with st.paused():  # a prompt or printed output: the whole block is taken off
        rows = screen_rows()
        assert rows[0] == "$ before" and all(r == "" for r in rows[1:])
    board.close()
    rows = screen_rows()
    assert rows[0] == "$ before" and all(r == "" for r in rows[1:])
    assert st.rows is None


def test_ui_line_clears_the_block_before_printing(monkeypatch):
    board, st, err, _ = setup(monkeypatch=monkeypatch)
    two_agents(board, backend(), backend())
    board.ui.note("a note")
    i = next(i for i, w in enumerate(err.writes) if "a note" in w)
    assert err.writes[i - 1] == "\r\033[1A" + ERASE_DOWN + "\033[?25h"  # the whole block off in one write
    assert not st.visible


def test_sub_agent_done_line_counts_its_own_logged_replies():
    """The summary counts the turn's verification log entries of that sub-agent (each one strictly verified, or
    the turn would have stopped); with no reply there is no verification clause at all."""
    from shh_code import subagent
    lines = []
    log = [{"agent": "explore#1", "strict": True}, {"agent": "main", "strict": True},
           {"agent": "explore#1", "strict": True}]
    parent = SimpleNamespace(backend=SimpleNamespace(), usage=SimpleNamespace(
        session=lambda label: SimpleNamespace(requests=0)), ui=SimpleNamespace(info=lines.append),
        _show_result=lambda ok, text: None, verification_log=log)
    job = SimpleNamespace(status="ok", display="explore#1", label="explore#1", started=0.0, text="x")
    sub = SimpleNamespace(responses_verified=2, backend=SimpleNamespace())
    subagent._show_done(parent, job, sub)
    assert "2 replies, each verified ✓ (strict)" in lines[0]
    job.label = job.display = "explore#2"  # nothing logged: it stopped before its first reply
    subagent._show_done(parent, job, None)
    assert "· 0 replies" in lines[1] and "verified" not in lines[1]
    assert lines[1].endswith("0 replies")


# ---------------------------------------------------------------- the model next to the label

MODEL = "deepseek-v4-1-flash"


def one_agent_with_model(board, phase=TOOL, detail="Grep", sub=None):
    board.add("explore#1", model=MODEL)
    board.set_backend("explore#1", sub)
    board.update("explore#1", phase, detail, count=10)


def test_plain_row_shows_the_model_next_to_the_label(monkeypatch):
    board, st, err, _ = setup(monkeypatch=monkeypatch)
    one_agent_with_model(board)
    assert frame_rows(err)[0].endswith(f"[explore#1 · {MODEL}] Running Grep 0s")


def test_sealed_row_shows_the_model_next_to_the_label(monkeypatch):
    board, st, err, _ = setup(monkeypatch=monkeypatch, size=(140, 24))
    one_agent_with_model(board, THINK, "", backend())
    row = frame_rows(err)[0]
    assert row.startswith("🔒 ") and f"[explore#1 · {MODEL}] thinking" in row and "sealed to" in row


def test_a_narrow_terminal_cuts_the_model_then_drops_it_but_keeps_the_rest(monkeypatch):
    essential = "[explore#1] Running Grep 0s"
    # 2 cells of spinner, the essential part, one cell kept free at the right edge
    for extra, tag in ((len(f" · {MODEL}"), f"[explore#1 · {MODEL}]"), (9, "[explore#1 · deeps…]"),
                       (7, "[explore#1 · dee…]"), (6, "[explore#1]"), (0, "[explore#1]")):
        columns = 2 + len(essential) + extra + 1
        board, st, err, _ = setup(monkeypatch=monkeypatch, size=(columns, 24))
        one_agent_with_model(board)
        row = frame_rows(err)[0]
        assert row.endswith(f"{tag} Running Grep 0s"), (columns, row)
        assert cells(row) <= columns - 1


@pytest.mark.parametrize("utf8", [True, False])
@pytest.mark.parametrize("columns", range(10, 131, 7))
def test_rows_with_a_model_never_wrap(monkeypatch, columns, utf8):
    board, st, err, _ = setup(monkeypatch=monkeypatch, size=(columns, 24), utf8=utf8)
    board.add("explore#1", model=f"{MODEL} · low")
    board.add("general#2", model="tinfoil-vendor-model-with-a-very-long-name")
    board.set_backend("explore#1", backend())
    board.set_backend("general#2", backend(active=False))
    board.update("explore#1", THINK, count=10)
    board.update("general#2", TOOL, "Grep")
    st.set_segment("ctx", lambda: "ctx 12.3K/128K (10%)")
    st._frame += 1
    st._draw()
    rows = frame_rows(err)
    for r in rows:
        assert cells(r) <= columns - 1, (columns, r)
        assert utf8 or r.isascii()
    if columns >= 60:  # wide enough: the label, the phase and the timer are all there
        assert "[general#2" in rows[1] and rows[1].endswith("Running Grep 0s")


def test_the_plain_verbose_line_names_the_model(monkeypatch):
    board, st, err, _ = setup(monkeypatch=monkeypatch)
    board.add("explore#1", model=MODEL)
    assert board._shown == f"[explore#1 · {MODEL}] Starting…"

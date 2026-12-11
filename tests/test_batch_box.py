"""Batches of tool calls on screen (batchbox.py): two or more calls of one reply get a start line, a bar in front
of each of their lines and an end line with the counts; a single call looks as it always did. On a UTF-8 output
the box is drawn with box-drawing characters ("╭─", "│  ▸", "╰─"), otherwise in ASCII ("+-", "| "). Covers both
drawings, denials, a permission question in the middle of a batch, Ctrl-C/Esc, failures, NO_COLOR, the dim
frame, the width of the glyphs, a sub-agent's own batch on its --verbose lines, and the same box in `sessions
show`. Offline."""
import io
import re
import threading
import unicodedata
from types import SimpleNamespace

import pytest
from rich.cells import cell_len

from shh_code import batchbox, session_cli
from shh_code.batchbox import end_line, outcome, start_line
from shh_code.ui import UI
from test_subagents import emu, make, tc

ANSI = re.compile(r"\x1b\[[0-9;]*m")

# per drawing (utf8 on/off): how the start line, a line inside the box, a call and the end lines begin
GLYPHS = {
    True: SimpleNamespace(start="╭─ batch · ", bar="│  ", call="│  ▸ ", done="╰─ done · ", stopped="╰─ stopped · ",
                          par=" · {} in parallel", sep=" · ", secs=" · "),
    False: SimpleNamespace(start="+- batch: ", bar="| ", call="| ● ", done="+- batch done: ",
                           stopped="+- batch stopped: ", par=" ({} run in parallel)", sep=", ", secs=" in "),
}


def calls(native, *specs):
    """specs: (name, id, args) -> one reply with these calls, native or emulated."""
    if native:
        return ("", [tc(name, cid, **args) for name, cid, args in specs])
    return "".join(emu(name, **args) for name, _cid, args in specs)


def done(native, text="done"):
    return (text, []) if native else text


def box_of(out, utf8=True):
    """The lines from the batch's start line to its end line, both included."""
    g = GLYPHS[utf8]
    lines = out.getvalue().splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith(g.start))
    end = next(i for i, ln in enumerate(lines) if ln.startswith((g.done, g.stopped)))
    return lines[start:end + 1]


def drawn(files, script, utf8, **kw):
    """make() with the UI drawing boxes in UTF-8 or in ASCII."""
    agent, b, out, prompts = make(files, script, **kw)
    agent.ui.utf8 = utf8
    return agent, b, out, prompts


@pytest.fixture
def files(tmp_path):
    (tmp_path / "a.txt").write_text("alpha\n")
    (tmp_path / "c.txt").write_text("gamma\n")
    return tmp_path


# ------------------------------------------------------------------ the lines themselves

def test_start_and_end_lines_in_ascii():
    assert start_line(3, 2) == "+- batch: 3 calls (2 run in parallel)"
    assert start_line(2) == "+- batch: 2 calls"
    assert end_line({"ok": 1, "denied": 1, "skipped": 1}, 3, stopped=False, secs=2.4) == \
        "+- batch done: 1 ok, 1 denied, 1 skipped in 2.4s"
    assert end_line({"ok": 1}, 3, stopped=True, secs=0.5) == "+- batch stopped: 1 ok, 2 stopped in 0.5s"
    assert end_line({"failed": 2}, 2, stopped=False) == "+- batch done: 2 failed"
    for line in (start_line(3, 2), end_line({"ok": 1, "failed": 1}, 2, stopped=True, secs=1.0)):
        assert line.isascii()


def test_start_and_end_lines_in_utf8():
    assert start_line(3, 2, utf8=True) == "╭─ batch · 3 calls · 2 in parallel"
    assert start_line(2, utf8=True) == "╭─ batch · 2 calls"
    assert end_line({"ok": 3, "denied": 1}, 4, stopped=False, secs=2.4, utf8=True) == "╰─ done · 3 ok · 1 denied · 2.4s"
    assert end_line({"ok": 1}, 3, stopped=True, secs=0.5, utf8=True) == "╰─ stopped · 1 ok · 2 stopped · 0.5s"
    assert end_line({"ok": 1, "failed": 1, "skipped": 1}, 3, stopped=False, utf8=True) == \
        "╰─ done · 1 ok · 1 failed · 1 skipped"
    assert end_line({}, 0, stopped=False, utf8=True) == "╰─ done · nothing run"
    assert batchbox.BatchBox(2, 1.0, utf8=True).end(stopped=True, now=2.0) == "╰─ stopped · 2 stopped · 1.0s"
    assert batchbox.split_frame("╭─ batch · 2 calls") == ("╭─ ", "batch · 2 calls")
    assert batchbox.split_frame("+- batch done: 2 ok") == ("+- ", "batch done: 2 ok")


def test_the_frame_glyphs_are_single_width():
    lines = [start_line(3, 2, utf8=True), end_line({"ok": 1}, 2, stopped=True, secs=1.0, utf8=True),
             batchbox.UTF8_BAR + batchbox.UTF8_CALL + " Read"]
    used = {ch for ln in lines for ch in ln if not ch.isascii()}
    assert used == set(batchbox.FRAME) == set("╭─│╰▸·")
    for ch in used:
        assert unicodedata.east_asian_width(ch) not in ("W", "F"), ch  # never double-width
        assert not 0x2580 <= ord(ch) <= 0x259F, ch  # no block or shade characters
        assert cell_len(ch) == 1, ch
    # "▸" is narrow outright; ╭ ─ │ ╰ · are East Asian ambiguous, like the "●" and "·" the UI already uses
    assert unicodedata.east_asian_width(batchbox.UTF8_CALL) == "N"
    assert {unicodedata.east_asian_width(ch) for ch in "╭─│╰·"} <= {"A", "N"}
    assert cell_len(batchbox.UTF8_BAR) == 3 and cell_len(batchbox.UTF8_BAR + "▸ ") == cell_len("│    ")


def test_outcomes_from_live_and_stored_results():
    assert outcome("ok", "x") == "ok" and outcome("denied", "The user denied Write.") == "denied"
    assert outcome("error", "no such file") == "failed"
    assert outcome("error", "interrupted by the user") == "stopped"
    assert outcome("error", "not run: the user interrupted") == "stopped"
    assert outcome("error", "stopped: the user denied Write in general#1") == "stopped"
    assert outcome("skipped", "skipped: the user denied Write earlier in this turn") == "skipped"
    # native results as the history stores them
    assert outcome("native", "file body") == "ok"
    assert outcome("native", "[denied] The user denied Write.") == "denied"
    assert outcome("native", "[error] no such file") == "failed"
    assert outcome("native", "[error] cancelled: the user interrupted") == "stopped"
    assert outcome("native", "skipped: the user denied Write earlier in this turn") == "skipped"
    # a successful result that merely starts with a bracketed word is not a stored error
    assert outcome("native", "[1/4] Resolving dependencies") == "ok"
    assert outcome("native", "[INFO] build finished") == "ok"
    assert outcome("native", "[warning] deprecated flag") == "ok"
    from shh_code.agent import _status_text
    from shh_code.batchbox import STORED_PREFIXES
    assert all(_status_text(st, "x").startswith(STORED_PREFIXES) for st in ("error", "denied"))


# ------------------------------------------------------------------ live: counts, denial, single call

@pytest.mark.parametrize("utf8", [True, False])
@pytest.mark.parametrize("native", [True, False])
def test_three_calls_with_a_denial(files, native, utf8):
    g = GLYPHS[utf8]
    agent, b, out, prompts = drawn(files, {"go": [calls(native, ("Read", "r1", {"path": "a.txt"}),
                                                        ("Write", "w1", {"path": "b.txt", "content": "x\n"}),
                                                        ("Read", "r2", {"path": "c.txt"}))]},
                                   utf8, native=native, answers=lambda q: "s")
    assert agent.run_turn("go").status == "denied"
    box = box_of(out, utf8)
    assert box[0] == g.start + "3 calls"  # the Write between the Reads: nothing runs in parallel
    assert box[-1].startswith(g.done + g.sep.join(["1 ok", "1 denied", "1 skipped"]) + g.secs)
    assert all(ln.startswith(g.bar) for ln in box[1:-1])
    assert g.call + "Read(path='a.txt')" in box and g.call + "Write(path='b.txt', content='x⏎')" in box
    assert g.call + "Read(path='c.txt')" not in box  # skipped, never shown as run
    assert len(prompts) == 1 and g.bar not in prompts[0]


def test_a_calls_own_lines_line_up_under_its_text(files):
    agent, b, out, _ = drawn(files, {"go": [calls(True, ("Read", "r1", {"path": "a.txt"}),
                                                  ("Read", "r2", {"path": "c.txt"})), done(True)]}, True)
    assert agent.run_turn("go").ok
    box = box_of(out)
    i = box.index("│  ▸ Read(path='a.txt')")
    assert box[i + 1] == "│         1\talpha"  # the result's own indent, behind the bar: under the call's text
    assert box[i + 1].index("1") > box[i].index("R")


@pytest.mark.parametrize("utf8", [True, False])
@pytest.mark.parametrize("native", [True, False])
def test_parallel_reads_and_failures_are_counted(files, native, utf8):
    g = GLYPHS[utf8]
    agent, b, out, _ = drawn(files, {"go": [calls(native, ("Read", "r1", {"path": "a.txt"}),
                                                  ("Read", "r2", {"path": "missing.txt"}),
                                                  ("Read", "r3", {"path": "c.txt"})), done(native)]},
                             utf8, native=native)
    assert agent.run_turn("go").ok
    box = box_of(out, utf8)
    assert box[0] == g.start + "3 calls" + g.par.format(3)
    assert box[-1].startswith(g.done + "2 ok" + g.sep + "1 failed" + g.secs)
    assert all(ln.startswith(g.bar) for ln in box[1:-1])


@pytest.mark.parametrize("utf8", [True, False])
@pytest.mark.parametrize("native", [True, False])
def test_a_single_call_looks_as_before(files, native, utf8):
    agent, b, out, _ = drawn(files, {"go": [calls(native, ("Read", "r1", {"path": "a.txt"})), done(native)]},
                             utf8, native=native)
    assert agent.run_turn("go").ok
    text = out.getvalue()
    assert "batch" not in text and not any(ch in text for ch in "╭╰│▸") and "\n| " not in text
    lines = text.splitlines()
    i = lines.index("● Read(path='a.txt')")
    assert lines[i + 1] == "       1\talpha"


@pytest.mark.parametrize("utf8", [True, False])
@pytest.mark.parametrize("native", [True, False])
def test_permission_question_in_the_middle_keeps_the_bar_after_it(files, native, utf8):
    g = GLYPHS[utf8]
    asked_at = []

    def answer(q):
        asked_at.append(len(out_ref[0].getvalue()))
        return "y"

    out_ref = [None]
    agent, b, out, prompts = drawn(files, {"go": [calls(native, ("Read", "r1", {"path": "a.txt"}),
                                                        ("Write", "w1", {"path": "b.txt", "content": "x\n"}),
                                                        ("Read", "r2", {"path": "c.txt"})), done(native)]},
                                   utf8, native=native, answers=answer)
    out_ref[0] = out
    assert agent.run_turn("go").ok
    # the question itself is the permission prompt's own, full width, without the bar
    assert len(prompts) == 1 and not any(ln.startswith(g.bar.strip()) for ln in prompts[0].splitlines())
    after = out.getvalue()[asked_at[0]:].splitlines()
    end = next(i for i, ln in enumerate(after) if ln.startswith(g.done))
    assert after[:end] and all(ln.startswith(g.bar) for ln in after[:end])
    assert g.call + "Read(path='c.txt')" in after[:end]
    assert after[end].startswith(g.done + "3 ok" + g.secs)
    assert (files / "b.txt").read_text() == "x\n"


@pytest.mark.parametrize("utf8", [True, False])
@pytest.mark.parametrize("native", [True, False])
def test_ctrl_c_at_the_prompt_ends_the_box_as_stopped(files, native, utf8):
    g = GLYPHS[utf8]

    def answer(q):
        raise KeyboardInterrupt

    agent, b, out, _ = drawn(files, {"go": [calls(native, ("Read", "r1", {"path": "a.txt"}),
                                                  ("Write", "w1", {"path": "b.txt", "content": "x\n"}),
                                                  ("Read", "r2", {"path": "c.txt"}))]},
                             utf8, native=native, answers=answer)
    assert agent.run_turn("go").status == "cancelled"
    box = box_of(out, utf8)
    assert box[-1].startswith(g.stopped + "1 ok" + g.sep + "2 stopped" + g.secs)
    lines = out.getvalue().splitlines()
    assert lines[lines.index(box[-1]) + 1] == "Cancelled; the tool calls were stopped."  # after the box, not inside it


@pytest.mark.parametrize("native", [True, False])
def test_esc_during_the_batch_ends_the_box_as_stopped(files, native):
    cancel = threading.Event()

    def answer(q):
        cancel.set()  # what the Esc watcher does while the call waits for its answer
        return "y"

    agent, b, out, _ = drawn(files, {"go": [calls(native, ("Read", "r1", {"path": "a.txt"}),
                                                  ("Write", "w1", {"path": "b.txt", "content": "x\n"}),
                                                  ("Read", "r2", {"path": "c.txt"}))]},
                             True, native=native, answers=answer)
    agent.cancel = cancel
    assert agent.run_turn("go").status == "cancelled"
    assert box_of(out)[-1].startswith("╰─ stopped · 1 ok · 2 stopped · ")
    assert not (files / "b.txt").exists()
    # one stop notice: the agent's own, which tells the REPL (cli._turn) not to add "interrupted (Esc)"
    assert agent.cancel_noticed
    assert out.getvalue().count("the tool calls were stopped.") == 1 and "Interrupted." not in out.getvalue()


def test_a_box_closes_when_an_exception_leaves_the_batch(files, monkeypatch):
    agent, b, out, _ = drawn(files, {"go": [calls(True, ("Read", "r1", {"path": "a.txt"}),
                                                  ("Read", "r2", {"path": "c.txt"}))]}, True)

    def boom(call):
        raise RuntimeError("boom")

    monkeypatch.setattr(agent, "_collect", boom)
    with pytest.raises(RuntimeError):
        agent.run_turn("go")
    assert box_of(out)[-1].startswith("╰─ stopped · 2 stopped · ")
    assert agent.ui.box_prefix == ""


# ------------------------------------------------------------------ the UTF-8 decision, NO_COLOR and colour

class Encoded(io.StringIO):
    def __init__(self, encoding):
        super().__init__()
        self._enc = encoding

    @property
    def encoding(self):
        return self._enc


def test_utf8_is_decided_from_the_output_like_the_status_line():
    assert UI(out=Encoded("UTF-8"), err=io.StringIO(), color=False).utf8
    assert not UI(out=Encoded("ascii"), err=io.StringIO(), color=False).utf8
    assert not UI(out=Encoded("utf-8"), err=io.StringIO(), color=False, utf8=False).utf8
    out = Encoded("ANSI_X3.4-1968")
    ui = UI(out=out, err=out, color=False)
    ui.open_box(start_line(2, utf8=ui.utf8))
    ui.tool("Read(path='a.txt')")
    ui.close_box(end_line({"ok": 2}, 2, stopped=False, utf8=ui.utf8))
    assert out.getvalue().splitlines() == ["+- batch: 2 calls", "| ● Read(path='a.txt')", "+- batch done: 2 ok"]
    assert out.getvalue().replace("●", "").isascii()


@pytest.mark.parametrize("utf8", [True, False])
def test_no_color_draws_the_box_without_escapes(files, monkeypatch, utf8):
    g = GLYPHS[utf8]
    monkeypatch.setenv("NO_COLOR", "1")
    agent, b, out, _ = make(files, {"go": [calls(True, ("Read", "r1", {"path": "a.txt"}),
                                                 ("Read", "r2", {"path": "c.txt"})), done(True)]})
    agent.ui = UI(out=out, err=out, utf8=utf8)  # colour decided from the environment
    assert agent.run_turn("go").ok
    assert "\x1b" not in out.getvalue()
    box = box_of(out, utf8)
    assert box[0] == g.start + "2 calls" + g.par.format(2) and box[-1].startswith(g.done + "2 ok")
    assert g.call + "Read(path='a.txt')" in box


@pytest.mark.parametrize("utf8", [True, False])
def test_with_colour_the_frame_is_dim_and_the_text_normal(files, utf8):
    g = GLYPHS[utf8]
    agent, b, out, _ = make(files, {"go": [calls(True, ("Read", "r1", {"path": "a.txt"}),
                                                 ("Read", "r2", {"path": "c.txt"})), done(True)]})
    agent.ui = UI(out=out, err=out, color=True, utf8=utf8)
    assert agent.run_turn("go").ok
    raw = out.getvalue()
    dim = "\x1b[2m{}\x1b[0m"
    start, end = ("╭─ ", "╰─ ") if utf8 else ("+- ", "+- ")
    assert dim.format(g.bar) in raw
    assert dim.format(start) + g.start[len(start):] + "2 calls" in raw  # the corner dim, the text not
    assert dim.format(end) + g.done[len(end):] + "2 ok" in raw
    plain = ANSI.sub("", raw).splitlines()
    assert g.start + "2 calls" + g.par.format(2) in plain and g.call + "Read(path='a.txt')" in plain


@pytest.mark.parametrize("utf8, expected", [
    (False, ["+- batch: 2 calls", "| one", "| two", "|   ✓ fine", "| a · b", "| noted", "+- batch done: 2 ok",
             "after"]),
    (True, ["╭─ batch · 2 calls", "│  one", "│  two", "│    ✓ fine", "│  a · b", "│  noted", "╰─ done · 2 ok",
            "after"]),
])
def test_multi_line_text_gets_the_bar_on_every_line(utf8, expected):
    out = io.StringIO()
    ui = UI(out=out, err=out, color=False, utf8=utf8)
    ui.open_box(start_line(2, utf8=utf8))
    ui.warn("one\ntwo")
    ui.check(True, "fine")
    ui.parts([("a", None), ("b", None)])
    ui.note("noted")
    ui.close_box(end_line({"ok": 2}, 2, stopped=False, utf8=utf8))
    ui.info("after")
    assert out.getvalue().splitlines() == expected


# ------------------------------------------------------------------ sub-agents

@pytest.mark.parametrize("utf8", [True, False])
def test_sub_agent_batches_are_drawn_inside_its_own_tagged_lines(files, utf8):
    g = GLYPHS[utf8]
    sub = ("", [tc("Read", "s1", path="a.txt"), tc("Read", "s2", path="c.txt")])
    agent, b, out, _ = drawn(files, {
        "go": [("", [tc("Agent", "a1", description="one", prompt="job one", subagent_type="explore"),
                     tc("Agent", "a2", description="two", prompt="job two", subagent_type="explore")]),
               ("done", [])],
        "job one": [sub, ("report one", [])],
        "job two": [("report two", [])],
    }, utf8, verbose=True)
    assert agent.run_turn("go").ok
    box = box_of(out, utf8)
    assert box[0] == g.start + "2 calls" + g.par.format(2)
    assert box[-1].startswith(g.done + "2 ok" + g.secs)
    assert all(ln.startswith(g.bar) for ln in box[1:-1])  # the sub-agents' lines sit inside the parent's box
    mine = [ln for ln in box if "[explore#1" in ln]
    starts = [i for i, ln in enumerate(mine) if "] " + g.start + "2 calls" + g.par.format(2) in ln]
    ends = [i for i, ln in enumerate(mine) if "] " + g.done + "2 ok" + g.secs in ln]
    assert len(starts) == len(ends) == 1 and starts[0] < ends[0]
    inner = mine[starts[0] + 1:ends[0]]
    assert inner and all("] " + g.bar in ln for ln in inner)  # its own bar, after its tag
    assert any("] " + g.call + "Read(path='a.txt')" in ln for ln in inner)
    # the other sub-agent made a single call: no box of its own
    assert not any("batch" in ln for ln in box if "[explore#2" in ln)


# ------------------------------------------------------------------ sessions show

def shown(agent, utf8=False):
    s = SimpleNamespace(id="0" * 16, title="t", turns=1, mode="key", meta={"model": "m", "backend": "script"},
                        transcript=None, messages=[m for m in agent.history if m["role"] != "system"],
                        subagent_summaries=[], audits=[])
    return session_cli.show_lines(s, utf8=utf8)


@pytest.mark.parametrize("utf8", [True, False])
@pytest.mark.parametrize("native", [True, False])
def test_sessions_show_draws_the_same_box(files, native, utf8):
    g = GLYPHS[utf8]
    agent, b, out, _ = make(files, {"go": [calls(native, ("Read", "r1", {"path": "a.txt"}),
                                                 ("Write", "w1", {"path": "b.txt", "content": "x\n"}),
                                                 ("Read", "r2", {"path": "c.txt"}))]},
                            native=native, answers=lambda q: "s")
    agent.run_turn("go")
    lines = shown(agent, utf8)
    start = lines.index(g.start + "3 calls")
    end = lines.index(g.done + g.sep.join(["1 ok", "1 denied", "1 skipped"]))
    inner = lines[start + 1:end]
    assert inner and all(ln.startswith(g.bar.strip()) for ln in inner)
    assert sum("→ " in ln for ln in inner) == 3 and sum("[tool result: " in ln for ln in inner) == 3


@pytest.mark.parametrize("utf8", [True, False])
@pytest.mark.parametrize("native", [True, False])
def test_sessions_show_marks_a_stopped_batch(files, native, utf8):
    g = GLYPHS[utf8]

    def answer(q):
        raise KeyboardInterrupt

    agent, b, out, _ = make(files, {"go": [calls(native, ("Read", "r1", {"path": "a.txt"}),
                                                 ("Write", "w1", {"path": "b.txt", "content": "x\n"}),
                                                 ("Read", "r2", {"path": "c.txt"}))]},
                            native=native, answers=answer)
    agent.run_turn("go")
    assert g.stopped + "1 ok" + g.sep + "2 stopped" in shown(agent, utf8)


def test_sessions_show_keeps_a_single_call_as_before(files):
    agent, b, out, _ = make(files, {"go": [calls(True, ("Read", "r1", {"path": "a.txt"})), done(True)]})
    agent.run_turn("go")
    for utf8 in (True, False):
        lines = shown(agent, utf8)
        assert not any(ln.startswith(("+- batch", "|", "╭", "│", "╰")) for ln in lines)
        assert "  → Read({\"path\": \"a.txt\"})" in lines


@pytest.mark.parametrize("utf8", [True, False])
def test_sessions_show_command_follows_the_ui(files, monkeypatch, utf8):
    """`shh-code sessions show` draws batches the way the UI decided (UTF-8 or ASCII)."""
    agent, b, _, _ = make(files, {"go": [calls(True, ("Read", "r1", {"path": "a.txt"}),
                                               ("Read", "r2", {"path": "c.txt"})), done(True)]})
    agent.run_turn("go")
    loaded = SimpleNamespace(id="0" * 16, title="t", turns=1, mode="key", warning=None,
                             meta={"model": "m", "backend": "script"}, transcript=None,
                             messages=[m for m in agent.history if m["role"] != "system"],
                             subagent_summaries=[], audits=[])

    class Store:
        def passphrase_enabled(self):
            return False

        def load(self, *a, **kw):
            return loaded

    monkeypatch.setattr(session_cli, "SessionStore", Store)
    monkeypatch.setattr(session_cli, "warn_env_ignored", lambda store, ui: None)
    out = io.StringIO()
    ui = UI(out=out, err=out, color=False, utf8=utf8)
    assert session_cli.sessions_main(["show", "0" * 16], ui, interactive=False, project="/p") == 0
    assert GLYPHS[utf8].start + "2 calls" in out.getvalue().splitlines()

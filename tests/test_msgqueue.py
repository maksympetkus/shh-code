"""Typing while the agent works (msgqueue.py): Enter during a turn queues the line; plain messages reach the model
between tool rounds as one user message, or as the next turn; commands run after the turn; nothing queued or
typed ahead ever answers a question; Ctrl-C keeps the queue unsent; never in -p or for sub-agents; the session
file keeps the delivered message where it went. Offline: a pipe stands in for the terminal."""
import io
import os
import pty
import select
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from shh_code import cli, escwatch, lineinput
from shh_code.activity import cells
from shh_code.agent import Agent, TurnResult
from shh_code.backends.base import WAIT
from shh_code.escwatch import EscWatcher
from shh_code.msgqueue import SENT_HEAD, MessageQueue, delivery_text, live_lines, looks_like_command
from shh_code.permissions import Permissions
from shh_code.prompt import build_system_prompt
from shh_code.status import StatusLine
from shh_code.ui import UI
from test_agent_loop import FakeBackend, call
from test_agent_native import NativeBackend, tc
from test_escwatch import FakeTermios, Out, wait_for


@pytest.fixture
def pipe():
    r, w = os.pipe()
    yield r, w
    for fd in (r, w):
        try:
            os.close(fd)
        except OSError:
            pass


def watcher(pipe, queue=None):
    w = EscWatcher(pipe[0], on_esc=lambda: None, termios_mod=FakeTermios(), poll=0.02)
    w._foreground = lambda: True
    w.queue = queue if queue is not None else MessageQueue(cli._is_command)
    w.grace = 0.05
    return w


# ------------------------------------------------------------------ the queue itself

def test_queue_add_edit_remove_clear_and_split():
    q = MessageQueue(cli._is_command)
    for text in ("first", "/usage", "! ls", "second\nline", "  ", "#remember this"):
        q.add(text)
    assert q.entries() == ["first", "/usage", "! ls", "second\nline", "#remember this"]  # blank ones skipped
    assert q.pop_last() == "#remember this"
    assert q.take_messages() == ["first", "second\nline"]
    assert q.entries() == ["/usage", "! ls"]  # commands stay for after the turn
    assert q.clear() == 2 and len(q) == 0
    assert looks_like_command("/x") and not looks_like_command("/x\ny")


def test_delivery_text_is_one_message_numbered_in_order():
    assert delivery_text(["only"]) == f"{SENT_HEAD}\nonly"
    text = delivery_text(["a", "b\nc", "d"])
    assert text.startswith("[Sent while you were working: 3 messages, in the order typed]")
    assert text.index("[1] a") < text.index("[2] b\nc") < text.index("[3] d")


def test_system_prompt_says_what_queued_messages_are_for_the_main_agent_only():
    main = build_system_prompt("/p", main=True)
    assert '"[Sent while you were working"' in main and "change course" in main
    assert "[Sent while you were working" not in build_system_prompt("/p", main=False)


# ------------------------------------------------------------------ keys during a turn

def test_enter_queues_up_edits_ctrl_u_removes_ctrl_x_clears(pipe):
    w = watcher(pipe)
    q = w.queue
    w.start()
    try:
        os.write(pipe[1], b"fix the tests\r")
        assert wait_for(lambda: q.entries() == ["fix the tests"])
        os.write(pipe[1], b"and docs\r")
        assert wait_for(lambda: len(q) == 2)
        assert w.live_lines(80, color=False) == ["  queued › fix the tests", "  queued › and docs", "› "]
        os.write(pipe[1], b"\x1b[A")  # Up: the last entry back into the draft
        assert wait_for(lambda: len(q) == 1 and w.typeahead.text() == "and docs")
        assert w.live_lines(80, color=False) == ["  queued › fix the tests", "› and docs"]
        os.write(pipe[1], b"\x7f\x7f\x7f\x7fREADME\r")  # edited and queued again
        assert wait_for(lambda: q.entries() == ["fix the tests", "and README"])
        os.write(pipe[1], b"\x1b[A")
        time.sleep(0.1)
        os.write(pipe[1], b"\x15")  # Ctrl-U on the taken-back entry: removed
        assert wait_for(lambda: q.entries() == ["fix the tests"] and w.typeahead.empty)
        os.write(pipe[1], b"\x18")  # Ctrl-X: the queue cleared
        assert wait_for(lambda: len(q) == 0)
    finally:
        w.stop()


def test_a_paste_keeps_its_lines_in_one_entry(pipe):
    w = watcher(pipe)
    w.start()
    try:
        os.write(pipe[1], b"\x1b[200~line one\nline two\x1b[201~\r")
        assert wait_for(lambda: w.queue.entries() == ["line one\nline two"])
        os.write(pipe[1], b"burst a\rburst b\r")  # no bracketed paste: one read, so one entry
        assert wait_for(lambda: len(w.queue) == 2)
        assert w.queue.entries()[1] == "burst a\nburst b"
    finally:
        w.stop()


# ------------------------------------------------------------------ delivery inside a turn

def test_queued_messages_go_between_tool_rounds_as_one_message_in_order(tmp_path):
    (tmp_path / "a.txt").write_text("hi\n")
    q = MessageQueue(cli._is_command)
    replies = [call("Read", path="a.txt"), call("Glob", pattern="*"), "done"]
    out = io.StringIO()
    backend = FakeBackend(replies)
    agent = Agent(backend, Permissions(interactive=True, auto_yes=True), UI(out=out, err=out, color=False),
                  cwd=tmp_path)
    agent.queued = q.take_messages
    q.add("also check b.txt")
    q.add("/usage")
    q.add("and keep it short")
    r = agent.run_turn("read a")
    assert r.status == "done"
    second = backend.requests[1][-1]["content"]  # the tool results and the queued messages, one user message
    assert second.index("<tool_result") < second.index("[Sent while you were working: 2 messages")
    assert second.index("[1] also check b.txt") < second.index("[2] and keep it short")
    assert "/usage" not in second and q.entries() == ["/usage"]  # commands wait for the turn's end
    assert "[Sent while" not in backend.requests[2][-1]["content"]  # delivered once
    shown = out.getvalue()  # shown once as the user's message, the way it was typed
    assert "› also check b.txt\n›\n› and keep it short\n" in shown
    assert shown.count("also check b.txt") == 1 and "[Sent while" not in shown


def test_native_delivery_is_a_user_message_after_the_tool_results(tmp_path):
    q = MessageQueue(cli._is_command)
    out = io.StringIO()
    b = NativeBackend([("", [tc("Glob", "g1", pattern="*")], None), ("ok", [], None)])
    agent = Agent(b, Permissions(interactive=True), UI(out=out, err=out, color=False), cwd=tmp_path)
    agent.queued = q.take_messages
    q.add("stop after this")
    agent.run_turn("list")
    assert [m["role"] for m in b.requests[1]] == ["system", "user", "assistant", "tool", "user"]
    assert b.requests[1][-1]["content"] == f"{SENT_HEAD}\nstop after this"


def test_a_turn_with_no_further_round_leaves_the_queue_for_the_next_turn(tmp_path):
    q = MessageQueue(cli._is_command)
    agent = Agent(FakeBackend(["just an answer"]), Permissions(interactive=True),
                  UI(out=io.StringIO(), err=io.StringIO(), color=False), cwd=tmp_path)
    agent.queued = q.take_messages
    q.add("one more thing")
    agent.run_turn("hi")
    assert q.entries() == ["one more thing"]


def test_sub_agents_never_take_the_queue(tmp_path):
    taken = []
    sub = Agent(FakeBackend([call("Glob", pattern="*"), "r"]), Permissions(interactive=True),
                UI(out=io.StringIO(), err=io.StringIO(), color=False), cwd=tmp_path, depth=1)
    sub.queued = lambda: taken.append(1) or ["x"]
    assert not sub.deliver_queued()
    sub.run_turn("go")
    assert taken == []


# ------------------------------------------------------------------ the REPL around it

class FakeWatcher:
    """What _turn and _keep_typeahead need of the installed watcher, without a terminal."""

    def __init__(self, queue):
        self.queue, self.fired = queue, False

    def start(self):
        pass

    def stop(self):
        return ""

    def hint(self):
        return ""

    def live_lines(self, width, utf8=True, color=True):
        return []


class FakeAgent:
    def __init__(self, during):
        self.during, self.turns = list(during), []
        self.depth, self.queued = 0, None

    def run_turn(self, text):
        self.turns.append(text)
        step = self.during.pop(0) if self.during else None
        return step() if step else TurnResult("done")


def run_repl(agent, queue, monkeypatch, typed=()):
    lines = list(typed)

    def input_fn(prompt):
        if not lines:
            raise EOFError
        return lines.pop(0)

    shell = []
    monkeypatch.setattr(cli, "_shell_command", lambda text, *a: shell.append(text))
    out = io.StringIO()
    ui = UI(out=out, err=out, color=False)
    escwatch.install(FakeWatcher(queue))
    try:
        code = cli._repl_loop(agent, ui, False, input_fn, None, None, True, None, queue)
    finally:
        escwatch.install(None)
    return code, out.getvalue(), shell


def test_commands_and_bang_lines_run_after_the_turn_then_messages_go_as_the_next_turn(monkeypatch):
    q = MessageQueue(cli._is_command)

    def busy():
        for text in ("/todos", "fix b", "! ls", "and c"):
            q.add(text)
        return TurnResult("done")

    agent = FakeAgent([busy])
    agent.todo_report = lambda: "TODO-REPORT"
    code, out, shell = run_repl(agent, q, monkeypatch, ["start"])
    assert code == 0 and shell == ["! ls"]
    assert agent.turns == ["start", delivery_text(["fix b", "and c"])]
    # shown once, as typed, the way a message from the prompt is: no head, no numbers
    assert out.index("TODO-REPORT") < out.index("› fix b\n›\n› and c\n")
    assert out.count("fix b") == 1 and "[Sent while" not in out and "[1]" not in out


def test_a_queued_exit_ends_after_the_turn_and_says_what_was_not_sent(monkeypatch):
    q = MessageQueue(cli._is_command)
    agent = FakeAgent([lambda: (q.add("/exit"), q.add("never sent"), TurnResult("done"))[-1]])
    code, out, _ = run_repl(agent, q, monkeypatch, ["start", "not read"])
    assert code == 0 and agent.turns == ["start"]
    assert "Not sent or run (queued with /exit): 1 item." in out and "never sent" in out


@pytest.mark.parametrize("ending", ["interrupt", "cancelled", "denied"])
def test_after_ctrl_c_esc_or_a_denial_the_queue_is_kept_unsent_on_the_prompt(monkeypatch, ending):
    q = MessageQueue(cli._is_command)

    def busy():
        q.add("queued one")
        q.add("/usage")
        if ending == "interrupt":
            raise KeyboardInterrupt
        return TurnResult(ending)

    agent = FakeAgent([busy])
    lineinput.use_external_prefill(True)
    try:
        code, out, _ = run_repl(agent, q, monkeypatch, ["start"])
        assert agent.turns == ["start"] and len(q) == 0
        assert lineinput.take_prefill() == "queued one\n/usage"
        assert "2 queued messages not sent; they are on the prompt to edit or send." in out
    finally:
        lineinput.detach_external()


def test_not_offered_without_a_terminal_or_with_p(monkeypatch):
    agent = SimpleNamespace(depth=0, queued=None)
    ui = SimpleNamespace(info=lambda *a: None, ensure_newline=lambda: None, status=None)
    cli.repl(agent, ui, interactive=False, input_fn=lambda p: (_ for _ in ()).throw(EOFError()))
    assert agent.queued is None and escwatch.current() is None


# ------------------------------------------------------------------ typed-ahead keys never answer a question

class Pressed(Out):
    """`early` keys arrive as the question is being drawn (too soon to be a reply); `late` ones after it was
    shown and read."""

    def __init__(self, fd, early, late):
        super().__init__()
        self.fd, self.early, self.late = fd, early, late

    def write(self, s):
        if not self.text:
            os.write(self.fd, self.early)
            threading.Timer(0.15, os.write, (self.fd, self.late)).start()
        super().write(s)


def _stale_question(p):
    """The expired-collateral question exactly as the CLI asks it (cli._ask_withdrawn_with's ask_stale)."""
    from types import SimpleNamespace

    from shh_code.attestation.collateral import Stale
    from shh_code.backends.tinfoil import WithdrawnPolicy
    from shh_code.cli import _ask_withdrawn_with

    backend = SimpleNamespace(withdrawn=WithdrawnPolicy())
    _ask_withdrawn_with(backend, p)
    return backend.withdrawn.decide_stale(Stale("amd-crl/Turin", "AMD's list", "AMD", "risk", "list", 0, 3 * 86400))


def _kinds():
    return {
        "tool approval": (lambda p: p.check("Bash", "Bash(rm x)").allowed, b"n\r"),
        "web question": (lambda p: p.ask("web", "query", "Send this search?").allowed, b"n\r"),
        "new release line": (lambda p: p.ask("new release line", "line", "Accept?", always_ok=False).allowed, b"\r"),
        "withdrawn release": (lambda p: p.ask("withdrawn release", "w", "Use it?", always_ok=False).allowed, b"\r"),
        "expired revocation data": (_stale_question, b"\r"),
        "blocked-fetch retry": (lambda p: p.choose("blocked", "Retry?", (("r", "retry", "[r]etry"),
                                                                         ("s", "skip", "[s]kip")), "skip") == "retry",
                                b"\r"),
        "outside path": (lambda p: p.ask_path("Read", "read", Path("/x/y"), Path("/x")).allowed, b"n\r"),
    }


@pytest.mark.parametrize("kind", list(_kinds()))
@pytest.mark.parametrize("early", [b"y\r", b"\r", b"a\r", b"r\r", b"y"])
def test_typed_ahead_y_or_enter_never_answers_any_question(pipe, monkeypatch, kind, early):
    ask, late = _kinds()[kind]
    w = watcher(pipe)
    monkeypatch.setattr(w, "ask", lambda q, out=None, **kw: EscWatcher.ask(w, q, out=Pressed(pipe[1], early, late), **kw))
    escwatch.install(w)
    try:
        with escwatch.during_turn():
            os.write(pipe[1], early)  # typed during the turn, just before the question appears
            assert ask(Permissions(interactive=True)) is False
            # what the watcher read before the question is ordinary typing (Enter queues it); what reached the
            # question too soon stays in the draft: either way it answered nothing
            assert all(e == early.strip().decode() for e in w.queue.entries())
            assert set(w.typeahead.text().replace(" ", "")) <= set(early.strip().decode())
    finally:
        escwatch.install(None)


def test_a_fresh_y_after_the_question_is_shown_still_approves(pipe, monkeypatch):
    w = watcher(pipe)
    monkeypatch.setattr(w, "ask", lambda q, out=None, **kw: EscWatcher.ask(w, q, out=Pressed(pipe[1], b"n\r", b"y\r"), **kw))
    escwatch.install(w)
    try:
        with escwatch.during_turn():
            assert Permissions(interactive=True).check("Bash", "Bash(ls)").allowed
    finally:
        escwatch.install(None)


def test_queued_text_is_never_read_by_a_question(pipe, monkeypatch):
    w = watcher(pipe)
    w.queue.add("y")
    monkeypatch.setattr(w, "ask", lambda q, out=None, **kw: EscWatcher.ask(w, q, out=Pressed(pipe[1], b"", b"\r"), **kw))
    escwatch.install(w)
    try:
        with escwatch.during_turn():
            assert not Permissions(interactive=True).check("Bash", "Bash(ls)").allowed
        assert w.queue.entries() == ["y"]
    finally:
        escwatch.install(None)


def test_without_the_watcher_a_question_discards_keys_typed_before_it():
    master, slave = pty.openpty()
    try:
        os.write(master, b"y\n")
        f = os.fdopen(os.dup(slave), "r")
        try:
            assert select.select([f], [], [], 0.5)[0]
            lineinput.discard_pending(f)
            assert not select.select([f], [], [], 0.1)[0]
        finally:
            f.close()
    finally:
        os.close(master)
        os.close(slave)


# ------------------------------------------------------------------ the session file

def test_the_session_file_has_the_queued_message_where_it_was_delivered(tmp_path):
    from test_p11_sessions_recorder import load, recorder

    q = MessageQueue(cli._is_command)
    b = NativeBackend([("", [tc("Glob", "g1", pattern="*")], None), ("ok", [], None)])
    agent = Agent(b, Permissions(interactive=True), UI(out=io.StringIO(), err=io.StringIO(), color=False),
                  cwd=tmp_path)
    agent.recorder = rec = recorder()
    agent.queued = q.take_messages
    q.add("typed meanwhile")
    agent.run_turn("list")
    roles = [(m["role"], m.get("content", "")) for m in load(rec).messages]
    assert [r for r, _ in roles] == ["user", "assistant", "tool", "user", "assistant"]
    assert roles[3][1] == f"{SENT_HEAD}\ntyped meanwhile"


def test_a_stop_while_the_queue_runs_puts_the_rest_back_on_the_prompt(monkeypatch):
    q = MessageQueue(cli._is_command)

    def interrupted_compact(rest, agent, ui):  # what _compact_command does after Ctrl-C there
        cli._keep_typeahead(ui, escwatch.Turn(), stopped=True)

    monkeypatch.setattr(cli, "_compact_command", interrupted_compact)
    agent = FakeAgent([lambda: (q.add("/compact"), q.add("then this"), TurnResult("done"))[-1]])
    lineinput.use_external_prefill(True)
    try:
        run_repl(agent, q, monkeypatch, ["start"])
        assert agent.turns == ["start"]  # the queued message did not go after the stop
        assert lineinput.take_prefill() == "then this"  # as typed, not yet marked as sent
    finally:
        lineinput.detach_external()


# ------------------------------------------------------------------ the layout: queued rows above an input row

def typed(pipe, *keys):
    """Each of `keys` written on its own once the previous one was read, as a person types (several lines in one
    read are a paste from a terminal without bracketed paste, which stays one entry)."""
    for k in keys:
        os.write(pipe[1], k)
        assert wait_for(lambda: not select.select([pipe[0]], [], [], 0)[0])
        time.sleep(0.03)


class TTY(io.StringIO):
    def isatty(self):
        return True


@pytest.fixture
def screen(pipe, monkeypatch):
    """A turn in progress: the watcher on `pipe`, a status line on a fake terminal showing a phase, and the
    footer wired up by escwatch.during_turn. Yields (watcher, status, rows) where rows() is the frame on screen."""
    monkeypatch.setenv("COLUMNS", "60")
    monkeypatch.setenv("LINES", "24")
    w = watcher(pipe)
    status = StatusLine(TTY(), enabled=True, color=False, animate=False, utf8=True)
    escwatch.install(w)
    try:
        with escwatch.during_turn(status=status):
            status.set(WAIT)

            def rows():
                return status._last.split("\n") if status.visible else []

            yield w, status, rows
    finally:
        escwatch.install(None)


def test_busy_with_nothing_typed_the_bottom_row_is_an_empty_input_line(screen):
    w, status, rows = screen
    assert rows()[0].startswith(("⠋", "•")) and "Waiting for response" in rows()[0]
    assert rows()[1:] == ["› "]
    assert "queued" not in rows()[0]  # the status line no longer carries the queue


def test_typing_shows_on_the_input_line_at_once(screen, pipe):
    w, status, rows = screen
    os.write(pipe[1], b"fix the")
    assert wait_for(lambda: rows()[-1] == "› fix the")  # redrawn by the key (status.refresh), not a tick
    os.write(pipe[1], b"\x7f\x7fhem")
    assert wait_for(lambda: rows()[-1] == "› fix them")


def test_two_queued_messages_are_two_rows_above_the_input_line_in_order(screen, pipe):
    w, status, rows = screen
    typed(pipe, b"first one\r", b"second one\r", b"partial")
    assert wait_for(lambda: rows()[1:] == ["  queued › first one", "  queued › second one", "› partial"])


def test_ctrl_u_up_and_ctrl_x_update_the_rows(screen, pipe):
    w, status, rows = screen
    typed(pipe, b"one\r", b"two\r", b"three\r")
    assert wait_for(lambda: rows()[1:] == ["  queued › one", "  queued › two", "  queued › three", "› "])
    os.write(pipe[1], b"\x15")  # Ctrl-U on an empty input line: the last queued row goes
    assert wait_for(lambda: rows()[1:] == ["  queued › one", "  queued › two", "› "])
    os.write(pipe[1], b"\x1b[A")  # Up: the last one comes back to edit
    assert wait_for(lambda: rows()[1:] == ["  queued › one", "› two"])
    os.write(pipe[1], b"\x15")  # Ctrl-U on a draft clears the draft only
    assert wait_for(lambda: rows()[1:] == ["  queued › one", "› "])
    typed(pipe, b"again\r", b"\x18")  # Ctrl-X: every queued row goes
    assert wait_for(lambda: rows()[1:] == ["› "])


def test_rows_are_cut_to_the_width_and_line_breaks_show_as_one_row():
    rows = live_lines(["a long queued message that goes on and on", "two\nlines"], "and the draft typed so far",
                      24, color=False)
    assert rows == ["  queued › a long queue…", "  queued › two ⏎ lines", "› …he draft typed so far"]
    assert all(len(r) <= 24 for r in rows)
    assert live_lines([], "x" * 40, 10, color=False) == ["› …xxxxxxx"]  # the end of the draft: the typing
    assert live_lines(["a\nb"], "c\td", 40, utf8=False, color=False) == ["  queued > a | b", "> c d"]
    assert live_lines(["\x1b[31mred"], "", 40, color=False) == ["  queued › [31mred", "› "]  # no escapes


def test_at_most_five_queue_rows_the_oldest_folded_into_a_count():
    rows = live_lines([f"m{i}" for i in range(1, 8)], "", 40, color=False)
    assert rows == ["  queued · +3 more", "  queued › m4", "  queued › m5", "  queued › m6", "  queued › m7", "› "]
    assert live_lines([f"m{i}" for i in range(1, 6)], "", 40, color=False)[:5] == [
        f"  queued › m{i}" for i in range(1, 6)]
    coloured = live_lines(["q"], "d", 40)
    assert coloured[0].startswith("\033[2m") and coloured[1] == "\033[1m›\033[0m d"  # dim rows, bold marker


def test_delivery_clears_the_rows_and_echoes_the_message_once(screen, pipe, tmp_path):
    w, status, rows = screen
    typed(pipe, b"also check b.txt\r", b"and be brief\r")
    assert wait_for(lambda: len(rows()) == 4)
    out = io.StringIO()
    ui = UI(out=out, err=status.stream, color=False, status=status)
    agent = Agent(FakeBackend(["unused"]), Permissions(interactive=True), ui, cwd=tmp_path)
    agent.queued = w.queue.take_messages
    agent.history.append({"role": "user", "content": "go"})
    assert agent.deliver_queued()
    status.set(WAIT, "again")
    assert rows()[1:] == ["› "]  # the queued rows are gone from the live area
    assert out.getvalue() == "› also check b.txt\n›\n› and be brief\n\n"  # in the scrollback, once, as typed
    assert agent.history[-1]["content"].endswith(delivery_text(["also check b.txt", "and be brief"]))


def test_a_question_hides_the_input_line(screen, pipe):
    w, status, rows = screen
    typed(pipe, b"queued\r", b"draft")
    assert wait_for(lambda: rows()[-1] == "› draft")
    with w.paused():  # every question pauses the watcher (permissions.Permissions, lineinput)
        assert w.live_lines(60) == []
        status._draw()  # even a frame drawn now has no input row, so typing plainly goes to the question
        assert all(not r.startswith(("›", "  queued")) for r in rows())
        with status.paused():  # and the questions pause the status line too: nothing of it on screen
            assert rows() == []
    status.set(WAIT, "after")  # the next frame (a tick or a phase) has it again
    assert rows()[-1] == "› draft"


def test_narrow_and_short_terminals_never_wrap_or_overflow(screen, pipe, monkeypatch):
    w, status, rows = screen
    typed(pipe, b"a queued message wider than the screen\r", b"and a draft wider than the screen")
    assert wait_for(lambda: rows()[-1].endswith("screen"))
    for cols in (30, 12, 4):
        monkeypatch.setenv("COLUMNS", str(cols))
        status._draw()
        assert all(cells(r) <= cols - 1 for r in rows()), (cols, rows())
        assert rows()[-1].startswith("›")
    monkeypatch.setenv("COLUMNS", "60")
    typed(pipe, b"\r", *(b"m%d\r" % i for i in range(9)))
    assert wait_for(lambda: len(w.queue) == 11)
    monkeypatch.setenv("LINES", "6")  # three rows of footer at most: the newest queue rows and the input row
    status._draw()
    assert rows()[1:] == ["  queued › m7", "  queued › m8", "› "]

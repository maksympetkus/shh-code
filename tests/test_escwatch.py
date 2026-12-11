"""Esc as an interrupt (escwatch.py): the Esc/escape-sequence classifier, type-ahead, the watcher's life
cycle (the terminal is put back on every way out), prompts never seeing the watcher, and Esc taking the
same SIGINT path as Ctrl-C. Offline; a pipe stands in for the terminal and a fake termios records modes."""
import os
import select
import signal
import threading
import time
from types import SimpleNamespace

import pytest

from shh_code import escwatch, lineinput, settings
from shh_code.escwatch import ESC, SEQ, TEXT, EscParser, EscWatcher, TypeAhead
from shh_code.permissions import USER_STOPPED, Permissions

# ------------------------------------------------------------------ the classifier

def run(chunks, end=1.0):
    """Feed (time, bytes) chunks, then let every deadline pass; returns the events."""
    p = EscParser(0.05)
    out = []
    for t, data in chunks:
        out += p.expire(t)
        out += p.feed(data, t)
    out += p.expire(end)
    return out


def test_lone_esc_only_after_the_timeout():
    p = EscParser(0.05)
    assert p.feed(b"\x1b", 0.0) == []
    assert p.deadline() == pytest.approx(0.05)
    assert p.expire(0.049) == []
    assert p.expire(0.05) == [(ESC, None)]
    assert p.deadline() is None


@pytest.mark.parametrize("seq", [b"\x1b[A", b"\x1b[B", b"\x1bOC", b"\x1bOD", b"\x1b[1;5C", b"\x1b[3~",
                                 b"\x1b[15~", b"\x1bOP"])
def test_arrow_and_function_keys_are_sequences(seq):
    assert run([(0.0, seq)]) == [(SEQ, seq)]


def test_a_sequence_split_across_reads_inside_the_timeout_is_still_a_sequence():
    assert run([(0.0, b"\x1b"), (0.03, b"[A")]) == [(SEQ, b"\x1b[A")]


def test_esc_then_a_key_after_the_timeout_is_an_esc_and_the_key():
    assert run([(0.0, b"\x1b"), (0.2, b"x")]) == [(ESC, None), (TEXT, "x")]


def test_alt_combos_are_not_interrupts():
    assert run([(0.0, b"\x1bx")]) == [(SEQ, b"\x1bx")]
    assert run([(0.0, "\x1bé".encode())]) == [(SEQ, "\x1bé".encode())]
    assert run([(0.0, b"\x1b\x7f")]) == [(SEQ, b"\x1b\x7f")]  # Alt-Backspace


def test_bracketed_paste_markers_are_sequences_and_the_paste_is_text():
    events = run([(0.0, b"\x1b[200~hello\nworld\x1b[201~")])
    assert events == [(SEQ, b"\x1b[200~"), (TEXT, "hello\nworld"), (SEQ, b"\x1b[201~")]
    assert ESC not in [k for k, _ in events]


def test_a_paste_split_across_reads():
    events = run([(0.0, b"\x1b[200~ab"), (0.01, b"c\x1b[2"), (0.02, b"01~z")])
    assert "".join(v for k, v in events if k == TEXT) == "abcz"
    assert ESC not in [k for k, _ in events]


def test_an_unfinished_sequence_expires_as_a_sequence_never_an_esc():
    assert run([(0.0, b"\x1b[1;")]) == [(SEQ, b"\x1b[1;")]


def test_double_esc_is_two_escs():
    assert run([(0.0, b"\x1b\x1b")]) == [(ESC, None), (ESC, None)]


def test_text_around_an_esc_and_utf8_split_across_reads():
    assert run([(0.0, "aé".encode()[:2]), (0.01, "aé".encode()[2:] + b"\x1b")]) == \
        [(TEXT, "a"), (TEXT, "é"), (ESC, None)]


def test_typeahead_editing():
    t = TypeAhead()
    t.add("helo\x7flo  world\x17there\rnext\tx\x04\x01")
    assert t.take() == "hello  there next x"
    assert t.take() == ""
    t.add("gone\x15kept")
    assert t.take() == "kept"
    small = TypeAhead(limit=3)
    small.add("abcdef")
    assert small.take() == "abc"


# ------------------------------------------------------------------ the watcher, on a pipe

class FakeTermios:
    ECHO, ICANON, ISIG = 0o10, 0o2, 0o1
    VMIN, VTIME = 6, 5
    TCSANOW = 0
    error = OSError

    def __init__(self):
        self.mode = [0, 0, 0, self.ECHO | self.ICANON | self.ISIG, 0, 0, [b"\x00"] * 20]
        self.sets = []

    def tcgetattr(self, fd):
        return [*self.mode[:6], list(self.mode[6])]

    def tcsetattr(self, fd, when, attrs):
        self.mode = [*attrs[:6], list(attrs[6])]
        self.sets.append(self.cooked())

    def cooked(self):
        return bool(self.mode[3] & self.ICANON) and bool(self.mode[3] & self.ECHO)


@pytest.fixture
def pipe():
    r, w = os.pipe()
    yield r, w
    for fd in (r, w):
        try:
            os.close(fd)
        except OSError:
            pass


def make(pipe, on_esc=None):
    r, _ = pipe
    t = FakeTermios()
    w = EscWatcher(r, on_esc=on_esc or (lambda: None), termios_mod=t, poll=0.02)
    w._foreground = lambda: True
    return w, t


def wait_for(cond, timeout=2.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.005)
    return False


def test_start_switches_to_cbreak_keeping_isig_and_stop_restores(pipe):
    w, t = make(pipe)
    w.start()
    try:
        assert not t.cooked() and t.mode[3] & t.ISIG and w.active
        assert t.mode[6][t.VMIN] == 1 and t.mode[6][t.VTIME] == 0
    finally:
        assert w.stop() == ""
    assert t.cooked() and not w.started
    assert not any(th.name == "esc-watcher" for th in threading.enumerate())
    assert w.stop() == ""  # twice is fine


def test_esc_fires_once_and_arrows_do_not(pipe):
    fired = []
    w, t = make(pipe, on_esc=lambda: fired.append(time.monotonic()))
    w.start()
    try:
        os.write(pipe[1], b"\x1b[A\x1bOB\x1bx")
        time.sleep(0.15)
        assert fired == []
        os.write(pipe[1], b"\x1b")
        assert wait_for(lambda: fired)
        os.write(pipe[1], b"\x1b")  # a second Esc while interrupting: nothing more
        time.sleep(0.15)
        assert len(fired) == 1 and w.fired and w.hint() == "interrupting…"
    finally:
        w.stop()


def test_typed_text_is_kept_and_returned_by_stop(pipe):
    w, _ = make(pipe)
    w.start()
    os.write(pipe[1], b"hello\x1b[Dthere")
    assert wait_for(lambda: "".join(w.typeahead._chars) == "hellothere")  # stop() keeps what was read by then
    assert w.stop() == "hellothere" and not w.fired


def test_terminal_restored_when_the_turn_raises(pipe):
    w, t = make(pipe)
    escwatch.install(w)
    try:
        state = escwatch.Turn()
        with pytest.raises(RuntimeError):
            with escwatch.during_turn(state):
                assert not t.cooked()
                raise RuntimeError("boom")
        assert t.cooked() and not w.started
        with pytest.raises(KeyboardInterrupt):
            with escwatch.during_turn():
                raise KeyboardInterrupt
        assert t.cooked() and not w.started
    finally:
        escwatch.install(None)


def test_paused_gives_the_terminal_back_and_reads_nothing(pipe):
    w, t = make(pipe)
    w.start()
    try:
        with w.paused():
            assert t.cooked() and not w.active and w.hint() == ""
            os.write(pipe[1], b"\x1by\n")  # meant for the prompt: neither read nor an interrupt
            time.sleep(0.15)
            with w.paused():  # nested
                assert t.cooked()
            assert t.cooked()
            # still there for the prompt; read while paused, since once watching again the watcher may take it
            assert select.select([pipe[0]], [], [], 1.0)[0] and os.read(pipe[0], 16) == b"\x1by\n"
        assert not t.cooked() and w.active and not w.fired
    finally:
        w.stop()
    assert t.cooked()


def test_permission_prompt_never_sees_the_watcher(pipe):
    w, t = make(pipe)
    seen = []

    def input_fn(question):
        seen.append((t.cooked(), w.active))
        return "y"

    perms = Permissions(interactive=True, input_fn=input_fn)
    escwatch.install(w)
    try:
        with escwatch.during_turn():
            assert perms.check("Bash", "Bash(ls)").allowed
            assert perms.ask("web", "detail", "Fetch?").allowed
            assert not t.cooked() and w.active  # watching again after each question
    finally:
        escwatch.install(None)
    assert seen == [(True, False), (True, False)]


def test_an_answer_with_an_esc_in_it_is_no():
    perms = Permissions(interactive=True, input_fn=lambda q: "\x1b")
    assert not perms.check("Bash", "Bash(ls)").allowed


def test_prompt_input_pauses_the_watcher(pipe, monkeypatch):
    w, t = make(pipe)
    seen = []
    monkeypatch.setattr("builtins.input", lambda prompt="": seen.append((t.cooked(), w.active)) or "x")
    escwatch.install(w)
    try:
        with escwatch.during_turn():
            assert lineinput.prompt_input("? ") == "x"
    finally:
        escwatch.install(None)
    assert seen == [(True, False)]


# ------------------------------------------------------------------ the key-by-key answer

class Out:
    def __init__(self):
        self.text = ""

    def write(self, s):
        self.text += s

    def flush(self):
        pass


class Pressed(Out):
    """The user presses `keys` once the question is on screen and they have had time to read it (after the
    watcher's grace period): keys typed before that never answer it (see test_msgqueue.py)."""

    def __init__(self, fd, keys, delay=0.08):
        super().__init__()
        self.fd, self.keys, self.delay = fd, keys, delay

    def write(self, s):
        if not self.text:
            threading.Timer(self.delay, os.write, (self.fd, self.keys)).start()
        super().write(s)


@pytest.mark.parametrize("keys,answer", [(b"y\r", "y"), (b"\x1b[Ayes\n", "yes"), (b"ab\x7f\x7fn\r", "n"),
                                         (b"\x1b", "n"), (b"y\x1b", "n"), (b"zz\x15a\r", "a")])
def test_ask_reads_key_by_key_and_esc_is_no(pipe, keys, answer):
    w, t = make(pipe)
    w.grace = 0.03
    out = Pressed(pipe[1], keys)
    assert w.ask("Allow? ", out=out) == answer
    assert out.text.startswith("Allow? ") and out.text.endswith("\n")
    assert t.cooked()  # put back as it was


def test_ask_ctrl_d_on_an_empty_answer_is_eof(pipe):
    w, t = make(pipe)
    w.grace = 0.03
    with pytest.raises(EOFError):
        w.ask("Allow? ", out=Pressed(pipe[1], b"\x04"))
    assert t.cooked()


def test_permissions_use_ask_on_the_real_prompt_and_esc_denies(pipe, monkeypatch):
    w, t = make(pipe)
    asked = []

    w.grace = 0.03

    def ask(q, out=None, **kw):  # the user presses Esc once the question is on screen, when the watcher has let go
        asked.append(w.active)
        return EscWatcher.ask(w, q, out=Pressed(pipe[1], b"\x1b"), **kw)

    monkeypatch.setattr(w, "ask", ask)
    escwatch.install(w)
    try:
        with escwatch.during_turn() as state:
            d = Permissions(interactive=True).check("Bash", "Bash(ls)")
        # Esc answers "no, and stop" (permissions.USER_STOPPED) without firing the watcher's own stop
        assert not d.allowed and d.reason == USER_STOPPED and not state.fired and asked == [True]
    finally:
        escwatch.install(None)


# ------------------------------------------------------------------ the same path as Ctrl-C

def test_default_on_esc_is_sigint_to_the_main_thread(pipe):
    got = []
    old = signal.signal(signal.SIGINT, lambda s, f: got.append(threading.current_thread().name))
    try:
        r, _ = pipe
        w = EscWatcher(r, termios_mod=FakeTermios(), poll=0.02)  # default on_esc
        w._foreground = lambda: True
        w.start()
        try:
            os.write(pipe[1], b"\x1b")
            assert wait_for(lambda: got)
        finally:
            w.stop()
    finally:
        signal.signal(signal.SIGINT, old)
    assert got == ["MainThread"]


def test_repl_turn_stopped_by_esc_says_so_and_keeps_typeahead(pipe, monkeypatch):
    from shh_code import cli

    r, wfd = pipe
    t = FakeTermios()
    w = EscWatcher(r, termios_mod=t, poll=0.02)
    w._foreground = lambda: True
    lines = []
    ui = SimpleNamespace(status=SimpleNamespace(set_segment=lambda *a, **k: None),
                         warn=lines.append, info=lines.append)
    prefilled = []
    monkeypatch.setattr(cli, "set_prefill", lambda text: prefilled.append(text) or True)

    class Agent:
        def run_turn(self, text):
            os.write(wfd, b"next one\x1b")
            end = time.monotonic() + 5
            while time.monotonic() < end:  # a slow reply; Ctrl-C's KeyboardInterrupt ends it
                time.sleep(0.01)
            raise AssertionError("not interrupted")

    escwatch.install(w)
    try:
        start = time.monotonic()
        assert cli._turn(Agent(), ui, "hi") is None
        assert time.monotonic() - start < 1.0
    finally:
        escwatch.install(None)
    assert lines == [escwatch.NOTICE] and prefilled == ["next one"] and t.cooked()


def test_sigint_while_stopping_goes_to_the_handler_afterwards(pipe):
    w, t = make(pipe)
    w.start()
    orig = w.restore

    def restore_with_ctrl_c():
        signal.raise_signal(signal.SIGINT)  # lands half way through stop()
        orig()

    w.restore = restore_with_ctrl_c
    with pytest.raises(KeyboardInterrupt):
        w.stop()
    assert t.cooked() and not w.started


def test_no_watcher_without_a_terminal_or_when_switched_off(tmp_path, monkeypatch):
    r, w = os.pipe()
    try:
        assert escwatch.make_watcher(SimpleNamespace(fileno=lambda: r)) is None
    finally:
        os.close(r)
        os.close(w)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(settings, "user_path", lambda: tmp_path / "settings.json")
    assert settings.esc_interrupt_enabled() is True
    (tmp_path / "settings.json").write_text('{"ui": {"esc_interrupt": false}}')
    assert settings.esc_interrupt_enabled() is False
    with pytest.raises(settings.SettingsError):
        settings.check_ui({"esc_interrupt": "no"}, "x")


def test_repl_with_an_input_fn_installs_no_watcher():
    from shh_code import cli

    seen = []

    def input_fn(prompt):
        seen.append(escwatch.current())
        raise EOFError

    ui = SimpleNamespace(info=lambda *a: None, ensure_newline=lambda: None, status=None)
    cli.repl(SimpleNamespace(), ui, interactive=False, input_fn=input_fn)
    assert seen == [None] and escwatch.current() is None


# ------------------------------------------------------------------ prefill

def test_prefill_through_the_pre_input_hook(monkeypatch):
    hooks, inserted = [], []
    rl = SimpleNamespace(set_pre_input_hook=hooks.append, insert_text=inserted.append,
                         redisplay=lambda: None)
    monkeypatch.setitem(__import__("sys").modules, "readline", rl)

    def fake_input(prompt=""):
        hooks[-1]()  # readline calls the hook before reading
        return "".join(inserted)

    monkeypatch.setattr("builtins.input", fake_input)
    assert lineinput.set_prefill("typed ahead")
    assert lineinput.main_input("› ") == "typed ahead"
    assert hooks[-1] is None  # the hook removes itself
    inserted.clear()
    monkeypatch.setattr("builtins.input", lambda prompt="": "".join(inserted))
    assert lineinput.main_input("› ") == ""  # and the next prompt starts empty


def test_a_question_never_takes_the_main_prompts_prefill(monkeypatch):
    hooks, inserted = [], []
    rl = SimpleNamespace(set_pre_input_hook=hooks.append, insert_text=inserted.append, redisplay=lambda: None)
    monkeypatch.setitem(__import__("sys").modules, "readline", rl)
    monkeypatch.setattr("builtins.input", lambda prompt="": "".join(inserted))
    assert lineinput.set_prefill("y")
    assert lineinput.prompt_input("Resume it? [y/N] ") == "" and hooks == []  # type-ahead is not an answer
    hooks.append(None)
    monkeypatch.setattr("builtins.input", lambda prompt="": (hooks[-1] and hooks[-1]()) or "".join(inserted))
    assert lineinput.main_input("› ") == "y"  # still there for the main prompt


def test_prefill_impossible_without_readline_hooks(monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "readline", SimpleNamespace())
    assert not lineinput.set_prefill("x")
    monkeypatch.delitem(__import__("sys").modules, "readline")
    assert not lineinput.can_prefill() and not lineinput.set_prefill("x")


def test_ctrl_z_gives_the_shell_its_terminal_back_and_fg_brings_cbreak_back(pipe, monkeypatch):
    w, t = make(pipe)
    w.start()
    try:
        assert signal.getsignal(signal.SIGTSTP) == w._on_tstp
        seen = []

        def fake_kill(pid, sig):  # the process would stop here until fg
            seen.append((sig, t.cooked(), signal.getsignal(signal.SIGTSTP)))

        monkeypatch.setattr(escwatch.os, "kill", fake_kill)
        w._on_tstp(signal.SIGTSTP, None)
        assert seen == [(signal.SIGTSTP, True, signal.SIG_DFL)]
        assert not t.cooked() and signal.getsignal(signal.SIGTSTP) == w._on_tstp
    finally:
        w.stop()
    assert signal.getsignal(signal.SIGTSTP) != w._on_tstp and t.cooked()


def test_settings_changed_behind_its_back_are_switched_back_to_cbreak(pipe):
    w, t = make(pipe)
    w.start()
    try:
        t.mode[3] |= t.ECHO | t.ICANON  # e.g. the shell's settings after fg
        assert wait_for(lambda: not t.cooked())
    finally:
        w.stop()


def test_a_late_esc_racing_stop_keeps_the_typeahead_and_says_esc(pipe, monkeypatch):
    """The turn ends just as Esc fires: its SIGINT lands inside stop(). The REPL still says Esc stopped it
    (not "Cancelled.") and the text typed meanwhile goes on the next prompt."""
    from shh_code import cli

    r, wfd = pipe
    w, t = make(pipe)
    lines = []
    ui = SimpleNamespace(status=SimpleNamespace(set_segment=lambda *a, **k: None),
                         warn=lines.append, info=lines.append)
    prefilled = []
    monkeypatch.setattr(cli, "set_prefill", lambda text: prefilled.append(text) or True)
    orig = w.restore

    def restore_with_late_esc():
        w.fired = True  # what _esc sets just before its SIGINT
        signal.raise_signal(signal.SIGINT)
        orig()

    class Agent:
        def run_turn(self, text):
            os.write(wfd, b"next one")
            assert wait_for(lambda: "".join(w.typeahead._chars) == "next one")
            w.restore = restore_with_late_esc
            return SimpleNamespace(status="done")

    escwatch.install(w)
    try:
        assert cli._turn(Agent(), ui, "hi") is None
    finally:
        escwatch.install(None)
    assert lines == [escwatch.NOTICE] and prefilled == ["next one"] and t.cooked()

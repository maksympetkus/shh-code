"""Esc stops the turn in progress, the same way Ctrl-C does.

While a turn runs in the interactive REPL (the model thinking or writing, tool calls, web calls, sub-agents,
compaction, speech), a watcher thread puts the terminal in cbreak mode (no echo, no line buffering; ISIG
stays on, so Ctrl-C, Ctrl-Z and Ctrl-\\ behave exactly as before) and reads stdin. A lone Esc sends SIGINT to
the main thread, so it takes the very path Ctrl-C takes: the stream is cut at the socket, sub-agents and
Bash commands are stopped, speech stops, and the record writes that hold Ctrl-C off (recorder.py, memory.py)
hold Esc off too. A second Esc while the first is being handled does nothing.

A lone Esc is told apart from the escape sequences keys send (arrows, function keys, Alt-x, bracketed-paste
markers) by time: an Esc with nothing after it for ESC_TIMEOUT (50 ms) is an Esc; one followed by more bytes
is a sequence and is ignored. Terminals send a key's whole sequence in one write, so 50 ms is plenty even
over ssh, and short enough that nobody notices it.

The watcher never runs while a prompt has the terminal. Every question during a turn (the permission
prompts, which also carry the memory and web questions) goes through permissions.Permissions, which pauses
the watcher around input(): the reader thread stops reading and the terminal settings saved at the start of
the turn are put back, so readline gets the terminal exactly as it left it. The settings are also put back
when the turn ends in any way (an exception included), at exit (atexit), and before the process stops on
Ctrl-Z; after `fg` the thread notices the changed settings and switches cbreak on again.

Other keys typed during a turn are kept (Backspace, Ctrl-U and Ctrl-W edit them; Enter and Tab become spaces;
other control keys and escape sequences are dropped) and become the start of the next prompt
(lineinput.set_prefill): the default text of the prompt_toolkit prompt (ptkinput.py), or on the readline
fallback readline's pre-input hook. Without a readline that has the hook the text is dropped and a note says
so. With a message queue attached (msgqueue.py) Enter queues the draft instead, and the draft and the queue are
drawn under the status line (live_lines, StatusLine.footer), redrawn as each key arrives (on_change).

While voice speaks a reply and nothing has been typed ahead yet, Space, + and - and the Left and Right arrows
are playback keys instead (speechkeys.py: pause, speed, repeat, skip); from the first other character on,
everything is type-ahead again. A paste is always type-ahead.

There is no watcher without a terminal on stdin, with -p, or with "ui": {"esc_interrupt": false}.
"""
from __future__ import annotations

import atexit
import codecs
import contextlib
import os
import select
import signal
import threading
import time
from collections.abc import Callable
from typing import Any, cast

ESC_TIMEOUT = 0.05  # a lone Esc: nothing else arrived this long after it
SEQ_TIMEOUT = 0.2  # an unfinished escape sequence is given up after this long (never an interrupt)
MAX_TYPEAHEAD = 4096
MAX_PASTE = 1 << 20
NOTICE = "⏹ interrupted (Esc)"
HINT = "esc to interrupt"
PASTE_START, PASTE_END = b"\x1b[200~", b"\x1b[201~"
UP_KEYS = (b"\x1b[A", b"\x1bOA")  # with a message queue: take the last queued entry back to edit
CLEAR_QUEUE = "\x18"  # Ctrl-X: clear the message queue
KILL_LINE = "\x15"  # Ctrl-U: clears the draft; on an empty draft, with a queue, removes the last queued entry
PROMPT_GRACE = 0.2  # keys arriving this soon after a question is shown are type-ahead, never its answer

ESC, TEXT, SEQ = "esc", "text", "seq"  # parser events
Event = tuple[str, Any]  # (TEXT, str), (ESC, None) or (SEQ, bytes)


class EscParser:
    """Splits the bytes read from the terminal into events: (ESC, None) for a lone Esc, (TEXT, str) for typed
    text and (SEQ, bytes) for an escape sequence. Pure: the caller passes the time and calls expire() when
    deadline() has passed, so a test can drive it with a fake clock."""

    def __init__(self, timeout: float = ESC_TIMEOUT, seq_timeout: float = SEQ_TIMEOUT) -> None:
        self.timeout = timeout
        self.seq_timeout = seq_timeout
        self.reset()

    def reset(self) -> None:
        self._state = TEXT
        self._seq = bytearray()
        self._since = 0.0
        self._need = 0  # continuation bytes still expected for an Alt-<multi-byte character>
        self._paste = bytearray()
        self._decoder = codecs.getincrementaldecoder("utf-8")("ignore")

    def deadline(self) -> float | None:
        if self._state == ESC:
            return self._since + self.timeout
        if self._state in ("csi", "ss3", "alt"):
            return self._since + self.seq_timeout
        return None

    def expire(self, now: float) -> list[Event]:
        deadline = self.deadline()
        if deadline is None or now < deadline:
            return []
        if self._state == ESC:
            self._state = TEXT
            return [(ESC, None)]
        out: list[Event] = [(SEQ, bytes(self._seq))]  # an unfinished sequence: dropped
        self._state = TEXT
        return out

    def feed(self, data: bytes, now: float) -> list[Event]:
        events: list[Event] = []
        text = bytearray()

        def flush() -> None:
            if text:
                s = self._decoder.decode(bytes(text))
                if s:
                    events.append((TEXT, s))
                text.clear()

        for b in data:
            st = self._state
            if st == "paste":
                self._paste.append(b)
                if self._paste.endswith(PASTE_END) or len(self._paste) > MAX_PASTE:
                    body = bytes(self._paste)
                    ended = body.endswith(PASTE_END)
                    text.extend(body[:-len(PASTE_END)] if ended else body)
                    flush()
                    if ended:
                        events.append((SEQ, PASTE_END))
                    self._paste.clear()
                    self._state = TEXT
                continue
            if st == TEXT:
                if b == 0x1B:
                    flush()
                    self._state, self._seq, self._since = ESC, bytearray(b"\x1b"), now
                else:
                    text.append(b)
                continue
            if st == ESC:
                if b == 0x1B:  # Esc pressed twice: the first was a lone Esc
                    events.append((ESC, None))
                    self._since = now
                elif b == ord("["):
                    self._seq.append(b)
                    self._state = "csi"
                elif b == ord("O"):
                    self._seq.append(b)
                    self._state = "ss3"
                else:  # Alt-<key>
                    self._seq.append(b)
                    self._need = 1 if 0xC0 <= b < 0xE0 else 2 if 0xE0 <= b < 0xF0 else 3 if b >= 0xF0 else 0
                    if self._need:
                        self._state = "alt"
                    else:
                        events.append((SEQ, bytes(self._seq)))
                        self._state = TEXT
                continue
            self._seq.append(b)
            if st == "alt":
                self._need -= 1
                done = self._need <= 0
            elif st == "ss3":
                done = True
            else:  # CSI: parameter and intermediate bytes, then a final byte in 0x40-0x7e
                done = 0x40 <= b <= 0x7E or len(self._seq) > 64
            if done:
                seq = bytes(self._seq)
                events.append((SEQ, seq))
                self._state = "paste" if seq == PASTE_START else TEXT
        flush()
        return events


class TypeAhead:
    """Text typed during a turn, edited the way a terminal line is (Backspace, Ctrl-U, Ctrl-W)."""

    def __init__(self, limit: int = MAX_TYPEAHEAD) -> None:
        self.limit = limit
        self._chars: list[str] = []

    def add(self, text: str, *, newlines: bool = False) -> None:
        """Typed or pasted text; `newlines` keeps a paste's line breaks (with a message queue attached)."""
        for ch in text.replace("\r\n", "\n"):
            if ch in ("\x7f", "\b"):
                if self._chars:
                    self._chars.pop()
            elif ch == "\x15":  # Ctrl-U
                self._chars.clear()
            elif ch == "\x17":  # Ctrl-W: the word before the cursor and the spaces after it
                while self._chars and self._chars[-1] == " ":
                    self._chars.pop()
                while self._chars and self._chars[-1] != " ":
                    self._chars.pop()
            elif newlines and ch in ("\r", "\n"):
                if len(self._chars) < self.limit:
                    self._chars.append("\n")
            elif ch in ("\r", "\n", "\t"):
                if self._chars and self._chars[-1] != " ":
                    self._chars.append(" ")
            elif ord(ch) < 0x20 or 0x80 <= ord(ch) < 0xA0:
                continue  # other control keys (Ctrl-D included) mean nothing here
            elif len(self._chars) < self.limit:
                self._chars.append(ch)

    @property
    def empty(self) -> bool:
        return not self._chars

    def take(self) -> str:
        text = "".join(self._chars).strip()
        self._chars.clear()
        return text

    def set(self, text: str) -> None:
        """Put `text` back as the draft (a queued entry taken back to edit)."""
        self._chars = list(text[:self.limit])

    def text(self) -> str:
        """The draft as it stands, line breaks included (what the input row shows)."""
        return "".join(self._chars)


def _speech_key(kind: str, value) -> bool:
    """The playback keys while a reply is spoken (Space, the arrows, + and -): see speechkeys.py."""
    from . import speechkeys

    if kind == TEXT:
        return speechkeys.press_text(value)
    return kind == SEQ and speechkeys.press_seq(value)


def _interrupt_main() -> None:
    """What Ctrl-C does, aimed at the main thread so a blocking read there is cut short (EINTR)."""
    signal.pthread_kill(cast(int, threading.main_thread().ident), signal.SIGINT)  # set once it has started


@contextlib.contextmanager
def _hold_sigint():
    """Keep a SIGINT (Ctrl-C, or an Esc just before) from landing half way through switching the terminal; it
    goes to the handler that was in place once the switch is done. Main thread only, like signal handlers."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    try:
        previous = signal.getsignal(signal.SIGINT)
        caught: list[int] = []
        signal.signal(signal.SIGINT, lambda signum, frame: caught.append(signum))
    except (ValueError, OSError, TypeError):
        yield
        return
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous if previous is not None else signal.SIG_DFL)
    if caught:
        if callable(previous):
            previous(signal.SIGINT, None)  # default_int_handler raises KeyboardInterrupt
        elif previous != signal.SIG_IGN:
            raise KeyboardInterrupt


_RUNNING, _PAUSED, _STOPPED = "running", "paused", "stopped"


class EscWatcher:
    """Watches the terminal on `fd` for Esc during a turn. start()/stop() bracket the turn; paused() brackets
    every prompt in between. on_esc runs on the watcher thread (default: SIGINT to the main thread)."""

    def __init__(self, fd: int, *, on_esc: Callable[[], None] | None = None, termios_mod=None,
                 timeout: float = ESC_TIMEOUT, clock: Callable[[], float] = time.monotonic,
                 poll: float = 0.25, on_key: Callable[[str, Any], bool] | None = None) -> None:
        if termios_mod is None:
            import termios as termios_mod
        self.fd = fd
        self.on_esc = on_esc or _interrupt_main
        self.on_key = on_key or _speech_key  # (TEXT, char) or (SEQ, bytes) -> True when it was taken
        self.termios = termios_mod
        self.timeout = timeout
        self.clock = clock
        self.poll = poll
        self.fired = False
        self.typeahead = TypeAhead()
        self.queue: Any = None  # a msgqueue.MessageQueue: Enter then queues the draft (cli.repl attaches it)
        self.on_change: Callable[[], None] | None = None  # after keys that change what live_lines shows
        self.grace = PROMPT_GRACE
        self._saved = None  # the terminal settings at start(), put back on pause and stop
        self._cbreak = None
        self._state = _STOPPED
        self._pauses = 0
        self._cond = threading.Condition()
        self._idle = threading.Event()
        self._thread: threading.Thread | None = None
        self._wake_r = self._wake_w = -1
        self._old_tstp: Any = None  # the SIGTSTP handler this replaced, while installed
        self._atexit = False

    # ------------------------------------------------------------- state

    @property
    def active(self) -> bool:
        """True while the turn runs and no prompt has the terminal (Esc is being watched for)."""
        return self._state == _RUNNING

    @property
    def started(self) -> bool:
        return self._state != _STOPPED

    def hint(self) -> str:
        """The status-line segment: shown while Esc is being watched for."""
        if self._state != _RUNNING:
            return ""
        return "interrupting…" if self.fired else HINT

    def live_lines(self, width: int, utf8: bool = True, color: bool = True) -> list[str]:
        """The rows under the status line while Esc is watched for, with a queue attached: each queued entry,
        then the input row with the draft (msgqueue.live_lines). Nothing while a question has the terminal (the
        watcher is paused then), so it is plain that typing goes to the question."""
        q = self.queue
        if q is None or self._state != _RUNNING:
            return []
        from .msgqueue import live_lines

        return live_lines(q.entries(), self.typeahead.text(), width, utf8=utf8, color=color)

    # ------------------------------------------------------------- terminal

    def _foreground(self) -> bool:
        try:
            return os.tcgetpgrp(self.fd) == os.getpgrp()
        except OSError:
            return False

    def _make_cbreak(self, attrs):
        t = self.termios
        new = list(attrs)
        new[3] = new[3] & ~(t.ECHO | t.ICANON)  # lflag; ISIG stays on
        cc = list(new[6])
        cc[t.VMIN], cc[t.VTIME] = 1, 0
        new[6] = cc
        return new

    def _apply(self) -> None:
        if self._cbreak is not None:
            with contextlib.suppress(OSError, self.termios.error):
                self.termios.tcsetattr(self.fd, self.termios.TCSANOW, self._cbreak)

    def restore(self) -> None:
        """Put back the settings saved at start() (TCSANOW: nothing typed is thrown away)."""
        if self._saved is not None:
            with contextlib.suppress(OSError, self.termios.error):
                self.termios.tcsetattr(self.fd, self.termios.TCSANOW, self._saved)

    def _drifted(self) -> bool:
        try:
            now = self.termios.tcgetattr(self.fd)
        except (OSError, self.termios.error):
            return False
        return bool(now[3] & (self.termios.ECHO | self.termios.ICANON))

    # ------------------------------------------------------------- lifecycle

    def start(self) -> None:
        """Switch the terminal to cbreak and start watching (main thread, when a turn begins)."""
        if self._state != _STOPPED:
            return
        with _hold_sigint():
            self.fired = False
            self._pauses = 0
            self._saved = self.termios.tcgetattr(self.fd)
            self._cbreak = self._make_cbreak(self._saved)
            if not self._atexit:
                atexit.register(self.restore)
                self._atexit = True
            self._wake_r, self._wake_w = os.pipe()
            self._install_tstp()
            self._apply()
            self._state = _RUNNING
            self._idle.clear()
            self._thread = threading.Thread(target=self._run, name="esc-watcher", daemon=True)
            self._thread.start()

    def stop(self) -> str:
        """Stop watching and put the terminal back; returns the text typed meanwhile. Safe to call twice."""
        if self._state == _STOPPED:
            return ""
        text = ""
        try:
            with _hold_sigint():
                try:
                    with self._cond:
                        self._state = _STOPPED
                        self._cond.notify_all()
                    self._wake()
                    if self._thread is not None and self._thread is not threading.current_thread():
                        self._thread.join(1.0)
                    self._thread = None
                finally:
                    self.restore()
                    self._uninstall_tstp()
                    for fd in (self._wake_r, self._wake_w):
                        if fd >= 0:
                            with contextlib.suppress(OSError):
                                os.close(fd)
                    self._wake_r = self._wake_w = -1
                    text = self.typeahead.take()  # before a SIGINT held meanwhile is raised below
        except KeyboardInterrupt as e:
            # a late Esc (or Ctrl-C) landed while stopping: the type-ahead goes along with the interrupt
            e.typeahead = text  # type: ignore[attr-defined]  # read back with getattr
            raise
        return text

    @contextlib.contextmanager
    def paused(self):
        """The terminal as readline expects it, and nothing read from it, for the length of a prompt."""
        if self._state == _STOPPED:
            yield
            return
        with _hold_sigint():
            with self._cond:
                self._pauses += 1
                first = self._pauses == 1
                if first:
                    self._state = _PAUSED
                    self._idle.clear()
                    self._cond.notify_all()
            if first:
                self._wake()
                self._idle.wait(1.0)
                self.drain()
                self.restore()
        try:
            yield
        finally:
            with _hold_sigint():
                with self._cond:
                    self._pauses -= 1
                    if self._pauses == 0 and self._state == _PAUSED:
                        self._apply()
                        self._state = _RUNNING
                        self._cond.notify_all()

    def ask(self, prompt: str, out=None, *, limit: int = 80, esc: str = "n") -> str:
        """A short answer (y/n/a) read key by key instead of through readline, so that Esc can mean "no":
        a lone Esc returns `esc` ("n") at once; at most `limit` characters are taken. Enter returns what was
        typed, Backspace and Ctrl-U edit it, Ctrl-D on an empty answer raises EOFError, and Ctrl-C raises
        KeyboardInterrupt as it does at any prompt (the terminal keeps ISIG). Arrow keys and other sequences
        are ignored."""
        import sys

        out = out or sys.stdout
        with self.paused():
            try:
                attrs = self.termios.tcgetattr(self.fd)
            except (OSError, self.termios.error):
                attrs = None
            if attrs is not None:
                with contextlib.suppress(OSError, self.termios.error):
                    self.termios.tcsetattr(self.fd, self.termios.TCSANOW, self._make_cbreak(attrs))
            try:
                out.write(prompt)
                out.flush()
                self.drain()  # anything that arrived while the question was being drawn
                return self._read_answer(out, self.clock() + self.grace, limit=limit, esc=esc)
            finally:
                if attrs is not None:
                    with contextlib.suppress(OSError, self.termios.error):
                        self.termios.tcsetattr(self.fd, self.termios.TCSANOW, attrs)

    def drain(self) -> None:
        """Take every key already waiting on the terminal off it, so that a question about to be asked reads
        only keys pressed after it was shown. During a turn they stay in the draft (an Enter among them is a
        space and queues nothing; an Esc is dropped, it neither stops the turn nor answers), so they end up on
        the next prompt, unsent; outside a turn they are thrown away."""
        parser = EscParser(self.timeout)
        keep = self._state != _STOPPED
        while True:
            try:
                if not select.select([self.fd], [], [], 0)[0]:
                    break
                data = os.read(self.fd, 4096)
            except (OSError, ValueError):
                break
            if not data:
                break
            if keep:
                self._typed_ahead(parser.feed(data, self.clock()))
        if keep:
            self._typed_ahead(parser.expire(float("inf")))

    def _typed_ahead(self, events: list[Event]) -> None:
        for i, (kind, value) in enumerate(events):
            if kind == TEXT:
                pasted = i + 1 < len(events) and events[i + 1] == (SEQ, PASTE_END)
                self._text(value, pasted, keys=False)

    def _read_answer(self, out, fresh_after: float = 0.0, *, limit: int = 80, esc: str = "n") -> str:
        """The answer, from keys pressed from `fresh_after` on; earlier ones go to the type-ahead."""
        parser = EscParser(self.timeout)
        typed: list[str] = []

        def done(answer: str) -> str:
            out.write("\n")
            out.flush()
            return answer

        while True:
            deadline = parser.deadline()
            wait = None if deadline is None else max(0.0, deadline - self.clock())
            ready = select.select([self.fd], [], [], wait)[0]
            events = []
            if ready:
                data = os.read(self.fd, 4096)
                if not data:
                    raise EOFError
                events += parser.feed(data, self.clock())
            events += parser.expire(self.clock())
            if self.clock() < fresh_after:  # too soon after the question appeared to be an answer to it
                if self._state != _STOPPED:
                    self._typed_ahead(events)
                continue
            for kind, value in events:
                if kind == ESC:
                    return done(esc)
                if kind != TEXT:
                    continue
                for ch in value:
                    if ch in ("\r", "\n"):
                        return done("".join(typed))
                    if ch == "\x04" and not typed:
                        out.write("\n")
                        raise EOFError
                    if ch in ("\x7f", "\b"):
                        if typed:
                            typed.pop()
                            out.write("\b \b")
                    elif ch == "\x15":
                        out.write("\b \b" * len(typed))
                        typed.clear()
                    elif ord(ch) >= 0x20 and len(typed) < limit:
                        typed.append(ch)
                        out.write(ch)
                out.flush()

    def _wake(self) -> None:
        if self._wake_w >= 0:
            with contextlib.suppress(OSError):
                os.write(self._wake_w, b"x")

    # ------------------------------------------------------------- Ctrl-Z

    def _install_tstp(self) -> None:
        if threading.current_thread() is not threading.main_thread() or not hasattr(signal, "SIGTSTP"):
            return
        with contextlib.suppress(ValueError, OSError, TypeError):
            self._old_tstp = signal.signal(signal.SIGTSTP, self._on_tstp)

    def _uninstall_tstp(self) -> None:
        if self._old_tstp is None or threading.current_thread() is not threading.main_thread():
            return
        with contextlib.suppress(ValueError, OSError, TypeError):
            signal.signal(signal.SIGTSTP, self._old_tstp)
        self._old_tstp = None

    def _on_tstp(self, signum, frame) -> None:
        """Ctrl-Z: the shell gets the terminal back as it was, then the process stops as it always did."""
        self.restore()
        signal.signal(signal.SIGTSTP, signal.SIG_DFL)
        try:
            os.kill(os.getpid(), signal.SIGTSTP)  # stops here until fg
        finally:
            signal.signal(signal.SIGTSTP, self._on_tstp)
            if self._state == _RUNNING and self._foreground():
                self._apply()

    # ------------------------------------------------------------- the thread

    def _run(self) -> None:
        with contextlib.suppress(AttributeError, ValueError, OSError):  # signals stay with the main thread
            signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTSTP, signal.SIGQUIT})
        parser = EscParser(self.timeout)
        while True:
            with self._cond:
                while self._state == _PAUSED:
                    parser.reset()
                    self._idle.set()
                    self._cond.wait()
                if self._state == _STOPPED:
                    self._idle.set()
                    return
            deadline = parser.deadline()
            wait = self.poll if deadline is None else max(0.0, deadline - self.clock())
            try:
                ready = select.select([self.fd, self._wake_r], [], [], wait)[0]
            except (OSError, ValueError):
                ready = []
                time.sleep(0.05)
            if self._wake_r in ready:
                with contextlib.suppress(OSError):
                    os.read(self._wake_r, 64)
            events: list[Event] = []
            with self._cond:
                if self._state != _RUNNING:
                    continue
                foreground = self._foreground()
                if self.fd in ready and foreground:  # a background read would stop the process (SIGTTIN)
                    try:
                        data = os.read(self.fd, 4096)
                    except OSError:
                        data = b""
                    if not data:  # end of input: nothing more to watch
                        self._state = _PAUSED
                        self._idle.set()
                        continue
                    events += parser.feed(data, self.clock())
                elif self.fd in ready:
                    time.sleep(0.05)
                events += parser.expire(self.clock())
                if foreground and self._drifted():  # back from Ctrl-Z / fg with the shell's settings
                    self._apply()
            self._dispatch(events)

    def _dispatch(self, events: list[Event]) -> None:
        """Act on parsed key events: Esc interrupts, playback keys go to speech, the rest is type-ahead."""
        for i, (kind, value) in enumerate(events):
            if kind == ESC:
                self._esc()
            elif kind == TEXT:
                pasted = i + 1 < len(events) and events[i + 1] == (SEQ, PASTE_END)
                self._text(value, pasted)
            elif kind == SEQ and value in UP_KEYS and self.queue is not None:
                if self.typeahead.empty:
                    last = self.queue.pop_last()
                    if last is not None:
                        self.typeahead.set(last)
            elif kind == SEQ and self.typeahead.empty:
                self._key_seq(value)
        if events and self.queue is not None and self.on_change is not None:
            try:
                self.on_change()  # the queued rows and the input row show the change at once
            except Exception:  # noqa: BLE001 - a redraw must never stop the watcher
                pass

    def _text(self, text: str, pasted: bool = False, *, keys: bool = True) -> None:
        """Typed text: a playback key (speechkeys.py) while nothing has been typed ahead, else type-ahead.
        With a queue, Enter queues the draft, unless more keys follow it in the same read (a paste from a
        terminal without bracketed paste: the line breaks stay in the draft), and Ctrl-X clears the queue.
        `keys`: False for keys drained around a question (see drain): no playback keys, and an Enter among
        them queues nothing, so a "y" + Enter meant for a question is left in the draft, never sent."""
        q = self.queue
        if pasted:
            self.typeahead.add(text, newlines=q is not None)
            return
        for i, ch in enumerate(text):
            if q is not None and keys and ch in ("\r", "\n"):
                if text[i + 1:].strip("\r\n"):
                    self.typeahead.add("\n", newlines=True)
                elif not self.typeahead.empty:
                    q.add(self.typeahead.take())
                continue
            if q is not None and ch == CLEAR_QUEUE:
                q.clear()
                continue
            if q is not None and ch == KILL_LINE and self.typeahead.empty:
                q.pop_last()
                continue
            if keys and self.typeahead.empty and self._key_text(ch):
                continue
            self.typeahead.add(ch)

    def _key_text(self, ch: str) -> bool:
        try:
            return bool(self.on_key(TEXT, ch))
        except Exception:  # noqa: BLE001 - a key handler must never stop the watcher
            return False

    def _key_seq(self, seq: bytes) -> bool:
        try:
            return bool(self.on_key(SEQ, seq))
        except Exception:  # noqa: BLE001
            return False

    def _esc(self) -> None:
        with self._cond:
            if self.fired or self._state != _RUNNING:
                return
            self.fired = True
        self.on_esc()


# ----------------------------------------------------------------- the one watcher of this process

_current: EscWatcher | None = None


def install(watcher: EscWatcher | None) -> None:
    global _current
    _current = watcher


def current() -> EscWatcher | None:
    return _current


def paused():
    """Wrap every prompt shown during a turn in this; it does nothing when no watcher runs."""
    return _current.paused() if _current is not None else contextlib.nullcontext()


class Turn:
    """What happened to Esc during one turn (see during_turn)."""

    def __init__(self) -> None:
        self.fired = False
        self.typeahead = ""


def cancel_notice(detail: str) -> str:
    """The one line saying a stop happened and what became of the work: "⏹ interrupted (Esc); <detail>" when
    the installed watcher saw Esc, else "Cancelled; <detail>" (Ctrl-C)."""
    w = _current
    return f"{NOTICE if w is not None and w.fired else 'Cancelled'}; {detail}"


@contextlib.contextmanager
def during_turn(state: Turn | None = None, status=None):
    """Watch for Esc while the body runs; afterwards `state` says whether Esc stopped it and holds the text
    typed meanwhile. Does nothing without an installed watcher."""
    state = state if state is not None else Turn()
    w = _current
    if w is None:
        yield state
        return
    try:
        if status is not None and hasattr(status, "set_segment"):
            status.set_segment("esc", w.hint)
            if w.queue is not None and hasattr(status, "footer"):  # the queue and the input row, under the line
                status.footer = w.live_lines
                w.on_change = getattr(status, "refresh", None)
        w.start()
        yield state
    finally:
        state.fired = w.fired
        try:
            state.typeahead = w.stop()
        except KeyboardInterrupt as e:  # an Esc racing the end of the turn: keep what was typed
            state.typeahead = getattr(e, "typeahead", "")
            raise
        finally:
            state.fired = w.fired
            if status is not None and hasattr(status, "set_segment"):
                status.set_segment("esc", None)
                if getattr(status, "footer", None) == w.live_lines:
                    status.footer = None
            w.on_change = None


def make_watcher(stdin=None) -> EscWatcher | None:
    """A watcher for this terminal, or None when stdin is not one (or termios is missing)."""
    import sys

    stdin = stdin or sys.stdin
    try:
        import termios

        fd = stdin.fileno()
        if not os.isatty(fd):
            return None
        termios.tcgetattr(fd)
    except (ImportError, AttributeError, ValueError, OSError):
        return None
    except Exception:  # noqa: BLE001 - termios.error
        return None
    return EscWatcher(fd)

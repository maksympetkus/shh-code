"""One-line animated status on stderr ("⠋ Waiting for response… 3s"), like a spinner.

Phases come from the backends and the agent loop as (phase, detail, count) calls; this module
decides what, if anything, the terminal sees. The line is drawn only when stderr is a terminal.
Without one it stays silent, or with verbose=True prints one plain line per phase change.

A small daemon thread redraws the line ten times a second. Every write to the terminal, the
thread's and the UI's alike, happens under one lock, and the UI clears the status line before it
prints anything, so streamed text, prompts and tool output never mix with the spinner. Drawing
uses only "\\r", erase-line and cursor show/hide; the label is cut to the terminal width so it
never wraps (a wrapped line could not be erased with "\\r").

Each frame is one write: "\\r", the new text, then erase-to-end-of-line, so the old frame is overwritten in
place rather than cleared first (no flicker), and a frame identical to the one on screen is not written again.

With animations on (the CLI's default on a terminal, never with -p; settings "ui": {"animations": false} or
--no-animations turn it off) the model's phases and web calls are drawn by activity.py: a lock and a strip of
shimmering ciphertext when the work is sealed to a verified enclave, a neutral travelling dot when it goes out
from this machine. The `activity` callable (set by the main agent) decides that from the live state.

Elapsed time: a phase's counter starts when the phase does, except that the model's phases of one reply
(sending, waiting, thinking, writing, verifying) count from the start of the reply (set_anchor), so the
number keeps going up while the reply is under way. In Markdown mode the line also shows while the reply is
being written, between the blocks the renderer prints (show_writing).

Without a UTF-8 terminal the spinner and every label fall back to ASCII.

While sub-agents run (phase AGENTS with a `rows` source set by subagent.StatusBoard) the line becomes a block
of one row per sub-agent. Each row gets the same treatment as the main line, but what it may claim comes from
that sub-agent's own backend (Row.backend), never the parent's: a sub-agent on another model has its own
attested session, and only a fully verified one earns the lock and "sealed to ..."; anything less gets
the plain spinner (a local web call keeps its travelling dot, which claims nothing). The block is still
drawn in one write per frame: back to its first row with cursor-up, every row overwritten in place and erased
to its end, and erase-down after the last row when the block got shorter. Every row is cut to the width so
none wraps, and hide() takes the whole block off.

A `footer` source (set by escwatch.during_turn while a turn runs with a message queue) adds rows under the line
or the block: the queued messages and the input row (msgqueue.live_lines). They are part of the same frame, drawn
and erased with it in one write, so streamed output above never tears them and a question (paused) or streamed
text (suppressed) takes them off with the rest. refresh() redraws at once when a key changes them, instead of
waiting for the next tick. Together the rows never take more than the terminal's height less two; the footer
gives up its upper rows first, the input row last.

The cursor is hidden while a frame is written, so it never flickers across the rows. Without a footer it stays
hidden while the line shows and comes back when the line goes (hide). With one, the frame's last row is the input
row and the same write ends by showing the cursor there, after the draft, so it sits where the typing goes, as it
does at the idle prompt. That row is never wider than the terminal less one column, so the cursor never waits in
the last column to wrap, and every frame and hide() start from it with "\\r" and cursor-up, exactly as before.
"""
from __future__ import annotations

import atexit
import collections
import contextlib
import os
import shutil
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import TextIO

from .activity import LOCK, LOCK_ASCII, WEB, Activity, activity_for, cells, cut, dim, fold_ascii, render, web_label
from .backends.base import AGENTS, ATTEST, IDLE, MODELS, REATTEST, SEND, THINK, TOOL, VERIFY, WAIT, WRITE
from .timing import fmt_elapsed
from .usage import approx_tokens

# A segment appended to the label while the line shows ("context 12.3K of 128K (10%)"): a callable returning
# its text, or (text, colour name or None), or a list of variants, widest first, each a list of such
# (text, colour) parts; "" or [] hides it. See StatusLine.set_segment.
Part = tuple[str, str | None]
Segment = Callable[[], str | Part | list[list[Part]]]

COMPACT = "compact"  # summarising older history (compaction.py)
# voice (voice/session.py, voice_cli.py): recording draws its own line, "● recording 3.2s ▮▮▮▯▯▯▯▯"
RECORD, TRANSCRIBE, DOWNLOAD, VOICE_LOAD = "record", "transcribe", "download", "voice-load"
METER_CELLS = 8

FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
ASCII_FRAMES = "|/-\\"
STILL, STILL_ASCII = "•", "*"  # the spinner's place with animations off
ERASE_END = "\033[K"
ERASE_DOWN = "\033[J"  # erase from the cursor to the end of the screen (the rows of a block that got shorter)
MODEL_PHASES = frozenset({SEND, WAIT, THINK, WRITE, VERIFY})
CLEAR = "\r\033[K"
HIDE_CURSOR, SHOW_CURSOR = "\033[?25l", "\033[?25h"
DIM, RESET = "\033[2m", "\033[0m"
COLOURS = {"yellow": "\033[33m", "red": "\033[31m"}
SEP = " · "
TICK = 0.1

LABELS = {
    MODELS: "Fetching the model list",
    ATTEST: "Attesting enclave",
    REATTEST: "Re-attesting enclave",
    SEND: "Sending encrypted request",
    WAIT: "Waiting for response",
    THINK: "Thinking",
    WRITE: "Writing",
    TOOL: "Running",
    VERIFY: "Verifying response",
    COMPACT: "Compacting",
    RECORD: "Recording",
    TRANSCRIBE: "Transcribing",
    DOWNLOAD: "Downloading",
    VOICE_LOAD: "Loading the voice models",
}
HIDDEN = {IDLE, WRITE}


@dataclass(frozen=True)
class Row:
    """One running sub-agent in the status block (built by subagent.StatusBoard)."""
    label: str  # "explore#1"
    phase: str
    text: str  # the plain phrase, "Running Grep", todo included
    detail: str = ""
    count: int | None = None
    started: float = 0.0  # when this row's phase began (the status line's clock)
    backend: object = None  # this sub-agent's own backend: the only source of a sealed claim for its row
    todo: str = ""
    model: str = ""  # "deepseek-v4-1-flash" (maybe "· low" after it): shown next to the label while there is room
  # the reply text itself shows progress while writing (raw mode; see show_writing)


def label(phase: str, detail: str = "", count: int | None = None) -> str:
    base = LABELS.get(phase, phase)
    if phase == WEB:
        return web_label(detail) + "…"
    if phase == TOOL:
        return f"{base} {detail or 'tool'}…"
    if phase == AGENTS:
        return detail or "Sub-agents running…"
    if phase == THINK and count is not None:
        return f"{base}… {_size(count)}"
    return f"{base}{f' · {detail}' if detail else ''}…"


def meter(rms: float) -> str:
    """A small input level meter: -60 dBFS (empty) to 0 dBFS (full)."""
    import math

    level = 0.0 if rms <= 0 else min(1.0, max(0.0, (20 * math.log10(rms) + 60) / 60))
    filled = round(level * METER_CELLS)
    return "▮" * filled + "▯" * (METER_CELLS - filled)


def _size(chars: int) -> str:
    return approx_tokens(chars)


def _utf8(stream) -> bool:
    """Whether the stream takes UTF-8 (a stream without an encoding, like StringIO, is taken to). A C or POSIX
    locale (LANG=C) says no even though Python itself then writes UTF-8 (PEP 538 and 540), unless
    PYTHONIOENCODING chose the encoding."""
    enc = getattr(stream, "encoding", None)
    if not enc:
        return True
    if enc.lower().replace("-", "").replace("_", "") not in ("utf8", "utf8sig"):
        return False
    return bool(os.environ.get("PYTHONIOENCODING")) or not c_locale()


def c_locale(env=None) -> bool:
    """Whether the user's locale is plain C or POSIX: the first of LC_ALL, LC_CTYPE and LANG that is set (not
    LC_CTYPE=C.UTF-8 when Python put it there itself to coerce a C locale). Nothing set at all is taken as a
    UTF-8 terminal, as almost every terminal is."""
    env = os.environ if env is None else env
    for var in ("LC_ALL", "LC_CTYPE", "LANG"):
        value = env.get(var)
        if var == "LC_CTYPE" and value == "C.UTF-8" and sys.flags.utf8_mode and env.get("LANG", "C") in ("C", "POSIX"):
            continue  # Python's own coercion of LANG=C (or of no locale at all)
        if value:
            return value in ("C", "POSIX")
    return False


def _isatty(stream) -> bool:
    try:
        return bool(stream.isatty())
    except (AttributeError, ValueError):
        return False


class StatusLine:
    def __init__(self, stream: TextIO, *, enabled: bool | None = None, color: bool = True,
                 verbose: bool = False, clock: Callable[[], float] = time.monotonic,
                 animate: bool = True, animations: bool | None = None, utf8: bool | None = None) -> None:
        self.stream = stream
        self.enabled = _isatty(stream) if enabled is None else enabled
        self.color = color
        self.verbose = verbose and not self.enabled  # the plain per-phase lines replace the spinner
        self.lock = threading.RLock()
        self.history: collections.deque[tuple[str, str]] = collections.deque(maxlen=500)
        self._clock = clock
        self._animate = animate
        self._phase, self._detail = IDLE, ""
        self._count: int | None = None
        self._started = clock()
        self._suppressed = False
        self._paused = 0  # > 0 while a permission prompt owns the terminal
        self._visible = False
        self._frame = 0
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.segments: dict[str, Segment] = {}
        self.meter: Callable[[], float] | None = None  # the input level while recording (voice)
        # the secure-activity animation (activity.py): True only where the CLI turns it on; False (the setting or
        # --no-animations) also freezes the spinner; None (the default here) keeps the plain spinner
        self.animations = animations
        self.utf8 = _utf8(stream) if utf8 is None else utf8
        # (phase, detail, count) -> Activity or None; set by the main agent, read on every frame
        self.activity: Callable[[str, str, int | None], Activity | None] | None = None
        self.show_writing = False  # Markdown mode: show the line while the reply is written (between blocks)
        self._anchor: float | None = None  # start of the current reply (set_anchor)
        self._last = ""  # the frame on screen, so an identical one is not written again
        self._height = 0  # rows on screen (more than one while the sub-agent block shows)
        self._cursor = False  # the frame on screen ended by showing the cursor on its input row (footer)
        # the running sub-agents (subagent.StatusBoard): read without a lock on every frame, so it must
        # return a ready-made snapshot
        self.rows: Callable[[], Sequence[Row]] | None = None
        # rows drawn under the line or block, (width, utf8, color) -> lines that fit the width: the message queue
        # and the input row while a turn runs (escwatch.during_turn); called under the lock on every frame
        self.footer: Callable[[int, bool, bool], list[str]] | None = None
        if self.enabled:
            atexit.register(self.close)

    # ---------------------------------------------------------------- state

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def visible(self) -> bool:
        return self._visible

    def hides(self, phase: str) -> bool:
        """Whether `phase` keeps the line off (idle; writing, unless show_writing)."""
        return phase == IDLE or (phase == WRITE and not self.show_writing)

    def wants_line(self) -> bool:
        """True if this phase would draw a spinner now (used by the UI to finish a partial line)."""
        return self.enabled and not self.hides(self._phase)

    def set_anchor(self, start: float | None) -> None:
        """The model's phases count from `start` (a reply's start) until set_anchor(None)."""
        with self.lock:
            self._anchor = start

    def set(self, phase: str, detail: str = "", count: int | None = None) -> None:
        with self.lock:
            changed = (phase, detail) != (self._phase, self._detail)
            if phase != self._phase:
                self._started = self._clock()
            self._phase, self._detail, self._count = phase, detail, count
            self._suppressed = False
            if changed:
                self.history.append((phase, detail))
                if self.verbose and phase != IDLE:
                    self.stream.write(f"[status] {label(phase, detail)}\n")
                    self.stream.flush()
            if not self.enabled:
                return
            if self.hides(phase):
                self.hide()
            else:
                if changed or not self._visible:  # count-only updates wait for the next tick
                    self._draw()
                self._ensure_thread()

    def set_segment(self, name: str, fn: Segment | None, *, first: bool = False) -> None:
        """Add, replace or (fn=None) remove an extra part shown after the label, e.g. usage or the current todo.

        Segments are shown in order (first=True puts this one at the front). When the terminal is too
        narrow, a segment with variants shows the widest one that fits, and segments that do not fit at all
        are dropped from the end."""
        with self.lock:
            self.segments.pop(name, None)
            if fn is not None:
                self.segments = {name: fn, **self.segments} if first else {**self.segments, name: fn}

    def _segment_texts(self) -> list[list[list[tuple[str, str | None]]]]:
        """Each showing segment as its variants, widest first; a variant is a list of (text, colour) parts."""
        out = []
        for fn in list(self.segments.values()):
            try:
                seg = fn()
                if isinstance(seg, list):
                    variants = [[(t, c) for t, c in v if t] for v in seg]
                else:
                    text, colour = (seg, None) if isinstance(seg, str) else seg
                    variants = [[(text, colour)]] if text else []
            except Exception:  # noqa: BLE001 - an extra must never break the spinner
                continue
            variants = [v for v in variants if v]
            if variants:
                out.append(variants)
        return out

    def hide(self) -> None:
        """Erase the line if it is showing. It comes back on the next tick unless suppressed."""
        with self.lock:
            if self._visible:
                self.stream.write((CLEAR if self._height <= 1 else self._to_top() + ERASE_DOWN) + SHOW_CURSOR)
                self.stream.flush()
                self._visible = False
                self._height = 0
                self._last = ""
                self._cursor = False

    def refresh(self) -> None:
        """Redraw now if the line is on screen (a key changed the footer); never draws one that is not. Called
        from the Esc watcher's thread: when the lock is busy (output is being written, or a question is being
        set up and waits for that thread) it gives up rather than wait, and the next tick draws the change."""
        if not self.enabled or not self.lock.acquire(blocking=False):
            return
        try:
            if self._visible and self._phase != RECORD:
                with contextlib.suppress(OSError, ValueError):
                    self._draw()
        finally:
            self.lock.release()

    def erase_row_above(self) -> None:
        """After an input that ended with Enter while the line was showing (voice recording): the terminal's echo
        moved the cursor down a row, so the line's last drawing is now on the row above. Erase it and go back
        there, so nothing like "recording 0.0s" is left on screen. Call it once the line is hidden."""
        with self.lock:
            if self.enabled and not self._visible:
                self.stream.write("\033[1A" + CLEAR)
                self.stream.flush()

    def suppress(self) -> None:
        """Erase the line and keep it off until the next phase report (used while text streams)."""
        with self.lock:
            self.hide()
            self._suppressed = True

    @contextlib.contextmanager
    def paused(self):
        """Keep the line erased, whatever phases are reported meanwhile (a prompt is waiting for input)."""
        with self.lock:
            self._paused += 1
            self.hide()
        try:
            yield
        finally:
            with self.lock:
                self._paused -= 1

    def close(self) -> None:
        self._stop.set()
        with self.lock:
            self._phase = IDLE
            self.hide()

    # ---------------------------------------------------------------- drawing

    def _draw(self) -> None:
        if self.hides(self._phase) or self._suppressed or self._paused:
            return
        width = shutil.get_terminal_size((80, 24)).columns - 1
        if self._phase == RECORD:
            self._draw_recording(width)
            return
        foot = self._footer(width)
        if self._phase == AGENTS and self.rows is not None:
            rows = self._rows()
            if rows:
                self._write(self._block(rows, width, len(foot)) + foot, cursor=bool(foot))
                return
        now = self._clock()
        start = self._anchor if self._anchor is not None and self._phase in MODEL_PHASES else self._started
        secs = fmt_elapsed(now - start)
        act = self._activity()
        if act is not None:
            text, used = render(act, self._frame, width, elapsed=secs, utf8=self.utf8, color=self.color)
        else:
            text = f"{self._glyph()} {label(self._phase, self._detail, self._count)} {secs}"
            if not self.utf8:
                text = fold_ascii(text)
            text = cut(text, width, "…" if self.utf8 else ".")
            used = cells(text)
            if self.color:
                text = dim() + text + RESET
        self._write([self._with_segments(text, used, width)] + foot, cursor=bool(foot))

    def _footer(self, width: int) -> list[str]:
        """The footer's rows, the last ones kept when the terminal is too short for all of them."""
        if self.footer is None:
            return []
        try:
            lines = list(self.footer(width, self.utf8, self.color))
        except Exception:  # noqa: BLE001 - a display extra must never break the status line
            return []
        room = max(1, shutil.get_terminal_size((80, 24)).lines - 3)  # the status line and a row to spare
        return lines[-room:]

    def _with_segments(self, text: str, used: int, width: int) -> str:
        """`text` (`used` cells wide) followed by as many segments as fit in `width`."""
        sep = SEP if self.utf8 else " - "
        extras = []
        for variants in self._segment_texts():
            for parts in variants:
                if not self.utf8:
                    parts = [(fold_ascii(t), c) for t, c in parts]
                need = sum(cells(sep) + cells(t) for t, _ in parts)
                if used + need <= width:
                    break
            else:
                break  # later segments go first when the line is narrow
            extras.extend(parts)
            used += need
        if self.color:
            text += "".join(f"{dim()}{sep}{RESET}{COLOURS[c]}{seg}{RESET}" if c in COLOURS
                            else f"{dim()}{sep}{seg}{RESET}" for seg, c in extras)
        else:
            text += "".join(sep + seg for seg, _ in extras)
        return text

    def _to_top(self) -> str:
        """Back to the start of the first row on screen."""
        up = self._height - 1 if self._visible else 0
        return "\r" + (f"\033[{up}A" if up > 0 else "")

    def _write(self, lines: list[str], cursor: bool = False) -> None:
        """Put `lines` on screen in one write, over whatever is there: each row overwritten in place and erased to
        its end, then the rows of a taller block erased below. Unchanged frames are not written again. The cursor
        is off while the frame is written; with `cursor` (the last row is the input row) the same write ends by
        showing it again, at the end of that row, where the typing goes."""
        frame = "\n".join(lines)
        if self._visible and frame == self._last and cursor == self._cursor:
            return
        shrunk = self._visible and self._height > len(lines)
        self.stream.write(self._hide_cursor() + self._to_top()
                          + (ERASE_END + "\n").join(lines) + (ERASE_DOWN if shrunk else ERASE_END)
                          + (SHOW_CURSOR if cursor else ""))
        self.stream.flush()
        self._visible = True
        self._height = len(lines)
        self._last = frame
        self._cursor = cursor

    def _hide_cursor(self) -> str:
        """The cursor off for the frame about to be written, unless it is off already."""
        return HIDE_CURSOR if not self._visible or self._cursor else ""

    def _rows(self) -> Sequence[Row]:
        try:
            return self.rows() if self.rows is not None else ()
        except Exception:  # noqa: BLE001 - a display extra must never break the status line
            return ()

    def _block(self, rows: Sequence[Row], width: int, below: int = 0) -> list[str]:
        """One line per sub-agent, the segments after the first; never taller than the terminal allows with
        `below` footer rows under it."""
        room = max(1, shutil.get_terminal_size((80, 24)).lines - 2 - below)
        shown = list(rows) if len(rows) <= room else list(rows)[:max(room - 1, 1)]
        now = self._clock()
        lines, first_used = [], 0
        for i, r in enumerate(shown):
            text, used = self._row(r, i, width, now)
            if i == 0:
                first_used = used
            lines.append(text)
        if len(shown) < len(rows):
            more = cut(f"  … and {len(rows) - len(shown)} more", width, "…")
            more = more if self.utf8 else fold_ascii(more)
            lines.append(dim() + more + RESET if self.color else more)
        lines[0] = self._with_segments(lines[0], first_used, width)
        return lines

    def _row(self, r: Row, i: int, width: int, now: float) -> tuple[str, int]:
        """(a sub-agent's row, its width in cells): the secure-activity animation when its own backend can claim
        it, else the plain spinner and phrase, exactly as the main line does."""
        secs = fmt_elapsed(now - r.started)
        act = self._row_activity(r)
        if act is not None:
            text = act.text + (f" · {r.todo}" if r.todo else "")
            # the model gets what the glyph, label, verb and timer leave; the strip and the text after them
            # come after it (render drops or cuts those itself)
            essential = f"{LOCK if self.utf8 else LOCK_ASCII} [{r.label}] {act.verb} {secs}"
            tag = self._tag(r, width - cells(essential if self.utf8 else fold_ascii(essential)))
            # rows start their shimmer at different frames, so parallel strips do not move in lockstep
            return render(replace(act, verb=f"{tag} {act.verb}", text=text), self._frame + 5 * i, width,
                          elapsed=secs, utf8=self.utf8, color=self.color)
        bare = f"{self._glyph(i)} [{r.label}] {r.text} {secs}"
        tag = self._tag(r, width - cells(bare if self.utf8 else fold_ascii(bare)))
        text = f"{self._glyph(i)} {tag} {r.text} {secs}"
        if not self.utf8:
            text = fold_ascii(text)
        text = cut(text, width, "…" if self.utf8 else ".")
        used = cells(text)
        return (dim() + text + RESET if self.color else text), used

    def _tag(self, r: Row, room: int) -> str:
        """'[explore#1 · deepseek-v4-1-flash]': the row's label with its model in at most `room` more cells, the
        model cut short when that is too little, or left out when not even a few of its characters would fit,
        so a narrow terminal loses the model before anything else on the row."""
        if not r.model:
            return f"[{r.label}]"
        sep, more = (" · ", "…") if self.utf8 else (" - ", ".")
        model = r.model if self.utf8 else fold_ascii(r.model)
        room -= cells(sep)
        if room < min(cells(model), 4):
            return f"[{r.label}]"
        return f"[{r.label}{sep}{cut(model, room, more)}]"

    def _row_activity(self, r: Row) -> Activity | None:
        # the same gate as the main line (animations on, the main agent asked for the animation), then the claim
        # from the row's own backend: a row shows the lock only when that sub-agent's own session is attested
        if self.animations is not True or self.activity is None:
            return None
        try:
            act = activity_for(r.backend, r.phase, r.detail, r.count)
        except Exception:  # noqa: BLE001
            return None
        return act

    def _glyph(self, offset: int = 0) -> str:
        if self.animations is False:
            return STILL if self.utf8 else STILL_ASCII  # animations off: nothing on the line moves
        frames = FRAMES if self.utf8 else ASCII_FRAMES
        return frames[(self._frame + offset) % len(frames)]

    def _activity(self) -> Activity | None:
        if self.animations is not True or self.activity is None:
            return None
        try:
            return self.activity(self._phase, self._detail, self._count)
        except Exception:  # noqa: BLE001 - a display extra must never break the status line
            return None

    def _draw_recording(self, width: int) -> None:
        try:
            level = self.meter() if self.meter is not None else 0.0
        except Exception:  # noqa: BLE001
            level = 0.0
        text = f"recording {self._clock() - self._started:.1f}s {meter(level)}  Enter stops, Ctrl-C cancels"
        text = text[:max(width - 3, 1)]
        dot = "\033[31m●\033[0m" if self.color else "●"
        clear = self._to_top() + (ERASE_DOWN if self._height > 1 else ERASE_END)
        self.stream.write(self._hide_cursor() + clear + dot + " " + text)
        self.stream.flush()
        self._visible = True
        self._height = 1
        self._last = ""
        self._cursor = False

    def _ensure_thread(self) -> None:
        if self._thread is None and self._animate:
            self._thread = threading.Thread(target=self._run, name="status-line", daemon=True)
            self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(TICK):
            with self.lock:
                if self.hides(self._phase) or self._suppressed or self._paused:
                    continue
                self._frame += 1
                try:
                    self._draw()
                except (OSError, ValueError):  # terminal gone or stream closed
                    return

"""The startup logo: a block of hex rain in which the word SHH is hidden as a dot-matrix of hex cells.

The grid is made of single hex cells, one digit on every other column (`7 f 3 a c 1`). There are no letters
to find: the word is a pattern of cells (MASK, a 5-row block font, one font pixel per cell, centred in the
7x31-cell grid) that show ordinary random hex like every other cell.

On an interactive start the logo is animated while the startup attestation runs. Hex rain falls over the whole
grid, and each attestation step lights some more pattern cells in a muted green (LIT), picked in random order
across all three letters (see `lit` and on_status), so the word assembles visibly but quietly. A lit cell keeps
changing its digit like the rain around it, it just stays green. A passing attestation snaps to the still logo:
every pattern cell a medium green (WORD_STYLE, a shade brighter than LIT), bold in the default style and plain
in the others, ringed by a halo of quiet dots in some styles (HALO_STYLE, below), the rest sparse and a dim grey
(GREY, FILL), so the word shows by contrast rather than by brightness, then the subtitle and the wordmark. A
light terminal background (COLORFGBG, as ui.py reads it) gets a darker green and a faint light
grey; anything else gets the dark-background choice. A failing attestation turns the lit cells red and scatters
them over the grid, so the word dissolves, and the usual error follows. Without colour (NO_COLOR, TERM=dumb) the
hint is case and density: the pattern cells are uppercase hex letters (always A-F, as a digit has no case to
show), ringed by the same halo characters, the rest lowercase and sparser still (PLAIN_FILL).

The subtitle ("\U0001f512 Sovereign Human Headspace", SUBTITLE) sits on its own row under the grid, centred
under the word by display width (the lock is two columns wide). Its characters drop in: each attestation step
releases a share of them, in random order, and each released character falls from the top row down its own
column, over the rain and through the word, drawn like the word's lit cells (lit_style: bold muted green in the
default style), until it lands on the subtitle row and stays there while the rain keeps falling around it.
Characters released by the same step leave FALL_GAP apart, so they land one by one; a fall takes FALL_TIME. The
rest of the subtitle row is background like the rows above: the rain falls through it during the animation, and
the still logo gives it the same sparse grey hex (FILL), leaving SUB_GAP columns clear on each side of the
phrase, with the phrase itself whole in the word's green (WORD_STYLE: 71, or 28 on a detected light
background), never bold. The row it falls to is the one it ends on, so the block keeps its height. The lock is
drawn only where the output takes UTF-8 and the terminal is not the Linux console; elsewhere the subtitle is the
words alone, and a terminal too narrow for either drops it (subtitle()). A failing attestation draws no subtitle.

The halo (HALO_CELLS) is every cell that touches the word, diagonals included (the 8-neighbourhood: a
4-neighbourhood would leave the corners of the letters touching random grey hex, and a cell is only one row
high, so a diagonal neighbour sits right against it). Those cells show a dot instead of hex, so the word sits
in a small clearing and reads even where the colours do not help.

The dark-background colours have to survive a light background that ui.py cannot detect (macOS Terminal sets
no COLORFGBG), where green 71 has a WCAG contrast of only 2.7 on white and plain grey 239 has 8.3: the noise
would outshine the word. So the rest and the halo are also faint (SGR 2 with 38;5;239 and 38;5;245), and
green 71 is not. A terminal that honours faint usually draws it blended towards the actual background, which
keeps the green the strongest thing on either side. Counting faint as a half blend: on black green 7.8, halo
2.2, rest 1.4 (on #1e1e1e 6.2, 2.2, 1.4); on white green 2.7, rest 2.4, halo 1.7, so the dots read as a
lighter clearing around the word. A terminal that ignores faint shows the plain colours (on black 7.8, 6.1,
2.5; on white the old 2.7 against 3.5 and 8.3), and one that draws faint as darker rather than blended
(xterm's way) helps on black but not on white. A detected light background keeps its own palette without
faint: green 28, halo 248, rest 251 (4.7, 2.4, 1.7 on white). 16 colours draw the rest in faint bright black
(plain on a detected light background) and the halo faint.

HALO_STYLE picks the variant, "bold" by default. "dots" ('.' ring: plain ASCII, so nothing can render
wrongly), "ring" (':' ring with the next ring blanked, a wider clearing) and "unicode" ('\u00b7' middle dots,
only when the output takes UTF-8, else '.') draw a ring of quiet characters in the halo cells; "none" draws
none. Any other value means the default. The other styles are kept as preview options:

"bold" (the default) has no ring and no background colour anywhere: the pattern cells are bold text in the
usual greens on the terminal's own background, the muted green while animating (BOLD_LIT) and the final
green in the passing still logo (BOLD_WORD_STYLE: 71, or 28 on a detected light background). Terminals
brighten bold only for the eight basic colours, so with 256 colours bold just makes the green heavier, on a
light background too (28 keeps its 4.7 on white). Bold 16-colour green often turns bright green, about 1.4
on white, so a detected light background with 16 colours keeps the word plain green. A failing attestation
draws its scattered cells in plain red, as in every style. Without colour bold cannot show, so the plain
logo is the default ringed one, dots and all. The rain's bold drop heads are unchanged, and nothing but the
pattern is bold in the still logo; in the other styles nothing in the still logo is bold.

"random" draws the ring as random glyphs from RANDOM_HALO (quiet lowercase letters and light symbols, none
that reads as a hex digit) in the halo colour, one per cell like the dots. It is the only style with a ring
during the animation: the ring grows around the cells lit so far, over the rain, and draws new glyphs every
RANDOM_EVERY frames (every frame shimmers as fast as the rain and blurs into it). The still logo keeps the
last glyphs drawn, so the passing frame freezes the ring rather than replacing it.

The animation adds at most SETTLE_BUDGET (0.45 s) to a start. It only draws while the attestation is running:
frames come from a background thread, the first one only once the attestation has reported a step or a tick has
passed. After a passing attestation stop() lets subtitle characters still in the air (or not yet released, when
the attestation reported fewer steps than expected) finish their fall, released FINISH_GAP apart at most, for no
longer than SETTLE_BUDGET; then, and at once on a failure or an interrupt, it ends the thread (the thread waits
on an Event, so it wakes as soon as it is told to stop). An attestation that is over before any frame was drawn
gets the static frame alone.

One writer at a time: while the animation runs, the status line is paused (StatusLine.paused, so its
spinner stays erased whatever phases are reported meanwhile) and every frame is written in one piece under
the status line's lock, which every UI write also takes. The Esc watcher (escwatch.py) only runs during a
turn, never during startup, so it never meets the logo. Frames are drawn only by the background thread, so
a Ctrl-C (raised in the main thread) cannot cut one in half; stop(interrupted=True) waits for the thread,
then resets the colours and shows the cursor again, which is left below the logo.

Fallbacks (choose_mode): nothing with -p or when the output is not a terminal; the plain static logo, no escape
codes at all (the subtitle a plain line), with NO_COLOR or TERM=dumb; the static logo in colour with animations
off (--no-animations, "ui": {"animations": false}) or on a terminal too short to redraw it in place; a one-line
wordmark on a terminal narrower than 62 columns, including one narrowed while the animation runs (the size is
read again for every frame; the animation then stops, its block is erased and the wordmark is drawn at the end),
with the subtitle on the line under it where it fits. Everything written is printable ASCII (an earlier round of
logos broke on Unicode box and shade characters), except the "unicode" halo and the subtitle's lock on a UTF-8
terminal.
"""
from __future__ import annotations

import contextlib
import os
import random
import shutil
import threading
import time
import unicodedata
from collections.abc import Callable
from typing import TextIO

from .backends.base import ATTEST, REATTEST

CELLS = 31  # hex cells per row: one digit and a space each
WIDTH = 2 * CELLS - 1  # 61 columns: the last cell has no space after it
ROWS = 7
CELL_COLS = [2 * i for i in range(CELLS)]  # the column of every hex cell
NAME = "shh-code"
SUBTITLE = "Sovereign Human Headspace"  # under the word, after the lock where the terminal can show it
LOCK = "\U0001f512"  # two columns wide (East Asian Width "W")
HEX = "0123456789abcdef"
FILL = 0.35  # the share of non-pattern cells that show a digit in the still logo: sparse, so the word stands out
PLAIN_FILL = 0.2  # the same without colour, where case and density are the only hints

# the hidden word in a 5-row block font, one font pixel per hex cell
FONT = {
    "S": [".###", "#...", ".##.", "...#", "###."],
    "H": ["#..#", "#..#", "####", "#..#", "#..#"],
}
WORD = "SHH"


def _mask() -> frozenset[tuple[int, int]]:
    """The pattern: (row, hex cell) of every cell that belongs to the word, centred in the grid."""
    glyphs = [FONT[ch] for ch in WORD]
    width = sum(len(g[0]) for g in glyphs) + len(glyphs) - 1  # one empty cell between letters
    height = len(glyphs[0])
    top, left = (ROWS - height) // 2, (CELLS - width) // 2
    cells, x = set(), left
    for g in glyphs:
        for r, line in enumerate(g):
            for i, ch in enumerate(line):
                if ch == "#":
                    cells.add((top + r, x + i))
        x += len(g[0]) + 1
    return frozenset(cells)


MASK = _mask()


def _around(cells: frozenset[tuple[int, int]]) -> frozenset[tuple[int, int]]:
    """The grid cells that touch `cells` (8-neighbourhood) and are not in it."""
    return frozenset((r + dr, c + dc) for r, c in cells for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                     if 0 <= r + dr < ROWS and 0 <= c + dc < CELLS) - cells


HALO_CELLS = _around(MASK)  # the ring of cells touching the word
# the first and last column the word covers: the subtitle is centred between them
WORD_COLS = (min(CELL_COLS[c] for _, c in MASK), max(CELL_COLS[c] for _, c in MASK))


def display_width(text: str) -> int:
    """Terminal columns `text` takes: two for wide and full-width characters (the lock), none for combining ones."""
    return sum(0 if unicodedata.combining(ch) else 2 if unicodedata.east_asian_width(ch) in "WF" else 1
               for ch in text)


def subtitle(columns: int, emoji: bool) -> str:
    """The subtitle that fits a terminal `columns` wide with a column to spare (so it never wraps): with the lock
    when `emoji`, the words alone when the lock can't be shown or only they fit, and '' when neither fits."""
    for text in ([LOCK + " " + SUBTITLE] if emoji else []) + [SUBTITLE]:
        if display_width(text) < columns:
            return text
    return ""


def subtitle_offset(text: str) -> int:
    """The column the subtitle starts at, so that it is centred under the word."""
    lo, hi = WORD_COLS
    return max(0, (lo + hi + 1 - display_width(text)) // 2)


PAD_CELLS = _around(MASK | HALO_CELLS)  # the ring outside it, blanked by the "ring" halo
# the halo variant of the still logo; one switch so variants can be compared quickly
HALO_STYLE = "bold"
HALO_CHARS = {"dots": ".", "ring": ":", "unicode": "\u00b7"}  # "unicode" falls back to "." without UTF-8
# styles besides the HALO_CHARS rings: "none" (no ring), "bold" (no ring, the pattern drawn bold, no
# background; the dots without colour) and "random" (RANDOM_HALO glyphs)
HALO_STYLES = (*HALO_CHARS, "none", "bold", "random")
# the "random" ring: quiet lowercase letters and light symbols. Nothing that reads as a hex digit, so the
# word's cells stay the only hex near it: no 0-9, a-f or A-F, nor their look-alikes (o O D Q for 0, i l I for
# 1, z Z for 2, s S for 5, G for 6, T for 7, B for 8, g q for 9), and no heavy symbols (# @ % & $) or
# backslash. Printable ASCII only.
RANDOM_HALO = "hjkmnpruvwxy+*~^:;=<>/"
RANDOM_EVERY = 3  # the "random" ring draws new glyphs every this many animation frames (~4 times a second)


def mask_art() -> list[str]:
    """The pattern drawn as '#' (word) and '.' (rain), one character per hex cell."""
    return ["".join("#" if (r, c) in MASK else "." for c in range(CELLS)) for r in range(ROWS)]


MIN_COLUMNS = 62  # the logo and one spare column at least, so a full row never wraps
MIN_LINES = ROWS + 4  # the block (grid, subtitle, step) plus some room: cursor-up is clamped at the top of the screen
# progress reports of a normal Tinfoil attestation of a GPU enclave: finding the host, fetching the document,
# eleven checks (attestation/tinfoil.verify_document) and pinning TLS. Extra reports (more hosts tried) only
# light sooner.
ATTEST_STEPS = 14
TICK = 0.08  # seconds between frames
FALL_TIME = 0.3  # seconds a subtitle character takes from the top row to the subtitle row (ROWS rows)
FALL_GAP = 0.07  # seconds between characters released by the same step, so they land one by one
FINISH_GAP = 0.02  # the same while stop() lets the last ones fall: they leave closer together
SETTLE_BUDGET = 0.45  # the longest stop() waits for falling characters after a passing attestation
SUB_GAP = 2  # columns kept clear of background hex on each side of the subtitle in the still logo

RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
RED = "\033[31m"
ERASE_END = "\033[K"
HIDE_CURSOR, SHOW_CURSOR = "\033[?25l", "\033[?25h"
# while the attestation runs, lit cells are a muted green, a shade below the final one: the word assembles
# quietly (16 colours have no shade in between, so they use the final green)
LIT = {256: "\033[38;5;65m", 16: "\033[32m"}
# the still logo, by (colour depth, light background): the word a medium green, never bold, over a dim grey
# rest. The word stands out by the contrast, not by brightness.
WORD_STYLE = {(256, False): "\033[38;5;71m", (256, True): "\033[38;5;28m",
              (16, False): "\033[32m", (16, True): "\033[32m"}
# the rest and the halo are faint on a dark (or undetected) background, so they fade towards whatever the
# background really is (see the module docstring for the contrast numbers)
GREY = {(256, False): "\033[2;38;5;239m", (256, True): "\033[38;5;251m",
        (16, False): "\033[2;90m", (16, True): "\033[90m"}
HALO = {(256, False): "\033[2;38;5;245m", (256, True): "\033[38;5;248m", (16, False): DIM, (16, True): DIM}
# the "bold" halo style (the default): the same greens, bold, for the lit cells and the still word, never on
# a background. Terminals brighten bold only for the eight basic colours, so 256 colours keep their green (28
# stays 4.7 on white, only heavier), but bold green 32 often turns bright green 92 (about 1.4 on white): a
# detected light background with 16 colours keeps it plain.
BOLD_LIT = {(256, False): "\033[1;38;5;65m", (256, True): "\033[1;38;5;65m",
            (16, False): "\033[1;32m", (16, True): "\033[32m"}
BOLD_WORD_STYLE = {(256, False): "\033[1;38;5;71m", (256, True): "\033[1;38;5;28m",
                   (16, False): "\033[1;32m", (16, True): "\033[32m"}

OFF, WORDMARK, PLAIN, STATIC, ANIMATE = "off", "wordmark", "plain", "static", "animate"


def choose_mode(*, oneshot: bool, tty: bool, no_color: bool, animations: bool | None, columns: int,
                lines: int) -> str:
    """Which logo to show: OFF, WORDMARK, PLAIN, STATIC or ANIMATE (see the module docstring)."""
    if oneshot or not tty:
        return OFF
    if columns < MIN_COLUMNS:
        return WORDMARK
    if no_color:
        return PLAIN
    if animations is False or lines < MIN_LINES:
        return STATIC
    return ANIMATE


def colour_depth(env=None) -> int:
    env = os.environ if env is None else env
    return 256 if "256" in env.get("TERM", "") or env.get("COLORTERM") else 16


def ascii_only(text: str) -> str:
    """Printable ASCII only: anything else becomes '?'."""
    return "".join(ch if " " <= ch <= "~" else "?" for ch in text)


def _isatty(stream) -> bool:
    try:
        return bool(stream.isatty())
    except (AttributeError, ValueError):
        return False


def terminal_size(stream) -> tuple[int, int]:
    """(columns, lines) of the terminal `stream` writes to; a fake stream may carry a `size` of its own."""
    size = getattr(stream, "size", None)
    if size is not None:
        return tuple(size)
    try:
        s = os.get_terminal_size(stream.fileno())
        return s.columns, s.lines
    except (AttributeError, ValueError, OSError):
        s = shutil.get_terminal_size((80, 24))
        return s.columns, s.lines


class StartupLogo:
    """The logo for one startup attestation: start(), on_status() for each progress report, stop(ok)."""

    def __init__(self, stream: TextIO, mode: str, *, depth: int = 256, lock=None,
                 pause: Callable[[], contextlib.AbstractContextManager] | None = None,
                 idle: Callable[[], None] | None = None, clock: Callable[[], float] = time.monotonic,
                 wait: Callable[[float], bool] | None = None, rng: random.Random | None = None,
                 threaded: bool = True, columns: int = 80, steps: int = ATTEST_STEPS, colour: bool = True,
                 light: bool = False, utf8: bool = False, halo: str | None = None,
                 emoji: bool | None = None) -> None:
        self.stream = stream
        self.mode = mode
        self.colour = colour and mode != PLAIN
        self.depth = 256 if depth >= 256 else 16
        self.light = light
        halo = HALO_STYLE if halo is None else halo
        self.halo = halo if halo in HALO_STYLES else HALO_STYLE  # an unknown name: the default
        self.word_style = WORD_STYLE[self.depth, light]  # the word in the still logo (and the wordmark)
        if self.halo == "bold":
            self.lit_style, self.pattern_style = BOLD_LIT[self.depth, light], BOLD_WORD_STYLE[self.depth, light]
        else:
            self.lit_style, self.pattern_style = LIT[self.depth], self.word_style
        self.grey = GREY[self.depth, light]  # everything else in the still logo
        self.halo_style = HALO[self.depth, light]
        self.glyphs: dict[tuple[int, int], str] = {}  # the "random" ring's current glyph per halo cell
        self.utf8 = utf8
        self.emoji = utf8 if emoji is None else emoji  # whether the subtitle may carry the lock
        self.lock = lock if lock is not None else threading.RLock()
        self._pause = pause
        self._idle = idle
        self._clock = clock
        self._stop = threading.Event()
        self._wait = wait or self._stop.wait
        self._rng = rng or random.Random()  # noqa: S311 - picks which hex cells twinkle
        self._threaded = threaded
        self.columns = columns
        self.expected = max(steps, 1)
        self.steps = 0
        self.label = "attesting the enclave"
        self.frames = 0  # animation frames drawn
        self._last_detail: str | None = None
        self._thread: threading.Thread | None = None
        self._paused: contextlib.ExitStack | None = None
        self._running = False
        self._done = False
        self._t0 = clock()
        # per rain column: (start offset, speed in rows per second, trail length, period in rows)
        self._drops = {c: (self._rng.uniform(0, 12), self._rng.uniform(5, 12), self._rng.randint(2, 5),
                           ROWS + self._rng.randint(2, 7)) for c in range(CELLS)}
        # the order the pattern cells light in: random, so the word fills in everywhere at once
        self.order = sorted(MASK)
        self._rng.shuffle(self.order)
        # the subtitle for the logo (it always fits there: the logo needs MIN_COLUMNS) and the order its
        # characters settle in, random like the word's cells
        self.sub = subtitle(max(columns, MIN_COLUMNS), self.emoji)
        self.sub_order = [i for i, ch in enumerate(self.sub) if ch != " "]
        self._rng.shuffle(self.sub_order)
        self.sub_cols = _columns(self.sub, subtitle_offset(self.sub))  # the display column of each character
        self.fall_start: dict[int, float] = {}  # subtitle character -> the time (since _t0) its fall began
        self.last_fall: dict[tuple[int, int], str] = {}  # (row, column) -> character falling there, last frame
        self._finishing = False  # stop() is letting the last characters land
        self._landed_all = threading.Event()

    @classmethod
    def for_terminal(cls, stream: TextIO, *, oneshot: bool, animations: bool | None, env=None,
                     **kw) -> StartupLogo:
        env = os.environ if env is None else env
        columns, lines = terminal_size(stream)
        no_color = "NO_COLOR" in env or env.get("TERM") == "dumb"
        mode = choose_mode(oneshot=oneshot, tty=_isatty(stream), no_color=no_color, animations=animations,
                           columns=columns, lines=lines)
        from .status import _utf8
        from .ui import _light_background

        utf8 = _utf8(stream)
        # the Linux console has no glyph for the lock even with UTF-8
        kw.setdefault("emoji", utf8 and env.get("TERM") != "linux")
        return cls(stream, mode, depth=colour_depth(env), columns=columns, colour=not no_color,
                   light=_light_background(env), utf8=utf8, **kw)

    # ------------------------------------------------------------------ state

    @property
    def lit(self) -> int:
        """How many pattern cells are lit so far: in proportion to the attestation steps, all at the last."""
        return min(len(MASK), self.steps * len(MASK) // self.expected)

    def lit_cells(self) -> set[tuple[int, int]]:
        return set(self.order[:self.lit])

    @property
    def released(self) -> int:
        """How many of the subtitle's characters have been let go to fall: in step with the word, all at the last
        step (and all once stop() is letting them finish)."""
        if self._finishing:
            return len(self.sub_order)
        return min(len(self.sub_order), self.steps * len(self.sub_order) // self.expected)

    def _schedule(self, t: float) -> None:
        """Give every released character without one a start time: now, or a gap after the one before."""
        gap = FALL_GAP
        if self._finishing:
            waiting = len(self.sub_order) - len(self.fall_start)
            gap = min(FALL_GAP, FINISH_GAP, (SETTLE_BUDGET - FALL_TIME - 2 * TICK) / max(waiting, 1))
        last = max(self.fall_start.values(), default=float("-inf"))
        for i in self.sub_order[:self.released]:
            if i not in self.fall_start:
                last = max(t, last + gap)
                self.fall_start[i] = last

    def fall_row(self, i: int, t: float) -> int | None:
        """Where subtitle character `i` is at time `t`: a grid row while falling, ROWS once landed, None before
        its fall begins."""
        start = self.fall_start.get(i)
        if start is None or t < start:
            return None
        return min(ROWS, int((t - start) * ROWS / FALL_TIME))

    def all_landed(self, t: float) -> bool:
        return all(self.fall_row(i, t) == ROWS for i in self.sub_order)

    @property
    def block(self) -> int:
        """Rows an animation frame takes: the grid, the subtitle (when there is one) and the step line."""
        return ROWS + 1 + bool(self.sub)

    def on_status(self, phase: str, detail: str = "", count: int | None = None) -> None:
        """A progress report (backends.base.StatusCallback). Each new attestation step counts once."""
        if phase not in (ATTEST, REATTEST) or not detail or detail == self._last_detail:
            return
        with self.lock:
            self._last_detail = detail
            self.steps += 1
            self.label = ascii_only(detail)
            if self._running and not self._threaded:
                self._draw_frame()

    def start(self) -> None:
        """Begin: pause the status line and start the frame thread (animated mode only). Draws nothing yet."""
        if self.mode != ANIMATE or self._running or self._done:
            return
        self._running = True
        if self._pause is not None:
            self._paused = contextlib.ExitStack()
            self._paused.enter_context(self._pause())
        if self._threaded:
            self._thread = threading.Thread(target=self._run, name="startup-logo", daemon=True)
            self._thread.start()

    def stop(self, ok: bool, *, interrupted: bool = False) -> None:
        """End: stop the animation at once and draw the final frame (or, interrupted, just clean up).

        Whatever happens on the way (a Ctrl-C while waiting for the frame thread or while writing), the
        status line is released and, once any frame was drawn, the cursor is shown again."""
        if self._done:
            return
        self._done = True
        shown = False
        try:
            if (ok and not interrupted and self._threaded and self._thread is not None and self.frames
                    and self.mode == ANIMATE and self.sub):
                with self.lock:
                    self._finishing = True  # the frame thread releases the rest and says when all have landed
                self._landed_all.wait(SETTLE_BUDGET)
            self._stop.set()
            if self._thread is not None:
                self._thread.join()
            with self.lock:
                if not interrupted and self.mode != OFF:
                    if self.mode != ANIMATE and self._idle is not None:
                        self._idle()  # the status line's spinner had this row during the attestation: clear it
                    self._write(self._final(ok))
                    shown = True  # the final frame ends with SHOW_CURSOR whenever frames were drawn
        finally:
            self._stop.set()  # also after a Ctrl-C while the last characters fell
            try:
                if self.frames and not shown:
                    with self.lock:
                        self._write(RESET + SHOW_CURSOR)
            except (OSError, ValueError):  # terminal gone or stream closed
                pass
            finally:
                self._release()

    def _release(self) -> None:
        if self._paused is not None:
            with self.lock:
                if self._idle is not None:
                    self._idle()  # the attestation is over: the spinner must not come back for its phase
                self._paused.close()
            self._paused = None
        self._running = False

    # ---------------------------------------------------------------- drawing

    def _run(self) -> None:
        while not self._wait(TICK):
            with self.lock:
                if self._stop.is_set():
                    return
                try:
                    self._draw_frame()
                except (OSError, ValueError):  # terminal gone or stream closed
                    self._landed_all.set()
                    return
                if self._finishing and (self.mode != ANIMATE or self.all_landed(self._clock() - self._t0)):
                    self._landed_all.set()

    def _write(self, text: str) -> None:
        self.stream.write(text)
        self.stream.flush()

    def _draw_frame(self) -> None:
        if self.mode != ANIMATE:
            return
        columns, _ = terminal_size(self.stream)  # read again each frame: the window may have been resized
        if columns < MIN_COLUMNS:
            self._narrowed(columns)
            return
        rows = self._rain_rows()
        rows.append(DIM + ascii_only("  " + self.label)[:WIDTH] + RESET)
        prefix = HIDE_CURSOR if not self.frames else f"\033[{len(rows)}A"
        self._write(prefix + "".join("\r" + r + RESET + ERASE_END + "\n" for r in rows))
        self.frames += 1

    def _narrowed(self, columns: int) -> None:
        """The terminal became too narrow mid-animation: rows would wrap, so the block can no longer be redrawn
        in place. Erase what was drawn, stop animating, and end with the one-line wordmark (_final)."""
        if self.frames:
            self._write(f"\033[{self.block}A\r\033[J")
        self.mode = WORDMARK
        self.columns = columns

    def _scramble(self, n: int) -> str:
        return "".join(self._rng.choice(HEX) for _ in range(n))

    def _hex(self) -> str:
        return self._rng.choice(HEX)

    def _rain_rows(self) -> list[str]:
        """One animation frame: the rain over the grid, the lit pattern cells green with a fresh digit each time,
        then (with a subtitle) the subtitle's row, which the rain falls through too, and over everything the
        subtitle's characters, falling down their columns or landed on that row."""
        t = self._clock() - self._t0
        height = ROWS + bool(self.sub)  # every drop's period is at least ROWS + 2 rows, so it reaches this row
        cells = [_blank_row() for _ in range(height)]
        for c, (offset, speed, trail, period) in self._drops.items():
            head = int(offset + t * speed) % period
            for r in range(height):
                behind = head - r
                if 0 <= behind < trail:
                    _put(cells[r], c, self._hex(), BOLD if behind == 0 else DIM)
        lit = self.lit_cells()
        for r, c in lit:
            _put(cells[r], c, self._hex(), self.lit_style)
        if self.halo == "random" and lit:
            # the ring grows with the lit cells, over the rain, and draws new glyphs every few frames: every
            # frame would shimmer as fast as the rain and blur into it
            if not self.frames % RANDOM_EVERY or not self.glyphs:
                self.glyphs = self._new_glyphs()
            for r, c in HALO_CELLS & _around(frozenset(lit)):
                _put(cells[r], c, self.glyphs[r, c], self.halo_style)
        self.last_fall = {}
        if self.sub:
            # the subtitle's characters: falling through the grid, over everything, or landed on their row
            self._schedule(t)
            for i in self.sub_order:
                at = self.fall_row(i, t)
                if at is not None and _place(cells[at], self.sub_cols[i], self.sub[i], self.lit_style) and at < ROWS:
                    self.last_fall[at, self.sub_cols[i]] = self.sub[i]
        return [_join(row) for row in cells]

    def _new_glyphs(self) -> dict[tuple[int, int], str]:
        return {pos: self._rng.choice(RANDOM_HALO) for pos in sorted(HALO_CELLS)}

    def _final(self, ok: bool) -> str:
        """The last frame: the still logo with the subtitle and wordmark, or the scattered red one without. In
        animated mode it overwrites the animation in place."""
        if self.mode == WORDMARK:  # from the start, or after the terminal narrowed mid-animation
            sub = subtitle(self.columns, self.emoji) if ok else ""
            sub_line = ((self.word_style + sub + RESET) if self.colour else sub) + "\n" if sub else ""
            return self._wordmark(ok) + "\n" + sub_line + (RESET + SHOW_CURSOR if self.frames else "")
        lines = self.static_lines(ok, colour=self.colour)
        if not self.frames:
            return "\n".join(lines) + "\n"
        out = f"\033[{self.block}A" + "".join("\r" + ln + ERASE_END + "\n" for ln in lines[:ROWS])
        if ok:  # the subtitle and the wordmark take the subtitle and step rows
            return out + "".join("\r" + ln + ERASE_END + "\n" for ln in lines[ROWS:]) + SHOW_CURSOR
        # the subtitle and step rows are cleared; the cursor stays on the step row
        return out + "\r" + ERASE_END + "\n" * bool(self.sub) + "\r" + ERASE_END + RESET + SHOW_CURSOR

    def halo_char(self, colour: bool = True) -> str:
        """The halo's character for this terminal ('' for no halo, "random" for the RANDOM_HALO glyphs): ASCII
        unless the "unicode" variant meets UTF-8 output. "bold" has no ring in colour and the dots without."""
        if self.halo == "unicode":
            return HALO_CHARS["unicode"] if self.utf8 else HALO_CHARS["dots"]
        if self.halo == "bold":
            return "" if colour else HALO_CHARS["dots"]  # without colour bold cannot show: the default logo
        if self.halo == "random":
            return "random"
        return HALO_CHARS.get(self.halo, "")  # "none"

    def static_lines(self, ok: bool = True, *, colour: bool = True) -> list[str]:
        """The still logo: random hex with the whole pattern in medium green (bold with the "bold" style),
        ringed by the halo, over a sparse dim grey rest, then the subtitle and the wordmark; or,
        when not ok, the cells lit so far in red at random places (the word dissolves; never fewer than a quarter of the
        pattern's cells), no halo, subtitle or wordmark. Without colour the marked cells are uppercase hex letters,
        the rest lowercase. The "random" ring keeps the glyphs the animation last drew (or picks them once)."""
        halo, pad = "", frozenset[tuple[int, int]]()
        if ok:
            marked, style = set(MASK), self.pattern_style
            halo = self.halo_char(colour)
            pad = PAD_CELLS if halo and self.halo == "ring" else pad
            if halo == "random" and not self.glyphs:
                self.glyphs = self._new_glyphs()
        else:
            # at least a quarter of the pattern's worth, so a failure before the first step still shows red
            marked, style = set(self._rng.sample(sorted(_grid()), max(self.lit, len(MASK) // 4))), RED
        rest = self.grey if colour else ""
        fill = FILL if colour else PLAIN_FILL
        out = []
        for r in range(ROWS):
            cells = _blank_row()
            for c in range(CELLS):
                if (r, c) in marked:
                    digit = self._hex()
                    while not colour and digit.isdigit():  # a digit would hide the case hint
                        digit = self._hex()
                    _put(cells, c, digit if colour else digit.upper(), style)
                elif halo and (r, c) in HALO_CELLS:
                    glyph = self.glyphs[r, c] if halo == "random" else halo
                    _put(cells, c, glyph, self.halo_style if colour else "")
                elif (r, c) in pad:
                    continue
                elif self._rng.random() < fill:
                    _put(cells, c, self._hex(), rest)
            while cells and cells[-1][0] == " ":
                cells.pop()
            out.append(_join(cells, colour))
        if ok:
            if self.sub:
                out.append(self._subtitle_line(rest, fill, colour))
            out.append(NAME)
        return out

    def _subtitle_line(self, rest: str, fill: float, colour: bool) -> str:
        """The still logo's subtitle row: the phrase whole in the word's green, over the same sparse background
        hex as the rows above, kept SUB_GAP columns away from it."""
        row = _blank_row()
        first = subtitle_offset(self.sub)
        last = first + display_width(self.sub) - 1
        for c, col in enumerate(CELL_COLS):
            if not first - SUB_GAP <= col <= last + SUB_GAP and self._rng.random() < fill:
                _put(row, c, self._hex(), rest)
        style = self.word_style if colour else ""
        for ch, col in zip(self.sub, self.sub_cols, strict=True):
            _place(row, col, ch, style)
        while row and row[-1][0] == " ":
            row.pop()
        return _join(row, colour)

    def _wordmark(self, ok: bool) -> str:
        colour = self.colour
        word = NAME if ok else self._scramble(len(NAME))
        return (self.word_style if ok else RED) + word + RESET if colour else word


def _grid() -> list[tuple[int, int]]:
    return [(r, c) for r in range(ROWS) for c in range(CELLS)]


def _blank_row() -> list[tuple[str, str]]:
    return [(" ", "") for _ in range(WIDTH)]


def _put(row: list[tuple[str, str]], cell: int, digit: str, style: str) -> None:
    """One hex digit into hex cell `cell` of a row of (char, style) columns."""
    row[CELL_COLS[cell]] = (digit, style)


def _columns(text: str, start: int) -> list[int]:
    """The display column of each character of `text` drawn from column `start` (wide characters take two)."""
    cols, col = [], start
    for ch in text:
        cols.append(col)
        col += display_width(ch)
    return cols


def _place(row: list[tuple[str, str]], col: int, ch: str, style: str) -> bool:
    """Character `ch` into display column `col` of a row of (char, style) columns, a wide one over two (the second
    left empty, so the row keeps its width); False, and nothing drawn, where it would not fit."""
    wide = display_width(ch)
    if col < 0 or col + wide > len(row):
        return False
    row[col] = (ch, style)
    if wide == 2:
        row[col + 1] = ("", style)
    return True


def _join(cells: list[tuple[str, str]], colour: bool = True) -> str:
    """One row from (char, style) cells, one escape per run of equal style. A blank with no style looks the
    same in any style (none sets a background), so it never starts a run of its own."""
    out, current = [], ""
    for ch, style in cells:
        if not colour:
            out.append(ch)
            continue
        if (ch != " " or style) and style != current:
            out.append(RESET if current else "")
            out.append(style)
            current = style
        out.append(ch)
    if current and colour:
        out.append(RESET)
    return "".join(out)

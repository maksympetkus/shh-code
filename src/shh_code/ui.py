"""Minimal terminal output: ANSI colours when writing to a terminal, plain text otherwise.

Everything passed to UI methods is treated as untrusted (model output, file contents, server
messages): C0 and C1 control characters, ESC and DEL are shown as visible escapes such as
\\x1b or \\r, so they cannot move the cursor, rewrite earlier lines or send terminal
commands; bidi controls, zero-width and other invisible characters (every Unicode format character,
every default-ignorable code point, line separators; see INVISIBLE) become escapes such as \\u202e.
Newlines and tabs are kept. Only the colour codes the UI adds itself reach the terminal.

The optional status line (status.py) shares the terminal: every write here first erases it,
under the same lock its animation thread uses.

The assistant's reply goes through reply()/end_reply(). On a terminal (and without NO_COLOR,
TERM=dumb or --no-markdown) it is rendered as styled Markdown block by block (markdown.py);
otherwise it is written as it arrives, raw, exactly like write(). Either way it is sanitised first.

Turns are set apart on screen (Claude Code style). The user's message is shown again as a block, user_message():
every row starts with an accent "›" bar and, with colour, sits on a subtle background band (always with its own
text colour, never the terminal's default) padded to the terminal width (wrapped by the UI at that width, so
the band never overflows); each row ends with a full reset (background and foreground), so no colour bleeds
into the next line. The reply starts with a "●" marker and its text is indented by two cells under it: each
Markdown block is rendered two cells narrower and shifted right; raw text gets the two cells after every
newline (wrapping there is the terminal's). A reply that resumes after a tool call starts with its own "●".
gap() keeps one blank line between turns. Without colour (NO_COLOR, TERM=dumb, not a terminal) the "›" and "●"
markers and the spacing stay, with no escape codes. One-shot mode adds none of this: the answer on stdout (and
-p --output-format json) stays as it was.

A batch of two or more tool calls sits between open_box() and close_box() (batchbox.py): every line written in
between (tool lines, results, warnings, notes, errors) starts with a dim bar ("│  " when the output takes UTF-8,
else "| "), and a tool line inside it starts with "▸" instead of "●" in UTF-8; the start and end lines have
their corner glyphs dim and their text in the normal colour. Permission questions are not written through the
UI and keep the full width.

One-shot mode (UI(oneshot=True), used for -p) keeps stdout for the answer alone: every line the UI writes
(banner, check lines, tool lines, notes, warnings, streamed text such as reasoning) goes to stderr, streamed
reply text is not shown at all, and the caller prints the final, verified answer with result().
"""
from __future__ import annotations

import contextlib
import os
import shutil
import sys
import textwrap
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, TextIO

from .activity import dim, light_background
from .batchbox import bar, call_marker, split_frame
from .status import StatusLine, _utf8

if TYPE_CHECKING:
    from .banner import Startup
    from .markdown import MarkdownStream

RESET = "\033[0m"
STYLES = {"dim": "\033[2m", "bold": "\033[1m", "red": "\033[31m", "green": "\033[32m",
          "yellow": "\033[33m", "cyan": "\033[36m"}

USER_BAR = "›"      # starts every row of the user's message block
REPLY_MARK = "●"    # starts the reply; the reply's text is indented under it by REPLY_INDENT cells
REPLY_INDENT = 2
ACCENT = "\033[1;38;5;75m"  # the "›" bar: bold sky blue on the dark band
ACCENT_LIGHT = "\033[1;38;5;25m"  # ... and a darker blue on the light band (75 is only 1.8:1 there, 25 is 5.1:1)
BAND_DARK = "\033[48;5;236m"  # the user block's background band on a dark terminal (the usual case)
BAND_LIGHT = "\033[48;5;254m"  # ... and on a light one, as COLORFGBG reports it
# The band always comes with its own text colour: the terminal's default foreground may be black on a light theme
# (macOS Terminal) while the band is dark, or the reverse, and default text on the band would be unreadable.
BAND_FG_DARK = "\033[38;5;252m"  # light grey text on BAND_DARK
BAND_FG_LIGHT = "\033[38;5;235m"  # dark grey text on BAND_LIGHT


# Characters that show nothing (or that reorder or join what is around them) can make text read differently
# from what it is: reordered code, hidden words, smuggled instructions. Every format character (Unicode
# category Cf: bidi controls, the Arabic letter mark, zero-width space and joiners, LRM/RLM, the word joiner
# and invisible operators, the soft hyphen, the Mongolian vowel separator, BOM, tag characters, ...) is shown as
# an escape such as \u00ad, and so is the whole of Unicode's Default_Ignorable_Code_Point set, listed here in
# full so that characters of other categories and unassigned ones are covered too (a newer terminal may draw a
# newly assigned one as nothing): the combining grapheme joiner, the Hangul fillers, the Khmer inherent vowels,
# the Mongolian free variation selectors (U+180B-180D and U+180F, combining marks that draw nothing), the
# variation selectors (which also means an emoji's U+FE0F shows as \ufe0f), U+2065, U+FFF0-FFF8 and the whole
# tag and variation-selector plane block U+E0000-E0FFF. The line and paragraph separators are escaped as well.
# Lone surrogates (U+D800-DFFF, which only a broken decoder lets into a str) are shown as escapes too: a strict
# UTF-8 stream cannot encode them, so writing one would fail.
DEFAULT_IGNORABLE = [0x00AD, 0x034F, 0x061C, 0x115F, 0x1160, 0x17B4, 0x17B5, *range(0x180B, 0x1810),
                     *range(0x200B, 0x2010), *range(0x202A, 0x202F), *range(0x2060, 0x2070), 0x3164,
                     *range(0xFE00, 0xFE10), 0xFEFF, 0xFFA0, *range(0xFFF0, 0xFFF9), *range(0x1BCA0, 0x1BCA4),
                     *range(0x1D173, 0x1D17B), *range(0xE0000, 0xE1000)]
# A few characters outside that set are drawn blank by common fonts although they are symbols, not spaces, and
# str.isspace() does not call them space: the musical null notehead U+1D159 (the Hangul fillers, U+115F, U+1160,
# U+3164 and U+FFA0, are in the set above). They are escaped too. The blank braille pattern U+2800 is not: it is
# real braille text, and a preview marks it as a blank instead (preview.trailing_blanks).
DRAWN_BLANK = [0x1D159]
INVISIBLE = [*DEFAULT_IGNORABLE, *DRAWN_BLANK, 0x2028, 0x2029]


def _format_characters() -> list[int]:
    import unicodedata

    return [c for c in range(0xA0, 0x110000) if unicodedata.category(chr(c)) == "Cf"]


def _escape_table() -> dict[int, str]:
    table = {c: f"\\x{c:02x}" for c in [*range(0x00, 0x20), 0x7F, *range(0x80, 0xA0)]}
    table[ord("\r")] = "\\r"
    del table[ord("\n")], table[ord("\t")]
    table.update({c: f"\\u{c:04x}" if c <= 0xFFFF else f"\\U{c:08x}"
                  for c in [*INVISIBLE, *_format_characters(), *range(0xD800, 0xE000)]})
    return table


_ESCAPES = _escape_table()
_LINE_ESCAPES = {**_ESCAPES, ord("\n"): "\\n", ord("\t"): "\\t"}


# Emphasis for shh's own fixed words (a permission question's warning, the attestation verdict). emph() builds a
# Marked text: each part sanitised, the Bold parts between BOLD_ON and BOLD_OFF, two control characters that
# sanitize() turns into visible escapes wherever else they appear, so text from the model or a server can never
# switch bold on. The UI methods take a Marked text as it is (a plain str is sanitised as always) and ink() turns
# the marks into bold on a colour terminal, or drops them (NO_COLOR, not a terminal). Being ASCII, a mark counts as
# one cell where rows are measured, so a row with bold in it breaks a cell early, never late.
UPDATE_MARK, UPDATE_MARK_ASCII = "↳", "->"  # in front of the model's update on a tool call (UI.model_update)

BOLD_ON, BOLD_OFF = "\x0e", "\x0f"
BOLD_END = "\033[22m"  # normal intensity: ends bold and keeps the colour


class Marked(str):
    """Text made by emph() (or from it by the UI): already sanitised, marks only where shh put them."""

    __slots__ = ()


class Bold(str):
    """A part of emph() to show in bold. Only for shh's own fixed words, never for model or server text."""

    __slots__ = ()


def emph(*parts: str) -> Marked:
    """One text from `parts`: Bold parts emphasised, Marked parts kept as they are, the rest sanitised."""
    out = []
    for p in parts:
        if isinstance(p, Marked):
            out.append(str(p))
            continue
        t = sanitize(p)
        out.append(f"{BOLD_ON}{t}{BOLD_OFF}" if isinstance(p, Bold) and t else t)
    return Marked("".join(out))


def color_for(stream) -> bool:
    """Whether `stream` gets colour and bold: a terminal, and neither NO_COLOR nor TERM=dumb set."""
    return _isatty(stream) and "NO_COLOR" not in os.environ and os.environ.get("TERM") != "dumb"


def clean(text: str) -> str:
    """`text` safe to print: a Marked text as it is, anything else sanitised."""
    return text if isinstance(text, Marked) else sanitize(text)


def unmark(text: str) -> str:
    return text.replace(BOLD_ON, "").replace(BOLD_OFF, "")


def balance(rows: list[str]) -> list[str]:
    """Rows cut from one marked text, each closing the bold part it leaves open and the next opening it again
    after its indent, so that every row can be styled on its own."""
    out: list[str] = []
    carry = False
    for r in rows:
        if carry:
            body = r.lstrip(" ")
            r = r[:len(r) - len(body)] + BOLD_ON + body
        last_on, last_off = r.rfind(BOLD_ON), r.rfind(BOLD_OFF)
        carry = last_on > last_off
        out.append(r + BOLD_OFF if carry else r)
    return out


def ink(text: str, color: bool, base: str = "") -> str:
    """`text` with its marks made bold (`color`), or dropped. `base` is the surrounding style's codes, put back
    after each bold part; a bold part that runs over a line end is closed there and opened again after it."""
    if BOLD_ON not in text and BOLD_OFF not in text:
        return text
    if not color:
        return unmark(text)
    out: list[str] = []
    on = False
    for ch in text:
        if ch == BOLD_ON:
            if not on:
                out.append(STYLES["bold"])
            on = True
        elif ch == BOLD_OFF:
            if on:
                out.append(BOLD_END + base)
            on = False
        elif ch == "\n" and on:
            out.append(BOLD_END + base + "\n" + STYLES["bold"])
        else:
            out.append(ch)
    if on:
        out.append(BOLD_END + base)
    return "".join(out)


def sanitize(text: str) -> str:
    """Make control characters, bidi controls and zero-width characters visible (keeps newlines and tabs)."""
    return text.translate(_ESCAPES)


def sanitize_line(text: str) -> str:
    """sanitize() for text that must stay on one line (a path in a header or note): newlines and tabs become
    visible escapes as well."""
    return text.translate(_LINE_ESCAPES)


def _light_background(env=None) -> bool:
    """True when COLORFGBG (set by rxvt, Konsole, iTerm2 and others) names a light background colour."""
    return light_background(env)


def _sgr(name: str) -> str:
    """The escape for a style name: STYLES, but "dim" is an explicit grey on a light background (activity.dim)."""
    return dim() if name == "dim" else STYLES[name]


def _wrap_cells(line: str, width: int) -> list[str]:
    """Cut one line into rows of at most `width` terminal cells: at the last space of the row when that is in
    its second half (the space itself is dropped), else between characters. A wide character never straddles
    two rows."""
    from rich.cells import get_character_cell_size as cells

    rows: list[str] = []
    row, used = "", 0
    for ch in line:
        w = cells(ch)
        if used + w > width and row:
            cut = row.rfind(" ")
            if ch != " " and 0 < cut and cut >= len(row) // 2:
                rows.append(row[:cut])
                row = row[cut + 1:]
            else:
                rows.append(row)
                row = ""
                if ch == " ":
                    used = 0
                    continue
            used = sum(cells(c) for c in row)
        row += ch
        used += w
    rows.append(row)
    return rows


def user_block(text: str, width: int | None, color: bool, light: bool = False) -> str:
    """The user's message as shown after it is sent: every row starts with "› ". With colour, the rows sit on
    a background band `width` cells wide (the message is wrapped to fit inside it; pass the terminal width
    less one, so a full row never makes the terminal wrap). Without colour, or with no width, the lines are
    left for the terminal to wrap. `text` must already be sanitised."""
    from rich.cells import cell_len

    lines = text.expandtabs(4).split("\n")
    if not color:
        return "".join(f"{USER_BAR} {ln}".rstrip() + "\n" for ln in lines)
    band, fg, accent = (BAND_LIGHT, BAND_FG_LIGHT, ACCENT_LIGHT) if light else (BAND_DARK, BAND_FG_DARK, ACCENT)
    out = []
    inner = max((width or 0) - 2, 1)
    for ln in lines:
        rows = _wrap_cells(ln, inner) if width else [ln]
        for row in rows:
            row = row.rstrip() if width is None else row
            pad = max(inner - cell_len(row), 0) if width else 0
            out.append(f"{band}{accent}{USER_BAR}\033[22m{fg} {row}{' ' * pad}{RESET}\n")
    return "".join(out)


class UI:
    def __init__(self, out: TextIO | None = None, err: TextIO | None = None, color: bool | None = None,
                 status: StatusLine | None = None, markdown: bool | None = None, oneshot: bool = False,
                 utf8: bool | None = None) -> None:
        self.result_out = out or sys.stdout  # where result() prints the final answer in one-shot mode
        self.err = err or sys.stderr
        self.oneshot = oneshot
        self.out = self.err if oneshot else self.result_out
        plain_env = "NO_COLOR" in os.environ or os.environ.get("TERM") == "dumb"
        if color is None:
            color = _isatty(self.out) and not plain_env
        self.color = color
        # box-drawing characters for a batch of tool calls when the output takes UTF-8 (the status line's test)
        self.utf8 = _utf8(self.out) if utf8 is None else utf8
        self.status = status or StatusLine(self.err, enabled=False)
        self._at_line_start = True
        self._blank = True  # the last line written is blank (or nothing is written yet): gap() adds none
        self._reply_open = False  # a reply's "●" is on screen and nothing else has been written since
        self._reply_bol = False  # raw reply: the next text starts a line, so it gets the indent first
        if markdown is None:
            markdown = color and _isatty(self.out)
        self.markdown = bool(markdown) and color and not oneshot
        # Markdown holds text back until a block is complete, so the status line (with its elapsed counter) can
        # show between blocks while the reply is written; raw text streams in place and keeps it off
        self.status.show_writing = self.markdown
        # one-shot: the final answer is rendered when it goes to a terminal, unless --no-markdown or NO_COLOR
        self.result_markdown = oneshot and markdown is not False and not plain_env and _isatty(self.result_out)
        self._md: MarkdownStream | None = None  # created on the first reply
        # called with each piece of the reply once it is actually on screen (raw: as written; Markdown: per
        # rendered block). Voice uses it so nothing is spoken that the screen has not shown (agent.py).
        self.on_shown: Callable[[str], None] | None = None
        # while the prompt_toolkit prompt is being edited (foreign_writes), what other threads write waits here
        # and is printed above the prompt (or, at the latest, when the prompt returns)
        self._gate_lock = threading.Lock()
        self._gate_thread: int | None = None
        self._wake: Callable[[Callable[[], None]], None] | None = None
        self._deferred: list[Callable[[], None]] = []
        self.box_prefix = ""  # the bar while a batch of tool calls is on screen (open_box/close_box, batchbox.py)
        # banner.Startup while an interactive start collects its banner (cli.py); an error prints what it has
        # collected for the notices block first, so no warning is lost when the start stops early
        self.startup: Startup | None = None

    # ---------------------------------------------------------------- writes from other threads

    @contextlib.contextmanager
    def foreign_writes(self, wake: Callable[[Callable[[], None]], None]):
        """For the length of the prompt_toolkit prompt: a line written by another thread (a voice error, a
        status callback) would land in the middle of the prompt being edited, so it is queued instead, and
        wake(drain) asks the prompt to run drain above itself (ptkinput.PromptReader.run_above). Whatever is
        still queued when the prompt returns is written then. The calling thread writes as usual."""
        with self._gate_lock:
            self._gate_thread, self._wake = threading.get_ident(), wake
        try:
            yield
        finally:
            with self._gate_lock:
                self._gate_thread, self._wake = None, None
            self._drain()

    def _defer(self, fn: Callable[[], None]) -> bool:
        """Queue `fn` if another thread holds the prompt (see foreign_writes); False means write now."""
        with self._gate_lock:
            wake = self._wake
            if wake is None or threading.get_ident() == self._gate_thread:
                return False
            self._deferred.append(fn)
        try:
            wake(self._drain)
        except Exception:  # noqa: BLE001 - it is written when the prompt returns
            pass
        return True

    def _drain(self) -> None:
        while True:
            with self._gate_lock:
                if not self._deferred:
                    return
                fn = self._deferred.pop(0)
            try:
                fn()
            except Exception:  # noqa: BLE001 - one bad write must not lose the rest or break the prompt
                pass

    # ---------------------------------------------------------------- the reply

    def reply(self, text: str) -> None:
        """Part of the assistant's reply (already verified chunk by chunk), styled or raw. Not shown in one-shot
        mode, where only the final answer is printed, by result()."""
        if self.oneshot:
            return
        if not self.markdown:
            self._raw_reply(text)
            self._shown(text)
            return
        if not text:
            return
        if self._md is None:
            from .markdown import MarkdownStream
            self._md = MarkdownStream(self.out, self._draw_block, on_block=lambda b: self._shown(b + "\n\n"),
                                      marker=REPLY_MARK + " ", indent=REPLY_INDENT)
        with self.status.lock:
            if not self.status.show_writing:
                self.status.suppress()  # keep the spinner off while the reply streams, as write() does
            self._md.feed(sanitize(text))

    def _raw_reply(self, text: str) -> None:
        """Raw reply text as it arrives: "● " before its first character, two cells of indent after each newline
        (added lazily, so blank lines get no trailing spaces). Newlines before the first character are dropped."""
        text = sanitize(text)
        if not text:
            return
        with self.status.lock:
            self.status.suppress()  # streamed text: keep the spinner off until the next phase
            out: list[str] = []
            for n, piece in enumerate(text.split("\n")):
                if n:  # a newline came before this piece
                    if self._reply_open:
                        out.append("\n")
                        self._reply_bol = True
                if not piece:
                    continue
                if not self._reply_open:
                    if not self._at_line_start:  # nothing is in `out` yet: only newlines came before
                        out.append("\n")
                    out.append(REPLY_MARK + " ")
                    self._reply_open = True
                elif self._reply_bol:
                    out.append(" " * REPLY_INDENT)
                self._reply_bol = False
                out.append(piece)
            written = "".join(out)
            if not written:
                return
            self.out.write(written)
            self.out.flush()
            self._track(written, reply=True)
            self._at_line_start = written.endswith("\n")

    def _track(self, text: str, reply: bool = False) -> None:
        """Note what was just written to self.out (call before updating _at_line_start): whether the screen
        now ends in a blank line, and, for anything but the reply, that the reply's block has ended."""
        if not reply:
            self._reply_open = False
        if not text:
            return
        if text.endswith("\n"):
            body = text[:-1]
            self._blank = body.endswith("\n") or (body == "" and self._at_line_start)
        else:
            self._blank = False

    def user_message(self, text: str) -> None:
        """The user's message, set apart as a block (see the module docstring), and a blank line after it.
        Shown after the prompt that took the message has been erased, or in place of a voice transcript."""
        if self.oneshot:
            return
        self.end_reply()
        text = sanitize(text)
        with self.status.lock:
            self.status.hide()
            self.ensure_newline()
            width = shutil.get_terminal_size((80, 24)).columns - 1 if _isatty(self.out) else None
            self.out.write(user_block(text, width, self.color, _light_background()) + "\n")
            self.out.flush()
            self._reply_open = False
            self._blank = True
            self._at_line_start = True

    def echo(self, text: str) -> None:
        """A short dim echo of a command typed at a prompt that erased it ("› /help")."""
        self.line(f"{USER_BAR} {text}", "dim")

    def gap(self) -> None:
        """One blank line before what comes next, unless the screen already ends in one (or shows nothing)."""
        if self.oneshot:
            return
        self.end_reply()
        with self.status.lock:
            self.status.hide()
            self.ensure_newline()
            if not self._blank:
                self.out.write("\n")
                self.out.flush()
                self._blank = True
            self._reply_open = False

    def typed(self) -> None:
        """The prompt echoed what was typed (readline leaves it on screen): the screen no longer ends blank."""
        self._blank = False
        self._at_line_start = True

    def _shown(self, text: str) -> None:
        hook = self.on_shown
        if hook is not None and text:
            hook(text)

    def end_reply(self) -> None:
        """Print whatever part of the reply is still held back (an open table, code block or line)."""
        if self._md is not None:
            with self.status.lock:
                self._md.finish()

    def discard_reply(self) -> int:
        """Drop the part of the reply still held back (Markdown mode) without printing it: the reply was
        cancelled or failed verification. Returns how many characters were dropped. In raw mode nothing is
        held, so there is nothing to drop."""
        if self._md is None:
            return 0
        with self.status.lock:
            return len(self._md.take_pending())

    def flush_reply_plain(self) -> None:
        """Print the part of the reply still held back as plain (sanitised, unstyled) text, without rendering
        it as Markdown: the reply was cut short or failed verification. Raw mode had already printed the same
        text as it arrived, so both modes show the same thing before the error that follows."""
        if self._md is None:
            return
        with self.status.lock:
            held = self._md.take_pending()
        if held:
            self.write(held)

    def result(self, text: str) -> None:
        """One-shot mode: the turn's final answer, alone on stdout (rendered on a terminal, raw otherwise)."""
        text = sanitize(text)
        if not text:
            return
        with self.status.lock:
            self.status.hide()
            out = self.result_out
            if self.result_markdown:
                from .markdown import MarkdownStream

                def draw_block(draw) -> None:
                    draw()
                    out.flush()

                md = MarkdownStream(out, draw_block)
                md.feed(text)
                md.finish()
            else:
                out.write(text if text.endswith("\n") else text + "\n")
            out.flush()

    def _draw_block(self, draw) -> None:
        with self.status.lock:
            self.status.hide()
            if not self._at_line_start:
                self.out.write("\n")
            draw()
            self.out.flush()
            self._at_line_start = True
            self._blank = False

    def set_status(self, phase: str, detail: str = "", count: int | None = None) -> None:
        """Progress report from the backend or the agent loop (signature of backends.base.StatusCallback)."""
        with self.status.lock:
            st = self.status
            if st.enabled and not st.hides(phase) and not self._at_line_start and _isatty(self.out):
                # the spinner is drawn at the start of the cursor's line: finish a partial line of
                # reply text first, or "\r" would draw over it
                self.ensure_newline()
            st.set(phase, detail, count)

    def style(self, text: str, *styles: str) -> str:
        """`text` in `styles` when there is colour; its emphasis marks (emph()) made bold, or dropped."""
        if not self.color or not styles:
            return ink(text, self.color)
        base = "".join(_sgr(s) for s in styles)
        return base + ink(text, True, base) + RESET

    def write(self, text: str, *styles: str) -> None:
        """Streamed text, no newline added."""
        if self._defer(lambda: self.write(text, *styles)):
            return
        if not text:
            return
        self.end_reply()
        text = sanitize(text)
        with self.status.lock:
            self.status.suppress()  # streamed text: keep the spinner off until the next phase
            self.out.write(self.style(text, *styles))
            self.out.flush()
            self._track(text)
            self._at_line_start = text.endswith("\n")

    def ensure_newline(self) -> None:
        if self._defer(self.ensure_newline):
            return
        self.end_reply()
        if not self._at_line_start:
            with self.status.lock:
                self.status.hide()
                self.out.write("\n")
                self.out.flush()
                self._track("\n", reply=True)
                self._at_line_start = True
                self._reply_bol = True  # a raw reply that goes on after this newline is indented

    def line(self, text: str = "", *styles: str) -> None:
        if self._defer(lambda: self.line(text, *styles)):
            return
        self.end_reply()
        with self.status.lock:
            self.status.hide()
            self.ensure_newline()
            text = clean(text)
            self.out.write(self._boxed(text, *styles) + "\n")
            self.out.flush()
            self._track(unmark(text) + "\n")
            self._at_line_start = True

    def _boxed(self, text: str, *styles: str) -> str:
        """`text` (already sanitised) styled, each of its lines behind the batch bar while a batch is open; on a
        terminal a line too long for it is wrapped, every row behind the bar, so the frame stays unbroken."""
        if not self.box_prefix:
            return self.style(text, *styles)
        bar = self.style(self.box_prefix, "dim")
        return "\n".join(bar + self.style(row, *styles) for row in self._box_rows(text, _isatty(self.out)))

    def _box_rows(self, text: str, tty: bool) -> list[str]:
        """The rows of `text` inside the batch box: on a terminal each line is wrapped to the room after the bar,
        its later rows indented like its text (under a call's or a check's marker, the text after it)."""
        lines = text.split("\n")
        if not tty:
            return lines
        room = shutil.get_terminal_size((80, 24)).columns - 1 - len(self.box_prefix)
        rows: list[str] = []
        for ln in lines:
            body = ln.lstrip(" ")
            indent = len(ln) - len(body) + (2 if body[:2] in ("▸ ", "● ", "✓ ", "✗ ") else 0)
            if room - indent < 20:  # too narrow to wrap usefully: let the terminal do it
                rows.append(ln)
                continue
            first = _wrap_cells(ln, room)[0]  # always a prefix of the line
            rows.append(first)
            rest = ln[len(first):].lstrip(" ")
            if rest:
                rows += [" " * indent + r for r in _wrap_cells(rest, room - indent)]
        return balance(rows)

    def open_box(self, text: str) -> None:
        """Start a batch of tool calls: its start line, then every line behind the bar until close_box."""
        if self._defer(lambda: self.open_box(text)):
            return
        self.box_prefix = ""
        self._frame_line(text)
        self.box_prefix = bar(self.utf8)

    def close_box(self, text: str) -> None:
        """End the batch: the bar stops and its end line (the counts) is written."""
        if self._defer(lambda: self.close_box(text)):
            return
        self.box_prefix = ""
        self._frame_line(text)

    def _frame_line(self, text: str) -> None:
        """A batch's start or end line: the corner glyphs dim, the text after them in the normal colour."""
        self.end_reply()
        with self.status.lock:
            self.status.hide()
            self.ensure_newline()
            text = sanitize(text)
            glyph, rest = split_frame(text)
            self.out.write((self.style(glyph, "dim") if glyph else "") + rest + "\n")
            self.out.flush()
            self._track(text + "\n")
            self._at_line_start = True

    def parts(self, parts: list[tuple[str, str | None]], sep: str = " · ", base: str = "dim") -> None:
        """One line of (text, style) parts joined by `sep`; parts without a style get `base`."""
        if self._defer(lambda: self.parts(parts, sep, base)):
            return
        line = self.style(sep, base).join(self.style(sanitize(t), s or base) for t, s in parts)
        if self.box_prefix:
            line = self.style(self.box_prefix, "dim") + line
        self.end_reply()
        with self.status.lock:
            self.status.hide()
            self.ensure_newline()
            self.out.write(line + "\n")
            self.out.flush()
            self._track("x\n")
            self._at_line_start = True

    def rows(self, rows: list[list[tuple[str, str | None]]]) -> None:
        """Lines of (text, style) segments, as banner.py lays out the startup printout: each segment sanitised
        (a Marked one taken as it is), styled when there is colour (None is the normal colour, "green+bold" two
        styles), the line's trailing blanks dropped."""
        if self._defer(lambda: self.rows(rows)):
            return
        text = "".join("".join(self.style(clean(t), *(s.split("+") if s else [])) for t, s in r).rstrip() + "\n"
                       for r in rows)
        if not text:
            return
        self.end_reply()
        with self.status.lock:
            self.status.hide()
            self.ensure_newline()
            self.out.write(text)
            self.out.flush()
            self._track(text)
            self._at_line_start = True

    def check(self, ok: bool, text: str, tone: str | None = None) -> None:
        """An indented ✓/✗ line; only the mark is coloured (green/red, or `tone` for a passed check with a
        warning)."""
        if self._defer(lambda: self.check(ok, text, tone)):
            return
        self.end_reply()
        with self.status.lock:
            self.status.hide()
            self.ensure_newline()
            mark = self.style("✓", tone or "green") if ok else self.style("✗", "red")
            if self.box_prefix:  # wrapped like any boxed line, the mark coloured on the first row
                bar = self.style(self.box_prefix, "dim")
                rows = self._box_rows(f"  {'✓' if ok else '✗'} {clean(text)}", _isatty(self.out))
                rows[0] = f"  {mark}{self.style(rows[0][3:])}"
                self.out.write("\n".join(bar + (self.style(r) if i else r) for i, r in enumerate(rows)) + "\n")
            else:  # on a terminal wrapped at word boundaries, later rows under the text after the mark
                rows = self.wrap(text, indent="  x ", hang="    ")
                rows[0] = f"  {mark}{rows[0][3:]}"
                self.out.write(self.style("\n".join(rows)) + "\n")
            self.out.flush()
            self._track("x\n")
            self._at_line_start = True

    def verdict(self, text: str, head: int, tone: str) -> None:
        """The turn's verification line: its first `head` characters (the mark and word, "✓ verified") in `tone`,
        the rest dim. Without colour it is the plain text."""
        if self._defer(lambda: self.verdict(text, head, tone)):
            return
        self.end_reply()
        with self.status.lock:
            self.status.hide()
            self.ensure_newline()
            text = clean(text)
            bar = self.style(self.box_prefix, "dim") if self.box_prefix else ""
            self.out.write(bar + self.style(text[:head], tone) + self.style(text[head:], "dim") + "\n")
            self.out.flush()
            self._track(unmark(text) + "\n")
            self._at_line_start = True

    def fit(self, text: str) -> str:
        """Cut a one-line text to the terminal width (with …) when stdout is a terminal."""
        if not _isatty(self.out):
            return text
        width = shutil.get_terminal_size((80, 24)).columns - 1
        return text if len(text) <= width else text[:max(width - 1, 1)] + "…"

    def wrap(self, text: str, indent: str = "  ", hang: str = "    ", stream: TextIO | None = None) -> list[str]:
        """text as lines no wider than the terminal when stdout (or `stream`) is one: the first behind `indent`,
        the rest (and each further line of text) behind `hang`. Nothing is cut, unlike fit(): for a refusal or
        error that says why and what to do about it. Not a terminal (or a very narrow one): one line per line of
        text."""
        tty = _isatty(self.out if stream is None else stream)
        width = shutil.get_terminal_size((80, 24)).columns - 1 if tty else 0
        out: list[str] = []
        for i, part in enumerate(clean(text).splitlines() or [""]):
            first = indent if i == 0 else hang
            if width < len(hang) + 20:
                out.append(first + part)
                continue
            out.extend(textwrap.wrap(part, width, initial_indent=first, subsequent_indent=hang,
                                     break_on_hyphens=False) or [first.rstrip()])
        return balance(out)

    def paragraph(self, text: str, *styles: str, indent: str = "", hang: str = "  ") -> None:
        """line() for a text that may be longer than the terminal: wrapped at word boundaries (wrap()), the
        first row behind `indent`, later rows behind `hang`. Not a terminal: one line, as line() prints it."""
        self.line(Marked("\n".join(self.wrap(text, indent=indent, hang=hang))), *styles)

    def info(self, text: str) -> None:
        self.line(text, "dim")

    def tool(self, text: str) -> None:
        self.line(f"{call_marker(self.utf8) if self.box_prefix else '●'} {text}", "cyan")

    def model_update(self, text: str) -> None:
        """The model's update on a tool call (toolcalls.UPDATE_PARAM; already one clean line, cut): dim and indented,
        on the line just above that call's own line, behind the batch bar while a batch is open."""
        self.line(f"  {UPDATE_MARK if self.utf8 else UPDATE_MARK_ASCII} {text}", "dim")

    def success(self, text: str) -> None:
        self.line(text, "green")

    def warn(self, text: str) -> None:
        self.line(text, "yellow")

    def note(self, text: str) -> None:
        """A dim line on stderr (--verbose notes about sub-agents), kept apart from the reply on stdout."""
        if self._defer(lambda: self.note(text)):
            return
        with self.status.lock:
            self.status.hide()
            stream = self.err
            if stream is self.out:
                self.ensure_newline()
            colored = self.color and _isatty(stream)
            text = _bar_lines(sanitize(text), self.box_prefix)
            stream.write((dim() + text + RESET if colored else text) + "\n")
            stream.flush()
            if stream is self.out:
                self._track(text + "\n")

    def flush_notices(self) -> None:
        """Print the startup notices collected so far (each as a plain line in its colour) and drop them."""
        startup = self.startup
        if startup is None:
            return
        for n in startup.take_notices():
            self.line(n.text, n.tone)

    def error(self, text: str, *, wrap: bool = False) -> None:
        """A red error on stderr. `wrap`: on a terminal, wrapped at word boundaries with later rows indented
        (wrap()), for a long message such as a failed attestation that the terminal would break mid-word."""
        if self._defer(lambda: self.error(text, wrap=wrap)):
            return
        self.flush_notices()
        self.end_reply()
        with self.status.lock:
            self.status.hide()
            self.ensure_newline()
            stream = self.err
            colored = self.color and getattr(stream, "isatty", lambda: False)()
            if wrap and not self.box_prefix:
                text = "\n".join(self.wrap(text, indent="", hang="  ", stream=stream))
            text = _bar_lines(sanitize(text), self.box_prefix)
            stream.write((STYLES["red"] + text + RESET if colored else text) + "\n")
            stream.flush()
            self._reply_open = False
            if stream is self.out:
                self._blank = False


def _bar_lines(text: str, bar: str) -> str:
    return "\n".join(bar + ln for ln in text.split("\n")) if bar else text


def _isatty(stream) -> bool:
    try:
        return bool(stream.isatty())
    except (AttributeError, ValueError):
        return False

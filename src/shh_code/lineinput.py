"""Reading the REPL prompt: readline-safe prompts and multi-line messages.

Prompts. readline counts every byte of the prompt as a column unless invisible parts are wrapped in
\\001 ... \\002. A coloured prompt that is not wrapped makes GNU readline think the prompt is wider than it
is, so once the typed text wraps past the terminal width the redraw lands a row off and erases the row
above. rl_safe() wraps every colour code for GNU readline. libedit (the readline that macOS Pythons ship)
handles \\001/\\002 differently from version to version, so under libedit prompts lose their colour
instead. Without any readline module input() writes the prompt once and never redraws it, so colour is
harmless there.

Multi-line messages (read_message):
- a paste is one message. GNU readline does this itself with bracketed paste (setup_readline() turns it on;
  readline switches the terminal mode on and off around each prompt, also on Ctrl-C), so the pasted block,
  newlines included, comes back from a single input(). Where bracketed paste is not available (libedit, no
  readline, a terminal without it) a paste shows up as lines that are already waiting on stdin the moment
  the first one is read: those lines are read with the continuation prompt and joined, and the message is
  sent by the first Enter the user presses themselves.
- a typed line that ends in a backslash continues on the next line (the backslash is dropped). Only the end
  of the line counts: readline hands over the whole line at Enter, not where the cursor was, so the
  prompt_toolkit prompt's mid-line form (a backslash before the cursor breaks the line there) is not
  available here.
- Ctrl-C anywhere discards the whole message; Ctrl-D at a continuation prompt sends what is there.
"""
from __future__ import annotations

import os
import re
import select
import sys
import time
from collections.abc import Callable

GNU, LIBEDIT, PLAIN = "gnu", "libedit", "plain"
CONTINUATION = "… "
# a line that comes back from input() faster than this after the prompt was shown was pasted, not typed
PASTE_GAP = 0.1

_SGR = re.compile(r"\x1b\[[0-9;]*m")


def readline_kind() -> str:
    """Which line editor input() goes through: input() only uses readline once the module is imported."""
    rl = sys.modules.get("readline")
    if rl is None:
        return PLAIN
    if getattr(rl, "backend", None) == "editline" or "libedit" in (rl.__doc__ or ""):
        return LIBEDIT
    return GNU


def rl_safe(prompt: str, kind: str | None = None) -> str:
    """The prompt as input() should get it: colour codes wrapped for GNU readline, dropped under libedit."""
    kind = kind or readline_kind()
    if kind == GNU:
        return _SGR.sub(lambda m: f"\001{m.group()}\002", prompt)
    if kind == LIBEDIT:
        return _SGR.sub("", prompt)
    return prompt


def prompt_input(prompt: str = "") -> str:
    """input() with a readline-safe prompt; the default input function for every interactive question.
    A question reads only what is typed after it appears: keys already waiting on the terminal are taken off
    first (during a turn the Esc watcher keeps them as type-ahead, see escwatch.EscWatcher.drain; otherwise
    they are discarded), and the type-ahead queued with set_prefill() is left for the main prompt
    (main_input). While a turn is being watched for Esc, the watcher lets go of the terminal for the length
    of the question."""
    from . import escwatch

    with escwatch.paused():
        discard_pending()
        return input(rl_safe(prompt))


def main_input(prompt: str = "") -> str:
    """The REPL's main prompt on readline: like prompt_input, but the line starts with the text queued with
    set_prefill() (what was typed during the turn), and keys already waiting are kept: they are the rest of
    a paste, or the user typing ahead into this very prompt."""
    from . import escwatch

    with escwatch.paused():
        _arm_prefill()
        return input(rl_safe(prompt))


def discard_pending(stdin=None) -> None:
    """Throw away input already waiting on a terminal stdin (TCIFLUSH); nothing happens without a terminal."""
    stdin = stdin or sys.stdin
    try:
        fd = stdin.fileno()
        if not os.isatty(fd):
            return
        import termios

        termios.tcflush(fd, termios.TCIFLUSH)
    except Exception:  # noqa: BLE001 - no terminal, no termios, a closed stream: nothing to discard
        pass


_prefill = ""


_external_prefill = False  # the main prompt is prompt_toolkit's (ptkinput.py), which takes the text itself
_history_clearers: list[Callable[[], None]] = []


def use_external_prefill(on: bool) -> None:
    """Hand type-ahead to the main prompt through take_prefill() rather than to the next readline input()
    (prompt_toolkit's prompt, ptkinput.PromptReader, sets it as its default text)."""
    global _external_prefill, _prefill
    _external_prefill = on
    _prefill = ""


def prefill_is_external() -> bool:
    """Whether the type-ahead goes to the prompt_toolkit prompt (which takes newlines) rather than readline."""
    return _external_prefill


def take_prefill() -> str:
    """The queued type-ahead, once (for an external prompt; see use_external_prefill)."""
    global _prefill
    text, _prefill = _prefill, ""
    return text


def register_history_clearer(fn: Callable[[], None]) -> None:
    """clear_history() also calls `fn` (the prompt_toolkit prompt's in-memory history)."""
    _history_clearers.append(fn)


def detach_external() -> None:
    """Back to readline alone: no external prefill, no extra history to clear (when the REPL ends)."""
    use_external_prefill(False)
    _history_clearers.clear()


def can_prefill() -> bool:
    """Whether the readline in use can put text on the next prompt (GNU readline and most libedit builds
    have the pre-input hook; without readline there is no line to put it on). Always, while the main prompt
    is prompt_toolkit's."""
    if _external_prefill:
        return True
    rl = sys.modules.get("readline")
    return rl is not None and hasattr(rl, "insert_text") and (
        hasattr(rl, "set_pre_input_hook") or hasattr(rl, "set_startup_hook"))


def set_prefill(text: str) -> bool:
    """Start the next prompt_input() line with `text` (what was typed during a turn). False, and nothing
    queued, where the readline in use cannot do that."""
    global _prefill
    if not text or not can_prefill():
        _prefill = ""
        return False
    _prefill = text
    return True


def _arm_prefill() -> None:
    global _prefill
    if _external_prefill:
        return  # kept for the main prompt; a question asked first does not take it
    text, _prefill = _prefill, ""
    rl = sys.modules.get("readline")
    if not text or rl is None:
        return
    setter = getattr(rl, "set_pre_input_hook", None)
    redisplay = setter is not None
    setter = setter or getattr(rl, "set_startup_hook", None)
    if setter is None:
        return

    def hook() -> None:
        try:
            rl.insert_text(text)
            if redisplay:
                rl.redisplay()
        finally:
            setter(None)

    setter(hook)


def _no_history_hook() -> None:
    """Stands in for site.py's interactive hook, which would load ~/.python_history and write readline's
    history there at exit (it runs if Python drops into its own REPL afterwards, as with python -i)."""


def setup_readline(completer: Callable[[str, int], str | None] | None = None) -> str:
    """Import readline for input() (line editing and in-memory history) and, for GNU readline, turn on
    bracketed paste, which CPython switches off by default. Returns the kind of line editor in use.

    The history stays in memory only: nothing here or anywhere else reads or writes a history file, and
    Python's own interactive hook (site.py's ~/.python_history writer) is replaced by a no-op, so even
    `python -i` cannot save the prompts typed here. clear_history() empties it on /clear and at exit.

    `completer` (ptkinput.readline_completer) makes Tab complete "/" commands; words are split on blanks
    only, so the "/" and the "-" of "--session-only" are part of the word."""
    try:
        import readline
    except ImportError:
        return PLAIN
    try:
        sys.__interactivehook__ = _no_history_hook
    except Exception:  # noqa: BLE001 - never stop the REPL over this
        pass
    kind = readline_kind()
    if kind == GNU:
        try:
            readline.parse_and_bind("set enable-bracketed-paste on")
        except Exception:  # noqa: BLE001 - an old readline without the variable just ignores it
            pass
    if completer is not None:
        try:
            readline.set_completer(completer)
            readline.set_completer_delims(" \t\n")
            readline.parse_and_bind("bind ^I rl_complete" if kind == LIBEDIT else "tab: complete")
        except Exception:  # noqa: BLE001 - no Tab completion is no reason to stop
            pass
    return kind


def clear_history() -> None:
    """Forget the prompts readline remembers for Up-arrow recall (on /clear and when the REPL ends). Does
    nothing when readline was never imported or has no clear_history (some libedit builds)."""
    for fn in list(_history_clearers):
        try:
            fn()
        except Exception:  # noqa: BLE001
            pass
    rl = sys.modules.get("readline")
    clear = getattr(rl, "clear_history", None) if rl is not None else None
    if clear is None:
        return
    try:
        clear()
    except Exception:  # noqa: BLE001 - a line editor quirk must not break /clear or exit
        pass


def stdin_pending() -> bool:
    """True if more input is already waiting on stdin (the rest of a paste)."""
    try:
        return bool(select.select([sys.stdin], [], [], 0)[0])
    except (OSError, ValueError, TypeError):
        return False


def read_message(input_fn: Callable[[str], str], prompt: str, continuation: str = CONTINUATION, *,
                 pending: Callable[[], bool] | None = None,
                 clock: Callable[[], float] = time.monotonic) -> str:
    """Read one message, which may span several lines (see the module docstring); newlines are kept.

    `pending` says whether more input is already waiting (None: no paste detection, as for piped input).
    EOFError and KeyboardInterrupt from the first prompt propagate; Ctrl-C at a continuation prompt
    propagates too (the message is dropped), Ctrl-D there ends the message."""
    lines = [_normalise(input_fn(prompt))]
    pasting = pending is not None and pending()
    while pasting or lines[-1].endswith("\\"):
        if not pasting:
            lines[-1] = lines[-1][:-1]
        started = clock()
        try:
            line = _normalise(input_fn(continuation))
        except EOFError:
            break
        if not pasting:
            lines.append(line)
            pasting = pending is not None and pending()
        elif clock() - started < PASTE_GAP:
            lines.append(line)  # still the paste, blank lines included
        else:
            # the user's own Enter after the paste: it sends the message, unless they asked to go on
            if line:
                lines.append(line)
            pasting = False
            if not line.endswith("\\"):
                break
    return "\n".join(lines)


def _normalise(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")

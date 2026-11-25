"""Playback keys for a reply being spoken: the one place the key readers ask what a key means.

While voice is speaking a reply, a few keys control it, but only while the input line is empty, so typing a
message is never disturbed (once a non-control character has been typed, every key does what it always did):

  Space   pause / resume          Right   skip to the next sentence     +  faster (0.1 steps, up to 2.0)
  Esc     stop speaking            Left    say this sentence again       -  slower (down to 0.5)

Two readers use this: the Esc watcher while a turn runs (escwatch.py; "empty" means nothing typed ahead yet)
and the prompt_toolkit main prompt afterwards (ptkinput.py; "empty" means the edit buffer is). Esc during a
turn keeps its old meaning there: it interrupts the turn, which stops speech too. The readline fallback has
no key hooks at its prompt, so there only the /commands (and Enter or Ctrl-C to stop) work.

voice.session.VoiceMode installs itself here when voice is on (install()); the readers never import the voice
package. notify() tells the prompt to redraw its speech status row.
"""
from __future__ import annotations

import weakref
from collections.abc import Callable
from typing import Any, Protocol

PAUSE, NEXT, REPEAT, FASTER, SLOWER, STOP = "pause", "next", "repeat", "faster", "slower", "stop"
TEXT_KEYS = {" ": PAUSE, "+": FASTER, "-": SLOWER}
SEQ_KEYS = {b"\x1b[C": NEXT, b"\x1bOC": NEXT, b"\x1b[D": REPEAT, b"\x1bOD": REPEAT}


class Controls(Protocol):
    def active(self) -> bool:
        """True while a reply is being spoken (or is paused): only then do the keys mean anything."""

    def key(self, name: str) -> bool:
        """Do what key `name` means; True if it was taken."""

    def status_text(self, utf8: bool = True) -> str:
        """The one-line speech status ("" when nothing is being spoken)."""


_current: Controls | None = None
_listeners: list[Any] = []  # weak references, so a prompt that is gone is not kept alive


def install(controls: Controls | None) -> None:
    global _current
    _current = controls
    notify()


def current() -> Controls | None:
    return _current


def active() -> bool:
    c = _current
    try:
        return c is not None and c.active()
    except Exception:  # noqa: BLE001 - a key reader must never break
        return False


def press(name: str) -> bool:
    """Key `name` pressed on an empty input line: True if speech took it (the reader then drops the key)."""
    c = _current
    if c is None or not active():
        return False
    try:
        return bool(c.key(name))
    except Exception:  # noqa: BLE001
        return False


def press_text(ch: str) -> bool:
    name = TEXT_KEYS.get(ch)
    return name is not None and press(name)


def press_seq(seq: bytes) -> bool:
    name = SEQ_KEYS.get(seq)
    return name is not None and press(name)


def status_text(utf8: bool = True) -> str:
    c = _current
    if c is None:
        return ""
    try:
        return c.status_text(utf8)
    except Exception:  # noqa: BLE001
        return ""


def _ref(fn: Callable[[], None]):
    return weakref.WeakMethod(fn) if hasattr(fn, "__self__") else (lambda: fn)


def add_listener(fn: Callable[[], None]) -> None:
    remove_listener(fn)
    _listeners.append(_ref(fn))


def remove_listener(fn: Callable[[], None]) -> None:
    _listeners[:] = [r for r in _listeners if r() is not None and r() != fn]


def notify() -> None:
    """What the speech status shows has changed (any thread)."""
    for ref in list(_listeners):
        fn = ref()
        if fn is None:
            continue
        try:
            fn()
        except Exception:  # noqa: BLE001
            pass

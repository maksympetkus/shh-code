"""Messages typed while a turn runs: queued, then handed to the model at the next safe point.

The Esc watcher (escwatch.py) already reads the keyboard while a turn runs. With a queue attached, Enter there no
longer turns into a space: it puts the line typed so far (the draft) on this queue. Up-arrow on an empty draft
takes the last queued entry back into the draft to edit, Ctrl-U on an empty draft removes the last entry (on a
draft it clears the draft, as before), and Ctrl-X clears the queue.

On screen (live_lines, drawn by status.StatusLine under the status line or the sub-agent rows, in the same write):
every queued entry on a dim row of its own, oldest first, then an input row that looks like the idle prompt
("› " and the draft; StatusLine shows the cursor at its end, where the typing goes):

    ⠋ Waiting for response… 12s · esc to interrupt
      queued › fix the failing test too
      queued › and update the docs ⏎ both files
    › also che

Rows are cut to the width with "…" (the input row keeps the end of the draft, where the typing is), line breaks
show as "⏎", and at most MAX_SHOWN rows of queue show, the oldest folded into "+N more". The rows go as soon as
a question takes the terminal (the watcher is paused then) and when the turn ends.

Delivery (Agent.deliver_queued, cli._repl_loop):
- plain messages go to the model at the next safe point: after a tool round's results are in the history and
  before the next request, so the model sees them without the turn being restarted. All the messages waiting at
  that point go as ONE user message, in the order typed, numbered when there are several, under a short head
  that says they were typed while the model was working (SENT_HEAD; the code-mode system prompt says what to do
  with them). A turn that ends with no further round leaves them for the REPL, which sends them, the same way,
  as the next turn.
- commands (a "/" command, a "!" shell line, a "#" memory) are never sent to the model mid-turn: the REPL runs
  them after the turn, in the order typed and before any leftover messages, so a "!" command's output goes with
  them. A queued /exit ends the session there; whatever was queued after it is shown as not sent.
- after Ctrl-C, Esc, a denial or any other stop that is not a normal end, nothing queued is sent or run: the
  queue and the draft go into the next prompt's buffer, to edit or send.

Queued text never answers a question: a prompt never reads this queue, and the watcher drains the keys typed
before a prompt appears into the draft (escwatch.EscWatcher.paused, ask).
"""
from __future__ import annotations

import collections
import threading
from collections.abc import Callable

from .activity import cells, cut, dim, fold_ascii

MAX_ENTRIES = 50
MAX_SHOWN = 5  # queue rows on screen at most; with more, the first says how many older ones are left out
PROMPT, PROMPT_ASCII = "›", ">"  # the idle prompt's marker (cli._repl_loop), so the input row looks like it
BREAK, BREAK_ASCII = " ⏎ ", " | "  # a line break inside a queued message or the draft
BOLD, RESET = "\033[1m", "\033[0m"
SENT_HEAD = "[Sent while you were working]"
SENT_HEAD_MANY = "[Sent while you were working: {n} messages, in the order typed]"


def looks_like_command(text: str) -> bool:
    """The default split (cli._is_command is the REPL's own): single-line "/", "!" or "#" text is a command."""
    return "\n" not in text and text.startswith(("/", "!", "#"))


def delivery_text(messages: list[str]) -> str:
    """One user message for the model holding every queued message, in order and kept apart."""
    if len(messages) == 1:
        return f"{SENT_HEAD}\n{messages[0]}"
    body = "\n\n".join(f"[{i}] {m}" for i, m in enumerate(messages, 1))
    return f"{SENT_HEAD_MANY.format(n=len(messages))}\n\n{body}"


def shown_text(messages: list[str]) -> str:
    """What the screen shows of a delivery (ui.user_message): the messages as typed, a blank line between them,
    without the head and numbers the model gets (delivery_text), so the scrollback reads like any message."""
    return "\n\n".join(messages)


def one_line(text: str, utf8: bool = True) -> str:
    """`text` on one row: line breaks shown as BREAK, tabs as a space, other control characters dropped."""
    rows = text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ").split("\n")
    flat = (BREAK if utf8 else BREAK_ASCII).join(rows)
    flat = "".join(ch for ch in flat if not (ord(ch) < 0x20 or 0x7F <= ord(ch) < 0xA0))
    return flat if utf8 else fold_ascii(flat)


def live_lines(queued: list[str], draft: str, width: int, *, utf8: bool = True, color: bool = True,
               cap: int = MAX_SHOWN) -> list[str]:
    """The rows under the status line while a turn runs: one dim "  queued › <entry>" row per queued entry,
    oldest first (past `cap` rows the oldest fold into "  queued · +N more"), then the input row, "› <draft>".
    Every row fits in `width` cells; the input row keeps the end of a long draft."""
    width = max(width, 1)
    more, sep = ("…", " · ") if utf8 else ("...", " - ")
    mark = PROMPT if utf8 else PROMPT_ASCII
    shade = dim() if color else ""
    end = RESET if color else ""
    rows = []
    shown = queued if len(queued) <= cap else queued[len(queued) - max(cap - 1, 0):]
    if len(shown) < len(queued):
        rows.append(shade + cut(f"  queued{sep}+{len(queued) - len(shown)} more", width, more) + end)
    for entry in shown:
        rows.append(shade + cut(f"  queued {mark} {one_line(entry.strip(), utf8)}", width, more) + end)
    text = one_line(draft, utf8)
    room = width - cells(mark) - 1
    if room <= 0:
        text = ""
    elif cells(text) > room:  # the end of the draft is where the typing is
        tail, used = [], cells(more)
        for ch in reversed(text):
            if used + cells(ch) > room:
                break
            tail.append(ch)
            used += cells(ch)
        text = (more + "".join(reversed(tail))) if room > cells(more) else ""
    head = (BOLD + mark + RESET) if color else mark
    # "› " even with nothing typed, so the cursor goes after the space, as at the prompt (unless it is too narrow)
    rows.append(head + f" {text}" if room >= 0 else head)
    return rows


class MessageQueue:
    """The entries typed while a turn runs, oldest first. Thread-safe: the watcher thread adds, the main thread
    takes."""

    def __init__(self, is_command: Callable[[str], bool] = looks_like_command, limit: int = MAX_ENTRIES) -> None:
        self.is_command = is_command
        self.limit = limit
        self._lock = threading.Lock()
        self._items: list[str] = []
        # what the REPL took off the queue after a turn and has still to run (cli._repl_loop, main thread only);
        # a stop part way through puts it back on the prompt with the rest (cli._keep_typeahead)
        self.backlog: collections.deque[str] = collections.deque()

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def entries(self) -> list[str]:
        with self._lock:
            return list(self._items)

    def add(self, text: str) -> bool:
        text = text.strip()
        with self._lock:
            if not text or len(self._items) >= self.limit:
                return False
            self._items.append(text)
            return True

    def pop_last(self) -> str | None:
        with self._lock:
            return self._items.pop() if self._items else None

    def clear(self) -> int:
        with self._lock:
            n = len(self._items)
            self._items.clear()
            return n

    def take_messages(self) -> list[str]:
        """The plain messages, removed; commands stay queued for after the turn."""
        with self._lock:
            messages = [t for t in self._items if not self.is_command(t)]
            self._items = [t for t in self._items if self.is_command(t)]
            return messages

    def take_all(self) -> list[str]:
        with self._lock:
            items, self._items = self._items, []
            return items

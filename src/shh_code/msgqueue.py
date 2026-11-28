"""Messages typed while a turn runs: queued, then handed to the model at the next safe point.

The Esc watcher (escwatch.py) already reads the keyboard while a turn runs. With a queue attached, Enter there no
longer turns into a space: it puts the line typed so far (the draft) on this queue. Up-arrow on an empty draft
takes the last queued entry back into the draft to edit (Ctrl-U then removes it), and Ctrl-X clears the queue.
The status line shows the draft and the queue dimmed ("queued · 2: <first line…>").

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

MAX_ENTRIES = 50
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


def first_line(text: str, limit: int = 40) -> str:
    line = text.strip().split("\n", 1)[0]
    more = "\n" in text.strip() or len(line) > limit
    return (line[:limit].rstrip() + "…") if more else line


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

    def segment(self, utf8: bool = True) -> str:
        """The status-line text: "queued · 2: <first line of the last entry…>" ("" when empty)."""
        items = self.entries()
        if not items:
            return ""
        sep = " · " if utf8 else " - "
        text = first_line(items[-1])
        if not utf8:
            text = text.replace("…", "...")
        return f"queued{sep}{len(items)}: {text}"

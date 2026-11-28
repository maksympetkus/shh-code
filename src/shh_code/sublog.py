"""An opt-in log of sub-agent lifecycle events, for finding out why a sub-agent's report did not reach its parent.

Set SHH_CODE_SUBAGENT_LOG to a file path and every sub-agent appends JSON lines to it: when it starts, each verified
reply (finish_reason, how many characters of text and of reasoning, how many tool calls), the extra request for a
report when it ended without one, and how it ended (status, report length, the class of an error). Never any text
of a prompt, reply, report or error message, and never a key: only labels, counts, statuses and class names. The
file is created 0600 and only ever appended to; a log that cannot be written is skipped without a word, because it
must never change what a run does.
"""
from __future__ import annotations

import json
import os
import threading
import time

ENV = "SHH_CODE_SUBAGENT_LOG"
_lock = threading.Lock()


def log(event: str, label: str, **fields: object) -> None:
    """Append one event (fields: numbers, short fixed words, class names; never model or user text)."""
    path = os.environ.get(ENV)
    if not path:
        return
    record = {"time": round(time.time(), 3), "event": event, "agent": label, **fields}
    try:
        line = json.dumps(record, ensure_ascii=True) + "\n"
        with _lock:
            fd = os.open(os.path.expanduser(path), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            try:
                os.write(fd, line.encode())
            finally:
                os.close(fd)
    except (OSError, TypeError, ValueError):
        pass

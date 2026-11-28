"""How the todo list (safetools.TodoList, set by the TodoWrite tool) shows while a turn runs.

Status line: a segment with the step in hand, the next one, the turn's time and its call count, widest
variant first so a narrow terminal keeps the most useful part:

    ▸ 3/6 Fix the parser edge cases · next: run the test suite · 4m 12s · 23 calls

Without a todo list, a long turn (FALLBACK_CALLS calls or FALLBACK_SECS seconds) gets a fallback worked out
here from the last call, never from an extra request to the model: "4m 12s · 23 calls · editing parser.py".

Scrollback: a dim checklist printed only when the list changed. The whole list is printed when it is first
set, when its steps change (added, removed, reworded, reordered) and when every step is finished; a change of
status alone (a step finished, the next one started) prints one line, and a new "now" note one line too.
Every text in here came from the model, so it goes through clean_todo_text (no escapes, one line) and the UI's
sanitize before it reaches the terminal.
"""
from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

from .safetools import TodoList, clean_todo_text
from .timing import fmt_elapsed

FALLBACK_CALLS = 8
FALLBACK_SECS = 60.0
TITLE_ROOM = (48, 28, 16)  # the step's text in the status line, by variant

Part = tuple[str, str | None]
State = tuple[tuple[tuple[str, str], ...], str]

_MARKS = {"completed": ("✓", "x"), "in_progress": ("▸", ">"), "pending": ("·", "."), "dropped": ("×", "-")}


def mark(status: str, utf8: bool) -> str:
    glyphs = _MARKS.get(status, ("?", "?"))
    return glyphs[0] if utf8 else glyphs[1]


def _short(text: str, room: int, utf8: bool) -> str:
    return text if len(text) <= room else text[:room - 1].rstrip() + ("…" if utf8 else ".")


def _counts(elapsed: float | None, calls: int) -> list[str]:
    out = [fmt_elapsed(elapsed)] if elapsed is not None else []
    return out + ([f"{calls} call{'s' if calls != 1 else ''}"] if calls else [])


def status_variants(todos: TodoList, elapsed: float | None, calls: int, last: str = "",
                    utf8: bool = True) -> list[list[Part]]:
    """The status-line segment (status.Segment): variants widest first, [] when there is nothing to show."""
    pos = todos.position()
    counts = _counts(elapsed, calls)
    if pos is None:
        long_turn = calls >= FALLBACK_CALLS or (elapsed is not None and elapsed >= FALLBACK_SECS)
        if not long_turn:
            return []
        full = " · ".join(counts + ([last] if last else []))
        variants = [full, " · ".join(counts), counts[-1] if counts else ""]
    else:
        n, total, title, nxt = pos
        head = f"{mark('in_progress', utf8)} {n}/{total}"
        if todos.done():
            head = f"{mark('completed', utf8)} {total}/{total}"
        variants = []
        for i, room in enumerate(TITLE_ROOM):
            text = f"{head} {_short(title, room, utf8)}"
            if i == 0 and nxt:
                text += f" · next: {_short(nxt, 32, utf8)}"
            variants.append(" · ".join([text, *counts]))
        variants += [" · ".join([head, *counts]), head]
    seen: list[str] = []
    for v in variants:
        if v and v not in seen:
            seen.append(v)
    return [[(v, None)] for v in seen]


def checklist(todos: TodoList, shown: State | None, utf8: bool = True) -> list[str]:
    """The lines to print for the list as it is now, given the state last printed (None: nothing yet); [] when
    nothing changed. The caller prints them dim and remembers todos.state()."""
    state = todos.state()
    if state == shown:
        return []
    items, now = state
    old_items, old_now = shown if shown is not None else ((), "")
    if not items:
        return ["todos cleared"] if old_items else []
    titles, old_titles = [c for c, _ in items], [c for c, _ in old_items]
    pos = todos.position()
    where = f"{pos[0]}/{pos[1]}" if pos else ""
    if titles != old_titles or todos.done():
        done = sum(1 for _, s in items if s == "completed")
        head = f"todos · {done}/{len(items)} done" if todos.done() else f"todos · {where}"
        lines = [head if utf8 else head.replace("·", "-")]
        lines += [f"  {mark(s, utf8)} {c}" for c, s in items]
        if now:
            lines.append(f"  now: {now}")
        return lines
    lines = []
    if items != old_items:
        old = dict(old_items)
        finished = [c for c, s in items if s in ("completed", "dropped") and old.get(c) != s]
        parts = [f"{mark(dict(items)[c], utf8)} {c}" for c in finished]
        if pos is not None and dict(items).get(pos[2]) == "in_progress":
            parts.append(f"{mark('in_progress', utf8)} {where} {pos[2]}")
        lines.append((" · " if utf8 else " - ").join(parts) or f"todos · {where}")
    if now and now != old_now:
        lines.append(f"  now: {now}")
    return lines


_VERBS = {"Read": "reading", "Write": "writing", "Edit": "editing", "MultiEdit": "editing", "LS": "listing",
          "FileInfo": "checking", "Diff": "comparing", "Data": "querying"}


def doing(name: str, args: Any) -> str:
    """A few words on what a call does ("editing parser.py", "running pytest -q"), for the fallback line."""
    a = args if isinstance(args, dict) else {}

    def arg(*keys: str) -> str:
        for k in keys:
            v = a.get(k)
            if isinstance(v, str) and v.strip():
                return v
        return ""

    if name in _VERBS:
        path = arg("path", "file_path", "a")
        base = os.path.basename(path.rstrip("/")) or path
        text = f"{_VERBS[name]} {base}" if base else _VERBS[name]
    elif name == "Bash":
        text = f"running {arg('command')}".rstrip()
    elif name == "Grep":
        text = f"searching for {arg('pattern')}".rstrip()
    elif name == "Glob":
        text = f"finding {arg('pattern')}".rstrip()
    elif name == "Git":
        text = f"git {arg('subcommand', 'command')}".rstrip()
    elif name == "Agent":
        text = "running sub-agents"
    elif name == "Steps":
        text = "running steps"
    elif name in ("WebSearch", "WebFetch"):
        text = "searching the web" if name == "WebSearch" else "fetching a page"
    else:
        text = name
    return clean_todo_text(text, 40)


def todo_calls(calls: Sequence[Any], name: str = "TodoWrite") -> int:
    return sum(1 for c in calls if c is not None and getattr(c, "name", None) == name)

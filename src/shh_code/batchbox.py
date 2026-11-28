"""How a batch of tool calls (two or more calls in one reply) is drawn: a start line, every line of its calls
behind a bar, and an end line with what became of each call. On a UTF-8 terminal (the same test the status
line uses, status._utf8) the box is drawn with box-drawing characters:

    ╭─ batch · 3 calls · 2 in parallel
    │  ▸ Read a.py
    │    ...
    │  ▸ Write b.py
    │    The user denied Write. ...
    ╰─ done · 1 ok · 1 denied · 1 skipped · 2.4s

and otherwise in ASCII:

    +- batch: 3 calls (2 run in parallel)
    | ● Read a.py
    |   ...
    +- batch done: 1 ok, 1 denied, 1 skipped in 2.4s

Inside a UTF-8 box a call starts with "▸" instead of the usual "●", and the bar is three cells wide, so a
call's own lines (indented by two under its marker) line up under its text. The frame glyphs (FRAME) are all
single-width: none of them is East Asian wide, and none is a block or shade character; ╭ ─ │ ╰ and · are East
Asian "ambiguous", as are the "●" and "·" the rest of the UI already uses. The UI draws the frame glyphs dim and
the text after them in the normal colour (split_frame). A single call is drawn as before, without a box. The
live view (agent.py, ui.py, subagent.py) and `shh-code sessions show` (session_cli.py) use the same lines and
the same outcome rules, so the counts match.

Outcomes: "ok"; "cut" (a sub-agent whose report hit max_tokens even after it was asked to continue; the report came
back, marked as cut); "denied" (by the user or a rule); "failed" (the call ran, or was refused, and returned an
error); "stopped" (cut off by Esc/Ctrl-C, or not run because the turn stopped); "skipped" (not run because an
earlier call of the turn was denied, or because an earlier step of a Steps call failed). A batch cut off by
Esc/Ctrl-C (or by a failed verification or a refused request) ends with "stopped" and counts every call it did not
finish as stopped.

The steps of a Steps call (agent._run_steps) count as calls of the batch: a reply with one Steps call of three
steps is drawn with "steps · 3" (ASCII "steps: 3 calls in order") as its start line and each step's number in
front of its call ("▸ 2/3 Bash ..."). `sessions show` draws a Steps call as the one call it is in the history.
"""
from __future__ import annotations

from .timing import fmt_secs

BAR = "| "  # ASCII
CORNER = "+- "
UTF8_BAR = "│  "
UTF8_START = "╭─ "
UTF8_END = "╰─ "
UTF8_CALL = "▸"  # in front of a call inside a UTF-8 box, where "●" goes elsewhere
UTF8_SEP = " · "
FRAME = "╭─│╰▸·"  # every non-ASCII character the box adds
OUTCOMES = ("ok", "cut", "denied", "failed", "stopped", "skipped")

# the texts of the error results the agent gives calls that were cut off or never started because the turn stopped
STOPPED_TEXTS = ("interrupted by the user", "not run:", "cancelled", "stopped:")
# how the result of a step that was not run starts (agent._run_steps): "not run: step 2 failed (...)"
STEP_NOT_RUN = "not run: step"
# what agent._status_text puts in front of a stored native result that did not succeed; "ok" and "skipped"
# results are stored bare, so a successful result that happens to start with "[INFO] " stays a success
STORED_PREFIXES = ("[error] ", "[denied] ", "[cut] ")


def outcome(status: str, text: str) -> str:
    """One of OUTCOMES for a call's (status, result text). A native result as stored in the history ("[denied]
    The user denied Write..." for status "native") works too: its status is read off the text."""
    text = text if isinstance(text, str) else ""
    if status == "native":
        status = "ok"
        if text.startswith(STORED_PREFIXES):
            status, text = text[1:text.index("] ")], text[text.index("] ") + 2:]
        elif text.startswith("skipped:"):
            status = "skipped"
    if status in ("ok", "cut", "denied", "skipped"):
        return status
    if text.startswith(STOPPED_TEXTS):
        return "stopped"
    return "failed"


def bar(utf8: bool) -> str:
    """The bar in front of every line inside a box."""
    return UTF8_BAR if utf8 else BAR


def call_marker(utf8: bool) -> str:
    """What starts a tool call's line inside a box."""
    return UTF8_CALL if utf8 else "●"


def split_frame(line: str) -> tuple[str, str]:
    """(frame glyphs, text) of a start or end line, so the glyphs can be drawn dim and the text not."""
    for corner in (UTF8_START, UTF8_END, CORNER):
        if line.startswith(corner):
            return corner, line[len(corner):]
    return "", line


def start_line(n: int, parallel: int = 0, *, utf8: bool = False, ordered: int = 0) -> str:
    """'╭─ batch · 3 calls · 2 in parallel'; `ordered`: how many of the n are steps of a Steps call (agent._run_steps),
    drawn 'steps · 3' when all of them are."""
    if ordered and ordered >= n:
        return f"{UTF8_START}steps{UTF8_SEP}{n}" if utf8 else f"{CORNER}steps: {n} calls in order"
    if utf8:
        return (f"{UTF8_START}batch{UTF8_SEP}{n} calls" + (f"{UTF8_SEP}{parallel} in parallel" if parallel >= 2 else "")
                + (f"{UTF8_SEP}{ordered} in order" if ordered else ""))
    extra = [f"{parallel} run in parallel"] * (parallel >= 2) + [f"{ordered} in order"] * bool(ordered)
    return f"{CORNER}batch: {n} calls" + (f" ({', '.join(extra)})" if extra else "")


def end_line(counts: dict[str, int], total: int, *, stopped: bool, secs: float | None = None,
             utf8: bool = False) -> str:
    """'╰─ done · 2 ok · 1 denied · 2.4s' (ASCII: '+- batch done: 2 ok, 1 denied in 2.4s'). With stopped=True,
    calls not counted yet are counted as stopped."""
    counts = dict(counts)
    if stopped:
        counts["stopped"] = counts.get("stopped", 0) + max(0, total - sum(counts.values()))
    parts = [f"{counts[k]} {k}" for k in OUTCOMES if counts.get(k)] or ["nothing run"]
    word = "stopped" if stopped else "done"
    if utf8:
        return UTF8_END + UTF8_SEP.join([word, *parts] + ([fmt_secs(secs)] if secs is not None else []))
    line = f"{CORNER}batch {word}: " + ", ".join(parts)
    return line + (f" in {fmt_secs(secs)}" if secs is not None else "")


class BatchBox:
    """The counts of one batch as its calls end."""

    def __init__(self, total: int, started: float | None = None, *, utf8: bool = False) -> None:
        self.total = total
        self.started = started
        self.utf8 = utf8
        self.counts: dict[str, int] = {}

    def add(self, status: str, text: str) -> None:
        kind = outcome(status, text)
        self.counts[kind] = self.counts.get(kind, 0) + 1

    def end(self, *, stopped: bool, now: float | None = None) -> str:
        secs = None if now is None or self.started is None else now - self.started
        return end_line(self.counts, self.total, stopped=stopped, secs=secs, utf8=self.utf8)

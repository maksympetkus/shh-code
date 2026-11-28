"""Compaction: replace older history with a summary written by the current model inside its enclave.

/compact and auto-compaction (Agent._auto_compact, before a request once the context passes the threshold)
both end up in compact(). The summary is an ordinary chat request through the agent's backend, so its reply
is verified exactly like any other (strict per-response checks); a failed check is a hard stop and leaves
the history as it was, as do Ctrl-C and a backend error.

Which messages are kept (choose_cut): the last KEEP_TURNS user turns with all their tool exchanges, else
the last one, else (one long turn) everything from the second-to-last or the last assistant message of the
current turn on. A cut is only ever made right before a user message that starts a turn or right before an
assistant message, so a tool call is never separated from its result. The first candidate whose kept part
is small enough wins; with fewer than two messages to summarise there is nothing to do ("skipped").

The new history is [system prompt, summary message, *kept]. The summary message is a user message that
starts with the same <context> block as a first user message (date, project instructions, the index of saved
memories as it is now), then the labelled summary and the open todo list. The project instructions are read again
from disk for it (Agent.reload_instructions, the startup loader and rules), so edits to AGENTS.md, SHH.md and
SHH.local.md made during the session apply from the compaction on; they go in verbatim, ahead of the summary and
once only: the summary request leaves out the old <context> block (strip_context), so the model neither sees the
old copy nor restates it. The system prompt holds no instructions and stays byte-identical; the prompt cache
starts again at the summary message anyway, so the reload costs nothing extra. When the cut is at a turn's user message,
that message's text is carried over verbatim at the end of the summary message, so user and assistant messages keep
alternating.

The summary request (INSTRUCTION) asks for a fixed "Working state" section first (goal, files in play, the last
command with its exit code and key output verbatim, done, not done, next step), then the free-form summary. After
the model's summary, shh-code adds a file ledger it builds itself from the tool calls being replaced (build_ledger):
every file read, created, overwritten, edited or deleted (Write, Edit, MultiEdit, Read, plain Bash commands such as
rm, mv, cp, touch, sed -i and redirection, and the files a sub-agent reported changing), most recent first, capped at
LEDGER_CAP entries with a count of the rest, the last single Edit's line range, and a flag on files changed since
they were last read, plus one line telling the model to read a file again before editing it. The ledger sits in its
own <shh_file_ledger> block, which the model's summary and the todo list cannot open (defuse_ledger_tag); the next
compaction reads it back from the summary message (parse_ledger), leaves it out of its summary request, and merges
the newer calls on top, so it accumulates across compactions and survives a resumed session (which restores the
summary message as saved).
"""
from __future__ import annotations

import json
import os
import re
import shlex
from dataclasses import dataclass, field

from .backends.base import IDLE, BackendError, ProviderRefusal, VerificationError
from .backends.sampling import SamplingError
from .prompt import first_turn_context, strip_context
from .status import COMPACT
from .tools import escape_shh_tags
from .usage import ESTIMATED, estimate_tokens, fmt, message_chars

KEEP_TURNS = 2
MIN_REPLACED = 2  # fewer messages than this before the cut: nothing worth summarising
TOO_SHORT = "the conversation is too short to compact"  # a skip that a longer conversation fixes
SUMMARY_FLOOR = 1_000  # tokens counted for the summary when deciding whether auto-compaction can help
SUMMARY_RESERVE = 32_000  # tokens left free for the summary itself when fitting the request into the window
TOOL_RESULT_PREFIX = "<tool_result"
REPAIR_PREFIX = "Your last reply contained a tool call I could not use"  # agent._repair_message
OMITTED = "[tool result omitted to fit the summary request: {n} characters]"
SHORTENED = "\n[... shortened to fit the summary request: {n} more characters]"
MAX_SHORT = 2_000
SUMMARY_LABEL = "[Summary of the earlier conversation, made by "
END_MARK = "[End of summary. The conversation continues from here.]"
LEDGER_TAG = "shh_file_ledger"
LEDGER_CAP = 100  # entries shown, most recent first; the rest are counted
LEDGER_HEAD = ("Files touched earlier in this session, as shh-code recorded them from the tool calls (not written "
               "by the model), most recent first:")
LEDGER_RULE = "Your memory of a file may be out of date: Read a file again before you edit it."
STALE = "; changed since last read"
# after LEDGER_RULE (or alone, when no file was touched) when the agent has SearchHistory (historysearch.py)
SEARCH_NOTE = ("The messages this summary replaced are kept: SearchHistory finds exact text in them (an error, a "
               "file's earlier content, what the user said).")

INSTRUCTION = """\
Summarise the conversation above for yourself: the summary will replace those messages, and you will carry \
on from it alone. Be dense and specific rather than polished.

Start with this section, filled in for the point where the conversation stops (write "none" on a line that \
does not apply):
## Working state
- Goal: what the user wants done now, in their own words where they gave them.
- In play: the files being worked on, with the line ranges or the functions, classes and tests concerned.
- Last command: the last command or test run, its exit code, and the lines of its output that matter, copied \
exactly (a failing test's name, the error message).
- Done: the parts of the task that are finished.
- Not done: the parts still open, including anything left half-made.
- Next step: the one thing you would do next.

Then, under "## Summary", cover:
- the user's goals and requests, in their own terms where it matters;
- decisions made, and why;
- files read, created or changed, with paths and their current state;
- commands run and results that still matter;
- open problems and errors;
- the user's preferences and instructions about how to work.
Copy identifiers, paths, numbers, commands and error text exactly as they appeared. Leave out the project \
instructions (AGENTS.md, SHH.md, SHH.local.md and the files they import) and the list of saved memories: \
shh-code puts their current text back in by itself, together with a list of the files touched.
Do not call any tools. Reply with the summary only, in plain text or short Markdown."""


@dataclass
class CompactResult:
    status: str  # done | skipped | cancelled | verification_failed | backend_error | provider_refused
    tokens_before: int
    tokens_after: int | None = None
    note: str = ""
    error: Exception | None = None  # provider_refused: the ProviderRefusal; verification_failed: the bare problem

    @property
    def ok(self) -> bool:
        return self.status == "done"


def estimate(messages: list[dict]) -> int:
    return estimate_tokens(message_chars(messages))


def is_turn_start(history: list[dict], i: int) -> bool:
    """True if history[i] is a user message that starts a turn (not tool results or a format repair)."""
    m = history[i]
    if m.get("role") != "user":
        return False
    content = m.get("content")
    text = content if isinstance(content, str) else ""
    if text.lstrip().startswith((TOOL_RESULT_PREFIX, REPAIR_PREFIX)):
        return False
    prev = history[i - 1] if i > 0 else None
    return prev is None or prev.get("role") != "assistant" or not prev.get("tool_calls")


def choose_cut(history: list[dict], budget: int | None = None) -> tuple[int, bool] | None:
    """(index of the first kept message, whether that message is a turn's user message to carry over into the
    summary message), or None if there is too little to summarise. `budget`: kept tokens to aim for."""
    n = len(history)
    starts = [i for i in range(1, n) if is_turn_start(history, i)]
    last_start = starts[-1] if starts else 1
    replies = [i for i in range(last_start + 1, n) if history[i].get("role") == "assistant"]
    candidates = [(starts[-k], True) for k in range(KEEP_TURNS, 0, -1) if len(starts) >= k]
    candidates += [(replies[-k], False) for k in (2, 1) if len(replies) >= k]
    seen, valid = set(), []
    for cut, absorb in candidates:
        if cut - 1 >= MIN_REPLACED and cut not in seen:
            seen.add(cut)
            valid.append((cut, absorb))
    if not valid:
        return None
    if budget is not None:
        for cut, absorb in valid:
            if estimate(history[cut:]) <= budget:
                return cut, absorb
        return min(valid, key=lambda c: estimate(history[c[0]:]))
    return valid[0]


def _flatten(messages: list[dict]) -> list[list]:
    """[role, text, is_tool_result] entries in plain text: native tool calls and results written out, so the
    summary request needs no tool schemas."""
    out: list[list] = []
    for m in messages:
        role, text = m.get("role"), m.get("content")
        text = text if isinstance(text, str) else (json.dumps(text) if text else "")
        if role == "tool":
            out.append(["user", f"[tool result {m.get('tool_call_id', '')}]\n{text}", True])
            continue
        if role == "assistant" and m.get("tool_calls"):
            calls = "\n".join(f"[tool call {c.get('id', '')}] {c.get('function', {}).get('name', '')}"
                              f"({c.get('function', {}).get('arguments', '')})" for c in m["tool_calls"])
            text = f"{text}\n{calls}".strip()
        out.append([role if role in ("user", "assistant") else "user", text,
                    role == "user" and text.lstrip().startswith(TOOL_RESULT_PREFIX)])
    return out


def build_request(history: list[dict], cut: int, instructions: str | None, window: int | None) -> list[dict]:
    """The summary request: system prompt, the messages to be replaced (plain text), the instruction. If it
    would not fit the window, the oldest tool results are dropped first, then the oldest long messages are
    shortened."""
    # the old <context> block (date, instructions, memory index) is not summarised: the summary message gets a
    # fresh one, so a copy in the summary would be stale or doubled
    # an earlier compaction's file ledger is left out too: shh-code carries it forward by itself
    entries = _flatten([{**m, "content": strip_ledger(strip_context(m["content"]))}
                        if m.get("role") == "user" and isinstance(m.get("content"), str) else m
                        for m in history[1:cut]])
    ask = INSTRUCTION + (f"\n\nThe user's instructions for this summary:\n{instructions.strip()}"
                         if instructions and instructions.strip() else "")
    entries.append(["user", ask, False])
    if window:
        limit = max(window - min(SUMMARY_RESERVE, window // 4), 1)
        system = estimate([history[0]])

        def size() -> int:
            return system + sum(estimate_tokens(len(e[1])) for e in entries)

        for e in entries[:-1]:
            if size() <= limit:
                break
            if e[2]:
                e[1] = OMITTED.format(n=len(e[1]))
        for e in entries[:-1]:
            if size() <= limit:
                break
            if len(e[1]) > MAX_SHORT:
                e[1] = e[1][:MAX_SHORT] + SHORTENED.format(n=len(e[1]) - MAX_SHORT)
    messages = [dict(history[0])]
    for role, text, _ in entries:  # merge neighbours with the same role so roles alternate
        if messages[-1]["role"] == role and role != "system":
            messages[-1]["content"] += "\n\n" + text
        else:
            messages.append({"role": role, "content": text})
    return messages


# ---------------------------------------------------------------- the file ledger
# Built by shh-code from the tool calls being replaced, never by the model, and carried from one compaction to the
# next inside the summary message (which the session saves, so a resumed session keeps it).

_LEDGER_TAG_RE = re.compile(r"<\s*(/?)\s*(" + LEDGER_TAG + r")\b", re.IGNORECASE)
_LEDGER_BLOCK_RE = re.compile(r"\n*<" + LEDGER_TAG + r">\n(.*?)\n</" + LEDGER_TAG + r">(?=\n\n" + re.escape(END_MARK)
                              + ")", re.DOTALL)
_LEDGER_LINE_RE = re.compile(r"^- (?P<path>.+): (?P<ops>[a-z][A-Za-z0-9 ,()\-]*?)(?P<stale>" + re.escape(STALE) + ")?$")
_LEDGER_MORE_RE = re.compile(r"^- \.\.\. and (\d+) older entr(?:y|ies) not shown$")
_LINES_RE = re.compile(r" at lines? (\d+)(?:-(\d+))?\.$")
_STATUS_RE = re.compile(r"^\[[a-z_]+\] ")  # agent._status_text: how a native result that was not ok begins
_EMULATED_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_EMULATED_RESULT_RE = re.compile(r'<tool_result name="([^"]*)" id="[^"]*" status="([^"]*)">\n(.*?)\n</tool_result>',
                                 re.DOTALL)
_SUB_CHANGED_RE = re.compile(r"^(?:\[shh-code: files this sub-agent changed: (.*)\]|Files changed: (.*))$",
                             re.MULTILINE)  # subagent._changed_footer, subagent._partial_files
_EXIT_OK_RE = re.compile(r"^exit code: 0\b")
_SPLIT_OPS = {"&&", "||", ";", "|", "&", "\n"}
READ, CREATED, OVERWRITTEN, EDITED, DELETED = "read", "created", "overwritten", "edited", "deleted"
BASH_WRITTEN, BASH_DELETED, BY_SUB = "written by Bash", "deleted by Bash", "changed by a sub-agent"
_CHANGES = (EDITED, BASH_WRITTEN, BY_SUB)  # a change the model did not see in full: a later Read is due
_SEEN = (READ, CREATED, OVERWRITTEN)  # the model saw (or wrote) the whole file


@dataclass
class LedgerEntry:
    path: str  # as shown: relative to the working directory when inside it, shh-code's tags defused
    ops: list[str] = field(default_factory=list)  # in the order they first happened
    lines: str = ""  # of the last single Edit: "12" or "12-18"
    stale: bool = False  # changed after it was last read
    seen: bool = False
    order: int = 0  # higher is more recent


@dataclass
class Ledger:
    entries: dict[str, LedgerEntry] = field(default_factory=dict)
    hidden: int = 0  # older entries a capped ledger left out

    def note(self, path: str, op: str, order: int, lines: str = "") -> None:
        e = self.entries.setdefault(path, LedgerEntry(path))
        if op not in e.ops:
            e.ops.append(op)
        if op == EDITED:
            e.lines = lines
        if op in _SEEN:
            e.seen, e.stale = True, False
        elif op in _CHANGES:
            e.stale = e.seen
        elif op in (DELETED, BASH_DELETED):
            e.stale, e.seen = False, False
        e.order = order

    def render(self, cap: int = LEDGER_CAP, note: str = "") -> str:
        """The ledger block for the summary message ("" when no file was touched)."""
        if not self.entries:
            return ""
        ordered = sorted(self.entries.values(), key=lambda e: -e.order)
        lines = [LEDGER_HEAD]
        for e in ordered[:cap]:
            ops = ", ".join(f"{op} (line{'s' if '-' in e.lines else ''} {e.lines})" if op == EDITED and e.lines
                            else op for op in e.ops)
            lines.append(f"- {e.path}: {ops}{STALE if e.stale else ''}")
        hidden = self.hidden + max(0, len(ordered) - cap)
        if hidden:
            lines.append(f"- ... and {hidden} older entr{'y' if hidden == 1 else 'ies'} not shown")
        lines.append(f"{LEDGER_RULE} {note}" if note else LEDGER_RULE)
        return f"<{LEDGER_TAG}>\n" + "\n".join(lines) + f"\n</{LEDGER_TAG}>"


def defuse_ledger_tag(text: str) -> str:
    """Text the model chose (its summary, the todo list) cannot open or close a ledger block of its own."""
    return _LEDGER_TAG_RE.sub(lambda m: "<\\" + m.group(1) + m.group(2), text)


def ledger_path(path: str, cwd) -> str:
    """A path as the ledger shows it: absolute paths inside the working directory made relative, `..` folded,
    control characters written out, shh-code's tags defused (idempotent, so a path read back from an earlier
    ledger maps to the same entry)."""
    p = path.strip()
    if cwd is not None:
        base = os.path.normpath(str(cwd))
        full = os.path.normpath(p if os.path.isabs(p) else os.path.join(base, p))
        p = os.path.relpath(full, base) if full == base or full.startswith(base.rstrip(os.sep) + os.sep) else full
    p = p.replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
    return defuse_ledger_tag(escape_shh_tags(p))


def parse_ledger(message: dict | None) -> Ledger:
    """The ledger an earlier compaction put in its summary message (empty if there is none)."""
    out = Ledger()
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or SUMMARY_LABEL not in content:
        return out
    m = _LEDGER_BLOCK_RE.search(content)
    if m is None:
        return out
    rows = m.group(1).splitlines()
    for i, row in enumerate(rows):
        more = _LEDGER_MORE_RE.match(row)
        if more:
            out.hidden += int(more.group(1))
            continue
        line = _LEDGER_LINE_RE.match(row)
        if not line:
            continue
        ops, lines = [], ""
        for op in line.group("ops").split(", "):
            if op.startswith(EDITED + " (line"):
                lines = op.rsplit(" ", 1)[-1].rstrip(")")
                op = EDITED
            ops.append(op)
        e = LedgerEntry(line.group("path"), ops, lines, bool(line.group("stale")),
                        seen=bool(line.group("stale")) or any(o in _SEEN for o in ops), order=-i - 1)
        out.entries[e.path] = e
    return out


def strip_ledger(text: str) -> str:
    """A summary message without its ledger block, for the next summary request: the ledger is carried by
    shh-code, so the model need not restate it."""
    return _LEDGER_BLOCK_RE.sub("", text)


def _tool_events(messages: list[dict]):
    """(name, arguments, ok, result text) for every tool call in `messages` that has a result there, in order.
    Native calls are paired with their results by id; emulated ones by position."""
    calls: dict[str, tuple[str, dict]] = {}
    pending: list[tuple[str, dict]] = []
    for m in messages:
        role, content = m.get("role"), m.get("content")
        text = content if isinstance(content, str) else ""
        if role == "assistant":
            for c in m.get("tool_calls") or []:
                fn = c.get("function") or {}
                calls[c.get("id", "")] = (fn.get("name", ""), _args(fn.get("arguments")))
            pending = []
            for raw in _EMULATED_CALL_RE.findall(text):
                try:
                    obj = json.loads(raw)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    pending.append((str(obj.get("name", "")), _args(obj.get("arguments"))))
        elif role == "tool":
            name, args = calls.pop(m.get("tool_call_id", ""), ("", {}))
            if name:
                yield name, args, not _STATUS_RE.match(text), text
        elif role == "user" and "<tool_result " in text:
            for (name, args), r in zip(pending, _EMULATED_RESULT_RE.finditer(text), strict=False):
                if r.group(1) == name:
                    yield name, args, r.group(2) == "ok", r.group(3)
            pending = []


def _args(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw) if isinstance(raw, str) else {}
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def bash_effects(command: str) -> list[tuple[str, str]]:
    """(path, op) for the files a shell command plainly creates, overwrites or deletes: output redirection,
    rm, touch, cp, mv, tee, sed -i, git rm, git mv. Anything it cannot read with confidence (a cd, a variable
    in a path, a quoting error) gives nothing rather than a guess."""
    try:
        lex = shlex.shlex(command, posix=True, punctuation_chars=True)
        lex.whitespace_split = True
        tokens = list(lex)
    except ValueError:
        return []
    out: list[tuple[str, str]] = []
    words: list[str] = []
    for tok in [*tokens, ";"]:
        if tok in _SPLIT_OPS or (set(tok) <= set(";&|") and tok):
            if not _simple_effects(words, out):
                return []
            words = []
        else:
            words.append(tok)
    return [(p, op) for p, op in out if p and "$" not in p and "*" not in p and not p.startswith("/dev/")]


def _simple_effects(words: list[str], out: list) -> bool:
    """Add one simple command's effects to `out`; False if the command makes the paths unreliable (a cd)."""
    rest: list[str] = []
    i = 0
    while i < len(words):
        w = words[i]
        if w in (">", ">>", ">|") and i + 1 < len(words):
            out.append((words[i + 1], BASH_WRITTEN))
            i += 2
            continue
        if w in ("<", "2>", "&>", "2>>") and i + 1 < len(words):
            i += 2
            continue
        rest.append(w)
        i += 1
    if not rest:
        return True
    cmd, args = rest[0], rest[1:]
    if cmd in ("cd", "pushd", "popd"):
        return False
    if cmd == "git" and args[:1] in (["rm"], ["mv"]):
        cmd, args = args[0], args[1:]
    files = [a for a in args if not a.startswith("-")]
    if cmd == "rm":
        out.extend((f, BASH_DELETED) for f in files)
    elif cmd in ("touch", "tee"):
        out.extend((f, BASH_WRITTEN) for f in files)
    elif cmd in ("cp", "mv", "install") and len(files) >= 2:
        if cmd == "mv":
            out.extend((f, BASH_DELETED) for f in files[:-1])
        out.append((files[-1], BASH_WRITTEN))
    elif cmd == "sed" and any(a == "-i" or a.startswith(("-i", "--in-place")) for a in args):
        scripted = any(a in ("-e", "-f") for a in args)
        targets = []
        skip = False
        for a in args:
            if skip:
                skip = False
                continue
            if a in ("-e", "-f"):
                skip = True
                continue
            if not a.startswith("-"):
                targets.append(a)
        out.extend((f, BASH_WRITTEN) for f in (targets if scripted else targets[1:]))
    return True


def build_ledger(messages: list[dict], cwd, previous: Ledger | None = None) -> Ledger:
    """The files `messages` read, created, edited or deleted, merged on top of `previous` (an earlier
    compaction's ledger, all of it older than these messages). Only calls whose result says they worked count, and
    a sub-agent's changes whatever its status (a failed one still lists what it changed)."""
    ledger = previous if previous is not None else Ledger()
    order = 0
    for name, args, ok, result in _tool_events(messages):
        if not ok and name != "Agent":
            continue
        path = args.get("path")
        path = ledger_path(path, cwd) if isinstance(path, str) and path.strip() else ""
        if name == "Read" and path:
            ledger.note(path, READ, order)
        elif name == "Write" and path:
            ledger.note(path, CREATED if result.startswith("Created") else OVERWRITTEN, order)
        elif name in ("Edit", "MultiEdit") and path:
            m = _LINES_RE.search(result.strip()) if name == "Edit" else None
            ledger.note(path, EDITED, order, (m.group(1) + (f"-{m.group(2)}" if m.group(2) else "")) if m else "")
        elif name == "Bash" and _EXIT_OK_RE.match(result) and isinstance(args.get("command"), str):
            for p, op in bash_effects(args["command"]):
                ledger.note(ledger_path(p, cwd), op, order)
        elif name == "Agent":
            for m in _SUB_CHANGED_RE.finditer(result):
                listed = re.sub(r" and \d+ more$", "", (m.group(1) or m.group(2) or "").strip())
                for p in filter(None, (x.strip() for x in listed.split(", "))):
                    ledger.note(ledger_path(p, cwd), BY_SUB, order)
        else:
            continue
        order += 1
    return ledger


def summary_message(agent, summary: str, trigger: str, carried: str | None, ledger: str = "") -> dict:
    """In this order: the context block (date, instructions, memory index), the todo list, the model's summary
    (its working state first), the file ledger shh-code built, the end mark, and the carried user message."""
    by = "/compact" if trigger == "manual" else "auto-compaction"
    head = first_turn_context(agent.today, agent.project_instructions, agent.memory_index())
    if agent.todos.items():  # right after the instructions, as it stands (the model wrote it: tags defused)
        head += f"Todo list (still current):\n{defuse_ledger_tag(escape_shh_tags(agent.todos.render()))}\n\n"
    parts = [head + f"{SUMMARY_LABEL}{by}]\n\n{defuse_ledger_tag(summary.strip())}"]
    if ledger:
        parts.append(ledger)
    parts.append(END_MARK)
    if carried:
        parts.append(carried)
    return {"role": "user", "content": "\n\n".join(parts)}


def compact(agent, instructions: str | None = None, *, trigger: str = "manual") -> CompactResult:
    """Summarise agent.history in place (see the module docstring). The agent's history only changes when the
    status is "done"."""
    history = agent.history
    before = agent.context_tokens()
    window = agent.context_window()
    budget = int(window * agent.compact_threshold / 2) if window else None
    plan = choose_cut(history, budget)
    if plan is None:
        return CompactResult("skipped", before, None, TOO_SHORT)
    cut, absorb = plan
    if trigger == "auto" and window:
        # what the context would at least hold afterwards: system prompt, kept messages, native tool schemas
        # and a modest summary
        floor = estimate([history[0], *history[cut:]]) + agent.schema_tokens() + min(SUMMARY_FLOOR, window // 20)
        limit = int(agent.compact_threshold * window)
        if floor > limit:
            return CompactResult("skipped", before, None, f"what it would keep already comes to about "
                                 f"{fmt(floor)} tokens, above the threshold of {fmt(limit)}")
    request = build_request(history, cut, instructions, window)
    ui, backend = agent.ui, agent.backend
    kwargs = {k: v for k, v in (("effort", agent.effort), ("temperature", agent.temperature),
                                ("top_p", agent.top_p)) if v is not None}
    content: list[str] = []
    stream = None
    received = False
    ui.set_status(COMPACT)
    try:
        if agent._cancelled():
            raise KeyboardInterrupt
        stream = backend.chat_stream(request, max_tokens=agent.max_tokens, **kwargs)
        for event in stream:
            received = True
            if agent._cancelled():
                raise KeyboardInterrupt
            if event.kind == "content" and event.text:
                content.append(event.text)
    except KeyboardInterrupt:
        ui.set_status(IDLE)
        _close(stream)
        if received:
            usage = getattr(backend, "last_usage", None)
            provenance = getattr(backend, "usage_provenance", "unverified") if usage else ESTIMATED
            agent.usage.record_response(agent.label, usage, provenance,
                                        messages=request, reply_chars=sum(map(len, content)), cancelled=True,
                                        model=agent.model)
        return CompactResult("cancelled", before, None, "compaction cancelled; the history is unchanged")
    except VerificationError as e:
        ui.set_status(IDLE)
        return _verification_failed(agent, before, str(e))
    except ProviderRefusal as e:  # out of credit, key rejected, rate limited: the turn ends (Agent._auto_compact)
        ui.set_status(IDLE)
        if agent._cancelled():
            return CompactResult("cancelled", before, None, "compaction cancelled; the history is unchanged")
        return CompactResult("provider_refused", before, None, "the history is unchanged", error=e)
    except (BackendError, SamplingError) as e:  # SamplingError: the backend refused a parameter before sending
        ui.set_status(IDLE)
        if agent._cancelled():
            return CompactResult("cancelled", before, None, "compaction cancelled; the history is unchanged")
        return CompactResult("backend_error", before, None, f"compaction failed: {e}")
    ui.set_status(IDLE)
    problem = agent._verification_problem(backend.last_verification())
    if problem:
        return _verification_failed(agent, before, problem)
    agent.usage.record_response(agent.label, getattr(backend, "last_usage", None),
                                getattr(backend, "usage_provenance", "unverified"), messages=request,
                                reply_chars=sum(map(len, content)), model=agent.model)
    summary = "".join(content).strip()
    if not summary:
        return CompactResult("backend_error", before, None, "compaction failed: the model sent an empty summary")
    verification = backend.last_verification()
    from .agent import strict_reply  # not at the top: agent.py and this module use each other
    entry = {"agent": agent.label, "model": agent.model, "byte_binding": verification.byte_binding_ok,
             "strict": strict_reply(verification), "line": agent.verification_line(verification),
             "grace": getattr(verification, "release_grace", ""),
             "withdrawn": getattr(verification, "release_withdrawn", "")}
    if trigger == "auto":  # part of the turn: the turn's ✓ line counts it
        agent.verification_log.append(entry)
    reload = getattr(agent, "reload_instructions", None)
    reloaded = reload() if reload is not None else None  # before the summary message, which carries them
    carried = history[cut].get("content") if absorb else None
    kept = history[cut + 1:] if absorb else history[cut:]
    replaced = cut - 1 + (1 if absorb else 0)
    # the files the replaced messages touched, on top of the ledger an earlier compaction left in history[1]
    note = SEARCH_NOTE if "SearchHistory" in (getattr(agent, "tools", None) or {}) else ""
    ledger = build_ledger(history[1:cut], getattr(agent, "cwd", None), parse_ledger(history[1])).render(note=note)
    ledger = ledger or note
    archive = getattr(agent, "archive", None)
    if archive is not None:  # what SearchHistory can still find (historysearch.py)
        from .historysearch import archive_add

        archive_add(archive, history[1:cut])  # an absorbed message is carried into the summary, still in view
    agent.history[:] = [history[0], summary_message(agent, summary, trigger, carried, ledger), *kept]
    sync = getattr(agent, "sync_lazy_instructions", None)
    if sync is not None:  # instruction files loaded on the way and summarised away are loaded again when needed
        sync()
    # what the next request carries: the history and the native tool schemas (as `before` counted them)
    after = estimate(agent.history) + agent.schema_tokens()
    agent.usage.set_context_estimate(agent.label, after)
    note = f"Compacted {replaced} messages ({fmt(before)} → {fmt(after)} tokens)"
    if agent.depth == 0:
        if trigger != "auto":  # /compact is no turn, so no turn's ✓ line counts its reply: it gets its own
            show = getattr(agent, "show_verified_log", None)
            if show is not None:
                show([entry])
        ui.info(note)
    else:
        ui.note(note)
    if reloaded and reloaded.get("line"):
        (ui.info if agent.depth == 0 else ui.note)(reloaded["line"])
    if agent.depth == 0 and agent.on_compaction is not None:
        agent.on_compaction({"replaced": replaced, "model": agent.model, "trigger": trigger,
                             "tokens_before": before, "tokens_after": after,
                             "verified": {"strict": True,  # an unbound summary was rejected above
                                          "byte_binding": verification.byte_binding_ok},
                             **({"instructions": {k: reloaded[k] for k in ("files", "changes")}}
                                if reloaded else {})})
    return CompactResult("done", before, after, note)


def _verification_failed(agent, before: int, problem: str) -> CompactResult:
    """The summary failed verification. The main agent says so here; a sub-agent does not, since it raises the
    bare `problem` (the result's error) and its parent's turn says it once (Agent._auto_compact)."""
    agent.backend.drop_session()  # the backend already does this; repeated to fail closed
    if not getattr(agent, "raise_verification", False):
        from .agent import verification_failed_text  # not at the top: agent.py and this module use each other

        agent.ui.error(verification_failed_text(problem, utf8=getattr(agent.ui, "utf8", True),
                                                what="the conversation summary",
                                                outcome="it was discarded and the conversation is unchanged"))
    return CompactResult("verification_failed", before, None,
                         f"the summary failed verification ({problem}); the history is unchanged",
                         error=VerificationError(problem))


def _close(stream) -> None:
    try:
        if hasattr(stream, "close"):
            stream.close()
    except Exception:  # noqa: BLE001 - the reply is being thrown away anyway
        pass

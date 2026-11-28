"""SearchHistory: look up exact text from earlier in this conversation, including what compaction replaced.

Compaction (compaction.py) swaps older messages for a summary, and a summary loses detail: the exact error text,
what a file held before it was changed, the words the user used for a decision. The agent keeps the messages each
compaction replaced in memory (Agent.archive), and a resumed session starts with the messages its file holds from
before the resumed history (earlier_messages, from the same load that resume does), so this tool can search the
whole conversation this agent has seen: the archive first, then the history in view. It reads nothing else.

- Local: no network, no file access, nothing written. It needs no permission, like the other read-only tools.
- Scope: an agent searches its own conversation. A sub-agent's archive and history are its own (its first message
  is the task its parent handed it), so it can never read the parent's transcript; the parent's search does not
  see the sub-agent's transcript either, only the report that came back. In --incognito and --sealed runs there is
  no session file, so the search covers what this process kept in memory; in -p it covers the run.
- Output: at most MAX_HITS excerpts, about MAX_CHARS characters in all (about 4K tokens), each with its position
  (message number, turn), who wrote it (user, assistant, the summary, or the tool whose result it was) and whether
  it is still in view. Excerpts go through the same safety steps as the text did the first time: loaded keys
  redacted (tools.redact), shh-code's own tags defused (escape_shh_tags, the ledger tag, and the tool_call and
  tool_result framing, so an excerpt never reads as a new call or result), and an excerpt of a web
  result goes back inside a web_result block with the untrusted-data note (webtools.wrap), so text that came from
  the web never reaches the model unwrapped, however it is cut.
- Matching: a case-insensitive phrase; failing that, every word of the query in one message. regex=true takes a
  Python regular expression instead, refused when longer than MAX_PATTERN or when it nests quantifiers or uses
  backreferences (the patterns that can take exponential time), and run on at most SCAN_CHARS of each message.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .tools import Param, Tool, ToolError, escape_shh_tags, redact

NAME = "SearchHistory"
MAX_HITS = 10
DEFAULT_HITS = 5
MAX_CHARS = 16_000  # all excerpts together: about 4K tokens
EXCERPT_BEFORE = 300
EXCERPT_AFTER = 600
MAX_QUERY = 500
MAX_PATTERN = 200
SCAN_CHARS = 400_000  # of one message, for a regex
ARCHIVE_MAX_CHARS = 8_000_000  # what an agent keeps of replaced messages; the oldest go first beyond this
ROLES = ("user", "assistant", "tool")

# a group with a quantifier inside that is itself quantified: (a+)+, (a|aa)*, (\w+\s?)*; and backreferences
_NESTED = re.compile(r"\((?:[^()\\]|\\.)*(?:[+*?]|\{\d*,?\d*\})(?:[^()\\]|\\.)*\)\s*(?:[+*]|\{\d*,\d*\})")
_ALTERNATION_REPEAT = re.compile(r"\((?:[^()\\]|\\.)*\|(?:[^()\\]|\\.)*\)\s*(?:[+*]|\{\d*,\d*\})")
_BACKREF = re.compile(r"\\[1-9]|\(\?P=")
_EMULATED_RESULT = re.compile(r'<tool_result name="([^"]*)"')
# this tool's own calls and results (emulated tool calling): left out, so a search never finds itself
_FRAME = re.compile(r"<(/?)(tool_call|tool_result)\b", re.IGNORECASE)  # tool-call framing in an excerpt
_OWN = re.compile(r'<tool_call>\s*\{\s*"name":\s*"' + NAME + r'".*?</tool_call>|<tool_result name="' + NAME
                  + r'".*?</tool_result>', re.DOTALL)


@dataclass
class Item:
    pos: int  # 1-based, in the order the conversation had them
    turn: int  # the user turn it belongs to (0: before the first)
    role: str  # user | assistant | tool
    label: str  # how the hit is introduced: "user", "assistant", "summary", "Bash(pytest -q) result"
    text: str
    compacted: bool  # replaced by a compaction (no longer in view)
    tools: set[str] = field(default_factory=set)
    paths: set[str] = field(default_factory=set)
    web: bool = False


def _content(m: dict) -> str:
    c = m.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):  # content parts
        return "\n".join(str(p.get("text", "")) for p in c if isinstance(p, dict))
    return ""


def _args(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    try:
        v = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    return v if isinstance(v, dict) else {}


def _short(args: dict) -> str:
    for key in ("path", "command", "pattern", "query", "url", "description", "id"):
        v = args.get(key)
        if isinstance(v, str) and v:
            v = " ".join(v.split())
            return v[:80] + ("…" if len(v) > 80 else "")
    return ""


def items(archive: list[dict], history: list[dict]) -> list[Item]:
    """The searchable conversation: the archive (compacted away) and then the history after its system prompt."""
    from .compaction import SUMMARY_LABEL
    from .web.webtools import WEB_RESULT_OPEN, WEB_TOOL_NAMES

    calls: dict[str, tuple[str, dict]] = {}
    out: list[Item] = []
    turn = 0
    msgs = [(m, True) for m in archive] + [(m, False) for m in history if m.get("role") != "system"]
    for pos, (m, compacted) in enumerate(msgs, 1):
        role, text = str(m.get("role") or ""), _content(m)
        if NAME in text:
            text = _OWN.sub("", text)
            if not text.strip() and not m.get("tool_calls"):
                continue
        tools: set[str] = set()
        paths: set[str] = set()
        if role == "assistant":
            parts = [text] if text else []
            for c in m.get("tool_calls") or []:
                fn = c.get("function") or {}
                name, args = str(fn.get("name") or ""), _args(fn.get("arguments"))
                calls[str(c.get("id"))] = (name, args)
                if name == NAME:
                    continue
                tools.add(name)
                if isinstance(args.get("path"), str):
                    paths.add(args["path"])
                parts.append(f"[called {name} {json.dumps(args, ensure_ascii=False)}]")
            if parts:
                out.append(Item(pos, turn, "assistant", "assistant", "\n".join(parts), compacted, tools, paths))
            continue
        if role == "tool":
            name, args = calls.get(str(m.get("tool_call_id")), ("", {}))
            if name == NAME:
                continue
            if isinstance(args.get("path"), str):
                paths.add(args["path"])
            label = f"{name}({_short(args)}) result" if name else "tool result"
            out.append(Item(pos, turn, "tool", label, text, compacted, {name} if name else set(), paths,
                            web=name in WEB_TOOL_NAMES or WEB_RESULT_OPEN in text))
            continue
        if role == "user" and text.lstrip().startswith("<tool_result "):  # emulated tool calling
            names = set(_EMULATED_RESULT.findall(text))
            out.append(Item(pos, turn, "tool", f"{', '.join(sorted(names)) or 'tool'} result", text, compacted,
                            names, paths, web=bool(names & set(WEB_TOOL_NAMES)) or WEB_RESULT_OPEN in text))
            continue
        if role == "user" and SUMMARY_LABEL in text:
            out.append(Item(pos, turn, "user", "compaction summary", text, compacted))
            continue
        if role == "user":
            turn += 1
        out.append(Item(pos, turn, role or "user", role or "user", text, compacted,
                        web=WEB_RESULT_OPEN in text))
    return out


def check_pattern(pattern: str) -> re.Pattern[str]:
    """A user-supplied regex, compiled case-insensitively, or ToolError when it is too long or of a shape that can
    take exponential time."""
    if len(pattern) > MAX_PATTERN:
        raise ToolError(f"the regex is longer than {MAX_PATTERN} characters; use a shorter one or plain words")
    if _BACKREF.search(pattern) or _NESTED.search(pattern) or _ALTERNATION_REPEAT.search(pattern):
        raise ToolError("that regex nests repetition (like (a+)+) or uses a backreference, which can take very "
                        "long; use plain words or a simpler pattern")
    try:
        return re.compile(pattern, re.IGNORECASE)
    except re.error as e:
        raise ToolError(f"not a valid regex: {e}") from None


def _matcher(query: str, regex: bool):
    """A function from text to the (start, end) of the first match, or None; and whether matches are exact
    phrases (they rank first)."""
    if regex:
        rx = check_pattern(query)

        def find(text: str) -> tuple[int, int] | None:
            m = rx.search(text, 0, SCAN_CHARS)
            return (m.start(), m.end()) if m else None
        return find
    q = query.strip()
    if len(q) >= 2 and q[0] == q[-1] == '"':
        q, words = q[1:-1], []
    else:
        words = [w.casefold() for w in q.split()]
    phrase = q.casefold()
    if not phrase.strip():
        raise ToolError("the query is empty")

    def find_words(text: str) -> tuple[int, int] | None:
        low = text.casefold()
        at = low.find(phrase)
        if at >= 0:
            return at, at + len(phrase)
        if len(words) < 2:
            return None
        spots = [low.find(w) for w in words]
        if any(s < 0 for s in spots):
            return None
        first = min(range(len(words)), key=lambda i: spots[i])
        return spots[first], spots[first] + len(words[first])
    return find_words


def _excerpt(text: str, start: int, end: int) -> str:
    a, b = max(0, start - EXCERPT_BEFORE), min(len(text), end + EXCERPT_AFTER)
    # widen to whole lines when that costs little
    nl = text.rfind("\n", 0, a)
    if nl >= 0 and a - nl < 120:
        a = nl + 1
    elif a < 120:
        a = 0
    nl = text.find("\n", b)
    if nl >= 0 and nl - b < 120:
        b = nl
    elif len(text) - b < 120:
        b = len(text)
    return ("…" if a > 0 else "") + text[a:b] + ("…" if b < len(text) else "")


def safe(text: str, web: bool) -> str:
    """An excerpt as the model may see it: keys redacted, shh-code's tags defused, web text wrapped again."""
    from .compaction import defuse_ledger_tag
    from .web.webtools import wrap

    text = defuse_ledger_tag(escape_shh_tags(redact(text)))
    text = _FRAME.sub(lambda m: f"&lt;{m.group(1)}{m.group(2)}", text)  # an excerpt never passes for a call or result
    return wrap(text) if web else text


def search(archive: list[dict], history: list[dict], args: dict) -> str:
    query = args.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ToolError("query must be a non-empty string")
    if len(query) > MAX_QUERY:
        raise ToolError(f"query is longer than {MAX_QUERY} characters")
    regex = args.get("regex", False)
    if not isinstance(regex, bool):
        raise ToolError("regex must be true or false")
    role, tool, path = args.get("role"), args.get("tool"), args.get("path")
    if role is not None and role not in ROLES:
        raise ToolError(f"role must be one of {', '.join(ROLES)}")
    for name, v in (("tool", tool), ("path", path)):
        if v is not None and not isinstance(v, str):
            raise ToolError(f"{name} must be a string")
    limit = args.get("limit", DEFAULT_HITS)
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise ToolError("limit must be a positive integer")
    limit = min(limit, MAX_HITS)
    find = _matcher(query, regex)
    every = items(archive, history)
    hits: list[tuple[Item, tuple[int, int]]] = []
    for it in every:
        if role is not None and it.role != role:
            continue
        if tool and tool.casefold() not in {t.casefold() for t in it.tools}:
            continue
        if path and not any(path in p or p.endswith(path) for p in it.paths) and path not in it.text[:300]:
            continue
        span = find(it.text)
        if span is not None:
            hits.append((it, span))
    # what is no longer in view first, oldest first; then what is
    hits.sort(key=lambda h: (not h[0].compacted, h[0].pos))
    away = sum(it.compacted for it in every)
    head = (f"{len(hits)} match{'es' if len(hits) != 1 else ''} for {json.dumps(query, ensure_ascii=False)} in "
            f"{len(every)} messages ({away} compacted away, {len(every) - away} in view)")
    if not hits:
        return head + "." + (" Nothing was compacted away yet, so everything is still in view." if not away else "")
    parts, used, shown = [head + ":"], 0, 0
    for it, (s, e) in hits[:limit]:
        where = "compacted away" if it.compacted else "in view"
        block = f"[#{it.pos} · turn {it.turn} · {it.label} · {where}]\n{safe(_excerpt(it.text, s, e), it.web)}"
        if used + len(block) > MAX_CHARS and shown:
            break
        if len(block) > MAX_CHARS:
            block = block[:MAX_CHARS] + "…"
        parts.append(block)
        used += len(block)
        shown += 1
    if shown < len(hits):
        parts.append(f"[{len(hits) - shown} more not shown; narrow the query, or filter by role, tool or path]")
    return "\n\n".join(parts)


def make_tool(agent) -> Tool:
    """SearchHistory bound to one agent's archive and history (snapshots taken when the call runs)."""

    def run(args: dict, cwd: Path) -> str:
        return search(list(agent.archive), list(agent.history), args)

    return Tool(
        NAME,
        "Search this conversation's earlier messages, including those a compaction replaced with its summary, for "
        "exact text: an error message, what a file held before it changed, what the user said. Case-insensitive "
        "phrase, else all the words in one message. Returns short excerpts with their position.",
        [Param("query", "string", 'words or a phrase to find ("quoted" for an exact phrase)'),
         Param("regex", "boolean", "treat query as a regular expression (default false)", False),
         Param("role", "string", "only messages from: user, assistant or tool", False),
         Param("tool", "string", "only calls to, and results of, this tool (e.g. Bash, Read)", False),
         Param("path", "string", "only calls and results about this file path", False),
         Param("limit", "integer", f"most excerpts to return (default {DEFAULT_HITS}, max {MAX_HITS})", False)],
        run, summary_keys=("query",))


def archive_add(archive: list[dict], messages: list[dict]) -> None:
    """Keep `messages` (just replaced by a compaction) at the end of `archive`, dropping the oldest once it holds
    more than ARCHIVE_MAX_CHARS."""
    archive.extend(dict(m) for m in messages)
    total = sum(len(_content(m)) for m in archive)
    while archive and total > ARCHIVE_MAX_CHARS:
        total -= len(_content(archive.pop(0)))


def earlier_messages(loaded) -> list[dict]:
    """The messages of a saved session from before the history that resuming it restores (its transcript minus
    loaded.messages): what compactions replaced in earlier runs, read in the same load as the resume."""
    resumed = {id(m) for m in getattr(loaded, "messages", None) or []}
    return [m for m in getattr(loaded, "transcript", None) or [] if "role" in m and id(m) not in resumed]

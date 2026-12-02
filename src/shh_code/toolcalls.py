"""Parsing of emulated tool calls out of model text.

The backends cannot pass native tool definitions, so the model is asked to write
calls inline as

    <tool_call>{"name": "Read", "arguments": {"path": "setup.py"}}</tool_call>

Models get this wrong in small ways all the time, so the parser accepts a few
harmless variations (code fences inside the tags, a missing closing tag at the
very end, trailing commas, raw newlines in strings, a missing final brace,
"parameters" instead of "arguments", tool names in the wrong case). Anything it
cannot read with confidence is reported as an error so the agent can ask the
model to resend, instead of guessing at what to run.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

OPEN_TAGS = ("tool_call", "toolcall", "tool_use", "function_call")
_OPEN_RE = re.compile(r"<\s*(" + "|".join(OPEN_TAGS) + r")\s*>", re.IGNORECASE)
_CLOSE_RE = re.compile(r"<\s*/\s*(" + "|".join(OPEN_TAGS) + r")\s*>", re.IGNORECASE)
_FENCE_RE = re.compile(r"^```[a-zA-Z0-9_-]*\s*\n?(.*?)\n?\s*```$", re.DOTALL)
_BARE_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)

FORMAT_REMINDER = (
    'Write each tool call on its own as <tool_call>{"name": "<ToolName>", "arguments": {...}}</tool_call> '
    "with a single valid JSON object between the tags (double-quoted keys and strings, newlines inside "
    "strings escaped as \\n). Put several calls in one reply if you need them, then stop and wait for the "
    "<tool_result> messages."
)


# Every tool takes this optional argument: a few words from the model for the user on what the call is for or where
# the work stands. It is taken out of the arguments as soon as a call is parsed (split_update), so validation, the
# questions, the sandbox and the tool itself never see it; it is only shown, dim, above the call's line.
UPDATE_PARAM = "update"
UPDATE_MAX = 100  # characters of an update shown; it is model text, so it is cut and kept to one line
UPDATE_DESCRIPTION = "optional: a few words for the user on what you're doing"


@dataclass
class ToolCall:
    name: str
    arguments: dict
    id: str = ""
    update: str = ""  # the model's note for the user (UPDATE_PARAM), cleaned; never part of `arguments`


def one_line(text: str, limit: int) -> str:
    """Model text made safe to show on one line: escape sequences dropped, control, bidi and zero-width characters
    turned into spaces, whitespace (newlines included) collapsed, cut to `limit` characters with "…"."""
    from .safetools import clean_todo_text

    return clean_todo_text(text, limit)


def split_update(args):
    """(`args` without UPDATE_PARAM, the update made safe to show or ""). Anything that is not a JSON object comes
    back unchanged; an update that is not a string is dropped all the same."""
    if not isinstance(args, dict) or UPDATE_PARAM not in args:
        return args, ""
    raw = args[UPDATE_PARAM]
    rest = {k: v for k, v in args.items() if k != UPDATE_PARAM}
    return rest, (one_line(raw, UPDATE_MAX) if isinstance(raw, str) else "")


@dataclass
class ParseResult:
    calls: list[ToolCall] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    text: str = ""  # the reply with tool-call blocks removed
    untagged: str = ""  # soft warning: looks like a call written without the tags

    @property
    def malformed(self) -> bool:
        return bool(self.errors)


def parse_tool_calls(reply: str, known_tools: list[str] | None = None) -> ParseResult:
    result = ParseResult()
    visible: list[str] = []
    pos = 0
    n = 0
    while True:
        m = _OPEN_RE.search(reply, pos)
        if not m:
            visible.append(reply[pos:])
            break
        visible.append(reply[pos:m.start()])
        n += 1
        close = _CLOSE_RE.search(reply, m.end())
        nxt = _OPEN_RE.search(reply, m.end())
        if close and (not nxt or close.start() < nxt.start()):
            body, pos = reply[m.end():close.start()], close.end()
        elif nxt:
            # a second call opened before this one closed: take the text up to it
            body, pos = reply[m.end():nxt.start()], nxt.start()
        else:
            # unterminated call at the end of the reply (model stopped early)
            body, pos = reply[m.end():], len(reply)
        call, err = _parse_body(body, known_tools)
        if err or call is None:
            result.errors.append(f"tool call #{n}: {err or 'not understood'}")
        else:
            result.calls.append(call)
    result.text = "".join(visible).strip()
    stray = _CLOSE_RE.search(result.text)
    if stray and not result.errors:
        result.errors.append("found a closing </tool_call> tag without a matching opening <tool_call> tag")
    if n == 0 and known_tools:
        result.untagged = _untagged_call_hint(reply, known_tools)
    return result


def _parse_body(body: str, known_tools: list[str] | None) -> tuple[ToolCall | None, str]:
    text = body.strip()
    fence = _FENCE_RE.match(text)
    if fence:
        text = fence.group(1).strip()
    elif text.startswith("```"):
        text = text.strip("`").strip()
        if text[:4].lower() == "json":
            text = text[4:].strip()
    if not text:
        return None, "empty <tool_call> block"
    if _ARG_KEY_RE.search(text) and not text.startswith("{"):
        return _parse_arg_pairs(text, known_tools)
    obj, err = load_json_lenient(text)
    if err:
        return None, f"could not parse JSON ({err})"
    return _normalize(obj, known_tools)


# GLM models sometimes fall back to their native call template:
#   <tool_call>Bash<arg_key>command</arg_key><arg_value>ls -la</arg_value></tool_call>
# The format is unambiguous, so accept it rather than nudging forever.
_ARG_KEY_RE = re.compile(r"<arg_key>", re.IGNORECASE)
_ARG_PAIR_RE = re.compile(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.IGNORECASE | re.DOTALL)
_INT_RE = re.compile(r"-?\d+")


def _parse_arg_pairs(text: str, known_tools: list[str] | None) -> tuple[ToolCall | None, str]:
    first = _ARG_KEY_RE.search(text)
    if first is None:  # the caller checked for one
        return None, "no <arg_key> in the call"
    name = text[:first.start()].strip()
    rest = text[first.start():]
    args: dict = {}
    end = 0
    for m in _ARG_PAIR_RE.finditer(rest):
        if rest[end:m.start()].strip():
            return None, "unexpected text between <arg_key>/<arg_value> pairs"
        key, raw = m.group(1).strip(), m.group(2)
        if not key or key in args:
            return None, f"empty or repeated argument name {key!r}"
        val = raw.strip()
        if val[:1] in ("{", "[") or val in ("true", "false", "null"):
            loaded, err = load_json_lenient(val)
            args[key] = raw if err else loaded
        elif _INT_RE.fullmatch(val):
            args[key] = int(val)
        else:
            args[key] = raw
        end = m.end()
    if rest[end:].strip():
        return None, "unterminated <arg_key>/<arg_value> pair"
    return _normalize({"name": name, "arguments": args}, known_tools)


def _normalize(obj, known_tools: list[str] | None) -> tuple[ToolCall | None, str]:
    if isinstance(obj, list) and len(obj) == 1:
        obj = obj[0]
    if not isinstance(obj, dict):
        return None, "the block must contain one JSON object with \"name\" and \"arguments\""
    if "function" in obj and isinstance(obj["function"], dict):  # OpenAI-style wrapper
        obj = obj["function"]
    name = obj.get("name", obj.get("tool", obj.get("tool_name")))
    if not isinstance(name, str) or not name.strip():
        return None, 'missing "name"'
    name = name.strip()
    args = None
    for key in ("arguments", "parameters", "input", "args"):
        if key in obj:
            args = obj[key]
            break
    if args is None:
        extra = {k: v for k, v in obj.items() if k not in ("name", "tool", "tool_name", "id")}
        if extra:
            return None, 'put the tool arguments inside an "arguments" object'
        args = {}
    if isinstance(args, str):
        loaded, err = load_json_lenient(args) if args.strip() else ({}, "")
        if err or not isinstance(loaded, dict):
            return None, '"arguments" must be a JSON object'
        args = loaded
    if not isinstance(args, dict):
        return None, '"arguments" must be a JSON object'
    if known_tools:
        canon = {t.lower(): t for t in known_tools}
        if name.lower() not in canon:
            return None, f"unknown tool {name!r}; available tools: {', '.join(known_tools)}"
        name = canon[name.lower()]
    args, update = split_update(args)
    return ToolCall(name=name, arguments=args, update=update), ""


def load_json_lenient(text: str):
    """Parse JSON, repairing only slips with an unambiguous fix. Returns (value, error)."""
    attempts = [text]
    start = text.find("{")
    if start > 0:
        attempts.append(text[start:])
    last_err = ""
    for candidate in attempts:
        for fixed in (candidate, _strip_trailing_commas(candidate)):
            for c in (fixed, _close_brackets(fixed)):
                if c is None:
                    continue
                try:
                    value, end = json.JSONDecoder(strict=False).raw_decode(c)
                except json.JSONDecodeError as e:
                    last_err = f"{e.msg} at line {e.lineno} column {e.colno}"
                    continue
                rest = c[end:].strip()
                # tolerate one stray closing brace or a trailing semicolon, nothing else
                if rest in ("", "}", ";"):
                    return value, ""
                last_err = f"unexpected text after the JSON object: {rest[:40]!r}"
    return None, last_err or "invalid JSON"


def _scan(text: str):
    """Yield (index, char, in_string) for each character, tracking JSON string state."""
    in_str = esc = False
    for i, ch in enumerate(text):
        if in_str:
            yield i, ch, True
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
                yield i, ch, True
            else:
                yield i, ch, False


def _strip_trailing_commas(text: str) -> str:
    out = list(text)
    last_comma = None
    for i, ch, in_str in _scan(text):
        if in_str:
            last_comma = None
            continue
        if ch == ",":
            last_comma = i
        elif ch in "}]" and last_comma is not None:
            out[last_comma] = ""
            last_comma = None
        elif not ch.isspace():
            last_comma = None
    return "".join(out)


def _close_brackets(text: str) -> str | None:
    """Append missing closing brackets when the object is cut short (not inside a string)."""
    stack = []
    for _, ch, in_str in _scan(text):
        if in_str:
            continue
        if ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if not stack or stack.pop() != ch:
                return None
    if not stack or len(stack) > 3:
        return None
    # refuse if we ended inside a string: that is truncation, not a slip
    if _ends_in_string(text):
        return None
    return text.rstrip() + "".join(reversed(stack))


def _ends_in_string(text: str) -> bool:
    in_str = esc = False
    for ch in text:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
    return in_str


def _untagged_call_hint(reply: str, known_tools: list[str]) -> str:
    """Spot a reply that looks like a tool call written without the tags."""
    stripped = reply.strip()
    candidates = [m.group(1) for m in _BARE_JSON_FENCE_RE.finditer(stripped)]
    if stripped.startswith("{") and stripped.endswith("}"):
        candidates.append(stripped)
    lower = {t.lower() for t in known_tools}
    for c in candidates:
        obj, err = load_json_lenient(c)
        if err or not isinstance(obj, dict):
            continue
        name = obj.get("name")
        if isinstance(name, str) and name.lower() in lower and ("arguments" in obj or "parameters" in obj):
            return "this looks like a tool call but it is not wrapped in <tool_call>...</tool_call> tags, " \
                   "so it was not run"
    return ""


def summarize_call(call: ToolCall) -> str:
    return f"{call.name}({', '.join(f'{k}={_short(v)}' for k, v in call.arguments.items())})"


def _short(v) -> str:
    s = json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else repr(v)
    s = s.replace("\\n", "⏎")
    return s if len(s) <= 60 else s[:57] + "..."


class StreamFilter:
    """Hides tool-call markup from streamed text while passing everything else through.

    feed() returns the text that is safe to show now; text that might be the start
    of an opening tag is held back until it can be decided. While inside a call,
    nothing is shown; on_call_start lets the caller print a short placeholder.
    """

    def __init__(self) -> None:
        self.buf = ""
        self.inside = False
        self.calls_seen = 0
        self.after_call = False  # drop blank lines right after a hidden call

    def feed(self, chunk: str) -> str:
        self.buf += chunk
        out = []
        while self.buf:
            if not self.inside:
                if self.after_call:
                    self.buf = self.buf.lstrip()
                    if not self.buf:
                        break
                    self.after_call = False
                m = _OPEN_RE.search(self.buf)
                if m:
                    out.append(self.buf[:m.start()])
                    self.buf = self.buf[m.end():]
                    self.inside = True
                    self.calls_seen += 1
                    continue
                lt = self.buf.rfind("<")
                if lt != -1 and _could_be_open_tag(self.buf[lt:]):
                    out.append(self.buf[:lt])
                    self.buf = self.buf[lt:]
                else:
                    out.append(self.buf)
                    self.buf = ""
                break
            m = _CLOSE_RE.search(self.buf)
            if m:
                self.buf = self.buf[m.end():]
                self.inside = False
                self.after_call = True
                continue
            # keep only a possible partial closing tag; drop the hidden JSON
            lt = self.buf.rfind("<")
            self.buf = self.buf[lt:] if lt != -1 else ""
            break
        return "".join(out)

    def flush(self) -> str:
        rest = "" if self.inside else self.buf
        self.buf = ""
        return rest


def _could_be_open_tag(s: str) -> bool:
    """True if s (starting with '<') could still grow into an opening tag."""
    if len(s) > 20:
        return False
    body = s[1:].lstrip().lower()
    return any(t.startswith(body) or body.startswith(t) and body[len(t):].strip() == "" for t in OPEN_TAGS)

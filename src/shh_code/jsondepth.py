"""JSON from the network with an explicit nesting limit.

Whether json.loads gives up on deeply nested input depends on the interpreter: 3.11 raises RecursionError on a
2000-deep list, 3.12 parses it. So text from a server is scanned first, without recursion and in one pass, and
anything nested deeper than MAX_DEPTH is refused as TooDeep (a ValueError, so the callers' "not JSON" handling
covers it) before json.loads sees it. Real replies (search results, attestation documents, MCP messages, price
lists) nest a few levels deep.
"""
from __future__ import annotations

import json
import re
from typing import Any

MAX_DEPTH = 200
_SPECIAL = re.compile(r'[\[\]{}"\\]')


class TooDeep(ValueError):
    pass


def check_depth(text: str, limit: int = MAX_DEPTH) -> None:
    """Raise TooDeep if `text` opens more than `limit` arrays or objects inside one another. Brackets inside
    strings do not count. Malformed text is left for json.loads to refuse."""
    depth = 0
    in_string = False
    skip = -1  # the position of a character escaped by a backslash inside a string
    for m in _SPECIAL.finditer(text):
        pos, ch = m.start(), m.group()
        if pos == skip:
            continue
        if in_string:
            if ch == "\\":
                skip = pos + 1
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "[{":
            depth += 1
            if depth > limit:
                raise TooDeep(f"JSON nested more than {limit} levels deep")
        elif ch in "]}":
            depth -= 1


def loads(data: str | bytes | bytearray, limit: int = MAX_DEPTH) -> Any:
    """json.loads, after check_depth. Bytes are decoded as json.loads would (UTF-8, -16 or -32)."""
    if isinstance(data, (bytes, bytearray)):
        data = bytes(data).decode(json.detect_encoding(data), "surrogatepass")
    check_depth(data, limit)
    return json.loads(data)

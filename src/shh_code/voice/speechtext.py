"""Turn a streamed Markdown reply into sentences worth saying aloud.

What a listener needs is the prose. So emphasis, headings, list markers and quote markers go, a link is read
as its text, inline code as its contents, bare URLs are dropped, a fenced code block becomes "Code block
omitted." and a table "Table with 3 rows omitted.".

Text arrives in arbitrary pieces while the reply streams, and speech should start before the reply ends.
SpeechText.feed() takes each piece and returns the sentences it completed. Whole lines are classified
(fence, table, heading, list item, quote, rule, prose); a line still arriving is spoken early only once its
first characters show it is prose, a heading or a list item, never a table row or a fence that would be
read out before its type is known. A sentence ends at ., ! or ? followed by whitespace, outside inline
code and link brackets, and not after a common abbreviation; a long run without one is cut at a space.
finish() returns whatever is left once the reply is complete.
"""
from __future__ import annotations

import re

CODE_OMITTED = "Code block omitted."
MAX_SENTENCE = 280  # characters; longer runs without an end mark are cut at a space so speech keeps up

_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+")
_LIST = re.compile(r"^\s*(?:[-*+]|\d{1,9}[.)])\s+(?:\[[ xX]\]\s+)?")
_QUOTE = re.compile(r"^\s*(?:>\s?)+")
_RULE = re.compile(r"^\s{0,3}([-*_])(?:\s*\1){2,}\s*$")
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
_END = re.compile(r"[.!?…][\"'”’)\]*_]*\s+")
_ABBREV = re.compile(r"(?:\b(?:e\.g|i\.e|etc|vs|mr|mrs|ms|dr|st|no|fig|cf|approx)\.|\b[A-Za-z]\.)$", re.I)

_INLINE = [
    (re.compile(r"!\[([^\]]*)\]\([^)]*\)"), r"\1"),  # images: their alt text
    (re.compile(r"\[\^[^\]]*\]"), ""),  # footnote references
    (re.compile(r"\[([^\]]+)\]\([^)]*\)"), r"\1"),  # links: their text
    (re.compile(r"\[([^\]]+)\]\[[^\]]*\]"), r"\1"),  # reference links
    (re.compile(r"<(?:https?://|mailto:)[^>]*>"), ""),  # autolinks
    (re.compile(r"</?[A-Za-z][^>]*>"), ""),  # HTML tags
    (re.compile(r"(`+)(.+?)\1"), r"\2"),  # inline code: its contents
    (re.compile(r"\bhttps?://\S+|\bwww\.\S+"), ""),  # bare URLs
    (re.compile(r"(\*{1,3})(?=\S)(.+?)(?<=\S)\1"), r"\2"),  # emphasis with stars
    (re.compile(r"(?<!\w)(_{1,3})(?=\S)(.+?)(?<=\S)\1(?!\w)"), r"\2"),  # with underscores, not inside words
    (re.compile(r"~~(.+?)~~"), r"\1"),  # strikethrough
    (re.compile(r"\\([\\`*_{}\[\]()#+\-.!|])"), r"\1"),  # backslash escapes
    (re.compile(r"\*+|(?<!\w)_+|_+(?!\w)|~~"), ""),  # stray markers
    (re.compile(r"\(\s*\)|\[\s*\]"), ""),  # brackets emptied by a dropped URL
    (re.compile(r"\s+"), " "),
    (re.compile(r"\s+([,.;:!?])"), r"\1"),
]


def clean_inline(text: str) -> str:
    """One stretch of Markdown prose as plain text to speak."""
    for pattern, repl in _INLINE:
        text = pattern.sub(repl, text)
    return text.strip()


def _speakable(text: str) -> bool:
    return any(c.isalnum() for c in text)


def _balanced(text: str) -> bool:
    """No unclosed inline code or link bracket, so a sentence cut here would not split one."""
    return text.count("`") % 2 == 0 and text.count("[") <= text.count("]") and text.count("(") <= text.count(")")


def _table_note(rows: int) -> str:
    return f"Table with {rows} row{'' if rows == 1 else 's'} omitted." if rows else "Table omitted."


class SpeechText:
    def __init__(self) -> None:
        self.buf = ""  # the line still arriving
        self.used = 0  # how much of it has already gone into the paragraph
        self.kind: str | None = None  # how the line still arriving was classified (None: not yet)
        self.joined = False  # whether the line still arriving has added anything to the paragraph yet
        self.para = ""  # prose not yet spoken
        self.fence: str | None = None  # the open code fence's marker
        self.table_rows: int | None = None  # data rows of the open table
        self.indented_code = False  # inside a code block written by indenting it four spaces
        self.after_blank = True  # the previous line was blank (or there was none): an indented block may start
        self.in_list = False  # the last block was a list, whose indented lines continue its items

    # ------------------------------------------------------------------ public

    def feed(self, text: str) -> list[str]:
        out: list[str] = []
        self.buf += text
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            out += self._line(line)
            self.used, self.kind, self.joined = 0, None, False
        out += self._partial()
        return out

    def finish(self) -> list[str]:
        out: list[str] = []
        if self.buf:
            out += self._line(self.buf)
            self.buf, self.used, self.kind, self.joined = "", 0, None, False
        if self.fence is not None or self.indented_code:
            self.fence, self.indented_code = None, False
            out.append(CODE_OMITTED)
        out += self._end_table()
        out += self._flush()
        return out

    # ------------------------------------------------------------------ lines

    def _line(self, line: str) -> list[str]:
        out: list[str] = []
        if self.fence is not None:
            m = _FENCE.match(line)
            if m and m.group(1)[0] == self.fence[0] and len(m.group(1)) >= len(self.fence) \
                    and not line[m.end():].strip():
                self.fence = None
                out.append(CODE_OMITTED)
            return out
        stripped = line.strip()
        indented = line.startswith(("    ", "\t"))
        if self.indented_code:
            if not stripped or indented:
                return out  # blank lines and further indented lines stay in the code block
            self.indented_code = False
            out.append(CODE_OMITTED)
        if self.kind is None and indented and stripped and self.after_blank and not self.in_list \
                and not self.para and self.table_rows is None:
            self.indented_code, self.after_blank = True, False
            return out  # an indented code block: it cannot interrupt a paragraph, so only after a blank line
        if self.kind is None:
            m = _FENCE.match(line)
            if m:
                out += self._flush() + self._end_table()
                self.fence = m.group(1)
                return out
            if stripped.startswith("|") or (self.table_rows is not None and "|" in stripped):
                out += self._flush()
                if self.table_rows is None:
                    self.table_rows = 0  # the header row is not counted
                elif not _TABLE_SEP.match(stripped):
                    self.table_rows += 1
                return out
        out += self._end_table()
        self.after_blank = not stripped
        if not stripped or (self.kind is None and _RULE.match(line)):
            return out + self._flush()
        kind, start = (self.kind, 0) if self.kind else self._classify(line)
        if not indented:
            self.in_list = kind == "item"
        if self.kind is None and kind in ("heading", "item"):
            out += self._flush()
        self._add(line[max(start, self.used):])
        if kind == "heading":
            return out + self._flush()
        return out + self._sentences()

    def _partial(self) -> list[str]:
        """Prose of the line still arriving, once its start shows what it is."""
        line = self.buf
        if self.fence is not None or self.table_rows is not None:
            return []
        out: list[str] = []
        if self.kind is None:
            head = line.lstrip()
            if self.indented_code or len(head) < 4 or head[0] in "|`~<" or line.startswith(("    ", "\t")) \
                    or _RULE.match(line) \
                    or (head[0] in "-*_" and len(set(head.replace(" ", ""))) == 1):
                return []
            kind, start = self._classify(line)
            if kind in ("heading", "item"):
                out += self._flush()
            elif head[0] in "#" or (head[0] in "-*+" and not head.startswith(("**", "__"))):
                return []  # "#tag" or "-x": wait for the whole line
            self.kind, self.used = kind, start
        self._add(line[self.used:])
        self.used = len(line)
        if self.kind == "heading":
            return out  # a heading is said whole, when its line ends
        return out + self._sentences()

    def _classify(self, line: str) -> tuple[str, int]:
        for kind, pattern in (("heading", _HEADING), ("item", _LIST), ("quote", _QUOTE)):
            m = pattern.match(line)
            if m:
                return kind, m.end()
        return "prose", 0

    def _add(self, piece: str) -> None:
        """Append part of the current line to the paragraph; its first part is joined to earlier lines by a space."""
        if not piece:
            return
        if not self.joined and self.para and not self.para.endswith(" "):
            self.para += " "
        self.joined = True
        self.para += piece

    def _end_table(self) -> list[str]:
        if self.table_rows is None:
            return []
        rows, self.table_rows = max(self.table_rows, 0), None
        return [_table_note(rows)]

    # ------------------------------------------------------------------ sentences

    def _sentences(self) -> list[str]:
        out: list[str] = []
        while True:
            cut = self._boundary()
            if cut is None:
                break
            out += self._say(self.para[:cut])
            self.para = self.para[cut:].lstrip()
        return out

    def _boundary(self) -> int | None:
        para = self.para
        for m in _END.finditer(para):
            head = para[:m.end()]
            if _ABBREV.search(para[:m.start() + 1]) or not _balanced(head):
                continue
            return m.end()
        if len(para) > MAX_SENTENCE:
            space = para.rfind(" ", 0, MAX_SENTENCE)
            if space > 0 and _balanced(para[:space]):
                return space + 1
        return None

    def _flush(self) -> list[str]:
        out = self._sentences()
        rest, self.para = self.para, ""
        return out + self._say(rest)

    @staticmethod
    def _say(raw: str) -> list[str]:
        text = clean_inline(raw)
        return [text] if _speakable(text) else []


def to_speech(markdown: str) -> list[str]:
    """A whole Markdown text as the sentences to speak."""
    t = SpeechText()
    return t.feed(markdown) + t.finish()

"""Styled previews for the Write, Edit and MultiEdit permission questions.

The user approves exactly what will be written, so a preview must show every character of it. That rules out
rendering Markdown (or anything else) into different text: rich's Markdown would show "[text](url)" as "text",
drop "<!-- comments -->" and raw HTML, reflow paragraphs, eat trailing spaces and expand tabs. Instead each line
is first made safe exactly as the plain preview is (ui.sanitize: control, bidi and zero-width characters become
visible escapes such as \\x1b or \\u202e), and styling is then laid over that very text as spans (a colour per
character run), never by changing it. Strip the colour codes and the frame from a styled preview, join each line
that was wrapped onto the screen's next row (those rows start with the continuation bar CONT instead of BAR), and
what is left is the sanitised plain text of the same lines, character for character: for an Edit or MultiEdit
exactly the plain preview, for a Write its first lines (tests/test_preview.py checks this over an adversarial
set). Paths in the header and in notes have their line breaks and tabs escaped too (ui.sanitize_line), so a file
name cannot draw rows of its own.

What gets styled:
- code files: syntax colours by file extension (Pygments, the reply's code-block theme markdown.CODE_THEME, on
  its background), like a fenced code block in a reply;
- Markdown files (.md, .markdown, ...): the source itself on the same code panel, styled much as a reply looks:
  heading lines bold, `code` spans, emphasis, link text and link targets (the URL stays on screen), quotes and
  list markers, and fenced code highlighted by the language its fence names. Raw HTML and comments keep their
  text and are coloured so they stand out rather than fade; nothing is underlined, so "_" stays visible;
- diffs: hunk headers with the real line numbers, added lines on green and removed lines on red, with syntax
  colours inside them where the file type is known (each side of a hunk is lexed as one piece);
- everywhere: the escapes sanitize() made visible are drawn reversed, trailing spaces and tabs get a grey
  background (a tab's cells are painted with "erase characters", CSI X, before the tab moves over them), and the
  preview sits in a frame like a batch of tool calls (batchbox.py): a header line with the path, "new file",
  "overwrites a file" or "edit", and the line counts (an edit's counted over its whole diff, before the preview
  is cut short). Our own notes (the truncation notes, a symlink warning) are passed in as notes, never guessed
  from the text; the symlink warning is drawn bold yellow. Last comes the note on line ends that the plain
  preview has too, in the same words (whitespace_note), so a look-alike of \\ or a character drawn in no cell
  at a line's end is named in both.

The colour codes come from us alone (sgr() on our own runs; nothing is parsed as markup, so "[bold]" in a file is
text), and Pygments is only asked for token positions (get_tokens_unprocessed, on the sanitised text as given:
none of the lexer's newline or tab rewriting applies). A lexer whose tokens do not line up with the text is
ignored. A row's background is painted first, right after the bar (the background colour, then "erase to end of
line", CSI K), and the text is written over it, so nothing is erased after the text. Long lines are wrapped here
onto rows that start with CONT (row_breaks): every row, bar included, takes at most the terminal's width less
one column (its own descriptor's width, not COLUMNS; drawn again for the width at the moment the question is
asked), counting each character as the widest any terminal may draw it (safe_cells: East Asian ambiguous
characters such as "…", "§", Greek and Cyrillic, and the box-drawing bar itself, as two cells, as are regional
indicators, code points this Python's Unicode data does not know (a newer terminal may draw them as wide emoji)
and characters rich counts as none that are not combining marks; a combining mark counts a cell after the first
two on one character). Rows come out shorter on most terminals, but no row is left for any terminal to wrap
without a bar; an escape that fits on one row is not split.
Nothing is cut off within the budget: a preview shows at most MAX_PREVIEW_CHARS characters (escapes counted as
shown) over all its lines, and a cut is always announced ("... [N more characters on the line above]", then
"... (N more lines)").

agent.py decides when to style (styling_for): only with the Markdown display on (a terminal, no NO_COLOR or
TERM=dumb, not -p, not --no-markdown), UTF-8 output, a 256-colour or truecolor terminal, at least MIN_WIDTH
columns, and for a Write only content of at most MAX_STYLED_CHARS (256K characters) without NUL bytes (a binary
file); an Edit or MultiEdit only when its diff is of the file itself (a missing, binary or over-2-MiB file, or an
edit that would not apply, keeps the plain diff of the strings alone). Otherwise, or if styling fails, the plain
preview is shown; for a Write that is its line count and then its first WRITE_LINES lines (plain_write_detail).
Permissions writes the plain preview before the question too, wrapped by plain_rows so that its rows also stay
inside the terminal's width less one, each row a line wraps onto starting with "↪ " ("> " without UTF-8).

Cost is bounded: lexing is skipped for any piece over MAX_LEX_CHARS, a line's spans for a line over MAX_SPAN_LINE
or with more than MAX_LINE_SPANS of them, and Markdown inline styles for a line over MAX_MARKDOWN_LINE; drawing is
one sweep over the sorted span boundaries. Lexers for a file are looked up by its name only (cached per suffix),
never guessed from content; fenced code in Markdown uses the lexer its fence's info string names, when that is a
short plain name (MAX_FENCE_NAME characters at most, cached).
"""
from __future__ import annotations

import bisect
import functools
import os
import re
import shutil
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import PurePath

MIN_WIDTH = 60  # columns: below this the frame and colours crowd the text, so the plain preview is shown
MIN_ROWS_WIDTH = 20  # columns: rows are never laid out for a narrower terminal (0 columns means none known)
MAX_MARKS = 2  # combining marks on one character counted as taking no cells; each further one counts a cell
MAX_STYLED_CHARS = 256 * 1024  # characters: a Write's content above this gets the plain preview
MAX_LEX_CHARS = 20_000  # one piece of text (a file's shown lines, one side of a hunk) above this is not lexed
MAX_SPAN_LINE = 10_000  # a line longer than this gets its row's colours only (escapes still stand out)
MAX_LINE_SPANS = 5_000  # a line with more style spans than this gets its row's colours only
MAX_MARKDOWN_LINE = 2_000  # a Markdown line longer than this gets no inline styles (bounds the regex work)
MAX_FENCE_NAME = 32  # a fence's language name longer than this (or not a plain name) gets no lexer
MAX_PREVIEW_CHARS = MAX_STYLED_CHARS  # characters (after escaping) shown in all of a preview's lines together
WRITE_LINES = 30  # lines of a Write's content shown, then "... (N more lines)" like an Edit's diff
MARKDOWN_SUFFIXES = frozenset({".md", ".markdown", ".mdown", ".mkd", ".mkdn", ".mdx"})

PANEL = "#f8f8f2 on #272822"  # monokai's own text on its own background: readable on any terminal theme
ADDED_BG = "#20391f"
REMOVED_BG = "#481e1e"
TRAILING = "on grey35"
ESCAPED = "reverse"
NOTE = "dim italic"
WARN = "bold yellow"  # our warnings inside a preview (a write through a symlink)
HUNK = "cyan"
MARKUP = "#e6db74"  # raw HTML and comments in Markdown: noticeable, never faint

START, BAR, CONT, END, SEP = "╭─ ", "│  ", "│↪ ", "╰─", " · "
BAR_CELLS = 3  # START, BAR and CONT are each three cells wide on most terminals ...
# ... but the box-drawing characters are East Asian "ambiguous" and two cells wide on a terminal set so: rows are
# laid out by the widest any terminal may draw them (safe_cells)
PLAIN_CONT, PLAIN_CONT_ASCII = "↪ ", "> "  # starts a row the plain detail wraps onto (see plain_rows)


class StyledDetail(str):
    """A permission detail: the plain text (the str itself, used wherever a string is expected, exactly as
    before) plus the styled preview that Permissions prints instead, when there is one: `styled`, drawn for a
    terminal `width` columns wide, and `render`, which draws it again for another width (Permissions does so
    when the window's width has changed by the time the question is asked)."""

    styled: str
    width: int | None
    render: Callable[[int], str] | None

    def __new__(cls, plain: str, styled: str, render: Callable[[int], str] | None = None,
                width: int | None = None) -> StyledDetail:
        obj = super().__new__(cls, plain)
        obj.styled, obj.render, obj.width = styled, render, width
        return obj

    def styled_for(self, width: int) -> str:
        """The styled preview for a terminal `width` columns wide ("" when too narrow for one)."""
        if self.render is None or width == self.width:
            return self.styled
        return self.render(width) if width >= MIN_WIDTH else ""


@dataclass
class EditParts:
    """An Edit or MultiEdit preview in parts: our notes above the diff ((text, "warn" or "note")), the diff lines
    shown, our truncation note, and the added and removed lines counted over the whole diff."""

    notes: list[tuple[str, str]] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)
    more: str | None = None
    added: int = 0
    removed: int = 0
    cut: str | None = None  # the last line shown was cut at the character budget: our note saying how much
    shell_rule: bool = False  # the file is shell_like: every line's end is checked by the shell rule (whitespace_note)

    def plain(self) -> str:
        """The plain preview: the styled one's lines, then our truncation notes and our note on line ends."""
        return "\n".join([t for t, _ in self.notes] + self.lines
                         + [n for n in (self.cut, self.more, self.whitespace()) if n])

    def whitespace(self) -> str:
        """Our note on the diff rows whose end could mislead or that hold a tab (whitespace_note), or "", naming
        each row by its file line number (diff_row_names). The plain and the styled preview both end with it."""
        # the diff rows' content, without the +, - or space each one starts with, is what the note looks at
        return whitespace_note([ln[1:] for ln in self.lines], diff_row_names(self.lines), cut=self.cut is not None,
                               shell_rule=self.shell_rule)


_HUNK = re.compile(r"@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@")
_SECTION = re.compile(r"edit (\d+)\b")


def diff_row_names(lines: list[str]) -> list[tuple[str, int, str] | None]:
    """How whitespace_note names each diff line: ("added line", 4, ""), ("removed line", 2, ""), ("unchanged
    line", 7, ""), numbered as the hunk headers say (the new file for added and unchanged lines, the old file
    for removed ones), None for a hunk header or a note of ours. Under MultiEdit's "edit N:" sections, whose
    diffs each count from 1, the qualifier says which edit (" of edit 2")."""
    names: list[tuple[str, int, str] | None] = []
    old = new = 1
    qual = ""
    for ln in lines:
        role = diff_role(ln)
        if role == "hunk":
            m = _HUNK.match(ln)
            if m:
                old, new = int(m.group(1)), int(m.group(2))
            names.append(None)
        elif role == "note":
            m = _SECTION.match(ln)
            if m:
                qual, old, new = f" of edit {m.group(1)}", 1, 1
            names.append(None)
        elif role == "del":
            names.append(("removed line", old, qual))
            old += 1
        else:
            names.append(("added line" if role == "add" else "unchanged line", new, qual))
            new += 1
            old += role == "ctx"
    return names


def edit_parts(lines: list[str], limit: int, unit: str, notes: list[tuple[str, str]] | None = None,
               shell_rule: bool = False) -> EditParts:
    """EditParts for these diff lines, cut to `limit` lines and MAX_PREVIEW_CHARS characters with
    "... (N more <unit>)"; the counts cover all of them; `shell_rule`: the file is shell_like."""
    roles = [diff_role(ln) for ln in lines]
    shown, cut = fit_budget(lines[:limit])
    _, more = cap(lines, len(shown), unit)
    return EditParts(list(notes or []), shown, more, roles.count("add"), roles.count("del"), cut, shell_rule)


# ---------------------------------------------------------------- when

def color_system(out) -> str | None:
    """The colour system rich finds for `out` ("256", "truecolor", ...), or None."""
    from .markdown import make_console

    return make_console(out).color_system


def terminal_width(stream) -> int:
    """The width of the terminal `stream` writes to, asked of its own descriptor (COLUMNS may be exported
    larger than the window, and shutil believes it first); 80 for a terminal that reports no columns (a pty
    nobody gave a size: COLUMNS says nothing about the window there either); for a stream without a terminal
    descriptor, shutil's answer. A fake stream may carry a `size` of its own, (columns, lines), as for
    logo.terminal_size."""
    size = getattr(stream, "size", None)
    if size is not None and int(size[0]) > 0:
        return int(size[0])
    try:
        columns = os.get_terminal_size(stream.fileno()).columns
        # a pty nobody gave a size reports 0 columns: that says nothing about the window, and neither does an
        # exported COLUMNS, which shutil would believe
        return columns if columns > 0 else 80
    except (AttributeError, ValueError, OSError):
        pass
    columns = shutil.get_terminal_size((80, 24)).columns
    return columns if columns > 0 else 80


def styling_for(ui, interactive: bool, width: int) -> str | None:
    """The colour system to style previews with, or None for the plain preview (see the module notes)."""
    ui = getattr(ui, "parent", ui)  # a sub-agent's SubUI: its questions are asked on the parent's terminal
    if not interactive or getattr(ui, "markdown", False) is not True or getattr(ui, "utf8", False) is not True:
        return None
    if width < MIN_WIDTH:
        return None
    try:
        system = color_system(ui.out)
    except Exception:  # noqa: BLE001 - styling is optional; the plain preview always works
        return None
    return system if system in ("256", "truecolor") else None


# ---------------------------------------------------------------- lines

def split_lines(text: str, strip_cr: bool = True) -> tuple[list[str], bool]:
    """(the lines of `text` split at "\\n" only, whether a CRLF ending was taken off every line). Other line
    breaks (\\r, \\f, \\x1c, \\u2028, ...) stay inside their line, where they are shown as escapes and do not
    shift the line numbers. With strip_cr, "\\r" is taken off only when every line that ends ends in CRLF; in a
    file with mixed endings each "\\r" stays and is shown."""
    if not text:
        return [], False
    lines = text.split("\n")
    if text.endswith("\n"):
        lines.pop()
    ended = len(lines) if text.endswith("\n") else len(lines) - 1  # the lines that had a line end
    crlf = strip_cr and ended > 0 and all(ln.endswith("\r") for ln in lines[:ended])
    if crlf:
        lines = [ln[:-1] for ln in lines[:ended]] + lines[ended:]
    return lines, crlf


def more_note(n: int, unit: str = "lines") -> str:
    """Our "... (N more <unit>)" note, "line" or "diff line" for one."""
    return f"... ({n} more {unit[:-1] if n == 1 and unit.endswith('s') else unit})"


def cap(lines: list[str], limit: int, unit: str = "lines") -> tuple[list[str], str | None]:
    """(the first `limit` lines, our "... (N more <unit>)" note or None)."""
    if len(lines) <= limit:
        return lines, None
    return lines[:limit], more_note(len(lines) - limit, unit)


def _fit_chars(line: str, room: int) -> int:
    """How many characters of `line` take at most `room` characters once escaped (ui.sanitize)."""
    table = _escape_table()
    if len(line[:room].translate(table)) == min(room, len(line)):  # nothing escaped in them
        return min(room, len(line))
    used = 0
    for i, ch in enumerate(line):
        esc = table.get(ord(ch))
        used += len(esc) if esc else 1
        if used > room:
            return i
    return len(line)


def fit_budget(lines: list[str], budget: int = MAX_PREVIEW_CHARS) -> tuple[list[str], str | None]:
    """(the lines that fit in `budget` characters as shown, escapes included, the last one cut when it does not
    fit whole; our note on that cut, "... [N more characters on the line above]", or None). Only the characters
    shown are looked at, so a huge line costs no more than the budget."""
    used = 0
    for i, line in enumerate(lines):
        room = budget - used
        k = _fit_chars(line, room)
        if k < len(line):
            left = len(line) - k
            return [*lines[:i], line[:k]], f"... [{left} more character{'' if left == 1 else 's'} on the line above]"
        used += len(line.translate(_escape_table()))
    return lines, None


def write_parts(content: str, limit: int = WRITE_LINES, strip_cr: bool = True) -> tuple[list[str], str | None, bool]:
    """(the first `limit` lines of a Write's content as split_lines gives them, the "... (N more lines)" note or
    None, whether CRLF ends were taken off; never without `strip_cr`, for a shell-like file, where the shell keeps
    the "\\r" and a \\ before it does not continue the line). Only those first lines are split, so huge content
    costs little."""
    from .tools import count_lines

    lines: list[str] = []
    pos, size = 0, len(content)
    while len(lines) < limit and pos < size:
        j = content.find("\n", pos)
        if j < 0:
            lines.append(content[pos:])
            pos = size
        else:
            lines.append(content[pos:j])
            pos = j + 1
    ended = content.count("\n")
    crlf = strip_cr and ended > 0 and content.count("\r\n") == ended
    if crlf:  # every line end is CRLF: the "\r" goes, as split_lines takes it off (only lines that had an end)
        lines = [ln[:-1] if i < ended else ln for i, ln in enumerate(lines)]
    total = count_lines(content)
    more = more_note(total - len(lines)) if total > len(lines) else None
    return lines, more, crlf


def shown_write(content: str, strip_cr: bool = True) -> tuple[list[str], list[str], bool]:
    """(the lines of a Write's content its preview shows: the first WRITE_LINES, within MAX_PREVIEW_CHARS; our
    notes after them: the cut, "... (N more lines)"; whether CRLF ends were taken off, never without
    `strip_cr`)."""
    from .tools import count_lines

    lines, more, crlf = write_parts(content, strip_cr=strip_cr)
    lines, cut = fit_budget(lines)
    if cut is not None:
        total = count_lines(content)
        more = more_note(total - len(lines)) if total > len(lines) else None
    return lines, [n for n in (cut, more) if n], crlf


def write_lines(content: str) -> list[str]:
    """The lines of a Write's content as its preview shows them (unsanitised), with our notes after them."""
    lines, notes, _ = shown_write(content)
    return lines + notes


def write_facts(content: str, crlf: bool) -> list[str]:
    """What the lines alone do not show: CRLF ends, a missing final newline."""
    facts = ["CRLF line ends"] if crlf else []
    if content and not content.endswith("\n"):
        facts.append("no newline at the end")
    return facts


def write_shell(path: str, content: str) -> bool:
    """Whether a Write of `content` to `path` is to a shell_like file (its first line counts for a name without
    a suffix). Such a file keeps its "\\r" in the preview and has its line ends checked by the shell rule."""
    first = content[:content.find("\n")] if "\n" in content[:4096] else content[:4096]
    return shell_like(path, first)


def write_note(path: str, content: str, lines: list[str], notes: list[str]) -> str:
    """Our note on the shown `lines` of a Write (whitespace_note), by the shell rule when the file is shell_like
    (write_shell), or ""; `notes` are shown_write's."""
    return whitespace_note(lines, cut=bool(notes) and notes[0].startswith("... ["),
                           shell_rule=write_shell(path, content))


def shown_path(path: str, escape: bool = True) -> str:
    """`path` for a header, on one line (ui.sanitize_line; the rest of it left as it is without `escape`, for
    _frame, which escapes and marks it itself), with the blanks at its ends that the file tools drop
    (tools.clean_path) shown as escapes (a space as \\x20, U+3000 as \\u3000), so a name with a blank after it
    cannot look like a file of its own."""
    from .ui import sanitize_line

    core = path.strip()
    if core == path or not core:
        return sanitize_line(path) if escape else path
    lead, trail = path[:path.index(core)], path[path.index(core) + len(core):]

    def esc(text: str) -> str:
        return "".join("\\x20" if ch == " " else sanitize_line(ch) if sanitize_line(ch) != ch
                       else f"\\u{ord(ch):04x}" for ch in text)

    return esc(lead) + (sanitize_line(core) if escape else core) + esc(trail)


def path_trimmed(path: object) -> bool:
    """Whether the file tools drop blanks at the ends of `path` (tools.clean_path): previews then say so."""
    return isinstance(path, str) and bool(path.strip()) and path.strip() != path


TRIMMED = "blanks at the path's ends dropped"  # the fact (Write) or note (Edit, MultiEdit) saying so


def plain_write_detail(path: str, content: str) -> str:
    """The plain Write preview: "(N lines to path, facts)", then the first WRITE_LINES lines, each after ": "
    (so no line of the file can pass for the count line or for our notes), then our notes: the last line cut at
    MAX_PREVIEW_CHARS characters in all, "... (N more lines)". The permission question makes every control
    character in it visible (ui.sanitize); a NUL shows as \\x00."""
    from .tools import count_lines

    n = count_lines(content)
    lines, notes, crlf = shown_write(content, not write_shell(path, content))
    facts = "".join(f", {f}" for f in [*write_facts(content, crlf), *([TRIMMED] if path_trimmed(path) else [])])
    head = f"  ({n} line{'' if n == 1 else 's'} to {shown_path(str(path))}{facts})"
    spaces = write_note(path, content, lines, notes)
    return "\n".join([head, *(f"  : {ln}" for ln in lines), *(f"  {note}" for note in notes),
                      *([f"  {spaces}"] if spaces else [])])


# what makes a character drawn like a backslash, by its Unicode name: at a line's end it can pass for one
_BACKSLASH_NAMES = re.compile(
    r"REVERSE SOLIDUS|BACKSLASH|FALLING DIAGONAL|SET MINUS|DIAGONAL UPPER LEFT TO LOWER RIGHT")

# files whose every line the note checks by the shell rule (see whitespace_note): by suffix, by name
SHELL_SUFFIXES = frozenset({".sh", ".bash", ".zsh", ".ksh", ".fish", ".command", ".ps1", ".psm1", ".mk",
                            ".dockerfile"})
SHELL_NAMES = frozenset({"makefile", "gnumakefile", "dockerfile", "containerfile", ".bashrc", ".bash_profile",
                         ".bash_login", ".bash_logout", ".profile", ".zshrc", ".zshenv", ".zprofile", ".zlogin",
                         ".envrc"})


def shell_like(path: str | None, first_line: str | None = None) -> bool:
    """Whether a file is a shell script or something run line by line much like one, where a line's end decides
    what runs: by suffix (SHELL_SUFFIXES: .sh, .bash, .zsh, .ps1, ...), by name (SHELL_NAMES: Makefile,
    Dockerfile and Dockerfile.*, the shells' dotfiles), or a name without a suffix whose `first_line` starts with
    "#!". The path is judged as the file tools use it (tools.clean_path: blanks at its ends dropped, so a name
    ending in ".sh " is a .sh file)."""
    from .tools import clean_path

    p = PurePath(clean_path(path) if path else "")
    name = p.name.lower()
    if name in SHELL_NAMES or name.startswith(("dockerfile.", "containerfile.")):
        return True
    if p.suffix.lower() in SHELL_SUFFIXES:
        return True
    return not p.suffix and first_line is not None and first_line.startswith("#!")


def _blank(ch: str) -> bool:
    """Whether a terminal draws `ch` (one that ui.sanitize leaves as it is) as blank: anything str.isspace()
    calls space, and the blank braille pattern U+2800 (style_runs marks the same ones, see trailing_blanks)."""
    return ch.isspace() or ch == "\u2800"


def _mark(ch: str) -> bool:
    """Whether `ch` is a combining mark drawn over the character before it (Mn or Me)."""
    import unicodedata

    return unicodedata.category(ch) in ("Mn", "Me")


def zero_cell(ch: str) -> bool:
    """Whether a terminal may draw `ch` in no cell of its own (not a tab): what safe_cells or rich counts as no
    cells (combining marks, Hangul vowel and final jamo, ...). _ours passes over the same characters."""
    if ch == "\t":
        return False
    from rich.cells import get_character_cell_size

    return safe_cells(ch) == 0 or get_character_cell_size(ch) == 0


def plain_end(ch: str) -> bool:
    """Whether a line that ends in `ch` (after ui.sanitize) needs no word from us under the shell rule: printable
    ASCII (U+0021 to U+007E) other than \\."""
    return "!" <= ch <= "~" and ch != "\\"


def backslash_like(ch: str) -> bool:
    """Whether `ch` is not a backslash but is drawn like one: its compatibility form holds one (＼, ﹨), or its
    Unicode name says so (REVERSE SOLIDUS, SET MINUS, FALLING DIAGONAL, ...: ⧵, ⧹, ∖, ⟍, ╲, ...)."""
    import unicodedata

    if ch.isascii():
        return False
    return "\\" in unicodedata.normalize("NFKC", ch) or bool(_BACKSLASH_NAMES.search(unicodedata.name(ch, "")))


def trailing_blanks(line: str) -> tuple[int, int]:
    """(where the blanks at the end of `line` start, where the characters drawn in no cell (zero_cell) after them
    start): those at the very end are passed over first, so "a \\u0301" ends in a blank too. Both are len(line)
    when the line ends in neither; a line whose last marks sit on a character that is not blank has no blanks at
    its end."""
    marks = len(line)
    while marks and zero_cell(line[marks - 1]):
        marks -= 1
    start = marks
    while start and _blank(line[start - 1]):
        start -= 1
    return (start, marks) if start < marks else (len(line), len(line))


def _blank_name(ch: str, count: int) -> str:
    """'a space', '2 tabs', 'a no-break space (U+00A0)', ..."""
    import unicodedata

    if ch in " \t":
        name, code = ("space" if ch == " " else "tab"), ""
    else:
        name, code = unicodedata.name(ch, "blank character").lower(), f" (U+{ord(ch):04X})"
    return f"{'an' if name[0] in 'aeiou' else 'a'} {name}{code}" if count == 1 else f"{count} {name}s{code}"


def _blank_kinds(text: str) -> str:
    """The blank characters in `text` by kind, in the order they first come: 'a space and a tab'."""
    counts: dict[str, int] = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    names = [_blank_name(ch, k) for ch, k in counts.items()]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _zero_kinds(text: str) -> str:
    """The characters drawn in no cell in `text`: 'a combining mark', '2 combining marks and a character drawn
    in no cell of its own (U+1161)'. Combining marks (Mn and Me) are named as such, by code point too when they
    are drawn like a backslash (backslash_like: 'a combining mark drawn like a backslash (U+20E5)'); other
    characters drawn in no cell by code point."""
    marks = sum(1 for ch in text if _mark(ch) and not backslash_like(ch))
    slashes = [ch for ch in text if _mark(ch) and backslash_like(ch)]
    others = [ch for ch in text if not _mark(ch)]
    names = []
    if marks:
        names.append("a combining mark" if marks == 1 else f"{marks} combining marks")
    if slashes:
        codes = ", ".join(dict.fromkeys(f"U+{ord(ch):04X}" for ch in slashes))
        names.append(f"a combining mark drawn like a backslash ({codes})" if len(slashes) == 1
                     else f"{len(slashes)} combining marks drawn like a backslash ({codes})")
    if others:
        codes = ", ".join(dict.fromkeys(f"U+{ord(ch):04X}" for ch in others))
        names.append(f"a character drawn in no cell of its own ({codes})" if len(others) == 1
                     else f"{len(others)} characters drawn in no cell of their own ({codes})")
    return " and ".join(names)


def _char(ch: str) -> str:
    """`ch` as our note names it: drawn, then its code point, "⧹ (U+29F9)"; a right-to-left character by its code
    point alone, since drawing it could reorder the note around it on a terminal that applies bidi."""
    import unicodedata

    code = f"U+{ord(ch):04X}"
    return code if unicodedata.bidirectional(ch) in ("R", "AL", "AN") else f"{ch} ({code})"


def _ending(line: str, plural: bool, shell_rule: bool, crs: int = 0) -> tuple[str, bool, int]:
    """(what our note says of the end of `line` (as shown, sanitised), "" for nothing; whether that names
    something before the blanks it ends in; where that end starts, the tabs before it being named apart).

    The end is the run of blanks (_blank) and characters drawn in no cell (zero_cell) the line ends in, and the
    character before it. Under the shell rule (`shell_rule`) an end is plain only when there is no such run and the
    last character is plain_end (printable ASCII other than \\); anything else is named: the blanks by kind,
    the characters drawn in no cell (combining marks, or by code point), a \\, and any other character by its
    code point ("ends in ⧹ (U+29F9)"). Otherwise blanks, a \\ or a backslash look-alike (backslash_like)
    before blanks or before characters drawn in no cell, a look-alike at the very end, and characters drawn in
    no cell that are not just combining marks on an ordinary character are named; a combining mark drawn like a
    backslash (U+20E5, ...) is named wherever it sits in the end. Under the shell rule characters drawn in no
    cell between the blanks are named too ("ends in 2 spaces with a combining mark between them").

    `crs`: the line, as written, went on with that many carriage returns, which the shell keeps as part of the
    line (`line` is what comes before them): "ends in a carriage return (U+000D)", and for a \\ right before
    them "ends in a \\ then a carriage return, which does not continue the line"."""
    if crs:
        cr = "a carriage return" if crs == 1 else f"{crs} carriage returns"
        end = "end" if plural else "ends"
        if line.endswith("\\"):
            return (f"{end} in a \\ then {cr}, which does not continue {'them' if plural else 'the line'}",
                    True, len(line) - 1)
        before, named, t = _ending(line, plural, shell_rule) if line else ("", False, 0)
        return (f"{before}, then {cr} (U+000D)" if before else f"{end} in {cr} (U+000D)"), named, t
    t = len(line)
    while t and (_blank(line[t - 1]) or zero_cell(line[t - 1])):
        t -= 1
    m = len(line)
    while m > t and zero_cell(line[m - 1]):
        m -= 1
    blanks = "".join(ch for ch in line[t:m] if _blank(ch))
    first = next((i for i in range(t, m) if _blank(line[i])), m)  # a mark before the first blank sits on `last`
    between = "".join(ch for ch in line[first:m] if not _blank(ch))
    zero = line[m:]
    last = line[t - 1] if t else ""
    end = "end" if plural else "ends"
    slashes = "".join(ch for ch in line[t:first] if backslash_like(ch))  # look-alike marks on `last`
    on = f" with {_zero_kinds(slashes)}" if slashes else ""
    not_one = "which are not backslashes" if (bool(last) and backslash_like(last)) + len(slashes) > 1 else (
        "which is not a backslash")
    if last == "\\":
        after = f"after a \\{on}, which does not continue {'them' if plural else 'the line'}"
    elif last and backslash_like(last):
        after = f"after {_char(last)}{on}, {not_one}"
    elif slashes:
        after = f"after {_zero_kinds(slashes)}, {not_one}"
    elif shell_rule and last and not blanks and not plain_end(last):
        after = f"after {_char(last)}"
    else:
        after = ""
    if blanks:
        said = f"{end} in {_blank_kinds(blanks)}"
        if between and (shell_rule or any(backslash_like(ch) for ch in between)):
            said += f" with {_zero_kinds(between)} between them"
        if zero:
            said += f", then {_zero_kinds(zero)},"
    elif zero:
        if not (shell_rule or after or not last or not all(_mark(ch) and not backslash_like(ch) for ch in zero)):
            return "", False, t  # combining marks on an ordinary character: how accents are written
        said = f"{end} in {_zero_kinds(zero)}"
    elif last == "\\":
        return (f"{end} in a \\" if shell_rule else ""), False, t
    elif backslash_like(last):
        return f"{end} in {_char(last)}, not a backslash", False, t
    elif shell_rule and not plain_end(last):
        return f"{end} in {_char(last)}", False, t
    else:
        return "", False, t
    return (f"{said} {after}" if after else said.rstrip(",")), bool(after), t


def _whitespace_problem(line: str, plural: bool, cut: bool = False, shell_rule: bool = False, crs: int = 0) -> str:
    """What a plain preview does not show of `line` (as shown, sanitised), or might let it pass for: its end
    (_ending) and the tabs before that ("ends in a space after a \\, which does not continue the line, and has
    a tab"); "" when there is nothing. A line `cut` at the character budget does not end where it is cut, so
    nothing is said of its end, only of its tabs. `crs` as for _ending."""
    said, after, t = ("", False, len(line)) if cut else _ending(line, plural, shell_rule, crs)
    parts = [said] if said else []
    tabs = line.count("\t", 0, t)
    if tabs:
        parts.append(f"{'have' if plural else 'has'} {'a tab' if tabs == 1 else f'{tabs} tabs'}")
    return (", and " if after and len(parts) > 1 else ", ").join(parts)


def _ranges(numbers: list[int]) -> list[str]:
    """[2, 3, 4, 7] -> ["2-4", "7"]."""
    out: list[str] = []
    first = prev = numbers[0]
    for n in [*numbers[1:], None]:
        if n is not None and n == prev + 1:
            prev = n
            continue
        out.append(str(first) if first == prev else f"{first}-{prev}")
        if n is not None:
            first = prev = n
    return out


def whitespace_note(lines: list[str], names: list[tuple[str, int, str] | None] | None = None,
                    cut: bool = False, shell_rule: bool = False) -> str:
    """Our note on the shown `lines` (unsanitised) whose end could mislead a reader of plain text, or that hold a
    tab: "(lines 2-11 end in 2 spaces; line 13 ends in a space after a \\, which does not continue the line;
    line 14 ends in ⧹ (U+29F9), not a backslash)". What counts is _ending's: with `shell_rule` (a Bash command, a
    shell_like file) the allow-list rule, under which a line's end is plain only when the line is empty or its
    last character, once sanitised, is printable ASCII other than \\, and every other end is named, by kind or
    by code point; without it, blanks, a \\ or a look-alike before them, a look-alike at the end and
    characters drawn in no cell that are not just combining marks on an ordinary character (a combining mark drawn
    like a backslash is named anywhere in the end). Each line is named by `names` ((noun,
    number, qualifier) such as ("added line", 4, " of edit 2"), None for a row that is not content), else "line"
    and 1, 2, ...; with `cut`, the last line was cut at the character budget, so nothing is said of its end.
    Every such line is named, runs of numbers as ranges, with no cap: the note names only lines that are shown,
    so its length stays in proportion to the shown text. "" when no line needs it. Callers put it after the
    lines, where no line of the content can start."""
    from .ui import sanitize

    groups: dict[tuple[str, str, str, str], list[int]] = {}
    last = len(lines) - 1
    for i, line in enumerate(lines):
        name = names[i] if names is not None else ("line", i + 1, "")
        # under the shell rule a "\\r" at the end is part of the line (a \\ before it continues nothing): named
        rest = line.rstrip("\r") if shell_rule else line
        crs = len(line) - len(rest)
        shown = sanitize(rest)  # what sanitize escapes (\\r, \\x0b, ...) is visible already
        if name is None or not (shown or crs):
            continue
        one = _whitespace_problem(shown, False, cut and i == last, shell_rule, crs)
        if one:
            noun, number, qual = name
            groups.setdefault((noun, qual, one, _whitespace_problem(shown, True, cut and i == last, shell_rule,
                                                                    crs)), []).append(number)
    if not groups:
        return ""
    parts = []
    for (noun, qual, one, many), numbers in groups.items():
        spans = _ranges(sorted(set(numbers)))
        if len(spans) == 1 and "-" not in spans[0]:
            parts.append(f"{noun} {spans[0]}{qual} {one}")
        else:
            parts.append(f"{noun}s {', '.join(spans)}{qual} {many}")
    return f"({'; '.join(parts)})"


@functools.lru_cache(maxsize=1)
def _escape_table() -> dict[int, str]:
    from .ui import _ESCAPES

    return _ESCAPES


@functools.lru_cache(maxsize=1)
def _line_escape_table() -> dict[int, str]:
    from .ui import _LINE_ESCAPES

    return _LINE_ESCAPES


def sanitize_marked(line: str, one_line: bool = False) -> tuple[str, list[tuple[int, int]]]:
    """ui.sanitize(line) (with one_line: ui.sanitize_line) and the spans of it that are escapes standing for a
    hidden character."""
    table = _line_escape_table() if one_line else _escape_table()
    shown = line.translate(table)
    if shown == line:  # nothing to escape (the usual line): no per-character walk
        return line, []
    out: list[str] = []
    spans: list[tuple[int, int]] = []
    pos = 0
    for ch in line:
        esc = table.get(ord(ch))
        if esc is None:
            out.append(ch)
            pos += 1
        else:
            out.append(esc)
            spans.append((pos, pos + len(esc)))
            pos += len(esc)
    return "".join(out), spans


# ---------------------------------------------------------------- lexing

@functools.lru_cache(maxsize=256)
def _lexer_for_suffix(name: str):
    from pygments.lexers import get_lexer_for_filename
    from pygments.util import ClassNotFound

    try:
        return get_lexer_for_filename(name, stripnl=False, stripall=False, ensurenl=False, tabsize=0)
    except (ClassNotFound, ValueError):
        return None


def lexer_for_path(path: str):
    """The Pygments lexer for this file name (by its name and extension only), or None."""
    p = PurePath(path or "")
    key = p.suffix.lower() and f"x{p.suffix.lower()}" or p.name  # by suffix; a bare name such as Makefile as is
    return _lexer_for_suffix(key) if key else None


_FENCE_NAME = re.compile(r"[A-Za-z0-9_+#.-]{1," + str(MAX_FENCE_NAME) + "}")


def lexer_for_fence(name: str):
    """The lexer a Markdown fence's info string names ("python", "c++"), or None for anything else."""
    return lexer_by_name(name.lower()) if _FENCE_NAME.fullmatch(name) else None


@functools.lru_cache(maxsize=64)
def lexer_by_name(name: str):
    from pygments.lexers import get_lexer_by_name
    from pygments.util import ClassNotFound

    try:
        return get_lexer_by_name(name, stripnl=False, stripall=False, ensurenl=False, tabsize=0)
    except (ClassNotFound, ValueError):
        return None


@functools.lru_cache(maxsize=1)
def _theme():
    from rich.syntax import Syntax

    from .markdown import CODE_THEME

    return Syntax.get_theme(CODE_THEME)


@functools.lru_cache(maxsize=512)
def _foreground(theme, ttype):
    from rich.style import Style

    style = theme.get_style_for_token(ttype)
    # the token's colour and weight only: the background is the row's (panel, added or removed); no underline,
    # which would hide "_"
    return Style(color=style.color, bold=style.bold, italic=style.italic)


def token_spans(lines: list[str], lexer) -> list[list[tuple[int, int, object]]]:
    """Per line, (start, end, rich Style) for each token of `lines` lexed as one piece. Empty lists when there is
    no lexer, the piece is too big, or the lexer's tokens do not match the text exactly."""
    empty: list[list[tuple[int, int, object]]] = [[] for _ in lines]
    if lexer is None or not lines:
        return empty
    joined = "\n".join(lines)
    if len(joined) > MAX_LEX_CHARS:
        return empty
    theme = _theme()
    starts = []
    pos = 0
    for ln in lines:
        starts.append(pos)
        pos += len(ln) + 1
    spans: list[list[tuple[int, int, object]]] = [[] for _ in lines]
    try:
        row = 0
        for index, ttype, value in lexer.get_tokens_unprocessed(joined):
            if not isinstance(index, int) or joined[index:index + len(value)] != value:
                return empty
            style = _foreground(theme, ttype)
            end = index + len(value)
            while row + 1 < len(lines) and starts[row + 1] <= index:
                row += 1
            r = row
            while r < len(lines) and starts[r] < end:  # a token may run over several lines
                s = max(index, starts[r]) - starts[r]
                e = min(end, starts[r] + len(lines[r])) - starts[r]
                if e > s:
                    spans[r].append((s, e, style))
                r += 1
    except Exception:  # noqa: BLE001 - a lexer bug costs the colours, never the preview
        return empty
    return spans


# ---------------------------------------------------------------- Markdown

# Every pattern here is matched at few starting points or has no two unbounded quantifiers that can trade
# characters, and lines over MAX_MARKDOWN_LINE are not matched at all: Python's re cannot be interrupted.
_HEADING = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]|$)")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})[ \t]*([^\s`]*)")
_QUOTE = re.compile(r"^ {0,3}>")
_BULLET = re.compile(r"^ *([-+*]|\d{1,9}[.)])(?=[ \t])")
_HR = re.compile(r"^ {0,3}([-*_])(?:[ \t]*\1){2,}[ \t]*$")
_REF_DEF = re.compile(r"^ {0,3}(\[[^\]]+\]):[ \t]*(\S+)")
_BACKTICKS = re.compile(r"`+")
_INLINE = [
    ("comment", re.compile(r"<!--.*?(?:-->|$)")),
    ("html", re.compile(r"</?[A-Za-z][A-Za-z0-9-]*(?:\s[^<>]*)?/?>")),
    ("link", re.compile(r"!?\[([^\[\]]*)\](\(([^()\s]*(?:\([^()\s]*\)[^()\s]*)?)(?:[ \t]+\"[^\"]*\")?\)"
                        r"|\[[^\[\]]*\])")),
    ("autolink", re.compile(r"<(?:https?|mailto|ftp):[^<>\s]*>|\bhttps?://[^\s<>()\[\]]+")),
    ("strong", re.compile(r"\*\*(?=\S)[^*]+?\*\*|__(?=\S)[^_]+?__")),
    ("em", re.compile(r"(?<![*\w])\*(?=[^\s*])[^*]+?\*(?!\*)|(?<![_\w])_(?=[^\s_])[^_]+?_(?![_\w])")),
]


def code_spans(line: str) -> list[tuple[int, int]]:
    """The `code` spans of a line: a run of backticks up to the next run of the same length (CommonMark), found
    by scanning the runs once, so a line of many backticks costs no more than its length."""
    runs = [(m.start(), m.end()) for m in _BACKTICKS.finditer(line)]
    by_len: dict[int, list[int]] = {}
    for i, (s, e) in enumerate(runs):
        by_len.setdefault(e - s, []).append(i)
    out = []
    i = 0
    while i < len(runs):
        s, e = runs[i]
        same = by_len[e - s]
        k = bisect.bisect_right(same, i)
        if k < len(same):
            j = same[k]
            out.append((s, runs[j][1]))
            i = j + 1
        else:
            i += 1
    return out


@functools.lru_cache(maxsize=1)
def _md_styles() -> dict:
    from rich.style import Style

    # colours from the panel's own (monokai) palette, so all of them read on its background
    return {"h1": Style(bold=True), "h2": Style(bold=True, color="#ae81ff"), "h": Style(bold=True, color="#ae81ff"),
            "marker": Style(dim=True), "quote": Style(color="#a6e22e"), "bullet": Style(bold=True, color="#fd971f"),
            "hr": Style(dim=True), "code": Style(bold=True, color="#66d9ef", bgcolor="#1e1f1c"),
            "link": Style(bold=True, color="#66d9ef"), "url": Style(color="#66d9ef"), "strong": Style(bold=True),
            "em": Style(italic=True), "markup": Style.parse(MARKUP)}


def markdown_spans(line: str) -> list[tuple[int, int, object]]:
    """Styles for one line of Markdown source (already sanitised), outside fenced code; none ([]) for a line
    over MAX_MARKDOWN_LINE."""
    if len(line) > MAX_MARKDOWN_LINE:
        return []
    st = _md_styles()
    spans: list[tuple[int, int, object]] = []
    m = _HEADING.match(line)
    if m:
        level = len(m.group(1))
        spans.append((0, len(line), st["h1"] if level == 1 else st["h2"] if level == 2 else st["h"]))
        spans.append((m.start(1), m.end(1), st["marker"]))
    elif _HR.match(line):
        return [(0, len(line), st["hr"])]
    else:
        q = _QUOTE.match(line)
        if q:
            spans.append((0, len(line), st["quote"]))
        b = _BULLET.match(line[q.end():] if q else line)
        if b:
            off = q.end() if q else 0
            spans.append((off + b.start(1), off + b.end(1), st["bullet"]))
        d = _REF_DEF.match(line)
        if d:
            spans += [(d.start(1), d.end(1), st["link"]), (d.start(2), d.end(2), st["url"])]
    # code spans, comments and tags are literal: nothing styles inside them
    # one byte per character: 1 where a span that nothing styles inside (taken) or a link (linked) lies
    taken, linked = bytearray(len(line)), bytearray(len(line))
    for s, e in code_spans(line):
        spans.append((s, e, st["code"]))
        taken[s:e] = b"\x01" * (e - s)
    for kind, rx in _INLINE:
        for m in rx.finditer(line):
            s, e = m.span()
            if any(taken[s:e]):
                continue
            if kind in ("comment", "html"):
                spans.append((s, e, st["markup"]))
                taken[s:e] = b"\x01" * (e - s)
            elif kind == "link":
                spans.append((m.start(1), m.end(1), st["link"]))
                spans.append((m.start(2), m.end(2), st["url"]))
                linked[s:e] = b"\x01" * (e - s)
            elif kind == "autolink":
                if any(linked[s:e]):
                    continue
                spans.append((s, e, st["url"]))
            else:
                spans.append((s, e, st[kind]))
    return spans


def markdown_file_spans(lines: list[str]) -> list[list[tuple[int, int, object]]]:
    """Styles for the lines of a Markdown file shown from its start: fences and their code by language, comments
    that run over several lines, and markdown_spans for the rest."""
    st = _md_styles()
    out: list[list[tuple[int, int, object]]] = [[] for _ in lines]
    i = 0
    in_comment = False
    while i < len(lines):
        line = lines[i]
        if in_comment:
            end = line.find("-->")
            stop = len(line) if end < 0 else end + 3
            out[i] = [(0, stop, st["markup"])] + ([] if end < 0 else _shifted(markdown_spans(line[stop:]), stop))
            in_comment = end < 0
            i += 1
            continue
        fence = _FENCE.match(line)
        if fence:
            mark = fence.group(1)
            closing = re.compile(r"^ {0,3}" + re.escape(mark[0]) + "{" + str(len(mark)) + r",}[ \t]*$")
            j = i + 1
            while j < len(lines) and not closing.match(lines[j]):
                j += 1
            out[i] = [(0, len(line), st["marker"])]
            body = lines[i + 1:j]
            lexer = lexer_for_fence(fence.group(2)) if fence.group(2) else None
            for k, spans in enumerate(token_spans(body, lexer)):
                out[i + 1 + k] = spans
            if j < len(lines):
                out[j] = [(0, len(lines[j]), st["marker"])]
            i = j + 1
            continue
        out[i] = markdown_spans(line)
        last = line.rfind("<!--")
        if last >= 0 and "-->" not in line[last:]:
            in_comment = True
        i += 1
    return out


def _shifted(spans, by: int):
    return [(s + by, e + by, style) for s, e, style in spans]


# ---------------------------------------------------------------- drawing

@functools.lru_cache(maxsize=1)
def panel_style():  # the code panel: built on first use, so rich is imported only then
    from rich.style import Style

    return Style.parse(PANEL)


@functools.lru_cache(maxsize=32)
def _style(spec: str):
    from rich.style import Style

    return Style.parse(spec)


_ATTRS = (("bold", "1"), ("dim", "2"), ("italic", "3"), ("underline", "4"), ("reverse", "7"))


def _cs(system: str):
    from rich.color import ColorSystem

    return ColorSystem.TRUECOLOR if system == "truecolor" else ColorSystem.EIGHT_BIT


@functools.lru_cache(maxsize=4096)
def sgr(style, cs) -> str:
    """The SGR parameters for `style` in colour system `cs`. Written out here rather than with Style.render,
    which caches its codes on the (shared, cached) Style object for whichever colour system came first."""
    codes = [code for attr, code in _ATTRS if getattr(style, attr)]
    if style.color is not None:
        codes += style.color.downgrade(cs).get_ansi_codes(foreground=True)
    if style.bgcolor is not None:
        codes += style.bgcolor.downgrade(cs).get_ansi_codes(foreground=False)
    return ";".join(codes)


def paint(style, text: str, cs) -> str:
    codes = sgr(style, cs) if style else ""
    return f"\x1b[{codes}m{text}\x1b[0m" if codes and text else text


def style_runs(text: str, escapes: list[tuple[int, int]], spans: Iterable[tuple[int, int, object]], base) \
        -> list[tuple[int, int, object]]:
    """(start, end, style) runs covering `text`: `base` under everything, then the spans in their order, then the
    escapes (reversed) and trailing whitespace (grey: anything str.isspace() calls space, and the blank braille
    pattern U+2800, with any combining marks after it; trailing_blanks). One sweep over the sorted span
    boundaries, keeping the set of spans open at each point; neighbouring pieces of one style are merged."""
    from rich.style import Style

    base = base or Style.null()
    n = len(text)
    layers = [sp for sp in spans if sp[2] is not None]
    if n > MAX_SPAN_LINE or len(layers) > MAX_LINE_SPANS:
        layers = []
    escaped = _style(ESCAPED)
    layers += [(s, e, escaped) for s, e in escapes]
    stripped = trailing_blanks(text)[0]  # the same blanks whitespace_note names, combining marks after them too
    if stripped < n:
        layers.append((stripped, n, _style(TRAILING)))
    opens: dict[int, list[int]] = {}
    closes: dict[int, list[int]] = {}
    for i, (s, e, _) in enumerate(layers):
        s, e = min(max(s, 0), n), min(max(e, 0), n)
        if e > s:
            opens.setdefault(s, []).append(i)
            closes.setdefault(e, []).append(i)
    cuts = sorted({0, n, *opens, *closes})
    active: set[int] = set()
    combined: dict[tuple, object] = {}
    runs: list[tuple[int, int, object]] = []
    for a, b in zip(cuts, cuts[1:], strict=False):
        active.difference_update(closes.get(a, ()))
        active.update(opens.get(a, ()))
        key = tuple(layers[i][2] for i in sorted(active))
        style = combined.get(key)
        if style is None:
            style = base
            for extra in key:
                style = style + extra
            combined[key] = style
        if runs and runs[-1][2] == style:
            runs[-1] = (runs[-1][0], b, style)
        else:
            runs.append((a, b, style))
    return runs


def _cell(ch: str, col: int) -> int:
    """The cells a character takes at screen column `col` on most terminals (a tab: up to the next stop of 8)."""
    if ch == "\t":
        return 8 - col % 8
    if " " <= ch < "\x7f":
        return 1
    from rich.cells import get_character_cell_size

    return get_character_cell_size(ch)


@functools.lru_cache(maxsize=8192)
def safe_cells(ch: str) -> int:
    """The most cells any terminal may draw a character in (not a tab), for laying out rows that no terminal
    wraps: two for an East Asian ambiguous character (a terminal may be set to draw those wide), a wide or
    fullwidth one, a regional indicator (a lone one is often drawn two wide) and any character rich counts as
    taking no cells that is not a combining mark (Hangul vowel and final jamo, format characters a newer
    terminal draws, ...), and any code point this Python's Unicode data does not know (category Cn: a newer
    terminal may know it as a wide emoji); otherwise what rich counts. A combining mark counts none here, but
    safe_width and row_breaks count a cell for each mark after the first MAX_MARKS on one character. Counting too
    many only makes rows shorter."""
    if " " <= ch < "\x7f":
        return 1
    import unicodedata

    from rich.cells import get_character_cell_size

    w = get_character_cell_size(ch)
    category = unicodedata.category(ch)
    if w == 0 and category in ("Mn", "Me"):
        return 0
    if category == "Cn" or 0x1F1E6 <= ord(ch) <= 0x1F1FF or unicodedata.east_asian_width(ch) in ("A", "W", "F"):
        return 2
    return w or 2


def _mark_cells(w: int, marks: int) -> tuple[int, int]:
    """(the cells a character of safe_cells `w` takes after `marks` combining marks in a row, the marks in a row
    after it): a mark beyond the first MAX_MARKS on one character counts a cell, as a terminal that stacks no more
    than that draws it on a cell of its own."""
    if w:
        return w, 0
    return (1 if marks >= MAX_MARKS else 0), marks + 1


def safe_width(text: str, col: int = 0) -> int:
    """The column after `text` written from column `col`, by safe_cells (tabs to the next stop of 8, and a cell
    for each combining mark after the first MAX_MARKS on one character)."""
    marks = 0
    for ch in text:
        if ch == "\t":
            col, marks = col + 8 - col % 8, 0
        else:
            w, marks = _mark_cells(safe_cells(ch), marks)
            col += w
    return col


def row_breaks(text: str, width: int | None, first: int, cont: int,
               escapes: list[tuple[int, int]] | None = None) -> list[int]:
    """Where each screen row of `text` starts, for a terminal `width` columns wide: the first row after a prefix
    of `first` cells, each further one after `cont` cells, every row at most width - 1 cells by safe_width (a
    full-width row would leave the cursor in the "pending wrap" state, and on a terminal that draws some
    characters wider than rich counts it would wrap on its own). A character never starts a row it does not fit
    on, a zero-width one stays with the character before it (combining marks: the first MAX_MARKS on it), and an
    escape (in `escapes`, sorted) that fits on one row is not split. width None: one row; a width under
    MIN_ROWS_WIDTH (0 when the terminal reports none) is taken as MIN_ROWS_WIDTH."""
    starts = [0]
    if width is None:
        return starts
    limit = max(width, MIN_ROWS_WIDTH) - 1
    n = len(text)
    esc_starts = [s for s, _ in escapes or ()]
    pos, col, marks = 0, first, 0
    while True:
        room = limit - col
        chunk = text[pos:pos + room] if room > 0 else ""
        if chunk and chunk.isascii() and "\t" not in chunk:  # one cell per character: no walk needed
            j, marks = pos + len(chunk), 0
        else:
            j, end = pos, col
            while j < n:
                ch = text[j]
                if ch == "\t":
                    w, after = 8 - end % 8, 0
                else:
                    w, after = _mark_cells(safe_cells(ch), marks)
                if w and end + w > limit and j > pos:
                    break
                end += w
                marks = after
                j += 1
        while j < n and marks < MAX_MARKS and text[j] != "\t" and safe_cells(text[j]) == 0:
            j, marks = j + 1, marks + 1
        if j >= n:
            return starts
        k = bisect.bisect_left(esc_starts, j) - 1
        if k >= 0 and escapes is not None:
            s, e = escapes[k]
            if s > pos and e > j and e - s <= limit - cont:
                j = s
        starts.append(j)
        pos, col = j, cont


def plain_rows(text: str, width: int, utf8: bool = True) -> str:
    """Plain text (already sanitised) laid out for a terminal `width` columns wide: each line cut into rows by
    row_breaks, every row after the first starting with PLAIN_CONT ("↪ ", or "> " when the output does not take
    UTF-8), so no row is left for the terminal to wrap and the text never starts a row at column 0 there. A
    width under MIN_ROWS_WIDTH (0 when none is known) is taken as MIN_ROWS_WIDTH (row_breaks)."""
    mark = PLAIN_CONT if utf8 else PLAIN_CONT_ASCII
    cont = safe_width(mark)
    out = []
    for line in text.split("\n"):
        escapes = [m.span() for m in _ESCAPE_TEXT.finditer(line)] if "\\" in line else []
        starts = row_breaks(line, width, 0, cont, escapes)
        ends = [*starts[1:], len(line)]
        out += [("" if k == 0 else mark) + line[a:b] for k, (a, b) in enumerate(zip(starts, ends, strict=True))]
    return "\n".join(out)


# the lead of the line above a permission question that names the call (Permissions._show_about): at column 0,
# where no diff, Write, count or command row starts
ABOUT_LEAD = "call: "
# how our own rows start: the continuation marks, the frame, the call line, the question
OUR_STARTS = (PLAIN_CONT, PLAIN_CONT_ASCII, START[0], BAR[0], END[0], ABOUT_LEAD, "Allow")


def guard_lines(text: str) -> str:
    """`text` with two spaces put before each line that starts like one of our own rows (OUR_STARTS), leading
    zero-cell characters passed over (_ours). The permission details prefix every line that comes from the model
    already (a Bash command's further lines, a Write's lines after ": ", ...); this is the backstop for one that
    does not."""
    if not any(_ours(ln) for ln in text.split("\n")):
        return text
    return "\n".join(f"  {ln}" if _ours(ln) else ln for ln in text.split("\n"))


def _ours(line: str) -> bool:
    """Whether `line` starts like one of our own rows once the characters a terminal draws in no cells of their
    own (combining marks, joiners, ...) at its start are passed over: those land on column 0 without taking it."""
    i = 0
    while i < len(line) and zero_cell(line[i]):
        i += 1
    return line[i:].startswith(OUR_STARTS)


_ESCAPE_TEXT = re.compile(r"\\(?:x[0-9a-f]{2}|u[0-9a-f]{4}|U[0-9a-f]{8}|[rnt])")


def _paint_piece(text: str, style, col: int, cs) -> str:
    """One piece of a row. A tab moves the cursor without painting the cells it passes, so when the piece has
    a background each tab is preceded by "erase characters" (CSI n X) over those cells, in that background."""
    if "\t" not in text or style.bgcolor is None:
        return paint(style, text, cs)
    out = []
    for ch in text:
        w = _cell(ch, col)
        out.append(f"\x1b[{w}X\t" if ch == "\t" else ch)
        col += w
    return paint(style, "".join(out), cs)


def draw_rows(text: str, escapes: list[tuple[int, int]], spans: Iterable[tuple[int, int, object]], base,
              system: str, fill: bool, width: int | None = None, first: str = BAR) -> list[str]:
    """One line as screen rows: `first` (the bar) and then CONT before each row it wraps onto, the row's
    background painted first when `fill`, then the text in its styles. The characters written are `text`,
    unchanged, and nothing is erased after them."""
    from rich.style import Style

    cs = _cs(system)
    base = base or Style.null()
    fill_bg = base.bgcolor if fill else None
    runs = style_runs(text, escapes, spans, base)
    dim = Style(dim=True)
    paint_fill = f"\x1b[{sgr(Style(bgcolor=fill_bg), cs)}m\x1b[K\x1b[0m" if fill_bg is not None else ""
    starts = row_breaks(text, width, safe_width(first), safe_width(CONT), escapes)
    out = []
    r = 0  # the first run that reaches into the row
    for k, (a, b) in enumerate(zip(starts, [*starts[1:], len(text)], strict=True)):
        pieces = []
        col = BAR_CELLS  # where the text starts on most terminals: the erase count of a tab's cells
        while r < len(runs) and runs[r][1] <= a:
            r += 1
        i = r
        while i < len(runs) and runs[i][0] < b:
            s, e, style = runs[i]
            piece = text[max(s, a):min(e, b)]
            pieces.append(_paint_piece(piece, style, col, cs))
            col = _advance(piece, col)
            i += 1
        out.append(paint(dim, first if k == 0 else CONT, cs) + paint_fill + "".join(pieces))
    return out


def _advance(text: str, col: int) -> int:
    """The column after `text` written from `col` on most terminals (_cell)."""
    if text.isascii() and "\t" not in text:
        return col + len(text)
    for ch in text:
        col += _cell(ch, col)
    return col


def _frame(head: str, rows: list[str], system: str, width: int | None = None) -> str:
    """The frame: the header (its line breaks and tabs escaped too and drawn reversed like every escape, wrapped
    like any row), the rows, the end."""
    shown, escapes = sanitize_marked(head, one_line=True)
    top = draw_rows(shown, escapes, [], None, system, False, width, first=START)
    return "\n".join([*top, *rows, paint(_style("dim"), END, _cs(system))])


def _note_rows(text: str, kind: str, system: str, width: int | None) -> list[str]:
    shown, escapes = sanitize_marked(text)
    return draw_rows(shown, escapes, [], _style(WARN if kind == "warn" else NOTE), system, False, width)


def render_content(path: str, lines: list[str], system: str, more: str | None = None,
                   width: int | None = None) -> list[str]:
    """Screen rows for a file's content shown from its start (a Write): Markdown or code by the path's suffix,
    on the code panel, then our truncation note `more`, if any."""
    from .tools import clean_path

    path = clean_path(path) if path else ""  # judged as the file tools use it: "notes.md " is Markdown
    shown = [sanitize_marked(ln) for ln in lines]
    texts = [t for t, _ in shown]
    if PurePath(path or "").suffix.lower() in MARKDOWN_SUFFIXES:
        all_spans = markdown_file_spans(texts)
    else:
        all_spans = token_spans(texts, lexer_for_path(path))
    panel = panel_style()
    rows = [r for (t, esc), spans in zip(shown, all_spans, strict=True)
            for r in draw_rows(t, esc, spans, panel, system, True, width)]
    if more is not None:
        rows += _note_rows(more, "note", system, width)
    return rows


def diff_role(line: str) -> str:
    """What a line of a diff is: hunk, add, del, ctx, or note (our own lines in it, such as "(adds a newline at
    the end of the file)")."""
    if line.startswith("@@"):
        return "hunk"
    if line[:1] == "+":
        return "add"
    if line[:1] == "-":
        return "del"
    if line[:1] == " ":
        return "ctx"
    return "note"


def render_diff(path: str, lines: list[str], system: str, width: int | None = None) -> list[str]:
    """Screen rows for diff lines (exactly as the plain detail has them)."""
    from .tools import clean_path

    path = clean_path(path) if path else ""  # judged as the file tools use it: "notes.md " is Markdown
    from rich.style import Style

    roles = [diff_role(ln) for ln in lines]
    shown = [sanitize_marked(ln) for ln in lines]
    markdown = PurePath(path or "").suffix.lower() in MARKDOWN_SUFFIXES
    lexer = None if markdown else lexer_for_path(path)
    spans: list[list[tuple[int, int, object]]] = [[] for _ in lines]
    # each hunk (or run of diff lines between notes) is lexed twice: the new side (context and added lines) and
    # the old side (context and removed lines), so a line is coloured with the lines around it as it reads
    i = 0
    while i < len(lines):
        if roles[i] not in ("add", "del", "ctx"):
            i += 1
            continue
        j = i
        while j < len(lines) and roles[j] in ("add", "del", "ctx"):
            j += 1
        for side in ("add", "del"):
            idx = [k for k in range(i, j) if roles[k] in ("ctx", side)]
            texts = [shown[k][0][1:] for k in idx]  # without the +/-/space column
            got = [markdown_spans(t) for t in texts] if markdown else token_spans(texts, lexer)
            for k, sp in zip(idx, got, strict=True):
                if roles[k] == side or (side == "add" and roles[k] == "ctx"):
                    spans[k] = _shifted(sp, 1)
        i = j
    bgs = {"add": ADDED_BG, "del": REMOVED_BG}
    sign = {"add": Style(color="green", bold=True), "del": Style(color="red", bold=True)}
    rows = []
    for k, ((text, escapes), role) in enumerate(zip(shown, roles, strict=True)):
        if role in ("add", "del", "ctx"):
            base = panel_style() + Style(bgcolor=bgs[role]) if role in bgs else panel_style()
            marks = [(0, 1, sign[role])] if role in sign else []
            rows += draw_rows(text, escapes, [*spans[k], *marks], base, system, True, width)
        elif role == "hunk":
            rows += draw_rows(text, escapes, [], _style(HUNK), system, False, width)
        else:
            rows += draw_rows(text, escapes, [], _style(NOTE), system, False, width)
    return rows


# ---------------------------------------------------------------- the two previews

def write_preview(path: str, content: str, exists: bool, system: str, width: int | None = None) -> str:
    """The styled preview of a Write: header, the lines shown_write gives, our notes after them, then our note on
    line ends (write_note), the same as the plain preview's."""
    from .tools import count_lines

    lines, notes, crlf = shown_write(content, not write_shell(path, content))
    n = count_lines(content)
    facts = ["overwrites a file" if exists else "new file", f"{n} line{'' if n == 1 else 's'}",
             *write_facts(content, crlf), *([TRIMMED] if path_trimmed(path) else [])]
    rows = render_content(path, lines, system, None, width)
    rows += [r for note in notes for r in _note_rows(note, "note", system, width)]
    spaces = write_note(path, content, lines, notes)
    if spaces:
        rows += _note_rows(spaces, "note", system, width)
    return _frame(SEP.join([shown_path(str(path), False), *facts]), rows, system, width)


def edit_preview_styled(path: str, parts: EditParts, system: str, width: int | None = None) -> str:
    """The styled preview of an Edit or MultiEdit: our notes, the diff, the truncation notes, our note on line
    ends (EditParts.whitespace), the same as the plain preview's."""
    head = SEP.join([shown_path(str(path), False), "edit", f"+{parts.added} -{parts.removed}"])
    rows = [r for text, kind in parts.notes for r in _note_rows(text, kind, system, width)]
    rows += render_diff(path, parts.lines, system, width)
    for note in (parts.cut, parts.more, parts.whitespace()):
        if note:
            rows += _note_rows(note, "note", system, width)
    return _frame(head, rows, system, width)

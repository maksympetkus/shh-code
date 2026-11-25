"""Styled Markdown for the assistant's reply, rendered block by block as the text streams in.

The reply arrives in small chunks. Re-rendering the whole reply on every chunk would mean
redrawing lines already on screen, so instead the text is buffered and each block is printed
once, as soon as it is complete, and never touched again:

- headings, horizontal rules and setext headings as soon as their line ends;
- paragraphs, block quotes and tables at the next blank line (or when a heading, rule or
  code fence starts);
- a list when a blank line is followed by something that is neither indented nor another item;
- fenced code blocks only when the closing fence arrives;
- whatever is left (an unclosed fence, a last line without a newline) when the stream ends.

Security: callers pass text that has already been through ui.sanitize, so no ESC, C0 or C1
character from the model is left, and the rendered output is sanitised once more (keeping only
rich's own colour codes), because markdown-it decodes character references such as "&#x202e;"
after that first pass. Rendering goes through rich.markdown.Markdown on a Console
with markup, emoji and highlighting off, so "[red]x[/red]" or ":smile:" stay literal text, and
with hyperlinks off, so a link is shown as "text (url)" instead of an OSC 8 escape. Images are
shown the same way, as their alt text followed by the URL in plain text (rich's own placeholder
drops the URL when hyperlinks are off). Raw HTML is not interpreted: rich would render an HTML block as
nothing and drop inline HTML such as "<!-- ... -->", hiding text the model still sees, so the parser runs
with HTML off and tags and comments are shown as the literal text they are. Code-fence
language names only select a Pygments lexer (unknown names fall back to plain text) and are
never printed; table cells are ordinary text.
"""
from __future__ import annotations

import re
from collections.abc import Callable

_FENCE = re.compile(r"^(\s*)(`{3,}|~{3,})(.*)$")
_HEADING = re.compile(r"^ {0,3}#{1,6}(\s|$)")
_HR = re.compile(r"^ {0,3}([-*_])(\s*\1){2,}\s*$")
_SETEXT = re.compile(r"^ {0,3}(=+|-+)\s*$")
_LIST_ITEM = re.compile(r"^ {0,3}([-+*]|\d{1,9}[.)])(\s|$)")

CODE_THEME = "monokai"


# rich draws inline `code` bold cyan on ANSI black, about 2:1 on a light theme (where "black" is often a pale
# grey). Where COLORFGBG says the background is light it is dark grey 236 (#303030) on light grey 254 (#e4e4e4)
# instead, about 10:1. Dark backgrounds and terminals that report nothing keep rich's style; NO_COLOR never gets
# here (ui.py renders plain text then).
INLINE_CODE_LIGHT = "bold color(236) on color(254)"


def make_console(out, width: int | None = None, env=None):
    from rich.console import Console
    from rich.theme import Theme

    from .activity import light_background

    theme = Theme({"markdown.code": INLINE_CODE_LIGHT}) if light_background(env) else None
    return Console(file=out, force_terminal=True, markup=False, emoji=False, highlight=False,
                   width=width, soft_wrap=False, legacy_windows=False, theme=theme)


_SGR = re.compile(r"\x1b\[([0-9;]*)m")


def _blank(line: str) -> bool:
    """True for a line that shows nothing: only spaces, and no background colour behind them."""
    if _SGR.sub("", line).strip():
        return False
    for params in _SGR.findall(line):
        codes = [int(c) for c in params.split(";") if c]
        if any(40 <= c <= 48 or 100 <= c <= 107 for c in codes):
            return False
    return True


def _markdown_class():
    """rich's Markdown with images shown as "alt (url)": plain text, no emoji, no hyperlink."""
    global _MARKDOWN
    if _MARKDOWN is None:
        from markdown_it import MarkdownIt
        from rich.markdown import ImageItem, Markdown
        from rich.text import Text

        class PlainImage(ImageItem):
            def __rich_console__(self, console, options):
                alt = self.text.plain.strip() if self.text else ""
                url = self.destination.strip()
                if alt and url:
                    yield Text(f"{alt} ({url})", end="")
                else:
                    yield Text(alt or url or "(image)", end="")

        class PlainMarkdown(Markdown):
            elements = {**Markdown.elements, "image": PlainImage}

            def __init__(self, markup: str, **kw) -> None:
                super().__init__(markup, **kw)
                # rich parses with raw HTML on and then drops it: an HTML block renders as nothing and inline
                # HTML (an "<!-- ... -->" comment, say) vanishes, except <kbd>. Text the history holds and the
                # model reads would be invisible here, so HTML is not recognised at all and shows literally.
                parser = MarkdownIt("commonmark", {"html": False}).enable("strikethrough").enable("table")
                self.parsed = parser.parse(markup)

        _MARKDOWN = PlainMarkdown
    return _MARKDOWN


_MARKDOWN = None


def _clean(rendered: str) -> str:
    """Sanitise what rich produced, keeping only its own colour codes. The input was sanitised already, but
    markdown-it decodes character references afterwards: "&#x202e;" or "&rlm;" become real bidi controls
    (C0/C1 references such as "&#27;" turn into U+FFFD, but nothing here relies on that)."""
    from .ui import sanitize

    parts = _SGR_SPLIT.split(rendered)
    return "".join(p if n % 2 else sanitize(p) for n, p in enumerate(parts))


_SGR_SPLIT = re.compile(r"(\x1b\[[0-9;]*m)")


def render_block(console, text: str) -> str:
    """One block as terminal text: no blank lines around it, no plain padding at line ends."""
    Markdown = _markdown_class()

    with console.capture() as cap:
        console.print(Markdown(text, code_theme=CODE_THEME, hyperlinks=False, inline_code_theme=CODE_THEME))
    lines = _clean(cap.get()).split("\n")
    while lines and _blank(lines[-1]):
        lines.pop()
    while lines and _blank(lines[0]):
        lines.pop(0)
    return "".join(re.sub(r" +$", "", ln) + "\n" for ln in lines)


class BlockSplitter:
    """Turns streamed text into complete Markdown blocks (strings), each passed to `emit` once."""

    def __init__(self, emit: Callable[[str], None]) -> None:
        self.emit = emit
        self.partial = ""          # text after the last newline
        self.block: list[str] = []  # lines of the block being collected
        self.kind = ""             # "", "para", "list"
        self.fence: tuple[str, int] | None = None  # (char, length) of the open fence
        self.blank_after_list = False

    def feed(self, text: str) -> None:
        if not text:
            return
        lines = (self.partial + text).split("\n")
        self.partial = lines.pop()
        for line in lines:
            self._line(line)

    def finish(self) -> None:
        """End of stream: everything left is printed as it stands."""
        if self.partial:
            line, self.partial = self.partial, ""
            self._line(line)
        self._emit()
        self.fence = None

    @property
    def pending(self) -> bool:
        return bool(self.block or self.partial)

    def take(self) -> str:
        """The text held back (not yet emitted), as it was fed; the splitter starts afresh."""
        held = "".join(line + "\n" for line in self.block) + self.partial
        self.reset()
        return held

    def reset(self) -> None:
        self.partial, self.block, self.kind, self.fence, self.blank_after_list = "", [], "", None, False

    # ------------------------------------------------------------------

    def _emit(self) -> None:
        lines = self.block
        while lines and not lines[-1].strip():
            lines.pop()
        self.block, self.kind, self.blank_after_list = [], "", False
        if lines:
            self.emit("\n".join(lines))

    def _line(self, line: str) -> None:
        if self.fence is not None:
            self.block.append(line)
            m = _FENCE.match(line)
            char, size = self.fence
            if m and m.group(2)[0] == char and len(m.group(2)) >= size and not m.group(3).strip():
                self.fence = None
                if self.kind != "list":  # a fence inside a list item ends with the list
                    self._emit()
            return

        blank = not line.strip()
        indented = line[:1] in (" ", "\t")

        if self.kind == "list" and self.blank_after_list and not blank:
            if not (indented or _LIST_ITEM.match(line)):
                self._emit()  # the list ended at that blank line

        m = _FENCE.match(line)
        if m and (len(m.group(1)) <= 3 or self.kind == "list") and not (m.group(2)[0] == "`" and "`" in m.group(3)):
            if not (self.kind == "list" and indented):
                self._emit()
                self.kind = "code"
            self.block.append(line)
            self.fence = (m.group(2)[0], len(m.group(2)))
            return

        if blank:
            if self.kind == "list":
                self.blank_after_list = True
                self.block.append(line)
            else:
                self._emit()
            return
        self.blank_after_list = False

        if self.kind == "para" and _SETEXT.match(line) and not _LIST_ITEM.match(line):
            self.block.append(line)  # "Title\n=====": a heading, complete now
            self._emit()
            return
        if _HEADING.match(line) or (_HR.match(line) and not (self.kind == "list" and indented)):
            self._emit()
            self.emit(line)
            return
        if not self.block and _LIST_ITEM.match(line):
            self.kind = "list"
        elif not self.block:
            self.kind = "para"
        self.block.append(line)


class MarkdownStream:
    """A BlockSplitter wired to a rich Console; `write_block` lets the UI wrap each print in its lock."""

    def __init__(self, out, write_block: Callable[[Callable[[], None]], None], width: int | None = None,
                 on_block: Callable[[str], None] | None = None, marker: str = "", indent: int = 0) -> None:
        self.console = make_console(out, width)
        self._width = width
        self._write_block = write_block
        self._on_block = on_block  # told each block's source text once it has been printed
        # with an indent, each block is rendered that many cells narrower than the terminal (or `width`) and
        # shifted right; the first line of the reply starts with `marker` instead (the UI's "● ")
        self._marker = marker
        self._indent = indent
        self._printed = False
        self.splitter = BlockSplitter(self._render)

    def _shift(self, rendered: str) -> str:
        pad = " " * self._indent
        lines = rendered.split("\n")
        out = []
        for n, line in enumerate(lines):
            if not _SGR.sub("", line):
                out.append(line)  # an empty line stays empty: no trailing spaces
            elif n == 0 and not self._printed:
                out.append(self._marker.ljust(self._indent) + line)
            else:
                out.append(pad + line)
        return "\n".join(out)

    def _render(self, text: str) -> None:
        def draw() -> None:
            if self._indent:
                import shutil

                full = self._width or shutil.get_terminal_size((80, 24)).columns
                self.console.width = max(full - self._indent, 20)  # read each block: the terminal may resize
            rendered = render_block(self.console, text)
            if not rendered:
                return
            if self._indent:
                rendered = self._shift(rendered)
            if self._printed:
                self.console.file.write("\n")  # one blank line between blocks, as rich leaves inside one
            self.console.file.write(rendered)
            self._printed = True

        self._write_block(draw)
        if self._on_block is not None:
            self._on_block(text)

    def feed(self, text: str) -> None:
        self.splitter.feed(text)

    def finish(self) -> None:
        """Print what is held back and start afresh for the next reply."""
        self.splitter.finish()
        self._printed = False

    def take_pending(self) -> str:
        """What is held back, unrendered, and start afresh for the next reply."""
        held = self.splitter.take()
        self._printed = False
        return held

    @property
    def pending(self) -> bool:
        return self.splitter.pending

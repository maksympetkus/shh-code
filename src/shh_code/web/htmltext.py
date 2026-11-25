"""HTML to plain text, with the page's links collected and numbered.

Pure standard library (html.parser), never touches the network: nothing referenced by the page (images,
scripts, stylesheets, frames) is loaded. Script, style and other non-content elements are dropped, and
so is anything the page hides from a reader (the hidden attribute, aria-hidden="true", inline
display:none or visibility:hidden), because hidden text is a favourite place for prompt injection.
A link keeps its text and gets a reference number, "text [n]", whose absolute http(s) target is
entry n-1 of the returned list.
"""
from __future__ import annotations

import re
import unicodedata
import urllib.parse
from html.parser import HTMLParser

from ..tools import plain_text
from ..ui import _ESCAPES

MAX_TEXT_CHARS = 200_000
MAX_LINKS = 500

# Elements whose whole content is dropped. "head" covers title/meta/link; the title is not needed in the text.
_SKIP = frozenset({"script", "style", "noscript", "template", "iframe", "svg", "math", "head", "object",
                   "embed", "canvas", "audio", "video", "select", "button", "frameset", "frame"})
# Elements that never have content or an end tag; they must not open a hidden/skip scope.
_VOID = frozenset({"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param",
                   "source", "track", "wbr"})
_BLOCK = frozenset({"p", "div", "section", "article", "main", "aside", "header", "footer", "nav", "ul", "ol",
                    "li", "dl", "dt", "dd", "table", "tr", "blockquote", "pre", "h1", "h2", "h3", "h4", "h5",
                    "h6", "form", "fieldset", "figure", "figcaption", "address", "details", "summary", "hr",
                    "br", "caption", "thead", "tbody", "tfoot"})
_HIDDEN_STYLE = re.compile(r"(?:^|;)\s*(?:display\s*:\s*none|visibility\s*:\s*(?:hidden|collapse))"
                           r"\s*(?:!important\s*)?(?:;|$)",
                           re.IGNORECASE)
_PRE_SPACE, _PRE_TAB, _PRE_NL = "\ue000", "\ue001", "\ue002"
_SPACES = re.compile(r"[ \t\r\f\v \u200b]+")
_BLANKS = re.compile(r"\n\s*\n\s*(?:\n\s*)+")


def _is_hidden(attrs: list[tuple[str, str | None]]) -> bool:
    for name, value in attrs:
        name = name.lower()
        if name == "hidden":
            return True
        if name == "aria-hidden" and (value or "").strip().lower() == "true":
            return True
        if name == "style" and value and _HIDDEN_STYLE.search(value.replace("\n", " ")):
            return True
    return False


class _Extractor(HTMLParser):
    def __init__(self, base_url: str) -> None:
        super().__init__(convert_charrefs=True)
        self.base = base_url
        self.out: list[str] = []
        self.size = 0
        self.truncated = False
        self.links: list[str] = []
        self._link_index: dict[str, int] = {}
        # a stack of open elements that drop their content: (tag, depth of that tag when it opened)
        self._drop: list[str] = []
        self._anchor: list[int | None] = []  # reference number of each open <a>, None when it has no usable href
        self._pre = 0

    # --- output ----------------------------------------------------------------------------------

    def _emit(self, text: str) -> None:
        if self.truncated or not text:
            return
        room = MAX_TEXT_CHARS - self.size
        if len(text) > room:
            text = text[:room]
            self.truncated = True
        self.out.append(text)
        self.size += len(text)

    def _newline(self) -> None:
        self._emit("\n")

    # --- links -----------------------------------------------------------------------------------

    def _ref(self, href: str | None) -> int | None:
        if not href:
            return None
        try:
            url = urllib.parse.urljoin(self.base, href.strip())
            parts = urllib.parse.urlsplit(url)
        except ValueError:
            return None
        if parts.scheme not in ("http", "https") or not parts.netloc:
            return None
        url = urllib.parse.urlunsplit(parts._replace(fragment=""))
        if url in self._link_index:
            return self._link_index[url]
        if len(self.links) >= MAX_LINKS:
            return None
        self.links.append(url)
        self._link_index[url] = len(self.links)
        return len(self.links)

    # --- parser callbacks ------------------------------------------------------------------------

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag == "body" and "head" in self._drop:
            self._drop.clear()  # </head> is optional in HTML: the body start ends it (and anything left open in it)
        if self._drop:
            if tag not in _VOID:
                self._drop.append(tag)
            return
        if tag in _SKIP or (tag not in _VOID and _is_hidden(attrs)):
            if tag not in _VOID:
                self._drop.append(tag)
            return
        if tag in _VOID and _is_hidden(attrs):
            return
        if tag in _BLOCK:
            self._newline()
        if tag == "pre":
            self._pre += 1
        elif tag == "li":
            self._emit("- ")
        elif tag == "img":
            alt = dict(attrs).get("alt")
            if alt:
                self._emit(f" {alt.strip()} ")
        elif tag == "a":
            self._anchor.append(self._ref(dict(attrs).get("href")))

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        # <x/> never has content, so it must not open a scope that waits for an end tag
        tag = tag.lower()
        if self._drop or tag in _SKIP or _is_hidden(attrs):
            return
        if tag in _BLOCK:
            self._newline()
        elif tag == "img":
            alt = dict(attrs).get("alt")
            if alt:
                self._emit(f" {alt.strip()} ")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if self._drop:
            # close up to the matching open tag, tolerating sloppy nesting inside the dropped region
            if tag in self._drop:
                while self._drop:
                    if self._drop.pop() == tag:
                        break
            return
        if tag == "a" and self._anchor:
            ref = self._anchor.pop()
            if ref is not None:
                self._emit(f" [{ref}]")
        elif tag == "pre" and self._pre:
            self._pre -= 1
        if tag in _BLOCK:
            self._newline()

    def handle_data(self, data: str) -> None:
        if self._drop:
            return
        if self._pre:  # protected from whitespace tidying until the end
            self._emit(data.replace("\r\n", "\n").replace(" ", _PRE_SPACE).replace("\t", _PRE_TAB)
                       .replace("\n", _PRE_NL))
        else:
            self._emit(_SPACES.sub(" ", data.replace("\n", " ")))

    def handle_comment(self, data: str) -> None:  # comments never reach the text
        return

    def handle_pi(self, data: str) -> None:
        return

    def unknown_decl(self, data: str) -> None:  # CDATA and friends
        return


def _tidy(text: str) -> str:
    lines = [_SPACES.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = _BLANKS.sub("\n\n", text).strip()
    return text.replace(_PRE_SPACE, " ").replace(_PRE_TAB, "\t").replace(_PRE_NL, "\n")


# every control, format (zero-width, bidi), invisible and line/paragraph separator character the UI would make
# visible; untrusted text simply loses them (newlines and tabs stay)
_INVISIBLE = {c: None for c in _ESCAPES}


def clean_untrusted(text: str) -> str:
    """Web text as it may enter a prompt: escape sequences and control characters removed, NFKC-normalised
    (fullwidth "＜" becomes "<"), then zero-width, bidi and other format characters dropped. Anything that
    looks for tags in the result (the web_result and untrusted_web_content defusing) must run on this, never
    before it: "<\x01/web_result>" only becomes a closing tag once the \x01 is gone."""
    if not text:
        return text or ""
    text = unicodedata.normalize("NFKC", plain_text(text))
    return plain_text(text).translate(_INVISIBLE)


def html_to_text(html: str, base_url: str) -> tuple[str, list[str]]:
    """Readable text of `html` and its absolute http(s) link targets (link n is list entry n-1).

    Output is capped at MAX_TEXT_CHARS (a final "[truncated]" marks the cut) and MAX_LINKS links."""
    p = _Extractor(base_url)
    html = html.translate({ord(_PRE_SPACE): None, ord(_PRE_TAB): None, ord(_PRE_NL): None})
    try:
        p.feed(html)
        p.close()
    except Exception:  # noqa: BLE001 - html.parser is lenient, but a hostile page must never crash the caller
        pass
    text = _tidy("".join(p.out))
    if p.truncated:
        text += "\n[truncated]"
    return text, list(p.links)

"""html_to_text: readable text, numbered absolute links, nothing hidden or executable kept."""
from __future__ import annotations

import socket

import pytest

from shh_code.web import htmltext
from shh_code.web.htmltext import html_to_text

BASE = "https://example.org/docs/page.html"


def test_text_and_links_are_numbered_and_absolute():
    text, links = html_to_text('<p>See <a href="/a">the A page</a> and <a href="b.html#x">B</a>.</p>'
                               '<p>Again <a href="https://example.org/a">A</a></p>', BASE)
    assert links == ["https://example.org/a", "https://example.org/docs/b.html"]
    assert "the A page [1]" in text and "B [2]" in text and "Again A [1]" in text


def test_non_http_links_are_not_listed():
    text, links = html_to_text('<a href="javascript:alert(1)">js</a> <a href="mailto:x@y">mail</a> '
                               '<a href="data:text/html,hi">data</a> <a href="ftp://h/f">ftp</a> <a>none</a>', BASE)
    assert links == [] and "[" not in text and "js" in text


@pytest.mark.parametrize("snippet", [
    "<script>evil()</script>", "<style>body{}</style>", "<noscript>enable js</noscript>",
    "<template><p>evil</p></template>", "<iframe src=x>evil</iframe>", "<svg><text>evil</text></svg>",
    "<!-- evil -->", '<div hidden>evil</div>', '<span aria-hidden="true">evil</span>',
    '<p style="display: none">evil</p>', '<p style="color:red;visibility:hidden">evil</p>',
    '<div style="DISPLAY:NONE !important"><p>nested <b>evil</b></p></div>',
])
def test_hidden_and_non_content_is_dropped(snippet):
    text, _ = html_to_text(f"<html><head><title>T evil</title></head><body><p>kept</p>{snippet}<p>after</p></body></html>",
                           BASE)
    assert "evil" not in text
    assert "kept" in text and "after" in text


def test_hidden_link_is_not_listed():
    text, links = html_to_text('<div hidden><a href="/secret">x</a></div><a href="/ok">ok</a>', BASE)
    assert links == ["https://example.org/ok"] and "ok [1]" in text


def test_missing_head_end_tag_does_not_swallow_the_body():
    text, _ = html_to_text("<html><head><title>t</title><body><p>visible</p></body>", BASE)
    assert text == "visible"


def test_sloppy_nesting_in_hidden_region_recovers():
    text, _ = html_to_text('<div hidden><p>gone<li>also gone</div><p>back</p>', BASE)
    assert text == "back"


def test_self_closing_hidden_element_does_not_open_a_scope():
    text, _ = html_to_text('<p>a</p><div hidden/><p>b</p>', BASE)
    assert "a" in text and "b" in text


def test_whitespace_collapsed_and_blocks_on_lines():
    text, _ = html_to_text("<h1>  Title\n here </h1>\n\n\n<p>one   two\tthree</p><ul><li>x</li><li>y</li></ul>", BASE)
    assert text.splitlines()[0] == "Title here"
    assert "one two three" in text and "- x" in text and "- y" in text and "\n\n\n" not in text


def test_pre_keeps_its_layout():
    text, _ = html_to_text("<pre>a  b\n  c</pre>", BASE)
    assert "a  b\n  c" in text


def test_entities_are_decoded():
    text, _ = html_to_text("<p>a &amp; b &lt;c&gt; &eacute;</p>", BASE)
    assert text == "a & b <c> é"


def test_output_is_capped(monkeypatch):
    monkeypatch.setattr(htmltext, "MAX_TEXT_CHARS", 100)
    text, _ = html_to_text("<p>" + "word " * 1000 + "</p>", BASE)
    assert text.endswith("[truncated]") and len(text) < 130


def test_links_are_capped(monkeypatch):
    monkeypatch.setattr(htmltext, "MAX_LINKS", 3)
    _, links = html_to_text("".join(f'<a href="/{i}">{i}</a>' for i in range(10)), BASE)
    assert len(links) == 3


def test_garbage_does_not_raise():
    text, links = html_to_text("<<<a href=\"<>\"></a <p <<>>&#xZZZ; </div></div></a>", BASE)
    assert isinstance(text, str) and isinstance(links, list)


def test_never_touches_the_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network used")
    monkeypatch.setattr(socket, "socket", boom)
    monkeypatch.setattr(socket, "getaddrinfo", boom)
    html_to_text('<img src="https://example.org/x.png" alt="pic"><link rel=stylesheet href="https://x/y.css">'
                 '<script src="https://x/z.js"></script><a href="https://example.org/">a</a>', BASE)

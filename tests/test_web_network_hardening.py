"""Hostile replies to the local web clients: odd field types and deep nesting in searx.space's list, gzip
bombs, slow drips and deep JSON from SearXNG, Brave and the probe, non-text charsets, and the MCP and
attestation readers. Each must end as a WebError (auto then falls back to DuckDuckGo), never a traceback,
a hang or an unbounded read. Everything runs against in-process fakes; nothing leaves the machine."""
import gzip
import json
import time

import httpx
import pytest

from shh_code.web import localsearch, searxpool, tinfoil_ws as tw
from shh_code.web.localfetch import _decode, decode_text, text_codec
from shh_code.web.localsearch import MAX_JSON_BYTES, probe_searxng
from shh_code.web.mcp import McpClient, McpError
from shh_code.web.searxpool import PoolExhausted, acceptable, parse_instances
from shh_code.web.types import EnclaveUnverified, WebError
from shh_code.web.webtools import Routing, WebAccess
from test_web_searxpool import GOOD, Clock, Net, backends, data, pool, search
from web_fakes import make

DEEP = ("[" * 2000 + "]" * 2000).encode()


def bomb(size: int) -> bytes:
    return gzip.compress(b'{"results": [' + b" " * size + b"]}", compresslevel=9)


class Drip(httpx.SyncByteStream):
    """A body that never ends: one byte at a time, `pause` seconds apart."""

    def __init__(self, pause: float = 0.0) -> None:
        self.pause = pause
        self.sent = 0

    def __iter__(self):
        while True:
            if self.pause:
                time.sleep(self.pause)
            self.sent += 1
            yield b" "


def client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


# ------------------------------------------------------------------ searx.space's list

def key(base):
    return next(k for k in data()["instances"] if k.rstrip("/") + "/" == base)


def entry(**over):
    info = data()["instances"][key(GOOD[0])]
    return {**info, **over}


@pytest.mark.parametrize("grade", [[], {}, 5, None, ["A+"], {"A+": 1}])
def test_an_odd_tls_grade_is_left_out_not_raised(grade):
    info = entry(tls={"grade": grade})
    assert acceptable(key(GOOD[0]), info) is False
    listing = data()
    listing["instances"][key(GOOD[0])] = info
    assert parse_instances(listing) == GOOD[1:]


@pytest.mark.parametrize("value", [[], {}, 5])
def test_an_odd_network_type_is_left_out(value):
    assert acceptable(key(GOOD[0]), entry(network_type=value)) is False


def test_an_entry_that_trips_the_filter_is_skipped(monkeypatch):
    real = searxpool.acceptable

    def flaky(url, info):
        if url == key(GOOD[1]):
            raise TypeError("unforeseen")
        return real(url, info)
    monkeypatch.setattr(searxpool, "acceptable", flaky)
    assert parse_instances(data()) == [GOOD[0], GOOD[2]]


def test_a_2000_deep_list_is_a_weberror_and_backs_off():
    clock = Clock()
    net = Net(listing=b'{"instances": {"https://a.example/": ' + DEEP + b"}}")
    p = pool(net, clock=clock)
    with pytest.raises(PoolExhausted, match="did not return JSON"):
        p.pick()
    with pytest.raises(PoolExhausted, match="a moment ago"):
        p.pick()
    assert net.hosts() == ["searx.space"]  # no refetch inside LIST_RETRY


def test_an_unforeseen_parse_failure_still_backs_off(monkeypatch):
    def boom(_data):
        raise TypeError("unforeseen")
    monkeypatch.setattr(searxpool, "parse_instances", boom)
    clock = Clock()
    net = Net()
    p = pool(net, clock=clock)
    with pytest.raises(PoolExhausted, match="could not be read .TypeError."):
        p.pick()
    with pytest.raises(PoolExhausted, match="a moment ago"):
        p.pick()
    assert net.hosts() == ["searx.space"]
    clock.t += searxpool.LIST_RETRY + 1
    with pytest.raises(PoolExhausted):
        p.pick()
    assert net.hosts() == ["searx.space", "searx.space"]


def test_a_gzip_bomb_list_is_capped(monkeypatch):
    monkeypatch.setattr(searxpool, "MAX_LIST_BYTES", 1_000_000)
    net = Net(listing=b"")
    net.handler = lambda request: (net.requests.append(request) or
                                   httpx.Response(200, stream=httpx.ByteStream(bomb(50_000_000)),
                                                  headers={"content-encoding": "gzip"}))
    with pytest.raises(PoolExhausted, match="larger than"):
        pool(net).pick()
    assert net.requests[0].headers["accept-encoding"] == "identity"


def test_a_probe_that_raises_something_odd_moves_on():
    calls = []

    def probe(http, base):
        calls.append(base)
        if len(calls) == 1:
            raise RecursionError("deep")
    p = pool(probe=probe)
    told = []
    assert p.pick(tell=told.append) == calls[1]
    assert calls[0] in p.failed and "malformed reply (RecursionError)" in told[0]


@pytest.mark.parametrize("listing", [DEEP, b'{"instances": {"https://a.example/": {"tls": {"grade": []}}}}'])
def test_auto_falls_back_to_duckduckgo_after_a_malformed_list(tmp_path, listing):
    net = Net(listing=listing)
    agent, _, _, prompts, out = make(tmp_path, {"go": [("", [search("c1")]), ("done", [])]},
                                     web=WebAccess(Routing(search="local"), backends(net)))
    agent.run_turn("go")
    assert "via DuckDuckGo" in prompts[0]
    assert "using DuckDuckGo for this search" in out.getvalue()
    assert net.hosts() == ["searx.space", "html.duckduckgo.com"]
    assert agent.web_log[-1]["provider"] == "DuckDuckGo" and agent.web_log[-1]["status"] == "ok"


# ------------------------------------------------------------------ SearXNG, Brave and the probe

def run_search(handler, *, searxng=None, brave=None):
    return localsearch.search("q", 5, searxng_url=searxng, brave_key=brave, http_factory=lambda: client(handler))


def test_a_gzip_bomb_from_searxng_is_capped():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, stream=httpx.ByteStream(bomb(50_000_000)), headers={"content-encoding": "gzip"})
    with pytest.raises(WebError, match=f"larger than the {MAX_JSON_BYTES:,} byte limit"):
        run_search(handler, searxng="https://searx.example/")
    assert seen[0].headers["accept-encoding"] == "identity"


def test_a_gzip_bomb_from_the_probe_is_capped():
    def handler(request):
        return httpx.Response(200, stream=httpx.ByteStream(bomb(50_000_000)), headers={"content-encoding": "gzip"})
    with pytest.raises(WebError, match="larger than"):
        probe_searxng(client(handler), "https://searx.example/")


def test_a_small_gzip_reply_still_works():
    body = gzip.compress(json.dumps({"results": [{"title": "t", "url": "https://x.example/", "content": "c"}]}).encode())

    def handler(request):
        return httpx.Response(200, stream=httpx.ByteStream(body), headers={"content-encoding": "gzip"})
    assert [h.url for h in run_search(handler, searxng="https://searx.example/")] == ["https://x.example/"]


def test_a_slow_drip_ends_at_the_deadline_with_a_fake_clock():
    drip = Drip()
    ticks = iter(range(10_000))

    def handler(request):
        return httpx.Response(200, stream=drip)
    with pytest.raises(WebError, match="timed out") as e:
        localsearch._get(client(handler), "https://searx.example/search", params={}, headers={},
                         provider="SearXNG", timeout=20.0, clock=lambda: float(next(ticks)))
    assert e.value.kind == "timeout" and drip.sent <= 25


def test_a_slow_drip_probe_ends_within_a_short_deadline(monkeypatch):
    monkeypatch.setattr(searxpool, "PROBE_TIMEOUT", 0.3)

    def handler(request):
        return httpx.Response(200, stream=Drip(0.02))
    started = time.monotonic()
    with pytest.raises(WebError, match="timed out"):
        probe_searxng(client(handler), "https://searx.example/")
    assert time.monotonic() - started < 3.0


def test_deep_json_from_brave_is_a_weberror():
    def handler(request):
        return httpx.Response(200, stream=httpx.ByteStream(DEEP), headers={"content-type": "application/json"})
    with pytest.raises(WebError, match="Brave Search did not return JSON"):
        run_search(handler, brave="k")


def test_deep_json_from_searxng_is_a_weberror():
    def handler(request):
        return httpx.Response(200, stream=httpx.ByteStream(b'{"results": ' + DEEP + b"}"))
    with pytest.raises(WebError, match="SearXNG did not return JSON"):
        run_search(handler, searxng="https://searx.example/")


def test_brotli_or_stacked_encodings_are_refused():
    def handler(request):
        return httpx.Response(200, stream=httpx.ByteStream(b"\x8b\x00\x80\xff"), headers={"content-encoding": "br"})
    with pytest.raises(WebError):
        run_search(handler, searxng="https://searx.example/")

    def stacked(request):
        return httpx.Response(200, stream=httpx.ByteStream(b"{}"), headers={"content-encoding": "gzip, gzip"})
    with pytest.raises(WebError, match="several content encodings"):
        run_search(stacked, brave="k")


def test_a_ddg_page_with_a_non_text_charset_is_read_as_utf8():
    page = b'<div id="links"><div class="result"><a class="result__a" href="https://x.example/">T\xc3\xa9</a></div></div>'

    def handler(request):
        return httpx.Response(200, stream=httpx.ByteStream(page), headers={"content-type": "text/html; charset=rot13"})
    hits = run_search(handler)
    assert [(h.title, h.url) for h in hits] == [("Té", "https://x.example/")]


# ------------------------------------------------------------------ charsets on fetched pages

@pytest.mark.parametrize("charset", ["base64", "rot13", "hex", "rot_13", "zlib", "idna", "undefined", "nope"])
def test_a_non_text_charset_in_the_header_falls_back_to_utf8(charset):
    assert text_codec(charset) in (None, "idna", "undefined")
    assert _decode("café uryyb".encode(), charset, "text/plain") == "café uryyb"
    assert decode_text(b"caf\xc3\xa9", charset) == "café"


@pytest.mark.parametrize("charset", ["base64", "rot13", "hex", "idna", "undefined"])
def test_a_non_text_charset_in_meta_falls_back_to_utf8(charset):
    body = f'<html><head><meta charset="{charset}"></head><body>café uryyb</body></html>'.encode()
    assert "café uryyb" in _decode(body, None, "text/html")


def test_real_charsets_still_work():
    assert _decode("café".encode("latin-1"), "iso-8859-1", "text/plain") == "café"
    assert _decode(b'<meta charset="windows-1252">\x93hi\x94', None, "text/html").endswith("“hi”")


# ------------------------------------------------------------------ the sweep: MCP and the attestation fetch

def mcp_reply(body: bytes, ctype="application/json", **headers):
    def handler(request):
        return httpx.Response(200, stream=httpx.ByteStream(body), headers={"content-type": ctype, **headers})
    return McpClient(client(handler), "https://mcp.example/mcp")


@pytest.mark.parametrize("ctype,body", [("application/json", DEEP),
                                        ("text/event-stream", b"data: " + DEEP + b"\n\n")])
def test_deep_json_from_mcp_is_an_mcperror(ctype, body):
    with pytest.raises(McpError, match="not JSON"):
        mcp_reply(body, ctype).initialize()


@pytest.mark.parametrize("version", [[], {}, 5])
def test_an_unhashable_mcp_protocol_version_is_an_mcperror(version):
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": version,
                                                              "capabilities": {"tools": {}}}}).encode()
    with pytest.raises(McpError, match="protocol version"):
        mcp_reply(body).initialize()


def test_an_encoded_mcp_body_is_refused():
    with pytest.raises(McpError, match="content encoding"):
        mcp_reply(gzip.compress(b"{}"), **{"content-encoding": "gzip"}).initialize()


def test_tool_structured_survives_deep_text():
    from shh_code.web.mcp import tool_structured
    assert tool_structured({"content": [{"type": "text", "text": '{"a": ' + DEEP.decode() + "}"}]}) is None


def test_an_oversized_attestation_document_fails_closed(monkeypatch):
    monkeypatch.setattr(tw, "MAX_ATTESTATION_BYTES", 100_000)

    def handle(request):
        return httpx.Response(200, stream=httpx.ByteStream(bomb(10_000_000)), headers={"content-encoding": "gzip"})
    e = tw.WebsearchEnclave("k" * 32, http_factory=lambda h, fp: client(handle), services=lambda http: None,
                            nonce_source=lambda n: b"\x01" * n)
    with pytest.raises(EnclaveUnverified, match="attestation document is larger than"):
        e.verify()


def test_a_deep_attestation_document_fails_closed():
    def handle(request):
        return httpx.Response(200, stream=httpx.ByteStream(DEEP))
    e = tw.WebsearchEnclave("k" * 32, http_factory=lambda h, fp: client(handle), services=lambda http: None,
                            nonce_source=lambda n: b"\x01" * n)
    with pytest.raises(EnclaveUnverified, match="not JSON"):
        e.verify()

"""The MCP Streamable HTTP client against a fake server (httpx.MockTransport)."""
from __future__ import annotations

import json

import httpx
import pytest

from shh_code.web import mcp
from shh_code.web.mcp import McpClient, McpError

URL = "https://mcp.example/mcp"


class FakeServer:
    """Answers initialize / notifications/initialized / tools/call like a Streamable HTTP MCP server."""

    def __init__(self, *, sse=True, session="sess-1", version="2025-06-18", tools=True, tool_result=None,
                 notify_status=202, extra_events=()):
        self.sse, self.session, self.version, self.tools = sse, session, version, tools
        self.tool_result = tool_result or {"content": [{"type": "text", "text": "ok"}],
                                           "structuredContent": {"a": 1}}
        self.notify_status, self.extra_events = notify_status, list(extra_events)
        self.log = []

    def reply(self, msg):
        headers = {}
        if self.session:
            headers[mcp.SESSION_HEADER] = self.session
        if self.sse:
            events = "".join(self.extra_events) + "event: message\ndata: " + json.dumps(msg) + "\n\n"
            return httpx.Response(200, headers={**headers, "content-type": "text/event-stream"}, text=events)
        return httpx.Response(200, headers=headers, json=msg)

    def __call__(self, request):
        body = json.loads(request.read())
        self.log.append((dict(request.headers), body))
        assert request.method == "POST" and str(request.url) == URL
        assert "application/json" in request.headers["accept"] and "text/event-stream" in request.headers["accept"]
        m = body["method"]
        if m == "initialize":
            caps = {"tools": {"listChanged": False}} if self.tools else {}
            return self.reply({"jsonrpc": "2.0", "id": body["id"], "result": {
                "protocolVersion": self.version, "capabilities": caps, "serverInfo": {"name": "fake", "version": "1"}}})
        if m == "notifications/initialized":
            assert "id" not in body
            return httpx.Response(self.notify_status)
        if m == "tools/call":
            return self.reply({"jsonrpc": "2.0", "id": body["id"], "result": self.tool_result})
        return self.reply({"jsonrpc": "2.0", "id": body["id"], "error": {"code": -32601, "message": "nope"}})


def client(server, **kw):
    return McpClient(httpx.Client(transport=httpx.MockTransport(server)), URL, **kw)


@pytest.mark.parametrize("sse", [True, False])
def test_handshake_and_call(sse):
    s = FakeServer(sse=sse)
    c = client(s, headers={"Authorization": "Bearer k", "X-Extra": "1"})
    result = c.call_tool("search", {"query": "q"})
    assert result["structuredContent"] == {"a": 1} and mcp.tool_text(result) == "ok"
    methods = [b["method"] for _, b in s.log]
    assert methods == ["initialize", "notifications/initialized", "tools/call"]
    init = s.log[0][1]
    assert init["params"]["protocolVersion"] == mcp.PROTOCOL_VERSION and init["jsonrpc"] == "2.0"
    assert mcp.SESSION_HEADER.lower() not in s.log[0][0]
    for headers, _ in s.log[1:]:
        assert headers[mcp.SESSION_HEADER.lower()] == "sess-1"
        assert headers[mcp.VERSION_HEADER.lower()] == "2025-06-18"
    for headers, _ in s.log:
        assert headers["authorization"] == "Bearer k" and headers["x-extra"] == "1"
    assert s.log[2][1]["params"] == {"name": "search", "arguments": {"query": "q"}}


def test_stateless_server_without_session_id():
    s = FakeServer(session=None)
    c = client(s)
    c.call_tool("fetch", {"urls": ["https://x/"]})
    assert c.session_id is None
    assert all(mcp.SESSION_HEADER.lower() not in h for h, _ in s.log)


def test_sse_with_other_events_and_comments_first():
    s = FakeServer(extra_events=[": keepalive\n\n",
                                 'event: message\ndata: {"jsonrpc":"2.0","method":"notifications/progress"}\n\n',
                                 'data: {"jsonrpc":"2.0","id":99,"result":{}}\n\n',
                                 "event: ping\ndata: {}\n\n"])
    assert client(s).call_tool("search", {"query": "q"})["structuredContent"] == {"a": 1}


def test_multiline_sse_data():
    body = b'data: {"jsonrpc":"2.0",\r\ndata: "id":1,"result":{"x":1}}\r\n\r\n'
    assert mcp._sse_messages(body) == [{"jsonrpc": "2.0", "id": 1, "result": {"x": 1}}]


def test_unsupported_protocol_version():
    with pytest.raises(McpError, match="protocol version"):
        client(FakeServer(version="1999-01-01")).initialize()


def test_server_without_tools():
    with pytest.raises(McpError, match="tools"):
        client(FakeServer(tools=False)).initialize()


def test_notification_rejected():
    with pytest.raises(McpError, match="notification"):
        client(FakeServer(notify_status=400)).initialize()


def test_jsonrpc_error_becomes_mcp_error():
    s = FakeServer()
    c = client(s)
    c.initialize()
    with pytest.raises(McpError, match="nope") as e:
        c._request("bogus/method", {})
    assert e.value.code == -32601


def test_answer_with_wrong_id_is_not_accepted():
    def handler(request):
        body = json.loads(request.read())
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body.get("id", 0) + 7, "result": {}})
    with pytest.raises(McpError, match="did not answer"):
        McpClient(httpx.Client(transport=httpx.MockTransport(handler)), URL).initialize()


@pytest.mark.parametrize("status,msg", [(401, "refused the API key"), (403, "refused"), (500, "HTTP 500"),
                                        (400, "HTTP 400: bad input")])
def test_http_errors(status, msg):
    def handler(request):
        return httpx.Response(status, json={"jsonrpc": "2.0", "id": None, "error": {"code": -1, "message": "bad input"}})
    with pytest.raises(McpError, match=msg) as e:
        McpClient(httpx.Client(transport=httpx.MockTransport(handler)), URL).initialize()
    assert e.value.status == status


def test_session_expiry():
    s = FakeServer()
    c = client(s)
    c.initialize()
    c._http = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(404)))
    with pytest.raises(McpError, match="expired"):
        c.call_tool("search", {"query": "q"})


def test_malformed_session_id_refused():
    with pytest.raises(McpError, match="session id"):
        client(FakeServer(session="bad id")).initialize()


@pytest.mark.parametrize("ctype,body,msg", [("text/html", b"<html>", "content type"),
                                            ("application/json", b"{not json", "not JSON"),
                                            ("text/event-stream", b"data: {oops\n\n", "not JSON"),
                                            ("text/event-stream", b"\xff\xfe", "UTF-8")])
def test_garbled_replies(ctype, body, msg):
    t = httpx.MockTransport(lambda r: httpx.Response(200, headers={"content-type": ctype}, content=body))
    with pytest.raises(McpError, match=msg):
        McpClient(httpx.Client(transport=t), URL).initialize()


def test_response_size_cap(monkeypatch):
    monkeypatch.setattr(mcp, "MAX_RESPONSE_BYTES", 100)
    t = httpx.MockTransport(lambda r: httpx.Response(200, json={"pad": "x" * 500}))
    with pytest.raises(McpError, match="limit"):
        McpClient(httpx.Client(transport=t), URL).initialize()


def test_network_error():
    def boom(r):
        raise httpx.ConnectError("down")
    with pytest.raises(McpError, match="network error"):
        McpClient(httpx.Client(transport=httpx.MockTransport(boom)), URL).initialize()


def test_structured_fallback_to_text_json():
    assert mcp.tool_structured({"content": [{"type": "text", "text": '{"results": []}'}]}) == {"results": []}
    assert mcp.tool_structured({"content": [{"type": "text", "text": "plain"}]}) is None
    assert mcp.tool_structured({"structuredContent": {"a": 1}, "content": []}) == {"a": 1}

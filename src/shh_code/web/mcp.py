"""A minimal MCP client for the Streamable HTTP transport: initialize, notifications/initialized, tools/call.

It speaks JSON-RPC 2.0 by POSTing to one endpoint over an httpx.Client the caller supplies (for the
websearch enclave, a client whose connections are pinned to the attested TLS key and whose bodies are
sealed with EHBP). A reply may come back as application/json or as a text/event-stream carrying the
JSON-RPC response; both are handled. An Mcp-Session-Id handed out by initialize is sent back on every
later request, and so is the negotiated MCP-Protocol-Version. Server-to-client requests (sampling,
elicitation, roots) are not supported and are ignored; nothing here ever runs code the server asks for.
"""
from __future__ import annotations

import json
import re
from typing import Any, overload

import httpx

from .. import jsondepth, neterr
from .localfetch import _raw
from .types import WebError

PROTOCOL_VERSION = "2025-06-18"
SUPPORTED_VERSIONS = frozenset({"2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"})
SESSION_HEADER = "Mcp-Session-Id"
VERSION_HEADER = "MCP-Protocol-Version"
MAX_RESPONSE_BYTES = 8 * 1024 * 1024
_SESSION_RE = re.compile(r"^[\x21-\x7e]{1,256}$")


class McpError(WebError):
    """The MCP exchange failed: transport, protocol or a JSON-RPC error from the server."""

    def __init__(self, message: str, *, code: int | None = None, status: int | None = None,
                 kind: str | None = None) -> None:
        super().__init__(message, kind=kind or (f"http status {status}" if status else None))
        self.code = code
        self.status = status


def _read(r: httpx.Response) -> bytes:
    # the sealed transport hands over the opened plaintext with no Content-Encoding; one that says otherwise
    # is refused rather than inflated, so the cap below counts every byte that is parsed
    if r.headers.get("content-encoding", "").strip().lower() not in ("", "identity"):
        raise McpError("MCP response has a content encoding, which this client does not accept", kind="remote error")
    out = bytearray()
    for chunk in _raw(r):
        out += chunk
        if len(out) > MAX_RESPONSE_BYTES:
            raise McpError("MCP response is larger than the 8 MiB limit", kind="too large")
    return bytes(out)


def _sse_messages(body: bytes) -> list[Any]:
    """The JSON payloads of the 'message' events in an event stream."""
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError:
        raise McpError("MCP event stream is not UTF-8") from None
    out: list[Any] = []
    data: list[str] = []
    event = "message"
    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n") + [""]:
        if line == "":
            if data and event == "message":
                try:
                    out.append(jsondepth.loads("\n".join(data)))
                except (ValueError, RecursionError):
                    raise McpError("MCP event stream carries a message that is not JSON") from None
            data, event = [], "message"
        elif line.startswith(":"):
            continue
        else:
            field, _, value = line.partition(":")
            value = value[1:] if value.startswith(" ") else value
            if field == "data":
                data.append(value)
            elif field == "event":
                event = value or "message"
    return out


class McpClient:
    """One MCP session over Streamable HTTP. Not thread-safe; use one per thread or lock around it."""

    def __init__(self, http: httpx.Client, url: str, *, headers: dict[str, str] | None = None,
                 client_name: str = "shh-code", client_version: str = "0.1") -> None:
        self._http = http
        self._url = url
        self._headers = dict(headers or {})
        self._client_info = {"name": client_name, "version": client_version}
        self._next_id = 0
        self.session_id: str | None = None
        self.protocol_version: str | None = None
        self.server_info: dict = {}
        self.capabilities: dict = {}

    @property
    def initialized(self) -> bool:
        return self.protocol_version is not None

    # --- transport ---------------------------------------------------------------------------------

    @overload
    def _post(self, payload: dict, *, expect_id: int) -> dict: ...
    @overload
    def _post(self, payload: dict, *, expect_id: None) -> None: ...
    def _post(self, payload: dict, *, expect_id: int | None) -> dict | None:
        headers = {**self._headers, "Content-Type": "application/json",
                   "Accept": "application/json, text/event-stream"}
        if self.session_id is not None:
            headers[SESSION_HEADER] = self.session_id
        if self.protocol_version is not None:
            headers[VERSION_HEADER] = self.protocol_version
        body = json.dumps(payload, separators=(",", ":")).encode()
        try:
            with self._http.stream("POST", self._url, content=body, headers=headers) as r:
                raw = _read(r)
                status, rheaders = r.status_code, r.headers
        except httpx.TimeoutException:
            raise McpError("the MCP server timed out", kind="timeout") from None
        except httpx.HTTPError as e:
            raise McpError(f"network error talking to the MCP server ({neterr.reason(e)})",
                           kind="network error") from None

        if expect_id is None:  # a notification: 202 Accepted (some servers say 200/204), no body needed
            if status not in (200, 202, 204):
                raise McpError(f"MCP server rejected a notification with HTTP {status}", status=status)
            return None
        if status == 404 and self.session_id is not None:
            raise McpError("the MCP session expired (HTTP 404)", status=status)
        if status in (401, 403):
            raise McpError(f"the MCP server refused the API key (HTTP {status})", status=status)
        ctype = rheaders.get("content-type", "").split(";")[0].strip().lower()
        if status != 200:
            msg = self._error_text(raw, ctype)
            raise McpError(f"MCP server returned HTTP {status}{': ' + msg if msg else ''}", status=status)

        sid = rheaders.get(SESSION_HEADER)
        if sid is not None and self.session_id is None:
            if not _SESSION_RE.match(sid):
                raise McpError("MCP server sent a malformed session id")
            self.session_id = sid

        if ctype == "application/json":
            try:
                messages = jsondepth.loads(raw)
            except (ValueError, RecursionError):
                raise McpError("MCP server returned a body that is not JSON") from None
            messages = messages if isinstance(messages, list) else [messages]
        elif ctype == "text/event-stream":
            messages = _sse_messages(raw)
        else:
            raise McpError(f"MCP server answered with unexpected content type {ctype or '(none)'}")
        for m in messages:
            if isinstance(m, dict) and m.get("jsonrpc") == "2.0" and m.get("id") == expect_id and \
                    ("result" in m or "error" in m):
                return m
        raise McpError("MCP server did not answer the request")

    @staticmethod
    def _error_text(raw: bytes, ctype: str) -> str:
        try:
            data = jsondepth.loads(raw) if ctype == "application/json" else None
        except (ValueError, RecursionError):
            data = None
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict) and isinstance(err.get("message"), str):
                return err["message"][:300]
            if isinstance(err, str):
                return err[:300]
        return ""

    def _request(self, method: str, params: dict) -> Any:
        self._next_id += 1
        rid = self._next_id
        reply = self._post({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}, expect_id=rid)
        if "error" in reply:
            err = reply["error"] if isinstance(reply["error"], dict) else {}
            code, msg = err.get("code"), err.get("message")
            if not isinstance(code, int):
                code = None
            if not isinstance(msg, str):
                msg = "unknown error"
            raise McpError(f"MCP {method} failed: {msg[:300]}", code=code)
        return reply["result"]

    # --- the protocol ------------------------------------------------------------------------------

    def initialize(self) -> dict:
        """initialize, then notifications/initialized. Returns the server's initialize result."""
        result = self._request("initialize", {"protocolVersion": PROTOCOL_VERSION, "capabilities": {},
                                              "clientInfo": self._client_info})
        if not isinstance(result, dict):
            raise McpError("MCP initialize result is not an object")
        version = result.get("protocolVersion")
        if not isinstance(version, str) or version not in SUPPORTED_VERSIONS:  # type first: unhashable values
            raise McpError(f"MCP server wants protocol version {str(version)[:40]!r}, which this client does not speak")
        caps = result.get("capabilities")
        if not isinstance(caps, dict) or "tools" not in caps:
            raise McpError("MCP server does not offer tools")
        self.protocol_version = version
        self.capabilities = caps
        info = result.get("serverInfo")
        self.server_info = info if isinstance(info, dict) else {}
        self._post({"jsonrpc": "2.0", "method": "notifications/initialized"}, expect_id=None)
        return result

    def call_tool(self, name: str, arguments: dict) -> dict:
        """tools/call; returns the CallToolResult object (content, structuredContent, isError)."""
        if not self.initialized:
            self.initialize()
        result = self._request("tools/call", {"name": name, "arguments": arguments})
        if not isinstance(result, dict) or not isinstance(result.get("content", []), list):
            raise McpError(f"MCP tools/call {name} returned a malformed result")
        return result


def tool_text(result: dict) -> str:
    """The text parts of a CallToolResult's content, joined."""
    parts = [c.get("text", "") for c in result.get("content") or []
             if isinstance(c, dict) and c.get("type") == "text" and isinstance(c.get("text"), str)]
    return "\n".join(parts)


def tool_structured(result: dict) -> dict | None:
    """structuredContent, or the JSON object in the single text part (older servers put it there)."""
    sc = result.get("structuredContent")
    if isinstance(sc, dict):
        return sc
    text = tool_text(result).strip()
    if text.startswith("{"):
        try:
            data = jsondepth.loads(text)
        except (ValueError, RecursionError):
            return None
        return data if isinstance(data, dict) else None
    return None

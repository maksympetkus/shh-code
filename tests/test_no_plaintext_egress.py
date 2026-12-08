"""Nothing private leaves the machine except sealed to the attested enclave.

A whole session runs against the real TinfoilBackend and Agent: a prompt, a file read, a memory read, a
sub-agent, a second turn and a compaction. Every HTTP request any client makes is captured at the transport
(method, URL, headers and body, to every host), and raw sockets and httpx's real network transport are
replaced by tripwires, so a request that went around the mocked transports would be caught too. Unique
markers sit in the prompt, the file, the memory and the sub-agent's report; none may appear in any captured
byte, and the only requests with a body go to the attested host, EHBP-sealed. The enclave stand-in opens
each request with the attested HPKE key and checks that the markers did reach it, so their absence on the
wire is not an accident of a request never having been made.
"""
from __future__ import annotations

import io
import json
import os
import socket

import httpx

from shh_code import ehbp, tlspin
from shh_code.agent import Agent
from shh_code.attestation import tinfoil as tfa
from shh_code.backends import tinfoil as tb
from shh_code.memory import Memory, MemoryStore
from shh_code.permissions import Permissions
from shh_code.sessions import SessionStore
from shh_code.ui import UI
from test_tinfoil_backend import CERT, HOST, FakePin, FakeStream, verified

KEY = "tf-test-key-not-real-000"
PROMPT_MARK = "PROMPT-MARK-" + os.urandom(6).hex()
FILE_MARK = "FILE-MARK-" + os.urandom(6).hex()
MEMORY_MARK = "MEMORY-MARK-" + os.urandom(6).hex()
REPORT_MARK = "REPORT-MARK-" + os.urandom(6).hex()
MARKS = (PROMPT_MARK, FILE_MARK, MEMORY_MARK, REPORT_MARK)


class Recorder(httpx.BaseTransport):
    """Records every request, byte for byte, then hands it on."""

    def __init__(self, inner: httpx.BaseTransport, log: list) -> None:
        self.inner, self.log = inner, log

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        body = request.read()
        self.log.append({"host": request.url.host, "method": request.method, "url": str(request.url),
                         "path": request.url.path, "headers": list(request.headers.multi_items()), "body": body})
        return self.inner.handle_request(request)


def tc(name, cid, **args):
    return {"index": 0, "id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


class EnclaveStandIn:
    """Opens each sealed request with the attested key and plays the model's side of the session."""

    def __init__(self, server, memory_id):
        self.server, self.memory_id = server, memory_id
        self.plaintexts: list[str] = []

    def reply_for(self, req: dict) -> dict:
        msgs = req["messages"]
        first, last = msgs[0].get("content") or "", msgs[-1]
        text = json.dumps(msgs)
        if "Summarise the conversation above" in (last.get("content") or ""):
            return {"content": f"Summary: the user asked about {PROMPT_MARK}; the file holds {FILE_MARK}."}
        if "# Your role:" in first:  # the sub-agent
            if last["role"] == "tool":
                return {"content": f"Report: the file says {FILE_MARK}; {REPORT_MARK}"}
            return {"tool_calls": [tc("Read", "s1", path="secret.txt")]}
        if last["role"] == "user":
            if "second turn" in (last.get("content") or ""):
                return {"content": "Second answer."}
            return {"tool_calls": [tc("Read", "c1", path="secret.txt")]}
        done = {m.get("tool_call_id") for m in msgs if m["role"] == "tool"}
        if "c2" not in done:
            return {"tool_calls": [tc("MemoryRead", "c2", id=self.memory_id)]}
        if "c3" not in done:
            return {"tool_calls": [tc("Agent", "c3", description="check the file",
                                      prompt=f"Read secret.txt and report what it says about {PROMPT_MARK}.",
                                      subagent_type="explore")]}
        assert REPORT_MARK in text  # the sub-agent's report came back into the main conversation
        return {"content": "All done."}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        net = FakeStream(CERT)
        net.pinned_fingerprint = tlspin.spki_sha256(CERT)
        if request.url.path == tb.MODELS_PATH:  # the context-length probe: a plain GET, nothing private in it
            return httpx.Response(200, json={"data": [{"id": "glm-5-3", "max_model_len": 1_048_576}]},
                                  extensions={"network_stream": net})
        assert request.url.path == tb.CHAT_PATH
        pt, enc, secret = self.server.open_request(request.headers[ehbp.ENCAPSULATED_KEY_HEADER], request.read())
        self.plaintexts.append(pt.decode())
        req = json.loads(pt)
        delta = self.reply_for(req)
        finish = "tool_calls" if "tool_calls" in delta else "stop"
        events = [{"model": "glm-5-3", "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                  {"model": "glm-5-3", "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                   "usage": {"prompt_tokens": 100, "completion_tokens": 10}}]
        chunks = [b"data: " + json.dumps(e).encode() + b"\n\n" for e in events] + [b"data: [DONE]\n\n"]
        nonce = os.urandom(32)
        return httpx.Response(200, headers=[("content-type", "text/event-stream"),
                                            (ehbp.RESPONSE_NONCE_HEADER, nonce.hex())],
                              stream=httpx.ByteStream(self.server.seal_response(enc, secret, chunks, nonce)),
                              extensions={"network_stream": net})


def test_no_private_byte_leaves_unsealed(monkeypatch, tmp_path):
    tripped: list = []

    def tripwire(*a, **k):
        tripped.append(a[1:] if a else k)
        raise AssertionError("a real network connection was attempted")
    monkeypatch.setattr(socket.socket, "connect", tripwire)
    monkeypatch.setattr(socket.socket, "sendall", tripwire)
    monkeypatch.setattr(socket.socket, "send", tripwire)
    monkeypatch.setattr(socket.socket, "connect_ex", tripwire)
    monkeypatch.setattr(socket.socket, "sendto", tripwire)
    monkeypatch.setattr(socket, "create_connection", tripwire)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda self, request: tripwire(None, str(request.url)))

    server = ehbp.ServerForTests()
    monkeypatch.setattr(tfa, "verify_document", lambda doc, nonce, host, spec, svc: verified(server))
    log: list = []

    def plain(request):
        if request.url.path == "/.well-known/tinfoil-proxy":  # the router lists the host verified() attests
            return httpx.Response(200, json={"models": {"glm-5-3": {"repo": tb.MODELS["glm-5-3"].repo,
                                                                   "enclaves": {HOST: {}}}}})
        assert request.url.path == "/.well-known/tinfoil-attestation"
        return httpx.Response(200, json={"format": "v3"})

    (tmp_path / "secret.txt").write_text(f"the launch code is {FILE_MARK}\n")
    memory = Memory(MemoryStore(SessionStore(fsync=False), tmp_path, fsync=False))
    entry = memory.add("project", "deploy notes", f"staging password hint {MEMORY_MARK}", "user")
    enclave = EnclaveStandIn(server, entry.id)

    backend = tb.TinfoilBackend(KEY, http=httpx.Client(transport=Recorder(httpx.MockTransport(plain), log)),
                                services=lambda h: None, incognito=True,
                                client_factory=lambda host, fp: (httpx.Client(transport=Recorder(
                                    httpx.MockTransport(enclave), log)), FakePin()))
    backend.attest("glm-5-3")
    out = io.StringIO()
    agent = Agent(backend, Permissions(interactive=True, input_fn=lambda q: "y"), UI(out=out, err=out, color=False),
                  cwd=tmp_path, memory=memory)
    assert agent.run_turn(f"What does secret.txt say? My case number is {PROMPT_MARK}.").ok
    assert agent.run_turn(f"second turn, still about {PROMPT_MARK}").ok
    result = agent.compact()
    assert result.status == "done", result
    assert agent.run_turn("second turn after the summary").ok
    backend.close()

    # the markers really were sent, sealed: the enclave saw every one of them
    seen = "\n".join(enclave.plaintexts)
    assert all(mark in seen for mark in MARKS)
    assert any("# Your role:" in p for p in enclave.plaintexts)  # the sub-agent's requests were among them
    assert len(enclave.plaintexts) >= 8

    # and none of them is in any byte that went out, to any host
    assert not tripped
    assert log
    for rec in log:
        wire = (rec["url"] + "\n" + "\n".join(f"{k}: {v}" for k, v in rec["headers"])).encode() + b"\n" + rec["body"]
        for mark in MARKS:
            assert mark.encode() not in wire, (mark, rec["host"], rec["path"])
        assert b'"messages"' not in rec["body"]
    # the only requests carrying a body went to the attested host's chat endpoint, sealed with EHBP
    with_body = [r for r in log if r["body"]]
    assert with_body and all(r["host"] == HOST and r["path"] == tb.CHAT_PATH for r in with_body)
    assert all(any(k.lower() == ehbp.ENCAPSULATED_KEY_HEADER.lower() for k, _ in r["headers"]) for r in with_body)
    assert {r["host"] for r in log} <= {HOST, *tb.ROUTERS}
    # the API key went to the attested host only
    for rec in log:
        if any(KEY in v for _, v in rec["headers"]):
            assert rec["host"] == HOST

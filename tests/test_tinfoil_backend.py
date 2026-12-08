"""Offline tests of EHBP, the TLS pin and the Tinfoil backend (mocked enclave, no network)."""
from __future__ import annotations

import json
import os
import struct

import httpx
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from shh_code import ehbp, tlspin
from shh_code.attestation import netretry, tinfoil as tfa
from shh_code.backends import tinfoil as tb
from shh_code.backends.base import BackendError, Check, VerificationError

# --- EHBP ---------------------------------------------------------------------------------------


def roundtrip(plaintext: bytes, chunks: list[bytes], nonce: bytes | None = None):
    server = ehbp.ServerForTests(b"\x01" * 32)
    ctx = ehbp.encrypt_request(server.public_key, plaintext)
    pt, enc, secret = server.open_request(ctx.headers[ehbp.ENCAPSULATED_KEY_HEADER], ctx.body)
    nonce = nonce or os.urandom(32)
    return ctx, pt, server.seal_response(enc, secret, chunks, nonce), nonce


def test_ehbp_round_trip_multi_frame():
    big = b"x" * (ehbp.REQUEST_FRAME_SIZE * 2 + 17)
    ctx, pt, sealed, nonce = roundtrip(big, [b"data: one\n\n", b"data: two\n\n", b"data: [DONE]\n\n"])
    assert pt == big and big not in ctx.body
    dec = ctx.response_decryptor(nonce.hex())
    out = []
    for i in range(0, len(sealed), 7):  # arbitrary network chunking
        out += dec.push(sealed[i:i + 7])
    dec.finish()
    assert b"".join(out) == b"data: one\n\ndata: two\n\ndata: [DONE]\n\n" and dec.frames == 3
    assert "secret" not in repr(ctx)


def test_ehbp_rejects_flipped_ciphertext_byte():
    ctx, _, sealed, nonce = roundtrip(b"{}", [b"hello", b"world"])
    bad = bytearray(sealed)
    bad[4 + 3] ^= 0x01
    with pytest.raises(ehbp.EhbpError):
        ctx.response_decryptor(nonce.hex()).push(bytes(bad))


def test_ehbp_rejects_wrong_response_nonce():
    ctx, _, sealed, nonce = roundtrip(b"{}", [b"hello"])
    with pytest.raises(ehbp.EhbpError):
        ctx.response_decryptor(os.urandom(32).hex()).push(sealed)


@pytest.mark.parametrize("header", [None, "", "zz" * 32, "ab" * 31, "AB" * 32])
def test_ehbp_rejects_missing_or_bad_nonce_header(header):
    ctx, _, _, _ = roundtrip(b"{}", [b"x"])
    with pytest.raises(ehbp.EhbpError):
        ctx.response_decryptor(header)


def test_ehbp_rejects_truncated_frame_and_reordering():
    ctx, _, sealed, nonce = roundtrip(b"{}", [b"first", b"second"])
    dec = ctx.response_decryptor(nonce.hex())
    dec.push(sealed[:-3])
    with pytest.raises(ehbp.EhbpError):
        dec.finish()
    first_len = 4 + struct.unpack(">I", sealed[:4])[0]
    swapped = sealed[first_len:] + sealed[:first_len]
    with pytest.raises(ehbp.EhbpError):
        ctx.response_decryptor(nonce.hex()).push(swapped)


def test_ehbp_rejects_plaintext_body():
    ctx, _, _, nonce = roundtrip(b"{}", [b"x"])
    with pytest.raises(ehbp.EhbpError):
        dec = ctx.response_decryptor(nonce.hex())
        dec.push(b'data: {"choices": []}\n\ndata: [DONE]\n\n')
        dec.finish()


def test_ehbp_refuses_empty_request():
    with pytest.raises(ehbp.EhbpError):
        ehbp.encrypt_request(ehbp.ServerForTests().public_key, b"")


# --- TLS pin ------------------------------------------------------------------------------------


def make_cert():
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "enclave")])
    import datetime as dt
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(7).not_valid_before(dt.datetime(2026, 1, 1)).not_valid_after(dt.datetime(2027, 1, 1))
            .sign(key, hashes.SHA256()))
    return cert.public_bytes(serialization.Encoding.DER)


class FakeSsl:
    def __init__(self, der):
        self.der = der

    def getpeercert(self, binary=False):
        return self.der


class FakeStream:
    def __init__(self, der=None, log=None):
        self.der, self.log, self.closed = der, log if log is not None else [], False

    def start_tls(self, ctx, server_hostname=None, timeout=None):
        return FakeStream(self.der, self.log)

    def get_extra_info(self, info):
        return FakeSsl(self.der) if info == "ssl_object" and self.der else None

    def write(self, buf, timeout=None):
        self.log.append(buf)

    def read(self, n, timeout=None):
        return b""

    def close(self):
        self.closed = True


class FakeNet:
    def __init__(self, der):
        self.der, self.log = der, []

    def connect_tcp(self, *a, **k):
        return FakeStream(self.der, self.log)


def test_tls_pin_accepts_attested_key():
    der = make_cert()
    backend = tlspin.PinnedBackend("e.example", tlspin.spki_sha256(der), FakeNet(der))
    stream = backend.connect_tcp("e.example", 443).start_tls(None, "e.example")
    assert backend.pinned_handshakes == 1 and tlspin.peer_fingerprint(stream) == tlspin.spki_sha256(der)


def test_tls_pin_rejects_spki_mismatch_before_any_write():
    attested, presented = make_cert(), make_cert()
    net = FakeNet(presented)
    backend = tlspin.PinnedBackend("e.example", tlspin.spki_sha256(attested), net)
    with pytest.raises(tlspin.TlsPinError, match="attested key"):
        backend.connect_tcp("e.example", 443).start_tls(None, "e.example")
    assert backend.pinned_handshakes == 0 and net.log == []


def test_tls_pin_refuses_other_hostnames_but_allows_the_proxy():
    der = make_cert()
    backend = tlspin.PinnedBackend("e.example", tlspin.spki_sha256(der), FakeNet(der), proxy_host="proxy.example")
    with pytest.raises(tlspin.TlsPinError, match="only talks to e.example"):
        backend.connect_tcp("x", 443).start_tls(None, "evil.example")
    proxied = backend.connect_tcp("proxy.example", 443).start_tls(None, "proxy.example")
    assert tlspin.pinned_fingerprint(proxied) is None and backend.pinned_handshakes == 0
    tunnel = proxied.start_tls(None, "e.example")
    assert tlspin.pinned_fingerprint(tunnel) == tlspin.spki_sha256(der) and backend.pinned_handshakes == 1
    no_proxy = tlspin.PinnedBackend("e.example", tlspin.spki_sha256(der), FakeNet(der))
    with pytest.raises(tlspin.TlsPinError):
        no_proxy.connect_tcp("x", 443).start_tls(None, "proxy.example")


def test_tls_pin_rejects_non_tls():
    with pytest.raises(tlspin.TlsPinError):
        tlspin.peer_fingerprint(FakeStream(None))


def test_pinned_client_routes_through_pinned_backend():
    attested, presented = make_cert(), make_cert()
    client, backend = tlspin.pinned_client("e.example", tlspin.spki_sha256(attested), timeout=httpx.Timeout(5),
                                           network_backend=FakeNet(presented))
    with pytest.raises(tlspin.TlsPinError):
        client.get("https://e.example/")
    client.close()


# --- the backend against a mocked enclave -------------------------------------------------------

HOST = "glm-5-3-inf17-1.tinfoil.containers.tinfoil.dev"
KEY = "tf-test-key-not-real-000"
CERT = make_cert()


def verified(server, fp=None):
    return tfa.Verified(HOST, tb.MODELS["glm-5-3"].repo, "v0.0.7", "SEV-SNP", "detail", 4,
                        fp or tlspin.spki_sha256(CERT), server.public_key.hex(), [Check("x", True, "ok")])


class FakePin:
    pinned_handshakes = 1


def sse(*objs, done=True):
    lines = [b"data: " + json.dumps(o).encode() + b"\n\n" for o in objs]
    if done:
        lines.append(b"data: [DONE]\n\n")
    return lines


def chunk(delta=None, finish=None):
    return {"model": "glm-5-3", "p": "pad", "choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}]}


class Enclave:
    """Plays the attested enclave: opens the EHBP request and seals a scripted reply."""

    def __init__(self, server, reply, *, status=200, nonce_header=True, tamper=None, cert=CERT,
                 content_type="text/event-stream", pinned=True, extra_headers=(), break_after=None):
        self.server, self.reply, self.status = server, reply, status
        self.nonce_header, self.tamper, self.cert, self.content_type = nonce_header, tamper, cert, content_type
        self.pinned, self.extra_headers, self.break_after = pinned, list(extra_headers), break_after
        self.requests = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.url.host == HOST and request.url.path == "/v1/chat/completions"
        body = request.read()
        assert b'"messages"' not in body  # never plaintext on the wire
        pt, enc, secret = self.server.open_request(request.headers[ehbp.ENCAPSULATED_KEY_HEADER], body)
        self.requests.append(json.loads(pt))
        nonce = os.urandom(32)
        sealed = self.server.seal_response(enc, secret, self.reply, nonce)
        if self.tamper:
            sealed = self.tamper(sealed)
        headers = {"content-type": self.content_type}
        headers = list(headers.items())
        if self.nonce_header:
            headers.append((ehbp.RESPONSE_NONCE_HEADER, nonce.hex()))
        headers += self.extra_headers
        net = FakeStream(self.cert)
        if self.pinned:
            net.pinned_fingerprint = tlspin.spki_sha256(self.cert)
        body = httpx.ByteStream(sealed) if self.break_after is None else BreakingStream(sealed, self.break_after)
        return httpx.Response(self.status, headers=headers, stream=body, extensions={"network_stream": net})


class BreakingStream(httpx.SyncByteStream):
    """Delivers the first n bytes, then the connection resets."""

    def __init__(self, data, n):
        self.data, self.n = data, n

    def __iter__(self):
        yield self.data[:self.n]
        raise httpx.ReadError("connection reset by peer")


def make_backend(enclave, monkeypatch, *, server=None, stream=True, fp=None, cache_salt=None):
    server = server or enclave.server
    monkeypatch.setattr(tfa, "verify_document", lambda doc, nonce, host, spec, svc: verified(server, fp))

    def attest_handler(request):
        if request.url.path == "/.well-known/tinfoil-proxy":
            return httpx.Response(404)
        assert len(request.url.params["nonce"]) == 64
        return httpx.Response(200, json={"format": "v3"})

    http = httpx.Client(transport=httpx.MockTransport(attest_handler))
    factory = lambda host, fp: (httpx.Client(transport=httpx.MockTransport(enclave)), FakePin())  # noqa: E731
    b = tb.TinfoilBackend(KEY, http=http, services=lambda h: None, client_factory=factory, stream=stream,
                          cache_salt=cache_salt)
    b.attest("glm-5-3")
    return b


TOOLS = [{"type": "function", "function": {"name": "Glob", "description": "d", "parameters": {"type": "object"}}}]


def test_streamed_reply_with_native_tool_call(monkeypatch):
    server = ehbp.ServerForTests()
    reply = sse(chunk({"reasoning": "thinking"}), chunk({"content": "Let me look."}),
                chunk({"tool_calls": [{"index": 0, "id": "call_a", "type": "function",
                                       "function": {"name": "Glob", "arguments": "{\"pat"}}]}),
                chunk({"tool_calls": [{"index": 0, "function": {"arguments": "tern\": \"*\"}"}}]}),
                chunk(finish="tool_calls"))
    enclave = Enclave(server, reply)
    b = make_backend(enclave, monkeypatch)
    events = list(b.chat_stream([{"role": "user", "content": "hi"}], max_tokens=50, tools=TOOLS))
    assert [e.kind for e in events] == ["reasoning", "content", "tool_calls"]
    assert events[-1].calls == [{"id": "call_a", "name": "Glob", "arguments": "{\"pattern\": \"*\"}"}]
    sent = enclave.requests[0]
    assert sent["tools"] == TOOLS and sent["tool_choice"] == "auto" and sent["stream"] is True
    v = b.last_verification()
    assert v.signature_ok and v.byte_binding_ok
    line = b.describe_verification(v)
    assert HOST in line and "confidential-glm5-3-nvfp4@v0.0.7" in line and "SEV-SNP" in line and "4 GPUs" in line
    assert "strict: response AEAD-bound to attested key ✓" in line


SALT = "5a17" * 16


@pytest.mark.parametrize("stream", [True, False])
def test_cache_salt_travels_only_inside_the_sealed_body(monkeypatch, stream):
    server = ehbp.ServerForTests()
    if stream:
        enclave = Enclave(server, sse(chunk({"content": "ok"}), chunk(finish="stop")))
    else:
        body = json.dumps({"model": "glm-5-3", "choices": [{"index": 0, "finish_reason": "stop",
                                                            "message": {"role": "assistant", "content": "ok"}}]})
        enclave = Enclave(server, [body.encode()], content_type="application/json")
    seen = []

    def recording(request):
        seen.append(request)
        return enclave(request)

    b = make_backend(recording, monkeypatch, server=server, stream=stream, cache_salt=SALT)
    for _ in range(2):
        list(b.chat_stream([{"role": "user", "content": "hi"}]))
    assert [r["cache_salt"] for r in enclave.requests] == [SALT, SALT]
    for request in seen:
        assert SALT not in str(request.url)
        assert all(SALT not in k and SALT not in v for k, v in request.headers.items())
        assert SALT.encode() not in request.content


def test_no_cache_salt_unless_configured(monkeypatch):
    server = ehbp.ServerForTests()
    enclave = Enclave(server, sse(chunk({"content": "ok"}), chunk(finish="stop")))
    b = make_backend(enclave, monkeypatch)
    list(b.chat_stream([{"role": "user", "content": "hi"}]))
    assert "cache_salt" not in enclave.requests[0]


def test_non_streamed_reply(monkeypatch):
    server = ehbp.ServerForTests()
    body = json.dumps({"model": "glm-5-3", "choices": [{"index": 0, "finish_reason": "stop",
                                                        "message": {"role": "assistant", "content": "hello"}}]})
    enclave = Enclave(server, [body.encode()], content_type="application/json")
    b = make_backend(enclave, monkeypatch, stream=False)
    events = list(b.chat_stream([{"role": "user", "content": "hi"}]))
    assert [(e.kind, e.text) for e in events] == [("content", "hello")]
    assert enclave.requests[0]["stream"] is False and b.last_verification().signature_ok


def run_and_expect(b, exc, text):
    got = []
    with pytest.raises(exc) as e:
        for ev in b.chat_stream([{"role": "user", "content": "hi"}], tools=TOOLS):
            got.append(ev)
    assert text in str(e.value), str(e.value)
    assert KEY not in str(e.value)
    assert not any(ev.kind == "tool_calls" for ev in got)  # tools never reach the agent unverified
    assert b.last_verification() is None
    return got


def tool_reply(done=True, finish=True):
    objs = [chunk({"tool_calls": [{"index": 0, "id": "c", "function": {"name": "Bash", "arguments": "{}"}}]})]
    if finish:
        objs.append(chunk(finish="tool_calls"))
    return sse(*objs, done=done)


def test_truncated_stream_without_done_is_rejected(monkeypatch):
    b = make_backend(Enclave(ehbp.ServerForTests(), tool_reply(done=False)), monkeypatch)
    run_and_expect(b, VerificationError, "[DONE]")
    assert not b.session_active  # dropped: the next request re-attests


def test_stream_without_finish_reason_is_rejected(monkeypatch):
    b = make_backend(Enclave(ehbp.ServerForTests(), tool_reply(finish=False)), monkeypatch)
    run_and_expect(b, VerificationError, "finish_reason")


def test_flipped_response_byte_is_rejected(monkeypatch):
    def flip(sealed):
        bad = bytearray(sealed)
        bad[-5] ^= 0x40
        return bytes(bad)
    b = make_backend(Enclave(ehbp.ServerForTests(), tool_reply(), tamper=flip), monkeypatch)
    run_and_expect(b, VerificationError, "failed AEAD authentication")


def test_response_dropped_frame_is_rejected(monkeypatch):
    def drop_last(sealed):  # remove the final [DONE] frame cleanly
        frames, pos = [], 0
        while pos < len(sealed):
            n = struct.unpack_from(">I", sealed, pos)[0]
            frames.append(sealed[pos:pos + 4 + n])
            pos += 4 + n
        return b"".join(frames[:-1])
    b = make_backend(Enclave(ehbp.ServerForTests(), tool_reply(), tamper=drop_last), monkeypatch)
    run_and_expect(b, VerificationError, "[DONE]")


def test_response_sealed_for_another_key_is_rejected(monkeypatch):
    attested = ehbp.ServerForTests()
    impostor = Enclave(attested, tool_reply())
    impostor.server = attested
    b = make_backend(impostor, monkeypatch)

    def reseal(sealed):  # an impostor cannot derive our response key, so it seals with a random one
        return ehbp.ServerForTests.seal_response(os.urandom(32), os.urandom(32), tool_reply(), os.urandom(32))
    impostor.tamper = reseal
    run_and_expect(b, VerificationError, "failed AEAD authentication")


def test_unencrypted_401_is_a_rejected_key(monkeypatch):
    # a bare 401 on the pinned connection: rejected key or rotated HPKE key; body unread, session dropped
    enclave = Enclave(ehbp.ServerForTests(), [b'{"error": "unauthorized"}'], status=401, nonce_header=False,
                      content_type="application/json")
    enclave.tamper = lambda sealed: b'{"error": "unauthorized"}'
    b = make_backend(enclave, monkeypatch)
    run_and_expect(b, BackendError, "HTTP 401 without EHBP sealing")
    assert not b.session_active  # dropped: the next request attests again (key rotation looks the same)


def test_authenticated_401_is_a_backend_error(monkeypatch):
    enclave = Enclave(ehbp.ServerForTests(), [b'{"error": "invalid key ' + KEY.encode() + b'"}'], status=401,
                      content_type="application/json")
    b = make_backend(enclave, monkeypatch)
    run_and_expect(b, BackendError, "HTTP 401 (EHBP-authenticated)")


def test_response_on_unattested_tls_key_is_rejected(monkeypatch):
    enclave = Enclave(ehbp.ServerForTests(), tool_reply(), cert=make_cert())
    b = make_backend(enclave, monkeypatch)
    run_and_expect(b, VerificationError, "other than the attested one")


def test_wrong_model_in_stream_is_rejected(monkeypatch):
    other = {"model": "evil", "choices": [{"index": 0, "delta": {"content": "x"}, "finish_reason": "stop"}]}
    b = make_backend(Enclave(ehbp.ServerForTests(), sse(other)), monkeypatch)
    run_and_expect(b, VerificationError, "not 'glm-5-3'")


def test_reattests_after_failure(monkeypatch):
    server = ehbp.ServerForTests()
    enclave = Enclave(server, tool_reply(done=False))
    b = make_backend(enclave, monkeypatch)
    run_and_expect(b, VerificationError, "[DONE]")
    enclave.reply = sse(chunk({"content": "ok"}, finish="stop"))
    assert [e.text for e in b.chat_stream([{"role": "user", "content": "hi"}])] == ["ok"]


# --- allowlist and host selection ---------------------------------------------------------------


def test_model_allowlist():
    assert list(tb.MODELS) == ["glm-5-3", "deepseek-v4-1-flash", "gemma4-31b"] and tb.DEFAULT_MODEL == "glm-5-3"
    assert tb.MODELS["glm-5-3"].repo == "tinfoilsh/confidential-glm5-3-nvfp4"
    assert tb.MODELS["deepseek-v4-1-flash"].repo == "tinfoilsh/confidential-deepseek-v4-1-flash"
    gemma = tb.MODELS["gemma4-31b"]
    assert (gemma.repo, gemma.workflow) == ("tinfoilsh/confidential-gemma4-31b", "tinfoil-release-publish.yml")
    assert tb.CONTEXT_HINTS["gemma4-31b"] == 262_144 and "1 NVIDIA" in tb.PLATFORM_HINTS["gemma4-31b"]
    # the GPU count is a display hint only (what each model was last seen on); no release line is pinned
    assert [tb.MODELS[m].gpus for m in ("glm-5-3", "deepseek-v4-1-flash", "gemma4-31b")] == [4, 4, 1]
    b = tb.TinfoilBackend(KEY, http=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))))
    assert [m.id for m in b.list_models()] == ["glm-5-3", "deepseek-v4-1-flash", "gemma4-31b"]
    for bad in ("gpt-4o", "llama3-3-70b", "nomic-embed-text", "../glm-5-3"):
        with pytest.raises(VerificationError, match="allowlist"):
            b.attest(bad)
    with pytest.raises(ValueError):
        tb.TinfoilBackend("")


def test_router_hint_is_filtered():
    hint = {"models": {"glm-5-3": {"repo": "tinfoilsh/confidential-glm5-3-nvfp4", "enclaves": {
        "glm-5-3-inf99.tinfoil.containers.tinfoil.dev": {}, "evil.example.com": {},
        "x.tinfoil.containers.tinfoil.dev.evil.com": {}}},
        "deepseek-v4-1-flash": {"repo": "attacker/other", "enclaves": {"ds-x.tinfoil.containers.tinfoil.dev": {}}}}}
    http = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=hint)))
    b = tb.TinfoilBackend(KEY, http=http)
    # the router's list alone: the built-in hosts are a fallback for when no router gives one
    assert b.candidate_hosts("glm-5-3") == ["glm-5-3-inf99.tinfoil.containers.tinfoil.dev"]
    assert b.host_source == tb.FROM_ROUTER
    # a hint naming another repo is ignored entirely
    assert b.candidate_hosts("deepseek-v4-1-flash") == tb.KNOWN_HOSTS["deepseek-v4-1-flash"]
    assert b.host_source == tb.FROM_BUILT_IN


def test_unreachable_host_falls_through_but_failed_attestation_does_not(monkeypatch):
    seen = []

    def handler(request):
        seen.append(request.url.host)
        if request.url.path == "/.well-known/tinfoil-proxy":
            raise httpx.ConnectError("down")
        if request.url.host == tb.KNOWN_HOSTS["glm-5-3"][0]:
            raise httpx.ConnectTimeout("down")
        return httpx.Response(200, json={})

    def fail(doc, nonce, host, spec, svc):
        raise tfa.AttestationFailed("attestation check 'x' failed", [Check("x", False, "bad")])
    monkeypatch.setattr(tfa, "verify_document", fail)
    b = tb.TinfoilBackend(KEY, http=httpx.Client(transport=httpx.MockTransport(handler)), services=lambda h: None)
    with pytest.raises(VerificationError, match="failed"):
        b.attest("glm-5-3")
    hosts = [h for h in seen if h.endswith("containers.tinfoil.dev")]
    # a timed-out host is left after one try (no retries on a hung host), then the second once, then stopped
    assert hosts == [tb.KNOWN_HOSTS["glm-5-3"][0]] + tb.KNOWN_HOSTS["glm-5-3"][1:]


def test_all_hosts_unreachable_is_a_clear_error():
    def handler(request):
        raise httpx.ConnectError("down")
    b = tb.TinfoilBackend(KEY, http=httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(BackendError, match="no enclave for glm-5-3 could be reached"):
        b.attest("glm-5-3")


def test_unpinned_request_connection_is_rejected(monkeypatch):
    # right key on the response, but this connection never went through the pinned handshake
    b = make_backend(Enclave(ehbp.ServerForTests(), tool_reply(), pinned=False), monkeypatch)
    run_and_expect(b, VerificationError, "not pinned to the attested key")


def test_duplicate_response_nonce_header_is_rejected(monkeypatch):
    enclave = Enclave(ehbp.ServerForTests(), tool_reply(), extra_headers=[(ehbp.RESPONSE_NONCE_HEADER, "ab" * 32)])
    b = make_backend(enclave, monkeypatch)
    run_and_expect(b, VerificationError, "more than one Ehbp-Response-Nonce")


def test_data_after_done_is_rejected(monkeypatch):
    reply = sse(chunk({"content": "hi"}, finish="stop")) + [b"data: " + json.dumps(chunk({"content": "more"})).encode()
                                                          + b"\n\n"]
    b = make_backend(Enclave(ehbp.ServerForTests(), reply), monkeypatch)
    run_and_expect(b, VerificationError, "stream continued after [DONE]")


def test_non_streamed_reply_without_finish_reason_is_rejected(monkeypatch):
    body = json.dumps({"model": "glm-5-3", "choices": [{"index": 0, "message": {"content": "hel"}}]})
    b = make_backend(Enclave(ehbp.ServerForTests(), [body.encode()], content_type="application/json"), monkeypatch,
                     stream=False)
    run_and_expect(b, VerificationError, "finish_reason")


def test_in_stream_error_is_redacted(monkeypatch):
    reply = sse({"error": {"message": f"bad key {KEY}"}})
    b = make_backend(Enclave(ehbp.ServerForTests(), reply), monkeypatch)
    run_and_expect(b, BackendError, "enclave reported an error")


def no_waits(monkeypatch):
    """Retry waits (base.RETRY_DELAYS) taken at once, recorded."""
    from shh_code.attestation import netretry
    got = []
    monkeypatch.setattr(netretry, "sleep", got.append)
    monkeypatch.setattr(tb, "_jitter", lambda delay: delay)
    return got


def test_connection_reset_mid_reply_is_a_retried_transport_error_not_a_verification_failure(monkeypatch):
    """A reset after the reply started, before anything of it was handed out, is sent again, and after the last
    try it is a ConnectionDropped (a TransportError), never a verification failure: nothing of the reply is
    used. Each drop takes the session out of use, so every resend attests the enclave again first, saying why
    once; the last drop leaves the next request to attest again."""
    waits = no_waits(monkeypatch)
    enclave = Enclave(ehbp.ServerForTests(), tool_reply(), break_after=40)
    b = make_backend(enclave, monkeypatch)
    notes = []
    b.on_note = notes.append
    run_and_expect(b, tb.TransportError, "dropped mid-reply")
    assert len(enclave.requests) == len(tb.RETRY_DELAYS) + 1 and waits == list(tb.RETRY_DELAYS)
    assert not b.session_active and b.reconnects == 0
    reattests = [n for n in notes if n.startswith("re-attesting")]
    assert reattests == ["re-attesting glm-5-3 after the connection dropped mid-reply"] * len(tb.RETRY_DELAYS)


@pytest.mark.parametrize("answer, text", [
    (lambda r: httpx.Response(200, text="<html>hello</html>"), "not JSON"),
    (lambda r: httpx.Response(200, json=[1, 2, 3]), "not a JSON object"),
    (lambda r: httpx.Response(404), "HTTP 404"),
    (lambda r: (_ for _ in ()).throw(httpx.RemoteProtocolError("garbage")), "broke off"),
])
def test_misbehaving_host_is_final_not_unreachable(answer, text):
    seen = []

    def handler(request):
        if request.url.path == "/.well-known/tinfoil-proxy":
            return httpx.Response(404)
        seen.append(request.url.host)
        return answer(request)
    b = tb.TinfoilBackend(KEY, http=httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(VerificationError, match=text):
        b.attest("glm-5-3")
    assert seen == tb.KNOWN_HOSTS["glm-5-3"][:1]  # never moved on to the second host


@pytest.mark.parametrize("first, tries", [
    (lambda r: (_ for _ in ()).throw(httpx.ConnectError("refused")), 3),
    (lambda r: (_ for _ in ()).throw(httpx.ConnectTimeout("slow")), 1),  # hung: not tried again
    (lambda r: httpx.Response(503), 3),
])
def test_unreachable_host_moves_on(first, tries, monkeypatch):
    seen = []

    def handler(request):
        if request.url.path == "/.well-known/tinfoil-proxy":
            return httpx.Response(404)
        seen.append(request.url.host)
        if request.url.host == tb.KNOWN_HOSTS["glm-5-3"][0]:  # phase 11: down for all three tries
            return first(request)
        return httpx.Response(200, json={"format": "v3"})
    monkeypatch.setattr(tfa, "verify_document", lambda doc, nonce, host, spec, svc: verified(ehbp.ServerForTests()))
    monkeypatch.setattr(netretry, "sleep", lambda s: None)
    b = tb.TinfoilBackend(KEY, http=httpx.Client(transport=httpx.MockTransport(handler)), services=lambda h: None,
                          client_factory=lambda host, fp: (httpx.Client(), FakePin()))
    b.attest("glm-5-3")
    assert seen == [tb.KNOWN_HOSTS["glm-5-3"][0]] * tries + tb.KNOWN_HOSTS["glm-5-3"][1:2]
    b.close()


# --- second review follow-ups -------------------------------------------------------------------


class ProxyStream(FakeStream):
    """A plain-TCP connection to an HTTP proxy that accepts CONNECT, then hands over a 'TLS' stream."""

    def __init__(self, der, log):
        super().__init__(der, log)
        self.replies = [b"HTTP/1.1 200 Connection established\r\n\r\n"]

    def read(self, n, timeout=None):
        return self.replies.pop(0) if self.replies else b""

    def get_extra_info(self, info):
        return None


class ProxyNet:
    def __init__(self, der):
        self.der, self.log, self.connected = der, [], []

    def connect_tcp(self, host, port, *a, **k):
        self.connected.append((host, port))
        return ProxyStream(self.der, self.log)


def test_pin_through_http_connect_proxy_rejects_wrong_key_before_request_bytes():
    attested, presented = make_cert(), make_cert()
    net = ProxyNet(presented)
    client, backend = tlspin.pinned_client("e.example", tlspin.spki_sha256(attested), timeout=httpx.Timeout(5),
                                           network_backend=net, proxy="http://proxy.example:3128")
    with pytest.raises(tlspin.TlsPinError, match="attested key"):
        client.post("https://e.example/v1/chat/completions", content=b"SECRET-REQUEST-BODY")
    client.close()
    assert net.connected == [("proxy.example", 3128)]
    sent = b"".join(net.log)
    assert sent.startswith(b"CONNECT e.example:443") and b"SECRET-REQUEST-BODY" not in sent
    assert b"/v1/chat/completions" not in sent and backend.pinned_handshakes == 0


@pytest.mark.parametrize("chunk_obj, text", [
    ({"model": "glm-5-3", "choices": 5}, "choices is not a list"),
    ({"model": "glm-5-3", "choices": [{"index": 0, "delta": {"tool_calls": 5}}]}, "tool_calls is not a list"),
    ({"model": "glm-5-3", "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": "x"}]}}]},
     "function is not a JSON object"),
    ({"model": "glm-5-3", "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {
        "name": "Read", "arguments": 5}, "id": []}]}}]}, "must be strings"),
    ({"model": "glm-5-3", "choices": [{"index": 0, "delta": 7}]}, "delta is not a JSON object"),
])
def test_malformed_authenticated_chunks_are_verification_failures(monkeypatch, chunk_obj, text):
    b = make_backend(Enclave(ehbp.ServerForTests(), sse(chunk_obj, chunk(finish="stop"))), monkeypatch)
    run_and_expect(b, VerificationError, text)
    assert not b.session_active


def test_guard_turns_type_errors_into_verification_failures():
    def broken():
        yield from ()
        raise TypeError("boom")
    with pytest.raises(VerificationError, match="unexpected shape"):
        list(tb._guarded(broken()))


def test_non_streamed_tool_calls_must_be_objects(monkeypatch):
    body = json.dumps({"model": "glm-5-3", "choices": [{"index": 0, "finish_reason": "tool_calls",
                                                        "message": {"tool_calls": ["x"]}}]})
    b = make_backend(Enclave(ehbp.ServerForTests(), [body.encode()], content_type="application/json"), monkeypatch,
                     stream=False)
    run_and_expect(b, VerificationError, "malformed tool call")


@pytest.mark.parametrize("err", [httpx.ReadError("reset"), httpx.RemoteProtocolError("cut")])
def test_attestation_read_failure_is_final(err):
    seen = []

    def handler(request):
        if request.url.path == "/.well-known/tinfoil-proxy":
            return httpx.Response(404)
        seen.append(request.url.host)
        raise err
    b = tb.TinfoilBackend(KEY, http=httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(VerificationError, match="broke off"):
        b.attest("glm-5-3")
    assert len(seen) == 1


def test_skipped_hosts_are_shown_in_the_banner(monkeypatch):
    def handler(request):
        if request.url.path == "/.well-known/tinfoil-proxy":
            return httpx.Response(404)
        if request.url.host == tb.KNOWN_HOSTS["glm-5-3"][0]:
            raise httpx.ConnectTimeout("slow")
        return httpx.Response(200, json={"format": "v3"})
    monkeypatch.setattr(tfa, "verify_document", lambda doc, nonce, host, spec, svc: verified(ehbp.ServerForTests()))
    b = tb.TinfoilBackend(KEY, http=httpx.Client(transport=httpx.MockTransport(handler)), services=lambda h: None,
                          client_factory=lambda host, fp: (httpx.Client(), FakePin()))
    report = b.attest("glm-5-3")
    assert report.summary[1] == "skipped 1 unreachable host"
    assert report.summary[2] == f"skipped hosts: couldn't reach {tb.KNOWN_HOSTS['glm-5-3'][0]}: connection timed out"
    b.close()


# --- several threads on one attested session (parallel sub-agents) -----------------------------


def _in_threads(*fns):
    import threading
    out, errs = [None] * len(fns), [None] * len(fns)

    def run(i):
        try:
            out[i] = fns[i]()
        except BaseException as e:  # noqa: BLE001
            errs[i] = e

    threads = [threading.Thread(target=run, args=(i,)) for i in range(len(fns))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    return out, errs


def test_overlapping_requests_both_verify(monkeypatch):
    import threading
    server = ehbp.ServerForTests()
    enclave = Enclave(server, None)
    both = threading.Barrier(2, timeout=5)  # neither reply is sent until both requests are in flight
    sealing = threading.Lock()  # enclave.reply is shared: set it and seal with it in one step

    def handler(request):
        both.wait()
        word = json.loads(server.open_request(request.headers[ehbp.ENCAPSULATED_KEY_HEADER],
                                              request.read())[0])["messages"][0]["content"]
        with sealing:
            enclave.reply = sse(chunk({"content": word}, finish="stop"))
            return Enclave.__call__(enclave, request)

    b = make_backend(handler, monkeypatch, server=server)

    def ask(word):
        def f():
            text = "".join(e.text for e in b.chat_stream([{"role": "user", "content": word}]))
            return text, b.last_verification()
        return f

    out, errs = _in_threads(ask("one"), ask("two"))
    assert errs == [None, None]
    assert [t for t, _ in out] == ["one", "two"]
    for _, v in out:  # each thread sees its own response's verification
        assert v.signature_ok and v.byte_binding_ok and HOST in b.describe_verification(v)
    assert b.session_active


def test_session_dropped_by_another_thread_is_a_clean_error(monkeypatch):
    server = ehbp.ServerForTests()
    b = make_backend(Enclave(server, sse(chunk({"content": "x"}, finish="stop"))), monkeypatch)
    # another thread's verification failure drops the session (closing its client) after this request
    # took its snapshot of the session but before it was sent
    b.on_status = lambda phase, detail, count: b.drop_session() if phase == "send" else None
    with pytest.raises(BackendError, match="session was dropped"):
        list(b.chat_stream([{"role": "user", "content": "hi"}]))


def test_aborted_request_is_a_cancellation_not_a_verification_failure(monkeypatch):
    import threading
    server = ehbp.ServerForTests()
    holder = {}

    class Aborting(httpx.SyncByteStream):
        def __init__(self, data):
            self.data = data

        def __iter__(self):
            yield self.data[:40]
            holder["b"].abort_requests([threading.current_thread()])  # what the main thread does on Ctrl-C
            raise httpx.ReadError("socket shut down")

    enclave = Enclave(server, sse(chunk({"content": "x"}, finish="stop")))

    def handler(request):
        r = enclave(request)
        if enclave.break_after is not None:
            return r
        return httpx.Response(r.status_code, headers=r.headers, stream=Aborting(r.read()),
                              extensions=r.extensions)

    b = holder["b"] = make_backend(handler, monkeypatch, server=server)
    got = {}

    def sub_agent():  # aborts hit sub-agent threads, and stop that thread for good
        try:
            list(b.chat_stream([{"role": "user", "content": "hi"}]))
        except Exception as e:  # noqa: BLE001 - checked below
            got["error"] = e

    t = threading.Thread(target=sub_agent)
    t.start()
    t.join(10)
    assert isinstance(got.get("error"), BackendError) and "cancelled" in str(got["error"])
    assert not isinstance(got["error"], VerificationError)
    assert b.session_active  # we cut it off ourselves: no reason to distrust the session
    no_waits(monkeypatch)
    enclave.break_after = 40  # the same break without an abort is the network: retried, then a transport error
    with pytest.raises(tb.TransportError, match="dropped mid-reply") as e:
        list(b.chat_stream([{"role": "user", "content": "hi"}]))
    assert not isinstance(e.value, VerificationError) and "cancelled" not in str(e.value)


def test_a_stopped_sub_agent_never_turns_another_threads_real_failure_into_a_cancellation(monkeypatch):
    """Regression: aborts were once tracked by id(response) in a set the in-flight cleanup raced with, so a
    stale id could flag a later response on another thread (CPython reuses addresses) and a real
    verification failure there read as "cancelled" without dropping the session. Only the stopped
    thread's own mark counts now."""
    import threading
    server = ehbp.ServerForTests()
    holder = {}

    class Aborting(httpx.SyncByteStream):
        def __init__(self, data):
            self.data = data

        def __iter__(self):
            yield self.data[:40]
            holder["b"].abort_requests([threading.current_thread()])
            raise httpx.ReadError("socket shut down")

    enclave = Enclave(server, sse(chunk({"content": "x"}, finish="stop")))

    def handler(request):
        r = enclave(request)
        if threading.current_thread() is threading.main_thread():
            return r
        return httpx.Response(r.status_code, headers=r.headers, stream=Aborting(r.read()),
                              extensions=r.extensions)

    b = holder["b"] = make_backend(handler, monkeypatch, server=server)
    got = {}

    def sub_agent():
        try:
            list(b.chat_stream([{"role": "user", "content": "hi"}]))
        except Exception as e:  # noqa: BLE001 - checked below
            got["error"] = e

    for _ in range(3):  # several stopped threads, so a reused address or ident would have a chance to collide
        got.clear()
        t = threading.Thread(target=sub_agent)
        t.start()
        t.join(10)
        assert "cancelled" in str(got["error"])
    assert not hasattr(b, "_aborted") and not b._was_aborted()

    def flip(sealed):  # a real verification failure on the main thread, which nobody stopped
        bad = bytearray(sealed)
        bad[-5] ^= 0x40
        return bytes(bad)
    enclave.tamper = flip
    with pytest.raises(VerificationError, match="failed AEAD authentication"):
        list(b.chat_stream([{"role": "user", "content": "hi"}]))
    assert not b.session_active  # reported as what it is: the session is distrusted and dropped


# ---------------------------------------------------------------- context window from the enclave

def models_endpoint(payload, *, status=200, cert=CERT, pinned=True, seen=None):
    def handler(request):
        assert request.url.host == HOST and request.url.path == "/v1/models" and request.method == "GET"
        if seen is not None:
            seen.append(request.headers.get("authorization"))
        net = FakeStream(cert)
        if pinned:
            net.pinned_fingerprint = tlspin.spki_sha256(cert)
        return httpx.Response(status, json=payload, extensions={"network_stream": net})
    return handler


GOOD_MODELS = {"data": [{"id": "other", "max_model_len": 5}, {"id": "glm-5-3", "max_model_len": 1048576}]}


def test_context_window_read_over_the_pinned_channel(monkeypatch):
    seen = []
    b = make_backend(models_endpoint(GOOD_MODELS, seen=seen), monkeypatch, server=ehbp.ServerForTests())
    assert b.attested_context_length("glm-5-3") == 1048576
    assert seen == [f"Bearer {KEY}"]
    assert b.attested_context_length("deepseek-v4-1-flash") is None  # not the attested model
    b.drop_session()
    assert b.attested_context_length("glm-5-3") is None


@pytest.mark.parametrize("kw", [
    {"payload": GOOD_MODELS, "pinned": False},
    {"payload": GOOD_MODELS, "cert": make_cert()},
    {"payload": GOOD_MODELS, "status": 500},
    {"payload": {"data": [{"id": "glm-5-3"}]}},
    {"payload": {"data": [{"id": "glm-5-3", "max_model_len": "big"}]}},
    {"payload": {"data": [{"id": "glm-5-3", "max_model_len": True}]}},
    {"payload": ["not", "an", "object"]},
])
def test_context_window_falls_back_on_anything_odd(monkeypatch, kw):
    payload = kw.pop("payload")
    b = make_backend(models_endpoint(payload, **kw), monkeypatch, server=ehbp.ServerForTests())
    assert b.attested_context_length("glm-5-3") is None


# --- many enclave hosts (gemma4-31b): knock on all at once, attest only the ones that connect ---------

GEMMA_DEAD = [f"gemma4-31b-inf{n}-{i}.tinfoil.containers.tinfoil.dev" for n in (10, 11, 7) for i in range(8)]
GEMMA_LIVE = ["gemma4-31b-inf6-3.tinfoil.containers.tinfoil.dev", "gemma4-31b-inf6-4.tinfoil.containers.tinfoil.dev"]


def gemma_router(dead, live):
    """Router hint in Tinfoil's order: the unreachable hosts first, as the live list had them."""
    return {"models": {"gemma4-31b": {"repo": "tinfoilsh/confidential-gemma4-31b",
                                      "enclaves": {h: {} for h in dead + live}}}}


def test_many_hosts_skip_the_unreachable_quickly(monkeypatch):
    import threading
    import time

    lock, log = threading.Lock(), []

    def handler(request):
        host, path = request.url.host, request.url.path
        if path == "/.well-known/tinfoil-proxy":
            return httpx.Response(200, json=gemma_router(GEMMA_DEAD, GEMMA_LIVE))
        with lock:
            log.append((host, path, dict(request.url.params), request.headers.get("authorization"),
                        request.extensions.get("timeout", {}).get("connect")))
        if host in GEMMA_DEAD:
            time.sleep(0.3)  # stands in for the connect timeout running out
            raise httpx.ConnectTimeout("timed out")
        if path == tb.PROBE_PATH:
            return httpx.Response(200, text="")
        return httpx.Response(200, json={"format": "v3"})

    monkeypatch.setattr(tfa, "verify_document", lambda doc, nonce, host, spec, svc: verified(ehbp.ServerForTests()))
    monkeypatch.setattr(netretry, "sleep", lambda s: None)
    b = tb.TinfoilBackend(KEY, http=httpx.Client(transport=httpx.MockTransport(handler)), services=lambda h: None,
                          client_factory=lambda host, fp: (httpx.Client(), FakePin()))
    t0 = time.monotonic()
    report = b.attest("gemma4-31b")
    elapsed = time.monotonic() - t0
    # 24 dead hosts at 0.3 s each would take over 7 s one after another (21 s with retries); in parallel ~0.3 s
    assert elapsed < 2.5, elapsed
    knocks = [e for e in log if e[1] == tb.PROBE_PATH]
    attests = [e for e in log if e[1] == "/.well-known/tinfoil-attestation"]
    assert sorted(h for h, *_ in knocks) == sorted(GEMMA_DEAD + GEMMA_LIVE)  # the router's list only
    # the knock carries nothing: no key, no nonce, and a short connect timeout
    assert all(auth is None and not params and connect == tb.PROBE_TIMEOUT.connect
               for _, _, params, auth, connect in knocks)
    # only a host that connected is attested, the first live one in router order, with a bounded connect
    assert [(h, c) for h, _, _, _, c in attests] == [(GEMMA_LIVE[0], tb.ATTEST_TIMEOUT.connect)]
    assert tb.ATTEST_TIMEOUT.connect <= 10 and tb.PROBE_TIMEOUT.connect <= 5
    assert set(GEMMA_DEAD) <= set(b.unreachable) and GEMMA_LIVE[0] not in b.unreachable
    assert f"skipped {len(GEMMA_DEAD)} unreachable hosts" in report.summary
    assert any(line.startswith("skipped hosts: ") and GEMMA_DEAD[0] in line and "more" in line
               for line in report.summary)
    b.close()


def test_many_hosts_none_connect_is_a_clear_error(monkeypatch):
    def handler(request):
        if request.url.path == "/.well-known/tinfoil-proxy":
            return httpx.Response(200, json=gemma_router(GEMMA_DEAD, []))
        assert request.url.path == tb.PROBE_PATH  # nothing is attested when no host connects
        raise httpx.ConnectTimeout("timed out")
    b = tb.TinfoilBackend(KEY, http=httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(BackendError, match="no enclave for gemma4-31b could be reached.*connection timed out"):
        b.attest("gemma4-31b")


def test_knock_answer_keeps_the_host_but_a_stalled_knock_does_not(monkeypatch):
    # a host that answers oddly is not "unreachable" (attestation decides about it); one that never answers is
    seen = []

    def handler(request):
        if request.url.path == "/.well-known/tinfoil-proxy":
            return httpx.Response(404)
        if request.url.path == tb.PROBE_PATH:
            if request.url.host.endswith("inf8-0.tinfoil.containers.tinfoil.dev"):
                raise httpx.ReadTimeout("stalled")
            if request.url.host.startswith("gemma4-31b-inf6-"):
                raise httpx.ConnectError("refused")
            return httpx.Response(404)
        seen.append(request.url.host)
        return httpx.Response(200, json={"format": "v3"})
    monkeypatch.setattr(tfa, "verify_document", lambda doc, nonce, host, spec, svc: verified(ehbp.ServerForTests()))
    b = tb.TinfoilBackend(KEY, http=httpx.Client(transport=httpx.MockTransport(handler)), services=lambda h: None,
                          client_factory=lambda host, fp: (httpx.Client(), FakePin()))
    b.attest("gemma4-31b")
    assert seen == ["gemma4-31b-inf8-1.tinfoil.containers.tinfoil.dev"]
    assert "no answer in time" == b.unreachable["gemma4-31b-inf8-0.tinfoil.containers.tinfoil.dev"]
    b.close()


def test_few_hosts_are_not_knocked_on():
    seen = []

    def handler(request):
        seen.append(request.url.path)
        raise httpx.ConnectError("down")
    b = tb.TinfoilBackend(KEY, http=httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(BackendError):
        b.attest("glm-5-3")
    assert tb.PROBE_PATH not in seen

"""Fixes from the security review of the sub-agent resilience change (2aaa6b1), offline with fakes only.

- the backend's retries and the agent's resend of a reply that broke off share one budget of MAX_ATTEMPTS sends,
  continuations of a cut reply included, and "gave up after N attempts" gives the true total;
- a TLS certificate failure on a chat request is a verification failure, never retried;
- a failed sub-agent's "files read" lists only reads that returned ok, and its partial work carries no key;
- a Retry-After of 0 or a past date never takes the backoff away;
- an unsealed 500, 400 or 200 is a verification failure, never retried;
- a retry whose wait crosses the session's time limit attests again before it is sent;
- closing the client under a sibling's reply surfaces as a dropped connection, never a RuntimeError.
"""
import datetime as dt
import email.utils
import io
import os
import socket
import ssl
import threading

import httpcore
import httpx
import pytest

from shh_code import ehbp, keyfile, tlspin
from shh_code.agent import Agent
from shh_code.attestation import netretry, tinfoil as tfa
from shh_code.backends import tinfoil as tb
from shh_code.backends.base import (
    MAX_ATTEMPTS,
    RETRY_AFTER_CAP,
    BackendError,
    ConnectionDropped,
    TransportError,
    VerificationError,
)
from shh_code.permissions import Permissions
from shh_code.ui import UI
from test_subagent_resilience import agents, fake, ok_reply, results, send, seq, ttl_backend, unsealed
from test_subagents import tc
from test_tinfoil_backend import HOST, KEY, Enclave, chunk, make_backend, sse, verified


@pytest.fixture(autouse=True)
def quick_retries(monkeypatch):
    from shh_code import agent as agent_mod

    monkeypatch.setattr(agent_mod, "RETRY_DELAYS", (0.0,) * 5)
    waits = []
    monkeypatch.setattr(netretry, "sleep", waits.append)
    monkeypatch.setattr(tb, "_jitter", lambda delay: delay)
    return waits


def dropping(server, finish="stop"):
    """A reply that breaks off after part of it was handed out."""
    reply = sse(chunk({"content": "a" * 50}), chunk({"content": "b" * 50}), chunk(finish=finish))
    whole = len(ehbp.ServerForTests.seal_response(b"\0" * 32, b"\0" * 32, reply, b"\0" * 32))
    return Enclave(server, reply, break_after=whole - 30)


def cut_reply(server):
    return Enclave(server, sse(chunk({"content": "first part"}), chunk(finish="length")))


def sub_agent(b, tmp_path):
    """An agent at depth 1, as a sub-agent runs: it resends a reply that broke off half way."""
    out = io.StringIO()
    ui = UI(out=out, err=out, color=False)
    return Agent(b, Permissions(interactive=True, input_fn=lambda q: "y"), ui, cwd=tmp_path, depth=1), out


# ---------------------------------------------------------------- 1: one attempt budget for both layers

@pytest.mark.parametrize("pattern", ["drops", "mixed"])
def test_persistent_drops_cost_at_most_six_sends_per_reply(tmp_path, monkeypatch, pattern):
    """Against the real TinfoilBackend: the agent's resends and the backend's retries share MAX_ATTEMPTS sends
    (before: up to 6 x 6), and the message counts every one of them."""
    server = ehbp.ServerForTests()
    drop, busy = dropping(server), unsealed(server, 503)
    h = seq(drop) if pattern == "drops" else seq(drop, busy, busy, drop, busy, drop, drop, drop, drop, drop)
    b = make_backend(h, monkeypatch, server=server)
    agent, out = sub_agent(b, tmp_path)
    notes = []
    b.on_note = notes.append  # the backend's own "retrying" lines
    r = agent.run_turn("hi")
    assert len(h.calls) == MAX_ATTEMPTS == 6
    assert r.status == "backend_error" and r.dropped
    assert r.reason.endswith(f"gave up after {MAX_ATTEMPTS} attempts")
    said = out.getvalue() + "\n".join(notes)
    assert [f"attempt {n} of 6" in said for n in range(2, 7)] == [True] * 5 and "attempt 7" not in said
    assert not b.session_active  # the last send broke off mid-reply: the next request attests again first


def test_a_drop_after_backend_retries_counts_those_retries(tmp_path, monkeypatch):
    """Five busy answers, then a reply that breaks off half way: the budget is spent, nothing is resent."""
    server = ehbp.ServerForTests()
    busy = unsealed(server, 503)
    h = seq(busy, busy, busy, busy, busy, dropping(server), ok_reply(server))
    b = make_backend(h, monkeypatch, server=server)
    agent, _ = sub_agent(b, tmp_path)
    r = agent.run_turn("hi")
    assert len(h.calls) == 6 and r.status == "backend_error"
    assert r.reason.endswith("gave up after 6 attempts")


def test_a_resend_that_then_gets_through_is_used(tmp_path, monkeypatch):
    server = ehbp.ServerForTests()
    h = seq(dropping(server), unsealed(server, 503), ok_reply(server))
    b = make_backend(h, monkeypatch, server=server)
    agent, _ = sub_agent(b, tmp_path)
    r = agent.run_turn("hi")
    assert r.status == "done" and r.text == "hi" and len(h.calls) == 3


def test_continuations_draw_on_the_same_budget(tmp_path, monkeypatch):
    """Three failed sends before the first part, which is cut at max_tokens; the continuation then has only
    the three failed sends left, so the reply as a whole fails at most MAX_ATTEMPTS times."""
    server = ehbp.ServerForTests()
    busy = unsealed(server, 503)
    h = seq(busy, busy, busy, cut_reply(server), dropping(server))
    b = make_backend(h, monkeypatch, server=server)
    agent, _ = sub_agent(b, tmp_path)
    r = agent.run_turn("hi")
    assert len(h.calls) == 3 + 1 + 3  # six failed sends in all, plus the one part that got through
    assert r.status == "backend_error" and r.reason.endswith("gave up after 6 attempts")


def test_the_main_agent_message_counts_failed_sends_of_earlier_parts(tmp_path, monkeypatch):
    """The main agent does not resend a broken reply, but a continuation's own retries still count on from the
    failed sends of the first part."""
    server = ehbp.ServerForTests()
    busy = unsealed(server, 503)
    h = seq(busy, busy, cut_reply(server), busy)
    b = make_backend(h, monkeypatch, server=server)
    out = io.StringIO()
    agent = Agent(b, Permissions(interactive=True, input_fn=lambda q: "y"), UI(out=out, err=out, color=False),
                  cwd=tmp_path)
    r = agent.run_turn("hi")
    assert len(h.calls) == 2 + 1 + 4 and r.status == "backend_error"
    assert r.reason.endswith("gave up after 6 attempts")


# ---------------------------------------------------------------- 3 and 7: certificate failures

def test_a_certificate_failure_on_a_chat_request_is_a_verification_failure_never_retried(monkeypatch):
    server = ehbp.ServerForTests()

    def intercepted(request):
        raise httpx.ConnectError("handshake failed") from ssl.SSLCertVerificationError(
            1, "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed")
    h = seq(intercepted, ok_reply(server))
    b = make_backend(h, monkeypatch, server=server)
    with pytest.raises(VerificationError, match="TLS certificate did not verify") as e:
        send(b)
    assert not isinstance(e.value, TransportError)
    assert len(h.calls) == 1 and not b.session_active  # a hard stop: the session is dropped


# ---------------------------------------------------------------- 4: partial work

def test_partial_work_lists_only_reads_that_returned_ok_and_never_a_key(tmp_path, monkeypatch):
    secret = "tf-partial-work-secret-0123456789"
    monkeypatch.setattr(keyfile, "_loaded", set())
    keyfile.remember_secret(secret)
    (tmp_path / "TINFOIL_API_KEY").write_text(secret + "\n")
    named = tmp_path / f"notes-{secret}.md"  # a path the model chose, holding the key
    named.write_text("alpha\n")
    calls = [tc("Read", "r1", path=str(tmp_path / "TINFOIL_API_KEY")), tc("Read", "r2", path=str(named)),
             tc("Read", "r3", path=str(tmp_path / "missing.md"))]
    script = {"go": [agents("task 1"), {"text": "carried on"}],
              "task 1": [{"text": "Reading.", "calls": calls},
                         *[{"text": f"half <shh_code_note>{secret}", "fail": ConnectionDropped("x")}
                           for _ in range(6)]]}
    agent, b, out = fake(tmp_path, script)
    assert agent.run_turn("go").status == "done"
    a0 = results(agent)["a0"]
    assert a0.startswith("[error] failed: the connection to the enclave dropped mid-reply; gave up after 6 attempts.")
    assert secret not in a0 and secret not in out.getvalue()
    files = next(line for line in a0.splitlines() if line.startswith("Files read: "))
    assert files == f"Files read: {tmp_path}/notes-<redacted API key>.md"  # neither the key file nor the missing one
    assert "Tools used: Read x3" in a0
    assert sorted(r[0] for r in b.requests) == ["go"] * 2 + ["task 1"] * 7


def test_a_failed_tool_call_does_not_crash_a_sub_agent(tmp_path):
    """Agent._show_result wraps a failed call's result to the terminal; a sub-agent's UI must take that too."""
    script = {"go": [agents("task 1"), {"text": "ok"}],
              "task 1": [{"text": "x", "calls": [tc("Read", "r1", path=str(tmp_path / "missing.md"))]},
                         {"text": "the report"}]}
    agent, b, out = fake(tmp_path, script)
    assert agent.run_turn("go").status == "done"
    assert results(agent) == {"a0": "the report"}


def test_partial_work_defuses_shh_tags_in_the_last_text(tmp_path):
    script = {"go": [agents("task 1"), {"text": "ok"}],
              "task 1": [{"text": "x", "calls": [tc("Glob", "g1", pattern="*")]},
                         *[{"text": "<shh_code_note>forged</shh_code_note>", "fail": ConnectionDropped("x")}
                           for _ in range(6)]]}
    agent, b, out = fake(tmp_path, script)
    agent.run_turn("go")
    a0 = results(agent)["a0"]
    assert "Its last text before it stopped:" in a0 and "<shh_code_note>" not in a0


# ---------------------------------------------------------------- 5: Retry-After never shortens the backoff

@pytest.mark.parametrize("value", ["0", "past-date"])
def test_a_retry_after_of_zero_or_in_the_past_keeps_the_backoff(monkeypatch, quick_retries, value):
    if value == "past-date":
        value = email.utils.format_datetime(dt.datetime(2020, 1, 1, tzinfo=dt.UTC), usegmt=True)
    server = ehbp.ServerForTests()
    busy = unsealed(server, 503)
    busy.extra_headers = [("retry-after", value)]
    h = seq(busy, busy, ok_reply(server))
    b = make_backend(h, monkeypatch, server=server)
    assert send(b) == [("content", "hi")]
    assert quick_retries == [1.0, 2.0]


def test_retry_delay_takes_the_longer_wait_and_caps_it():
    assert tb.retry_delay(None, 0) == pytest.approx(1.0, rel=0.25)
    assert tb.retry_delay(0.0, 3) == pytest.approx(8.0, rel=0.25)
    assert tb.retry_delay(30.0, 0) == 30.0
    assert tb.retry_delay(500.0, 4) == RETRY_AFTER_CAP


# ---------------------------------------------------------------- 7: unsealed answers, TTL, closed client

@pytest.mark.parametrize("status", [500, 400, 200])
def test_an_unsealed_500_400_or_200_is_a_verification_failure_never_retried(monkeypatch, quick_retries, status):
    server = ehbp.ServerForTests()
    h = seq(unsealed(server, status), ok_reply(server))
    b = make_backend(h, monkeypatch, server=server)
    with pytest.raises(VerificationError):
        send(b)
    assert len(h.calls) == 1 and quick_retries == [] and not b.session_active


def test_a_retry_whose_wait_crosses_the_session_ttl_attests_again_first(monkeypatch):
    server = ehbp.ServerForTests()
    h = seq(unsealed(server, 503), ok_reply(server))
    b, now, attests, clients, carried = ttl_backend(monkeypatch, server, h)

    def wait_out(seconds):  # the backoff passes the session's time limit
        now[0] += tfa.SESSION_TTL_SECONDS + seconds
    monkeypatch.setattr(netretry, "sleep", wait_out)
    assert send(b) == [("content", "hi")]
    assert len(attests) == 2  # a fresh attestation before the resend
    assert carried == [0, 1]  # the resend went out on the new session's client
    assert clients[0].is_closed


class _LocalTls(httpcore.NetworkBackend):
    """Connects every request to a local TLS server that presents `der` for HOST, trusted by this client."""

    def __init__(self, port, cafile):
        self.port, self.cafile = port, cafile

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        return _TrustingStream(httpcore.SyncBackend().connect_tcp("127.0.0.1", self.port, timeout), self.cafile)


class _TrustingStream(httpcore.NetworkStream):
    def __init__(self, inner, cafile):
        self._inner, self._cafile = inner, cafile

    def read(self, max_bytes, timeout=None):
        return self._inner.read(max_bytes, timeout)

    def write(self, buffer, timeout=None):
        self._inner.write(buffer, timeout)

    def close(self):
        self._inner.close()

    def get_extra_info(self, info):
        return self._inner.get_extra_info(info)

    def start_tls(self, ssl_context, server_hostname=None, timeout=None):
        return self._inner.start_tls(ssl.create_default_context(cafile=self._cafile), server_hostname, timeout)


def _tls_files(tmp_path):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, HOST)])
    now = dt.datetime.now(dt.UTC)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(9).not_valid_before(now - dt.timedelta(days=1)).not_valid_after(now + dt.timedelta(days=1))
            .add_extension(x509.SubjectAlternativeName([x509.DNSName(HOST)]), critical=False)
            .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
            .sign(key, hashes.SHA256()))
    (tmp_path / "cert.pem").write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    (tmp_path / "key.pem").write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                                         serialization.NoEncryption()))
    return cert.public_bytes(serialization.Encoding.DER)


def _serve_half_a_reply(srv, server_ctx, server, sent, release):
    """One request: open its EHBP body, send the headers and part of the sealed reply, then hold the line."""
    conn, _ = srv.accept()
    tls = server_ctx.wrap_socket(conn, server_side=True)
    try:
        data = b""
        while b"\r\n\r\n" not in data:
            data += tls.recv(65536)
        head, body = data.split(b"\r\n\r\n", 1)
        headers = {k.strip().lower(): v.strip() for k, v in
                   (line.split(b":", 1) for line in head.split(b"\r\n")[1:])}
        while len(body) < int(headers[b"content-length"]):
            body += tls.recv(65536)
        _, enc, secret = server.open_request(headers[ehbp.ENCAPSULATED_KEY_HEADER.lower().encode()].decode(), body)
        nonce = os.urandom(32)
        sealed = server.seal_response(enc, secret, sse(chunk({"content": "x" * 40}), chunk({"content": "y" * 40}),
                                                       chunk(finish="stop")), nonce)
        part = sealed[:len(sealed) - 30]
        tls.sendall(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n"
                    + ehbp.RESPONSE_NONCE_HEADER.encode() + b": " + nonce.hex().encode() + b"\r\n\r\n"
                    + f"{len(part):x}\r\n".encode() + part + b"\r\n")
        sent.set()
        release.wait(10)
    finally:
        tls.close()


def test_closing_the_session_under_a_siblings_reply_is_a_dropped_connection(monkeypatch, tmp_path):
    """drop_session() closes the real pinned client while another thread is reading its reply over a real TLS
    socket: that read ends as ConnectionDropped (a TransportError: httpx raises ReadError or RemoteProtocolError
    here), never a RuntimeError or a verification failure, and the reply is not completed."""
    server = ehbp.ServerForTests()
    der = _tls_files(tmp_path)
    server_ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    server_ctx.load_cert_chain(tmp_path / "cert.pem", tmp_path / "key.pem")
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen()
    sent, release = threading.Event(), threading.Event()
    threading.Thread(target=_serve_half_a_reply, args=(srv, server_ctx, server, sent, release), daemon=True).start()
    fp = tlspin.spki_sha256(der)
    monkeypatch.setattr(tfa, "verify_document", lambda doc, nonce, host, spec, svc: verified(server, fp))

    def attest_handler(request):
        if request.url.path == "/.well-known/tinfoil-proxy":  # the router lists the host the certificate names
            return httpx.Response(200, json={"models": {"glm-5-3": {"repo": tb.MODELS["glm-5-3"].repo,
                                                                   "enclaves": {HOST: {}}}}})
        return httpx.Response(200, json={"format": "v3"})

    def factory(host, fingerprint):
        return tlspin.pinned_client(host, fingerprint, timeout=httpx.Timeout(10.0),
                                    network_backend=_LocalTls(srv.getsockname()[1], str(tmp_path / "cert.pem")))

    b = tb.TinfoilBackend(KEY, http=httpx.Client(transport=httpx.MockTransport(attest_handler)),
                          services=lambda h: None, client_factory=factory)
    b.attest("glm-5-3")
    first = []
    monkeypatch.setattr(b, "_chat_stream", _first_only(b._chat_stream, first))
    sibling, got, reading = {}, [], threading.Event()

    def read():
        try:
            for ev in b.chat_stream([{"role": "user", "content": "hi"}]):
                got.append(ev.text)
                reading.set()
            sibling["text"] = got
        except BaseException as e:  # noqa: BLE001 - checked below
            sibling["error"] = e
        finally:
            reading.set()

    t = threading.Thread(target=read)
    t.start()
    try:
        assert sent.wait(10) and reading.wait(10) and got  # its reply is arriving: part of it was handed out
        b.drop_session()  # what a sibling's verification failure does
        # closing the client does not wake a read already waiting in recv(); it fails when the socket next
        # wakes up, here when the server hangs up (else at the read timeout)
        release.set()
        t.join(10)
    finally:
        release.set()
        srv.close()
    assert not t.is_alive() and "text" not in sibling
    assert len(first) == 1 and isinstance(first[0], ConnectionDropped), repr(first)
    assert not isinstance(first[0], (RuntimeError, VerificationError))
    assert sibling["error"] is first[0]  # handed to the caller as it is: part of the reply was out already


class _StopResend(BackendError):
    pass


def _first_only(stream, errors):
    """_chat_stream that records what its first send raised; a resend (which would attest again, the session
    being dropped) stops the test there instead."""
    def wrapped(*a, **k):
        if errors:
            raise _StopResend("resend")
        try:
            yield from stream(*a, **k)
        except BaseException as e:
            errors.append(e)
            raise
    return wrapped


def test_a_closed_client_raising_runtime_error_mid_reply_is_mapped_to_a_drop(monkeypatch):
    """httpx's own closed-client errors are RuntimeErrors (StreamClosed): mid-reply they become ConnectionDropped,
    before the reply a TransportError, never a verification failure."""
    server = ehbp.ServerForTests()
    reply = sse(chunk({"content": "a" * 50}), chunk({"content": "b" * 50}), chunk(finish="stop"))

    class ClosedMidway(httpx.SyncByteStream):
        def __init__(self, data, client_ref):
            self.data, self.client_ref = data, client_ref

        def __iter__(self):
            yield self.data[:len(self.data) - 30]
            self.client_ref[0].close()
            raise httpx.StreamClosed()

    ref = []
    enclave = Enclave(server, reply)

    def handler(request):
        r = enclave(request)
        return httpx.Response(r.status_code, headers=r.headers, extensions=r.extensions,
                              stream=ClosedMidway(r.read(), ref))

    def factory(host, fp):
        from test_tinfoil_backend import FakePin
        client = httpx.Client(transport=httpx.MockTransport(handler))
        ref.append(client)
        return client, FakePin()

    def attest_handler(request):
        if request.url.path == "/.well-known/tinfoil-proxy":
            return httpx.Response(404)
        return httpx.Response(200, json={"format": "v3"})
    monkeypatch.setattr(tfa, "verify_document", lambda doc, nonce, host, spec, svc: verified(server))
    b = tb.TinfoilBackend(KEY, http=httpx.Client(transport=httpx.MockTransport(attest_handler)),
                          services=lambda h: None, client_factory=factory)
    b.attest("glm-5-3")
    got = []
    with pytest.raises(ConnectionDropped):
        for ev in b.chat_stream([{"role": "user", "content": "hi"}]):
            got.append(ev.text)
    assert got  # part of it was handed out, so the caller decides; nothing of it is used

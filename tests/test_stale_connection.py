"""A pooled keep-alive connection that was closed while idle (a proxy's or NAT's idle timeout) is replaced
by a new connection to the same attested host, with the same TLS pin, without attesting again or saying
anything, but only when the enclave cannot have the request: a WriteError, or a read failure within
STALE_WINDOW seconds of the send, with no connection opened for it. A later failure, a failure on a new
connection, a TLS error other than the peer's close, or a session retired meanwhile goes through the counted,
announced retry; a TLS integrity failure is a hard stop. A reply that broke off after it started, or a new
connection that itself fails, takes the session out of use, and the next request attests again and says why,
once. Offline: a mocked enclave whose pin object counts the connections opened (a new connection is one
more), and a fake clock."""
from __future__ import annotations

import ssl

import httpcore
import httpx
import pytest

from shh_code import ehbp, tlspin
from shh_code.attestation import netretry, tinfoil as tfa
from shh_code.backends import tinfoil as tb
from shh_code.backends.base import TransportError, VerificationError
from test_tinfoil_backend import KEY, Enclave, chunk, sse, verified

DISCONNECTED = "Server disconnected without sending a response."


class Pin:
    """tlspin.PinnedBackend's counters: one more connection opened (and pinned) for every "new" step."""

    def __init__(self) -> None:
        self.pinned_handshakes = 0
        self.connections_opened = 0


class Wire:
    """The connections of one attested session, played in order. Each step is ("new" | "reused", outcome[,
    seconds]): "new" opens a connection before the outcome; the outcome is an Enclave (a reply), an exception
    raised before any byte of a reply, or a callable; `seconds` passes on the fake clock before the outcome
    (a failure that late is not taken for a stale connection)."""

    def __init__(self, *steps) -> None:
        self.steps = list(steps)
        self.calls: list[str] = []
        self.pins: list[Pin] = []
        self.now = [1000.0]

    def factory(self, host, fp):
        pin = Pin()
        self.pins.append(pin)

        def handler(request):
            how, outcome, *later = self.steps[min(len(self.calls), len(self.steps) - 1)]
            self.calls.append(how)
            if how == "new":
                pin.connections_opened += 1
                pin.pinned_handshakes += 1
            self.now[0] += later[0] if later else 0.01
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome(request)
        return httpx.Client(transport=httpx.MockTransport(handler)), pin


@pytest.fixture
def setup(monkeypatch):
    waits: list[float] = []
    monkeypatch.setattr(netretry, "sleep", waits.append)
    monkeypatch.setattr(tb, "_jitter", lambda delay: delay)
    server = ehbp.ServerForTests()
    attests: list[int] = []

    def verify(doc, nonce, host, spec, svc):
        attests.append(1)
        return verified(server)
    monkeypatch.setattr(tfa, "verify_document", verify)

    def attest_handler(request):
        if request.url.path == "/.well-known/tinfoil-proxy":
            return httpx.Response(404)
        return httpx.Response(200, json={"format": "v3"})

    def make(wire: Wire) -> tuple[tb.TinfoilBackend, list[str]]:
        monkeypatch.setattr(tb, "_monotonic", lambda: wire.now[0])
        http = httpx.Client(transport=httpx.MockTransport(attest_handler))
        b = tb.TinfoilBackend(KEY, http=http, services=lambda h: None, client_factory=wire.factory)
        notes: list[str] = []
        b.on_note = notes.append
        b.attest("glm-5-3")
        return b, notes
    return server, make, attests, waits


def ok(server):
    return Enclave(server, sse(chunk({"content": "hi"}), chunk(finish="stop")))


def send(b):
    return "".join(ev.text for ev in b.chat_stream([{"role": "user", "content": "hi"}]))


@pytest.mark.parametrize("stale", [httpx.RemoteProtocolError(DISCONNECTED), httpx.ReadError("connection reset"),
                                   httpx.WriteError("broken pipe")])
def test_a_stale_pooled_connection_is_replaced_without_attesting_again(setup, stale):
    server, make, attests, waits = setup
    wire = Wire(("new", ok(server)), ("reused", stale), ("new", ok(server)))
    b, notes = make(wire)
    assert send(b) == "hi"
    assert send(b) == "hi"  # the pooled connection was dead: a new one, same session
    assert wire.calls == ["new", "reused", "new"]
    assert len(attests) == 1 and b.session_active and len(wire.pins) == 1
    assert b.reconnects == 1 and b.failed_sends == 0
    assert notes == [] and waits == []  # nothing said, no wait, no retry counted


def test_a_stale_connection_reconnect_must_pass_the_pin(setup):
    """The new connection is checked like any other: a TLS key other than the attested one in its handshake
    is a verification failure, a hard stop that drops the session; it is not attested again behind it."""
    server, make, attests, waits = setup
    wire = Wire(("new", ok(server)), ("reused", httpx.RemoteProtocolError(DISCONNECTED)),
                ("new", tlspin.TlsPinError("presented TLS key 00ff..., attested key is abcd...")))
    b, _ = make(wire)
    assert send(b) == "hi"
    with pytest.raises(VerificationError, match="TLS pin to the attested key failed"):
        send(b)
    assert wire.calls == ["new", "reused", "new"] and not b.session_active and len(attests) == 1


def test_a_reconnect_answered_on_another_key_is_refused(setup):
    """The response-side check runs on the new connection too: an answer on a TLS key other than the attested
    one is refused, and nothing more is sent."""
    server, make, attests, _ = setup
    other = Enclave(server, sse(chunk({"content": "x"}), chunk(finish="stop")), cert=__import__(
        "test_tinfoil_backend").make_cert())
    wire = Wire(("new", ok(server)), ("reused", httpx.ReadError("reset")), ("new", other))
    b, _ = make(wire)
    send(b)
    with pytest.raises(VerificationError, match="key other than the attested one"):
        send(b)
    assert len(wire.calls) == 3 and not b.session_active and len(attests) == 1


def test_a_failure_on_a_new_connection_is_not_taken_for_a_stale_one(setup):
    """The same error on a connection opened for this request is the network, not an idle timeout: the
    ordinary retry (with its wait and its place in the budget), on the same session."""
    server, make, attests, waits = setup
    wire = Wire(("new", ok(server)), ("new", httpx.RemoteProtocolError(DISCONNECTED)), ("new", ok(server)))
    b, notes = make(wire)
    send(b)
    assert send(b) == "hi"
    assert b.reconnects == 0 and waits == [tb.RETRY_DELAYS[0]] and len(attests) == 1
    assert any("retrying in" in n for n in notes) and not any(n.startswith("re-attesting") for n in notes)


def test_a_reconnect_that_fails_on_the_network_attests_again(setup):
    server, make, attests, waits = setup
    wire = Wire(("new", ok(server)), ("reused", httpx.RemoteProtocolError(DISCONNECTED)),
                ("new", httpx.ReadError("reset")), ("new", ok(server)))
    b, notes = make(wire)
    send(b)
    assert send(b) == "hi"
    assert wire.calls == ["new", "reused", "new", "new"]
    assert len(attests) == 2 and len(wire.pins) == 2  # a fresh attestation and a fresh pinned client
    assert [n for n in notes if n.startswith("re-attesting")] == [
        "re-attesting glm-5-3 after the connection to it could not be reopened"]
    assert waits == [tb.RETRY_DELAYS[0]]  # that resend is an ordinary retry, counted


def test_a_busy_front_end_on_the_reconnect_keeps_the_session(setup):
    server, make, attests, _ = setup
    busy = Enclave(server, [b"x"], status=503, nonce_header=False, content_type="text/html")
    busy.tamper = lambda sealed: b"<html>busy</html>"
    wire = Wire(("new", ok(server)), ("reused", httpx.ReadError("reset")), ("new", busy), ("reused", ok(server)))
    b, notes = make(wire)
    send(b)
    assert send(b) == "hi" and len(attests) == 1 and b.session_active
    assert not any(n.startswith("re-attesting") for n in notes)


def test_stale_resends_are_bounded(setup):
    """At most one quiet resend per connection the session ever opened: with one connection opened, a second
    dead pooled connection is not resent quietly; the session is taken out of use and the ordinary retry
    (counted, announced) attests again, so nothing loops."""
    server, make, attests, waits = setup
    dead = httpx.RemoteProtocolError(DISCONNECTED)
    wire = Wire(("new", ok(server)), ("reused", dead), ("reused", dead), ("new", ok(server)))
    b, notes = make(wire)
    send(b)
    assert send(b) == "hi"
    assert wire.calls == ["new", "reused", "reused", "new"]
    assert b.reconnects == 1 and len(attests) == 2 and waits == [tb.RETRY_DELAYS[0]]
    assert [n for n in notes if n.startswith("re-attesting")] == [
        "re-attesting glm-5-3 after the connection to it could not be reopened"]


def test_stale_resends_follow_the_connections_opened(setup):
    """Three connections opened: three dead pooled ones are replaced quietly within one request, the fourth is
    not (it would be a second resend for a connection already replaced)."""
    server, make, attests, waits = setup
    dead = httpx.ReadError("connection reset")
    wire = Wire(*[("new", ok(server))] * 3, *[("reused", dead)] * 4, ("new", ok(server)))
    b, _ = make(wire)
    for _ in range(3):
        send(b)
    assert send(b) == "hi"
    assert wire.calls.count("reused") == 4 and b.reconnects == 3
    assert b._session is not None and len(attests) == 2 and len(waits) == 1


def test_a_late_read_failure_on_a_pooled_connection_is_not_quiet(setup):
    """A reset long after the send may be the connection breaking off while the enclave works through a long
    prompt it already has: never a quiet resend, but the counted, announced retry."""
    server, make, attests, waits = setup
    wire = Wire(("new", ok(server)), ("reused", httpx.ReadError("connection reset"), 45.0), ("new", ok(server)))
    b, notes = make(wire)
    send(b)
    assert send(b) == "hi"
    assert b.reconnects == 0 and waits == [tb.RETRY_DELAYS[0]] and len(attests) == 1
    assert any("retrying in" in n for n in notes)


@pytest.mark.parametrize("err", [httpx.ReadError("connection reset"), httpx.RemoteProtocolError(DISCONNECTED)])
def test_an_early_read_failure_on_a_pooled_connection_is_quiet(setup, err):
    server, make, attests, waits = setup
    wire = Wire(("new", ok(server)), ("reused", err, tb.STALE_WINDOW / 2), ("new", ok(server)))
    b, notes = make(wire)
    send(b)
    assert send(b) == "hi"
    assert b.reconnects == 1 and waits == [] and notes == [] and len(attests) == 1


def test_a_write_failure_is_quiet_however_late(setup):
    """A request that could not be written out in full never reached the enclave whole."""
    server, make, attests, waits = setup
    wire = Wire(("new", ok(server)), ("reused", httpx.WriteError("broken pipe"), 30.0), ("new", ok(server)))
    b, notes = make(wire)
    send(b)
    assert send(b) == "hi"
    assert b.reconnects == 1 and waits == [] and notes == []


def _caused(err: httpx.HTTPError, cause: BaseException) -> httpx.HTTPError:
    err.__cause__ = cause
    return err


def test_a_peer_close_under_tls_still_counts_as_stale(setup):
    server, make, _, waits = setup
    wire = Wire(("new", ok(server)),
                ("reused", _caused(httpx.ReadError("eof"), ssl.SSLEOFError(8, "EOF occurred in violation"))),
                ("new", ok(server)))
    b, _ = make(wire)
    send(b)
    assert send(b) == "hi" and b.reconnects == 1 and waits == []


def test_another_tls_error_is_not_stale(setup):
    server, make, attests, waits = setup
    other = ssl.SSLError(1, "[SSL: WRONG_VERSION_NUMBER] wrong version number")
    wire = Wire(("new", ok(server)), ("reused", _caused(httpx.ReadError("tls"), other)), ("new", ok(server)))
    b, _ = make(wire)
    send(b)
    assert send(b) == "hi" and b.reconnects == 0 and waits == [tb.RETRY_DELAYS[0]] and len(attests) == 1


@pytest.mark.parametrize("how", ["reused", "new"])
def test_a_bad_record_mac_is_a_verification_failure(setup, how):
    """A TLS record that fails its integrity check means the bytes were altered in transit: a hard stop that
    drops the session, never a quiet or counted resend."""
    server, make, attests, waits = setup
    mac = ssl.SSLError(1, "[SSL: DECRYPTION_FAILED_OR_BAD_RECORD_MAC] decryption failed or bad record mac")
    mac.reason = "DECRYPTION_FAILED_OR_BAD_RECORD_MAC"  # type: ignore[misc]
    wire = Wire(("new", ok(server)), (how, _caused(httpx.ReadError("tls"), mac)), ("new", ok(server)))
    b, _ = make(wire)
    send(b)
    with pytest.raises(VerificationError, match="integrity check"):
        send(b)
    assert len(wire.calls) == 2 and b.reconnects == 0 and waits == [] and not b.session_active


def test_a_mid_reply_bad_record_mac_is_a_verification_failure():
    mac = ssl.SSLError(1, "[SSL: SSLV3_ALERT_BAD_RECORD_MAC] sslv3 alert bad record mac")
    assert tb.tls_integrity_failure(_caused(httpx.ReadError("x"), _caused(httpcore.ReadError("y"), mac)))
    assert not tb.tls_integrity_failure(_caused(httpx.ReadError("x"), ssl.SSLEOFError(8, "EOF")))
    assert not tb.tls_integrity_failure(httpx.ReadError("reset"))


def test_no_quiet_resend_on_a_session_retired_meanwhile(setup):
    """Another thread replaced the session (its 30 minutes were up, or a failure) while this request failed on
    a dead pooled connection: nothing more goes out on the old one; the ordinary retry uses the new one."""
    server, make, attests, waits = setup
    holder: list[tb.TinfoilBackend] = []

    def retire_then_fail(request):
        holder[0]._retire_session()
        raise httpx.ReadError("connection reset")
    wire = Wire(("new", ok(server)), ("reused", retire_then_fail), ("new", ok(server)))
    b, _ = make(wire)
    holder.append(b)
    send(b)
    assert send(b) == "hi"
    assert b.reconnects == 0 and waits == [tb.RETRY_DELAYS[0]] and len(attests) == 2 and len(wire.pins) == 2


def test_a_connect_failure_on_a_new_tunnel_counts_as_a_new_connection():
    """A proxy that drops the CONNECT for a brand-new tunnel fails before any TLS handshake, so the pinned
    handshake count does not move; the connection count does, so it is never taken for a stale pooled one."""
    class Closed(httpcore.NetworkStream):
        def read(self, max_bytes, timeout=None):
            return b""

        def write(self, buffer, timeout=None):
            pass

        def close(self):
            pass

    class Net(httpcore.NetworkBackend):
        def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
            return Closed()

    client, pin = tlspin.pinned_client("e.example", "00" * 32, timeout=httpx.Timeout(5), network_backend=Net(),
                                       proxy="http://proxy.test:3128")
    try:
        with pytest.raises(httpx.RemoteProtocolError):
            client.post("https://e.example/v1/chat/completions", content=b"x")
    finally:
        client.close()
    assert pin.connections_opened == 1 and pin.pinned_handshakes == 0
    assert not tb._stale_failure(httpx.RemoteProtocolError(DISCONNECTED), 0, pin.connections_opened, 0.0)


def test_a_drop_mid_reply_attests_again_and_says_why_once(setup):
    server, make, attests, _ = setup
    reply = sse(chunk({"content": "a" * 50}), chunk({"content": "b" * 50}), chunk(finish="stop"))
    whole = len(ehbp.ServerForTests.seal_response(b"\0" * 32, b"\0" * 32, reply, b"\0" * 32))
    wire = Wire(("new", Enclave(server, reply, break_after=whole - 30)), ("new", ok(server)))
    b, notes = make(wire)
    got = []
    with pytest.raises(TransportError, match="dropped mid-reply"):
        for ev in b.chat_stream([{"role": "user", "content": "hi"}]):
            got.append(ev.text)
    assert got and not b.session_active and len(attests) == 1  # left to the caller, as before
    assert send(b) == "hi" and len(attests) == 2 and b.reconnects == 0
    assert [n for n in notes if n.startswith("re-attesting")] == [
        "re-attesting glm-5-3 after the connection dropped mid-reply"]


def test_the_ttl_renewal_says_so(setup, monkeypatch):
    server, make, attests, _ = setup
    wire = Wire(("new", ok(server)))
    b, notes = make(wire)
    now = [b._session.attested_at]
    monkeypatch.setattr(b, "_clock", lambda: now[0])
    now[0] += tfa.SESSION_TTL_SECONDS
    assert send(b) == "hi" and len(attests) == 2
    assert notes == ["re-attesting glm-5-3 because its attestation is 30 minutes old"]


def test_after_a_verification_failure_the_reason_is_plain(setup):
    server, make, attests, _ = setup
    wire = Wire(("new", ok(server)))
    b, notes = make(wire)
    b.drop_session()
    assert send(b) == "hi" and notes == ["re-attesting glm-5-3 after a failure"]


def test_the_pinned_pool_expires_idle_connections():
    client, _ = tlspin.pinned_client("e.example", "00" * 32, timeout=httpx.Timeout(5), proxy="http://proxy.test:3128")
    try:
        pool = client._transport._pool  # type: ignore[attr-defined]
        assert pool._keepalive_expiry == tlspin.KEEPALIVE_EXPIRY < 90
    finally:
        client.close()

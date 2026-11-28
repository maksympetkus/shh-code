"""An httpx client whose TLS connections must present one attested public key.

The pin is checked inside the connection setup, right after the TLS handshake and before a
single request byte (or the API key) is written, on the very connection that then carries the
inference request. A second check after each response reads the peer certificate of the
connection the response actually arrived on. Ordinary certificate and hostname validation still
runs as well. HTTP(S) proxies from the environment are honoured by tunnelling (CONNECT), so the
peer certificate seen here is the server's own; an intercepting proxy fails the pin.
"""
from __future__ import annotations

import hashlib
import ssl
import threading
import urllib.parse
import urllib.request

import httpcore
import httpx
from cryptography import x509
from cryptography.hazmat.primitives import serialization

# Parallel sub-agents each hold a connection for a streamed reply. Every connection passes the pin in
# its own handshake, so allowing a few at once changes nothing about what is checked.
MAX_CONNECTIONS = 4
# An idle connection is closed after this many seconds instead of being kept for the next request. Proxies and
# NAT gateways drop idle connections, some without telling either end (the sbx sandbox proxy closed an idle
# tunnel after 90-120 s when measured on 2026-11-25); a connection closed by us costs one new TLS handshake,
# where one closed silently under us costs a failed send. backends/tinfoil.py resends on a new connection when
# a pooled one turns out to be dead anyway.
KEEPALIVE_EXPIRY = 55.0


class TlsPinError(Exception):
    """The server's TLS key is not the attested one."""


def spki_sha256(der_cert: bytes) -> str:
    cert = x509.load_der_x509_certificate(der_cert)
    spki = cert.public_key().public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    return hashlib.sha256(spki).hexdigest()


def peer_fingerprint(stream) -> str:
    ssl_object = stream.get_extra_info("ssl_object") if stream is not None else None
    if ssl_object is None:
        raise TlsPinError("the connection is not TLS, so its key cannot be checked")
    der = ssl_object.getpeercert(True)
    if not der:
        raise TlsPinError("the server presented no certificate")
    return spki_sha256(der)


class _PinnedStream(httpcore.NetworkStream):
    def __init__(self, inner: httpcore.NetworkStream, backend: PinnedBackend) -> None:
        self._inner = inner
        self._backend = backend
        self.pinned_fingerprint: str | None = None  # set only on a stream whose handshake passed the pin

    def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        return self._inner.read(max_bytes, timeout)

    def write(self, buffer: bytes, timeout: float | None = None) -> None:
        self._inner.write(buffer, timeout)

    def close(self) -> None:
        self._inner.close()

    def get_extra_info(self, info: str):
        return self._inner.get_extra_info(info)

    def start_tls(self, ssl_context: ssl.SSLContext, server_hostname: str | None = None,
                  timeout: float | None = None) -> httpcore.NetworkStream:
        if server_hostname != self._backend.host and not (
                self._backend.proxy_host is not None and server_hostname == self._backend.proxy_host):
            self._inner.close()
            raise TlsPinError(f"refusing a TLS session with {server_hostname!r}: this client only talks to "
                              f"{self._backend.host}")
        tls = self._inner.start_tls(ssl_context, server_hostname, timeout)
        if server_hostname != self._backend.host:  # the TLS session to an https:// proxy
            return _PinnedStream(tls, self._backend)
        try:
            fp = peer_fingerprint(tls)
        except TlsPinError:
            tls.close()
            raise
        if fp != self._backend.fingerprint:
            tls.close()
            raise TlsPinError(f"{server_hostname} presented TLS key {fp[:16]}…, attested key is "
                              f"{self._backend.fingerprint[:16]}…")
        self._backend.pinned_handshakes += 1
        pinned = _PinnedStream(tls, self._backend)
        pinned.pinned_fingerprint = fp
        return pinned


def pinned_fingerprint(stream) -> str | None:
    """The attested fingerprint this exact connection was pinned to during its handshake, if any."""
    return getattr(stream, "pinned_fingerprint", None)


class PinnedBackend(httpcore.NetworkBackend):
    def __init__(self, host: str, fingerprint: str, inner: httpcore.NetworkBackend | None = None,
                 proxy_host: str | None = None) -> None:
        self.host = host
        self.proxy_host = proxy_host
        self.fingerprint = fingerprint.lower()
        self.pinned_handshakes = 0
        # TCP connections this client has tried to open (to the host, or to the proxy for a tunnel), counted
        # before the attempt so one that fails in connect or in the proxy's CONNECT still counts. Unchanged
        # across a failed request means the request went out on a pooled connection (backends/tinfoil.py)
        self.connections_opened = 0
        self._count_lock = threading.Lock()
        self._inner = inner or httpcore.SyncBackend()

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        with self._count_lock:
            self.connections_opened += 1
        return _PinnedStream(self._inner.connect_tcp(host, port, timeout, local_address, socket_options), self)

    def connect_unix_socket(self, path, timeout=None, socket_options=None):  # pragma: no cover
        raise TlsPinError("unix sockets are not used")

    def sleep(self, seconds: float) -> None:  # pragma: no cover
        self._inner.sleep(seconds)


def _env_proxy(host: str) -> str | None:
    if urllib.request.proxy_bypass(host):
        return None
    proxies = urllib.request.getproxies()
    return proxies.get("https") or proxies.get("all")


def pinned_client(host: str, fingerprint: str, *, timeout: httpx.Timeout,
                  network_backend: httpcore.NetworkBackend | None = None,
                  proxy: str | None = None) -> tuple[httpx.Client, PinnedBackend]:
    """An httpx.Client that only completes TLS handshakes with `host` presenting `fingerprint`.

    The proxy comes from the environment unless given (tests pass one with a fake network backend)."""
    if proxy is None and network_backend is None:
        proxy = _env_proxy(host)
    backend = PinnedBackend(host, fingerprint, network_backend,
                            proxy_host=urllib.parse.urlsplit(proxy).hostname if proxy else None)
    ctx = httpx.create_ssl_context()
    pool: httpcore.ConnectionPool
    if proxy:
        pool = httpcore.HTTPProxy(proxy_url=proxy, ssl_context=ctx, network_backend=backend,
                                 max_connections=MAX_CONNECTIONS, keepalive_expiry=KEEPALIVE_EXPIRY)
    else:
        pool = httpcore.ConnectionPool(ssl_context=ctx, network_backend=backend, max_connections=MAX_CONNECTIONS,
                                       keepalive_expiry=KEEPALIVE_EXPIRY)
    transport = httpx.HTTPTransport()
    transport._pool.close()
    transport._pool = pool  # httpx exposes no network_backend option; the pool is the supported seam
    client = httpx.Client(transport=transport, timeout=timeout, follow_redirects=False, trust_env=False)
    return client, backend

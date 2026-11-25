"""Network failures in plain words.

httpx names its failures after their class (ProxyError, ConnectTimeout, ...), which means nothing to someone
reading a startup error or /attest. reason() turns a failed request into a short phrase, and unreachable()
puts the host in front: "couldn't reach kdsintf.amd.com: blocked by the network or a proxy" (or says that its
certificate did not verify, or that it broke off the connection). A proxy that
refuses or cannot complete the tunnel (the sbx sandbox proxy answers 403 for a blocked domain and 502 when
the host itself does not answer) raises ProxyError, and both read the same, since from here we cannot tell a
policy block from a host the proxy could not reach.
"""
from __future__ import annotations

import socket

import httpx

BLOCKED = "blocked by the network or a proxy"


def reason(e: BaseException) -> str:
    """Why a request got no answer, in words: "blocked by the network or a proxy", "connection refused",
    "its TLS certificate did not verify (...)",
    "connection timed out", "no answer in time", "the host name could not be resolved (DNS)", or
    "could not connect" for any other transport failure ("the connection broke off" once a reply started)."""
    from .attestation.netretry import certificate_failure

    if certificate_failure(e):
        return "its TLS certificate did not verify (something may be intercepting the connection)"
    seen: set[int] = set()
    cur: BaseException | None = e
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, httpx.ProxyError):
            return BLOCKED
        if isinstance(cur, socket.gaierror):
            return "the host name could not be resolved (DNS)"
        if isinstance(cur, ConnectionRefusedError):
            return "connection refused"
        cur = cur.__cause__ or cur.__context__
    if isinstance(e, httpx.ConnectTimeout):
        return "connection timed out"
    if isinstance(e, httpx.TimeoutException):
        return "no answer in time"
    if isinstance(e, (httpx.ReadError, httpx.RemoteProtocolError)):
        return "the connection broke off"
    return "could not connect"


def unreachable(host: str, e: BaseException) -> str:
    """"couldn't reach <host>: <reason>"; a certificate that did not verify, or a connection that broke off
    after it was made, is said as such, since the host was reached in both cases."""
    from .attestation.netretry import certificate_failure

    if certificate_failure(e):
        return f"{host}: its TLS certificate did not verify (something may be intercepting the connection)"
    if isinstance(e, (httpx.ReadError, httpx.RemoteProtocolError)):
        return f"{host} broke off the connection"
    return f"couldn't reach {host}: {reason(e)}"

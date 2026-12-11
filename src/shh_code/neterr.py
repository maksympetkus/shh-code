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

import re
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
    return f"couldn't reach {host}: {reason(e)}{allow_hint(host, e)}"


def unanswered(host: str, e: BaseException) -> str:
    """Why a service gave no answer, for a check that could not be made: reason() plus, behind an sbx sandbox's
    proxy that refused the tunnel, the allow_hint() for `host` ("blocked by the network or a proxy; in an sbx
    sandbox, allow it ...")."""
    return reason(e) + allow_hint(host, e)


def allow_hint(host: str, e: BaseException) -> str:
    """For a proxy that refused the tunnel with 403 (an sbx sandbox's policy), what to allow: "; in an sbx
    sandbox, allow it on the host with `sbx policy allow network <host>` (docs/network.md lists every host)".
    Nothing is retried or let through because of it; the request has failed either way."""
    cur: BaseException | None = e
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, httpx.ProxyError) and str(cur).lstrip().startswith("403"):
            # the bare host, also from a label such as "AMD KDS (kdsintf.amd.com)"
            m = re.search(r"([a-z0-9-]+(?:\.[a-z0-9-]+)+)\)?$", host.lower())
            if m is None:
                return ""
            return (f"; in an sbx sandbox, allow it on the host with `sbx policy allow network {m.group(1)}` "
                    "(docs/network.md lists every host shh-code needs)")
        cur = cur.__cause__ or cur.__context__
    return ""

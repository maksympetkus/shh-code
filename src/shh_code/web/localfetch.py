"""Fetch one web page from this machine, guarded against reaching anything but the public internet.

Every hop (the first request and each redirect, at most MAX_REDIRECTS) goes through the same guard
before any packet leaves:

  - scheme https (http only when the caller passes allow_http, after the user approved that call);
    no user:password@ in the URL; a sane port;
  - the host is not a local or internal name (localhost, *.local, *.internal, single-label names,
    cloud metadata names) and, if it is an IP literal in any spelling, a public address;
  - the host is resolved here and EVERY address it resolves to must be public: not private,
    loopback, link-local, multicast, unspecified, reserved, CGNAT (100.64/10), site-local, or an
    IPv4-mapped / 6to4 / Teredo / NAT64 address wrapping one of those, and not a cloud metadata
    address (169.254.169.254, fd00:ec2::254, ...).

Without a proxy the connection then goes to the very address that was checked (the TLS SNI, the
certificate check and the Host header still use the hostname), so a DNS answer that changes between
the check and the connect (DNS rebinding) cannot point the request somewhere else.

With an HTTP(S) proxy in the environment (HTTPS_PROXY and friends, honoured unless NO_PROXY exempts
the host), the proxy makes the connection, with the same trust store as a direct fetch (SSL_CERT_FILE and
SSL_CERT_DIR count for both). The guard still refuses literal internal addresses and internal names, the
host must still resolve on this machine and every local answer must be public. A name this machine cannot
resolve raises NeedsProxyDNS: the tool layer asks the user whether the proxy may resolve it (per host;
web.proxy_dns: true lets it for every such name), and the fetch is then repeated with the name in
proxy_dns_hosts. The CONNECT names the host, not the checked address: the domain-filtering proxies this
runs behind (checked live 2026-10-08) answer a CONNECT to a bare IP with their own certificate, so a tunnel
to the checked address cannot work there. The proxy therefore does its own lookup, and a DNS answer that
changes between our check and the proxy's (rebinding at the proxy) could still send it to an internal
address on the proxy's side; for a name only the proxy can resolve, its answer is not checked at all. That
residual risk is the price of running behind a proxy; on a normal machine with no proxy it does not arise,
and the approval question says when a fetch goes through one. A proxy's refusal (an error status to the
CONNECT, a 407, or a 403 whose certificate was issued by a proxy or firewall CA, as this sandbox's
intercepting proxy does) is reported as a network policy, with the proxy's words on the user's screen only:
the first line of its answer for a 407 or an intercepted 403, and for a refused CONNECT only its status line
(httpcore raises ProxyError from the status and reason and closes the tunnel without reading the body, so the
explanation never reaches us); a socks:// proxy without the socksio package is a plain WebError.

Without a proxy, a host with several addresses is connected to Happy Eyeballs-style: families interleaved,
a new attempt every CONNECT_STAGGER seconds, each capped at CONNECT_ATTEMPT, all within the deadline, and
only ever to addresses that passed the guard.

Plain http is allowed only for the URL the user approved with allow_http, and for redirects that stay on
that host and port over http. A redirect from https to http, to another host, or to another port on the same
host, is not followed: fetch raises RedirectElsewhere with the new URL before anything is sent there, and the
tool layer asks the user again (webtools.py; with the plain-http warning for an http target). Redirects
within the same host and port, http:// upgraded to https:// on that host's default ports, and an https
redirect that only adds or drops a leading "www." (site.test -> www.site.test, guard-checked like any hop
and listed in FetchedPage.www_hops) are followed. The timeout is a deadline for the whole fetch, all hops
included. A refusal after the first request went out carries WebError.sent.

No cookies are kept or sent (a fresh client per hop with no cookie jar carried over), no Referer,
a fixed User-Agent ("shh-code", which localsearch sends too), no JavaScript. HTML (text/html,
application/xhtml+xml) is converted to text; text/* (plain, Markdown, CSV, XML, ...), JSON, XML and
application/*+json and *+xml (RSS, Atom) are read as plain text; a PDF, binary data and everything else are
refused. Any 2xx with a body is read (204 is an empty page). At most max_bytes of body are kept. No
compression is asked for, but gzip and deflate sent anyway are inflated in bounded steps so max_bytes counts
the decoded bytes and a decompression bomb stops at the cap; other codings are refused, and a bogus
Content-Encoding on a body that is plainly text is ignored.
An internationalised host name is checked and connected to in its ASCII (punycode) form.
Guard refusals raise WebBlocked before any network access; other failures raise WebError.

For the tool layer's upgrade of plain http:// URLs (webtools: an http URL fetched from this machine is tried as
https first, https_upgrade() gives the URL), a failure of an https request before any answer came back is marked
with WebError.https_failed, a short fixed reason: "connection refused" or "connection reset" (connection_cut,
while connecting), "TLS handshake failed" (an SSL error while connecting, e.g. a server without TLS on that
port: WRONG_VERSION_NUMBER, "record layer failure" through the sbx proxy, seen live 2026-12-11), "certificate not
trusted", "timed out connecting" (httpx.ConnectTimeout: TCP or the TLS handshake), and "the proxy could not
connect to it" (a CONNECT answered 502, 503 or 504). Nothing else is: not an HTTP status, a read timeout or reset
after connecting, a DNS failure, a guard refusal, or a proxy's policy refusal (403, 407), and not a failure on a
redirect hop (`sent` is set then). Only on such a mark may the tool layer offer plain http.
"""
from __future__ import annotations

import codecs
import ipaddress
import queue
import re
import socket
import ssl
import threading
import time
import urllib.parse
import urllib.request
import zlib
from collections.abc import Callable, Iterable

import httpcore
import httpx

from .htmltext import html_to_text
from .types import (
    GENERIC,
    NETWORK_POLICY,
    ORG,
    PROXY,
    SBX,
    SBX_APPROVAL,
    FetchedPage,
    FirewallBlocked,
    NeedsProxyDNS,
    RedirectElsewhere,
    WebBlocked,
    WebError,
)

MAX_REDIRECTS = 5
READ_SLICE = 10.0  # the longest a single connect or read may block, so the overall deadline holds within this
MAX_TEXT_CHARS = 200_000
USER_AGENT = "shh-code"  # fixed, for local fetches and local searches alike; no version, OS or library
ACCEPT = "text/html,application/xhtml+xml,text/plain;q=0.9,application/json;q=0.8"
HTML_TYPES = frozenset({"text/html", "application/xhtml+xml"})
# read as plain text besides text/* and application/*+json, application/*+xml (readable_as)
TEXT_TYPES = frozenset({"application/json", "application/xml"})

# Hostnames that name the machine itself, a local network, or a cloud provider's metadata service.
METADATA_HOSTS = frozenset({"metadata.google.internal", "metadata.goog", "metadata", "instance-data",
                            "instance-data.ec2.internal", "metadata.azure.com", "metadata.tencentyun.com",
                            "metadata.platformequinix.com", "kubernetes.default", "kubernetes.default.svc"})
_LOCAL_SUFFIXES = (".localhost", ".local", ".internal", ".localdomain", ".home.arpa", ".lan", ".intranet",
                   ".corp", ".home", ".private", ".svc", ".cluster.local")
METADATA_IPS = frozenset(ipaddress.ip_address(a) for a in (
    "169.254.169.254", "169.254.170.2", "169.254.169.253", "100.100.100.200", "fd00:ec2::254", "fd00:ec2::23"))
_EXTRA_BLOCKED = tuple(ipaddress.ip_network(n) for n in (
    "0.0.0.0/8", "100.64.0.0/10", "192.0.0.0/24", "192.0.2.0/24", "198.18.0.0/15", "198.51.100.0/24",
    "203.0.113.0/24", "224.0.0.0/4", "240.0.0.0/4", "255.255.255.255/32",
    "::/96", "64:ff9b:1::/48", "100::/64", "2001:db8::/32", "fc00::/7", "fe80::/10", "fec0::/10", "ff00::/8"))
_NAT64 = ipaddress.ip_network("64:ff9b::/96")
_HOST_RE = re.compile(r"^[a-z0-9_]([a-z0-9_-]{0,62})(\.[a-z0-9_]([a-z0-9_-]{0,62}))*$")

Resolver = Callable[[str, int], Iterable[str]]
TransportFactory = Callable[[str, "str | None", "str | None"], httpx.BaseTransport]


# --- the guard --------------------------------------------------------------------------------------

def blocked_reason(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> str | None:
    """Why this address must not be contacted, or None for an ordinary public address."""
    if ip in METADATA_IPS:
        return "a cloud metadata address"
    if isinstance(ip, ipaddress.IPv6Address):
        embedded = None
        if ip.ipv4_mapped is not None:
            embedded = ip.ipv4_mapped
        elif ip.sixtofour is not None:
            embedded = ip.sixtofour
        elif ip.teredo is not None:
            return "a Teredo tunnel address"
        elif ip in _NAT64:
            embedded = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
        if embedded is not None:
            why = blocked_reason(embedded)
            return f"an IPv6 address wrapping {why}" if why else None
    if ip.is_loopback:
        return "a loopback address"
    if ip.is_link_local:
        return "a link-local address"
    if ip.is_multicast:
        return "a multicast address"
    if ip.is_unspecified:
        return "the unspecified address"
    if any(ip in net for net in _EXTRA_BLOCKED if net.version == ip.version):
        return "a private, shared or reserved address"
    if ip.is_private or ip.is_reserved or not ip.is_global:
        return "a private or reserved address"
    if isinstance(ip, ipaddress.IPv6Address) and ip.is_site_local:
        return "a site-local address"
    return None


def _literal_ip(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """The address a host string denotes on its own, including legacy IPv4 spellings (2130706433, 0x7f.1)."""
    h = host.strip("[]")
    try:
        return ipaddress.ip_address(h)
    except ValueError:
        pass
    if re.fullmatch(r"[0-9a-fx.]+", h) and re.search(r"[0-9]", h) and not re.search(r"[g-wyz]", h):
        try:
            return ipaddress.IPv4Address(socket.inet_aton(h))
        except OSError:
            return None
    return None


def _check_url(url: str, allow_http: bool, redirected: bool = False) -> tuple[httpx.URL, str, int]:
    try:
        u = httpx.URL(url)
    except (httpx.InvalidURL, ValueError, TypeError):
        raise WebBlocked("not a valid URL", kind="blocked: invalid URL") from None
    if u.scheme not in ("https", "http"):
        raise WebBlocked(f"only https URLs can be fetched (got {u.scheme or 'no'} scheme)", kind="blocked: scheme")
    if u.scheme == "http" and not allow_http:
        if redirected:
            raise WebBlocked("a redirect to plain http:// was refused (the approval covered the first URL only; "
                             "request the new URL as a call of its own)", kind="blocked: redirect to plain http")
        raise WebBlocked("plain http is not allowed for this fetch (only https)", kind="blocked: plain http")
    if u.userinfo:
        raise WebBlocked("URLs with a user name or password are refused", kind="blocked: credentials in URL")
    # the ASCII (punycode) form: what DNS, the connection and every check below see, so an IDN host is
    # checked as the name that is actually looked up
    try:
        host = u.raw_host.decode("ascii").lower().rstrip(".")
    except UnicodeDecodeError:
        raise WebBlocked("the URL's host is not a valid host name", kind="blocked: invalid URL") from None
    if not host:
        raise WebBlocked("the URL has no host", kind="blocked: invalid URL")
    port = u.port or (443 if u.scheme == "https" else 80)
    if not 0 < port < 65536:
        raise WebBlocked("bad port", kind="blocked: bad port")
    ip = _literal_ip(host)
    if ip is not None:
        why = blocked_reason(ip)
        if why:
            raise WebBlocked(f"{host} is {why}; only public internet addresses can be fetched",
                             kind="blocked: private address")
        return u, host, port
    if not _HOST_RE.match(host):
        raise WebBlocked(f"{host[:100]!r} is not a valid host name", kind="blocked: invalid URL")
    if host == "localhost" or host in METADATA_HOSTS or host.endswith(_LOCAL_SUFFIXES):
        raise WebBlocked(f"{host} is a local, internal or metadata host name", kind="blocked: internal host name")
    if "." not in host:
        raise WebBlocked(f"{host} is a single-label (local network) name", kind="blocked: internal host name")
    return u, host, port


def _default_resolver(host: str, port: int) -> list[str]:
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return [str(info[4][0]) for info in infos]  # the IP address (AF_INET/AF_INET6 only)


def _resolve_checked(host: str, port: int, resolver: Resolver) -> list[str]:
    """All addresses of `host`, each one checked; raises WebBlocked if any is not public."""
    try:
        addrs = [str(a).split("%")[0] for a in resolver(host, port)]
    except (OSError, UnicodeError) as e:
        raise WebError(f"could not resolve {host} ({type(e).__name__})", kind="DNS failure") from None
    if not addrs:
        raise WebError(f"{host} has no addresses", kind="DNS failure")
    out: list[str] = []
    for a in addrs:
        try:
            ip = ipaddress.ip_address(a)
        except ValueError:
            raise WebBlocked(f"{host} resolved to something that is not an IP address",
                             kind="blocked: private address") from None
        why = blocked_reason(ip)
        if why:
            raise WebBlocked(f"{host} resolves to {ip}, {why}; only public internet addresses can be fetched",
                             kind="blocked: private address")
        if str(ip) not in out:
            out.append(str(ip))
    return out


def _env_proxy(scheme: str, host: str) -> str | None:
    if urllib.request.proxy_bypass(host):
        return None
    proxies = urllib.request.getproxies()
    return proxies.get(scheme) or proxies.get("all")


# --- connecting to the checked address ----------------------------------------------------------------

CONNECT_ATTEMPT = 3.0   # the longest one address may take to connect before the next is tried as well
CONNECT_STAGGER = 0.25  # Happy Eyeballs-lite: the next address starts this long after the last one, if still waiting


def _interleave(addresses: list[str]) -> list[str]:
    """The addresses with the families alternating, starting with the family of the resolver's first answer,
    so a broken IPv6 (or IPv4) path costs one attempt, not every address of that family."""
    if not addresses:
        return []
    v6 = [a for a in addresses if ":" in a]
    v4 = [a for a in addresses if ":" not in a]
    first, second = (v6, v4) if ":" in addresses[0] else (v4, v6)
    out: list[str] = []
    for i in range(max(len(first), len(second))):
        out.extend(fam[i] for fam in (first, second) if i < len(fam))
    return out


class _CheckedAddressBackend(httpcore.NetworkBackend):
    """Connects to the addresses that passed the guard instead of resolving the hostname again. Several
    addresses are raced Happy Eyeballs-style: families interleaved, a new attempt every CONNECT_STAGGER seconds
    (or at once when one fails), each attempt capped at CONNECT_ATTEMPT, all within the connect timeout; the
    first to connect wins and the others are closed."""

    def __init__(self, host: str, addresses: list[str], inner: httpcore.NetworkBackend | None = None, *,
                 attempt: float = CONNECT_ATTEMPT, stagger: float = CONNECT_STAGGER) -> None:
        self.host = host
        self.addresses = addresses
        self._inner = inner or httpcore.SyncBackend()
        self._attempt = attempt
        self._stagger = stagger

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        if host.lower().rstrip(".") != self.host:
            raise httpcore.ConnectError(f"refusing to connect to {host!r}: this hop is for {self.host}")
        order = _interleave(self.addresses)
        if not order:
            raise httpcore.ConnectError("no address to connect to")
        if len(order) == 1:
            return self._inner.connect_tcp(order[0], port, timeout, local_address, socket_options)
        deadline = time.monotonic() + (timeout if timeout is not None else self._attempt * len(order))
        results: queue.Queue = queue.Queue()

        def attempt(ip: str, limit: float) -> None:
            try:
                results.put((self._inner.connect_tcp(ip, port, limit, local_address, socket_options), None))
            except Exception as e:  # noqa: BLE001 - handed to the caller below
                results.put((None, e))

        started = pending = 0
        last: Exception | None = None
        while True:
            left = deadline - time.monotonic()
            if started < len(order) and left > 0:
                threading.Thread(target=attempt, args=(order[started], min(self._attempt, left)),
                                 daemon=True, name="shh-connect").start()
                started += 1
                pending += 1
            if pending == 0:
                break
            wait = self._stagger if started < len(order) else max(left, 0) + 1.0
            try:
                stream, error = results.get(timeout=wait)
            except queue.Empty:
                if started >= len(order) and time.monotonic() > deadline + 1.0:
                    break  # pragma: no cover - every attempt is capped at the deadline
                continue
            pending -= 1
            if stream is not None:
                if pending:
                    threading.Thread(target=_close_late, args=(results, pending), daemon=True).start()
                return stream
            last = error
        if isinstance(last, (httpcore.ConnectError, httpcore.ConnectTimeout)):
            raise last
        if last is not None:
            raise httpcore.ConnectError(str(last))
        raise httpcore.ConnectTimeout(f"no address of {self.host} answered in time")

    def connect_unix_socket(self, path, timeout=None, socket_options=None):  # pragma: no cover
        raise httpcore.ConnectError("unix sockets are not used")

    def sleep(self, seconds: float) -> None:  # pragma: no cover
        self._inner.sleep(seconds)


def _close_late(results: queue.Queue, pending: int) -> None:
    """Close the connections of attempts that lost the race."""
    for _ in range(pending):
        stream, _error = results.get()
        if stream is not None:
            try:
                stream.close()
            except Exception:  # noqa: BLE001 - it is being thrown away
                pass


def _default_transport(host: str, address: str | None, proxy: str | None,
                       addresses: list[str] | None = None) -> httpx.BaseTransport:
    if proxy is not None:
        # the same trust store as the direct path (create_ssl_context honours SSL_CERT_FILE / SSL_CERT_DIR), for
        # the site and for an https:// proxy alike; trust_env=False keeps the environment's proxy settings out,
        # since `proxy` was chosen already. A socks:// proxy without socksio raises ImportError here.
        proxy_tls = httpx.create_ssl_context() if proxy[:8].lower() == "https://" else None
        return httpx.HTTPTransport(proxy=httpx.Proxy(proxy, ssl_context=proxy_tls), verify=httpx.create_ssl_context(),
                                   trust_env=False)
    transport = httpx.HTTPTransport(trust_env=False)
    transport._pool.close()
    # httpx exposes no network_backend option; the pool is the supported seam (as in tlspin.py)
    checked = addresses or ([address] if address is not None else [])
    transport._pool = httpcore.ConnectionPool(ssl_context=httpx.create_ssl_context(),
                                              network_backend=_CheckedAddressBackend(host, checked))
    return transport


# --- fetching -------------------------------------------------------------------------------------

def _media_type(value: str) -> tuple[str, str | None]:
    parts = [p.strip() for p in value.split(";")]
    charset = None
    for p in parts[1:]:
        k, _, v = p.partition("=")
        if k.strip().lower() == "charset":
            charset = v.strip().strip('"\'') or None
    return parts[0].lower(), charset


def readable_as(media: str) -> str | None:
    """"html", "text" or None (not read) for a media type."""
    if media in HTML_TYPES:
        return "html"
    if media.startswith("text/") or media in TEXT_TYPES:
        return "text"
    if media.startswith("application/") and media.endswith(("+json", "+xml")):
        return "text"
    return None


def text_codec(label) -> str | None:
    """The codec name for a charset label when it names a text encoding (bytes to str), else None: unknown
    names, and the bytes-to-bytes or str-to-str codecs Python also finds by name (base64, hex, rot13, zlib...),
    which a server must not be able to pick."""
    if not isinstance(label, str) or not label:
        return None
    try:
        info = codecs.lookup(label)
    except (LookupError, ValueError, TypeError):
        return None
    return info.name if getattr(info, "_is_text_encoding", True) else None


def decode_text(body: bytes, charset: str | None) -> str:
    """`body` decoded with `charset` if that is a text encoding, else as UTF-8; never raises (a codec that
    refuses errors="replace", such as idna or undefined, also falls back to UTF-8)."""
    enc = text_codec(charset) or "utf-8"
    try:
        return body.decode(enc, errors="replace")
    except (LookupError, ValueError):
        return body.decode("utf-8", errors="replace")


def _decode(body: bytes, charset: str | None, media: str) -> str:
    enc: str | None = None
    if charset:
        enc = text_codec(charset)
    elif media in HTML_TYPES:
        m = re.search(rb"""<meta[^>]+charset\s*=\s*["']?([A-Za-z0-9._-]{1,40})""", body[:4096], re.IGNORECASE)
        if m:
            enc = text_codec(m.group(1).decode("ascii"))
    if body.startswith(codecs.BOM_UTF8):
        body, enc = body[3:], "utf-8"
    return decode_text(body, enc)


def check_target(url: str) -> None:
    """The guard's checks that need no network (scheme http or https, no user:password@, a sane port, no
    internal name, no internal IP literal in any spelling). The tool layer runs this before asking the
    user anything, for every route. Raises WebBlocked."""
    _check_url(url, allow_http=True)


def _proxy_host(proxy: str) -> str:
    try:
        return urllib.parse.urlsplit(proxy).hostname or proxy
    except ValueError:
        return proxy


def proxy_for(url: str) -> str | None:
    """The host of the environment proxy a local fetch of `url` would go through, or None."""
    try:
        u = httpx.URL(url)
        proxy = _env_proxy(u.scheme, u.raw_host.decode("ascii").lower().rstrip("."))
    except (httpx.InvalidURL, ValueError, TypeError, UnicodeDecodeError):
        return None
    return None if proxy is None else _proxy_host(proxy)


def fetch(url: str, *, allow_http: bool = False, max_bytes: int = 2_000_000, timeout: float = 20.0,
          proxy_dns: bool = False, proxy_dns_hosts: Iterable[str] = (), cancelled: Callable[[], bool] | None = None,
          resolver: Resolver | None = None, transport_factory: TransportFactory | None = None,
          clock: Callable[[], float] = time.monotonic) -> FetchedPage:
    """Fetch `url` from this machine and return it as plain text (see the module docstring for the rules).

    allow_http covers the first request, and plain-http redirects that stay on its host and port; any other
    redirect to http:// raises RedirectElsewhere so the user is asked again. `timeout` is a deadline for the
    whole fetch, every hop included (one read may overrun it by at most READ_SLICE seconds), and `cancelled()`
    is checked before each hop and between chunks; it raises KeyboardInterrupt. A fetch through a proxy to a
    name this machine cannot resolve raises NeedsProxyDNS, unless proxy_dns (web.proxy_dns: every such name)
    or the name is in proxy_dns_hosts (the user said yes for it); then the proxy resolves it.

    resolver(host, port) -> addresses and transport_factory(host, checked_address, proxy) -> transport are
    seams for tests; by default the system resolver and a transport that connects to the checked address
    (or through the environment's proxy) are used."""
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")
    resolver = resolver or _default_resolver
    proxy_ok = {h.lower().rstrip(".") for h in proxy_dns_hosts}
    deadline = clock() + timeout
    current = url
    hop_http = allow_http
    www_hops: list[str] = []
    for hop in range(MAX_REDIRECTS + 1):
        try:
            return_or_next = _hop(current, hop, hop_http, url, www_hops, max_bytes=max_bytes, deadline=deadline,
                                  proxy_dns=proxy_dns, proxy_ok=proxy_ok, cancelled=cancelled, resolver=resolver,
                                  transport_factory=transport_factory, clock=clock)
        except WebError as e:
            if hop > 0:
                e.sent = True  # the first request went out: never "refused before anything was sent"
            raise
        if isinstance(return_or_next, FetchedPage):
            return return_or_next
        current = return_or_next
        hop_http = current[:7].lower() == "http://"
    raise WebError(f"more than {MAX_REDIRECTS} redirects", kind="too many redirects")  # pragma: no cover


def _hop(current: str, hop: int, hop_http: bool, requested: str, www_hops: list[str], *, max_bytes: int,
         deadline: float, proxy_dns: bool, proxy_ok: set[str], cancelled, resolver: Resolver,
         transport_factory: TransportFactory | None, clock: Callable[[], float]) -> FetchedPage | str:
    """One request: the page, or the URL of a redirect that may be followed without asking."""
    _check_cancel(cancelled)
    u, host, port = _check_url(current, hop_http, redirected=hop > 0)
    proxy = _env_proxy(u.scheme, host)
    addresses: list[str]
    if _literal_ip(host) is not None:
        addresses = [str(_literal_ip(host))]
    elif proxy is None:
        addresses = _resolve_checked(host, port, resolver)
    else:
        # The proxy resolves the name again and connects where its own answer points (sandbox proxies
        # filter by domain, so a tunnel to the checked IP is not used; see the module docstring). This
        # machine's answer must exist and be public all the same, unless the user let the proxy resolve it.
        try:
            addresses = _resolve_checked(host, port, resolver)
        except WebBlocked:
            raise
        except WebError:
            if not (proxy_dns or host in proxy_ok):
                raise NeedsProxyDNS(f"{host} can't be resolved on this machine, so it can't be checked before the "
                                    f"proxy {_proxy_host(proxy)} connects; set web.proxy_dns to true in settings.json "
                                    "to let the proxy resolve such names", host, _proxy_host(proxy)) from None
            addresses = []
    via = f" via proxy {_proxy_host(proxy)}" if proxy else ""
    try:
        if transport_factory is not None:
            transport = transport_factory(host, addresses[0] if addresses else None, proxy)
        else:
            transport = _default_transport(host, addresses[0] if addresses else None, proxy, addresses)
    except ImportError:  # httpx without socksio, for a socks:// proxy
        raise WebError(f"SOCKS proxies need the socksio package; install it (pip install socksio) or set "
                       f"HTTPS_PROXY to an HTTP proxy (the proxy in the environment is {_proxy_host(proxy or '')})",
                       kind="socks proxy unsupported") from None
    remaining = deadline - clock()
    if remaining <= 0:
        raise WebError(f"timed out fetching {host}{via}", kind="timeout")
    slice_ = min(remaining, READ_SLICE)
    headers = {"User-Agent": USER_AGENT, "Accept": ACCEPT, "Accept-Language": "en;q=0.9, *;q=0.5",
               "Accept-Encoding": "identity"}  # no compression asked for; a compressed body is still decoded, capped
    with httpx.Client(transport=transport, timeout=httpx.Timeout(slice_), follow_redirects=False,
                      trust_env=False, headers=headers) as client:
        try:
            with client.stream("GET", u) as r:
                if r.is_redirect:
                    return _redirect(r, u, host, hop, www_hops)
                return _read_page(requested, str(u), r, max_bytes, deadline=deadline, clock=clock,
                                  cancelled=cancelled, proxy=proxy, www_hops=tuple(www_hops))
        except WebError as e:  # raised on an answer: this request went out
            e.sent = True
            raise
        except httpx.TimeoutException as e:
            raise _https_failed(WebError(f"timed out fetching {host}{via}", kind="timeout"), u,
                                "timed out connecting" if isinstance(e, httpx.ConnectTimeout) else "") from None
        except httpx.ProxyError as e:  # the proxy answered the CONNECT with an error status
            # 502/503/504: the proxy could not reach the site's port, as a refused or timed-out connect would show
            unreachable = re.match(r"\s*50[234]\b", str(e)) is not None
            raise _https_failed(_connect_refused(host, proxy or "", e), u,
                                "the proxy could not connect to it" if unreachable else "") from None
        except httpx.HTTPError as e:
            connecting = isinstance(e, httpx.ConnectError)  # the TLS handshake is part of connecting
            cut = connection_cut(host, e, via)
            if cut is not None:
                raise _https_failed(cut, u, f"connection {cut_how(e)}" if connecting else "") from None
            msg = str(e)
            if "CERTIFICATE_VERIFY_FAILED" in msg:
                if proxy and any(m in msg for m in _UNKNOWN_ISSUER):
                    raise _https_failed(WebError(
                        f"the TLS certificate shown for {host}{via} comes from an issuer this machine does not "
                        "trust, so nothing was read; this is possibly a network-policy interception (a proxy or "
                        "firewall presenting its own certificate), not necessarily the site",
                        kind="TLS failure: possible interception"), u, "certificate not trusted") from None
                also = f" or of the proxy {_proxy_host(proxy)}" if proxy else ""
                raise _https_failed(WebError(f"the TLS certificate of {host}{also} could not be verified, so "
                                             "nothing was read (a proxy that intercepts or blocks the site does this "
                                             "too)", kind="TLS failure"), u, "certificate not trusted") from None
            if connecting and any(isinstance(c, ssl.SSLError) for c in _causes(e)):
                raise _https_failed(WebError(f"the TLS handshake with {host}{via} failed ({_ssl_reason(e)}), so "
                                             "nothing was sent", kind="TLS failure"), u, "TLS handshake failed") \
                    from None
            raise WebError(f"network error fetching {host}{via} ({type(e).__name__})", kind="network error") from None


def _https_failed(e: WebError, u: httpx.URL, reason: str) -> WebError:
    """`e`, marked as an https request that failed before any answer (WebError.https_failed) when `reason` is
    set and the URL is https."""
    if reason and u.scheme == "https":
        e.https_failed = reason
    return e


def _ssl_reason(e: BaseException) -> str:
    """The SSL library's reason for a failed handshake ("WRONG_VERSION_NUMBER", "record layer failure"), short."""
    for c in _causes(e):
        if isinstance(c, ssl.SSLError):
            reason = getattr(c, "reason", None) or str(c)
            return re.sub(r"\s*\(_ssl\.c:\d+\)", "", str(reason))[:80]
    return "SSL error"  # pragma: no cover - only called with an SSLError in the chain


def https_upgrade(url: str) -> str | None:
    """The https:// form of a plain http:// URL, on the same host, else None. An explicit port is kept
    (http://host:8080/ -> https://host:8080/: the same service, asked to speak TLS; a server without TLS there
    fails the handshake and the caller may fall back), except the http default, which maps to the https default
    (http://host:80/ -> https://host/). The rest of the URL is kept exactly as written."""
    try:
        parts = urllib.parse.urlsplit(url)
        port = parts.port
    except ValueError:
        return None
    if parts.scheme.lower() != "http" or not parts.netloc or not url[:7].lower() == "http://":
        return None
    netloc = parts.netloc
    if port == 80:
        netloc = netloc[:netloc.rindex(":")]
    return "https://" + netloc + url[7 + len(parts.netloc):]


_UNKNOWN_ISSUER = ("self-signed certificate in certificate chain", "self signed certificate in certificate chain",
                   "unable to get local issuer certificate")


def _redirect(r: httpx.Response, u: httpx.URL, host: str, hop: int, www_hops: list[str]) -> str:
    location = r.headers.get("location")
    if not location:
        raise WebError(f"HTTP {r.status_code} redirect without a Location header")
    if hop == MAX_REDIRECTS:
        raise WebError(f"more than {MAX_REDIRECTS} redirects", kind="too many redirects")
    try:
        nxt = u.join(location)
    except (httpx.InvalidURL, ValueError):
        raise WebError("redirect to an invalid URL", kind="blocked: invalid URL") from None
    target = str(nxt)
    _check_url(target, True, redirected=True)  # refused targets (internal names and addresses) first
    if nxt.scheme == "http" and not (u.scheme == "http" and _same_site(u, nxt)):
        raise RedirectElsewhere(f"{host} redirects to plain http://", target, str(u))
    if _same_site(u, nxt):
        return target
    if _www_twin(u, nxt):
        www_hops.append(target)
        return target
    raise RedirectElsewhere(f"{host} redirects to another host or port", target, str(u))


def _effective_port(u: httpx.URL) -> int:
    return u.port or (443 if u.scheme == "https" else 80)


def _same_site(u: httpx.URL, nxt: httpx.URL) -> bool:
    """Whether a redirect stays on the site the user approved: the same host and port. The one change allowed
    is http://host/ moving to https://host/ on the default ports (an upgrade to TLS, not a new service)."""
    if _host_of(nxt) != _host_of(u):
        return False
    if _effective_port(nxt) == _effective_port(u):
        return True
    return u.scheme == "http" and nxt.scheme == "https" and u.port is None and nxt.port is None


def _www_twin(u: httpx.URL, nxt: httpx.URL) -> bool:
    """Whether a redirect only adds or drops a leading "www." on the same host, staying https on the same port
    (site.test -> www.site.test): followed without a new question, still through the guard."""
    if u.scheme != "https" or nxt.scheme != "https" or _effective_port(u) != _effective_port(nxt):
        return False
    a, b = _host_of(u), _host_of(nxt)
    return bool(a and b) and (a == "www." + b or b == "www." + a)


def _host_of(u: httpx.URL) -> str:
    try:
        return u.raw_host.decode("ascii").lower().rstrip(".")
    except UnicodeDecodeError:
        return ""


def _check_cancel(cancelled: Callable[[], bool] | None) -> None:
    if cancelled is not None and cancelled():
        raise KeyboardInterrupt


# Who issued the certificate a proxy-borne response came with: an issuer naming a proxy, firewall or TLS
# inspection product means the proxy, not the site, answered (this sandbox's proxy says "Docker Sandboxes Proxy
# CA"). A heuristic, used only to word a refusal; it never lets anything through.
_INTERCEPT_ISSUER = re.compile(r"proxy|firewall|sandbox|intercept|inspection|zscaler|netskope|fortinet|fortigate|"
                               r"palo ?alto|blue ?coat|forcepoint|websense|mitm|squid|umbrella|sophos",
                               re.IGNORECASE)


def _issuer(r: httpx.Response) -> str:
    """The issuer (O and CN) of the server certificate this response came with, or ""."""
    try:
        stream = r.extensions.get("network_stream")
        ssl_object = stream.get_extra_info("ssl_object") if stream is not None else None
        cert = ssl_object.getpeercert() if ssl_object is not None else None
    except Exception:  # noqa: BLE001 - only used for wording
        return ""
    parts = []
    for rdn in (cert or {}).get("issuer", ()):
        for key, value in rdn:
            if key in ("organizationName", "commonName"):
                parts.append(str(value))
    return ", ".join(parts)


def _raw(r: httpx.Response) -> Iterable[bytes]:
    """The body as sent, chunk by chunk (httpx decodes nothing); a response already read in full (as a test
    transport's are) is handed over as it is."""
    if r.is_stream_consumed:
        yield r.content
        return
    yield from r.iter_raw()


def _short_body(r: httpx.Response, deadline: float, clock: Callable[[], float]) -> str:
    """A short error body (at most 2 KB read) as text, for the user's screen and policy_block only."""
    if r.headers.get("content-encoding", "").strip().lower() not in ("", "identity"):
        return ""
    data = b""
    try:
        for chunk in _raw(r):
            data += chunk
            if len(data) >= 2048 or clock() > deadline:
                break
    except httpx.HTTPError:
        pass
    return data[:2048].decode("utf-8", errors="replace")


def _first_line(text: str) -> str:
    """The first non-empty line of a short error body, cut to 200 characters."""
    return next((ln.strip() for ln in text.splitlines() if ln.strip()), "")[:200]


# --- refusals by a proxy or firewall --------------------------------------------------------------------
# An sbx sandbox's proxy answers a domain it does not let through with HTTP 403 and a short plain-text body,
# over its own TLS for https (its "Docker Sandboxes Proxy CA" certificate), in one of two forms:
#   Blocked by network policy: domain <host>
#     rule:   "<rule-name>" (domain, deny)      <- only for an explicit deny rule
#     origin: <local policy | corporate policy | system policy | ...>
#     detail: <explanation, e.g. "no matching allow rule — blocked by default deny policy">
# or, when the sandbox asks for approvals (seen live 2026-11-25):
#   Approval required for <host>:<port>.
#   Review and respond with:
#     sbx policy approval ls
# The host named in the body is never used: the user is told about the host we asked for.
_SBX_BLOCKED = re.compile(r"^\s*Blocked by network policy:\s*domain\b", re.IGNORECASE | re.MULTILINE)
_SBX_FIELD = re.compile(r"^\s*(rule|origin|detail):[ \t]*(.*?)\s*$", re.IGNORECASE | re.MULTILINE)
_SBX_APPROVAL = re.compile(r"^\s*Approval required for\s+\S+", re.IGNORECASE | re.MULTILINE)
APPROVAL_COMMAND = "sbx policy approval ls"  # shown only when the proxy's answer names exactly this command
_ORG_ORIGIN = re.compile(r"\b(corporate|system|organi[sz]ation)\b", re.IGNORECASE)


def policy_block(text: str, host: str, *, message: str = "") -> FirewallBlocked | None:
    """The FirewallBlocked an sbx proxy's refusal body `text` describes, for a request to `host`, else None.
    origin, detail and rule are kept as the proxy wrote them (cut to 200 characters; escaped where shown).
    `message` is the error's text for the screen and the audit (a plain description of the block if empty)."""
    if _SBX_APPROVAL.search(text):
        approval = APPROVAL_COMMAND if re.search(rf"^\s*{re.escape(APPROVAL_COMMAND)}\s*$", text, re.MULTILINE) else ""
        return FirewallBlocked(message or f"the sandbox firewall wants approval before it lets {host} through "
                               "(network policy, not shh)", host, SBX_APPROVAL, approval=approval)
    if not _SBX_BLOCKED.search(text):
        return None
    fields = {k.lower(): v[:200] for k, v in _SBX_FIELD.findall(text)}
    origin, detail, rule = fields.get("origin", ""), fields.get("detail", ""), fields.get("rule", "")
    how = ORG if _ORG_ORIGIN.search(origin) else SBX
    said = "; ".join(f"{k}: {v}" for k, v in (("origin", origin), ("detail", detail), ("rule", rule)) if v)
    who = "your organisation's network policy" if how == ORG else "the sandbox firewall"
    return FirewallBlocked(message or f"{who} blocked {host} (network policy, not shh{'; ' + said if said else ''})",
                           host, how, origin=origin, detail=detail, rule=rule)


def _connect_refused(host: str, proxy: str, e: Exception) -> WebError:
    text = f"the proxy or firewall refused {host}: a network policy, not shh (proxy {_proxy_host(proxy)} " \
           f"answered {str(e)[:120]})"
    if re.match(r"\s*403\b", str(e)):  # a CONNECT refused outright: httpcore never reads the body
        return FirewallBlocked(text, host, PROXY)
    return WebError(text, kind=NETWORK_POLICY)


def _causes(e: BaseException) -> Iterable[BaseException]:
    seen: set[int] = set()
    cur: BaseException | None = e
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        yield cur
        cur = cur.__cause__ or cur.__context__


_CUT_WORDS = (("connection refused", "refused"), ("connection reset", "reset"), ("reset by peer", "reset"))


def cut_how(e: BaseException) -> str:
    """"refused" or "reset" when the connection was refused or reset (anywhere in the cause chain), else ""."""
    for cur in _causes(e):
        if isinstance(cur, ConnectionRefusedError):
            return "refused"
        if isinstance(cur, ConnectionResetError):
            return "reset"
        low = str(cur).lower()
        how = next((w for phrase, w in _CUT_WORDS if phrase in low), "")
        if how:
            return how
    return ""


def connection_cut(host: str, e: BaseException, via: str = "") -> FirewallBlocked | None:
    """A connection to `host` that was refused or reset before any answer (what a firewall that is not a proxy
    does, and also a site that is down): a FirewallBlocked of the GENERIC kind, worded as maybe a firewall.
    Through a proxy (`via` set) only a reset counts: a refused connection there is the proxy itself not
    answering, which says nothing about the host."""
    how = cut_how(e)
    if not how or (via and how == "refused"):
        return None
    return FirewallBlocked(f"couldn't reach {host}{via} (connection {how}); if a firewall blocks it, allow it and "
                           "retry", host, GENERIC)


def _request_proxy(url: httpx.URL) -> str | None:
    try:
        return _env_proxy(url.scheme, url.raw_host.decode("ascii").lower().rstrip("."))
    except (ValueError, TypeError, UnicodeDecodeError):
        return None


def policy_refusal(r: httpx.Response, *, deadline: float, clock: Callable[[], float] = time.monotonic,
                   ) -> WebError | None:
    """For other local requests (search, the searx.space list) made through httpx with the environment's
    proxy: the WebError a local fetch would give when this response is a proxy's or firewall's refusal (a 407,
    or a 403 that came with a certificate from a proxy or firewall CA), else None. The first line of the
    proxy's explanation goes in the message, for the screen; the kind is the fixed NETWORK_POLICY."""
    proxy = _request_proxy(r.url)
    if proxy is None or r.status_code not in (403, 407):
        return None
    e = _refused(r, proxy, deadline, clock)
    return e if e.kind == NETWORK_POLICY else None


def proxy_refused(url: httpx.URL | str, e: Exception) -> WebError:
    """A refused CONNECT (httpx.ProxyError) on another local request, worded as a local fetch words it."""
    u = httpx.URL(url)
    return _connect_refused(u.host, _request_proxy(u) or "the proxy", e)


def request_cut(url: httpx.URL | str, e: BaseException) -> FirewallBlocked | None:
    """connection_cut for another local request (search) made with the environment's proxy."""
    try:
        u = httpx.URL(url)
        host = u.raw_host.decode("ascii").lower().rstrip(".")
    except (httpx.InvalidURL, ValueError, TypeError, UnicodeDecodeError):
        return None
    proxy = _request_proxy(u)
    return connection_cut(host, e, f" via proxy {_proxy_host(proxy)}" if proxy else "")


# Headers a forwarding proxy adds to an answer it gave or passed on: Via (RFC 9110), Squid's X-Squid-Error, and
# Proxy-Agent. Their presence on a plain-http 403 means a proxy handled it, so its body may be the proxy's own
_PROXY_MARKERS = ("via", "x-squid-error", "proxy-agent")


def _refused(r: httpx.Response, proxy: str | None, deadline: float, clock: Callable[[], float]) -> WebError:
    """The error for a non-2xx answer. Through a proxy, a 407, or a 403 that came with a proxy's or firewall's own
    certificate, is the proxy's refusal. A 403 to plain http through a proxy is taken for a policy block
    (policy_block's body pattern) only when the answer also carries a proxy's own marker (_PROXY_MARKERS, e.g.
    Via); otherwise it is the site's own 403, since over plain http a site can write any body it likes. The sbx
    proxy adds no such marker (checked 2026-11-26: its refusal carries only Content-Type, Date and
    Content-Length, and answers it passes on carry no Via), so an sbx refusal of plain http is reported as an
    HTTP 403 that the firewall may have given. The body pattern only counts on an answer the proxy itself gave,
    so a site cannot pass its own 403 off as a firewall's."""
    host = r.url.host
    status = r.status_code
    if proxy is None:
        return WebError(f"HTTP {status} from {host}", kind=f"http status {status}")
    via = _proxy_host(proxy)
    issuer = _issuer(r) if r.url.scheme == "https" else ""
    intercepted = bool(issuer and _INTERCEPT_ISSUER.search(issuer))
    marked = r.url.scheme == "http" and any(h in r.headers for h in _PROXY_MARKERS)
    if status == 407 or (status == 403 and (intercepted or r.url.scheme == "http")):
        body = _short_body(r, deadline, clock)
        line = _first_line(body)
        said = f'; it said: "{line}"' if line else ""
        text = f"the proxy or firewall refused {host}: a network policy, not shh (proxy {via}, HTTP {status}{said})"
        if status == 407:
            return WebError(text, kind=NETWORK_POLICY)
        block = policy_block(body, _host_of(r.url) or host, message=text) if intercepted or marked else None
        if block is not None:
            return block
        if intercepted:  # a proxy's own certificate on a 403: a policy refusal, whoever's
            return FirewallBlocked(text, _host_of(r.url) or host, PROXY)
        # plain http with no proxy marker: the proxy's refusal cannot be told from the site's own 403
        return WebError(f"HTTP 403 from {host} via proxy {via}: the proxy or firewall may have refused it (a "
                        f"network policy, not shh){said}", kind="http status 403")
    return WebError(f"HTTP {status} from {host} via proxy {via}", kind=f"http status {status}")


# --- the body: decompression with the cap on the decoded size --------------------------------------------

def _plainly_text(data: bytes) -> bool:
    """Whether the start of a body is evidently uncompressed text (no NUL, hardly any control bytes)."""
    head = data[:1024]
    if not head or head.startswith(b"\x1f\x8b") or b"\x00" in head:
        return False
    control = sum(1 for b in head if b < 0x20 and b not in (0x09, 0x0A, 0x0C, 0x0D, 0x1B))
    return control * 50 <= len(head)


class _Inflater:
    """gzip or deflate, decoded in bounded steps: never more output than asked for per step, so a small body
    that inflates a thousandfold (a decompression bomb) stops at the size cap without being expanded."""

    def __init__(self, coding: str) -> None:
        self.coding = coding
        self._d = zlib.decompressobj(31 if coding == "gzip" else 15)
        self._started = False
        self.tail = b""

    def step(self, data: bytes, limit: int) -> bytes:
        """At most `limit` (>= 1) bytes of output from `data`; what is left over is in self.tail."""
        try:
            out = self._d.decompress(data, limit)
        except zlib.error:
            if self.coding == "deflate" and not self._started:  # raw deflate without the zlib header
                self._d = zlib.decompressobj(-15)
                out = self._d.decompress(data, limit)
            else:
                raise
        self._started = True
        self.tail = b"" if self._d.eof else self._d.unconsumed_tail
        return out


def _codings(value: str) -> list[str]:
    codings = [c.strip().lower() for c in value.split(",")]
    return [c for c in codings if c and c != "identity"]


def _read_page(requested: str, final: str, r: httpx.Response, max_bytes: int, *, deadline: float = float("inf"),
               clock: Callable[[], float] = time.monotonic, cancelled: Callable[[], bool] | None = None,
               proxy: str | None = None, www_hops: tuple[str, ...] = ()) -> FetchedPage:
    if r.status_code == 204:  # no content: an empty page
        return FetchedPage(url=requested, final_url=final, content_type="", text="", www_hops=www_hops)
    if not 200 <= r.status_code < 300:
        raise _refused(r, proxy, deadline, clock)
    media, charset = _media_type(r.headers.get("content-type", ""))
    kind = readable_as(media)
    if media == "application/pdf":
        raise WebError("the URL is a PDF, which this fetcher does not read; fetch the HTML page that links to it "
                       "instead (on arXiv, the /abs/ page rather than /pdf/)", kind="unsupported content type")
    if media == "application/octet-stream":
        raise WebError("the server sent binary data (application/octet-stream), which this fetcher does not read; "
                       "fetch the HTML page about it instead", kind="unsupported content type")
    if kind is None:
        raise WebError(f"unsupported content type {media[:80] or '(none)'}; only HTML and text (plain text, "
                       "Markdown, CSV, JSON, XML, RSS/Atom) are read", kind="unsupported content type")
    codings = _codings(r.headers.get("content-encoding", ""))
    if len(codings) > 1:
        raise WebError(f"the server sent a body with several content encodings ({', '.join(codings)[:60]}), which "
                       "this fetcher does not decode", kind="unsupported content encoding")
    coding = codings[0] if codings else ""
    if coding == "x-gzip":
        coding = "gzip"
    if coding in ("br", "zstd", "compress", "x-compress"):
        raise WebError(f"the server sent a compressed body ({coding}) although none was asked for, and this fetcher "
                       "only decodes gzip and deflate", kind="unsupported content encoding")
    body, truncated = _read_body(r, coding, max_bytes, deadline=deadline, clock=clock, cancelled=cancelled)
    text = _decode(body, charset, media)
    links: list[str] = []
    if kind == "html":
        text, links = html_to_text(text, final)
    if len(text) > MAX_TEXT_CHARS:
        text, truncated = text[:MAX_TEXT_CHARS], True
    return FetchedPage(url=requested, final_url=final, content_type=media, text=text, links=tuple(links),
                       truncated=truncated, www_hops=www_hops)


def _read_body(r: httpx.Response, coding: str, max_bytes: int, *, deadline: float, clock: Callable[[], float],
               cancelled: Callable[[], bool] | None) -> tuple[bytes, bool]:
    """The body as sent (iter_raw: httpx decodes nothing), inflated here when gzip or deflate, with max_bytes
    counting the decoded bytes. An unknown coding (servers send "utf-8" and the like) is read as is when the
    body is plainly text, and refused otherwise. Returns (at most max_bytes bytes, whether it was cut)."""
    inflater: _Inflater | None = None
    known = coding in ("", "gzip", "deflate")
    chunks: list[bytes] = []
    size = raw = 0
    first = True
    for chunk in _raw(r):  # counted as they arrive; stop once past the cap
        _check_cancel(cancelled)
        if clock() > deadline:
            raise WebError(f"timed out reading {r.url.host}", kind="timeout")
        if not chunk:
            continue
        raw += len(chunk)
        if first:
            first = False
            if not known:
                if not _plainly_text(chunk):
                    raise WebError(f"the server labelled its body with an unknown content encoding ({coding[:40]}) "
                                   "and it is not plain text", kind="unsupported content encoding")
                coding = ""  # a bogus label on a plain body
            elif coding:
                inflater = _Inflater(coding)
        if inflater is None:
            chunks.append(chunk)
            size += len(chunk)
            if size > max_bytes:
                return b"".join(chunks)[:max_bytes], True
            continue
        data = chunk
        while data:
            try:
                out = inflater.step(data, max_bytes + 1 - size)
            except zlib.error:
                if size == 0 and not chunks and _plainly_text(chunk):  # labelled gzip, sent plain
                    inflater, coding = None, ""
                    chunks.append(chunk)
                    size += len(chunk)
                    break
                raise WebError(f"the server's {coding} body is corrupt", kind="bad content encoding") from None
            chunks.append(out)
            size += len(out)
            if size > max_bytes:
                return b"".join(chunks)[:max_bytes], True
            data = inflater.tail
            if not out and data:  # pragma: no cover - zlib always makes progress with limit >= 1
                break
        if raw > 4 * max_bytes:  # compressed input that yields next to nothing: stop, like the cap
            return b"".join(chunks)[:max_bytes], True
    return b"".join(chunks), False


def read_limited(r: httpx.Response, max_bytes: int, *, deadline: float,
                 clock: Callable[[], float] = time.monotonic) -> tuple[bytes, bool]:
    """A streamed reply's body as _read_body reads it (raw bytes, gzip or deflate inflated here, max_bytes
    counting the decoded size, the deadline checked as each chunk arrives), for the local searches and the
    lists and documents fetched alongside them. Returns (at most max_bytes bytes, whether it was cut)."""
    codings = _codings(r.headers.get("content-encoding", ""))
    if len(codings) > 1:
        raise WebError(f"the server sent a body with several content encodings ({', '.join(codings)[:60]})",
                       kind="unsupported content encoding")
    coding = codings[0] if codings else ""
    if coding == "x-gzip":
        coding = "gzip"
    return _read_body(r, coding, max_bytes, deadline=deadline, clock=clock, cancelled=None)


def read_capped(r: httpx.Response, max_bytes: int, *, deadline: float, what: str,
                clock: Callable[[], float] = time.monotonic) -> bytes:
    """read_limited, but a body past max_bytes is an error (a JSON document cut short is no use)."""
    body, cut = read_limited(r, max_bytes, deadline=deadline, clock=clock)
    if cut:
        raise WebError(f"{what} is larger than the {max_bytes:,} byte limit", kind="too large")
    return body

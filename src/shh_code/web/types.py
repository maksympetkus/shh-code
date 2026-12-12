"""Shared result and error types for web access."""
from __future__ import annotations

from dataclasses import dataclass, field

NETWORK_POLICY = "blocked by network policy"  # the kind of WebError for a proxy's or firewall's refusal


class WebError(Exception):
    """A web operation failed. The message is detail for the user's screen and the audit record only: it can
    carry text a remote party chose (an MCP server's error, a site's redirect target, Exa's reason), so the
    tool layer escapes and caps it there and never hands it to a model. The model gets `kind`, one of a
    fixed set of categories, plus the query or URL the user approved."""

    kind = "remote error"
    # True when a request had already gone out before this failure (a refusal on a redirect hop): the model is
    # then not told "refused before anything was sent"
    sent = False
    # set by localfetch when an https request failed before any answer came back: refused or reset, a TLS
    # handshake or certificate error, or a timeout while connecting. A short fixed reason of ours ("connection
    # refused", "TLS handshake failed", ...); the tool layer falls back from an upgraded http:// URL to plain
    # http only on such a failure (webtools._fetch_from_here), and only when `sent` is False
    https_failed = ""

    def __init__(self, message: str = "", *, kind: str | None = None, sent: bool = False) -> None:
        super().__init__(message)
        if kind is not None:
            self.kind = kind
        if sent:
            self.sent = True


class WebBlocked(WebError):
    """Refused by the guard (SSRF guard, scheme, disallowed address): before anything left the machine, unless
    `sent` says a redirect hop was refused after the first request went out."""

    kind = "blocked"


class RedirectElsewhere(WebError):
    """A local fetch was redirected to another host or port, or from https to plain http. Nothing was sent
    there: the user approved the first URL only, so the tool layer asks again with `target` shown before
    fetching it as a call of its own (with the plain-http warning when `http`). The target comes from the
    remote side, so it is never handed to a model unapproved."""

    kind = "redirect to another site"
    sent = True

    def __init__(self, message: str, target: str, source: str) -> None:
        super().__init__(message)
        self.target = target
        self.source = source

    @property
    def http(self) -> bool:
        return self.target[:7].lower() == "http://"


class NeedsProxyDNS(WebBlocked):
    """A fetch through a proxy to a name this machine cannot resolve: nothing was sent to that host. The tool
    layer may ask the user whether the proxy may resolve it (its answer cannot be checked against private
    addresses) and fetch again with the host in proxy_dns_hosts."""

    kind = "blocked: unresolvable host"

    def __init__(self, message: str, host: str, proxy: str, *, sent: bool = False) -> None:
        super().__init__(message, sent=sent)
        self.host = host
        self.proxy = proxy


UNREACHABLE = "unreachable"  # the kind of FirewallBlocked for a refused or reset connection (any firewall)

# FirewallBlocked.how: which firewall said no, as far as we can tell
SBX = "sbx"                # an sbx sandbox's policy: "Blocked by network policy: domain <host>" (default deny, local)
SBX_APPROVAL = "approval"  # an sbx sandbox waiting for the user's approval: "Approval required for <host>:<port>."
ORG = "org"                # a corporate or system policy (the sbx body says so): not the user's to change with sbx
PROXY = "proxy"            # a proxy refused the CONNECT (403) or answered with its own certificate; no body read
GENERIC = "generic"        # the connection was refused or reset: maybe a firewall, maybe the site


class FirewallBlocked(WebError):
    """A proxy or firewall stopped a local web request before anything of the page was read. `host` is the
    host we asked for (never a name taken from the proxy's answer), `how` one of SBX, SBX_APPROVAL, ORG,
    PROXY, GENERIC, and `origin`, `detail`, `rule` the sbx proxy's own lines when it sent them (for the
    user's screen only, shown escaped). `approval` is the review command an sbx approval answer named, when
    it is one of ours (localfetch.APPROVAL_COMMAND). The tool layer offers a retry after the user has allowed
    the host (webtools.blocked_choice); the model gets fixed text built from `host` and `how` only."""

    def __init__(self, message: str, host: str, how: str, *, origin: str = "", detail: str = "", rule: str = "",
                 approval: str = "", sent: bool = False) -> None:
        super().__init__(message, kind=UNREACHABLE if how == GENERIC else NETWORK_POLICY, sent=sent)
        self.host, self.how = host, how
        self.origin, self.detail, self.rule, self.approval = origin, detail, rule, approval


class NotConfigured(WebError):
    """The chosen backend has no provider configured (e.g. local search without SearXNG or Brave). Its
    messages are fixed text of ours, so the model may see them."""

    kind = "not configured"


class EnclaveUnverified(WebError):
    """The websearch enclave failed attestation; fail closed, nothing was sent."""

    kind = "enclave unverified"


@dataclass(frozen=True)
class SearchHit:
    title: str
    url: str
    snippet: str = ""


@dataclass(frozen=True)
class FetchedPage:
    url: str            # as requested
    final_url: str      # after redirects
    content_type: str
    text: str           # plain text (HTML already converted)
    links: tuple[str, ...] = ()
    truncated: bool = False
    # redirects followed to another host without a new question (only a www. added or dropped, https kept)
    www_hops: tuple[str, ...] = ()


@dataclass(frozen=True)
class EnclaveSummary:
    """What was verified about the websearch enclave, for /audit and the session log."""
    host: str
    repo: str
    tag: str
    platform: str            # "SEV-SNP" or "TDX"
    platform_detail: str
    measurement: str         # hex of the matched measurement (short form is fine for display)
    tls_fingerprint: str     # SPKI sha256 hex
    ehbp: bool               # True if requests go HPKE-encrypted to an attested key
    gpus: int = 0
    notes: tuple[str, ...] = field(default_factory=tuple)
    # set when the enclave runs a release other than the newest listed one (older or withdrawn), else ""
    release_grace: str = ""
    # set when that release is a withdrawn one the user chose to continue with (the line is yellow then)
    release_withdrawn: str = ""

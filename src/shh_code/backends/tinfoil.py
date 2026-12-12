"""Tinfoil backend: straight to the model's own enclave, strict verification always on.

Tinfoil's router (inference.tinfoil.sh) is never used for inference. Its public
/.well-known/tinfoil-proxy list only suggests which enclave hosts serve a model; each host is then
attested on its own (attestation/tinfoil.py) with a fresh nonce before it gets anything:

  - the CPU evidence (AMD SEV-SNP or Intel TDX) is genuine, not in debug mode, meets Tinfoil's
    signed platform policy and carries REPORT_DATA = SHA256(alg | our nonce | H(keys) | H(GPU evidence));
  - the measured code is the latest release of the model's own GitHub repo, signed by that repo's
    release workflow through Sigstore;
  - NVIDIA's NRAS vouches for every GPU whose evidence is bound into REPORT_DATA.

Per request, the TLS connection must present the attested key (checked before any byte is sent,
on the connection that carries the request), the body is sealed with EHBP to the attested HPKE
key, and every byte of the response must open under keys derived from our own request context.
A response without EHBP framing, a frame that fails to open, or a stream that ends before
`data: [DONE]` and a finish_reason is a verification failure: the reply is discarded and the
session dropped, so the next request attests again from scratch.
"""
from __future__ import annotations

import contextlib
import functools
import json
import logging
import os
import re
import ssl
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, wait as wait_futures
from dataclasses import dataclass

import httpx

from .. import ehbp, jsondepth, neterr, tlspin
from ..attestation import collateral, ghcache, netretry, provenance, releasefloor, tinfoil as tfa
from . import sampling
from .base import (
    ATTEST,
    AUTH,
    MAX_ATTEMPTS,
    QUOTA,
    RATE_LIMIT,
    REATTEST,
    RETRY_AFTER_CAP,
    RETRY_DELAYS,
    SEND,
    VERIFY,
    WAIT,
    AttestationReport,
    Backend,
    BackendError,
    Check,
    ChecksUnavailable,
    ConnectionDropped,
    EnclaveUnreachable,
    ModelInfo,
    ProviderRefusal,
    Renewal,
    ResponseVerification,
    StreamEvent,
    TransportError,
    VerificationError,
    attest_step_label,
    classify_refusal,
    jittered,
    retry_after_seconds,
)

# Chat models only, each tied to the GitHub repo whose signed releases its enclave must run. `gpus` is what the
# model's enclaves were last seen on, a display hint only: every release line is held to GPU consistency (the
# evidence, the signed vm_shape and the measured config agree on one count of at least 1), not to a fixed count.
# Release lines are not listed either: any stable, well-formed line passes on the same checks, and a line this
# install has not accepted before (no built-in or local floor) is asked about once (attestation/tinfoil.py NewLine).
MODELS: dict[str, tfa.ModelSpec] = {
    "glm-5-3": tfa.ModelSpec("glm-5-3", "tinfoilsh/confidential-glm5-3-nvfp4", gpus=4),
    # live on 2026-11-19: +b200 (32 CPUs, 4 GPUs), +b300 and +b300-throughput (56 CPUs, 4 GPUs)
    "deepseek-v4-1-flash": tfa.ModelSpec("deepseek-v4-1-flash", "tinfoilsh/confidential-deepseek-v4-1-flash", gpus=4),
    "gemma4-31b": tfa.ModelSpec("gemma4-31b", "tinfoilsh/confidential-gemma4-31b", gpus=1),
}
DEFAULT_MODEL = "glm-5-3"  # cli.py may override it from user settings
# What each model's enclave was last seen running (live attestations, 2026-10-06/07; glm-5-3 2026-10-13). Shown
# by list_models() before this run has attested the model; once it has, the attested values replace these.
PLATFORM_HINTS = {
    "glm-5-3": "SEV-SNP, 4 NVIDIA Blackwell GPUs (last seen)",
    "deepseek-v4-1-flash": "TDX, 4 NVIDIA Blackwell GPUs (last seen)",
    "gemma4-31b": "SEV-SNP or TDX, 1 NVIDIA Hopper GPU (last seen)",
}
# max_model_len both enclaves reported over the attested channel (2026-10-07). Only the upper bound for
# max_tokens until this run reads the real value; list_models() leaves context_length empty until then, so
# the usage display marks its own table figure as assumed
CONTEXT_HINTS = {"glm-5-3": 1_048_576, "deepseek-v4-1-flash": 1_048_576, "gemma4-31b": 262_144}
# Enclave hosts listed by the router and answering /health on 2026-12-05. Used only when no router gives a list
# and none was fetched earlier in this run (host_list): the router's list is the current one, and hosts retired
# since would only add waits and fill the error with names that no longer exist.
KNOWN_HOSTS = {
    "glm-5-3": ["glm-5-3-inf19-0.tinfoil.containers.tinfoil.dev", "glm-5-3-inf22-0.tinfoil.containers.tinfoil.dev"],
    "deepseek-v4-1-flash": [f"deepseek-v4-1-flash-inf{n}.tinfoil.containers.tinfoil.dev"
                            for n in ("16-0", "19-throughput-0", "22-0")],
    "gemma4-31b": ["gemma4-31b-inf6-3.tinfoil.containers.tinfoil.dev"]
    + [f"gemma4-31b-inf8-{i}.tinfoil.containers.tinfoil.dev" for i in range(4)],
}
ROUTERS = ["router-0.tinfoil.sh", "inference.tinfoil.sh"]  # read for the host list only, never for inference
# The router answers in well under a second; a router that hangs should not hold up the hosts for long
ROUTER_TIMEOUT = httpx.Timeout(10.0, connect=5.0)
# where a host list came from (host_list), for the message when no host on it can be reached
FROM_ROUTER, FROM_EARLIER, FROM_BUILT_IN = "router", "earlier", "built-in"
HOST_RE = re.compile(r"^[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)*"
                     r"\.tinfoil\.containers\.tinfoil\.dev$")
CHAT_PATH = "/v1/chat/completions"
# Ask for several tool calls per reply ("parallel_tool_calls": true, inside the sealed body). Set to False to
# stop sending it; an enclave that rejects the field with HTTP 400 gets one retry without it, and the
# backend leaves it out for the rest of the session.
PARALLEL_TOOL_CALLS = True
# A chat request that fails for a reason worth another try is sent again after the waits in RETRY_DELAYS (base.py,
# each one jittered), so it is sent at most len(RETRY_DELAYS) + 1 times: a 429, a front end answering 502/503/504
# without EHBP sealing, an EHBP-authenticated 5xx, a timeout or a broken connection before the reply's headers,
# and a reply that broke off before anything of it was handed out. A Retry-After header asking for longer
# lengthens the wait (capped at RETRY_AFTER_CAP, 60 s; retry_delay). 402 and 401 are never retried; neither is
# any verification failure. A sub-agent reply that broke off half way is sent again by the agent, out of the
# same budget (Backend.share_attempts): MAX_ATTEMPTS sends per reply, continuations included.
# what a front end's busy answer means, in the words the user sees ("answered HTTP 503 (busy); retrying")
BUSY_WORDS = {502: "bad gateway", 503: "busy", 504: "gateway timeout"}
# The pinned client's timeouts for chat requests. A read timeout is the longest gap between two pieces of the
# reply (or before its headers, which come after prefill); a gap that long is a hung request, sent again.
CHAT_TIMEOUT = httpx.Timeout(120.0, connect=15.0)
MODELS_PATH = "/v1/models"  # vLLM's model list, with max_model_len; read over the pinned TLS only
# Only these let attest() move on to the next host; any other answer from a host is final. A timeout of any
# kind counts as unreachable: behind an HTTP proxy a host that never answers shows up as a read timeout (the
# proxy's CONNECT reply is read under the read timeout), and the next host still has to pass every check.
# (a ReadError or broken reply means the host answered and then broke off: that is final)
UNREACHABLE_ERRORS = (httpx.ConnectError, httpx.TimeoutException, httpx.ProxyError)
UNREACHABLE_STATUSES = {502, 503, 504}
OUTAGE_HINT = "This may be a brief outage on Tinfoil's side or a problem with the network."
NETWORK_HINT = ("Check the network connection; a proxy or firewall has to let *.tinfoil.containers.tinfoil.dev "
                "through (docs/network.md lists every host shh-code talks to)")
# Attestation fetch: a host that cannot be connected to in this time counts as unreachable; one that connected
# gets the full read timeout, since the enclave gathers fresh CPU and GPU evidence for our nonce. A refused
# connection or a busy answer is tried again briefly (netretry), but a host that hung (a timeout, or a failure
# that took HUNG_AFTER seconds or more to come back) is left after the first try.
ATTEST_TIMEOUT = httpx.Timeout(60.0, connect=8.0)
HUNG_AFTER = 5.0
# Preferring the latest release (_prefer_latest): when the first host to pass runs an older listed release of
# the model's code, at most PREFER_TRIES more hosts are attested, each attestation fetch with PREFER_TIMEOUT (a
# host that gathers evidence slowly is not worth a long wait when one has passed already). No candidate starts
# after PREFER_BUDGET seconds, and one still being checked then stops at its next verification step; a step
# already under way runs to the end or to its own network timeouts.
PREFER_TRIES = 2
PREFER_BUDGET = 20.0
PREFER_TIMEOUT = httpx.Timeout(20.0, connect=5.0)
# Hosts that timed out or could not be reached are remembered for this long (HostCooldown), so that a
# re-attest, /model or a sub-agent on another model does not wait on them again first.
COOLDOWN_SECONDS = 600.0
# A model served from many hosts (gemma4-31b lists 35, most of them unreachable from outside Tinfoil's
# network) would take minutes to walk one by one. With more candidates than PROBE_ABOVE, every host is first
# knocked on at once with a short timeout, and only those that answer are attested, in the original order.
# The knock is a plain GET of PROBE_PATH that carries nothing (no key, no nonce); whatever it answers is
# ignored apart from the fact that an answer came. A knock that times out (no connection, or no answer at
# all: a hung host, or a proxy still waiting on one) leaves the host out like a refused connection.
PROBE_ABOVE = 3
PROBE_PATH = "/health"
PROBE_TIMEOUT = httpx.Timeout(6.0, connect=3.0)
# When no host answers the knock at all, every host is knocked on once more, with this longer wait, before the
# attestation gives up: a brief outage or a slow network gets a second chance, and a host that accepted the
# connection but was slow to answer /health is still found. One such round only, so it ends in bounded time.
PATIENT_PROBE_TIMEOUT = httpx.Timeout(20.0, connect=10.0)
PATIENT_NOTE = "no enclave answered quickly; trying again with a longer wait…"
# Knocks run at once, as many in parallel as there are hosts up to PROBE_WORKERS. A round waits at most the
# timeout's connect plus read seconds (knock_deadline): a host whose knock is still going then (a proxy can
# spend a connect and a read timeout on the CONNECT before the knock's own) counts as no answer in time
PROBE_WORKERS = 64
SKIPPED_SHOWN = 3  # unreachable hosts named in the attestation details; the rest are counted
# A host whose checks could not be made because a third-party service they need (AMD's KDS, Intel's PCS,
# NVIDIA's NRAS, GitHub) did not answer, or answered that it is down, is never used: attest() moves on to the
# next host, which has to pass every check in full. Those services are shared by every host, so after this
# many such hosts in one attestation it stops and says which service is down (ChecksUnavailable)
UNCHECKED_TRIES = 3
STRICT_TEXT = "strict: response AEAD-bound to attested key ✓"

GRACE_LIMIT = ("This enclave runs an older release that the provider still lists. The provider publishes no "
               "security advisories, so an old release with a known problem is trusted until it is withdrawn.")
WITHDRAWN_LIMIT = ("Withdrawn release: the provider has pulled a release this enclave runs, and you chose to continue. "
                   "Everything else was verified, but the software is something its own maker has withdrawn.")

STALE_LIMIT = ("Expired revocation data: a revocation list or TCB data this check relies on has expired and its issuer "
               "wasn't answering, and you chose to use the old copy for this session. A chip, machine or signing "
               "key revoked after it expired wouldn't be caught.")


class WithdrawnPolicy:
    """Whether to continue with a withdrawn release (attestation/tinfoil.py Withdrawn), shared by a backend and
    its clones, so one run asks once per component and release whichever session (the main agent, a sub-agent,
    /model, the outbound scrub) meets it first. `asker` is given the warning and returns the user's answer; the
    CLI points it at Permissions.ask (yes/no only: no "always", and --yes does not answer it), which refuses
    without a terminal. With no asker every withdrawn release is refused. `before_ask` runs first (the startup
    logo stops its animation there). Inside silent() nothing is asked or remembered: the release is refused.

    It asks the new-release-line question (decide_line) and the expired-collateral question (decide_stale) the
    same way. Questions are put on the terminal from the main thread only: a sub-agent's thread binds a route to
    it (bind_thread_hop, subagent._work), and any other thread gets a no without a question."""

    def __init__(self) -> None:
        self.asker: Callable[[str], bool] | None = None
        # the new-release-line question (attestation/tinfoil.py NewLine): asked with its text, returns the answer.
        # The CLI points it at Permissions.ask like `asker`; None refuses every new line
        self.line_asker: Callable[[str], bool] | None = None
        self.line_answers: dict[tuple[str, str], bool] = {}
        # the expired-collateral question (attestation/collateral.py Stale): asked with its text and question,
        # returns the answer. The CLI points it at Permissions.ask like `asker`; None refuses every expired piece.
        # A yes or a no holds for that piece for the rest of the run
        self.stale_asker: Callable[[str, str], bool] | None = None
        self.stale_answers: dict[str, bool] = {}
        self.before_ask: Callable[[], None] | None = None
        self.answers: dict[tuple[str, str], bool] = {}
        self._lock = threading.RLock()
        self._local = threading.local()

    def bind_thread_hop(self, hop: Callable[[Callable[[], bool]], bool | None] | None) -> None:
        """Put this thread's questions to the user through `hop`, which runs the question on the main thread and
        returns its answer (None: the question could not be asked, which is a no). None undoes it."""
        self._local.hop = hop

    def _put(self, question: Callable[[], bool]) -> bool | None:
        """Ask on this thread if it is the main one, or through its hop if it has one. None when it could not be
        asked (another thread with no hop, or the hop gave up): a no the caller does not remember."""
        hop = getattr(self._local, "hop", None)
        if hop is not None:
            got = hop(question)
            return None if got is None else bool(got)
        if threading.current_thread() is not threading.main_thread():
            return None  # nowhere to show a question from here: never a terminal read off the main thread
        if self.before_ask is not None:
            with contextlib.suppress(Exception):
                self.before_ask()
        return bool(question())

    @contextlib.contextmanager
    def silent(self):
        before = getattr(self._local, "silent", False)
        self._local.silent = True
        try:
            yield
        finally:
            self._local.silent = before

    def decide(self, w: tfa.Withdrawn) -> bool:
        key = (w.component, w.tag)
        with self._lock:
            if key in self.answers:
                return self.answers[key]
            asker = self.asker
            if getattr(self._local, "silent", False) or asker is None:
                return False
            ok = self._put(lambda: asker(w.text))
            if ok is None:
                return False
            self.answers[key] = ok
            return ok

    @property
    def is_silent(self) -> bool:
        return bool(getattr(self._local, "silent", False))

    def decide_line(self, nl: tfa.NewLine) -> bool:
        """The answer to the new-release-line question for nl's repo and line: asked once per run (a no holds for
        the run; a yes is remembered for good through the line's floor, recorded once the attestation passes).
        Silent, or with no one to ask, it is refused without being remembered."""
        key = (nl.repo, nl.line)
        with self._lock:
            if key in self.line_answers:
                return self.line_answers[key]
            asker = self.line_asker
            if self.is_silent or asker is None:
                return False
            ok = self._put(lambda: asker(nl.text))
            if ok is None:
                return False
            self.line_answers[key] = ok
            return ok

    def stale_answer(self, st: collateral.Stale) -> bool:
        """An answer already given in this run for st's piece, never a new question (False when none)."""
        with self._lock:
            return self.stale_answers.get(st.key, False)

    def decide_stale(self, st: collateral.Stale) -> bool:
        """May the expired piece st.key be used for the rest of this run while its issuer is not answering? Asked
        once per piece per run; a yes or a no holds for the run. Silent, or with no one to ask, it is a no that
        is not remembered."""
        with self._lock:
            if st.key in self.stale_answers:
                return self.stale_answers[st.key]
            asker = self.stale_asker
            if self.is_silent or asker is None:
                return False
            ok = self._put(lambda: asker(st.text, st.question))
            if ok is None:
                return False
            self.stale_answers[st.key] = ok
            return ok


# What the attestation does not cover, in plain words: /attest lists these, the startup banner shows LIMITS_LINE.
# The technical versions are in SECURITY.md ("What the attestation does not cover").
PROXY_LIMIT = ("GitHub could not be reached, so for this session Tinfoil's own word decides which release is the "
               "latest.")

LIMITS = [
    "shh-code can tell that a reply came from the attested enclave, but it cannot prove that to anyone else.",
    "Each reply's text is sealed end to end. Its status code and headers are protected by the pinned connection, "
    "but are not tied to the text itself.",
    "A streamed reply is shown as it arrives and only confirmed complete at the end. One that is cut short is "
    "marked unverified, and its tool calls never run.",
    "The check proves which release the enclave runs, not what that code or the model does with your data inside.",
    "Trust still rests on AMD, Intel and NVIDIA, on Sigstore and GitHub, and on Tinfoil's published code being what "
    "it claims.",
    "Each GPU is checked on its own, including that it runs in a confidential-computing mode that encrypts "
    "GPU-to-GPU traffic; how the GPUs are wired together (NVLink, NVSwitch) is not checked.",
    "Tinfoil still chooses which attested enclave you reach, and can refuse service.",
    "The check is a snapshot. Later requests reuse its keys for up to 30 minutes (or none, with re-attestation on), "
    "then the enclave is checked again.",
]
LIMITS_LINE = ("Not covered: what the code does inside, GPU-to-GPU links, proof to others, which enclave you get; "
               "see /attest")


@dataclass
class _Session:
    model: str
    verified: tfa.Verified
    client: httpx.Client
    pin: tlspin.PinnedBackend
    attested_at: float
    context_length: int | None = None  # max_model_len read from the enclave's /v1/models, once known
    # requests under way on this session (TinfoilBackend._acquire/_release). A session replaced by a newer
    # attestation (its time was up) is `retired`: no new request goes out on it, and its client is closed
    # when the last of these ends, so a re-attestation never cuts off a sibling sub-agent's reply.
    inflight: int = 0
    retired: bool = False
    # pooled connections replaced without a retry (_send_fresh), never more than the connections this session's
    # client has opened: at most one quiet resend per pooled connection. Guarded by TinfoilBackend._count_lock
    quiet_resends: int = 0


def _close_client(s: _Session) -> None:
    try:
        s.client.close()
    except Exception:  # noqa: BLE001
        pass


def _jitter(delay: float) -> float:
    """base.jittered, looked up here so tests can replace it."""
    return jittered(delay)


def retry_delay(retry_after: float | None, attempt: int) -> float:
    """The wait before send number attempt + 2: our own jittered backoff, or the server's Retry-After when it
    asks for longer, never more than RETRY_AFTER_CAP. A Retry-After of 0 or a date already past never takes
    the backoff away."""
    return min(max(retry_after or 0.0, _jitter(RETRY_DELAYS[min(attempt, len(RETRY_DELAYS) - 1)])),
               RETRY_AFTER_CAP)


log = logging.getLogger(__name__)

# Why the next request attests the enclave again (TinfoilBackend._chat_stream), said once in a dim note:
# "re-attesting glm-5-3 after the connection dropped mid-reply"
AFTER_FAILURE = "after a failure"
AFTER_DROP = "after the connection dropped mid-reply"
AFTER_RECONNECT = "after the connection to it could not be reopened"
AFTER_TTL = "because its attestation is 30 minutes old"
# A pooled keep-alive connection that a proxy, NAT or the server closed while it sat idle fails as soon as it is
# used: the write fails (WriteError), or the read finds EOF ("Server disconnected without sending a response",
# RemoteProtocolError) or a reset (ReadError) at once. Only a failure that cannot have followed delivery of the
# request is resent quietly (_stale_failure): a WriteError, where the request was not written out in full (it
# is HPKE-sealed with a declared length, so a part of it is never processed), or a read failure within
# STALE_WINDOW seconds of the send. A read failure later than that may be the connection breaking off while
# the enclave works through a long prompt it already has, so it goes through the counted, announced retry.
STALE_READ_ERRORS = (httpx.RemoteProtocolError, httpx.ReadError)
STALE_WINDOW = 1.0
# TLS alerts and errors that mean a record failed its integrity check: something altered the bytes in transit.
# Never a stale connection; a VerificationError, a hard stop like a failed pin
TLS_INTEGRITY_REASONS = frozenset({
    "DECRYPTION_FAILED_OR_BAD_RECORD_MAC", "DECRYPTION_FAILED", "BAD_RECORD_MAC", "SSLV3_ALERT_BAD_RECORD_MAC",
    "TLSV1_ALERT_DECRYPTION_FAILED", "TLSV1_ALERT_DECRYPT_ERROR"})


def _monotonic() -> float:
    """time.monotonic(), looked up here so tests can move it."""
    return time.monotonic()


def _ssl_cause(e: BaseException) -> ssl.SSLError | None:
    """The first ssl.SSLError in the exception's cause chain (httpcore wraps it in ReadError/WriteError)."""
    seen: set[int] = set()
    cur: BaseException | None = e
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, ssl.SSLError):
            return cur
        cur = cur.__cause__ or cur.__context__
    return None


def tls_integrity_failure(e: BaseException) -> bool:
    """True if a TLS record failed its integrity check somewhere in the cause chain (a bad record MAC)."""
    err = _ssl_cause(e)
    if err is None:
        return False
    reason = (getattr(err, "reason", None) or "").upper()
    text = str(err).lower()
    return reason in TLS_INTEGRITY_REASONS or "bad record mac" in text or "decryption failed" in text


def _stale_failure(e: httpx.HTTPError, opened_before: int | None, opened_now: int | None, sent_at: float) -> bool:
    """Whether a request that failed before any byte of a reply can only have failed on a pooled connection that
    was already dead, so the enclave cannot have it: no connection was opened for it (a failure on a new one,
    including in a proxy's CONNECT, is the network, not an idle timeout), no TLS error other than the peer's
    close is behind it, and it is a WriteError or a read failure within STALE_WINDOW seconds of the send."""
    if opened_before is None or opened_now != opened_before:
        return False
    err = _ssl_cause(e)
    if err is not None and not isinstance(err, (ssl.SSLEOFError, ssl.SSLZeroReturnError)):
        return False
    if isinstance(e, httpx.WriteError):
        return True
    return isinstance(e, STALE_READ_ERRORS) and _monotonic() - sent_at <= STALE_WINDOW


class _StaleConnection(TransportError):
    """A reused keep-alive connection was found dead before the request can have reached the enclave
    (_stale_failure): _send_fresh sends the request again at once on a new connection to the same attested host
    (TLS pin checked in its handshake), with no re-attestation, no note and no retry counted. Never seen outside
    the backend."""


def retry_reason(e: BackendError) -> str:
    """Why a request is being sent again, in plain words: "rate limited", "the enclave's front end answered HTTP
    503 (busy)", "the connection to the enclave dropped mid-reply", "couldn't reach <host>: ..."."""
    if isinstance(e, ProviderRefusal):
        return "rate limited"
    return str(e).split("; gave up after", 1)[0]


def _gpus(n: int, *, nvidia: bool = True) -> str:
    """'1 NVIDIA GPU', '8 NVIDIA GPUs' (or without the vendor)."""
    return f"{n} {'NVIDIA ' if nvidia else ''}GPU{'' if n == 1 else 's'}"


def _excerpt(text: str, secret: str, limit: int = 200) -> str:
    """A short, single-line piece of a server reply for an error message, with the API key and every other
    loaded secret (the cache secret and salt, keys from the environment) taken out."""
    from ..keyfile import loaded_secrets

    t = text
    for s in sorted({secret, *loaded_secrets()} - {""}, key=len, reverse=True):
        t = t.replace(s, "<redacted>")
    t = " ".join(t.split())
    return t[:limit] + ("…" if len(t) > limit else "")


class _CandidateUnchecked(Exception):
    """A host looked at only for a newer release could not be checked: it or a service its checks need did not
    answer in time or broke off, or the search ran out of time. Not a verification failure."""


def unreachable_reason(e: BaseException) -> str:
    """Why a host could not be reached, in plain words (neterr.reason): "connection refused", "connection
    timed out", "no answer in time", "blocked by the network or a proxy"."""
    return neterr.reason(e)


def layout_lines(new_layout: dict[str, str]) -> list[str]:
    """The banner's lines about hosts skipped for an attestation layout this version can't verify: a count
    ("skipped 2 hosts on a new attestation layout"), shown by default, and the hosts, with --verbose and /attest."""
    if not new_layout:
        return []
    n = len(new_layout)
    return [f"{SKIPPED_PREFIX}{n} host{'' if n == 1 else 's'} on an attestation layout not supported yet",
            f"{SKIPPED_DETAIL_PREFIX}" + "; ".join(f"{h} ({why})" for h, why in new_layout.items())]


def layout_failure(model: str, new_layout: dict[str, str]) -> str:
    """Why `model` has no usable host when every host that answered is on the new layout: nothing was sent, the
    user did nothing wrong, and support is planned but not released."""
    n = len(new_layout)
    return (f"every {model} enclave now uses {tfa.LAYOUT_UNSUPPORTED} ({n} skipped); nothing was sent. Tinfoil has "
            "moved them to an attestation format this version of shh-code does not know, so there is nothing to fix on "
            "your side but updating shh-code once a version that verifies it is out")


def skipped_lines(unreachable: dict[str, str]) -> list[str]:
    """The banner's lines about skipped hosts: a count ("skipped 3 unreachable hosts"), shown by default, and
    the details, shown with --verbose and by /attest: "couldn't reach A, B: connection timed out; couldn't
    reach C: blocked by the network or a proxy", the first SKIPPED_SHOWN hosts named, the rest counted."""
    if not unreachable:
        return []
    items = list(unreachable.items())
    groups: dict[str, list[str]] = {}
    for h, why in items[:SKIPPED_SHOWN]:
        groups.setdefault(why, []).append(h)
    details = "; ".join(f"couldn't reach {', '.join(hosts)}: {why}" for why, hosts in groups.items())
    if len(items) > SKIPPED_SHOWN:  # many-host models: name a few, count the rest
        reasons = "; ".join(sorted({why for _, why in items[SKIPPED_SHOWN:]}))
        details += f"; and {len(items) - SKIPPED_SHOWN} more ({reasons})"
    n = len(items)
    return [f"{SKIPPED_PREFIX}{n} unreachable host{'' if n == 1 else 's'}", f"{SKIPPED_DETAIL_PREFIX}{details}"]


TIMEOUT_REASONS = ("connection timed out", "no answer in time")


def unreachable_error(model: str, unreachable: dict[str, str], source: str | None, *,
                      patient: bool = False) -> EnclaveUnreachable:
    """The error when no enclave host for `model` could be reached: how many hosts were tried and where the
    list came from, each host grouped under its reason, the outage hint when every host timed out, and where
    to read about the network."""
    n = len(unreachable)
    hosts = f"{n} host{'' if n == 1 else 's'}"
    if n == 0:
        what = "no enclave hosts known"
    elif source == FROM_ROUTER:
        what = f"none of the {hosts} Tinfoil's router lists answered"
    elif source == FROM_EARLIER:
        what = f"Tinfoil's router did not answer, and none of the {hosts} it listed earlier in this session did"
    elif source == FROM_BUILT_IN:
        what = f"Tinfoil's router did not answer, and none of the {hosts} built into shh-code did"
    else:
        what = f"none of the {hosts} tried answered"
    if n and patient:
        what += ", even with a longer wait"
    groups: dict[str, list[str]] = {}
    for h, why in unreachable.items():
        groups.setdefault(why, []).append(h)
    detail = "; ".join(f"{', '.join(hs)}: {why}" for why, hs in groups.items())
    timed_out = n > 0 and all(why.startswith(TIMEOUT_REASONS) for why in unreachable.values())
    text = f"no enclave for {model} could be reached: {what}" + (f" ({detail})" if detail else "") + "."
    if timed_out:
        text += f" {OUTAGE_HINT}"
    return EnclaveUnreachable(f"{text} {NETWORK_HINT}", timed_out=timed_out)


def service_down_words(service: str | None, detail: str | None) -> str:
    """"AMD's certificate service (kdsintf.amd.com) is not answering (HTTP 500)", from the service and detail
    of a check that could not be made (tfa.AttestationFailed.service, .detail); our own words only."""
    who = service or "a service its attestation checks need"
    return f"{who} is not answering" + (f" ({detail})" if detail else "")


def checks_unavailable_error(model: str, unchecked: dict[str, tuple[str | None, str | None]]) -> ChecksUnavailable:
    """The error when no host for `model` could be checked because services its checks need did not answer:
    each such service named once, with what it did. Nothing was sent to any host."""
    seen: dict[tuple[str | None, str | None], None] = dict.fromkeys(unchecked.values())
    if len(seen) == 1:
        why = service_down_words(*next(iter(seen)))
    else:
        why = "services its attestation checks need are not answering (" + "; ".join(
            f"{service or 'a service'}: {detail or 'no answer'}" for service, detail in seen) + ")"
    return ChecksUnavailable(f"couldn't verify {model}: {why}, so nothing was sent")


SKIPPED_PREFIX = "skipped "  # the count line; cli.py shows it as a notice in the default banner
SKIPPED_DETAIL_PREFIX = "skipped hosts: "  # the details line; --verbose and /attest only


class HostCooldown:
    """Enclave hosts that timed out or could not be reached in this run, each remembered for `seconds` after
    its last failure. attest() tries them only after every other host (probing and attesting them in a second
    pass), so a re-attest or another model's first attestation does not wait on a hung host again, while a run
    whose network came back can still reach them. A host is forgotten as soon as it passes attestation. Being
    remembered never shortens what a host has to pass: whichever host is chosen is attested in full.

    One instance is shared by a backend and its clones (one per model), from several threads."""

    def __init__(self, seconds: float = COOLDOWN_SECONDS, clock: Callable[[], float] = time.monotonic) -> None:
        self.seconds = seconds
        self.clock = clock
        self._lock = threading.Lock()
        self._hosts: dict[str, tuple[float, str]] = {}
        self._refused: dict[str, float] = {}
        # hosts found on a collateral layout this version can't verify (tfa.UnsupportedLayout): not fetched
        # again for the rest of the run, since a host does not move back to the old layout
        self._layout: dict[str, str] = {}  # host -> the short reason it was skipped
        # the last host list a router gave for each model in this run, used while no router answers
        self._listed: dict[str, list[str]] = {}
        # models whose next attestation forgets which of their hosts failed (start_over)
        self._start_over: set[str] = set()

    def note(self, host: str, why: str) -> None:
        with self._lock:
            self._hosts[host] = (self.clock(), why)

    def clear(self, host: str) -> None:
        with self._lock:
            self._hosts.pop(host, None)
            self._refused.pop(host, None)

    def reason(self, host: str) -> str | None:
        """Why `host` failed, while it is still cooling down; None for a host to try normally."""
        with self._lock:
            entry = self._hosts.get(host)
            if entry is None:
                return None
            if self.clock() - entry[0] >= self.seconds:
                del self._hosts[host]
                return None
            return entry[1]

    def split(self, hosts: list[str]) -> tuple[list[str], list[str]]:
        """(hosts to try first, hosts cooling down), each in the original order. Within the first group, hosts
        refused for their release line earlier in this run (note_refused) come after the others."""
        cooling = [h for h in hosts if self.reason(h) is not None]
        fresh = [h for h in hosts if h not in cooling]
        with self._lock:
            now = self.clock()
            refused = {h for h, at in self._refused.items() if now - at < self.seconds}
        return [h for h in fresh if h not in refused] + [h for h in fresh if h in refused], cooling

    def note_listed(self, model: str, hosts: list[str]) -> None:
        with self._lock:
            self._listed[model] = list(hosts)

    def listed(self, model: str) -> list[str]:
        """The hosts a router listed for `model` earlier in this run, or [] if none did."""
        with self._lock:
            return list(self._listed.get(model, []))

    def start_over(self, model: str) -> None:
        """The next attestation of `model` tries every host as if none had failed (take_start_over)."""
        with self._lock:
            self._start_over.add(model)

    def take_start_over(self, model: str, hosts: list[str]) -> bool:
        """If start_over(model) was called, forget the failures and refusals of `hosts` and return True (once).
        Hosts on a layout this version can't verify stay skipped: that is a fact about the host, not a timeout."""
        with self._lock:
            if model not in self._start_over:
                return False
            self._start_over.discard(model)
            for h in hosts:
                self._hosts.pop(h, None)
                self._refused.pop(h, None)
            return True

    def note_layout(self, host: str, reason: str = tfa.LAYOUT_SKIP_REASON) -> None:
        """`host` served an attestation in a layout this version can't verify: skipped, without fetching it
        again, for the rest of the run (and by every clone)."""
        with self._lock:
            self._layout[host] = reason

    def layout(self, host: str) -> str | None:
        """The short reason `host` was skipped for a layout or key this version can't use, or None."""
        with self._lock:
            return self._layout.get(host)

    def note_refused(self, host: str) -> None:
        """`host` runs a release line (or GPU count) not pinned for its model: tried after the other answering
        hosts for a while, so a re-attest does not walk it first every time. It is still tried, in full."""
        with self._lock:
            self._refused[host] = self.clock()


def _usable(hosts: list) -> list[str]:
    """The *.tinfoil.containers.tinfoil.dev names in `hosts`, lower-cased, each once, in order."""
    out: list[str] = []
    for h in hosts:
        if isinstance(h, str):
            h = h.lower()
            if HOST_RE.match(h) and h not in out:
                out.append(h)
    return out


def router_hosts(http: httpx.Client, model: str) -> list[str] | None:
    """The router's current list of enclave hosts for `model` (only *.tinfoil.containers.tinfoil.dev names), or
    None when no router gives a usable one. A hint only: each host still has to pass attestation. A router that
    cannot be reached or gives no usable list is passed over, but one whose TLS certificate does not verify stops
    everything (VerificationError), as a certificate failure on any host does: something may be intercepting
    the connection."""
    spec = MODELS[model]
    for router in ROUTERS:
        try:
            r = http.get(f"https://{router}/.well-known/tinfoil-proxy", timeout=ROUTER_TIMEOUT)
            entry = (jsondepth.loads(r.content).get("models") or {}).get(model) if r.status_code == 200 else None
        except httpx.HTTPError as e:
            if netretry.certificate_failure(e):
                raise VerificationError(f"{router}: its TLS certificate did not verify (something may be "
                                        "intercepting the connection)") from None
            continue
        except (ValueError, RecursionError, AttributeError):  # not JSON, nested too deeply, or not an object
            continue
        if isinstance(entry, dict) and entry.get("repo") == spec.repo and isinstance(entry.get("enclaves"), dict):
            hosts = _usable(list(entry["enclaves"]))
            if hosts:
                return hosts
    return None


def host_list(http: httpx.Client, model: str, earlier: list[str] | None = None) -> tuple[list[str], str]:
    """(the enclave hosts that may serve `model`, where the list came from): the router's current list; else
    `earlier`, the list a router gave earlier in this run; else KNOWN_HOSTS. The built-in hosts are a last
    resort only, never added to a list the router gave, since the router knows which hosts are current."""
    hosts = router_hosts(http, model)
    if hosts is not None:
        return hosts, FROM_ROUTER
    if earlier:
        return _usable(earlier), FROM_EARLIER
    return _usable(KNOWN_HOSTS.get(model, [])), FROM_BUILT_IN


def candidate_hosts(http: httpx.Client, model: str) -> list[str]:
    """The router's current list for `model`, or the built-in hosts when no router gives one (host_list)."""
    return host_list(http, model)[0]


def knock_deadline(timeout: httpx.Timeout) -> float:
    """The longest a knock round with `timeout` waits for its answers: connect plus read seconds."""
    return float(timeout.connect or 0.0) + float(timeout.read or 0.0)


def knock(http: httpx.Client, hosts: list[str], timeout: httpx.Timeout = PROBE_TIMEOUT) -> list[str | None]:
    """Knock on every host at once (a plain GET of PROBE_PATH that carries nothing): for each, None if it
    answered at all, else why it could not be reached. Waits at most knock_deadline(timeout); a knock still
    going then counts as no answer in time (its thread ends on its own timeouts, and its answer is ignored)."""
    def one(host: str) -> str | None:
        try:
            http.get(f"https://{host}{PROBE_PATH}", timeout=timeout).close()
        except UNREACHABLE_ERRORS as e:
            # a certificate that does not verify is kept in: the host was reached, and its attestation fetch
            # stops everything on it (_attest_host) rather than quietly moving on to another host
            return None if netretry.certificate_failure(e) else unreachable_reason(e)
        except httpx.HTTPError:
            pass
        return None

    if not hosts:
        return []
    pool = ThreadPoolExecutor(max_workers=min(PROBE_WORKERS, len(hosts)))
    try:
        futures = [pool.submit(one, h) for h in hosts]
        wait_futures(futures, timeout=knock_deadline(timeout))
        return [f.result() if f.done() and not f.cancelled() else "no answer in time" for f in futures]
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


class TinfoilBackend(Backend):
    name = "tinfoil"
    native_tools = True
    usage_provenance = "verified"  # the usage chunk is inside the EHBP-authenticated stream
    per_chunk_authenticated = True  # each SSE event is its own EHBP frame, AES-GCM-checked before it is yielded

    def __init__(
        self,
        api_key: str,
        *,
        reattest_every_request: bool = False,
        http: httpx.Client | None = None,
        services: Callable[[httpx.Client], tfa.Services] | None = None,
        client_factory: Callable[[str, str], tuple[httpx.Client, tlspin.PinnedBackend]] | None = None,
        clock: Callable[[], float] = time.time,
        nonce_source: Callable[[int], bytes] = os.urandom,
        stream: bool = True,
        cache_salt: str | None = None,
        incognito: bool = False,
        sealed: bool = False,
        host_cooldown: HostCooldown | None = None,
        withdrawn: WithdrawnPolicy | None = None,
        prefer_latest: bool = True,
    ) -> None:
        super().__init__(reattest_every_request=reattest_every_request)
        if not api_key:
            raise ValueError("an API key is required")
        self._key = api_key
        self._own_http = http is None
        self._http = http or httpx.Client(timeout=httpx.Timeout(120.0, connect=15.0), follow_redirects=False)
        self._clock = clock
        self._nonce = nonce_source
        # EHBP authenticates streamed replies frame by frame (one SSE event per frame), so streaming is
        # the default; stream=False asks for one JSON body instead, verified the same way
        self._stream = stream
        # sent as "cache_salt" inside the EHBP-sealed body of every request, so the enclave's prefix cache
        # is only shared with requests carrying the same salt (see cachesalt.py); None sends none
        self._cache_salt = cache_salt
        self._parallel_rejected = False  # the enclave answered 400 to parallel_tool_calls once: never send it again
        if cache_salt:
            from ..keyfile import remember_secret

            remember_secret(cache_salt)  # never echoed back in an error excerpt
        # incognito: nothing may be written to disk, so Sigstore's trust root goes to a temporary directory
        # that is deleted at exit instead of the user's data and cache directories
        self.incognito = incognito or sealed
        self.sealed = sealed
        # rollback floors survive this run (attestation/releasefloor.py); incognito and sealed runs read what
        # earlier runs recorded, so those floors still hold, but keep this run's in memory
        releasefloor.persist(write=not self.incognito)
        # GitHub release lookups, shared by every backend of the run; on disk only when not incognito
        ghcache.enable(disk=not self.incognito)
        # AMD's and Intel's revocation lists and TCB data, kept within their signed windows; the same
        collateral.enable(disk=not self.incognito)
        self._services_arg = services
        self._services = services or self._default_services
        self._clone_of: TinfoilBackend | None = None
        self._client_factory = client_factory or (
            lambda host, fp: tlspin.pinned_client(host, fp, timeout=CHAT_TIMEOUT))
        self._session: _Session | None = None
        # sub-agents send requests from several threads: setting up or dropping the session happens
        # under this lock, and each request works on its own snapshot of the session
        self._session_lock = threading.RLock()
        # guards _Session.inflight/retired only; never held while attesting, so a reply that ends during a
        # re-attestation releases its session at once
        self._count_lock = threading.Lock()
        self._model: str | None = None
        # why the session was taken out of use, said when the next request attests again (AFTER_*); None after
        # a verification failure or a dropped session, which say AFTER_FAILURE
        self._reattest_reason: str | None = None
        # stale keep-alive connections replaced without re-attesting (_send_fresh), for tests and --verbose
        self.reconnects = 0
        self._last: ResponseVerification | None = None
        self.last_report: AttestationReport | None = None
        self.unreachable: dict[str, str] = {}
        # hosts skipped in the last attest() because they run a release line (or a GPU count on it) that is
        # not pinned for the model: host -> reason. They passed every other check; the host chosen passes all
        self.refused_line: dict[str, str] = {}
        # hosts skipped in the last attest() because their attestation is in a collateral layout this version
        # can't verify (tfa.UnsupportedLayout): host -> reason. Never used; nothing was sent to them
        self.new_layout: dict[str, str] = {}
        # hosts not checked in the last attest() because a service their checks need did not answer: host ->
        # (service, detail) as tfa.AttestationFailed gives them. Never used; nothing was sent to them
        self.unchecked: dict[str, tuple[str | None, str | None]] = {}
        self.host_cooldown = host_cooldown or HostCooldown()  # shared with clones: see HostCooldown
        # where the last attest()'s host list came from (FROM_ROUTER, FROM_EARLIER, FROM_BUILT_IN; host_list)
        self.host_source: str | None = None
        self._knocked = self._knock_answers = 0  # knocks sent and answered in the current attest()
        self.withdrawn = withdrawn or WithdrawnPolicy()  # shared with clones: one answer per release per run
        # when the first host to pass runs an older listed release, look for one on the latest (see
        # _prefer_latest); cli.py turns it off for -p
        self.prefer_latest = prefer_latest

    def _default_services(self, http: httpx.Client) -> tfa.Services:
        if not self.incognito:
            return tfa.Services(http=http, now=self._clock)
        tuf_dir = provenance.ephemeral_trust_dir()
        dsse = functools.partial(provenance.sigstore_verify_dsse, tuf_dir=tuf_dir)
        root = functools.partial(provenance.sigstore_trusted_root, tuf_dir=tuf_dir)
        return tfa.Services(http=http, now=self._clock, dsse=dsse, trusted_root=root)

    def clone(self) -> TinfoilBackend:
        twin = TinfoilBackend(self._key, reattest_every_request=self.reattest_every_request, http=self._http,
                              services=self._services_arg, client_factory=self._client_factory, clock=self._clock,
                              nonce_source=self._nonce, stream=self._stream, cache_salt=self._cache_salt,
                              incognito=self.incognito, sealed=self.sealed, host_cooldown=self.host_cooldown,
                              withdrawn=self.withdrawn, prefer_latest=self.prefer_latest)
        twin._own_http = False  # the HTTP client belongs to this backend, which closes it
        twin._clone_of = self
        twin.on_status = self.on_status
        twin.on_note = self.on_note
        return twin

    # --- models and hosts ---------------------------------------------------------------

    def list_models(self) -> list[ModelInfo]:
        """The allowlist, default model first. A model this backend has attested shows the attested platform
        and (if already read) the enclave's own context length; the others show what was last seen."""
        ordered = [DEFAULT_MODEL] + [m for m in MODELS if m != DEFAULT_MODEL]
        s = self._session
        out = []
        for m in ordered:
            info = ModelInfo(id=m, provider="Tinfoil", note=f"enclave must run a listed release of {MODELS[m].repo}",
                             platform=PLATFORM_HINTS.get(m, ""))
            if s is not None and s.model == m:
                info.platform = f"{s.verified.platform}, {_gpus(s.verified.gpus)} (attested)"
                info.context_length = s.context_length
                info.attested = True
            out.append(info)
        return out

    def candidate_hosts(self, model: str) -> list[str]:
        """The router's current list; while no router answers, the list one gave earlier in this run (shared
        with clones); else the built-in hosts (host_list). Sets host_source to say which."""
        hosts, self.host_source = host_list(self._http, model, self.host_cooldown.listed(model))
        if self.host_source == FROM_ROUTER:
            self.host_cooldown.note_listed(model, hosts)
        return hosts

    def start_over(self, model: str) -> None:
        self.host_cooldown.start_over(model)

    # --- attestation --------------------------------------------------------------------

    def attest(self, model: str, *, phase: str = ATTEST) -> AttestationReport:
        started, hits = time.monotonic(), ghcache.hits()
        with self._session_lock:
            report = self._attest(model, phase)
        report.seconds = time.monotonic() - started
        # what came from a cache: only GitHub's release lists (ghcache, the input to the release checks, never a
        # verdict). The evidence (fresh nonce), AMD's certificate chain and CRL, NRAS and the Sigstore bundles'
        # verification are fetched and checked anew by every attestation
        reused = ghcache.hits() - hits
        if reused > 0:
            report.reused = [f"{reused} GitHub release list{'' if reused == 1 else 's'} from the "
                             f"{ghcache.TTL_SECONDS // 60}-minute cache"]
        self._notify_attested(report)
        return report

    def _renew(self, model: str, reason: str) -> None:
        """Attest `model` again, in full and with a fresh nonce, before the request that found its session
        unusable is sent: the reason line first, then the outcome for on_renewed (Renewal). Called with
        _session_lock held, so no request on this backend goes out until it has passed; a failure raises
        VerificationError (marked `shown` when on_renewed showed it) and nothing is sent."""
        self._note(f"re-attesting {model} {reason}")
        started = time.monotonic()
        try:
            report = self.attest(model, phase=REATTEST)
            if not report.ok:  # attest() raises on any failed check; this second look fails closed all the same
                self.drop_session()
                raise VerificationError(f"the new attestation of {model} did not pass every check")
        except VerificationError as e:
            e.shown = self._notify_renewed(Renewal(model, reason, time.monotonic() - started, error=str(e),
                                                   checks=list(getattr(e, "checks", None) or [])))
            raise
        self._notify_renewed(Renewal(model, reason, report.seconds or time.monotonic() - started, report=report))

    def _attest(self, model: str, phase: str) -> AttestationReport:
        # the old session takes no new request from here on; replies still arriving on it run to their end
        self._retire_session()
        if model not in MODELS:
            raise VerificationError(f"model {model!r} is not on the Tinfoil allowlist ({', '.join(MODELS)})")
        spec = MODELS[model]
        self.unreachable = {}
        self.refused_line = {}
        self.new_layout = {}
        self.unchecked = {}
        self._status(phase, "finding the enclave host")
        self.host_source = None
        candidates = self.candidate_hosts(model)
        # /attest, or the attempt after one that reached no host: every host is tried as if none had failed
        self.host_cooldown.take_start_over(model, candidates)
        # hosts found on a layout this version can't verify, earlier in this run, are not fetched again
        hosts_known = []
        for host in candidates:
            if why := self.host_cooldown.layout(host):
                self.new_layout[host] = f"{why}, earlier in this session"
            else:
                hosts_known.append(host)
        # hosts that timed out or were unreachable earlier in this run go last, in a second pass of their own
        fresh, cooling = self.host_cooldown.split(hosts_known)
        for host in cooling:
            self.unreachable[host] = f"{self.host_cooldown.reason(host)}, earlier in this session"
        groups: list[tuple[list[str], httpx.Timeout | None]] = [(fresh, None), (cooling, None)]
        patient = False
        self._knocked = self._knock_answers = 0
        while groups:
            group, timeout = groups.pop(0)
            hosts = self._reachable(group, phase, timeout)
            for i, host in enumerate(hosts):
                report = self._attest_host(model, spec, host, phase)
                if report is not None:
                    report = self._prefer_latest(model, spec, report, hosts[i + 1:], phase)
                    self._record_floors()
                    return report
                if len(self.unchecked) >= UNCHECKED_TRIES:
                    break
            if len(self.unchecked) >= UNCHECKED_TRIES:
                break
            if not groups and not patient and self._knocked and not self._knock_answers:
                # no host answered the knock at all: one more round, with a longer wait, before giving up
                patient = True
                self._note(PATIENT_NOTE)
                groups.append((hosts_known, PATIENT_PROBE_TIMEOUT))
        if self.unchecked:
            # a service the checks need is down: no check failed, so this is not an attestation failure, but no
            # host could be used either. Every host is tried again, from scratch, next time
            self.host_cooldown.start_over(model)
            raise checks_unavailable_error(model, self.unchecked)
        if self.new_layout and not self.refused_line and not self.unreachable:
            # every host is on a layout this version can't verify: fail closed, saying so plainly
            raise VerificationError(layout_failure(model, self.new_layout))
        if self.refused_line or self.new_layout:
            # every host that answered failed the config policy, GPU consistency or the new-line question, or is
            # on a layout this version can't verify: an attestation failure, with each host and its reason
            tried = "; ".join([f"{h}: {why}" for h, why in self.refused_line.items()]
                              + [f"{h}: {why}" for h, why in self.new_layout.items()]
                              + [f"{h}: unreachable ({why})" for h, why in self.unreachable.items()])
            hint = (f" {tfa.NEW_LINE_NO_TERMINAL[:-1]}, and answer yes when it asks."
                    if any(tfa.NEW_LINE_UNACCEPTED in why for why in self.refused_line.values()) else "")
            if self.new_layout:
                hint += (f" {len(self.new_layout)} of them use{'s' if len(self.new_layout) == 1 else ''} "
                         f"{tfa.LAYOUT_UNSUPPORTED}; a newer shh-code may verify it.")
            sent = "; nothing was sent" if self.new_layout else ""
            raise VerificationError(f"no enclave host for {model} passed attestation ({tried}){sent}.{hint}")
        # every host was out of reach: say so, and start over next time, so that no host is held back as one
        # that failed earlier in this run
        self.host_cooldown.start_over(model)
        raise unreachable_error(model, self.unreachable, self.host_source, patient=patient)

    def _record_floors(self) -> None:
        """Raise the release floors to the releases of the host now in use, and only that one: hosts that were
        attested but not chosen (see _prefer_latest) record nothing."""
        s = self._session
        if s is None:
            return
        try:
            tfa.record_floors(s.verified)
        except tfa.AttestationFailed as e:
            self.drop_session()
            err = VerificationError(str(e))
            err.model_text = e.model_text
            raise err from None
        if s.verified.config_note:
            # a config identity or revision new to this install: accepted (every check passed), said once
            self._note(s.verified.config_note)

    def _unreachable(self, host: str, why: str) -> None:
        self.unreachable[host] = why
        self.host_cooldown.note(host, why)

    def _attest_host(self, model: str, spec: tfa.ModelSpec, host: str, phase: str, *,
                     candidate: bool = False, deadline: float | None = None) -> AttestationReport | None:
        """Attest `host` in full and open the session on it; None when it could not be reached, when a third-party
        service its checks need did not answer (recorded in `unchecked`), or when it failed only on the config
        policy, GPU consistency, the local release floor of a still listed release or the new-line question
        (recorded, so the caller moves on). Anything else the host answered that is not a passing attestation
        raises. Release floors are not recorded here (see _record_floors).

        `candidate`: a host looked at only for a newer release (_prefer_latest). Its questions are answered no
        without asking and such a refusal returns None (with a dim note unless it was the new-line question);
        a network failure, a timeout or passing `deadline` (time.monotonic(), checked before each verification
        step) raises _CandidateUnchecked; a failed check still raises VerificationError.

        A TLS certificate that does not verify raises VerificationError for any host, candidate or not: someone
        may be intercepting the connection, so it is never a reason to move on."""
        nonce = self._nonce(32)
        if len(nonce) != 32:
            raise VerificationError("nonce source must return 32 bytes")
        self._status(phase, f"fetching attestation from {host}")
        try:
            # a refused connection or a busy answer (429/5xx) is tried again briefly; a host that hung is not
            r = netretry.fetch(functools.partial(self._http.get, f"https://{host}/.well-known/tinfoil-attestation",
                                                 params={"nonce": nonce.hex()},
                                                 timeout=PREFER_TIMEOUT if candidate else ATTEST_TIMEOUT),
                               hung_after=HUNG_AFTER)
        except httpx.HTTPError as e:
            if netretry.certificate_failure(e):
                # someone may be in the way: a hard stop on any host, never a reason to try another
                raise VerificationError(neterr.unreachable(host, e)) from None
            if isinstance(e, UNREACHABLE_ERRORS):
                self._unreachable(host, unreachable_reason(e))
                if candidate:
                    raise _CandidateUnchecked(unreachable_reason(e)) from None
                return None
            if candidate and isinstance(e, httpx.TransportError):
                raise _CandidateUnchecked("it broke off the connection") from None
            # the host answered and then misbehaved: that is not "unreachable", so no fallback
            raise VerificationError(f"{host} broke off its attestation response ({type(e).__name__})") from None
        if r.status_code in UNREACHABLE_STATUSES:
            self._unreachable(host, f"HTTP {r.status_code}")
            if candidate:
                raise _CandidateUnchecked(f"HTTP {r.status_code}")
            return None
        if r.status_code != 200:
            raise VerificationError(f"{host} answered the attestation request with HTTP {r.status_code}")
        try:
            doc = jsondepth.loads(r.content)
        except jsondepth.TooDeep as e:
            raise VerificationError(f"{host} returned an attestation document that is not usable JSON ({e})") from None
        except (ValueError, RecursionError):
            raise VerificationError(f"{host} returned an attestation document that is not JSON") from None
        if not isinstance(doc, dict):
            raise VerificationError(f"{host} returned an attestation document that is not a JSON object")
        svc = self._services(self._http)
        if svc is not None:
            def progress(name: str) -> None:
                if deadline is not None and time.monotonic() > deadline:
                    raise _CandidateUnchecked("ran out of time")
                self._status(phase, attest_step_label(name))

            svc.progress = progress
            svc.record_floors = False  # only the host finally used records them (_record_floors)
            if candidate:  # an extra host looked at only for a newer release: it never asks, it is just refused
                svc.withdrawn, svc.new_line = (lambda w: False), (lambda nl: False)
                svc.stale = self.withdrawn.stale_answer  # an earlier answer about a piece holds; nothing is asked
            if svc.withdrawn is None:
                svc.withdrawn = self.withdrawn.decide
            if svc.new_line is None:
                svc.new_line = self.withdrawn.decide_line
            if svc.stale is None:
                svc.stale = self.withdrawn.decide_stale
            if svc.note is None:
                svc.note = self._note
        try:
            verified = tfa.verify_document(doc, nonce, host, spec, svc)
        except tfa.UnsupportedLayout as e:
            # found from the document's structure alone, before anything in it was relied on: the host is never
            # used and nothing is sent to it. Remembered for the run, so it is not fetched again
            self.host_cooldown.note_layout(host, e.reason)
            if not candidate:
                self.new_layout[host] = e.reason
            if not (candidate and self.withdrawn.is_silent):
                self._note(f"skipped {host}: {e.reason}")
            return None
        except tfa.HostNotAccepted as e:
            # it failed only the config policy, GPU consistency or the new-line question: skipping it weakens
            # nothing, since the next host has to pass every check in full. The outbound scrub's silent attempt
            # skips a new line without a word
            if candidate:  # a new line was answered no without asking: not worth a note
                if not (isinstance(e, tfa.NewLineRefused) or self.withdrawn.is_silent):
                    self._note(f"skipped {host}: {e.reason}")
                return None
            self.refused_line[host] = e.reason
            self.host_cooldown.note_refused(host)
            if not (isinstance(e, tfa.NewLineRefused) and self.withdrawn.is_silent):
                self._note(f"skipped {host}: {e.reason}")
            return None
        except tfa.WithdrawnRefused as e:
            if candidate:  # answered no without asking: not a failed check, just not a host to switch to
                return None
            err = VerificationError(str(e))
            err.model_text = e.model_text
            raise err from None
        except tfa.AttestationFailed as e:
            if e.network:
                # a service its checks need (AMD, Intel, NVIDIA, GitHub) did not answer, or answered that it is
                # down: the host was not checked, so it is never used and nothing is sent to it. The caller moves
                # on to the next host, which has to pass every check in full; when no host could be checked,
                # attest() says which service is down (ChecksUnavailable), not that a check failed
                if candidate:
                    raise _CandidateUnchecked("a service its checks need did not answer") from None
                self.unchecked[host] = (e.service, e.detail)
                if not self.withdrawn.is_silent:
                    self._note(f"skipped {host}: couldn't check it, {service_down_words(e.service, e.detail)}")
                return None
            # any other failure of a reachable enclave is a hard stop, never a reason to try another; the checks
            # go with it, so a failed re-attestation can list them as the startup does
            err = VerificationError(str(e))
            err.checks = list(e.checks)
            err.model_text = e.model_text
            raise err from None
        self._status(phase, "pinning TLS to the attested key")
        client, pin = self._client_factory(host, verified.tls_fingerprint)
        self.host_cooldown.clear(host)
        self.unreachable.pop(host, None)
        self._session = _Session(model, verified, client, pin, self._clock())
        self._model = model
        self.last_report = self._report(model, verified)
        return self.last_report

    def _prefer_latest(self, model: str, spec: tfa.ModelSpec, first: AttestationReport, rest: list[str],
                       phase: str) -> AttestationReport:
        """`first` passed every check, but on a release of the model's code other than the newest listed one:
        attest up to PREFER_TRIES more of `rest` (hosts that answered the knock, in order) and use the first that
        passes in full on the newest releases. Nothing is relaxed: a candidate goes through the whole of
        verify_document, and its withdrawn-release and new-line questions are answered "no" without asking (such
        a candidate is passed over). A candidate that fails a check is a hard stop, as it would be for the first
        host. One that cannot be checked (no answer, a timeout, a broken connection, or the PREFER_BUDGET
        deadline) is passed over with a note. Off for -p (prefer_latest False), with reattest_every_request, and
        when only the platform release lags."""
        s = self._session
        if (not self.prefer_latest or self.reattest_every_request or s is None or not rest
                or not any(g.startswith(f"{spec.repo}:") for g in s.verified.grace)):
            return first
        deadline = time.monotonic() + PREFER_BUDGET
        unreachable, refused, last = dict(self.unreachable), dict(self.refused_line), self.last_report
        tried: list[str] = []
        unchecked: list[str] = []
        for host in rest[:PREFER_TRIES]:
            if time.monotonic() > deadline:
                break
            tried.append(host)
            self._session = None  # _attest_host opens the candidate's session; the first one is kept aside
            try:
                report = self._attest_host(model, spec, host, phase, candidate=True, deadline=deadline)
            except (_CandidateUnchecked, BackendError) as e:
                report = None
                unchecked.append(f"{host} ({e})")
            except BaseException:
                # a candidate that failed a check stops everything, exactly as the first host would have
                for sess in (self._session, s):
                    if sess is not None:
                        with contextlib.suppress(Exception):
                            sess.client.close()
                # the model is kept, so the next message attests again from scratch, as after a first host's failure
                self._session, self._model = None, model
                self.unreachable, self.refused_line, self.last_report = unreachable, refused, last
                raise
            cand = self._session
            if report is not None and cand is not None and not cand.verified.grace:
                with contextlib.suppress(Exception):
                    s.client.close()
                report.summary.insert(1, f"preferred: {host} runs the latest release; {s.verified.host} also "
                                         "passed, on an older one")
                self.unreachable, self.refused_line = unreachable, refused
                self.last_report = report
                return report
            if cand is not None and cand is not s:
                with contextlib.suppress(Exception):
                    cand.client.close()
        self._session, self._model = s, model
        self.unreachable, self.refused_line, self.last_report = unreachable, refused, last
        first.summary.insert(1, f"kept {s.verified.host}: no other host on the latest release among the "
                                f"{len(tried)} more tried")
        if unchecked and not self.withdrawn.is_silent:  # the outbound scrub's silent pass says nothing
            self._note(f"kept {s.verified.host}; couldn't check {', '.join(unchecked)} for a newer release")
        return first

    def _reachable(self, hosts: list[str], phase: str, timeout: httpx.Timeout | None = None) -> list[str]:
        """The hosts worth attesting, in order. Few hosts are returned as they are (attest() walks them, giving
        up on a hung one after its first try); many are knocked on in parallel first (see PROBE_ABOVE), and the
        ones that cannot be connected to or do not answer in time are recorded as unreachable and left out. Any
        answer, or a failure after the answer started, keeps a host in: the attestation fetch decides about it.
        `timeout` (the patient second round) knocks on them whatever their number, with that wait."""
        if timeout is None and len(hosts) <= PROBE_ABOVE:
            return hosts
        self._status(phase, f"checking which of {len(hosts)} enclave hosts answer")

        verdicts = knock(self._http, hosts, timeout or PROBE_TIMEOUT)
        self._knocked += len(hosts)
        self._knock_answers += sum(why is None for why in verdicts)
        for host, why in zip(hosts, verdicts, strict=True):
            if why is not None:
                self._unreachable(host, why)
            else:
                self.unreachable.pop(host, None)  # it answered this time: the attestation fetch decides
        return [h for h, why in zip(hosts, verdicts, strict=True) if why is None]

    def _report(self, model: str, v: tfa.Verified) -> AttestationReport:
        if v.layout == "config":
            code = [f"config: {v.repo} {v.tag} (Tinfoil registry, public scope, Rekor-logged; "
                    f"{', '.join(v.freshness)})",
                    f"runtime: {v.runtime}; containers: {', '.join(v.containers)} (Sigstore-verified)"]
        else:
            code = [f"code: {v.repo}@{v.tag} ({'not the newest listed release' if v.grace else 'latest release'}"
                    f" per {' and '.join(dict.fromkeys(v.release_sources))}, Sigstore-verified)"]
        summary = [
            f"enclave: {v.host} (direct; the Tinfoil router is not used for inference)",
            *code,
            f"platform: {v.platform}, {v.gpus} NVIDIA GPU(s) attested via NRAS",
            f"keys: TLS SPKI {v.tls_fingerprint[:16]}…, HPKE {v.hpke_key[:16]}…"
            + (f"; post-quantum key attested, not used yet (sha256 {v.hpke_pq_fingerprint[:16]}…)"
               if v.hpke_pq_fingerprint else ""),
            STRICT_TEXT,
        ]
        summary[1:1] = skipped_lines(self.unreachable) + layout_lines(self.new_layout) + [
            f"{SKIPPED_DETAIL_PREFIX}{h} ({why})" for h, why in self.refused_line.items()]
        return AttestationReport(backend=self.name, model=model, provider="Tinfoil", signing_address="",
                                 checks=list(v.checks), limits_line=LIMITS_LINE,
                                 limits=list(LIMITS) + ([PROXY_LIMIT] if v.freshness_via_proxy else [])
                                 + ([GRACE_LIMIT] if v.grace else [])
                                 + ([WITHDRAWN_LIMIT] if getattr(v, "withdrawn", ()) else [])
                                 + ([STALE_LIMIT] if getattr(v, "stale", ()) else []), summary=summary,
                                 audit={"enclave_host": v.host, "release": f"{v.repo}@{v.tag}",
                                        **({"layout": "config-registry", "config_identity": v.repo,
                                            "config_revision": v.tag, "config_scope": v.config_scope,
                                            "rekor": list(v.rekor), "cvmimage": v.runtime,
                                            "containers": list(v.containers), "freshness": list(v.freshness),
                                            **({"config_note": v.config_note} if v.config_note else {})}
                                           if v.layout == "config" else {}),
                                        "platform": v.platform, "gpus": v.gpus, "attested_at": self._clock(),
                                        **({"hpke_pq_fingerprint": v.hpke_pq_fingerprint}
                                           if v.hpke_pq_fingerprint else {}),
                                        **({"cpu": v.cpu} if getattr(v, "cpu", "") else {}),
                                        **({"gpu_model": v.gpu_model} if getattr(v, "gpu_model", "") else {}),
                                        **({"gpu_mode": v.gpu_mode} if getattr(v, "gpu_mode", "") else {}),
                                        **({"release_grace": "; ".join(v.grace)} if v.grace else {}),
                                        **({"release_older": "; ".join(v.older)} if getattr(v, "older", ())
                                           else {}),
                                        **({"withdrawn": "; ".join(v.withdrawn)} if getattr(v, "withdrawn", ())
                                           else {}),
                                        **({"expired_collateral": "; ".join(v.stale)} if getattr(v, "stale", ())
                                           else {})})

    def _probe_models(self, s: _Session) -> int | None:
        """GET the enclave's own /v1/models over the TLS connection pinned to the attested key (TLS ends inside
        the enclave), with the API key, which goes nowhere else. Returns the HTTP status, or None if the
        request failed or did not arrive on a pinned connection; on 200 caches max_model_len in the session."""
        try:
            r = s.client.get(f"https://{s.verified.host}{MODELS_PATH}", timeout=20,
                             headers={"Authorization": f"Bearer {self._key}", "Accept-Encoding": "identity"})
            stream = r.extensions.get("network_stream")
            if (tlspin.peer_fingerprint(stream) != s.verified.tls_fingerprint
                    or tlspin.pinned_fingerprint(stream) != s.verified.tls_fingerprint):
                return None
            if r.status_code != 200:
                return r.status_code
            entries = jsondepth.loads(r.content).get("data")
        except (httpx.HTTPError, tlspin.TlsPinError, ValueError, RecursionError, AttributeError, RuntimeError):
            return None
        for e in entries if isinstance(entries, list) else []:
            n = e.get("max_model_len") if isinstance(e, dict) and e.get("id") == s.model else None
            if isinstance(n, int) and not isinstance(n, bool) and 0 < n < 100_000_000:
                s.context_length = n
        return 200

    def check_api_key(self) -> None:
        """Ask the attested enclave for its model list with our key, right after attestation. The key is only
        ever sent over the TLS connection pinned to the attested key, so this cannot come before attestation;
        it does make a wrong key fail here, plainly, instead of at the first prompt. Any answer other than
        401/403 (including no answer) is left for the first real request to deal with."""
        with self._session_lock:
            s = self._session
        if s is None:
            raise VerificationError("attest() must succeed before check_api_key()")
        status = self._probe_models(s)
        if status in (401, 403):
            raise ProviderRefusal(AUTH, status, ehbp_authenticated=False,
                                  detail=f"API key rejected (HTTP {status}) by the attested {s.model} enclave; "
                                         "check TINFOIL_API_KEY")

    def attested_context_length(self, model: str) -> int | None:
        """max_model_len from the enclave's own /v1/models (see _probe_models), read once per attested session.
        Any problem gives None and the caller falls back to its table."""
        with self._session_lock:
            s = self._session
        if s is None or s.model != model:
            return None
        if s.context_length is None and self._clock() - s.attested_at < tfa.SESSION_TTL_SECONDS:
            self._probe_models(s)  # never over a session whose time is up: the next request attests first
        return s.context_length

    def max_tokens_limit(self, model: str) -> int | None:
        """The bound chat_stream() enforces: the attested max_model_len, else the table's figure."""
        return self.attested_context_length(model) or CONTEXT_HINTS.get(model)

    def drop_session(self) -> None:
        """Forget the session at once and close its client, which also ends requests other threads have in
        flight on it: after a verification failure nothing more may arrive over it."""
        with self._session_lock:
            s, self._session = self._session, None
            self._reattest_reason = None  # the next attestation says AFTER_FAILURE
        if s is not None:
            with self._count_lock:
                s.retired = True
            _close_client(s)

    def _retire_session(self) -> None:
        """Take the session out of use for new requests (a new attestation replaces it) without cutting off the
        replies still arriving on it: its client is closed when the last of them ends (_release), or now if
        none is under way."""
        with self._session_lock:
            s, self._session = self._session, None
        if s is None:
            return
        with self._count_lock:
            s.retired = True
            idle = s.inflight == 0
        if idle:
            _close_client(s)

    def _release(self, s: _Session) -> None:
        """One request on `s` has ended; the last one on a retired session closes its client."""
        with self._count_lock:
            s.inflight -= 1
            close = s.retired and s.inflight <= 0
        if close:
            _close_client(s)

    @property
    def session_active(self) -> bool:
        return self._session is not None

    def session_age(self) -> float | None:
        s = self._session
        return self._clock() - s.attested_at if s is not None else None

    def session_model(self) -> str | None:
        s = self._session
        return s.model if s is not None else None

    def session_expired(self) -> bool:
        # the same test _chat_stream() applies before each request (there it attests again first)
        age = self.session_age()
        return age is None or age >= tfa.SESSION_TTL_SECONDS

    # --- chat ---------------------------------------------------------------------------

    def last_verification(self) -> ResponseVerification | None:
        return self._last

    def describe_verification(self, v: ResponseVerification) -> str | None:
        if v.summary:  # what this very response was verified against
            return v.summary
        s = self._session
        return self._line(s) if s is not None else None

    @staticmethod
    def _line(s: _Session) -> str:
        x = s.verified
        return (f"✓ tinfoil · {x.host} · {x.repo}@{x.tag} · {x.platform} · {_gpus(x.gpus, nvidia=False)} · "
                f"{STRICT_TEXT}")

    def chat_stream(self, messages: list[dict], *, max_tokens: int | None = None, temperature: float | None = None,
                    tools: list[dict] | None = None, top_p: float | None = None,
                    effort: str | None = None) -> Iterator[StreamEvent]:
        # first, before anything here can raise (a parameter check, an abort, attestation): a request that
        # fails before it is sent must not leave the previous reply's usage behind to be counted again
        self.last_usage = None
        s = self._session
        sampling.check_sampling(temperature=temperature, top_p=top_p, max_tokens=max_tokens, effort=effort,
                                max_tokens_limit=(s.context_length or CONTEXT_HINTS.get(s.model)) if s is not None
                                else None)
        args = dict(max_tokens=max_tokens, temperature=temperature, tools=tools, top_p=top_p, effort=effort)
        # failed sends so far, these and (share_attempts) the ones of the same reply before it broke off half
        # way: one budget of MAX_ATTEMPTS sends in all, so the figures said below are totals
        attempt = min(self._take_prior_failures(), MAX_ATTEMPTS - 1)
        self.failed_sends = attempt
        try:
            while True:
                yielded = False
                try:
                    try:
                        for event in self._chat_stream(messages, **args):
                            yielded = True
                            yield event
                    except _FieldRejected:  # nothing was yielded: the 400 came before the reply
                        self._parallel_rejected = True
                        for event in self._chat_stream(messages, **args):
                            yielded = True
                            yield event
                    self.failed_sends = attempt
                    return
                except (ProviderRefusal, TransportError) as e:
                    e.attempts = attempt + 1
                    if self._was_aborted():  # stopped while this request was out: it is not sent again
                        raise BackendError("the request was cancelled") from None
                    if isinstance(e, ProviderRefusal) and e.kind != RATE_LIMIT:
                        raise  # out of credit or key rejected: asking again changes nothing
                    if yielded:
                        raise  # part of the reply was handed out already: the caller decides (Agent._stream_reply)
                    if attempt + 1 >= MAX_ATTEMPTS:
                        if isinstance(e, TransportError) and e.attempts > 1:
                            e.args = (f"{e}; gave up after {e.attempts} attempts",)
                        raise
                    delay = retry_delay(e.retry_after, attempt)
                    attempt += 1
                    self.failed_sends = attempt
                    why = f"{retry_reason(e)}; retrying in {delay:.0f}s (attempt {attempt + 1} of {MAX_ATTEMPTS})"
                    self._notify_retry(e, delay, attempt)
                    self._status(WAIT, why)
                    self._note(why)
                    # abort_requests() (a sibling's 402, Ctrl-C) wakes this wait and leaves the thread marked
                    if netretry.wait(delay, self._stop_event()) or self._was_aborted():
                        raise BackendError("the request was cancelled") from None
        except VerificationError:
            if self._was_aborted():  # we cut this reply off ourselves (sub-agents cancelled); it is discarded
                raise BackendError("the request was cancelled") from None
            self.drop_session()
            raise

    def _chat_stream(self, messages, *, max_tokens, temperature, tools, top_p, effort) -> Iterator[StreamEvent]:
        self._last = None
        self.last_finish_reason = None
        if self._was_aborted():  # checked before every send and resend, attestation included
            raise BackendError("the request was cancelled")
        with self._session_lock:
            if self.reattest_every_request and self._session is not None:
                self.attest(self._session.model)
            else:
                self._session_ready()
            s = self._session
            if s is None:  # attest() sets it or raises; never seen, but never sent on either
                raise BackendError("the attested session was dropped before this request could be sent")
            with self._count_lock:
                s.inflight += 1
        try:
            yield from self._send_fresh(s, messages, max_tokens=max_tokens, temperature=temperature, tools=tools,
                                        top_p=top_p, effort=effort)
        finally:
            self._release(s)

    def _session_ready(self) -> None:
        """With _session_lock held: attest again first when the session was dropped or has expired."""
        if self._session is None:
            if self._model is None:
                raise VerificationError("attest() must succeed before chat_stream()")
            # dropped after a failure, or retired after a dropped connection: fresh nonce first
            reason, self._reattest_reason = self._reattest_reason or AFTER_FAILURE, None
            self._renew(self._model, reason)
        elif self._clock() - self._session.attested_at >= tfa.SESSION_TTL_SECONDS:
            # the session is too old: a fresh nonce first, the whole chain, before this request goes out
            # (the lock is held throughout, so a sibling's request waits too). The old session is retired,
            # not closed, so replies siblings still receive on it run to their end; nothing new is sent on it
            self._renew(self._session.model, AFTER_TTL)

    def ensure_session(self) -> None:
        """Backend.ensure_session: the attestation the next request would make first, made now."""
        if self._was_aborted():
            raise BackendError("the request was cancelled")
        with self._session_lock:
            self._session_ready()

    def _send_fresh(self, s: _Session, messages, **args) -> Iterator[StreamEvent]:
        """_send, sent again at once when it went out on a pooled keep-alive connection that turned out to be
        closed (a proxy's or NAT's idle timeout) in a way that means the enclave cannot have the request
        (_stale_failure: a WriteError, or a read failure within STALE_WINDOW seconds of the send, with no
        connection opened for it): the next try opens a new connection to the same attested host, which must
        pass the same TLS pin in its own handshake (a mismatch is a VerificationError, a hard stop as ever),
        and the request is sealed again to the same attested HPKE key. No re-attestation, no note, and no retry
        counted against MAX_ATTEMPTS. At most one such resend per connection the session has opened
        (_Session.quiet_resends), and at most tlspin.MAX_CONNECTIONS per request, so it cannot loop; past that
        the session is taken out of use and the ordinary retry attests again. If another thread retired the
        session meanwhile, nothing more is sent on it: the ordinary retry picks up the new one.

        The session is taken out of use (the next request attests again, saying why) when the connection
        broke off after the reply had started (ConnectionDropped), or when the new connection itself failed
        on the network. A busy front end (an HTTP status) keeps it, as before."""
        reopened = False
        for tries in range(tlspin.MAX_CONNECTIONS + 1):
            try:
                yield from self._send(s, messages, **args)
                return
            except _StaleConnection as e:
                with self._count_lock:
                    retired = s.retired
                    # one quiet resend per connection this session ever opened: the pool drops each dead one
                    # it finds, so a second for the same connection would mean something else is wrong
                    allowed = (not retired and tries < tlspin.MAX_CONNECTIONS
                               and s.quiet_resends < getattr(s.pin, "connections_opened", 0))
                    if allowed:
                        s.quiet_resends += 1
                if retired:
                    # another thread replaced or dropped the session meanwhile: nothing more goes out on it, and
                    # the ordinary retry picks up (or attests) the new one
                    raise TransportError(str(e), detail=e.detail) from None
                if not allowed:
                    self._retire_current(s, AFTER_RECONNECT)
                    raise TransportError(str(e), detail=e.detail) from None
                log.debug("%s: a pooled connection was closed while idle (%s); sending on a new one",
                          s.verified.host, e.detail)
                self.reconnects += 1
                reopened = True
            except ConnectionDropped:
                if not self._was_aborted():  # cut off by us (Ctrl-C, a sibling's 402): nothing against the session
                    self._retire_current(s, AFTER_DROP)
                raise
            except TransportError as e:
                if reopened and e.status is None:
                    self._retire_current(s, AFTER_RECONNECT)
                raise

    def _retire_current(self, s: _Session, reason: str) -> None:
        """Take `s` out of use if it is still the session, so the next request attests again and says `reason`.
        Replies other threads are receiving on it run to their end (_retire_session)."""
        with self._session_lock:
            if self._session is s:
                self._reattest_reason = reason
                self._retire_session()

    def _send(self, s: _Session, messages, *, max_tokens, temperature, tools, top_p, effort) -> Iterator[StreamEvent]:
        body: dict = {"model": s.model, "messages": messages, "stream": self._stream}
        if self._cache_salt:
            body["cache_salt"] = self._cache_salt
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if temperature is not None:
            body["temperature"] = temperature
        if top_p is not None:
            body["top_p"] = top_p
        body.update(sampling.reasoning_params(s.model, effort)[0])  # sealed with the rest of the body below
        if self._stream:
            body["stream_options"] = {"include_usage": True}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
            if PARALLEL_TOOL_CALLS and not self._parallel_rejected:
                body["parallel_tool_calls"] = True
        try:
            ctx = ehbp.encrypt_request(bytes.fromhex(s.verified.hpke_key), json.dumps(body).encode())
        except ehbp.EhbpError as e:
            raise VerificationError(f"could not encrypt the request: {e}") from None
        headers = {**ctx.headers, "Authorization": f"Bearer {self._key}", "Content-Type": "application/json",
                   "Accept": "text/event-stream" if self._stream else "application/json",
                   "Accept-Encoding": "identity"}
        url = f"https://{s.verified.host}{CHAT_PATH}"
        # connections opened so far: unchanged when the request fails means it went out on a pooled connection
        opened = getattr(s.pin, "connections_opened", None)
        state = _SseState(s.model, self._key)
        frames = 0
        answered = False
        self.last_usage = None
        self._status(SEND, s.verified.host)
        sent_at = _monotonic()
        try:
            with s.client.stream("POST", url, content=ctx.body, headers=headers) as r, self._in_flight(r):
                answered = True
                self._status(WAIT)
                stream = r.extensions.get("network_stream")
                try:
                    fp = tlspin.peer_fingerprint(stream)
                except tlspin.TlsPinError as e:
                    raise VerificationError(f"TLS check on the response connection failed: {e}") from None
                if fp != s.verified.tls_fingerprint:
                    raise VerificationError("the response arrived on a TLS connection with a key other than the "
                                            "attested one")
                if tlspin.pinned_fingerprint(stream) != s.verified.tls_fingerprint:
                    # this exact connection must have passed the pin in its own handshake, before the request
                    raise VerificationError("the request connection was not pinned to the attested key during "
                                            "its TLS handshake")
                nonces = r.headers.get_list(ehbp.RESPONSE_NONCE_HEADER)
                if r.status_code in (401, 403) and not nonces:
                    # the enclave answered before (or without) EHBP: the body is not authenticated and is not read.
                    # Either the front end refused the API key, or the enclave no longer holds the HPKE key we
                    # sealed to (it rotated keys mid-session). Both mean this session is no good: drop it, so the
                    # next request attests the enclave again from scratch.
                    self.drop_session()
                    raise ProviderRefusal(AUTH, r.status_code, ehbp_authenticated=False, detail=(
                        f"the attested {s.model} enclave answered HTTP {r.status_code} without EHBP "
                        "sealing: either the API key was rejected (check TINFOIL_API_KEY) or the "
                        "enclave's HPKE key changed. The session was dropped; the next request attests "
                        "the enclave again"))
                if r.status_code in (402, 429) and not nonces:
                    # out of credit or rate limited, said by a front end before the enclave: the body is not
                    # authenticated and is not read, but the answer itself is no reason to doubt the enclave
                    front = QUOTA if r.status_code == 402 else RATE_LIMIT
                    raise ProviderRefusal(front, r.status_code, ehbp_authenticated=False,
                                          retry_after=retry_after_seconds(r.headers.get("retry-after")),
                                          detail=f"{s.verified.host} answered HTTP {r.status_code} without EHBP "
                                                 "sealing (the reply was not read)")
                if r.status_code in BUSY_WORDS and not nonces:
                    # a gateway in front of the enclave is busy or restarting: it never reached the enclave, so
                    # there is no EHBP framing to check and nothing is read or used. Sent again (chat_stream)
                    raise TransportError(
                        f"the enclave's front end answered HTTP {r.status_code} ({BUSY_WORDS[r.status_code]})",
                        status=r.status_code, retry_after=retry_after_seconds(r.headers.get("retry-after")),
                        detail=f"{s.verified.host} answered HTTP {r.status_code} without EHBP sealing (the reply "
                               "was not read)")
                if len(nonces) > 1:
                    raise VerificationError("response carries more than one Ehbp-Response-Nonce header")
                try:
                    dec = ctx.response_decryptor(nonces[0] if nonces else None)
                except ehbp.EhbpError as e:
                    raise VerificationError(f"HTTP {r.status_code} response failed EHBP: {e}") from None
                if r.status_code != 200:
                    text = self._read_all(r, dec).decode("utf-8", "replace")
                    what = "API key rejected: " if r.status_code in (401, 403) else ""
                    if r.status_code == 400 and "parallel_tool_calls" in body and "parallel_tool_calls" in text:
                        raise _FieldRejected("the enclave rejected parallel_tool_calls")
                    detail = (f"{what}enclave returned HTTP {r.status_code} (EHBP-authenticated): "
                              f"{_excerpt(text, self._key)}")
                    kind = classify_refusal(r.status_code, text)
                    if kind is not None:
                        raise ProviderRefusal(kind, r.status_code, _excerpt(text, self._key, 500),
                                              ehbp_authenticated=True, detail=detail,
                                              retry_after=retry_after_seconds(r.headers.get("retry-after")))
                    if r.status_code >= 500:  # the enclave itself failed this request (authenticated): try again
                        raise TransportError(f"the enclave answered HTTP {r.status_code}", status=r.status_code,
                                             retry_after=retry_after_seconds(r.headers.get("retry-after")),
                                             detail=detail)
                    raise BackendError(detail)
                if r.headers.get("content-type", "").split(";")[0].strip() == "application/json":
                    # the enclave answered without streaming; the whole body is still EHBP-authenticated
                    whole = self._read_all(r, dec)
                    frames = dec.frames
                    self._status(VERIFY, "checking the authenticated reply")
                    yield from state.parse_completion(whole)
                    streamed = False
                else:
                    streamed = True
                pending = b""
                for piece in (r.iter_raw() if streamed else ()):
                    try:
                        plain = dec.push(piece)
                    except ehbp.EhbpError as e:
                        raise VerificationError(str(e)) from None
                    for chunk in plain:
                        pending += chunk
                        *lines, pending = pending.split(b"\n")
                        for line in lines:
                            yield from state.parse(line)
                if streamed:
                    self._status(VERIFY, "checking the end of the authenticated stream")
                    try:
                        dec.finish()
                    except ehbp.EhbpError as e:
                        raise VerificationError(str(e)) from None
                    frames = dec.frames
                    yield from state.parse(pending)
        except tlspin.TlsPinError as e:
            raise VerificationError(f"TLS pin to the attested key failed: {e}") from None
        except httpx.HTTPError as e:
            if tls_integrity_failure(e):
                # a TLS record failed its integrity check on the pinned connection: something altered the bytes
                # in transit. A hard stop, whether or not the reply had started; never resent
                raise VerificationError(f"the TLS connection to {s.verified.host} failed an integrity check "
                                        f"({_ssl_cause(e)}): something may be tampering with it") from None
            if answered:  # the reply started and was then cut off: what arrived is discarded, never used
                raise ConnectionDropped(f"the response from {s.verified.host} broke off ({type(e).__name__})") from None
            if netretry.certificate_failure(e):
                # something may be intercepting the connection: a hard stop, never retried, as in attestation
                raise VerificationError(neterr.unreachable(s.verified.host, e)) from None
            if _stale_failure(e, opened, getattr(s.pin, "connections_opened", None), sent_at):
                # a pooled connection that was closed while idle, found dead before the request can have
                # reached the enclave (_send_fresh opens a new one)
                raise _StaleConnection(neterr.unreachable(s.verified.host, e), detail=type(e).__name__) from None
            # no reply yet (no connection, or no headers in time): nothing came back, so it can be sent again
            raise TransportError(neterr.unreachable(s.verified.host, e), detail=type(e).__name__) from None
        except RuntimeError:
            if not s.client.is_closed:
                raise
            # another thread dropped the session (closing its client) while this request was under way. Closing
            # the socket under a read usually surfaces as httpx.ReadError or RemoteProtocolError above; httpx's
            # own "client has been closed" and StreamClosed are RuntimeErrors and are mapped the same way: the
            # network side of the request failed, nothing of the reply is used, and a resend attests again
            if answered:
                raise ConnectionDropped(f"the response from {s.verified.host} broke off (session closed)") from None
            raise TransportError("the attested session was dropped before this request could be sent",
                                 detail="client closed") from None
        if not state.done:
            raise VerificationError("response stream ended without data: [DONE] (truncated)")
        if state.finish_reason is None:
            raise VerificationError("response stream has no finish_reason (truncated)")
        self.last_usage = state.usage
        self.last_finish_reason = state.finish_reason
        calls = state.tool_calls()
        detail = (f"{frames} EHBP frame(s) opened with keys derived from this request's HPKE context; "
                  f"stream complete ([DONE], finish_reason {state.finish_reason})")
        self._last = ResponseVerification(True, True, [Check("EHBP response authentication", True, detail),
                                                       Check("TLS pin", True, "request connection presented the "
                                                             "attested key")], detail, summary=self._line(s),
                                          release_grace="; ".join(s.verified.grace),
                                          release_withdrawn="; ".join(s.verified.withdrawn))
        if calls:
            yield StreamEvent("tool_calls", "", calls)

    @staticmethod
    def _read_all(r: httpx.Response, dec: ehbp.FrameDecryptor) -> bytes:
        out = []
        try:
            for piece in r.iter_raw():
                out += dec.push(piece)
            dec.finish()
        except ehbp.EhbpError as e:
            raise VerificationError(f"HTTP {r.status_code} response failed EHBP: {e}") from None
        return b"".join(out)

    def close(self) -> None:
        self.drop_session()
        if self._own_http:
            self._http.close()
        if self.incognito and self._clone_of is None:
            provenance.cleanup_ephemeral_trust_dir()


class _FieldRejected(BackendError):
    """HTTP 400 naming parallel_tool_calls: chat_stream retries once without the field."""


class _SseState:
    def __init__(self, model: str, secret: str = "") -> None:
        self.model = model
        self._secret = secret
        self.done = False
        self.finish_reason: str | None = None
        self.usage: dict | None = None
        self._calls: dict[int, dict] = {}

    def parse(self, line: bytes) -> Iterator[StreamEvent]:
        return _guarded(self._parse(line))

    def parse_completion(self, body: bytes) -> Iterator[StreamEvent]:
        return _guarded(self._parse_completion(body))

    def _parse(self, line: bytes) -> Iterator[StreamEvent]:
        try:
            s = line.decode("utf-8").strip()
        except UnicodeDecodeError:
            raise VerificationError("decrypted stream contains a line that is not UTF-8") from None
        if not s or s.startswith(":"):
            return
        if self.done:
            raise VerificationError("stream continued after [DONE]")
        if not s.startswith("data:"):
            return
        payload = s[5:].strip()
        if payload == "[DONE]":
            self.done = True
            return
        try:
            obj = jsondepth.loads(payload)
        except (ValueError, RecursionError):
            raise VerificationError("decrypted stream contains a data line that is not JSON (or is nested too "
                                    "deeply)") from None
        if not isinstance(obj, dict):
            raise VerificationError("decrypted stream contains a data line that is not a JSON object")
        if "error" in obj:
            raise BackendError(f"enclave reported an error: {_excerpt(json.dumps(obj['error']), self._secret)}")
        if obj.get("model") not in (None, self.model):
            raise VerificationError(f"stream chunk is for model {obj.get('model')!r}, not {self.model!r}")
        if isinstance(obj.get("usage"), dict):
            self.usage = obj["usage"]
        choices = obj.get("choices")
        if choices is not None and not isinstance(choices, list):
            raise VerificationError("stream chunk's choices is not a list")
        for choice in choices or []:
            if not isinstance(choice, dict) or choice.get("index", 0) != 0:
                raise VerificationError("unexpected choice in stream")
            if choice.get("finish_reason"):
                self.finish_reason = str(choice["finish_reason"])
            delta = choice.get("delta") or {}
            if not isinstance(delta, dict):
                raise VerificationError("stream delta is not a JSON object")
            for key in ("reasoning_content", "reasoning"):
                if isinstance(delta.get(key), str) and delta[key]:
                    yield StreamEvent("reasoning", delta[key])
            if isinstance(delta.get("content"), str) and delta["content"]:
                yield StreamEvent("content", delta["content"])
            calls = delta.get("tool_calls")
            if calls is not None and not isinstance(calls, list):
                raise VerificationError("stream delta's tool_calls is not a list")
            for tc in calls or []:
                self._add_call(tc)

    def _parse_completion(self, body: bytes) -> Iterator[StreamEvent]:
        """A non-streamed chat completion (JSON), held to the same checks as a stream."""
        try:
            obj = jsondepth.loads(body)
        except (ValueError, RecursionError):
            raise VerificationError("decrypted response is not JSON (or is nested too deeply)") from None
        if not isinstance(obj, dict) or not isinstance(obj.get("choices"), list) or len(obj["choices"]) != 1:
            raise VerificationError("decrypted response is not a single-choice chat completion")
        if obj.get("model") not in (None, self.model):
            raise VerificationError(f"response is for model {obj.get('model')!r}, not {self.model!r}")
        if isinstance(obj.get("usage"), dict):
            self.usage = obj["usage"]
        choice = obj["choices"][0]
        msg = choice.get("message") if isinstance(choice, dict) else None
        if not isinstance(msg, dict):
            raise VerificationError("chat completion has no message")
        for key in ("reasoning_content", "reasoning"):
            if isinstance(msg.get(key), str) and msg[key]:
                yield StreamEvent("reasoning", msg[key])
        if isinstance(msg.get("content"), str) and msg["content"]:
            yield StreamEvent("content", msg["content"])
        calls = msg.get("tool_calls")
        if calls is not None and not isinstance(calls, list):
            raise VerificationError("chat completion's tool_calls is not a list")
        for i, tc in enumerate(calls or []):
            if not isinstance(tc, dict):
                raise VerificationError("malformed tool call in chat completion")
            self._add_call({**tc, "index": i})
        self.finish_reason = str(choice.get("finish_reason") or "") or None
        self.done = True  # a complete JSON body is the end marker of a non-streamed reply

    def _add_call(self, tc) -> None:
        if not isinstance(tc, dict) or not isinstance(tc.get("index", 0), int):
            raise VerificationError("malformed tool call delta")
        slot = self._calls.setdefault(tc.get("index", 0), {"id": "", "name": "", "arguments": ""})
        if tc.get("id"):
            slot["id"] = str(tc["id"])
        fn = tc.get("function") or {}
        if not isinstance(fn, dict):
            raise VerificationError("tool call function is not a JSON object")
        if not isinstance(tc.get("id") or "", str) or not isinstance(fn.get("name") or "", str) \
                or not isinstance(fn.get("arguments") or "", str):
            raise VerificationError("malformed tool call delta (id, name and arguments must be strings)")
        if fn.get("name") and not slot["name"]:
            slot["name"] = str(fn["name"])
        if isinstance(fn.get("arguments"), str):
            slot["arguments"] += fn["arguments"]

    def tool_calls(self) -> list[dict]:
        return [dict(c) for _, c in sorted(self._calls.items())]


def _guarded(events: Iterator[StreamEvent]) -> Iterator[StreamEvent]:
    """Authenticated but malformed content must still end as a VerificationError, never a raw exception."""
    try:
        yield from events
    except (TypeError, AttributeError, RecursionError, KeyError, IndexError) as e:
        raise VerificationError(f"decrypted reply has an unexpected shape ({type(e).__name__})") from None

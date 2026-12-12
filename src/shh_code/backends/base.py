"""Backend interface shared by the agent loop and every inference backend.

A backend owns everything that touches the network and the trust chain:
picking an allowed model, attesting the enclave, encrypting each request to
the attested key, decrypting the streamed reply and checking the response
signature. The agent loop only sees plaintext chat messages going in and
verified plaintext events coming out. Any verification failure is raised as
VerificationError and must end the request; there is no fallback path.
"""
from __future__ import annotations

import contextlib
import math
import socket
import threading
import weakref
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Literal

# Progress phases reported through Backend.on_status (and by the agent loop). They are plain
# strings so a backend never needs to know how, or whether, they are shown.
MODELS = "models"          # fetching the list of models (startup)
ATTEST = "attest"          # attesting the enclave; detail names the sub-step
REATTEST = "reattest"      # attesting again: the session is 30 min old, failed, or its connection broke
SEND = "send"              # sending the encrypted request
WAIT = "wait"              # request sent, nothing received yet
THINK = "think"            # reasoning chunks arriving; count = characters so far
WRITE = "write"            # reply text streaming (the status line stays hidden)
TOOL = "tool"              # running a tool; detail = tool name
AGENTS = "agents"          # sub-agents running; detail = one summary of what each is doing
VERIFY = "verify"          # end-of-response checks (signature, AEAD, end of stream)
IDLE = "idle"              # nothing in progress; the status line is cleared

# (phase, detail, count) -> None
StatusCallback = Callable[[str, str, "int | None"], None]

# Friendlier names for attestation checks, shown as sub-steps; other checks show as "checking <name>".
ATTEST_STEP_LABELS = {
    "CPU attestation": "verifying CPU (SEV-SNP/TDX)",
    "Intel DCAP": "verifying CPU (Intel TDX via DCAP)",
    "NVIDIA GPU attestation (NRAS)": "verifying GPUs via NVIDIA NRAS",
    "GPUs in an accepted confidential mode": "checking the GPUs' confidential-computing mode",
    "code provenance (Sigstore)": "checking Sigstore release",
    "platform endorsements (Sigstore)": "checking Sigstore platform endorsements",
    "latest release": "checking the latest GitHub release",
    "attested keys": "checking the attested TLS and HPKE keys",
}


def attest_step_label(check_name: str) -> str:
    return ATTEST_STEP_LABELS.get(check_name, f"checking {check_name}")


class VerificationError(Exception):
    """Attestation, decryption or signature check failed. Always fatal for the request."""

    where: str  # set (only) by a few raisers to say where it happened; read with getattr and a default
    what: str  # set (only) when what failed was not a reply, e.g. a sub-agent's conversation summary
    checks: list  # set (only) by a failed attestation: its checks as far as they ran (Check)
    shown: bool  # set (only) by a failed re-attestation: True when on_renewed already showed it in full
    # set (only) by a failed attestation: the message without text taken from Intel's replies (DCAP), for the
    # model; read it with model_text()
    model_text: str


def model_text(e: BaseException) -> str:
    """What a tool result may say about an error: its `model_text` when it has one (a failed attestation, whose
    str() can quote, escaped, text from Intel's replies for the screen), else str(e)."""
    text = getattr(e, "model_text", None)
    return text if isinstance(text, str) else str(e)


class BackendError(Exception):
    """Transport or API error that is not a verification failure (HTTP 4xx/5xx, timeouts)."""


class EnclaveUnreachable(BackendError):
    """No enclave host for the model could be reached at all (every one refused, timed out or was blocked);
    nothing was sent. Not a verification failure: the next attestation tries every host again, from scratch.
    `timed_out` is True when every host failed by timing out, which points at a passing outage or a slow
    network rather than a firewall."""

    def __init__(self, message: str, *, timed_out: bool = False) -> None:
        super().__init__(message)
        self.timed_out = timed_out


class ChecksUnavailable(BackendError):
    """No enclave host for the model could be checked, because a third-party service its attestation needs
    (AMD's KDS, Intel's PCS, NVIDIA's NRAS, GitHub) did not answer, or still answered that it is down (HTTP 429
    or 5xx) after the retries. No check failed, so this is not a verification failure, but nothing was sent to
    any host either: a host that was not checked is never used. The next attestation starts over from scratch.
    `lead` says which service is down and that nothing was sent ("couldn't verify M: AMD's certificate service
    (kdsintf.amd.com) is not answering (HTTP 500), so nothing was sent"), in our own words only (nothing from a
    service's reply); str() adds that the next message tries again, for the REPL. `model_text` is the lead."""

    def __init__(self, lead: str) -> None:
        super().__init__(f"{lead}; your next message tries again.")
        self.lead = lead
        self.model_text = f"{lead}."


class TransportError(BackendError):
    """The request did not get through, for reasons that say nothing about the enclave: the network broke, a
    timeout passed before the reply's headers came, or the provider's front end answered 502/503/504 without
    EHBP sealing (busy, restarting). Nothing of a reply is ever used, so trust is not in question, and the
    request can be sent again: the backend retries it (TinfoilBackend.chat_stream) as long as nothing of the
    reply was handed out yet, and a sub-agent retries a reply that broke off half way (Agent._stream_reply).
    str() is plain words for the user; `detail` names the host and the low-level error, for --verbose.

    Never a VerificationError: a reply that HAS EHBP framing and fails to decrypt or authenticate, a TLS key
    other than the attested one, or a failed attestation are verification failures and stop the run."""

    def __init__(self, message: str, *, detail: str = "", status: int | None = None,
                 retry_after: float | None = None, attempts: int = 1) -> None:
        self.detail = detail
        self.status = status  # the HTTP status, when the front end answered one
        self.retry_after = retry_after  # seconds from a Retry-After header, already capped (retry_after_seconds)
        self.attempts = attempts  # how many times the request was sent before this was raised
        super().__init__(message)


# What a reply cut off by the network is called (ConnectionDropped): the plain words the user sees for it
CONNECTION_DROPPED = "the connection to the enclave dropped mid-reply"


class ConnectionDropped(TransportError):
    """The connection broke off while a reply was arriving (a network drop, a proxy cutting it). What arrived is
    discarded, never used, and the request can be sent again; the backend takes the session out of use first,
    so the resend attests the enclave again ("re-attesting <model> after the connection dropped mid-reply").
    A pooled connection found dead before the request can have reached the enclave is not this: it is replaced
    on the same session (TinfoilBackend._send_fresh). str() is CONNECTION_DROPPED; `detail` names the host and the
    error, for --verbose."""

    def __init__(self, detail: str = "") -> None:
        super().__init__(CONNECTION_DROPPED, detail=detail)


# the kinds of ProviderRefusal
QUOTA, AUTH, RATE_LIMIT = "quota", "auth", "rate_limit"


class ProviderRefusal(BackendError):
    """The provider answered, and its answer was no: the account is out of credit (QUOTA), the API key was
    rejected (AUTH), or requests are being rate limited (RATE_LIMIT). Unlike other backend errors this ends
    the whole turn, sub-agents included, and is shown to the user once, in plain words (refusal.py), instead
    of being handed back to the model. str() is the technical detail, for --verbose."""

    def __init__(self, kind: str, status: int, body: str = "", *, ehbp_authenticated: bool, detail: str = "",
                 attempts: int = 1, retry_after: float | None = None) -> None:
        self.kind = kind
        self.retry_after = retry_after  # seconds from a 429's Retry-After header, when it had a usable one
        self.status = status
        self.body = body  # an excerpt of the reply, secrets taken out
        self.ehbp_authenticated = ehbp_authenticated
        self.attempts = attempts  # how many times the request was sent (more than one for a retried 429)
        how = "EHBP-authenticated" if ehbp_authenticated else "not EHBP-authenticated"
        super().__init__(detail or f"HTTP {status} ({how})" + (f": {body}" if body else ""))


RETRY_AFTER_CAP = 60.0  # seconds: a longer Retry-After is waited out only this long
# Waits before a request that failed for a retryable reason (a 429, TransportError) is sent again, each one
# jittered (jittered()), so a request goes out at most len(RETRY_DELAYS) + 1 times. A Retry-After header, when
# the answer had a usable one, lengthens the wait if it asks for more (never shortens it; tinfoil.retry_delay).
RETRY_DELAYS = (1.0, 2.0, 4.0, 8.0, 16.0)
MAX_ATTEMPTS = len(RETRY_DELAYS) + 1  # sends of one reply at most, backend and agent retries together
RETRY_JITTER = 0.2  # each wait is drawn from +-20% around its RETRY_DELAYS figure


def jittered(delay: float) -> float:
    """A retry wait spread by +-RETRY_JITTER, so sub-agents that hit the same busy front end do not all come
    back at the same moment."""
    import random

    return delay * random.uniform(1 - RETRY_JITTER, 1 + RETRY_JITTER)  # noqa: S311 - a wait, not a secret


def retry_after_seconds(value: str | None, now: float | None = None) -> float | None:
    """The wait a Retry-After header asks for (seconds, or an HTTP date), at most RETRY_AFTER_CAP; None when it is
    missing or unreadable. The header is outside EHBP, so it only ever picks a wait between 0 and the cap."""
    if not value:
        return None
    value = value.strip()
    try:
        seconds = float(value)
    except ValueError:
        import email.utils
        import time

        try:
            when = email.utils.parsedate_to_datetime(value)
        except (TypeError, ValueError, IndexError, OverflowError):
            return None
        if when is None or when.tzinfo is None:
            return None
        seconds = when.timestamp() - (time.time() if now is None else now)
    if math.isnan(seconds):
        return None
    return min(max(seconds, 0.0), RETRY_AFTER_CAP)


def classify_refusal(status: int, body: str = "") -> str | None:
    """The ProviderRefusal kind for an HTTP status and reply body, or None for an ordinary error. An
    "insufficient_quota" code in the body means QUOTA whatever the status (some providers send it as a 429)."""
    from .. import jsondepth

    code = ""
    try:
        err = jsondepth.loads(body).get("error") if body else None
        if isinstance(err, dict):
            code = str(err.get("code") or err.get("type") or "")
    except (ValueError, AttributeError, RecursionError):
        pass
    if code == "insufficient_quota" or status == 402:
        return QUOTA
    if status in (401, 403):
        return AUTH
    if status == 429:
        return RATE_LIMIT
    return None


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""
    # passed, but with a warning the user should see (an older listed release, or a withdrawn one the user accepted)
    warn: bool = False


@dataclass
class ModelInfo:
    id: str
    provider: str  # e.g. "NEAR"
    context_length: int | None = None
    note: str = ""
    # where the model runs, e.g. "TDX, 8 NVIDIA GPUs"; before attestation only what was last seen
    platform: str = ""
    # True once this run has attested the model: platform and context_length then come from the
    # attestation and the attested enclave itself, not from a table
    attested: bool = False


@dataclass
class AttestationReport:
    backend: str
    model: str
    provider: str
    signing_address: str  # 0x-prefixed, lowercase
    checks: list[Check] = field(default_factory=list)
    limits: list[str] = field(default_factory=list)  # what this attestation does NOT prove, in plain words
    summary: list[str] = field(default_factory=list)  # extra banner lines (enclave, code release, keys)
    # structured facts for the per-turn session audit record: enclave_host, release, signing_address,
    # platform, gpus, attested_at (Unix time); cpu and gpu_model when known (the startup verdict names them).
    # Plain facts about the enclave, never keys or secrets.
    audit: dict = field(default_factory=dict)
    limits_line: str = ""  # the same in one short line, for the startup banner ("" when there is none)
    seconds: float | None = None  # how long the attestation took, when the backend timed it
    # inputs this attestation took from a cache rather than asking again, in plain words (GitHub's release
    # lists within their 10 minutes); never evidence or a verdict, which every attestation fetches and checks anew
    reused: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.checks) and all(c.ok for c in self.checks)


@dataclass
class Renewal:
    """A re-attestation that a request waited for before it was sent (the session's time was up, or it was taken
    out of use): told to Backend.on_renewed once it has passed or failed, after the reason line."""
    model: str
    reason: str  # the reason line's words, e.g. "because its attestation is 30 minutes old"
    seconds: float
    report: AttestationReport | None = None  # the passing attestation; None when it failed
    error: str = ""  # why it failed
    checks: list[Check] = field(default_factory=list)  # a failed attestation's checks, as far as they ran

    @property
    def ok(self) -> bool:
        return self.report is not None and self.report.ok


@dataclass
class ResponseVerification:
    # the response is authenticated by the attested key: AEAD under keys only the attested enclave can derive
    signature_ok: bool
    # the exact bytes sent and received are bound to the attested key (None = not checked); anything but True
    # makes the agent reject the reply
    byte_binding_ok: bool | None
    checks: list[Check] = field(default_factory=list)
    detail: str = ""
    # the backend's one-line description of what this response was verified against (host, release...),
    # captured with the response so a later session change cannot alter it
    summary: str = ""
    # non-empty when the enclave was accepted on a release other than the newest listed one (an older or
    # withdrawn one), for the audit record; the turn's ✓ line notes an older one dim
    release_grace: str = ""
    # non-empty when that release is a withdrawn one the user chose to continue with: the ✓ line is yellow then
    release_withdrawn: str = ""


@dataclass
class StreamEvent:
    kind: Literal["content", "reasoning", "tool_calls"]
    text: str
    # kind "tool_calls" only: [{"id", "name", "arguments" (JSON text)}], sent once the response is verified
    calls: list[dict] | None = None


class Backend(ABC):
    """One attested, end-to-end encrypted chat backend.

    Lifecycle: construct -> attest(model) -> chat_stream(...) any number of times -> close().
    """

    name: str = "abstract"
    # True if the backend passes OpenAI-style `tools` to the model and returns native tool calls;
    # otherwise the agent emulates tool calls in plain text.
    native_tools: bool = False
    # how far the token counts in last_usage can be trusted (usage.py): "verified" if they arrive inside
    # the authenticated response, "unverified" if they travel in plaintext beside it
    usage_provenance: str = "unverified"
    # True only if every streamed chunk is authenticated by the attested key before chat_stream yields it, so
    # a chunk can be acted on (spoken aloud, voice/speaker.py) as it arrives. False (the safe default): the
    # text is only authenticated once the whole response has been checked, after the stream ends.
    per_chunk_authenticated: bool = False
    # progress reports (see the phase constants above); None = nobody is listening
    on_status: StatusCallback | None = None
    # one-line notes worth keeping on screen (shown dim), such as an enclave host skipped during attestation;
    # None = nobody is listening
    on_note: Callable[[str], None] | None = None
    # told the outcome of each re-attestation a request waited for (Renewal), passed or failed, unless the
    # thread has an on_attested callback of its own (a sub-agent shows its re-attestations itself)
    on_renewed: Callable[[Renewal], None] | None = None

    # Sub-agents send requests from worker threads over the same attested session. The results of
    # "the last response" (its verification and token usage) and the progress callback are therefore
    # kept per thread, so concurrent requests never see each other's verification result.

    def __init__(self, *, reattest_every_request: bool = False) -> None:
        self.reattest_every_request = reattest_every_request

    def _thread_state(self) -> threading.local:
        tls = self.__dict__.get("_tls")
        if tls is None:
            tls = self.__dict__.setdefault("_tls", threading.local())
        return tls

    @property
    def last_usage(self) -> dict | None:
        """Token usage of this thread's last response as the server reported it, if it did."""
        return getattr(self._thread_state(), "usage", None)

    @last_usage.setter
    def last_usage(self, value: dict | None) -> None:
        self._thread_state().usage = value

    @property
    def last_finish_reason(self) -> str | None:
        """finish_reason of this thread's last verified response ("stop", "tool_calls", "length", ...), or None
        when the backend does not say. "length" means the reply hit max_tokens (Agent._stream_reply)."""
        return getattr(self._thread_state(), "finish_reason", None)

    @last_finish_reason.setter
    def last_finish_reason(self, value: str | None) -> None:
        self._thread_state().finish_reason = value

    def bind_thread_retry(self, callback: Callable[[BackendError, float, int], None] | None) -> None:
        """Call `callback(error, delay, attempt)` on this thread each time a request is about to be sent again
        after a retryable error (a 429, a busy front end, a network blip); None undoes it. Sub-agents use it to
        slow their batch down after a 429."""
        self._thread_state().on_retry = callback

    def share_attempts(self, failed: int) -> None:
        """Tell this thread's next chat_stream that `failed` sends of the same reply have already failed (a
        reply that broke off half way and is being sent again, Agent._stream_retrying): it then counts on from
        there, so the backend and the agent share one budget of MAX_ATTEMPTS sends between them, and the
        "attempt N of M" and "gave up after N attempts" figures are totals. Read (and reset) when that
        chat_stream starts."""
        self._thread_state().prior_failures = max(0, failed)

    def _take_prior_failures(self) -> int:
        tls = self._thread_state()
        n = getattr(tls, "prior_failures", 0)
        tls.prior_failures = 0
        return n

    @property
    def failed_sends(self) -> int:
        """How many sends of this thread's last chat_stream failed before it got through, counting those
        passed in with share_attempts (0 when the first send got through)."""
        return getattr(self._thread_state(), "failed_sends", 0)

    @failed_sends.setter
    def failed_sends(self, value: int) -> None:
        self._thread_state().failed_sends = value

    def _notify_retry(self, error: BackendError, delay: float, attempt: int) -> None:
        cb = getattr(self._thread_state(), "on_retry", None)
        if cb is not None:
            try:
                cb(error, delay, attempt)
            except Exception:  # noqa: BLE001 - a display hook must never affect the request
                pass

    @property
    def _last(self) -> ResponseVerification | None:
        """Verification result of this thread's most recent response (backends set it per request)."""
        return getattr(self._thread_state(), "last", None)

    @_last.setter
    def _last(self, value: ResponseVerification | None) -> None:
        self._thread_state().last = value

    @contextlib.contextmanager
    def _in_flight(self, response):
        """Register this thread's streaming response so abort_requests() can cut it off."""
        reg = self.__dict__.setdefault("_inflight", {})
        me = threading.current_thread()
        reg[me] = response
        try:
            if self._was_aborted():  # stopped between the check before sending and this registration
                raise BackendError("the request was cancelled")
            yield
        finally:
            if reg.get(me) is response:
                reg.pop(me, None)

    def abort_requests(self, threads: Iterable[threading.Thread]) -> None:
        """Stop these threads' requests for good (sub-agents being cancelled).

        Each thread gets a stop mark first. The mark is keyed by the thread object, so a later thread that
        happens to reuse an address or ident never inherits it, and it lasts as long as the thread: it
        wakes a backoff wait (a 429), and the thread never sends another request on this backend. A
        response the thread is reading is then cut off: the socket is shut down, so a blocked read returns
        at once. The request fails in its own thread, and _was_aborted() (the mark) lets the backend report
        that as a cancellation (BackendError) instead of a verification failure. Either way nothing from
        the reply is used."""
        reg = self.__dict__.get("_inflight", {})
        for thread in threads:
            self._stop_event(thread).set()  # before the cut, so the failing read already sees the mark
            response = reg.get(thread)
            if response is None:
                continue
            try:
                stream = response.extensions.get("network_stream")
                sock = stream.get_extra_info("socket") if stream is not None else None
                if isinstance(sock, socket.socket):
                    sock.shutdown(socket.SHUT_RDWR)
            except (OSError, AttributeError):
                pass

    def _stop_event(self, thread: threading.Thread | None = None) -> threading.Event:
        """The event abort_requests() sets for `thread` (default: this one). It is keyed by the thread
        object, not its ident, so a later thread that reuses the ident does not inherit the mark."""
        lock = self.__dict__.setdefault("_stop_lock", threading.Lock())
        with lock:
            events = self.__dict__.setdefault("_stop_events", weakref.WeakKeyDictionary())
            thread = thread or threading.current_thread()
            event = events.get(thread)
            if event is None:
                event = events[thread] = threading.Event()
            return event

    def _was_aborted(self) -> bool:
        """True if abort_requests() stopped this thread. Only this thread's own stop mark counts, so a real
        failure on a thread nobody stopped is never reported as a cancellation."""
        events = self.__dict__.get("_stop_events")
        event = events.get(threading.current_thread()) if events is not None else None
        return event is not None and event.is_set()

    def bind_thread_status(self, callback: StatusCallback | None) -> None:
        """Send this thread's progress reports to `callback` instead of on_status (None undoes it)."""
        self._thread_state().on_status = callback

    def bind_thread_note(self, callback: Callable[[str], None] | None) -> None:
        """Send this thread's notes to `callback` instead of on_note (None undoes it)."""
        self._thread_state().on_note = callback

    def _note(self, text: str) -> None:
        cb = getattr(self._thread_state(), "on_note", None) or self.on_note
        if cb is not None:
            try:
                cb(text)
            except Exception:  # noqa: BLE001 - a note on screen must never affect verification
                pass

    def bind_thread_attested(self, callback: Callable[[AttestationReport], None] | None) -> None:
        """Call `callback` with the report of every attestation this backend completes on this thread
        (re-attestations included); None undoes it."""
        self._thread_state().on_attested = callback

    def _notify_attested(self, report: AttestationReport) -> None:
        """Backends call this after each successful attestation."""
        cb = getattr(self._thread_state(), "on_attested", None)
        if cb is not None:
            cb(report)

    def _notify_renewed(self, renewal: Renewal) -> bool:
        """Tell on_renewed how a re-attestation ended; True if it was shown. A thread with its own on_attested
        (a sub-agent) shows its re-attestations itself, so it is not told twice. Showing it never affects the
        verification: a failing callback is ignored, and a failed renewal raises all the same."""
        if getattr(self._thread_state(), "on_attested", None) is not None or self.on_renewed is None:
            return False
        try:
            self.on_renewed(renewal)
        except Exception:  # noqa: BLE001 - a line on screen must never affect verification
            return False
        return True

    @abstractmethod
    def list_models(self) -> list[ModelInfo]:
        """Models this backend is willing to use (already filtered by the trust policy)."""

    @abstractmethod
    def attest(self, model: str, *, phase: str = ATTEST) -> AttestationReport:
        """Attest the enclave serving `model` with a fresh nonce and set up the session.

        Raises VerificationError if any check fails. Must be called before chat_stream.
        """

    @abstractmethod
    def chat_stream(
        self,
        messages: list[dict],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        tools: list[dict] | None = None,
        top_p: float | None = None,
        effort: str | None = None,
    ) -> Iterator[StreamEvent]:
        """Send plaintext chat messages (role/content dicts); yield decrypted events.

        temperature, top_p, max_tokens and effort ("low", "medium", "high", "off"; None = model default)
        are checked by sampling.check_sampling before anything is sent (ValueError if out of range);
        effort is mapped per model by sampling.reasoning_params.

        `tools` (OpenAI function schemas) is only passed to backends with native_tools; they
        yield the model's tool calls as one final "tool_calls" event after verification.

        The backend encrypts every message and rejects any plaintext or unauthenticated
        chunk. Some checks can only happen once the stream has ended (Tinfoil's [DONE] and
        finish_reason, which prove the reply was not cut short), and a failure there raises VerificationError
        from the generator. So text already yielded may belong to a reply that then fails, and callers must only act
        on the output (e.g. run tool calls) after the generator is exhausted without error.
        On Tinfoil every yielded chunk has already been authenticated as coming from the
        attested enclave; what can still fail afterwards is completeness. Any
        VerificationError drops the attested session, so the next call re-attests
        (fresh nonce) before sending anything.
        """

    @abstractmethod
    def last_verification(self) -> ResponseVerification | None:
        """Verification result of the most recent completed response."""

    def _status(self, phase: str, detail: str = "", count: int | None = None) -> None:
        cb = getattr(self._thread_state(), "on_status", None) or self.on_status
        if cb is not None:
            try:
                cb(phase, detail, count)
            except Exception:  # noqa: BLE001 - progress display must never affect verification
                pass

    def drop_session(self) -> None:  # noqa: B027 - optional hook, a no-op unless overridden
        """Forget the current attestation so the next request re-attests first."""

    def ensure_session(self) -> None:  # noqa: B027 - optional hook, a no-op unless overridden
        """Attest again now, in full, if the next request would attest first (the session was dropped after a
        failure, or is past its maximum age); raises like that attestation would (VerificationError,
        ChecksUnavailable, ...) and sends nothing. kept.py calls it before asking about kept sub-agents, so the
        question only comes once the enclave has been verified afresh. Default: nothing to do, the next request
        attests as it always does."""

    def start_over(self, model: str) -> None:  # noqa: B027 - optional hook, a no-op unless overridden
        """Make the next attestation of `model` try every host again, forgetting which ones failed earlier in
        this run (/attest, and after no host could be reached). Never relaxes a check."""

    def session_age(self) -> float | None:
        """Seconds since the live session was attested, or None when there is none or this backend does not
        keep the time."""
        return None

    def session_model(self) -> str | None:
        """The model the live session was attested for, or None when there is none (or the backend cannot say;
        then a session is never reused, see pool.ModelSessions.ready)."""
        return None

    def session_expired(self) -> bool:
        """True when the next request would attest first: no live session, or one past its maximum age."""
        return not getattr(self, "session_active", True)

    def clone(self) -> Backend:
        """A new, unattested backend with the same key and settings, sharing this one's HTTP client, for
        attesting and using another model in parallel (backends/pool.py). Close it before this one."""
        raise BackendError(f"the {self.name} backend cannot open a second attested session")

    def check_api_key(self) -> None:  # noqa: B027 - optional hook, a no-op unless overridden
        """After attest(): make one cheap authenticated request over the attested channel, so a rejected
        key fails now with a clear BackendError instead of at the first prompt. Default: nothing to do."""

    def attested_context_length(self, model: str) -> int | None:
        """The model's context window as reported over the attested channel, or None if not available."""
        return None

    def max_tokens_limit(self, model: str) -> int | None:
        """The largest max_tokens chat_stream() accepts for `model` (it raises ValueError above it), or None
        if the backend does not check. Callers validate against it before sending anything."""
        return None

    def describe_verification(self, v: ResponseVerification) -> str | None:
        """Per-response status line, or None for the agent's generic one."""
        return None

    def close(self) -> None:  # noqa: B027  # pragma: no cover - default no-op
        pass

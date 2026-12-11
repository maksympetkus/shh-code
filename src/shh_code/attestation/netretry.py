"""Short retries for the network fetches that attestation depends on.

Startup talks to several services before the first prompt: AMD's KDS, NVIDIA's NRAS and JWKS, Intel's
DCAP collateral (PCS), GitHub (or Tinfoil's GitHub proxy), the Sigstore TUF repository and the enclave's own
attestation endpoint. Any of them can drop a connection or answer 429/5xx for a moment, and a one-off
blip should not end the run. fetch() therefore tries a request up to three times, waiting 0.5 s and then
1.5 s, but only when no answer arrived at all (the connection could not be made) or the answer was
"busy" (429, 500, 502, 503, 504). Everything else is returned or raised after the first try: a 4xx other than 429 is
an answer, a reply that started and then broke off is suspicious, a TLS certificate that does not verify
is interference, and anything the caller then rejects (bad signature, wrong nonce, mismatched
measurement) is a verification failure that is never retried.

An enclave host is one of several, so a host that hung is not worth waiting on twice: with hung_after set,
a timeout, or a connection failure that took at least that long to come back (an HTTP proxy that waited on
the host before giving up), is raised after the first try and the caller moves on to the next host.
"""
from __future__ import annotations

import ssl
import threading
import time
from collections.abc import Callable

import httpx

DELAYS = (0.5, 1.5)  # waits between the three tries
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
# transport failures that mean "no answer at all"; a read that times out or breaks off after the server
# started answering is not in here on purpose
TRANSIENT_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout, httpx.ProxyError)

# A third-party collateral service (AMD KDS, Intel PCS and its certificate host, NVIDIA NRAS and its JWKS,
# GitHub and Tinfoil's GitHub proxy) that still answers one of these once fetch() has run out of tries is
# down or overloaded: the check that needed it could not be made, which is not the same as the check
# failing. A 500 is in here on purpose: when AMD's KDS answered 500 for every product and the CRL (December
# 2026) it said nothing about the enclave being checked. Any other status (a 4xx but 429) is an answer and
# stays a failure. Used only for those services, never for an enclave's own answers: the backend classifies
# the attestation fetch and inference replies itself (backends/tinfoil.py), and an enclave that answers 500
# stays a hard stop there.
UNAVAILABLE_STATUSES = frozenset({429, 500, 502, 503, 504})


class Unanswered:
    """Mixin for the errors of the services an attestation asks (GitHub, AMD KDS, NVIDIA NRAS, Intel PCS):
    `network` is True only when every failure behind the error was no answer or an unavailable one (no
    connection, a timeout, UNAVAILABLE_STATUSES), never a certificate that does not verify or a reply that is
    wrong. `service` names the service in plain words ("AMD's certificate service (kdsintf.amd.com)") and
    `detail` says in our own words what it did ("HTTP 500", "no answer in time"); both are only set with
    `network`. The backend reads them to treat the host as one it could not check: it moves on to the next
    host, which has to pass every check in full, and nothing is ever sent to a host that was not checked."""

    def __init__(self, *args: object, network: bool = False, service: str | None = None,
                 detail: str | None = None) -> None:
        super().__init__(*args)
        self.network = network
        self.service = service if network else None
        self.detail = detail if network else None


def unavailable(status: int) -> bool:
    """Whether a third-party collateral service's final HTTP status means it is down or busy (see
    UNAVAILABLE_STATUSES). Never asked about an enclave's own answer."""
    return status in UNAVAILABLE_STATUSES


def no_answer(e: BaseException) -> bool:
    """An httpx failure that is no answer at all (connect, timeout, a broken connection), not a certificate."""
    return isinstance(e, httpx.TransportError) and not certificate_failure(e)


sleep: Callable[[float], None] = time.sleep  # tests replace this
monotonic: Callable[[], float] = time.monotonic  # and this, to stand in for a host that hangs


def wait(seconds: float, event: threading.Event) -> bool:
    """Sleep like sleep(), but return as soon as `event` is set; True if it was set. When tests have
    replaced sleep(), that replacement is called instead, so they still see (and skip) the wait."""
    if sleep is time.sleep:
        return event.wait(seconds)
    sleep(seconds)
    return event.is_set()


def certificate_failure(e: BaseException) -> bool:
    """True if a TLS certificate check is somewhere in the exception's cause chain."""
    seen: set[int] = set()
    cur: BaseException | None = e
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, ssl.SSLCertVerificationError) or "CERTIFICATE_VERIFY_FAILED" in str(cur):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def fetch(send: Callable[[], httpx.Response], *, delays: tuple[float, ...] = DELAYS,
          retry_statuses: frozenset[int] = RETRY_STATUSES, hung_after: float | None = None) -> httpx.Response:
    """Call send() until it gives an answer worth acting on, at most len(delays) + 1 times.

    Returns the last response (which may still be a 429/5xx after the last try) or raises the last
    transient error; any other exception from send() propagates at once. With `hung_after`, a timeout or a
    transient error that took at least that many seconds is raised at once (the host hung: see above)."""
    for attempt in range(len(delays) + 1):
        last = attempt == len(delays)
        started = monotonic()
        try:
            r = send()
        except TRANSIENT_ERRORS as e:
            hung = hung_after is not None and (isinstance(e, httpx.TimeoutException)
                                               or monotonic() - started >= hung_after)
            if last or hung or certificate_failure(e):
                raise
        else:
            if last or r.status_code not in retry_statuses:
                return r
            r.close()
        sleep(delays[attempt])
    raise AssertionError("unreachable")  # pragma: no cover


def retry_call(fn: Callable[[], object], is_transient: Callable[[BaseException], bool], *,
               delays: tuple[float, ...] = DELAYS):
    """fetch() for calls that are not a single httpx request (the Sigstore trust-root refresh)."""
    for attempt in range(len(delays) + 1):
        try:
            return fn()
        except Exception as e:  # only transient failures are retried, the rest re-raised
            if attempt == len(delays) or not is_transient(e):
                raise
        sleep(delays[attempt])
    raise AssertionError("unreachable")  # pragma: no cover

"""One attested session per model for the whole run.

The main agent starts on one model; /model switches it to another, and sub-agents may run on a model
of their own. Each model is served by its own enclave, so each needs its own attestation. ModelSessions
hands out a Backend bound to a model, attesting that model's enclave (full strict chain, fresh nonce)
the first time it is asked for and reusing the session for the rest of the run.

Thread safety: a per-model lock means concurrent first requests for the same model attest once and all
get the same backend, while two different models attest in parallel. Each model's backend is its own
instance (a clone of the main one sharing its HTTP client), so per-thread last_usage/last_verification,
reattest_every_request and drop_session work exactly as on a single backend. Nothing is cached when
attestation fails: the error propagates and the next request for that model attests from scratch.
"""
from __future__ import annotations

import threading
from collections.abc import Callable

from .base import ATTEST, AttestationReport, Backend, ModelInfo, StatusCallback, VerificationError


class ModelSessions:
    def __init__(self, main: Backend, model: str, report: AttestationReport | None = None, *,
                 factory: Callable[[], Backend] | None = None) -> None:
        """`main` must already be attested for `model` (the startup attestation); it is the first entry.
        `factory` makes a fresh unattested backend (default: main.clone())."""
        self.main = main
        self._factory = factory or main.clone
        self._lock = threading.Lock()
        self._model_locks: dict[str, threading.Lock] = {}
        self._backends: dict[str, Backend] = {model: main}
        self._reports: dict[str, AttestationReport | None] = {model: report}

    def backend_for(self, model: str, *, phase: str = ATTEST,
                    on_new: Callable[[AttestationReport], None] | None = None,
                    on_status: StatusCallback | None = None,
                    on_note: Callable[[str], None] | None = None) -> Backend:
        """The attested backend for `model`, attesting its enclave first if this run has not yet. `on_new` is
        called with the report when this very call attested it (not when the session already existed).
        `on_status` receives the progress of that attestation: it is bound to the calling thread on the new
        backend before it attests, so a sub-agent's worker thread reports to the sub-agent's own status
        instead of the main one (which a clone inherits as on_status). The caller unbinds it when done.

        Raises VerificationError (attestation failed, model not allowed), BackendError (enclave unreachable,
        or a backend that cannot open a second session) - in every case nothing has been sent to the model."""
        with self._lock:
            b = self._backends.get(model)
            if b is not None:
                return b
            lock = self._model_locks.setdefault(model, threading.Lock())
        with lock:
            with self._lock:
                b = self._backends.get(model)
            if b is not None:
                return b  # another thread attested it while we waited
            b = self._factory()
            if on_status is not None:
                b.bind_thread_status(on_status)
            if on_note is not None:
                b.bind_thread_note(on_note)
            try:
                report = b.attest(model, phase=phase)
                if not report.ok:
                    raise VerificationError(f"attestation of {model} did not pass every check")
            except BaseException:
                b.close()
                raise
            with self._lock:
                self._backends[model] = b
                self._reports[model] = report
            if on_new is not None:
                on_new(report)
            return b

    def ready(self, model: str) -> tuple[Backend, bool]:
        """The model's backend with a live attested session, for callers about to rely on it (/model, /resume).

        Reuses this run's session for `model` while it is live and within its maximum age; attests now (full
        chain, fresh nonce) when there is none, it was dropped (a failed check, /attest) or it has expired.
        Returns (backend, attested_now). Reuse only skips the handshake: every reply is still verified
        strictly, and a request that finds the session expired by then attests again first. Raises as
        backend_for() does, with nothing sent to the model."""
        new: list[AttestationReport] = []
        b = self.backend_for(model, on_new=new.append)
        if new:
            return b, True
        if not b.session_expired() and b.session_model() == model:
            return b, False  # only a live session attested for this very model is reused
        report = b.attest(model)
        if not report.ok:
            raise VerificationError(f"attestation of {model} did not pass every check")
        return b, True

    def live(self, model: str) -> bool:
        """Whether ready(model) would reuse this run's session for `model` rather than attest now."""
        b = self.backend(model)
        return b is not None and not b.session_expired() and b.session_model() == model

    def attested(self) -> list[str]:
        """Models with an attested backend in this run, in the order they were attested."""
        with self._lock:
            return list(self._backends)

    def backend(self, model: str) -> Backend | None:
        """The model's backend if this run has attested it (its session may since have been dropped), else None."""
        with self._lock:
            return self._backends.get(model)

    def report(self, model: str) -> AttestationReport | None:
        """The model's latest attestation: its backend's last report (newer after a dropped session was
        attested again), else the one from when it was first attested."""
        with self._lock:
            b, first = self._backends.get(model), self._reports.get(model)
        latest = getattr(b, "last_report", None)
        if latest is not None and getattr(latest, "model", model) == model:
            return latest
        return first

    def context_length(self, model: str) -> int | None:
        """The attested enclave's own context length for `model`, if it is attested and says so."""
        with self._lock:
            b = self._backends.get(model)
        return b.attested_context_length(model) if b is not None else None

    def list_models(self) -> list[ModelInfo]:
        """The main backend's allowed models, each attested one carrying what its own backend attested."""
        with self._lock:
            backends = dict(self._backends)
        out = []
        for info in self.main.list_models():
            b = backends.get(info.id)
            if b is not None and b is not self.main:
                info = next((m for m in b.list_models() if m.id == info.id), info)
            out.append(info)
        return out

    def drop_all(self) -> None:
        """Make every model's next request re-attest first."""
        with self._lock:
            backends = list(self._backends.values())
        for b in backends:
            b.drop_session()

    def close(self) -> None:
        """Close every backend except the main one, which the caller closes (after this)."""
        with self._lock:
            extra = [b for b in self._backends.values() if b is not self.main]
            self._backends = {m: b for m, b in self._backends.items() if b is self.main}
        for b in extra:
            b.close()

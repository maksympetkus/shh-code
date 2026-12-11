"""/attest: attest the current model's enclave again now, and /attest status: what each attestation says.

/attest drops every attested session in the run's pool (backends/pool.py), so each model's next request
attests its enclave again with a fresh nonce, and then attests the current model at once and prints the
report the way startup does. Nothing about the trust policy changes: it is the same attestation that runs
at startup, after a verification failure and once a Tinfoil session reaches its maximum age.
"""
from __future__ import annotations

import time

from .agent import UNREACHABLE_NEXT
from .attestation.tinfoil import SESSION_TTL_SECONDS
from .backends.base import IDLE, BackendError, ChecksUnavailable, EnclaveUnreachable, VerificationError
from .ui import Bold, emph

USAGE = "usage: /attest [status]"


def _now() -> float:
    return time.time()


def max_age(backend) -> int | None:
    """Seconds an attestation is used for before the next request attests again, or None when the backend
    has no such limit (it would re-attest only after a failure, or before every request with
    --reattest-every-request)."""
    return SESSION_TTL_SECONDS if getattr(backend, "name", "") == "tinfoil" else None


def fmt_age(seconds: float) -> str:
    s = max(0, int(seconds))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m {s % 60:02d}s"
    return f"{s // 3600}h {s % 3600 // 60:02d}m"


def attest_command(rest: str, agent, ui, sessions, *, clock=None) -> None:
    words = rest.split()
    if words == ["status"]:
        attest_status(agent, ui, sessions, clock=clock)
        return
    if words:
        ui.warn(USAGE)
        return
    reattest(agent, ui, sessions)


def reattest(agent, ui, sessions) -> None:
    from .cli import print_attestation

    pool = getattr(sessions, "pool", None)
    model = getattr(agent, "model", None) or (sessions.meta.get("model") if sessions is not None else None)
    backend = agent.backend
    if pool is not None:
        others = [m for m in pool.attested() if m != model]
        pool.drop_all()
    else:
        others = []
        backend.drop_session()
    # from scratch also means every host: none is held back for having failed earlier in this run
    start_over = getattr(backend, "start_over", None)
    if start_over is not None:
        start_over(model)
    ui.info(f"Verifying the {model} enclave again from scratch…")
    try:
        report = backend.attest(model)
        if not report.ok:
            raise VerificationError(f"attestation of {model} did not pass every check")
    except VerificationError as e:
        backend.drop_session()
        ui.error(f"ATTESTATION FAILED: {e}. Nothing more is sent to {model} until its enclave passes every "
                 "check; your next message tries again from scratch.", wrap=True)
        return
    except ChecksUnavailable as e:  # a service the checks need is down: no check failed, nothing was sent
        ui.error(f"error: {e}", wrap=True)
        return
    except EnclaveUnreachable as e:
        ui.error(f"error: could not reach {model}: {e}", wrap=True)
        ui.warn(UNREACHABLE_NEXT)
        return
    except BackendError as e:
        ui.error(f"error: could not reach {model}: {e}. Your next message verifies the enclave first.", wrap=True)
        return
    except KeyboardInterrupt:
        ui.warn("Cancelled; your next message verifies the enclave first.")
        return
    finally:
        ui.set_status(IDLE)
    ui.paragraph(f"backend: {report.backend or backend.name}   model: {report.model}   provider: {report.provider}")
    print_attestation(ui, report)
    if report.signing_address:
        agent.signing_address = report.signing_address
    if agent.recorder is not None:
        agent.recorder.report = report
    if sessions is not None:
        sessions.report = report
    ui.success(emph(Bold("Attested"), f" {model} again."))
    if others:
        ui.paragraph(f"{', '.join(others)} will be attested again before {'its' if len(others) == 1 else 'their'} "
                     "next request.", "dim")


def attest_status(agent, ui, sessions, *, clock=None) -> None:
    pool = getattr(sessions, "pool", None)
    current = getattr(agent, "model", None)
    if pool is not None:
        entries = [(m, pool.backend(m), pool.report(m)) for m in pool.attested()]
    else:
        report = getattr(agent.backend, "last_report", None) or getattr(sessions, "report", None)
        entries = [(current, agent.backend, report)] if report is not None else []
    if not entries:
        ui.info("No model enclave has been attested in this run.")
        return
    now = (clock or _now)()
    ui.line("Attested enclaves (* current):")
    for model, backend, report in entries:
        audit = dict(getattr(report, "audit", None) or {})
        active = getattr(backend, "session_active", True)
        limit = max_age(backend) if backend is not None else None
        at = audit.get("attested_at")
        if not active:
            age = "session dropped, verified again before its next request"
        elif isinstance(at, (int, float)):
            age = f"attested {fmt_age(now - at)} ago"
            if limit is not None and now - at >= limit:
                age += " (past the maximum, verified again before its next request)"
        else:
            age = "attested (time not recorded)"
        platform = audit.get("platform") or "?"
        gpus = audit.get("gpus")
        if isinstance(gpus, int):
            platform += f" + {gpus} NVIDIA GPU{'' if gpus == 1 else 's'}" if gpus else ", no GPU"
        ui.paragraph(f"{'*' if model == current else ' '} {model}  {age}", hang="    ")
        ui.paragraph(f"release: {audit.get('release') or 'not recorded by this backend'}", indent="    ",
                     hang="      ")
        ui.paragraph(f"platform: {platform}   host: {audit.get('enclave_host') or '?'}", indent="    ", hang="      ")
    backend = agent.backend
    limit = max_age(backend)
    if limit is not None:
        ui.paragraph(f"An attestation is used for at most {limit // 60} minutes; after that, the next request "
                     "verifies the enclave again from scratch. /attest does it now.", "dim")
    else:
        ui.paragraph(f"The {getattr(backend, 'name', 'current')} backend has no maximum attestation age: it attests "
                     "again only after a verification failure, or before every request with --reattest-every-request. "
                     "/attest does it now.", "dim")

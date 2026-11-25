"""What the user is told when the provider refuses a request (backends.base.ProviderRefusal).

One short message per kind, shown once for the whole turn, after the session has been saved (or not): the
second line only claims the session is saved when it is. The technical detail (HTTP status, the reply body
and whether it was EHBP-authenticated) is added only with --verbose.
"""
from __future__ import annotations

from .backends.base import AUTH, QUOTA, RATE_LIMIT, ProviderRefusal


def _key_hint() -> str:
    from .keyfile import KEY_NAME, candidate_paths, key_source
    from .settings import display_path

    source = key_source(KEY_NAME)
    if source is None:
        place = display_path(candidate_paths(KEY_NAME)[0])
        return f"Set {KEY_NAME}, or put a valid key in {place}."
    if source.startswith("the "):  # the environment variable
        return f"The key came from {source}; set it to a valid key from the Tinfoil dashboard."
    return (f"The key came from {display_path(source)}; replace it with a valid key from the Tinfoil "
            f"dashboard (or set {KEY_NAME}, which is read first).")


AUTH_UNSEALED = ("Tinfoil rejected the request: the API key may be invalid or revoked, or the enclave may have "
                 "changed its keys. The next request attests the enclave again, so try once more; if it is "
                 "refused again, check the key.")
# under -p the process ends with the refusal, so the next attempt is a new run (which attests afresh)
AUTH_UNSEALED_ONESHOT = ("Tinfoil rejected the request: the API key may be invalid or revoked, or the enclave may "
                         "have changed its keys. Run it again, which attests the enclave afresh; if it is refused "
                         "again, check the key.")


def headline(e: ProviderRefusal, *, startup: bool = False, oneshot: bool = False) -> str:
    """The first line: what happened and what to do about it. startup=True for the key check right after the
    startup attestation, where a 401/403 can only be about the key; oneshot=True under -p."""
    if e.kind == QUOTA:
        return ("Your Tinfoil account is out of credit, so the request was turned down. Top it up on the "
                "Billing page of the Tinfoil dashboard.")
    if e.kind == AUTH:
        if not startup and not e.ehbp_authenticated:
            # mid-session and unsealed: the front end may have refused the key, or the enclave no longer
            # holds the HPKE key the request was sealed to (the backend has dropped the session)
            return AUTH_UNSEALED_ONESHOT if oneshot else AUTH_UNSEALED
        return f"Tinfoil rejected the API key: it is invalid or has been revoked. {_key_hint()}"
    if e.kind == RATE_LIMIT:
        tries = f" {e.attempts} times in a row" if e.attempts > 1 else ""
        return f"Tinfoil is rate limiting requests and turned this one down{tries}. Wait a minute, then try again."
    return "The provider refused the request."  # what it said is in the --verbose detail line only


def session_line(recorder, *, oneshot: bool) -> str:
    """The second line: whether the conversation is saved, and how to pick it up. Empty when saving is off."""
    if recorder is None:
        return ""
    if recorder.incognito:
        return "This is an incognito session, so nothing has been saved."
    if recorder.failed:
        return ""  # saving stopped earlier in the run, with its own warning
    if recorder.writer is None or not recorder.session_id:
        if oneshot:
            return "Nothing was saved, since no reply came back."
        return "Nothing is saved yet, since no reply came back; the conversation stays open here until you exit."
    from .sessions import CHAT_PROJECT

    resume = f"shh-code{' chat' if recorder.project == CHAT_PROJECT else ''} -r {recorder.session_id[:8]}"
    if oneshot:
        return f"Your session is saved; {resume} continues it."
    return f"Your session is saved, so you can carry on here, or later with {resume}."


def detail_line(e: ProviderRefusal) -> str:
    """--verbose only: the raw facts."""
    tries = f"; sent {e.attempts} times" if e.attempts > 1 else ""
    return f"detail: {e}{tries}"


def message_lines(e: ProviderRefusal, recorder, *, oneshot: bool, verbose: bool) -> list[str]:
    lines = [headline(e, oneshot=oneshot)]
    saved = session_line(recorder, oneshot=oneshot)
    if saved:
        lines.append(saved)
    if verbose:
        lines.append(detail_line(e))
    return lines

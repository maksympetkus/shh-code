"""Saved copies of the revocation lists and TCB data an attestation checks against (its collateral).

Covered: AMD's CRL per product (Milan, Genoa, Turin), and Intel's PCK CRLs (platform and processor CA), TDX TCB info
per FMSPC, TD QE identity and SGX root CA CRL. Each is signed by its issuer and carries its own validity window:
a CRL's thisUpdate..nextUpdate, the TCB info's and QE identity's issueDate..nextUpdate (seen: 47 days for AMD's
CRLs, 30 days for Intel's pieces). Within that window the issuer itself vouches for the copy, so a saved one is as
good as a fresh download, and a fresh download is not needed on every attestation.

How a piece is obtained (obtain()):

- The copies on hand are the one in memory, the one saved on disk and the snapshot that ships with shh-code
  (bundled_collateral.py). Each is checked again on every use exactly as a fresh download is (signature, issuer
  chain, pins, identity), never trusted for having been saved: the file on disk is untrusted. A copy that fails
  those checks is ignored (and replaced once a good one is fetched); see "A damaged copy" below. Of the copies that
  pass, the newest is used: the latest start of window, then the highest tcbEvaluationDataNumber.
- Inside its window the newest copy is used without a question. At most once a day per piece (REFRESH_SECONDS,
  counted from the last attempt, successful or not) a fresh copy is fetched as well; if it passes it replaces the
  saved one, and if the issuer does not answer nothing changes (a dim note at most). An answer that is wrong (a bad
  signature, a broken chain, a malformed body) is a hard stop, as it always was: that is not an issuer being down.
- Past its window, or with no copy at all, a fresh copy is fetched. If it passes and is inside its own window it is
  used and saved; if it is wrong, or out of its own window, that is a hard stop as before.
- Past its window with the issuer not answering (no connection, a timeout, or an answer netretry.unavailable() calls
  down), the user is asked (Stale.text and Stale.question): may the expired copy be used for this session? The
  question goes through the backend's question policy (backends/tinfoil.py WithdrawnPolicy.decide_stale), which
  --yes and auto mode never answer, and which says no without a terminal (-p, piped input) or on a thread that
  cannot reach the terminal. A yes holds for this piece for the rest of the run; a no is the issuer-down failure
  the caller already had (the host is not checked, nothing is sent: ChecksUnavailable).
- Revocation is never relaxed: a certificate on the list used is refused, whatever the list's age (the callers'
  checks, sevsnp.verify_chain and dcap.fetch_collateral).
- No rollback: a saved copy is never replaced by one whose window starts earlier, nor (TCB info, QE identity) by
  one with a lower tcbEvaluationDataNumber, so an older copy that is still inside its window cannot hide a newer
  revocation. A fresh download that is older than a copy already seen is not saved; when nothing newer is usable
  it is a hard stop.

A damaged copy: a saved file that does not parse, or a saved piece that fails its checks, is ignored with a dim
note and replaced by the next good download. That is never a hard stop. The checks a saved copy must pass are the
ones a download must pass, so ignoring a bad one can let nothing in that a download could not; what a hard stop
would add is a way for a stray write or a full disk to lock the user out. Someone who can write the file can only
delete copies, which brings back the issuer or the bundled snapshot, both fully checked (and with access to ~/.shh
they could read the keys anyway).

Storage: ~/.shh/state/collateral.json (under SHH_HOME when set; 0600 in a 0700 directory, written with a temp
file and a rename, never through a symlink, at most MAX_FILE_BYTES, each piece at most its fetch cap). It holds the
issuers' signed bytes (and Intel's issuer-chain header) and the time of the last fetch attempt per piece. It shows
that this install has attested AMD and Intel machines, and which Intel platform types (FMSPC), but nothing about
models, prompts or replies. Two processes saving at once merge under an flock (a saved copy is only ever replaced
by a newer one); when the lock cannot be had the save is skipped, as it is only a saving.

An --incognito or --sealed run neither reads nor writes the file: it uses the bundled snapshot and what it fetches
during the run, in memory. Once a run has switched the disk copy off it stays off for the process (like ghcache).
No setting turns any of this off or widens a window.
"""
from __future__ import annotations

import base64
import contextlib
import datetime as _dt
import json
import os
import re
import secrets
import stat
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

FILE_NAME = "collateral.json"
FORMAT = 1
REFRESH_SECONDS = 24 * 3600  # at most one fetch per piece per day while its copy is inside its window
MAX_FILE_BYTES = 4 << 20
MAX_CHAIN = 16 * 1024  # an Intel issuer-chain header (dcap.MAX_HEADER)
# the pieces this module keeps; anything else found in the file is dropped
KEY_RE = re.compile(r"\A(?:amd-crl/(?:Milan|Genoa|Turin)|intel-tcb/[0-9a-f]{12}|intel-qe-identity"
                    r"|intel-pck-crl/(?:platform|processor)|intel-root-crl)\Z")
MAX_KEYS = 64
LOCK_TRIES = 40
LOCK_WAIT = 0.025


@dataclass(frozen=True)
class Copy:
    """One piece exactly as its issuer sent it: the body, and for Intel's pieces the issuer-chain header."""
    body: bytes
    chain: str = ""


@dataclass(frozen=True)
class Checked:
    """A copy that passed every check but its window, with that window (Unix times) and, for Intel's TCB info and
    QE identity, its tcbEvaluationDataNumber."""
    start: float
    end: float
    evaluation: int | None = None
    value: Any = None  # whatever the caller's check parsed, handed back to it

    def rank(self) -> tuple[float, int]:
        return self.start, -1 if self.evaluation is None else self.evaluation

    def older_than(self, other: Checked) -> bool:
        """Whether replacing `other` with this would be a rollback (see the module docstring)."""
        if self.start < other.start:
            return True
        return self.evaluation is not None and other.evaluation is not None and self.evaluation < other.evaluation


@dataclass(frozen=True)
class Stale:
    """An expired piece whose issuer is not answering: what the user is asked about."""
    key: str  # "amd-crl/Milan"
    lead: str  # "AMD's revocation list for this enclave's chips (Milan)"
    issuer: str  # "AMD"
    risk: str  # "a chip revoked since then wouldn't be caught"
    noun: str  # "list" or "copy", for the question
    expired: float  # the window's end
    now: float
    service: str | None = None
    detail: str | None = None

    @property
    def text(self) -> str:
        return (f"{self.lead} expired {ago(self.now - self.expired)} and {self.issuer} isn't answering; "
                f"{self.risk}.")

    @property
    def question(self) -> str:
        return f"Use the old {self.noun} for this session?"

    @property
    def short(self) -> str:
        """One line for the check list, the audit record and /attest."""
        day = _dt.datetime.fromtimestamp(self.expired, _dt.UTC).strftime("%Y-%m-%d")
        return f"{self.lead}, expired {day}, used at the user's answer while {self.issuer} wasn't answering"


def ago(seconds: float) -> str:
    """'3 days ago', 'a day ago', '5 hours ago', 'just now'."""
    days = int(seconds // 86400)
    if days >= 2:
        return f"{days} days ago"
    if days == 1:
        return "a day ago"
    hours = int(seconds // 3600)
    if hours >= 2:
        return f"{hours} hours ago"
    return "an hour ago" if hours == 1 else "just now"


@dataclass
class _Disk:
    items: dict[str, Copy] = field(default_factory=dict)
    attempts: dict[str, float] = field(default_factory=dict)


_lock = threading.RLock()
_key_locks: dict[str, threading.Lock] = {}
_mem: dict[str, Copy] = {}  # the newest good copy of each piece seen in this process
_attempts: dict[str, float] = {}  # the last fetch attempt per piece, this process
_path: Path | None = None  # the disk copy; None: memory only
_disk_off = False  # an incognito run switched the disk copy off for the rest of the process
bundled: Callable[[], dict[str, Copy]] | None = None  # the shipped snapshot; tests replace it


def reset() -> None:
    """Forget everything (tests)."""
    global _path, _disk_off, bundled
    with _lock:
        _mem.clear()
        _attempts.clear()
        _key_locks.clear()
        _path = None
        _disk_off = False
        bundled = None


def default_path() -> Path:
    from ..paths import state_dir

    return state_dir() / FILE_NAME


def enable(*, disk: bool, path: Path | None = None) -> None:
    """Keep copies on disk from now on (disk=True), or never touch the disk again in this process (disk=False:
    --incognito, --sealed). Called by every backend that attests."""
    global _path, _disk_off
    with _lock:
        if not disk:
            _disk_off = True
            _path = None
        elif not _disk_off:
            _path = path or default_path()


def disk_path() -> Path | None:
    with _lock:
        return _path


def _snapshot() -> dict[str, Copy]:
    if bundled is not None:
        return bundled()
    from . import bundled_collateral

    return {k: Copy(base64.b64decode(b), c) for k, (b, c) in bundled_collateral.SNAPSHOT.items()}


# ---------------------------------------------------------------- the file

def _read_disk(path: Path, cap_of: Callable[[str], int]) -> tuple[_Disk, str]:
    """What the file holds (well-formed entries only) and a note when something in it was dropped ("" if not).
    Never raises: a missing, unreadable or damaged file is an empty one."""
    out = _Disk()
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except FileNotFoundError:
        return out, ""
    except OSError:
        return out, f"the saved attestation data in {path} could not be read and was ignored"
    try:
        st = os.fstat(fd)
        getuid = getattr(os, "getuid", None)
        if not stat.S_ISREG(st.st_mode) or (getuid is not None and st.st_uid != getuid()) \
                or st.st_size > MAX_FILE_BYTES:
            return out, f"the saved attestation data in {path} was ignored (not a regular file of yours, or too big)"
        raw = os.read(fd, MAX_FILE_BYTES + 1)
    finally:
        os.close(fd)
    try:
        data = json.loads(raw)
        if not isinstance(data, dict) or data.get("version") != FORMAT:
            raise ValueError
        items, attempts = data.get("items", {}), data.get("attempts", {})
        if not isinstance(items, dict) or not isinstance(attempts, dict):
            raise ValueError
    except ValueError:
        return out, f"the saved attestation data in {path} is damaged and was ignored"
    dropped = False
    for key, entry in list(items.items())[:MAX_KEYS]:
        try:
            if not KEY_RE.match(key) or not isinstance(entry, dict):
                raise ValueError
            body = base64.b64decode(str(entry["body"]), validate=True)
            chain = entry.get("chain", "")
            if not body or len(body) > cap_of(key) or not isinstance(chain, str) or len(chain) > MAX_CHAIN:
                raise ValueError
            out.items[key] = Copy(body, chain)
        except (ValueError, KeyError, TypeError):
            dropped = True
    for key, at in attempts.items():
        if isinstance(key, str) and KEY_RE.match(key) and isinstance(at, (int, float)) and not isinstance(at, bool) \
                and 0 < at < 1e11:
            out.attempts[key] = float(at)
    return out, (f"part of the saved attestation data in {path} is damaged and was ignored" if dropped else "")


def _write_disk(path: Path, disk: _Disk) -> None:
    from ..paths import make_private_dir

    data = {"version": FORMAT,
            "items": {k: {"body": base64.b64encode(c.body).decode("ascii"), **({"chain": c.chain} if c.chain else {})}
                      for k, c in sorted(disk.items.items())},
            "attempts": {k: v for k, v in sorted(disk.attempts.items())}}
    raw = json.dumps(data, indent=1).encode() + b"\n"
    if len(raw) > MAX_FILE_BYTES:
        return  # never reached with the pieces kept here; a cache that would not fit is simply not saved
    make_private_dir(path.parent)
    tmp = path.parent / f".{path.name}.{secrets.token_hex(6)}.tmp"
    fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        try:
            os.write(fd, raw)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


@contextlib.contextmanager
def _file_lock(path: Path) -> Iterator[bool]:
    """An exclusive flock next to the file for one read-merge-write; yields False when it cannot be had."""
    if fcntl is None:
        yield True
        return
    from ..paths import make_private_dir

    lock = path.parent / f".{path.name}.lock"
    try:
        make_private_dir(lock.parent)
        fd = os.open(lock, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
    except OSError:
        yield False
        return
    try:
        st = os.fstat(fd)
        getuid = getattr(os, "getuid", None)
        if not stat.S_ISREG(st.st_mode) or (getuid is not None and st.st_uid != getuid()):
            yield False
            return
        for attempt in range(LOCK_TRIES):
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if attempt + 1 == LOCK_TRIES:
                    yield False
                    return
                time.sleep(LOCK_WAIT)
        yield True
    finally:
        os.close(fd)


# ---------------------------------------------------------------- obtaining a piece

@dataclass
class Got:
    """What obtain() hands back: the copy used, its checked form, and `stale` when it is an expired copy the user
    allowed for this session."""
    copy: Copy
    checked: Checked
    stale: Stale | None = None


def _key_lock(key: str) -> threading.Lock:
    with _lock:
        return _key_locks.setdefault(key, threading.Lock())


def _try(check: Callable[[Copy], Checked], copy: Copy) -> Checked | None:
    try:
        return check(copy)
    except Exception:  # noqa: BLE001 - a copy that fails any check is not used; the reason does not matter here
        return None


def obtain(key: str, *, what: str, now: float, fetch: Callable[[], Copy], check: Callable[[Copy], Checked],
           window: Callable[[Checked], None], cap: int, stale: Callable[[float, BaseException], Stale],
           ask: Callable[[Stale], bool] | None, error: Callable[[str], Exception],
           note: Callable[[str], None] | None = None) -> Got:
    """The piece `key` for an attestation at time `now` (see the module docstring for the rules).

    what: the piece in words ("AMD CRL", "TCB info"). fetch(): a fresh copy from the issuer; raises on failure,
    with `network` True (netretry.Unanswered) when the issuer did not answer or answered that it is down.
    check(copy): every check but the window (raises if one fails). window(checked): the caller's own window check,
    raising its usual error for a fresh copy that is out of its window. cap: the largest body kept. stale(end, err):
    the question's wording for an expired copy, given the fetch error. ask(stale): the user's answer, None when
    there is no one to ask. error(text): the exception for a hard stop of this piece. note(text): a dim note (a
    skipped refresh, a damaged saved copy)."""
    def tell(text: str) -> None:
        if note is not None and text:
            with contextlib.suppress(Exception):
                note(text)

    with _key_lock(key):
        with _lock:
            path = _path
            mem = _mem.get(key)
            last = _attempts.get(key)
        disk = _Disk()
        if path is not None:
            disk, problem = _read_disk(path, lambda _k: cap)
            tell(problem)
            last = max(filter(None, (last, disk.attempts.get(key))), default=None)
        best: tuple[Copy, Checked] | None = None
        candidates = [("memory", mem), ("saved", disk.items.get(key)), ("bundled", _snapshot().get(key))]
        for origin, copy in candidates:
            if copy is None or len(copy.body) > cap:
                continue
            checked = _try(check, copy)
            if checked is None:
                if origin == "saved":
                    tell(f"the saved copy of the {what} did not pass its checks and was ignored")
                continue
            if checked.start > now:  # dated in the future: never usable now (this machine's clock may be behind)
                continue
            if best is None or checked.rank() > best[1].rank():
                best = (copy, checked)

        inside = best is not None and now < best[1].end
        if best is not None and inside and last is not None and 0 <= now - last < REFRESH_SECONDS:
            _remember(key, best[0])
            return Got(best[0], best[1])

        _record_attempt(key, now)
        try:
            fresh = fetch()
        except Exception as e:
            if not getattr(e, "network", False):
                raise  # a wrong answer, or one we cannot tell from a wrong one: as before, a hard stop
            if best is not None and inside:
                tell(f"couldn't refresh the {what} ({getattr(e, 'detail', None) or 'no answer'}); the saved copy "
                     "is still within its validity window")
                _remember(key, best[0])
                return Got(best[0], best[1])
            if best is None:
                raise
            question = stale(best[1].end, e)
            if ask is None or not ask(question):
                raise
            return Got(best[0], best[1], question)
        if len(fresh.body) > cap:
            raise error(f"the {what} is larger than the {cap:,} byte limit")
        checked = check(fresh)  # a wrong answer raises: a hard stop, inside the window or not
        if best is not None and checked.older_than(best[1]):
            if inside:  # an older copy than one already seen (a lagging mirror, or a replay): keep ours
                tell(f"the issuer sent an older {what} than the one saved; kept the saved one")
                _remember(key, best[0])
                return Got(best[0], best[1])
            raise error(f"the issuer sent an older {what} than one this install has already seen, and that one "
                        "has expired; refusing to go back to it")
        window(checked)  # out of its own window: the caller's usual hard stop
        _remember(key, fresh)
        _save(key, fresh, check)
        return Got(fresh, checked)


def _remember(key: str, copy: Copy) -> None:
    with _lock:
        _mem[key] = copy


def _record_attempt(key: str, now: float) -> None:
    with _lock:
        _attempts[key] = now
        path = _path
    if path is None:
        return
    with contextlib.suppress(OSError), _file_lock(path) as locked:
        if not locked:
            return
        disk, _ = _read_disk(path, lambda _k: MAX_FILE_BYTES)
        disk.attempts[key] = max(now, disk.attempts.get(key, 0.0))
        _write_disk(path, disk)


def _save(key: str, copy: Copy, check: Callable[[Copy], Checked]) -> None:
    """Save `copy` (checked, inside its window) unless the file meanwhile holds a newer one (another process)."""
    with _lock:
        path = _path
    if path is None:
        return
    with contextlib.suppress(OSError), _file_lock(path) as locked:
        if not locked:
            return
        disk, _ = _read_disk(path, lambda _k: MAX_FILE_BYTES)
        have = disk.items.get(key)
        if have is not None and have != copy:
            mine, theirs = _try(check, copy), _try(check, have)
            if mine is None or (theirs is not None and mine.older_than(theirs)):
                return
        disk.items[key] = copy
        _write_disk(path, disk)

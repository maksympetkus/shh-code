"""A short-lived cache of api.github.com release lookups, shared by every backend in the process.

GitHub allows 60 unauthenticated API requests an hour per IP address, and every attestation asks about the
enclave's release and the platform's (provenance.py): the latest release, or a model repository's whole release
list, and the cvmimage release list, which is two pages long. A session with sub-agents, a /model switch, the
outbound scrub's model and a re-attestation every 30 minutes used that up, and Tinfoil's GitHub proxy cannot
stand in for a model repository's release list, so attestation then failed closed. This module keeps what
GitHub answered so the same question is not asked again too soon.

What is cached is the input, never a verdict: the release list or "latest" reply GitHub gave, keyed by the request
path. Every attestation still verifies the enclave's Sigstore bundle, digest, measurements, config and floors
against it. A reply is reused without asking GitHub only while it is younger than TTL_SECONDS (10 minutes). After
that it is revalidated with its ETag (If-None-Match): GitHub answers 304 when nothing changed, and the reply counts
as freshly read. (Measured on 2026-11-19: for unauthenticated requests a 304 still counts against the limit, so
revalidation saves bandwidth, not quota; the TTL is what saves requests.) So a release the provider withdraws can
look listed for at most TTL_SECONDS after it was withdrawn. The other way round, a release missing from cached
replies (perhaps published after they were read) is never judged withdrawn on them: the attestation reads the
lookups again, from GitHub or confirmed by it, first (fresh_since, used in attestation/tinfoil.py). Only
api.github.com replies are cached; Tinfoil's proxy is asked every time.

The cache is off until enable() is called (the Tinfoil backend and the websearch enclave do). It is kept in memory
for the process and, unless the run is --incognito or --sealed, in ~/.shh/state/github_cache.json (0600, written
atomically, never through a symlink) so the next run benefits too. An incognito or sealed run neither reads nor
writes that file, and once one has switched the disk copy off it stays off for the rest of the process. An entry
dated in the future (a clock that went back) is dropped when read, so it can never turn fresh once the clock
catches up, and each body is stored with its sha256, an entry whose body no longer matches being dropped too. A
damaged file is ignored and replaced; it is only a cache.

Two runs that start at once (two terminals, or a sandbox and the Mac behind one address) would both miss the
cache and both ask GitHub. A fetch of a missing or stale reply therefore runs under fetching(key): an exclusive
flock on a small lock file for that request path next to the cache file (0600, opened without following a
symlink, refused unless it is a regular file of ours). The process that waited for it looks in the cache again
before asking GitHub. The lock is only a saving, never a condition: after LOCK_TIMEOUT seconds, or when the lock
file cannot be made, the fetch goes ahead without it. Threads of one process already share a fetch (url_lock).
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import stat
import tempfile
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from .. import jsondepth

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

TTL_SECONDS = 600  # how long a reply is reused without asking GitHub; also the withdrawal-detection delay
FILE_NAME = "github_cache.json"
KEEP_SECONDS = 7 * 24 * 3600  # entries older than this are dropped from the file (their ETag is rarely still good)
MAX_FILE_BYTES = 8 << 20
CLOCK_SLACK = 5.0  # seconds an entry may be dated ahead of the clock (another process's clock read)
LOCK_TIMEOUT = 3.0  # seconds to wait for another process's fetch of the same reply before fetching anyway
LOCK_WAIT = 0.05


@dataclass
class Entry:
    etag: str | None
    body: bytes
    fetched_at: float  # wall-clock time GitHub last answered for it (200, or 304 on revalidation)


_lock = threading.RLock()
_mem: dict[str, Entry] = {}
_url_locks: dict[str, threading.Lock] = {}
_enabled = False
_path: Path | None = None  # the disk copy; None: memory only
_disk_off = False  # an incognito run switched the disk copy off for the rest of the process
_local = threading.local()  # per thread: fresh_since bound, and how many lookups the cache answered
clock = time.time


def default_path() -> Path:
    from ..paths import state_dir

    return state_dir() / FILE_NAME


def enable(*, disk: bool = True, path: Path | None = None) -> None:
    """Cache release lookups from now on, in memory, and on disk unless disk=False (--incognito, --sealed)."""
    global _enabled, _path, _disk_off
    with _lock:
        _enabled = True
        if not disk:
            _disk_off = True
            _path = None
        elif not _disk_off:
            _path = path or default_path()


def enabled() -> bool:
    return _enabled


def reset() -> None:
    """Forget everything and switch the cache off (tests)."""
    global _enabled, _path, _disk_off
    with _lock:
        _mem.clear()
        _url_locks.clear()
        _enabled = False
        _path = None
        _disk_off = False
    _local.__dict__.clear()


def url_lock(key: str) -> threading.Lock:
    """One lock per request path, so threads attesting at once ask GitHub once and share the reply."""
    with _lock:
        return _url_locks.setdefault(key, threading.Lock())


def hits() -> int:
    """How many lookups on this thread the cache answered without asking GitHub."""
    return getattr(_local, "hits", 0)


@contextlib.contextmanager
def fresh_since(t: float) -> Iterator[None]:
    """Within the block, reuse only replies GitHub gave (or confirmed with a 304) at or after t."""
    old = getattr(_local, "since", None)
    _local.since = t if old is None else max(old, t)
    try:
        yield
    finally:
        _local.since = old


def get(key: str) -> tuple[Entry | None, bool]:
    """The entry for key (None when there is none) and whether it may be reused without asking GitHub."""
    if not _enabled:
        return None, False
    with _lock:
        e = _mem.get(key)
        if e is not None and _future(e):
            del _mem[key]
            e = None
        if (e is None or not _usable(e)) and _path is not None:
            disk = _read(_path).get(key)
            if disk is not None and (e is None or disk.fetched_at > e.fetched_at):
                _mem[key] = e = disk
    if e is None:
        return None, False
    ok = _usable(e)
    if ok:
        _local.hits = hits() + 1
    return e, ok


def lock_path(key: str) -> Path | None:
    """The lock file for fetching key, beside the cache file; None when there is no disk copy."""
    path = _path
    if path is None:
        return None
    return path.parent / f".{FILE_NAME}.{hashlib.sha256(key.encode()).hexdigest()[:16]}.lock"


@contextlib.contextmanager
def fetching(key: str) -> Iterator[bool]:
    """Hold the cross-process lock for fetching key (see the module docstring). Yields whether it is held: False
    when there is no disk copy, the lock file is unusable, or another process kept it for LOCK_TIMEOUT."""
    lock = lock_path(key) if _enabled else None
    fd = _acquire(lock) if lock is not None and fcntl is not None else None
    try:
        yield fd is not None
    finally:
        if fd is not None:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)


def _acquire(lock: Path) -> int | None:
    from ..paths import make_private_dir

    try:
        make_private_dir(lock.parent)
        fd = os.open(lock, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        getuid = getattr(os, "getuid", None)
        if not stat.S_ISREG(st.st_mode) or (getuid is not None and st.st_uid != getuid()):
            raise OSError("not a regular file of ours")
        deadline = time.monotonic() + LOCK_TIMEOUT
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return fd
            except OSError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(LOCK_WAIT)
    except OSError:
        os.close(fd)
        return None


def _future(e: Entry) -> bool:
    """Dated ahead of the clock (it went back, or another process's clock is ahead): never kept, so the entry
    cannot become fresh later, once the clock reaches its date."""
    return e.fetched_at > clock() + CLOCK_SLACK


def _digest(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def _usable(e: Entry) -> bool:
    now = clock()
    since = getattr(_local, "since", None)
    if since is not None and e.fetched_at < since:
        return False
    return e.fetched_at <= now + CLOCK_SLACK and now - e.fetched_at < TTL_SECONDS


def store(key: str, etag: str | None, body: bytes) -> None:
    """Keep GitHub's 200 reply for key."""
    if _enabled:
        _put(key, Entry(etag, body, clock()))


def confirmed(key: str, e: Entry) -> None:
    """GitHub answered 304 for key: the entry is as good as freshly read."""
    if _enabled:
        _put(key, Entry(e.etag, e.body, clock()))


def _put(key: str, e: Entry) -> None:
    with _lock:
        _mem[key] = e
        if _path is not None:
            try:
                _write(_path, key, e)
            except OSError:
                pass  # only a cache: the next run asks GitHub again


def _read(path: Path) -> dict[str, Entry]:
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        return {}
    try:
        st = os.fstat(fd)
        getuid = getattr(os, "getuid", None)
        if not stat.S_ISREG(st.st_mode) or (getuid is not None and st.st_uid != getuid()) \
                or st.st_size > MAX_FILE_BYTES:
            return {}
        raw = os.read(fd, MAX_FILE_BYTES + 1)
    except OSError:
        return {}
    finally:
        os.close(fd)
    try:
        data = jsondepth.loads(raw)
        if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("entries"), dict):
            return {}
        out = {}
        for key, v in data["entries"].items():
            etag, body, at, digest = v.get("etag"), v.get("body"), v.get("fetched_at"), v.get("sha256")
            if isinstance(key, str) and isinstance(body, str) and isinstance(at, (int, float)) \
                    and (etag is None or isinstance(etag, str)):
                e = Entry(etag, body.encode(), float(at))
                # a 304 confirms the ETag, not the body kept beside it, so the body has to be the one the ETag
                # was stored with. This catches a damaged or hand-edited body; someone with our uid who rewrites
                # both the body and its hash is not stopped by it (and is outside the threat model)
                if digest == _digest(e.body) and not _future(e):
                    out[key] = e
        return out
    except (ValueError, AttributeError, TypeError, RecursionError):  # incl. jsondepth.TooDeep: start empty
        return {}


def _write(path: Path, key: str, e: Entry) -> None:
    entries = _read(path)
    entries[key] = e
    now = clock()
    entries = {k: v for k, v in entries.items() if now - v.fetched_at < KEEP_SECONDS and not _future(v)}
    data = json.dumps({"version": 1, "entries": {
        k: {"etag": v.etag, "fetched_at": v.fetched_at, "body": v.body.decode(), "sha256": _digest(v.body)}
        for k, v in entries.items()}}, separators=(",", ":")).encode()
    if len(data) > MAX_FILE_BYTES:
        return
    from ..paths import make_private_dir

    make_private_dir(path.parent)
    fd, tmp = tempfile.mkstemp(prefix=".github_cache.", dir=path.parent)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise

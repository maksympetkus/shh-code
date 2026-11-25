"""The highest release of each repo this installation has seen an enclave run, so an enclave can never go back.

Every release that is still in the provider's release list is acceptable (attestation/tinfoil.py, user decision
2026-11-19), so nothing there stops an enclave from being moved back to an older, still listed release. To stop
that, the highest release tag that an enclave passed a full attestation on is kept as a floor per repository
and release line, and an enclave below it is refused. The floor only ever rises. It is the release seen in use,
not the newest one listed: a newer release appearing in the list never raises it, so it cannot refuse a release
merely because something newer exists.

It is always kept in memory for the life of the process. Unless the run is incognito it is also kept in
~/.shh/state/release_floors.json (under SHH_HOME when set; 0600, in a 0700
directory), so a rollback is also caught across runs. Deleting that file resets the floors (the built-in floors
in builtin_floors.py still hold). An --incognito or --sealed run reads that file (persist(write=False)), so an
earlier run's floors still hold, but never writes it: what it verifies stays in memory.

The file also carries `first_seen` (when each tag was first seen here). No check reads it; it is merged and
written back unchanged.

Release lines (2026-11-13): some repos tag variants of one release with semver build metadata, e.g.
tinfoilsh/confidential-deepseek-v4-1-flash publishes v0.0.10+b200, v0.0.10+b300 and v0.0.10+b300-throughput
next to plain v0.0.4. The suffix names a hardware or build variant, so each suffix is its own release line and
no suffix is a line too. Floors and every version comparison stay within one line: a tag of
one line never satisfies, raises or lowers another line's floor. Prerelease tags (v1.0.0-rc1) are still refused.

Only the plain line lives in release_floors.json ("floors" repo -> tag, and its tags' "first_seen"), a layout kept
fixed so that a program rewriting it with only the keys it knows loses nothing. The suffixed lines' floors and
first-seen times live in a sibling file, release_floors.lines.json ({"version": 1, "floors": {repo: {suffix: tag}},
"first_seen": {repo: {tag: time}}}). The sibling is held to the same rules as the main file: written under the same
lock, 0600, never through a symlink, by a temp file and a rename, and a damaged one fails the attestation that
reads it. A release_floors.json that still carries "variant_floors" (written by the commit that introduced release
lines) is read as before and moved into the sibling at the next write.

Every change is a read-merge-write under an exclusive flock on a lock file next to the state
(.release_floors.json.lock), so two shh-code processes attesting at once cannot drop each other's floors: each
merges what is on disk at that moment (per repo, keeping the higher floor and the earlier first-seen time) and
writes the result with a temp file and a rename. Readers take no lock, since the rename is atomic. If the lock
is still held after LOCK_TRIES x LOCK_WAIT (5 s; a holder keeps it for one small read and write), nothing is
written and the change fails with RollbackError, as a failed save does, so the attestation that wanted it fails
closed and no floor on disk is touched, let alone lowered.
"""
from __future__ import annotations

import json
import math
import os
import re
import secrets
import stat
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

FILE_NAME = "release_floors.json"
LINES_FILE_NAME = "release_floors.lines.json"  # the suffixed release lines; see the module docstring
_VERSION_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*-)?v?(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
                         r"(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?\Z")
LINE_MAX = 40  # longest build-metadata suffix accepted; Tinfoil's are like "b200" or "b300-throughput"


class RollbackError(ValueError):
    pass


class BelowFloor(RollbackError):
    """An enclave release older than the highest release of its line already seen in use here (check())."""

    def __init__(self, message: str, repo: str, tag: str, have: str) -> None:
        super().__init__(message)
        self.repo, self.tag, self.have = repo, tag, have


def parse(tag: str) -> tuple[tuple[int, int, int], str]:
    """((major, minor, patch), line) of a release tag such as v0.0.7, platform-v0.1.1 or v0.0.10+b200. The line
    is the build-metadata suffix ("b200"), or "" when there is none."""
    m = _VERSION_RE.match(tag if isinstance(tag, str) else "")
    if not m or len(m.group(4) or "") > LINE_MAX:
        raise RollbackError(f"unrecognised release tag format {str(tag)[:60]!r} (expected vX.Y.Z or vX.Y.Z+BUILD), "
                            "so it cannot be checked against older releases; update shh-code")
    return (int(m.group(1)), int(m.group(2)), int(m.group(3))), m.group(4) or ""


def version(tag: str) -> tuple[int, int, int]:
    """(major, minor, patch) of a release tag. Only compare it with tags of the same line (see line())."""
    return parse(tag)[0]


def line(tag: str) -> str:
    """The release line of a tag: its build-metadata suffix ("b200" for v0.0.10+b200), "" for none."""
    return parse(tag)[1]


def same_line(a: str, b: str) -> bool:
    """Whether two tags belong to one release line (False if either is not a recognised tag)."""
    try:
        return line(a) == line(b)
    except RollbackError:
        return False


def _key(repo: str, tag: str) -> tuple[str, str]:
    return repo, line(tag)


def default_path() -> Path:
    from ..paths import state_dir

    return state_dir() / FILE_NAME


_lock = threading.Lock()
_floors: dict[tuple[str, str], str] = {}  # (repo, line) -> highest verified tag of that line, this process
_seen: dict[str, dict[str, float]] = {}  # repo -> {latest tag -> Unix time first seen here}, this process
LOCK_TRIES = 200
LOCK_WAIT = 0.025  # seconds; LOCK_TRIES x LOCK_WAIT = 5 s before a change gives up (see the module docstring)
SEEN_PER_REPO = 8  # first-seen times kept per repo (the highest tags); older ones no longer matter
_path: Path | None = None  # where floors are read from and persisted; None while nothing may be read or written
_writable = True  # False: _path is only read (--sealed)


def reset() -> None:
    """Forget everything (tests)."""
    global _path, _writable
    with _lock:
        _floors.clear()
        _seen.clear()
        _path = None
        _writable = True


def _open_json(path: Path, what: str):
    """The parsed JSON in `path` (None if there is no such file). Never follows a symlink; the file must be a
    regular file owned by you. Unparsable JSON raises RollbackError naming the file as corrupt."""
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except FileNotFoundError:
        return None
    except OSError as e:
        raise RollbackError(f"cannot read the {what} in {path} ({e.strerror})") from None
    try:
        st = os.fstat(fd)
        getuid = getattr(os, "getuid", None)
        if not stat.S_ISREG(st.st_mode) or (getuid is not None and st.st_uid != getuid()):
            raise RollbackError(f"{path} is not a regular file owned by you")
        raw = os.read(fd, 1 << 20)
    finally:
        os.close(fd)
    try:
        return json.loads(raw)
    except ValueError:
        raise RollbackError(f"the {what} in {path} are corrupt; delete the file to start again") from None


def lines_path(path: Path) -> Path:
    """The sibling file that holds the suffixed release lines of the floors file `path`."""
    return path.with_name(path.name[:-5] + ".lines.json" if path.name.endswith(".json") else path.name + ".lines")


def _read(path: Path) -> tuple[dict[tuple[str, str], str], dict[str, dict[str, float]], bool]:
    """The floors and first-seen times in `path` and its sibling lines file, and whether `path` still carries
    the "variant_floors" key that is to move into the sibling. Corrupt floors in either file raise; corrupt
    first_seen entries are dropped."""
    out: dict[tuple[str, str], str] = {}
    seen: dict[str, dict[str, float]] = {}
    legacy = False
    data = _open_json(path, "release floors")
    if data is not None:
        try:
            floors = data["floors"]
            variants = data.get("variant_floors", {})
            if data.get("version") != 1 or not isinstance(floors, dict) or not isinstance(variants, dict):
                raise ValueError
            for repo, tag in floors.items():
                if not isinstance(repo, str) or not isinstance(tag, str) or line(tag) != "":
                    raise ValueError
                out[(repo, "")] = tag
            _read_lines(variants, out)
        except (ValueError, KeyError, TypeError, AttributeError):
            raise RollbackError(f"the release floors in {path} are corrupt; delete the file to start again") from None
        legacy = "variant_floors" in data
        seen = _valid_seen(data.get("first_seen"))
    side = lines_path(path)
    data = _open_json(side, "release-line floors")
    if data is not None:
        try:
            if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("floors"), dict):
                raise ValueError
            _read_lines(data["floors"], out)
        except (ValueError, KeyError, TypeError):
            raise RollbackError(f"the release-line floors in {side} are corrupt; delete the file to start "
                                "again") from None
        _merge_seen(seen, _valid_seen(data.get("first_seen")))
    return out, seen, legacy


def _read_lines(variants, out: dict[tuple[str, str], str]) -> None:
    """Add repo -> {suffix -> tag} floors to `out`, keeping the higher one if `out` already has the line; raises
    ValueError on anything malformed. Each entry must sit under its own suffix: a tag filed under another line is
    not a floor of it."""
    if not isinstance(variants, dict):
        raise ValueError
    for repo, lines in variants.items():
        if not isinstance(repo, str) or not isinstance(lines, dict):
            raise ValueError
        for suffix, tag in lines.items():
            if not isinstance(suffix, str) or not isinstance(tag, str) or not suffix or line(tag) != suffix:
                raise ValueError
            _merge(out, {(repo, suffix): tag})


def _valid_seen(raw) -> dict[str, dict[str, float]]:
    """The well-formed first-seen entries of `raw`; anything else is left out (never trusted, never fatal)."""
    out: dict[str, dict[str, float]] = {}
    if not isinstance(raw, dict):
        return out
    for repo, tags in raw.items():
        if not isinstance(repo, str) or not isinstance(tags, dict):
            continue
        for tag, at in tags.items():
            if not isinstance(tag, str) or isinstance(at, bool) or not isinstance(at, (int, float)) \
                    or not math.isfinite(at) or at <= 0:
                continue
            try:
                version(tag)
            except RollbackError:
                continue
            out.setdefault(repo, {})[tag] = float(at)
    return out


def _write(path: Path, floors: dict[tuple[str, str], str], seen: dict[str, dict[str, float]]) -> None:
    """Write the plain line to `path` and the suffixed lines to its sibling (only when there are any, or the
    sibling already exists). The sibling goes first, so a crash between the two never leaves a suffixed floor
    in neither file."""
    plain_seen = {repo: {t: at for t, at in tags.items() if not line(t)} for repo, tags in seen.items()}
    line_seen = {repo: {t: at for t, at in tags.items() if line(t)} for repo, tags in seen.items()}
    variants: dict[str, dict[str, str]] = {}
    for (repo, ln), tag in floors.items():
        if ln:
            variants.setdefault(repo, {})[ln] = tag
    side = lines_path(path)
    line_seen = {repo: tags for repo, tags in line_seen.items() if tags}
    if variants or line_seen or os.path.lexists(side):
        _write_json(side, {"version": 1, "floors": variants, "first_seen": line_seen})
    _write_json(path, {"version": 1, "floors": {repo: tag for (repo, ln), tag in floors.items() if not ln},
                       "first_seen": {repo: tags for repo, tags in plain_seen.items() if tags}})


def _write_json(path: Path, data: dict) -> None:
    from ..paths import make_private_dir

    make_private_dir(path.parent)
    tmp = path.parent / f".{path.name}.{secrets.token_hex(6)}.tmp"
    fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        try:
            os.write(fd, json.dumps(data, indent=1, sort_keys=True).encode() + b"\n")
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)  # a failed write leaves no temporary file behind
        except OSError:
            pass
        raise
    _fsync_dir(path.parent)


def _fsync_dir(directory: Path) -> None:
    """Make the rename itself durable (best effort: some platforms cannot open or sync a directory)."""
    try:
        fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _merge(into: dict[tuple[str, str], str], other: dict[tuple[str, str], str]) -> None:
    """Keep the higher floor per (repo, line); keys always name the tag's own line, so versions compare within it."""
    for key, tag in other.items():
        if key not in into or version(tag) > version(into[key]):
            into[key] = tag


def _merge_seen(into: dict[str, dict[str, float]], other: dict[str, dict[str, float]]) -> None:
    """Keep the earlier time for every tag (a first-seen time never moves later), then only the highest tags."""
    for repo, tags in other.items():
        have = into.setdefault(repo, {})
        for tag, at in tags.items():
            if tag not in have or at < have[tag]:
                have[tag] = at
    for repo, have in into.items():
        by_line: dict[str, list[str]] = {}
        for t in have:
            by_line.setdefault(line(t), []).append(t)
        if any(len(tags) > SEEN_PER_REPO for tags in by_line.values()):  # the highest tags of each line
            keep = {t for tags in by_line.values() for t in sorted(tags, key=version, reverse=True)[:SEEN_PER_REPO]}
            into[repo] = {t: at for t, at in have.items() if t in keep}


def _load() -> bool:
    """Merge what is on disk into this process's state (callers hold _lock). True when the file in use still
    carries "variant_floors", which the next write moves into the sibling lines file."""
    if _path is None:
        return False
    floors, seen, legacy = _read(_path)
    _merge(_floors, floors)
    _merge_seen(_seen, seen)
    return legacy


@contextmanager
def _changing() -> Iterator[None]:
    """Hold the cross-process lock for one read-merge-write (callers hold _lock). Only taken when this process
    writes the file: a read-only run (--incognito, --sealed) or one with no file at all needs none."""
    if _path is None or not _writable or fcntl is None:
        yield
        return
    from ..paths import make_private_dir

    lock = _path.parent / f".{FILE_NAME}.lock"
    try:
        make_private_dir(lock.parent)
        fd = os.open(lock, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
    except OSError as e:
        # the same words as a failed save: a lock file that cannot be made means the file cannot be written
        raise RollbackError(f"cannot save the release floors to {_path} ({e.strerror or e}); fix that "
                            "file or its directory, or run with --incognito") from None
    try:
        st = os.fstat(fd)
        getuid = getattr(os, "getuid", None)
        if not stat.S_ISREG(st.st_mode) or (getuid is not None and st.st_uid != getuid()):
            raise RollbackError(f"{lock} is not a regular file owned by you")
        for attempt in range(LOCK_TRIES):
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if attempt + 1 == LOCK_TRIES:
                    raise RollbackError(f"the release floors in {_path} are locked by another shh-code "
                                        "process; nothing was changed, try again in a moment") from None
                time.sleep(LOCK_WAIT)
        yield  # closing the descriptor below releases the flock
    finally:
        os.close(fd)


def _save() -> None:
    """Write this process's state atomically (callers hold _lock and _changing() and have just called _load)."""
    if _path is None or not _writable:
        return
    try:
        _write(_path, _floors, _seen)
    except OSError as e:
        raise RollbackError(f"cannot save the release floors to {_path} ({e.strerror or e}); fix that "
                            "file or its directory, or run with --incognito") from None


def persist(path: Path | None = None, *, write: bool = True) -> None:
    """Keep floors on disk from now on. What an earlier run recorded is read at the next check, so a damaged
    file fails that attestation with a clear message. write=False (--incognito, --sealed) only reads the file:
    the floors this run adds stay in memory."""
    global _path, _writable
    with _lock:
        _path = path or default_path()
        _writable = write


def floor(repo: str, release_line: str = "") -> str | None:
    """The highest verified tag of one release line of repo ("" = tags without a build suffix)."""
    with _lock:
        if _load() and _writable:
            with _changing():  # move "variant_floors" out of the main file, whose layout stays fixed
                if _load():
                    _save()
        return _floors.get((repo, release_line))


def check(repo: str, tag: str) -> None:
    """Refuse an enclave release older than the highest release of its line already seen in use for this repo.
    Only the floor of tag's own line counts: another line's floor neither refuses nor admits it."""
    have = floor(repo, line(tag))
    if have is not None and version(tag) < version(have):
        raise BelowFloor(f"this enclave runs {tag}, but an enclave was already seen running {have} of {repo}, "
                         "which is newer; refusing the rollback", repo, tag, have)


def record(repo: str, tag: str) -> None:
    """Raise the floor of tag's release line to tag after a full attestation passed (never lowers it)."""
    key = _key(repo, tag)
    with _lock, _changing():
        legacy = _load()  # under the file lock, so what another process recorded meanwhile is merged, not lost
        before = dict(_floors)
        _merge(_floors, {key: tag})
        if _floors != before or legacy:
            _save()

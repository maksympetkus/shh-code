"""Encrypted, append-only session storage.

Sessions live under ~/.shh/sessions (SHH_HOME/sessions when SHH_HOME is set),
one directory per project and one file per session:

    sessions/<project-hash>/<session-id>.vcs
    sessions/chat/<session-id>.vcs          chat mode (`shh-code chat`), not tied to any directory

The project hash is the first 32 hex digits of SHA-256(realpath(project dir)). Directories are
0700 and files 0600; files are created with O_CREAT|O_EXCL|O_NOFOLLOW, symlinks are refused and
files or directories owned by another user are rejected.

File format (version 1)
-----------------------
Header, unencrypted and free of content, titles or timestamps:

    MAGIC (8 bytes, b"VCSESS\\r\\n") | version (u8 = 2) | params_len (u16 BE) | params (canonical JSON)
    | key check value (16 bytes) | header MAC (32 bytes)

`params` is {"kdf": "none"} for sessions encrypted under the per-install key file, or
{"kdf": "scrypt", "n": .., "r": .., "p": .., "salt": <first 16 hex of SHA-256(salt)>} for sessions
encrypted under a passphrase. The salt itself stays in the keys directory (see below).

Keys: the 32-byte master key is either the per-install random key in
~/.shh/keys/session_key (64 hex digits, 0600, created on first use) or
scrypt(passphrase, per-install salt). From the master key HKDF-SHA256 derives
  * the key check value: HMAC(HKDF(master, "kcv"), "shh-code session key check")[:16]; it tells a
    wrong key or passphrase apart from tampering and says nothing about the key itself;
  * per session: an AES-256-GCM key (info = session id + "aead") and a header MAC key
    (info = session id + "header"). The header MAC covers magic, version, params and the session id
    (not the check value, so a damaged check value with an intact MAC is reported as corruption).

After the header comes an append-only log of records, each `u32 BE length | nonce (12) | ciphertext+tag`.
Every record is AES-256-GCM with a fresh random 96-bit nonce and

    AAD = MAGIC | version | len(session id) | session id | record index (u64 BE) | SHA-256(header bytes)

so records cannot be reordered, dropped from the middle, moved to another session or kept under a swapped
header. Record payloads are JSON objects with a "type" (see RECORD_TYPES); record 0 is always "meta".
A "message" record with "continues": true holds text that was added to the previous user message (the
agent merges a new prompt into an unanswered one so roles keep alternating); loading appends it there.
A "compaction" record ({"summary_message": message, "kept": [messages], "kept_saved": n, "replaced": n,
"model", "verified", "time"}) replaces everything loaded so far: the history to resume becomes the summary
message followed by the kept messages, and later records append to that. "kept_saved" says how many of the
kept messages were already saved before it, so a printed transcript does not show them twice. A
"memory" record ({"action": "add" | "update" | "delete", "id", "scope", "source", "time"}; no memory text)
notes a change to the saved memories (memory.py), for /audit. A
"model_switch" record ({"from", "to", "backend", "attestation", "time"}) says the conversation moved to
another model; the loaded meta["model"] is the model in use at the end (meta["started_model"] keeps the
first one when they differ). A "kept_agent" record either keeps a sub-agent that was stopped mid-task
({"action": "keep", "agent": {...}}: its conversation after the system prompt, todo list, tools used, files read and
changed, kind, label, model, settings, original prompt and the parent's Agent call id; see kept.py), replacing an
earlier one with the same id, or drops one ({"action": "drop", "id", "why"}); LoadedSession.kept holds those still
kept at the end, oldest first. Timestamps are stored as UTC ISO strings ("2026-10-07T12:03:00Z") and shown
in local time with the UTC offset (display_time).

A writer holds an exclusive flock on its file for as long as it is open; readers take a shared one,
retry for a moment and then raise SessionBusy, so a busy session is never reported as corrupt.

Loading never skips a complete record: an AEAD failure, a bad length, a missing record in the middle
or trailing bytes that fail authentication raise SessionCorrupt naming the record index. A writer whose
append fails part way (a full disk, say) cuts the file back to where the record began, so normally no
partial record is left; a crash or kill in the middle of a write can still leave one at the end. Such an
incomplete last record (fewer than four length bytes, or a valid length with fewer bytes after it) cannot
be decrypted, so loading keeps every complete, authenticated record before it and reports the dropped
bytes in `LoadedSession.warning` (never silently); resuming (open_append) then cuts those bytes off under
the writer's lock before appending. This gives an attacker nothing new: cutting the file exactly at a
record boundary (dropping the newest records) cannot be detected anyway, since nothing records how many
records there should be.

Passphrase mode
---------------
`SessionStore(passphrase=...)` or `store.set_passphrase(...)` turns it on (the CLI only does this from
`shh-code sessions --set-passphrase`); the SHH_CODE_SESSION_PASSPHRASE environment variable only
unlocks it once it is set up and is ignored otherwise (setting one up needs at least 8 characters). The
first time, a random salt, the scrypt parameters and the key check value are written to
~/.shh/keys/session_salt (JSON, 0600); while that file exists every new session is written under the
passphrase and creating one without the passphrase raises
PassphraseRequired. A passphrase that does not match the stored check value raises WrongPassphrase.
Changing the passphrase is not supported (it would mean re-encrypting every session); sessions written
under the key file before the passphrase was set stay readable for as long as the key file exists.
Deleting session_salt turns passphrase mode off and makes the passphrase sessions unreadable.

Neither keys nor the passphrase are ever printed or logged; the key (hex) and passphrase are handed to
keyfile.remember_secret so the tools scrub them. Writers refuse records with secret-looking keys and
replace known secret strings (loaded API keys, the cache secret/salt, extra ones the caller passes) with
"[redacted]" before encrypting.
"""
from __future__ import annotations

import datetime as _dt
import errno
import hashlib
import hmac
import json
import os
import re
import secrets
import stat
import struct
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

MAGIC = b"VCSESS\r\n"
# 2: the HKDF and key-check labels below. A version 1 file was written under other labels by a pre-release
# build and is refused with SessionTooOld, before any key is tried.
VERSION = 2
SUFFIX = ".vcs"
KEY_NAME = "session_key"
SALT_NAME = "session_salt"
PASSPHRASE_ENV = "SHH_CODE_SESSION_PASSPHRASE"
KEY_BYTES = 32
SALT_BYTES = 16
KCV_BYTES = 16
SALT_VERSION = 2  # of the passphrase setup file; 1 was a pre-release build's, under other labels
MAC_BYTES = 32
NONCE_BYTES = 12
TAG_BYTES = 16
MAX_RECORD = 64 * 1024 * 1024
MAX_PARAMS = 1024
DEFAULT_SCRYPT = (2 ** 15, 8, 1)
_HKDF_PREFIX = b"shh-code/session/v1/"  # HKDF info prefix of the per-session keys
_KCV_TEXT = b"shh-code session key check"  # what the key check value is an HMAC of
_ID_RE = re.compile(r"^[0-9a-f]{16}$")
_PREFIX_RE = re.compile(r"^[0-9a-f]{1,16}$")

RECORD_TYPES = ("meta", "message", "subagent_summary", "usage", "audit", "rename", "todos", "compaction",
                "model_switch", "memory", "kept_agent")
MESSAGE_ROLES = ("system", "user", "assistant", "tool")
# dict keys a record must never carry, at any depth
_FORBIDDEN_KEY_RE = re.compile(
    r"api[_-]?key|cache[_-]?(secret|salt)|session[_-]?key|passphrase|authorization|secret[_-]?key|private[_-]?key",
    re.IGNORECASE)
REDACTED = "[redacted]"
_MIN_SECRET = 8
_READ_LOCK_TRIES = 10
_READ_LOCK_WAIT = 0.02  # seconds between tries
_NEW_LOCK_TRIES = 25  # a writer locking a file it just created waits out readers' brief shared locks
_NEW_FILE_GRACE = 30  # seconds: an empty session file younger than this is being created, not corrupt
MIN_PASSPHRASE = 8  # for setting one up; unlocking takes whatever was set


# ------------------------------------------------------------------ errors

class SessionError(RuntimeError):
    """Base class. Messages never contain keys, passphrases or session content."""


class SessionCorrupt(SessionError):
    """The file was damaged or tampered with (or a crash cut an append short)."""

    def __init__(self, message: str, *, index: int | None = None, path: Path | None = None):
        self.index = index
        self.path = path
        where = f" at record {index}" if index is not None else ""
        name = f"session {path.stem}" if path else "session"
        super().__init__(f"{name} is corrupt{where}: {message}")


class SessionTooOld(SessionCorrupt):
    """A session file in a format this version cannot read (a pre-release build's)."""

    def __init__(self, path: Path | None = None):
        self.index = None
        self.path = path
        name = f"session {path.stem}" if path else "this session"
        SessionError.__init__(self, f"{name} was written by an earlier version of shh-code and can't be opened")


class WrongKey(SessionError):
    """The session was written under a different key than the one available."""


class WrongPassphrase(WrongKey):
    """The passphrase does not match the one the session (or the install) was set up with."""


class PassphraseRequired(SessionError):
    """Passphrase mode is on (or the session needs one) but no passphrase was given."""


class SessionNotFound(SessionError):
    pass


class AmbiguousSession(SessionError):
    pass


class SessionBusy(SessionError):
    """Another process is appending to this session."""


class SessionAborted(SessionNotFound):
    """An empty session file: its creation was cut off (a kill or crash) before anything was written. Not
    damage and not tampering; listings skip such a file and remove it when nobody holds it."""


class SessionSecretError(SessionError):
    """A record carried a field that looks like a secret; nothing was written."""


class SessionStorageError(SessionError):
    """A directory or key file is unsafe (symlink, wrong owner, wrong type, unreadable)."""


# ------------------------------------------------------------------ paths

def default_data_dir() -> Path:
    from .paths import sessions_dir

    return sessions_dir()


def default_config_dir() -> Path:
    """Where the session key and passphrase salt live (~/.shh/keys)."""
    from .paths import keys_dir

    return keys_dir()


# The bucket of chat-mode sessions (`shh-code chat`). It stands in for a project directory wherever one is
# passed, but it is not a path (a NUL byte cannot be in one), so no directory can ever map to it, and its
# bucket name is not 32 hex digits, so no project's hash can be it either.
CHAT_PROJECT = "\0chat"
CHAT_BUCKET = "chat"


def project_hash(project: str | os.PathLike) -> str:
    """Name of a project's bucket: the first 32 hex digits of SHA-256(realpath), or "chat" for CHAT_PROJECT."""
    if isinstance(project, str) and project == CHAT_PROJECT:
        return CHAT_BUCKET
    return hashlib.sha256(os.path.realpath(os.fspath(project)).encode("utf-8", "surrogateescape")).hexdigest()[:32]


# ------------------------------------------------------------------ file-system helpers

def _nofollow() -> int:
    return getattr(os, "O_NOFOLLOW", 0)


def _check_owner(path: Path, st: os.stat_result) -> None:
    getuid = getattr(os, "getuid", None)
    if getuid is not None and st.st_uid != getuid():
        raise SessionStorageError(f"{path} is owned by another user (uid {st.st_uid})")


def _ensure_private_dir(d: Path) -> None:
    """Create `d` (and parents) and make sure it is our own 0700 directory, not a symlink."""
    from .paths import make_private_dir

    make_private_dir(d)  # missing parents (~/.shh itself) are made 0700 too
    st = os.lstat(d)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise SessionStorageError(f"{d} is not a plain directory (symlinks are refused)")
    _check_owner(d, st)
    if stat.S_IMODE(st.st_mode) != 0o700:
        os.chmod(d, 0o700)


def _fsync_dir(d: Path) -> None:
    try:
        fd = os.open(d, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def open_failure(e: OSError) -> str:
    """Why an open with O_NOFOLLOW failed: the OS's reason, and for a symlink (ELOOP; EMLINK on the BSDs) that
    symlinks are refused, rather than tacking that onto a plain "Permission denied"."""
    why = e.strerror or str(e)
    return f"{why} (it is a symlink, and symlinks are refused)" if e.errno in (errno.ELOOP, errno.EMLINK) else why


def _open_private(path: Path, flags: int) -> tuple[int, os.stat_result]:
    """Open an existing file without following symlinks; check type and owner, tighten loose perms."""
    try:
        fd = os.open(path, flags | _nofollow())
    except FileNotFoundError:
        raise
    except OSError as e:
        raise SessionStorageError(f"cannot open {path}: {open_failure(e)}") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise SessionStorageError(f"{path} is not a regular file")
        _check_owner(path, st)
        if stat.S_IMODE(st.st_mode) & 0o077:
            os.fchmod(fd, 0o600)
    except BaseException:
        os.close(fd)
        raise
    return fd, st


def _read_all(fd: int) -> bytes:
    chunks: list[bytes] = []
    while True:
        b = os.read(fd, 1 << 20)
        if not b:
            return b"".join(chunks)
        chunks.append(b)


def _pread_all(fd: int) -> bytes:
    chunks: list[bytes] = []
    pos = 0
    while True:
        b = os.pread(fd, 1 << 20, pos)
        if not b:
            return b"".join(chunks)
        chunks.append(b)
        pos += len(b)


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        n = os.write(fd, view)
        view = view[n:]


def _create_secret_file(path: Path, content: bytes) -> None:
    """Atomically create `path` with `content` (0600) unless it exists; a concurrent creator wins cleanly."""
    _ensure_private_dir(path.parent)
    tmp = path.parent / f".{path.name}.{secrets.token_hex(8)}.tmp"
    fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY | _nofollow(), 0o600)
    try:
        try:
            _write_all(fd, content)
            os.fsync(fd)
        finally:
            os.close(fd)
    except BaseException:  # a full disk (ENOSPC) or the like: leave no empty or partial temporary file
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    try:
        os.link(tmp, path)
    except FileExistsError:
        pass
    except OSError:
        # no hard links here (some network or FUSE file systems): create the file itself exclusively
        # instead, so a file a concurrent first run made in the meantime is kept (and then loaded), never
        # replaced. A reader may see it before it is complete, which reports it as corrupt, not a silent swap.
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | _nofollow(), 0o600)
        except FileExistsError:
            pass
        else:
            try:
                _write_all(fd, content)
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        os.unlink(tmp)
    _fsync_dir(path.parent)


def _read_secret_file(path: Path, limit: int = 4096) -> bytes:
    """Read a small secret file. Unlike session files, loose permissions are an error, not fixed silently."""
    try:
        fd = os.open(path, os.O_RDONLY | _nofollow())
    except FileNotFoundError:
        raise
    except OSError as e:
        raise SessionStorageError(f"cannot read {path}: {open_failure(e)}") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise SessionStorageError(f"{path} is not a regular file")
        _check_owner(path, st)
        if stat.S_IMODE(st.st_mode) & 0o077:
            raise SessionStorageError(f"{path} is readable by other users (mode {stat.S_IMODE(st.st_mode):o}); "
                                      "fix its permissions (chmod 600) or replace it")
        if st.st_size > limit:
            raise SessionStorageError(f"{path} is corrupt (unexpected size)")
        return os.read(fd, limit + 1)
    finally:
        os.close(fd)


# ------------------------------------------------------------------ crypto helpers

def _hkdf(master: bytes, info: bytes, length: int = 32) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=length, salt=None, info=_HKDF_PREFIX + info).derive(master)


def key_check_value(master: bytes) -> bytes:
    return hmac.new(_hkdf(master, b"kcv"), _KCV_TEXT, hashlib.sha256).digest()[:KCV_BYTES]


def _scrypt(passphrase: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    return Scrypt(salt=salt, length=KEY_BYTES, n=n, r=r, p=p).derive(passphrase.encode("utf-8"))


def _salt_id(salt: bytes) -> str:
    return hashlib.sha256(salt).hexdigest()[:16]


def _canon(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def _remember(secret: str) -> None:
    if secret and len(secret) >= _MIN_SECRET:
        from .keyfile import remember_secret

        remember_secret(secret)


@dataclass(frozen=True)
class _Header:
    params: dict
    kcv: bytes
    mac: bytes
    raw: bytes  # all header bytes as stored

    @property
    def digest(self) -> bytes:
        return hashlib.sha256(self.raw).digest()


def _header_mac_input(params_blob: bytes, sid: str) -> bytes:
    return MAGIC + bytes([VERSION]) + struct.pack(">H", len(params_blob)) + params_blob + sid.encode("ascii")


def _build_header(params: dict, master: bytes, sid: str) -> _Header:
    blob = _canon(params)
    if len(blob) > MAX_PARAMS:
        raise SessionError("session header parameters too large")
    mac = hmac.new(_hkdf(master, sid.encode() + b"/header"), _header_mac_input(blob, sid), hashlib.sha256).digest()
    kcv = key_check_value(master)
    raw = MAGIC + bytes([VERSION]) + struct.pack(">H", len(blob)) + blob + kcv + mac
    return _Header(params, kcv, mac, raw)


def _parse_header(data: bytes, path: Path) -> tuple[_Header, int]:
    if len(data) < len(MAGIC) + 3 or data[:len(MAGIC)] != MAGIC:
        raise SessionCorrupt("not a shh-code session file (bad magic)", path=path)
    pos = len(MAGIC)
    version = data[pos]
    if version < VERSION:
        raise SessionTooOld(path)
    if version != VERSION:
        raise SessionCorrupt(f"unsupported format version {version}", path=path)
    (plen,) = struct.unpack(">H", data[pos + 1:pos + 3])
    pos += 3
    if plen > MAX_PARAMS or len(data) < pos + plen + KCV_BYTES + MAC_BYTES:
        raise SessionCorrupt("header truncated or has a bad length", path=path)
    blob = data[pos:pos + plen]
    try:
        params = json.loads(blob.decode("ascii"))
    except (UnicodeDecodeError, ValueError):
        raise SessionCorrupt("header parameters are unreadable", path=path) from None
    if not isinstance(params, dict) or _canon(params) != blob:
        raise SessionCorrupt("header parameters are not canonical", path=path)
    pos += plen
    kcv = data[pos:pos + KCV_BYTES]
    mac = data[pos + KCV_BYTES:pos + KCV_BYTES + MAC_BYTES]
    end = pos + KCV_BYTES + MAC_BYTES
    return _Header(params, kcv, mac, data[:end]), end


def _aad(sid: str, index: int, header_digest: bytes) -> bytes:
    s = sid.encode("ascii")
    return MAGIC + bytes([VERSION, len(s)]) + s + struct.pack(">Q", index) + header_digest


# ------------------------------------------------------------------ record hygiene

def _sanitize(obj: Any, guard: list[str], where: str = "record") -> Any:
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise SessionError(f"{where}: keys must be strings")
            if _FORBIDDEN_KEY_RE.search(k):
                raise SessionSecretError(f"{where}: refusing to store a field named {k!r}")
            out[k] = _sanitize(v, guard, f"{where}.{k}")
        return out
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v, guard, where) for v in obj]
    if isinstance(obj, str):
        for s in guard:
            if s in obj:
                obj = obj.replace(s, REDACTED)
        return obj
    if obj is None or isinstance(obj, (bool, int, float)):
        return obj
    raise SessionError(f"{where}: cannot store a value of type {type(obj).__name__}")


def _validate(rec: dict, index: int) -> None:
    t = rec.get("type")
    if t not in RECORD_TYPES:
        raise SessionError(f"unknown record type {t!r}")
    if (t == "meta") != (index == 0):
        raise SessionError("the meta record must be the first record and only the first")
    if t == "message" and rec.get("role") not in MESSAGE_ROLES:
        raise SessionError(f"message role must be one of {', '.join(MESSAGE_ROLES)}")
    if t == "rename" and not isinstance(rec.get("title"), str):
        raise SessionError("a rename record needs a string title")
    if t == "compaction":
        kept = rec.get("kept")
        msgs = [rec.get("summary_message"), *(kept if isinstance(kept, list) else [None])]
        if not all(isinstance(m, dict) and m.get("role") in MESSAGE_ROLES and m.get("role") != "system"
                   for m in msgs):
            raise SessionError("a compaction record needs a summary_message and a list of kept messages, "
                               "none of them a system message")
        n = rec.get("kept_saved", 0)
        if not isinstance(n, int) or isinstance(n, bool) or not 0 <= n <= len(rec["kept"]):
            raise SessionError("a compaction record's kept_saved must count some of its kept messages")
    if t == "model_switch" and not (isinstance(rec.get("to"), str) and rec["to"]):
        raise SessionError("a model_switch record needs the model it switched to")
    if t == "kept_agent":
        action = rec.get("action")
        agent = rec.get("agent")
        if action == "keep":
            kept_msgs = agent.get("messages") if isinstance(agent, dict) else None
            if not (isinstance(agent, dict) and isinstance(agent.get("id"), str) and isinstance(kept_msgs, list)
                    and all(isinstance(m, dict) and m.get("role") in MESSAGE_ROLES and m.get("role") != "system"
                            for m in kept_msgs)):
                raise SessionError("a kept_agent keep record needs the agent's id and its messages, none of them a "
                                   "system message")
        elif not (action == "drop" and isinstance(rec.get("id"), str)):
            raise SessionError("a kept_agent record is either a keep with the agent or a drop with its id")
    if t == "memory" and not (rec.get("action") in ("add", "update", "delete") and isinstance(rec.get("id"), str)):
        raise SessionError("a memory record needs an action (add, update, delete) and the memory's id")


# ------------------------------------------------------------------ writers

class NullWriter:
    """Incognito: accepts records and writes nothing anywhere."""

    session_id: str | None = None
    path: Path | None = None
    count = 0

    def append(self, record: dict) -> None:
        if not isinstance(record, dict):
            raise SessionError("a record must be a dict")

    def add_message(self, message: dict) -> None:
        self.append({"type": "message", **message})

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class SessionWriter(NullWriter):
    """Appends encrypted records to one session file. Holds an exclusive lock while open.

    Each append is a single write() of the whole record followed by fsync (unless fsync=False). If the
    write fails or is interrupted part way, the file is cut back to its size before the record, so a full
    disk leaves no partial record behind; only a crash in the middle of a write can, and load() drops such
    an incomplete last record with a warning.
    """

    def __init__(self, fd: int, path: Path, sid: str, aead_key: bytes, header: _Header, count: int,
                 guard: Iterable[str], fsync: bool):
        self._fd: int | None = fd
        self.path = path
        self.session_id: str = sid
        self._aead = AESGCM(aead_key)
        self._digest = header.digest
        self.count = count
        self._guard = [s for s in guard if s and len(s) >= _MIN_SECRET]
        self._fsync = fsync
        self._on_close: Callable[[SessionWriter], object] | None = None
        self._broken = False  # a write failed or was interrupted part way; see append
        self.loaded: LoadedSession | None = None  # set by open_append: the session as verified under the lock

    def _guard_list(self) -> list[str]:
        from .keyfile import loaded_secrets

        g = set(self._guard) | {s for s in loaded_secrets() if len(s) >= _MIN_SECRET}
        return sorted(g, key=len, reverse=True)  # longest first so a key containing another goes whole

    def _seal(self, record: dict, index: int) -> bytes:
        if not isinstance(record, dict):
            raise SessionError("a record must be a dict")
        guard = self._guard_list()
        clean = _sanitize(record, guard)
        _validate(clean, index)
        payload = _canon(clean)
        text = payload.decode("ascii")
        for s in guard:  # belt and braces: also catch secrets that only appear once JSON-escaped
            if s in text or json.dumps(s)[1:-1] in text:
                raise SessionSecretError("refusing to store a record that contains a known secret")
        nonce = secrets.token_bytes(NONCE_BYTES)
        sealed = nonce + self._aead.encrypt(nonce, payload, _aad(self.session_id, index, self._digest))
        if len(sealed) > MAX_RECORD:
            raise SessionError("record too large")
        return struct.pack(">I", len(sealed)) + sealed

    def append(self, record: dict) -> None:
        if self._fd is None:
            raise SessionError("session writer is closed")
        if self._broken:
            raise SessionError("an earlier write to this session was interrupted; it takes no more records")
        blob = self._seal(record, self.count)
        # count advances as soon as the whole write is done, before fsync, so an interrupted fsync never
        # leads to a record index being reused. A write that fails or is interrupted part way is cut back
        # off the file (the size is taken first; O_APPEND writes always land at the end and the exclusive
        # lock keeps everyone else out), so the index is not spent and the writer carries on. Only if that
        # cut fails too may a partial record remain, and then the writer refuses further records, since
        # anything appended after it would be unreadable.
        size = os.fstat(self._fd).st_size
        done = False
        try:
            _write_all(self._fd, blob)
            done = True
            self.count += 1
        finally:
            if not done:
                try:
                    os.ftruncate(self._fd, size)
                except OSError:
                    self._broken = True
        if self._fsync:
            os.fsync(self._fd)

    def read_all(self) -> bytes:
        """The whole file, read through the locked descriptor (for loads while this writer is open)."""
        if self._fd is None:
            raise SessionError("session writer is closed")
        return _pread_all(self._fd)

    @property
    def broken(self) -> bool:
        """True once a failed write could not be cut back off the file (it may end in a partial record)."""
        return self._broken

    def close(self) -> None:
        if self._fd is not None:
            fd, self._fd = self._fd, None
            if self._on_close is not None:
                self._on_close(self)
            os.close(fd)  # releases the flock


def _aborted(sid: str) -> str:
    return (f"session {sid} holds nothing: its creation was cut off before anything was written (the program "
            "was killed or crashed as it started), so there is nothing to resume or show")


def _in_use(path: Path) -> str:
    return (f"session {path.stem} is in use by another shh-code process (one that has it open, or is "
            "reading it right now); try again once that process is done with it")


def _lock(fd: int, path: Path) -> None:
    """Exclusive lock for a writer. Never closes `fd`: the caller owns it and closes it on failure."""
    if fcntl is None:
        return
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SessionBusy(_in_use(path)) from None


def _lock_retry(fd: int, path: Path) -> None:
    """Exclusive lock, retried for a moment: a reader listing or loading sessions holds a shared lock only
    briefly, while a writer holds its lock for as long as the session is open, so after the retries the
    session is really in use. Never closes `fd`."""
    if fcntl is None:
        return
    for attempt in range(_NEW_LOCK_TRIES):
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except OSError:
            if attempt + 1 < _NEW_LOCK_TRIES:
                time.sleep(_READ_LOCK_WAIT)
    raise SessionBusy(_in_use(path))


_lock_new = _lock_retry  # a file this process has just created: only a brief reader lock can be in the way


def _lock_shared(fd: int, path: Path, tries: int = _READ_LOCK_TRIES) -> None:
    """Shared lock for a reader, so it never sees a record half written. A writer holds its exclusive lock
    for as long as the session is open, so after a short wait (`tries` attempts; 1 = no wait at all) this
    gives up with SessionBusy (not corruption). Never closes `fd`."""
    if fcntl is None:
        return
    for attempt in range(tries):
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            return
        except OSError:
            if attempt + 1 < tries:
                time.sleep(_READ_LOCK_WAIT)
    raise SessionBusy(f"session {path.stem} is open in another shh-code process")


# ------------------------------------------------------------------ time stamps

def display_time(value: Any) -> str:
    """A stored time (UTC ISO string, or seconds since the epoch) as local time with its UTC offset,
    "2026-10-07 14:03 +02:00". Strings without an offset are taken as UTC (every version wrote UTC);
    anything unreadable comes back as it was."""
    try:
        if isinstance(value, bool):
            raise ValueError
        if isinstance(value, (int, float)):
            t = _dt.datetime.fromtimestamp(value, _dt.UTC)
        elif isinstance(value, str) and value.strip():
            t = _dt.datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
            if t.tzinfo is None:
                t = t.replace(tzinfo=_dt.UTC)
        else:
            return "?" if value in (None, "") else str(value)
        t = t.astimezone()
    except (ValueError, OSError, OverflowError):
        return str(value)
    off = t.strftime("%z") or "+0000"
    return f"{t:%Y-%m-%d %H:%M} {off[:3]}:{off[3:]}"


# ------------------------------------------------------------------ loaded data

@dataclass
class LoadedSession:
    id: str
    path: Path
    mode: str  # "keyfile" or "passphrase"
    meta: dict
    title: str
    records: list[dict]
    messages: list[dict] = field(default_factory=list)
    subagent_summaries: list[dict] = field(default_factory=list)
    usage: list[dict] = field(default_factory=list)
    audits: list[dict] = field(default_factory=list)
    todos: list | None = None
    todos_now: str | None = None  # the todo list's "now" note
    kept: list[dict] = field(default_factory=list)  # sub-agents stopped mid-task and still kept (kept.py)
    # what was said over the whole session, for showing it: every message in order (those a compaction
    # replaced included) with {"type": "compaction" | "model_switch", ...} markers in between
    transcript: list[dict] = field(default_factory=list)
    # bytes of an incomplete last record that were dropped (a crash part way through a write); see warning
    dropped_bytes: int = 0
    trimmed: bool = False  # open_append cut those bytes off the file

    @property
    def warning(self) -> str | None:
        """What was dropped, for the user, or None when the file ended cleanly."""
        if not self.dropped_bytes:
            return None
        n = len(self.records)
        what = ("they were removed from the file before appending" if self.trimmed
                else "the file itself was left as it is")
        return (f"session {self.id} ends in an incomplete record (record {n}, {self.dropped_bytes} bytes), most "
                f"likely from a crash or a full disk during a write. That record could not be read and was "
                f"dropped; the {n} complete, authenticated records before it were loaded, and {what}.")

    @property
    def turns(self) -> int:
        """Prompts the user typed: user messages that are not tool results (emulated tool calling sends
        those as user messages too)."""
        return sum(1 for m in self.transcript if m.get("role") == "user" and not _is_tool_result(m))

    @property
    def model(self) -> str | None:
        """The model in use when the session was last saved (after any /model switches)."""
        return self.meta.get("model")


@dataclass
class SessionInfo:
    id: str
    path: Path
    mtime: float
    title: str | None = None
    created: Any = None
    turns: int = 0
    model: str | None = None
    backend: str | None = None
    error: str | None = None  # set when the session could not be read (locked, corrupt, wrong key)
    corrupt: bool = False  # the error is damage or tampering (SessionCorrupt), not a lock or a missing key
    warning: str | None = None  # readable, but an incomplete last record was dropped (LoadedSession.warning)
    dropped_bytes: int = 0


def _is_tool_result(m: dict) -> bool:
    c = m.get("content")
    return isinstance(c, str) and c.lstrip().startswith("<tool_result ")


def _digest_records(sid: str, path: Path, mode: str, records: list[dict]) -> LoadedSession:
    meta = {k: v for k, v in records[0].items() if k != "type"}
    out = LoadedSession(id=sid, path=path, mode=mode, meta=meta, title=str(meta.get("title") or ""),
                        records=records)
    for index, r in enumerate(records[1:], 1):
        t = r["type"]
        body = {k: v for k, v in r.items() if k != "type"}
        if t == "message":
            if body.pop("continues", False) is True:
                prev = out.messages[-1] if out.messages else None
                if prev is None or prev.get("role") != body.get("role") or not isinstance(prev.get("content"), str):
                    raise SessionCorrupt("a continuation record does not follow a message it can extend",
                                         index=index, path=path)
                prev["content"] += str(body.get("content") or "")
                continue
            out.messages.append(body)
            out.transcript.append(body)  # the same dict, so a continuation shows in both
        elif t == "subagent_summary":
            out.subagent_summaries.append(body)
        elif t == "usage":
            out.usage.append(body)
        elif t == "audit":
            out.audits.append(body)
        elif t == "rename":
            out.title = body["title"]
        elif t == "todos":
            out.todos = body.get("todos")
            out.todos_now = body.get("now") if isinstance(body.get("now"), str) else None
        elif t == "compaction":
            kept = [dict(m) for m in body["kept"]]
            summary = dict(body["summary_message"])
            n = body.get("kept_saved", 0)
            # the kept messages that were saved already stand at the end of the transcript; refresh them
            # (a merged prompt may have grown since) and add the rest after the marker
            shown = [i for i, m in enumerate(out.transcript) if "role" in m][-n:] if n else []
            if len(shown) < n:  # cannot line them up: show every kept message after the marker
                shown = []
            for i, m in zip(shown, kept, strict=False):
                out.transcript[i] = m
            light = {k: v for k, v in body.items() if k not in ("summary_message", "kept")}
            light["kept"] = len(kept)
            out.transcript.append({"type": "compaction", **light, "summary_message": summary})
            out.transcript += kept[len(shown):]
            out.messages = [summary] + kept
            out.audits.append({"type": "compaction", **light})
        elif t == "memory":
            out.audits.append({"type": "memory", **body})
        elif t == "kept_agent":
            if body.get("action") == "keep" and isinstance(body.get("agent"), dict):
                agent = body["agent"]
                out.kept = [k for k in out.kept if k.get("id") != agent.get("id")] + [agent]
            elif body.get("action") == "drop":
                out.kept = [k for k in out.kept if k.get("id") != body.get("id")]
        elif t == "model_switch":
            out.transcript.append({"type": "model_switch", **body})
            out.audits.append({"type": "model_switch", **body})
            out.meta.setdefault("started_model", body.get("from") or out.meta.get("model"))
            out.meta["model"] = body["to"]
            if body.get("backend"):
                out.meta["backend"] = body["backend"]
    return out


# ------------------------------------------------------------------ the store

class SessionStore:
    """Encrypted session files for every project of this install.

    `base_dir` defaults to default_data_dir(), `config_dir` to the keys directory (~/.shh/keys, where
    session_key and session_salt live). `passphrase` unlocks, or on first use sets up, passphrase mode; see
    the module docstring. When it is None and `use_env` is true, SHH_CODE_SESSION_PASSPHRASE is read (and
    removed from os.environ), but it only unlocks passphrase mode that is already set up; if there is no
    salt yet it is ignored and `env_passphrase_ignored` is set. `scrypt_params`
    (n, r, p) only applies when passphrase mode is first set up; afterwards the stored ones are used.
    `secrets` are extra strings writers must never store (in addition to every key loaded by keyfile).
    """

    def __init__(self, base_dir: str | os.PathLike | None = None, config_dir: str | os.PathLike | None = None,
                 passphrase: str | None = None, *, scrypt_params: tuple[int, int, int] = DEFAULT_SCRYPT,
                 secrets: Iterable[str] = (), fsync: bool = True, use_env: bool = True):
        self._default_base = base_dir is None
        self.base_dir = Path(base_dir) if base_dir is not None else default_data_dir()
        self._open: dict[str, SessionWriter] = {}  # path -> writer this store holds open (and locked)
        self.config_dir = Path(config_dir) if config_dir is not None else default_config_dir()
        self.scrypt_params = tuple(scrypt_params)
        self.fsync = fsync
        self._extra = [s for s in secrets if s]
        self._keys: dict[tuple, bytes] = {}
        self._pp_master: bytes | None = None
        self._pp_params: dict | None = None
        # True when SHH_CODE_SESSION_PASSPHRASE was set but passphrase mode is not set up: the variable
        # only unlocks an existing salt, it never turns passphrase mode on (the caller may warn about it)
        self.env_passphrase_ignored = False
        if passphrase is None and use_env:
            # read once, then removed from os.environ so no child process (Bash) inherits it; this does not
            # change /proc/<pid>/environ, which keeps the value the process started with
            passphrase = os.environ.pop(PASSPHRASE_ENV, None) or None
            if passphrase is not None and not self.passphrase_enabled():
                _remember(passphrase)
                self.env_passphrase_ignored = True
                passphrase = None
        if passphrase is not None:
            self.set_passphrase(passphrase)

    def add_secrets(self, values: Iterable[str]) -> None:
        """More strings that writers opened from now on must never store (API keys, cache secret and salt)."""
        for v in values:
            if v and v not in self._extra:
                self._extra.append(v)

    # ---- keys

    @property
    def key_path(self) -> Path:
        return self.config_dir / KEY_NAME

    @property
    def salt_path(self) -> Path:
        return self.config_dir / SALT_NAME

    def passphrase_enabled(self) -> bool:
        return os.path.lexists(self.salt_path)

    def unlocked(self) -> bool:
        return self._pp_master is not None

    def _load_salt_config(self) -> dict | None:
        try:
            raw = _read_secret_file(self.salt_path)
        except FileNotFoundError:
            return None
        try:
            cfg = json.loads(raw.decode("ascii"))
            salt = bytes.fromhex(cfg["salt"])
            n, r, p = int(cfg["n"]), int(cfg["r"]), int(cfg["p"])
            check = bytes.fromhex(cfg["check"])
            v = cfg.get("v")
        except (UnicodeDecodeError, ValueError, KeyError, TypeError, AttributeError):
            raise SessionStorageError(f"{self.salt_path} is corrupt") from None
        if v != SALT_VERSION:
            raise SessionStorageError(f"the passphrase setup {self.salt_path} was written by an earlier version of "
                                      "shh-code and can't be used; move it aside to set a new passphrase")
        if len(salt) != SALT_BYTES or len(check) != KCV_BYTES or n < 2 or n & (n - 1) or r < 1 or p < 1:
            raise SessionStorageError(f"{self.salt_path} is corrupt")
        return {"salt": salt, "n": n, "r": r, "p": p, "check": check}

    def set_passphrase(self, passphrase: str) -> None:
        """Unlock passphrase mode, setting it up (new random salt) if this install has none yet.

        From then on new sessions are written under the passphrase. If passphrase mode is already set up,
        the passphrase must match it (WrongPassphrase otherwise); changing it is not supported. Sessions
        written under the key file stay readable while that file exists.
        """
        if not isinstance(passphrase, str) or not passphrase:
            raise SessionError("the session passphrase must be a non-empty string")
        cfg = self._load_salt_config()
        if cfg is None:
            if len(passphrase) < MIN_PASSPHRASE:
                raise SessionError(f"the session passphrase must be at least {MIN_PASSPHRASE} characters long")
            n, r, p = self.scrypt_params
            salt = secrets.token_bytes(SALT_BYTES)
            master = _scrypt(passphrase, salt, n, r, p)
            body = {"v": SALT_VERSION, "salt": salt.hex(), "n": n, "r": r, "p": p,
                    "check": key_check_value(master).hex()}
            _create_secret_file(self.salt_path, json.dumps(body, sort_keys=True).encode() + b"\n")
            cfg = self._load_salt_config()  # a concurrent first run may have won; use whatever is on disk
            if cfg is None:
                raise SessionError(f"{self.salt_path} vanished right after it was written")
        master = _scrypt(passphrase, cfg["salt"], cfg["n"], cfg["r"], cfg["p"])
        if not hmac.compare_digest(key_check_value(master), cfg["check"]):
            raise WrongPassphrase("wrong session passphrase")
        _remember(passphrase)
        self._pp_master = master
        self._pp_params = {"kdf": "scrypt", "n": cfg["n"], "r": cfg["r"], "p": cfg["p"],
                           "salt": _salt_id(cfg["salt"])}
        self._keys[self._params_key(self._pp_params)] = master

    @staticmethod
    def _params_key(params: dict) -> tuple:
        return tuple(sorted((k, str(v)) for k, v in params.items()))

    def _keyfile_master(self, create: bool) -> bytes:
        path = self.key_path
        if not os.path.lexists(path):
            if not create:
                raise WrongKey(f"this session was encrypted with the install key {path}, which no longer exists")
            _create_secret_file(path, secrets.token_bytes(KEY_BYTES).hex().encode() + b"\n")
        text = _read_secret_file(path).decode("ascii", errors="replace").strip()
        try:
            key = bytes.fromhex(text)
        except ValueError:
            key = b""
        if len(key) != KEY_BYTES:
            raise SessionStorageError(f"the session key {path} is corrupt")
        _remember(text)
        return key

    def _master_for(self, params: dict, path: Path) -> bytes:
        kdf = params.get("kdf")
        if kdf == "none" and set(params) == {"kdf"}:
            ck = self._params_key(params)
            if ck not in self._keys:
                self._keys[ck] = self._keyfile_master(create=False)
            return self._keys[ck]
        if kdf == "scrypt" and set(params) == {"kdf", "n", "r", "p", "salt"}:
            ck = self._params_key(params)
            if ck in self._keys:
                return self._keys[ck]
            if self._pp_master is None:
                raise PassphraseRequired(f"session {path.stem} is protected by a passphrase; "
                                         f"set {PASSPHRASE_ENV} or enter it")
            raise WrongPassphrase(f"session {path.stem} was written under a different passphrase or salt")
        raise SessionCorrupt("unknown key derivation in header", path=path)

    def _new_session_key(self) -> tuple[dict, bytes]:
        if self._pp_master is not None and self._pp_params is not None:  # set together
            return dict(self._pp_params), self._pp_master
        if self.passphrase_enabled():
            raise PassphraseRequired(f"session passphrase mode is on; set {PASSPHRASE_ENV} or enter the passphrase "
                                     "(or use incognito)")
        params = {"kdf": "none"}
        ck = self._params_key(params)
        if ck not in self._keys:
            self._keys[ck] = self._keyfile_master(create=True)
        return params, self._keys[ck]

    # the same keys protect the memory store (memory.py)
    def write_key(self) -> tuple[dict, bytes]:
        """(header params, master key) for data written now: the passphrase key when it is unlocked, else the
        install key file (created on first use). Raises PassphraseRequired when passphrase mode is locked."""
        return self._new_session_key()

    def read_key(self, params: dict, path: Path) -> bytes:
        """The master key for data written under `params`; never creates the key file."""
        return self._master_for(params, path)

    def guard_strings(self) -> list[str]:
        """Strings writers must never store: the extra secrets, the session key (hex) and passphrase salt when
        they exist, and this install's cache secret and salt."""
        return self._guard()

    def _guard(self) -> list[str]:
        g = list(self._extra)
        for path, key in ((self.key_path, None), (self.salt_path, "salt")):
            try:  # read only when present: guarding must never create the key or the salt
                if os.path.isfile(path) and os.path.getsize(path) <= 4096:
                    txt = path.read_text(encoding="ascii").strip()
                    g.append(str(json.loads(txt)[key]) if key else txt)
            except (OSError, ValueError, UnicodeDecodeError, KeyError, TypeError):
                pass
        try:
            from .cachesalt import derive_salt, secret_path

            sp = secret_path()
            if os.path.isfile(sp):  # never create it here, only guard it if this install has one
                txt = sp.read_text(encoding="ascii").strip()
                g += [txt, derive_salt(bytes.fromhex(txt))]
        except (OSError, ValueError, UnicodeDecodeError, RuntimeError):
            pass
        return g

    # ---- paths

    def project_dir(self, project: str | os.PathLike | None = None) -> Path:
        return self.base_dir / project_hash(project if project is not None else os.getcwd())

    def _project_dirs(self) -> list[Path]:
        try:
            return sorted(p for p in self.base_dir.iterdir() if p.is_dir() and not p.is_symlink())
        except FileNotFoundError:
            return []

    def resolve(self, prefix: str, project: str | os.PathLike | None = None, *, any_project: bool = False) -> Path:
        """Path of the session whose id starts with `prefix` (in `project`, or anywhere if any_project)."""
        prefix = prefix.strip().lower()
        if not _PREFIX_RE.match(prefix):
            raise SessionNotFound(f"not a session id: {prefix!r}")
        dirs = self._project_dirs() if any_project else [self.project_dir(project)]
        hits = []
        for d in dirs:
            try:
                for p in d.iterdir():
                    if p.suffix == SUFFIX and _ID_RE.match(p.stem) and p.stem.startswith(prefix):
                        hits.append(p)
            except FileNotFoundError:
                continue
        if not hits:
            raise SessionNotFound(f"no session matches {prefix!r}")
        if len(hits) > 1:
            raise AmbiguousSession(f"{prefix!r} matches {len(hits)} sessions; give more of the id")
        return hits[0]

    # ---- writing

    def new_session(self, meta: dict, project: str | os.PathLike | None = None, *,
                    session_id: str | None = None) -> SessionWriter:
        """Create a session in `project` (default: cwd) with `meta` (title, created, backend, model, cwd...)
        as record 0, and return its writer. Close the writer (or use it as a context manager) when done.
        `session_id` (16 lowercase hex digits) picks the id; SessionError if it is malformed or taken."""
        if session_id is not None and not _ID_RE.match(session_id):
            raise SessionError("a session id is 16 lowercase hex digits")
        params, master = self._new_session_key()
        d = self.project_dir(project)
        if self._default_base:  # ~/.shh itself, not only its sessions directory
            _ensure_private_dir(self.base_dir.parent)
        _ensure_private_dir(self.base_dir)
        _ensure_private_dir(d)
        for _ in range(8):
            sid = session_id or secrets.token_hex(8)
            path = d / f"{sid}{SUFFIX}"
            try:
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_APPEND | _nofollow(), 0o600)
                break
            except FileExistsError:
                if session_id is not None:
                    raise SessionError(f"session {session_id} already exists") from None
                continue
        else:
            raise SessionError("could not pick a fresh session id")
        try:
            os.fchmod(fd, 0o600)
            _lock_new(fd, path)
            header = _build_header(params, master, sid)
            w = SessionWriter(fd, path, sid, _hkdf(master, sid.encode() + b"/aead"), header, 0,
                              self._guard(), self.fsync)
            first = w._seal({**{k: v for k, v in meta.items() if k != "type"}, "type": "meta"}, 0)
            _write_all(fd, header.raw + first)
            if self.fsync:
                os.fsync(fd)
            w.count = 1
        except BaseException:
            os.close(fd)
            os.unlink(path)
            raise
        _fsync_dir(d)
        return self._track(w)

    def _track(self, w: SessionWriter) -> SessionWriter:
        key = str(w.path)
        self._open[key] = w
        w._on_close = lambda _w: self._open.pop(key, None) if self._open.get(key) is _w else None
        return w

    def open_append(self, session_id: str, project: str | os.PathLike | None = None) -> SessionWriter:
        """Writer that continues an existing session (for resume). Verifies the whole file first, under the
        writer's lock, so a damaged session raises SessionCorrupt instead of growing; the caller can start
        a new one. The session as read then is `writer.loaded`: restore the conversation from that one."""
        path = self.resolve(session_id, project)
        fd, _ = _open_private(path, os.O_RDWR | os.O_APPEND)
        try:
            _lock_retry(fd, path)
            loaded, header, master = self._load_path(path, fd=fd)
            if loaded.dropped_bytes:
                # an incomplete last record (a crash mid-write): cut it off, or new records would follow it
                os.ftruncate(fd, os.fstat(fd).st_size - loaded.dropped_bytes)
                os.fsync(fd)
                loaded.trimmed = True
            w = SessionWriter(fd, path, loaded.id, _hkdf(master, loaded.id.encode() + b"/aead"), header,
                              len(loaded.records), self._guard(), self.fsync)
        except BaseException:
            os.close(fd)
            raise
        w.loaded = loaded
        return self._track(w)

    def incognito(self) -> NullWriter:
        return NullWriter()

    # ---- reading

    def _load_path(self, path: Path, fd: int | None = None, *,
                   wait: bool = True) -> tuple[LoadedSession, _Header, bytes]:
        """Read and verify a session. `fd` is a descriptor the caller already holds the exclusive lock on;
        otherwise the file is read under a shared lock (or through this store's own open writer), and without
        `wait` a session another process holds raises SessionBusy at once instead of after a short wait."""
        sid = path.stem
        if not _ID_RE.match(sid):
            raise SessionCorrupt("bad session file name", path=path)
        mine = self._open.get(str(path))
        if fd is not None:
            data = _pread_all(fd)
        elif mine is not None and mine._fd is not None:
            data = mine.read_all()  # our own writer holds the lock; a second flock would fail against it
        else:
            fd, _ = _open_private(path, os.O_RDONLY)
            try:
                _lock_shared(fd, path, _READ_LOCK_TRIES if wait else 1)
                data = _read_all(fd)
                if not data:
                    # a writer creates the file and then writes header and first record in one go; an
                    # empty file seen in between is a session being created, not a damaged one
                    if time.time() - os.fstat(fd).st_mtime < _NEW_FILE_GRACE:
                        raise SessionBusy(f"session {sid} is being created by another shh-code process")
            finally:
                os.close(fd)
        if not data:
            raise SessionAborted(_aborted(sid))
        header, pos = _parse_header(data, path)
        master = self._master_for(header.params, path)
        blob = _canon(header.params)
        mac_ok = hmac.compare_digest(
            hmac.new(_hkdf(master, sid.encode() + b"/header"), _header_mac_input(blob, sid), hashlib.sha256).digest(),
            header.mac)
        kcv_ok = hmac.compare_digest(key_check_value(master), header.kcv)
        if not mac_ok and not kcv_ok:
            if header.params.get("kdf") == "scrypt":
                raise WrongPassphrase(f"wrong passphrase for session {sid}")
            raise WrongKey(f"session {sid} was encrypted with a different install key than {self.key_path}")
        if not mac_ok:
            raise SessionCorrupt("header authentication failed (tampered or renamed file)", path=path)
        if not kcv_ok:
            raise SessionCorrupt("header key check value was altered", path=path)
        aead = AESGCM(_hkdf(master, sid.encode() + b"/aead"))
        digest = header.digest
        records: list[dict] = []
        index = 0
        dropped = 0
        while pos < len(data):
            # an incomplete last record (a crash part way through a write) is dropped and reported through
            # LoadedSession.warning; a complete one that fails any check stops the load
            if len(data) - pos < 4:
                dropped = len(data) - pos
                break
            (n,) = struct.unpack(">I", data[pos:pos + 4])
            if n < NONCE_BYTES + TAG_BYTES or n > MAX_RECORD:
                raise SessionCorrupt(f"bad record length {n}", index=index, path=path)
            if len(data) - pos - 4 < n:
                dropped = len(data) - pos
                break
            sealed = data[pos + 4:pos + 4 + n]
            try:
                payload = aead.decrypt(sealed[:NONCE_BYTES], sealed[NONCE_BYTES:], _aad(sid, index, digest))
            except InvalidTag:
                raise SessionCorrupt("authentication failed (tampered, reordered, spliced or garbage)",
                                     index=index, path=path) from None
            try:
                rec = json.loads(payload.decode("ascii"))
                if not isinstance(rec, dict):
                    raise ValueError
                _validate(rec, index)
            except (ValueError, UnicodeDecodeError, SessionError) as e:
                raise SessionCorrupt(f"invalid record ({e})" if isinstance(e, SessionError) else "invalid record",
                                     index=index, path=path) from None
            records.append(rec)
            pos += 4 + n
            index += 1
        if not records:
            raise SessionCorrupt("no meta record" if not dropped else "the first record is incomplete",
                                 index=0, path=path)
        mode = "passphrase" if header.params["kdf"] == "scrypt" else "keyfile"
        loaded = _digest_records(sid, path, mode, records)
        loaded.dropped_bytes = dropped
        return loaded, header, master

    def load(self, session_id: str, project: str | os.PathLike | None = None, *,
             any_project: bool = False) -> LoadedSession:
        """Decrypt and verify a whole session (id or unique prefix). Raises SessionCorrupt, WrongKey,
        WrongPassphrase, PassphraseRequired, SessionNotFound or AmbiguousSession. Never drops a complete
        record; an incomplete last one is dropped and named in the result's `warning`."""
        return self._load_path(self.resolve(session_id, project, any_project=any_project))[0]

    def list_sessions(self, project: str | os.PathLike | None = None) -> list[SessionInfo]:
        """Sessions of `project` (default cwd), newest first by modification time. Sessions that cannot be
        read are listed with `error` set instead of being skipped."""
        d = self.project_dir(project)
        out: list[SessionInfo] = []
        try:
            entries = list(d.iterdir())
        except FileNotFoundError:
            return []
        for p in entries:
            if p.suffix != SUFFIX or not _ID_RE.match(p.stem):
                continue
            try:
                st = os.lstat(p)
            except OSError:
                continue
            if st.st_size == 0 and stat.S_ISREG(st.st_mode):  # a creation that was cut off: nothing to list
                self._remove_aborted(p, st)
                continue
            info = SessionInfo(id=p.stem, path=p, mtime=st.st_mtime)
            try:
                s = self._load_path(p)[0]
                info.title, info.created, info.turns = s.title, s.meta.get("created"), s.turns
                info.model, info.backend = s.meta.get("model"), s.meta.get("backend")
                info.warning, info.dropped_bytes = s.warning, s.dropped_bytes
            except SessionError as e:
                info.error = str(e)
                info.corrupt = isinstance(e, SessionCorrupt)
            out.append(info)
        out.sort(key=lambda i: (i.mtime, i.id), reverse=True)
        return out

    def _remove_aborted(self, path: Path, st: os.stat_result) -> None:
        """Delete an empty session file left by a creation that was cut off, quietly and only when that is
        certain: older than the grace a creator needs between creating and locking it, not ours, nobody holds
        its lock, and still empty under our lock. Anything else is left for later."""
        if time.time() - st.st_mtime < _NEW_FILE_GRACE or self._open.get(str(path)) is not None:
            return
        try:
            fd = os.open(path, os.O_RDONLY | _nofollow())
        except OSError:
            return
        try:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            now = os.fstat(fd)
            if now.st_size == 0 and (now.st_dev, now.st_ino) == (st.st_dev, st.st_ino):
                os.unlink(path)
        except OSError:
            pass
        finally:
            os.close(fd)

    def session_ids(self, project: str | os.PathLike | None = None) -> list[str]:
        """The ids of `project`'s sessions, newest first, from the file names alone: nothing is opened or
        decrypted (for completing /resume IDs at the prompt)."""
        return [sid for sid, _ in self.session_stats(project)]

    def session_stats(self, project: str | os.PathLike | None = None) -> list[tuple[str, os.stat_result]]:
        """(id, lstat) of `project`'s sessions, newest first; like session_ids, nothing is opened."""
        try:
            entries = list(self.project_dir(project).iterdir())
        except OSError:
            return []
        found = []
        for p in entries:
            if p.suffix != SUFFIX or not _ID_RE.match(p.stem):
                continue
            try:
                st = os.lstat(p)
            except OSError:
                continue
            if st.st_size:  # an empty file is a creation that was cut off
                found.append((st.st_mtime, p.stem, st))
        found.sort(key=lambda f: (f[0], f[1]), reverse=True)
        return [(sid, st) for _, sid, st in found]

    def peek(self, session_id: str, project: str | os.PathLike | None = None) -> LoadedSession:
        """load() for a quick look that must not hold anything up (the /resume suggestion menu): a session
        another process has open raises SessionBusy at once. `session_id` is a full id, not a prefix."""
        if not _ID_RE.match(session_id):
            raise SessionNotFound(f"no saved session {session_id!r}")
        return self._load_path(self.project_dir(project) / f"{session_id}{SUFFIX}", wait=False)[0]

    def latest(self, project: str | os.PathLike | None = None) -> SessionInfo | None:
        """The most recently written session of `project` (default cwd), or None."""
        sessions = self.list_sessions(project)
        return sessions[0] if sessions else None

    def delete(self, session_id: str, project: str | os.PathLike | None = None, *,
               any_project: bool = False) -> Path:
        """Delete a session file. Takes the writer's exclusive lock first (retrying for a moment, since
        listings hold a shared one briefly) and raises SessionBusy if another process has the session open."""
        path = self.resolve(session_id, project, any_project=any_project)
        if self._open.get(str(path)) is not None:
            raise SessionBusy(f"session {path.stem} is the one this process is writing; it cannot be deleted now")
        fd, _ = _open_private(path, os.O_RDONLY)
        try:
            _lock_retry(fd, path)
            os.unlink(path)
        finally:
            os.close(fd)
        _fsync_dir(path.parent)
        return path

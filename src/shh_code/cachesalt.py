"""Per-install cache salt for Tinfoil's prefix cache.

The inference server (vLLM) keeps a prefix cache in GPU memory that is shared by every client
of the enclave unless a request carries a `cache_salt`. Requests only share cached prefixes when
their salts match, so a salt that only this install knows keeps other tenants from probing
whether our prompts are cached (a timing side channel), while our own turns still hit the cache.

The salt is derived from a 32-byte random secret kept at
~/.shh/keys/cache_secret (SHH_HOME/keys/cache_secret when SHH_HOME is set),
created on first use with mode 0600 in a 0700 directory. The file holds the secret as 64 hex
digits. If it exists with group or other permission bits, or holds anything other than a
32-byte secret, loading fails with CacheSaltError instead of tightening or regenerating it
silently: a secret that may have been exposed should be replaced on purpose, with
`shh-code --cache-salt-rotate`. Neither the secret nor the salt is ever printed or logged.

In incognito mode (cache_salt(incognito=True)) nothing is read or written: the run gets a random salt
held only in memory, so its prompts share cached prefixes with nothing outside this run.
"""
from __future__ import annotations

import hashlib
import os
import secrets
import stat
from pathlib import Path

SECRET_NAME = "cache_secret"
SECRET_BYTES = 32
SALT_DOMAIN = b"shh-code/cache-salt/v1"  # domain separation for the salt derivation below


class CacheSaltError(RuntimeError):
    """The cache secret is missing, unreadable, corrupt or too widely readable. Never contains it."""


def config_dir() -> Path:
    """Where the user settings and user-level instructions live (~/.shh)."""
    from . import paths

    return paths.config_dir()


def keys_dir() -> Path:
    """Where the cache secret and the session key live (~/.shh/keys)."""
    from . import paths

    return paths.keys_dir()


def secret_path() -> Path:
    return keys_dir() / SECRET_NAME


def derive_salt(secret: bytes) -> str:
    """hex(SHA-256(domain || secret)); the salt reveals nothing about the secret."""
    if len(secret) != SECRET_BYTES:
        raise CacheSaltError(f"the cache secret must be {SECRET_BYTES} bytes")
    return hashlib.sha256(SALT_DOMAIN + secret).hexdigest()


def _check_owner(path: Path, st: os.stat_result, what: str) -> None:
    """Another user who owns the file or its directory could have planted or swapped the secret."""
    getuid = getattr(os, "getuid", None)
    if getuid is not None and st.st_uid != getuid():
        raise CacheSaltError(f"the cache secret {what} {path} is owned by another user (uid {st.st_uid}); "
                             "move it away and run shh-code --cache-salt-rotate")


def _ensure_dir(d: Path) -> None:
    from .paths import make_private_dir

    make_private_dir(d)
    st = d.stat()
    _check_owner(d, st, "directory")
    if stat.S_IMODE(st.st_mode) & 0o077:
        os.chmod(d, 0o700)  # our own keys directory: no reason for anyone else to look inside


def _write_new(d: Path, secret: bytes) -> Path:
    """Write the secret to a fresh 0600 temp file in `d` (never readable by others, not even briefly)."""
    tmp = d / f".{SECRET_NAME}.{secrets.token_hex(8)}.tmp"
    fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        os.write(fd, secret.hex().encode() + b"\n")
        os.fsync(fd)
    finally:
        os.close(fd)
    return tmp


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


def _read(path: Path) -> bytes:
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as e:
        raise CacheSaltError(f"cannot read the cache secret {path}: {e.strerror}") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise CacheSaltError(f"the cache secret {path} is not a regular file")
        _check_owner(path, st, "file")
        _check_owner(path.parent, os.stat(path.parent), "directory")
        if stat.S_IMODE(st.st_mode) & 0o077:
            raise CacheSaltError(
                f"the cache secret {path} is readable by other users (mode {stat.S_IMODE(st.st_mode):o}); "
                "run shh-code --cache-salt-rotate to replace it with a new private one")
        if st.st_size > 4 * SECRET_BYTES:
            raise CacheSaltError(f"the cache secret {path} is corrupt (unexpected size)")
        data = os.read(fd, 4 * SECRET_BYTES + 1)
    finally:
        os.close(fd)
    text = data.decode("ascii", errors="replace").strip()
    if len(text) != 2 * SECRET_BYTES:
        raise CacheSaltError(f"the cache secret {path} is corrupt (expected {2 * SECRET_BYTES} hex digits); "
                             "run shh-code --cache-salt-rotate to replace it")
    try:
        secret = bytes.fromhex(text)
    except ValueError:
        raise CacheSaltError(f"the cache secret {path} is corrupt (not hex); "
                             "run shh-code --cache-salt-rotate to replace it") from None
    from .keyfile import remember_secret

    remember_secret(text)  # scrubbed from tool output, like the API keys
    return secret


def load_secret(path: Path | None = None) -> bytes:
    """The install's secret, created on first use. Raises CacheSaltError if the file is unusable."""
    path = path or secret_path()
    if not os.path.lexists(path):
        _ensure_dir(path.parent)
        tmp = _write_new(path.parent, secrets.token_bytes(SECRET_BYTES))
        try:
            os.link(tmp, path)  # atomic and never overwrites: a concurrent first run keeps one secret
        except FileExistsError:
            pass
        except OSError:  # a filesystem without hard links: rename instead, unless someone beat us to it
            if not os.path.lexists(path):
                os.replace(tmp, path)
        finally:
            if os.path.lexists(tmp):
                os.unlink(tmp)
        _fsync_dir(path.parent)
    return _read(path)


def cache_salt(path: Path | None = None, *, incognito: bool = False) -> str:
    """The salt to send with every request: derived from the install's secret file, or, with incognito,
    from a fresh random secret that exists only in this process (no file is read or created)."""
    from .keyfile import remember_secret

    salt = derive_salt(secrets.token_bytes(SECRET_BYTES) if incognito else load_secret(path))
    remember_secret(salt)
    return salt


def rotate(path: Path | None = None) -> None:
    """Replace the secret with a new random one (atomic rename; works on a corrupt or exposed file too)."""
    path = path or secret_path()
    _ensure_dir(path.parent)
    tmp = _write_new(path.parent, secrets.token_bytes(SECRET_BYTES))
    try:
        os.replace(tmp, path)
    except OSError:
        os.unlink(tmp)
        raise
    _fsync_dir(path.parent)

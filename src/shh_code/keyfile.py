"""Find the API key (TINFOIL_API_KEY, or another key the web tools use) without ever echoing it.

Lookup order for a key named NAME, first hit wins:
1. the NAME environment variable;
2. ~/.shh/keys/NAME (SHH_HOME/keys/NAME when SHH_HOME is set), the preferred place for a key file;
3. a file named NAME at the root of the source checkout this package runs from
   (only for an editable install, recognised by the pyproject.toml next to src/; a development convenience
   that never applies to an installed copy).

The current directory is deliberately not searched: the agent works there, and a key file
in a project being edited should neither be picked up silently nor be the one we trust.

The file holds the raw key on one line and must be private to its owner (chmod 600): a key file the
group or other users can read or write is refused. The missing-key error suggests only the
recommended place (2.), and no error ever shows the key itself. Every key that is loaded is remembered so the tools can
scrub it from anything they return to the model.
"""
from __future__ import annotations

import fnmatch
import json
import os
import re
import stat
import sys
from collections.abc import Callable
from pathlib import Path

TINFOIL_KEY_NAME = "TINFOIL_API_KEY"
KEY_NAME = TINFOIL_KEY_NAME  # the backend's key
KEY_NAMES = (TINFOIL_KEY_NAME,)
# every key name load_api_key() is called with (web.webtools.BRAVE_KEY_NAME for local search), so that the places
# each one may be loaded from are hidden from the tools and the sandbox before it is ever loaded. Any other
# *_API_KEY file already in one of those directories (a BRAVE_API_KEY not yet loaded, say) is hidden as well:
# _all_candidates() lists them by pattern
LOADED_KEY_NAMES = (*KEY_NAMES, "BRAVE_API_KEY")
_LABELS = {TINFOIL_KEY_NAME: "Tinfoil"}
# any file called *_API_KEY (any case) is treated as a key file by the tools
KEY_FILE_RE = re.compile(r"_api_key$", re.IGNORECASE)

_loaded: set[str] = set()
_sources: dict[str, str] = {}  # key name -> where load_api_key() found it (never the key itself)
_source_files: dict[str, Path] = {}  # key name -> the file load_api_key() read it from, if it came from a file


class ApiKeyError(RuntimeError):
    pass


def candidate_paths(name: str = KEY_NAME) -> list[Path]:
    return default_paths(name)


def _keys_dirs() -> list[Path]:
    """Where the keys live: SHH_HOME/keys when SHH_HOME is set, and ~/.shh/keys, whether they exist or not."""
    from .paths import KEYS, default_homes, keys_dir

    out = [keys_dir()]
    for h in default_homes():
        if h / KEYS not in out:
            out.append(h / KEYS)
    return out


def default_paths(name: str) -> list[Path]:
    paths = [d / name for d in _keys_dirs()]
    pkg = Path(__file__).resolve().parent
    repo_root = pkg.parents[1]
    if pkg.parent.name == "src" and (repo_root / "pyproject.toml").is_file():
        paths.append(repo_root / name)
    seen: list[Path] = []
    for p in paths:
        if p not in seen:
            seen.append(p)
    return seen


def _paths_for(name: str) -> list[Path]:
    # the backend key's lookup goes through candidate_paths() so callers (and tests) can override it
    return candidate_paths() if name == KEY_NAME else default_paths(name)


def loaded_key_files() -> list[Path]:
    """The files the keys of this run were actually read from (never their content)."""
    return list(dict.fromkeys(_source_files.values()))


_listed: dict[Path, tuple[int, tuple[str, ...]]] = {}  # directory -> (mtime_ns, its *_API_KEY names)


def _key_names_in(d: Path) -> tuple[str, ...]:
    """The *_API_KEY entries of directory `d` (none when it cannot be read), listed again only when its
    modification time changes, since every is_key_file() check asks."""
    try:
        mtime = os.stat(d).st_mtime_ns
        hit = _listed.get(d)
        if hit is not None and hit[0] == mtime:
            return hit[1]
        names = tuple(sorted(e.name for e in os.scandir(d) if KEY_FILE_RE.search(e.name)))
    except OSError:
        return ()
    _listed[d] = (mtime, names)
    return names


def _all_candidates() -> list[Path]:
    """Every file a key is or could be loaded from: each place the lookup searches, and the file a key of this
    run was actually read from, in case that is somewhere else (the tools and the sandbox hide all of them)."""
    out: list[Path] = []
    for name in LOADED_KEY_NAMES:
        for p in _paths_for(name):
            if p not in out:
                out.append(p)
    for d in dict.fromkeys(p.parent for p in list(out)):  # and any other *_API_KEY file in those directories
        for n in _key_names_in(d):
            if d / n not in out:
                out.append(d / n)
    for p in loaded_key_files():
        if p not in out:
            out.append(p)
    return out


def _secret_dirs() -> list[Path]:
    """The directories that may hold the prompt-cache secret and the session key (see cachesalt.py): the keys
    directories."""
    dirs = []
    for d in _keys_dirs():
        try:
            d = d.resolve()
        except (OSError, RuntimeError):
            pass
        if d not in dirs:
            dirs.append(d)
    return dirs


def _same_file(a: Path, b: Path) -> bool:
    """Same path ignoring case (APFS and NTFS are case-insensitive), or the same inode (hard links)."""
    try:
        if str(a).casefold() == str(b.resolve()).casefold():
            return True
        return a.exists() and b.exists() and a.samefile(b)
    except (OSError, RuntimeError):
        return False


def is_cache_secret(path: Path, resolved: Path | None = None) -> bool:
    """The prompt-cache secret: any file whose name contains cache_secret (any case) in a shh-code keys
    directory (also its temporary files), or the secret file itself by path or inode (symlinks and hard
    links included)."""
    from .cachesalt import SECRET_NAME, secret_path

    if resolved is None:
        try:
            resolved = path.resolve()
        except (OSError, RuntimeError):
            resolved = path
    if _same_file(resolved, secret_path()):
        return True
    dirs = {str(d).casefold() for d in _secret_dirs()}
    return any(SECRET_NAME in p.name.casefold() and str(p.parent).casefold() in dirs for p in {path, resolved})


SESSION_SECRET_NAMES = ("session_key", "session_salt")


def _session_data_dirs() -> list[Path]:
    """Where saved sessions and memories live (sessions.py, memory.py): the directories in use, and those in
    ~/.shh and SHH_HOME."""
    from .paths import MEMORY, SESSIONS, default_homes, memory_dir, sessions_dir

    dirs = []
    for d in (sessions_dir(), memory_dir(), *(r / sub for r in default_homes() for sub in (SESSIONS, MEMORY))):
        try:
            d = d.resolve()
        except (OSError, RuntimeError):
            pass
        if d not in dirs:
            dirs.append(d)
    return dirs


def is_session_secret(path: Path, resolved: Path | None = None) -> bool:
    """The session key file or passphrase salt (sessions.py): any file whose name contains session_key or
    session_salt (any case) in a shh-code keys directory, temporary files included, or those files
    themselves by path or inode."""
    from .cachesalt import keys_dir

    if resolved is None:
        try:
            resolved = path.resolve()
        except (OSError, RuntimeError):
            resolved = path
    if any(_same_file(resolved, keys_dir() / n) for n in SESSION_SECRET_NAMES):
        return True
    dirs = {str(d).casefold() for d in _secret_dirs()}
    return any(any(n in p.name.casefold() for n in SESSION_SECRET_NAMES) and str(p.parent).casefold() in dirs
               for p in {path, resolved})


def is_session_data(path: Path, resolved: Path | None = None) -> bool:
    """Anything inside the saved-sessions directory. The files are encrypted, but the tools stay out anyway."""
    if resolved is None:
        try:
            resolved = path.resolve()
        except (OSError, RuntimeError):
            resolved = path
    for d in _session_data_dirs():
        root = str(d).casefold()
        for p in {str(resolved).casefold(), os.path.abspath(path).casefold()}:
            if p == root or p.startswith(root + os.sep):
                return True
    return False


def is_key_file(path: Path) -> bool:
    """True for any file named *_API_KEY, the key-file locations above, the prompt-cache secret, the session
    key and salt, and anything under the saved-sessions directory (symlinks resolved)."""
    try:
        resolved = path.resolve()
    except (OSError, RuntimeError):
        resolved = path
    if KEY_FILE_RE.search(path.name) or KEY_FILE_RE.search(resolved.name):
        return True
    if is_cache_secret(path, resolved) or is_session_secret(path, resolved) or is_session_data(path, resolved):
        return True
    return any(_same_file(resolved, c) for c in _all_candidates())


def loaded_secrets() -> set[str]:
    """Keys (and the cache secret) loaded in this process, for redaction."""
    return set(_loaded)


def remember_secret(secret: str) -> None:
    """Add a secret the tools must scrub from anything they return to the model."""
    if secret:
        _loaded.add(secret)


# Environment variables that hold secrets, by name (shell-style patterns, matched case-insensitively): they
# are left out of the Bash tool's environment and their values are scrubbed from tool output. The one list
# for both; anything else (PATH, HOME, LANG, ...) is passed on.
SECRET_ENV_PATTERNS = (
    "*_API_KEY", "*_APIKEY", "*_TOKEN", "*_SECRET", "*_SECRET_*", "SECRET_*", "*_SECRET_KEY", "*_SECRET_ACCESS_KEY",
    "*_ACCESS_KEY*",
    "*_PRIVATE_KEY*", "*PASSWORD*", "*PASSPHRASE*", "*CREDENTIALS*", "AWS_*_KEY*", "AWS_SESSION_TOKEN",
    "GITHUB_TOKEN", "GH_TOKEN", "GITLAB_TOKEN", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "NPM_TOKEN",
    "OPENAI_API_KEY", "OPENAI_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN",
    # generic key names (SIGNING_KEY, ENCRYPTION_KEY, GPG_KEY, ...), passwords spelled short, connection strings
    "*_KEY", "*_PASS", "*_PASSWD", "*_PWD", "*_DSN", "*DATABASE_URL*",
)
# a URL with userinfo (scheme://user:password@host, or a token as the user name): a proxy with credentials,
# a database URL, a git remote with a token. Such a variable is a secret whatever its name.
_URL_USERINFO = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^/?#\s@]+@")


def is_secret_env_name(name: str) -> bool:
    """Whether an environment variable's name marks it as a secret (SECRET_ENV_PATTERNS)."""
    upper = name.upper()
    return bool(KEY_FILE_RE.search(name)) or any(fnmatch.fnmatchcase(upper, p) for p in SECRET_ENV_PATTERNS)


def is_secret_env(name: str, value: str) -> bool:
    """Whether a variable holds a secret: by its name, or because its value is a URL with credentials."""
    return is_secret_env_name(name) or bool(_URL_USERINFO.search(value or ""))


def scrubbed_environ(environ: dict[str, str] | None = None) -> dict[str, str]:
    """A copy of the environment without the secret variables (for the Bash tool's shell)."""
    source = os.environ if environ is None else environ
    return {k: v for k, v in source.items() if not is_secret_env(k, v)}


# the variable naming the pipe through which reexec_without_secret_env hands the secret variables to the new image:
# "<fd>:<pid>:<nonce>". exec keeps the pid, so a value inherited from the launch environment (another pid) is
# ignored without reading anything, and the payload must carry the same random nonce before anything is restored.
SECRET_ENV_FD = "SHH_CODE_SECRET_ENV_FD"
# at most this many bytes go through the pipe: less than any pipe buffer (512 is POSIX's floor, but Linux and macOS
# both hold 16 KiB or more), so the write cannot block with nobody reading yet
_SECRET_ENV_MAX = 8192
_secret_env_restored = False


def _warn(message: str) -> None:
    try:
        print(f"shh-code: {message}", file=sys.stderr, flush=True)
    except (OSError, ValueError, AttributeError):
        pass


def _blank_fd(fd: int) -> None:
    """Point fd at /dev/null (it was the secrets pipe in a place stdin, stdout or stderr should be)."""
    try:
        null = os.open(os.devnull, os.O_RDWR)
    except OSError:
        return
    if null != fd:
        try:
            os.dup2(null, fd)
        except OSError:
            pass
        os.close(null)


def _restore_secret_env() -> bool:
    """In the image reexec_without_secret_env started: put the secret variables back into os.environ (the C
    environment, not the exec-time block) from the pipe named by SECRET_ENV_FD. True when this is that image;
    False when there is no such variable or it was inherited from the launch environment (not our pid)."""
    global _secret_env_restored
    if _secret_env_restored:
        return True
    value = os.environ.pop(SECRET_ENV_FD, None)
    if value is None:
        return False
    parts = value.split(":")
    try:
        fd, pid, nonce = int(parts[0]), int(parts[1]), parts[2]
    except (ValueError, IndexError):
        return False  # not ours: some launcher set it; restart as usual
    if pid != os.getpid() or len(parts) != 3 or not nonce:
        return False
    _secret_env_restored = True
    try:
        fifo = stat.S_ISFIFO(os.fstat(fd).st_mode)
    except OSError:
        fifo = False
    if fd < 3 or not fifo:  # never stdin (nor stdout, stderr), never a file someone named: read nothing from it
        if fd < 3 and fifo:
            _blank_fd(fd)  # the secrets pipe sits where stdin/stdout/stderr should be: nothing reads it as input
        _warn("the secret environment variables could not be handed over safely to the restarted program; "
              "they are not set in it")
        return True
    try:
        chunks = []
        while chunk := os.read(fd, 65536):
            chunks.append(chunk)
        os.close(fd)
        payload = json.loads(b"".join(chunks).decode("utf-8", "surrogateescape"))
    except (OSError, ValueError):
        payload = None
    restored = payload.get("env") if isinstance(payload, dict) and payload.get("nonce") == nonce else None
    if not isinstance(restored, dict):
        _warn("the secret environment variables handed to the restarted program did not check out; "
              "they are not set in it")
        return True
    for k, v in restored.items():
        if isinstance(k, str) and isinstance(v, str) and k not in os.environ:
            os.environ[k] = v
    return True


def _fill_closed_std_fds() -> None:
    """Open /dev/null onto any of fds 0-2 that is closed, so nothing opened later (the secrets pipe) lands there
    and the new image never inherits a hole where stdin, stdout or stderr should be."""
    for fd in (0, 1, 2):
        try:
            os.fstat(fd)
        except OSError:
            null = os.open(os.devnull, os.O_RDWR)  # the lowest free number: this fd when the lower ones are open
            if null != fd:
                os.dup2(null, fd)
                os.close(null)
            os.set_inheritable(fd, True)


def _above_std_fds(fd: int) -> int:
    """fd itself when it is 3 or more, else a close-on-exec copy at 3 or above (the original closed)."""
    if fd >= 3:
        return fd
    import fcntl

    try:
        moved = fcntl.fcntl(fd, fcntl.F_DUPFD_CLOEXEC, 3)
    finally:
        os.close(fd)
    return moved


def reexec_without_secret_env(*, execve: Callable[..., object] = os.execve) -> None:
    """Start this program over (same pid, interpreter and arguments) without its secret environment variables
    (is_secret_env: TINFOIL_API_KEY, tokens, passwords, the session passphrase), which come back into os.environ
    through an inherited pipe. Called first thing by the command-line entry point.

    Why: os.environ.pop and the scrubbed environment of the tools change only what children get; the environment
    block a process was started with stays in its memory, and any process of the same user can read it (macOS:
    sysctl KERN_PROCARGS2, `ps -E`; Linux: /proc/<pid>/environ). The OS sandbox hides it too (bubblewrap's pid
    namespace; Seatbelt's process-info and kern.procargs rules), but an unsandboxed command, or a Seatbelt rule
    that does not hold on some macOS, would find the key there. After the restart that block has no secrets.

    A closed stdin, stdout or stderr is opened on /dev/null first, and the pipe is kept at fd 3 or above, so the
    new image never reads the secrets as its stdin. Nothing happens in that new image (the pipe variable says
    so), with no secret variables, on a platform other than Linux and macOS, when they would not fit in the pipe
    (_SECRET_ENV_MAX, with a note on stderr), or when exec fails."""
    if _restore_secret_env() or not (sys.platform.startswith("linux") or sys.platform == "darwin"):
        return
    secret = {k: v for k, v in os.environ.items() if is_secret_env(k, v)}
    if not secret:
        return
    import secrets as _secrets

    nonce = _secrets.token_hex(16)
    payload = json.dumps({"nonce": nonce, "env": secret}).encode("utf-8", "surrogateescape")
    if len(payload) > _SECRET_ENV_MAX:
        _warn(f"the secret environment variables are too large to hand over ({len(payload)} bytes, over 8 KiB), "
              "so they stay readable in this process's start-up environment")
        return
    try:
        _fill_closed_std_fds()
        r, w = os.pipe()
    except OSError:
        return
    try:
        r = _above_std_fds(r)
        w = _above_std_fds(w)
    except OSError:
        for fd in (r, w):
            if fd >= 3:
                os.close(fd)
        return
    try:
        view = memoryview(payload)
        while view:
            view = view[os.write(w, view):]
    except OSError:
        os.close(r)
        return
    finally:
        os.close(w)
    os.set_inheritable(r, True)  # only the read end crosses the exec
    env = {k: v for k, v in os.environ.items() if k not in secret}
    env[SECRET_ENV_FD] = f"{r}:{os.getpid()}:{nonce}"
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except (OSError, ValueError, AttributeError):
            pass
    try:
        execve(sys.executable, [sys.executable, *sys.orig_argv[1:]], env)
    except OSError:
        pass
    os.close(r)  # exec failed (or a test's stand-in returned): carry on as we are


def remember_env_keys() -> None:
    """Remember the value of every secret environment variable (*_API_KEY, *_TOKEN, *PASSWORD* and the rest of
    SECRET_ENV_PATTERNS) as a secret, so tool output that happens to contain one (say, a file under /proc
    someone found a way to read) is scrubbed before the model sees it."""
    for name, value in os.environ.items():
        value = value.strip()
        if is_secret_env(name, value) and len(value) >= 8:
            remember_secret(value)


def _clean(raw: str, source: str, label: str) -> str:
    key = raw.strip()
    if not key:
        raise ApiKeyError(f"the {label} API key from {source} is empty")
    if any(c.isspace() for c in key):
        raise ApiKeyError(f"the {label} API key from {source} contains whitespace; it should be one line")
    _loaded.add(key)
    return key


def _read_private(path: Path) -> str:
    """The text of a key file that only its owner can read or write. A file open to the group or to other
    users is refused before its content is read (as the session key and cache secret are), with the fix."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError as e:
        raise ApiKeyError(f"could not read {path}: {e.strerror}") from None
    try:
        st = os.fstat(fd)
        mode = stat.S_IMODE(st.st_mode)
        if mode & 0o077:
            raise ApiKeyError(f"the key file {path} is open to other users (mode {mode:o}); make it private with "
                              f"chmod 600 {path} and run again")
        with os.fdopen(fd, encoding="utf-8", closefd=False) as f:
            return f.read()
    except OSError as e:
        raise ApiKeyError(f"could not read {path}: {e.strerror}") from None
    finally:
        os.close(fd)


def load_api_key(name: str = KEY_NAME) -> str:
    label = _LABELS.get(name, name)
    env = os.environ.get(name)
    if env is not None and env.strip():
        key = _clean(env, f"the {name} environment variable", label)
        _sources[name] = f"the {name} environment variable"
        return key
    for path in _paths_for(name):
        if path.is_file():
            key = _clean(_read_private(path), str(path), label)
            _sources[name] = str(path)
            _source_files[name] = path
            return key
    raise ApiKeyError(f"no {label} API key found: set {name}, or save the key in {_recommended_path(name)} "
                      "(chmod 600)")


def _recommended_path(name: str) -> str:
    """Where a new key file should go, as the missing-key error shows it: SHH_HOME/keys/NAME when SHH_HOME is set,
    else ~/.shh/keys/NAME. The checkout root of an editable install is searched too, but never suggested."""
    from .paths import HOME_NAME, KEYS, HomeError, shh_home
    from .settings import display_path

    try:
        home = shh_home()
    except HomeError:  # cli.main reports an unusable SHH_HOME before any key is looked for
        home = Path.home() / HOME_NAME
    return display_path(home / KEYS / name)


def key_source(name: str = KEY_NAME) -> str | None:
    """Where the key called `name` was loaded from in this run ("the NAME environment variable" or a file's
    path), or None if it was not loaded."""
    return _sources.get(name)

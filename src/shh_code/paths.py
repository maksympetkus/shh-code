"""Where shh-code keeps its files.

    ~/.shh/                          0700; SHH_HOME (an absolute path) replaces it
        settings.json                user settings
        AGENTS.md SHH.md SHH.local.md  user-level instructions
        keys/                        0700: session_key, session_salt, cache_secret, an API key file (all 0600)
        sessions/<project-hash>/     saved sessions (*.vcs), sessions/chat/ for chat mode
        memory/                      user.vcm and <project-hash>.vcm
        state/                       release floors and first-seen times
    $XDG_CACHE_HOME/shh-code         voice models (~/.cache/shh-code)

SHH_HOME must be a directory of its own: a relative path, the file-system root, the home directory or a directory
that holds it is refused (HomeError, exit code 2), since shh-code keeps keys there and the tools and the sandbox
hide it whole.
"""
from __future__ import annotations

import contextlib
import os
import stat
from dataclasses import dataclass
from pathlib import Path

APP = "shh-code"
ENV_PREFIX = "SHH_CODE_"
HOME_ENV = "SHH_HOME"
HOME_NAME = ".shh"
KEYS, SESSIONS, MEMORY, STATE = "keys", "sessions", "memory", "state"


class HomeError(RuntimeError):
    """SHH_HOME is unusable: relative, the file-system root, the home directory or one of its ancestors, or it
    overlaps a directory the move into it reads or removes (see _home_overlap)."""


def shh_home() -> Path:
    """~/.shh, or SHH_HOME when it is set. Raises HomeError for an unusable SHH_HOME."""
    value = os.environ.get(HOME_ENV)
    if not value:
        return Path.home() / HOME_NAME
    if not os.path.isabs(value):
        raise HomeError(f"{HOME_ENV} must be an absolute path, not {value!r}")
    p = os.path.normpath(value)
    if p in ("/", "//") or p == os.path.normpath(str(Path.home())):
        raise HomeError(f"{HOME_ENV} must be a directory of its own, not {p}")
    clash = _home_overlap(p)
    if clash:
        raise HomeError(f"{HOME_ENV}={p} cannot be used: it {clash}; point it at a directory of its own")
    return Path(p)


def _case_insensitive() -> bool:
    """Whether the HOME's file system ignores case (probed: scope.case_insensitive_at)."""
    from .scope import case_insensitive_at  # not at the top: scope imports this module

    return case_insensitive_at(Path.home())


def _within(a: str, b: str) -> bool:
    """`a` is `b` or inside it (both normalized absolute paths). Besides the spelling (without regard to case on
    macOS, where ~/.SHH is ~/.shh), an `a` whose own directory or one above it is the
    existing directory `b` under another name counts too: compared by device and inode."""
    if _case_insensitive():
        a, b = a.casefold(), b.casefold()
    if a == b or a.startswith(b.rstrip(os.sep) + os.sep):
        return True
    try:
        want = os.stat(b)
    except (OSError, ValueError):
        return False
    p = a
    while True:
        try:
            st = os.stat(p)
            if (st.st_dev, st.st_ino) == (want.st_dev, want.st_ino):
                return True
        except (OSError, ValueError):
            pass
        parent = os.path.dirname(p)
        if parent == p:
            return False
        p = parent


def _home_overlap(p: str) -> str | None:
    """Why SHH_HOME `p` cannot be used as a directory of its own, or None: it holds the home directory (by real
    path, symlinks resolved, as well as by the path as given)."""
    forms = {p, os.path.realpath(p)}
    home = os.path.normpath(str(Path.home()))
    for h in (home, os.path.realpath(home)):
        if any(_within(h, f) for f in forms):
            return f"holds your home directory {home}"
    return None


def home_problem() -> str | None:
    """Why SHH_HOME cannot be used, or None (cli.main checks this before anything reads a file)."""
    try:
        shh_home()
    except HomeError as e:
        return str(e)
    return None


def default_homes() -> list[Path]:
    """Every place the shh-code home may be for this process: SHH_HOME when it is usable and ~/.shh."""
    out = [Path.home() / HOME_NAME]
    with contextlib.suppress(HomeError):
        if shh_home() not in out:
            out.insert(0, shh_home())
    return out


def passwd_home() -> Path | None:
    """The home directory the password database gives this user, whatever $HOME says (None when there is no
    such entry). shh-code never reads or writes there because of it; the refused table and the Bash sandbox
    cover its ~/.shh as well, so a run with HOME pointed elsewhere still cannot reach the real
    keys, sessions and memories."""
    try:
        import pwd

        d = pwd.getpwuid(os.getuid()).pw_dir
    except (ImportError, KeyError, OSError, AttributeError):
        return None
    return Path(d) if d and os.path.isabs(d) and os.path.normpath(d) != "/" else None


def other_homes() -> list[Path]:
    """The passwd home when it is not the $HOME in use (by real path), else []."""
    ph = passwd_home()
    if ph is None:
        return []
    home = os.path.expanduser("~")
    if os.path.realpath(ph) == os.path.realpath(home):
        return []
    return [ph]


def xdg_base(kind: str) -> Path:
    """The XDG base directory of `kind` ("cache" is the only one shh-code uses): where the variable points, else
    the default under the home directory."""
    var, default = _BASES[kind]
    base = os.environ.get(var)
    return Path(base) if base and os.path.isabs(base) else Path.home().joinpath(*default)


_BASES = {"cache": ("XDG_CACHE_HOME", (".cache",))}


@dataclass(frozen=True)
class Layout:
    root: Path  # settings and the user-level instructions
    keys: Path  # session key and salt, cache secret, an API key file
    sessions: Path
    memory: Path
    state: Path  # release floors and first-seen times


def layout() -> Layout:
    """The directories to use: ~/.shh, or SHH_HOME when it is set."""
    h = shh_home()
    return Layout(h, h / KEYS, h / SESSIONS, h / MEMORY, h / STATE)


def config_dir() -> Path:
    return layout().root


def keys_dir() -> Path:
    return layout().keys


def sessions_dir() -> Path:
    return layout().sessions


def memory_dir() -> Path:
    return layout().memory


def state_dir() -> Path:
    return layout().state


def cache_dir() -> Path:
    """$XDG_CACHE_HOME/shh-code (~/.cache/shh-code by default)."""
    return xdg_base("cache") / APP


def make_private_dir(d: Path) -> None:
    """Create `d` and any missing parents as 0700 directories (mkdir -p would give the parents the umask's
    mode, which for ~/.shh itself is too open), and make `d` 0700 if it is our own and wider."""
    missing = []
    p = Path(os.path.abspath(d))
    while not os.path.lexists(p) and p != p.parent:
        missing.append(p)
        p = p.parent
    for m in reversed(missing):
        with contextlib.suppress(FileExistsError):
            os.mkdir(m, 0o700)
            os.chmod(m, 0o700)
    with contextlib.suppress(OSError):
        st = os.lstat(d)
        getuid = getattr(os, "getuid", None)
        if stat.S_ISDIR(st.st_mode) and stat.S_IMODE(st.st_mode) & 0o077 and (getuid is None or st.st_uid == getuid()):
            os.chmod(d, 0o700)

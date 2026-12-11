"""Where the file tools may go: the session's allowed directories, and paths that are always refused.

Allowed directories ("roots"): the project directory (the real path of the directory shh-code was started in, the same
one sessions are filed under, recorder.project_root), every --add-dir PATH, the user settings' sandbox.additional_dirs,
and whatever the user adds during the session with /add-dir. A path outside them is not refused: the agent asks the user
first (agent.py, Permissions.ask_path) with [y]es once / [n]o, another way / [s]top / [a]lways for that directory this
session. "always" is a grant for the file tools only, and only for that kind of access (a read answer lets them read
there, a write answer read and write); it never widens what Bash may write. --yes and --allow-* never answer that
question, and without a terminal the call is denied.

Always refused (REFUSED below, plus shh-code's own home ~/.shh and SHH_HOME, its cache, and the API key, cache
secret and session key files of keyfile.is_key_file;
the ~ entries and shh-code's directories are refused under the password database's home directory too when $HOME
points somewhere else, so a run with another HOME cannot reach the real ~/.ssh or ~/.shh either):
credentials, keychains, browser profiles, password managers, shell histories and system password files. A
refused path stays refused inside an allowed directory and after the user approved its directory; settings can
add entries (sandbox.refused_paths) but never take one away.
refused_paths() gives the concrete list for the Bash sandbox.

How a path is checked, at use time: the tool resolves it with realpath (symlinks and ".." both), checks the
lexical and the real path against the refused table and the real path against the roots, then opens the real
path with O_NOFOLLOW and checks again where the open file actually is (/proc/self/fd on Linux, F_GETPATH on
macOS), so a path swapped for a symlink between check and open is caught. On macOS paths are compared without
regard to case or Unicode normalisation, as APFS does by default.

What a path check cannot see: a hard link. A hard link inside the project to a file elsewhere is that file
under a name inside the project, and nothing in its path says otherwise. Files with more than one link are
compared by inode with the refused files and with the files directly inside the refused directories (one
level: ~/.ssh/id_ed25519 is caught, a browser profile's Default/Cookies is not). Making such a link needs
write access to the project on the same file system, which the file tools never give (they write files, not
links); Bash is the way to make one, and Bash is confined separately (the OS sandbox, which also hides hard
links in the roots to refused files, by the same inode comparison). Write and Edit refuse a file with more than
one link, since writing it would change the file under its other names too.
"""
from __future__ import annotations

import errno
import fnmatch
import functools
import glob
import os
import re
import stat
import sys
import threading
import time
import unicodedata
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ANY, LINUX, DARWIN = "any", "linux", "darwin"


@dataclass(frozen=True)
class RefusedEntry:
    pattern: str  # absolute, or starting with ~/ (the home directory); * ? [ ] glob in the last part only
    os: str  # ANY, LINUX or DARWIN
    reason: str


def _e(os_: str, reason: str, *patterns: str) -> list[RefusedEntry]:
    return [RefusedEntry(p, os_, reason) for p in patterns]


_CHROME_FAMILY = ("Google/Chrome", "Google/Chrome Beta", "Google/Chrome Canary", "Chromium", "BraveSoftware",
                  "Microsoft Edge", "Vivaldi", "Arc")

# The always-refused table. Each entry covers the path itself and everything under it.
REFUSED: tuple[RefusedEntry, ...] = tuple([
    *_e(ANY, "SSH keys and config", "~/.ssh"),
    *_e(ANY, "GnuPG keys", "~/.gnupg"),
    *_e(ANY, "AWS credentials", "~/.aws"),
    *_e(ANY, "Azure credentials", "~/.azure"),
    *_e(ANY, "Google Cloud credentials", "~/.config/gcloud"),
    *_e(ANY, "Kubernetes credentials", "~/.kube"),
    *_e(ANY, "Docker registry credentials", "~/.docker/config.json"),
    *_e(ANY, "login credentials (.netrc)", "~/.netrc"),
    *_e(ANY, "database passwords", "~/.pgpass", "~/.my.cnf"),
    *_e(ANY, "Git credentials", "~/.git-credentials", "~/.config/git/credentials"),
    *_e(ANY, "package registry tokens", "~/.npmrc", "~/.pypirc", "~/.yarnrc.yml", "~/.gem/credentials",
        "~/.cargo/credentials", "~/.cargo/credentials.toml", "~/.config/pip/pip.conf", "~/.pip/pip.conf"),
    *_e(ANY, "GitHub CLI tokens", "~/.config/gh/hosts.yml", "~/.config/hub"),
    *_e(ANY, "cloud and infrastructure tokens", "~/.terraform.d/credentials.tfrc.json", "~/.vault-token",
        "~/.config/doctl", "~/.oci", "~/.config/heroku", "~/.netlify", "~/.config/netlify"),
    *_e(ANY, "password store", "~/.password-store", "~/.config/op", "~/.op"),
    *_e(ANY, "shell and REPL history", "~/.bash_history", "~/.zsh_history", "~/.zhistory", "~/.sh_history",
        "~/.history", "~/.local/share/fish/fish_history", "~/.config/fish/fish_history", "~/.python_history",
        "~/.psql_history", "~/.mysql_history", "~/.node_repl_history", "~/.lesshst", "~/.sqlite_history",
        "~/.rediscli_history", "~/.irb_history", "~/.local/share/atuin"),
    # Linux desktops
    *_e(LINUX, "browser profile", "~/.config/google-chrome", "~/.config/google-chrome-beta",
        "~/.config/google-chrome-unstable", "~/.config/chromium", "~/.config/BraveSoftware",
        "~/.config/microsoft-edge", "~/.config/microsoft-edge-beta", "~/.config/vivaldi", "~/.mozilla",
        "~/.librewolf", "~/snap/firefox", "~/snap/chromium", "~/snap/brave", "~/.var/app/org.mozilla.firefox",
        "~/.var/app/com.google.Chrome", "~/.var/app/org.chromium.Chromium", "~/.var/app/com.brave.Browser"),
    *_e(LINUX, "password manager", "~/.config/1Password", "~/.config/Bitwarden", "~/.config/Bitwarden CLI",
        "~/snap/bitwarden", "~/.var/app/com.bitwarden.desktop", "~/.local/share/keyrings", "~/.local/share/kwalletd"),
    *_e(LINUX, "system passwords and sudo rules", "/etc/shadow", "/etc/shadow-", "/etc/gshadow", "/etc/gshadow-",
        "/etc/sudoers", "/etc/sudoers.d", "/etc/security/opasswd"),
    *_e(LINUX, "SSH host keys", "/etc/ssh/ssh_host_*_key"),
    # macOS
    *_e(DARWIN, "keychain", "~/Library/Keychains", "/Library/Keychains"),
    *_e(DARWIN, "browser profile", *(f"~/Library/Application Support/{b}" for b in _CHROME_FAMILY),
        "~/Library/Application Support/Firefox", "~/Library/Application Support/librewolf", "~/Library/Safari",
        "~/Library/Containers/com.apple.Safari", "~/Library/Cookies", "~/Library/HTTPStorages"),
    *_e(DARWIN, "password manager", "~/Library/Application Support/1Password",
        "~/Library/Group Containers/2BUA8C4S2C.com.1password", "~/Library/Containers/com.1password.1password",
        "~/Library/Application Support/Bitwarden", "~/Library/Application Support/Bitwarden CLI",
        "~/Library/Containers/com.bitwarden.desktop"),
    *_e(DARWIN, "shell history", "~/.zsh_sessions", "~/.bash_sessions"),
    *_e(DARWIN, "system passwords and sudo rules", "/etc/master.passwd", "/private/etc/master.passwd",
        "/etc/sudoers", "/private/etc/sudoers", "/etc/sudoers.d", "/private/etc/sudoers.d",
        "/private/var/db/dslocal", "/private/var/db/sudo"),
    *_e(DARWIN, "SSH host keys", "/etc/ssh/ssh_host_*_key", "/private/etc/ssh/ssh_host_*_key"),
])
APP_REASON = "shh-code's own settings, keys, sessions and memories"
KEY_REASON = "an API key, the prompt-cache secret or session data"
SETTINGS_REASON = "refused in settings (sandbox.refused_paths)"
OWN_CODE_REASON = "shh-code's own installation"
OWN_CODE_LINK_REASON = f"a hard link into {OWN_CODE_REASON}"
OWN_CODE_REASONS = frozenset({OWN_CODE_REASON, OWN_CODE_LINK_REASON})
PROC_REASON = "a process's environment, command line, memory or open files, which can hold API keys and secrets"
# Refused outright for every file tool, before any question, on the path as written and on its real path:
# /proc/<pid>/, /proc/self/ and /proc/thread-self/ (and their task/<tid>/ forms) followed by environ, cmdline,
# mem, maps or fd (the directory and everything in it), and /dev/fd with everything in it (a process's own open
# files: /proc/self/fd on Linux, the same view on macOS, which has no /proc). Nothing else under /proc or /dev.
_PROC_SECRET = re.compile(r"/proc/(?:\d+|self|thread-self)(?:/task/\d+)?/(?:environ|cmdline|mem|maps|fd)(?:/.*)?"
                          r"|/dev/fd(?:/.*)?", re.IGNORECASE)


# what a glob is tried against (a Glob pattern such as /proc/*/environ or /dev/fd/*)
_PROC_SAMPLES = tuple(f"/proc/{p}/{f}" for p in ("1", "self", "thread-self", "1/task/1")
                      for f in ("environ", "cmdline", "mem", "maps", "fd", "fd/0")) + ("/dev/fd", "/dev/fd/0")


def process_info_reason(path: str | os.PathLike) -> str | None:
    """PROC_REASON for an absolute, normalised path that reads a process's secrets (_PROC_SECRET), or for a glob
    that can match one (fnmatch, so * also matches /), else None."""
    p = os.fspath(path)
    p = "/" + p.lstrip("/") if p.startswith("/") else p
    if _has_magic(p):
        return PROC_REASON if any(fnmatch.fnmatchcase(sample, p) for sample in _PROC_SAMPLES) else None
    return PROC_REASON if _PROC_SECRET.fullmatch(p) else None
OWN_CODE_HELP = ("The file tools never change the code, interpreter or environment the running shh-code comes "
                 "from, and the user cannot approve it: a change there would alter the program that decides on "
                 "the next tool call. To work on shh-code's own source, run a separate install of shh-code against "
                 "the checkout (for example `uv tool install /path/to/checkout`, without --editable, then `shh` in "
                 "the checkout), so the running install is not the code being edited.")


def current_os(platform: str | None = None) -> str:
    platform = sys.platform if platform is None else platform
    return DARWIN if platform == DARWIN else LINUX  # other Unixes look like Linux here


# Whether a directory's file system looks names up without regard to case is probed, not inferred from the
# OS: a Linux machine can mount one that ignores case (a Mac folder shared into a VM or container over
# virtiofs, 9p or SMB, an ext4 or f2fs casefold directory, a FAT or exFAT stick), and a Mac can have a
# case-sensitive APFS volume. Answers are cached per directory. When the probe cannot run, the answer is
# "ignores case": folding can only make shh-code refuse more.
_CI_PROBE_ENTRIES = 64  # existing entries looked at before falling back to a file of our own
_ci_cache: dict[str, bool] = {}
_ci_lock = threading.Lock()


def probe_case_insensitive(directory: str) -> bool:
    """Look names up in `directory` (an existing, real directory) under another case: an existing entry with a
    letter in its name, else a temporary file of our own. True when they are the same entry, or when no probe
    could run."""
    try:
        with os.scandir(directory) as it:
            for i, e in enumerate(it):
                if i >= _CI_PROBE_ENTRIES:
                    break
                other = e.name.swapcase()
                if other == e.name or other.casefold() != e.name.casefold():
                    continue
                try:
                    a = os.lstat(os.path.join(directory, e.name))
                except OSError:
                    continue
                try:
                    b = os.lstat(os.path.join(directory, other))
                except FileNotFoundError:
                    return False
                except OSError:
                    continue
                return os.path.samestat(a, b)
    except OSError:
        pass
    import tempfile

    try:
        fd, made = tempfile.mkstemp(prefix=".shh-case-probe-", dir=directory)
    except OSError:
        return True
    try:
        os.close(fd)
        a = os.lstat(made)
        try:
            b = os.lstat(os.path.join(directory, os.path.basename(made).swapcase()))
        except FileNotFoundError:
            return False
        except OSError:
            return True
        return os.path.samestat(a, b)
    except OSError:
        return True
    finally:
        try:
            os.unlink(made)
        except OSError:
            pass


def case_insensitive_at(path: str | os.PathLike) -> bool:
    """Whether names inside `path` (a directory, or the nearest existing directory above a path that does not
    exist) are looked up without regard to case. Cached; True when it cannot be told."""
    raw = os.fspath(path)
    with _ci_lock:
        hit = _ci_cache.get("\0" + raw)  # by the spelling asked about, so a repeat costs no system call
    if hit is not None:
        return hit
    found = _case_insensitive_dir(raw)
    with _ci_lock:
        _ci_cache["\0" + raw] = found
    return found


def _case_insensitive_dir(raw: str) -> bool:
    try:
        d = os.path.realpath(raw)
    except (OSError, ValueError):
        return True
    while not os.path.isdir(d):
        parent = os.path.dirname(d)
        if parent == d:
            return True
        d = parent
    with _ci_lock:
        hit = _ci_cache.get(d)
    if hit is not None:
        return hit
    found = probe_case_insensitive(d)
    with _ci_lock:
        _ci_cache[d] = found
    return found


def case_insensitive_for(*paths: str | os.PathLike | None) -> bool:
    """Whether any of these directories' file systems ignores case (the HOME and the working directory when
    none are given)."""
    given = [p for p in paths if p is not None]
    if not given:
        given = [os.path.expanduser("~"), os.getcwd()]
    return any(case_insensitive_at(p) for p in given)


def clear_case_cache() -> None:
    with _ci_lock:
        _ci_cache.clear()


def default_case_insensitive(platform: str | None = None, paths: Iterable[str | os.PathLike] = ()) -> bool:
    """Whether to compare paths without regard to case: probed on the file systems of `paths` (default: HOME
    and the working directory) via case_insensitive_for. An explicit `platform` (tests describing another OS)
    keeps the OS rule: macOS file systems ignore case by default."""
    if platform is not None:
        return current_os(platform) == DARWIN
    return case_insensitive_for(*paths)


def entries_for(platform: str | None = None) -> list[RefusedEntry]:
    os_ = current_os(platform)
    return [e for e in REFUSED if e.os in (ANY, os_)]


def _has_magic(s: str) -> bool:
    return any(c in s for c in "*?[")


def _expand(pattern: str, home: str) -> str:
    if pattern == "~":
        return home
    if pattern.startswith("~/"):
        return home.rstrip("/") + pattern[1:]
    return pattern


# macOS privacy protection (TCC) guards these: even looking inside them can make macOS ask the user whether the
# terminal may access another app's data. Paths under them are matched by name only; nothing there is touched.
_TCC_PROTECTED = ("/Library/Containers/", "/Library/Group Containers/", "/Library/Safari/", "/Library/Cookies/",
                  "/Library/HTTPStorages/", "/Library/Keychains/", "/Library/Mail/", "/Library/Messages/")


def _protected(path: str) -> bool:
    return any(t in path + "/" for t in _TCC_PROTECTED)


# macOS firmlinks: the data volume's directories also appear under /System/Volumes/Data, where realpath leaves
# them alone, so /System/Volumes/Data/Users/alice/.ssh is ~/.ssh under a second name
FIRMLINK_ROOT = "/System/Volumes/Data"
_FIRMLINKED = ("/Users", "/Library", "/Applications", "/private", "/opt", "/usr/local", "/Volumes", "/cores")


def firmlink_forms(path: str) -> list[str]:
    """The /System/Volumes/Data spelling of a path in a firmlinked directory (and back), or []."""
    if path.startswith(FIRMLINK_ROOT + "/"):
        rest = path[len(FIRMLINK_ROOT):]
        return [rest] if any(rest == f or rest.startswith(f + "/") for f in _FIRMLINKED) else []
    if any(path == f or path.startswith(f + "/") for f in _FIRMLINKED):
        return [FIRMLINK_ROOT + path]
    return []


def _forms(pattern: str, home: str) -> set[str]:
    """The spellings an entry is matched under: as written, with the home directory's real path (a symlinked
    home, /Users on a firmlinked volume), with its parent directory resolved (/etc -> /private/etc on macOS)
    and fully resolved (the entry itself a symlink), except inside TCC-protected places, which are not touched."""
    p = _expand(pattern, home)
    forms = {os.path.normpath(p)}
    if pattern.startswith("~/"):
        forms.add(os.path.normpath(os.path.realpath(home) + pattern[1:]))
    if _protected(p):
        return forms | {f for form in forms for f in firmlink_forms(form)}
    head, tail = os.path.split(p)
    forms.add(os.path.join(os.path.realpath(head), tail))
    if not _has_magic(tail):
        forms.add(os.path.realpath(p))
    return forms | {f for form in forms for f in firmlink_forms(form)}


def _app_entries(home: str) -> list[RefusedEntry]:
    """shh-code's home (~/.shh under `home`, and SHH_HOME) and its cache (where XDG puts it and at the default
    under `home`)."""
    from .paths import APP, HOME_NAME, default_homes, xdg_base

    homes = [os.path.join(home, HOME_NAME), *(str(h) for h in default_homes())]
    out = [RefusedEntry(h, ANY, APP_REASON) for h in dict.fromkeys(homes)]
    for base in dict.fromkeys((str(xdg_base("cache")), os.path.join(home, ".cache"))):
        out.append(RefusedEntry(os.path.join(base, APP), ANY, APP_REASON))
    return out


def _key_entries() -> list[RefusedEntry]:
    """The API key files where keyfile looks for them and the one a key was actually loaded from, the cache secret
    and the session key and salt."""
    from .cachesalt import keys_dir, secret_path
    from .keyfile import SESSION_SECRET_NAMES, _all_candidates

    paths = [*_all_candidates(), secret_path(), *(keys_dir() / n for n in SESSION_SECRET_NAMES)]
    return [RefusedEntry(str(p), ANY, KEY_REASON) for p in paths]


def check_refused_pattern(value: str) -> str:
    """A sandbox.refused_paths entry: absolute or ~/..., no NUL, globs only in the last part. Raises ValueError."""
    if not isinstance(value, str) or not value or "\0" in value or len(value) > 4096:
        raise ValueError("must be a non-empty path")
    if not (value.startswith("/") or value == "~" or value.startswith("~/")):
        raise ValueError("must be an absolute path or start with ~/")
    if _has_magic(os.path.dirname(value)):
        raise ValueError("may use * ? [ ] only in its last part")
    return value


def all_entries(home: str | os.PathLike | None = None, extra: Iterable[str] = (), *,
                platform: str | None = None) -> list[RefusedEntry]:
    """Every refused entry for this OS: the table, shh-code's own directories and key files, then `extra`
    (settings), with ~ still in the table's patterns (see refused_paths for concrete paths)."""
    from .paths import other_homes

    home = str(home) if home is not None else os.path.expanduser("~")
    table = entries_for(platform)
    # the passwd home too, when HOME points elsewhere: its ~/.ssh and ~/.shh are the real ones
    others = [str(h) for h in other_homes() if os.path.realpath(h) != os.path.realpath(home)]
    return [*table, *_app_entries(home),
            *(RefusedEntry(_expand(e.pattern, h), e.os, e.reason) for h in others for e in table
              if e.pattern == "~" or e.pattern.startswith("~/")),
            *(e for h in others for e in _app_entries(h)),
            *_key_entries(), *(RefusedEntry(p, ANY, SETTINGS_REASON) for p in extra)]


def refused_paths(home: str | os.PathLike | None = None, extra: Iterable[str] = (), *,
                  platform: str | None = None) -> list[Path]:
    """The concrete always-refused paths for this HOME and OS, for the Bash sandbox to hide or deny: every
    entry with ~ expanded, whether it exists or not; a glob entry (SSH host keys) gives the
    files that match it now. Where a path's real location differs (a symlinked home, /etc -> /private/etc on
    macOS) both forms are listed. Files named *_API_KEY elsewhere are refused by name and are not in the list."""
    home = str(home) if home is not None else os.path.expanduser("~")
    out: list[Path] = []
    seen: set[str] = set()

    def add(p: str) -> None:
        if p not in seen:
            seen.add(p)
            out.append(Path(p))

    for e in all_entries(home, extra, platform=platform):
        for form in sorted(_forms(e.pattern, home), key=lambda f: (f != os.path.normpath(_expand(e.pattern, home)), f)):
            if _has_magic(os.path.basename(form)):
                for m in sorted(glob.glob(glob.escape(os.path.dirname(form)) + "/" + os.path.basename(form))):
                    add(m)
            else:
                add(form)
    return out


# ---------------------------------------------------------------- matching

def _fold(s: str, ci: bool) -> str:
    return unicodedata.normalize("NFC", s).casefold() if ci else s


def _under(path: str, base: str) -> bool:
    base = base.rstrip("/") or "/"
    return path == base or path.startswith(base + "/") or base == "/"


@dataclass(frozen=True)
class _Compiled:
    plain: tuple[tuple[str, str], ...]  # (folded path, reason): the path and everything under it
    globs: tuple[tuple[str, str], ...]  # (folded pattern, reason)
    files: tuple[str, ...]  # unfolded concrete paths, for the hard-link check


_cache: dict[tuple, _Compiled] = {}
_cache_lock = threading.Lock()


def _compile(home: str, extra: tuple[str, ...], platform: str | None, ci: bool) -> _Compiled:
    from .keyfile import loaded_key_files
    from .paths import default_homes, other_homes, xdg_base

    key = (home, extra, platform, ci, str(xdg_base("cache")),
           tuple(str(h) for h in default_homes()), tuple(str(h) for h in other_homes()),
           tuple(str(p) for p in loaded_key_files()))
    with _cache_lock:
        hit = _cache.get(key)
    if hit is not None:
        return hit
    plain, globs, files = [], [], []
    for e in all_entries(home, extra, platform=platform):
        for f in _forms(e.pattern, home):
            if _has_magic(os.path.basename(f)):
                globs.append((_fold(f, ci), e.reason))
            else:
                plain.append((_fold(f, ci), e.reason))
                files.append(f)
    compiled = _Compiled(tuple(plain), tuple(globs), tuple(dict.fromkeys(files)))
    with _cache_lock:
        _cache[key] = compiled
    return compiled


def clear_cache() -> None:
    with _cache_lock:
        _cache.clear()
    _inodes.clear()
    _own_inodes.clear()


def _match(folded: str, compiled: _Compiled) -> str | None:
    for base, reason in compiled.plain:
        if _under(folded, base):
            return reason
    for pat, reason in compiled.globs:
        if fnmatch.fnmatchcase(folded, pat) or fnmatch.fnmatchcase(folded, pat + "/*"):
            return reason
    return None


_inodes: dict[tuple, tuple[float, frozenset]] = {}
INODE_TTL = 10.0


def _refused_inodes(compiled: _Compiled) -> frozenset:
    """(st_dev, st_ino) of the refused files and of the regular files directly inside refused directories."""
    key = (id(compiled),)
    hit = _inodes.get(key)
    if hit is not None and time.monotonic() - hit[0] < INODE_TTL:
        return hit[1]
    found = set()
    for p in compiled.files:
        if _protected(p):
            continue
        try:
            st = os.stat(p)
        except OSError:
            continue
        if stat.S_ISREG(st.st_mode):
            found.add((st.st_dev, st.st_ino))
        elif stat.S_ISDIR(st.st_mode):
            try:
                with os.scandir(p) as it:
                    for entry in it:
                        try:
                            if entry.is_file(follow_symlinks=False):
                                est = entry.stat(follow_symlinks=False)
                                found.add((est.st_dev, est.st_ino))
                        except OSError:
                            continue
            except OSError:
                continue
    result = frozenset(found)
    _inodes[key] = (time.monotonic(), result)
    return result


# ---------------------------------------------------------------- shh-code's own installation

OWN_CODE_MAX_ENTRIES = 50_000  # directory entries the walk for hard links looks at (see _own_code_inodes)
_own_inodes: dict[tuple[str, ...], tuple[float, frozenset]] = {}


def own_code_dirs() -> tuple[str, ...]:
    """sandbox.own_code_paths() (real paths: sys.prefix, the interpreter's directory and the package of the
    running install), the package first."""
    from .sandbox import own_code_paths, own_package_dir  # here: sandbox.py is the one place that says what they are

    pkg = own_package_dir()
    return tuple(sorted(own_code_paths(), key=lambda d: d != pkg))


def _own_code_inodes(dirs: tuple[str, ...]) -> frozenset:
    """(st_dev, st_ino) of the regular files in `dirs`, walked in order (the package first) and cut off after
    OWN_CODE_MAX_ENTRIES entries: a system prefix such as /usr is too big to walk whole. What the walk misses is
    still safe, only refused later: Write, Edit and MultiEdit never write a file that has other hard links."""
    hit = _own_inodes.get(dirs)
    if hit is not None and time.monotonic() - hit[0] < INODE_TTL:
        return hit[1]
    found: set[tuple[int, int]] = set()
    seen = 0
    for d in dirs:
        for top, subdirs, files in os.walk(d):
            seen += len(subdirs) + len(files)
            for f in files:
                try:
                    st = os.lstat(os.path.join(top, f))
                except OSError:
                    continue
                if stat.S_ISREG(st.st_mode):
                    found.add((st.st_dev, st.st_ino))
            if seen > OWN_CODE_MAX_ENTRIES:
                break
        if seen > OWN_CODE_MAX_ENTRIES:
            break
    result = frozenset(found)
    _own_inodes[dirs] = (time.monotonic(), result)
    return result


# ---------------------------------------------------------------- the session's scope

class Scope:
    """The allowed directories of a session (shared by the main agent and its sub-agents) and the refused
    table. `case_insensitive` defaults to a probe of the file systems involved (see the property); `home` and
    `platform` are for tests."""

    def __init__(self, roots: Iterable[str | os.PathLike] = (), *, extra_refused: Iterable[str] = (),
                 case_insensitive: bool | None = None, home: str | os.PathLike | None = None,
                 platform: str | None = None) -> None:
        self._case_insensitive = case_insensitive
        self.home = str(home) if home is not None else None
        self.platform = platform
        self.extra_refused = tuple(check_refused_pattern(p) for p in extra_refused)
        self._lock = threading.Lock()
        self._roots: tuple[Path, ...] = ()
        self._read_dirs: tuple[Path, ...] = ()  # "always" at a read, list or search question: the file tools read
        self._write_dirs: tuple[Path, ...] = ()  # "always" at a write question: the file tools read and write
        self._bash_readonly: frozenset[Path] = frozenset()  # roots Bash may not write (a project at ~ or /)
        for r in roots:
            self.add_root(r)

    @property
    def case_insensitive(self) -> bool:
        """Compare paths without regard to case: as given, else probed (case_insensitive_at) on the HOME and every
        root and granted directory, so one folder on a file system that ignores case folds them all (it can
        only refuse more); with a test `platform`, that OS's rule."""
        if self._case_insensitive is not None:
            return self._case_insensitive
        if self.platform is not None:
            return current_os(self.platform) == DARWIN
        home = self.home if self.home is not None else os.path.expanduser("~")
        return case_insensitive_for(home, *self._roots, *self._read_dirs, *self._write_dirs)

    @case_insensitive.setter
    def case_insensitive(self, value: bool | None) -> None:
        self._case_insensitive = value

    @property
    def roots(self) -> tuple[Path, ...]:
        """The session's directories: the project, --add-dir, sandbox.additional_dirs and /add-dir. The file
        tools read and write in them; Bash writes in them (bash_roots) and nowhere else."""
        return self._roots

    @property
    def bash_roots(self) -> tuple[Path, ...]:
        """The directories a sandboxed Bash command may write to: the roots, less a project directory too broad
        to hand to every command (see set_bash_readonly). Answers given at file-tool questions never count."""
        return tuple(r for r in self._roots if r not in self._bash_readonly)

    @property
    def bash_readonly(self) -> tuple[Path, ...]:
        return tuple(sorted(self._bash_readonly))

    def set_bash_readonly(self, path: str | os.PathLike, readonly: bool = True) -> None:
        real = Path(os.path.realpath(os.path.expanduser(os.fspath(path))))
        with self._lock:
            self._bash_readonly = self._bash_readonly | {real} if readonly else self._bash_readonly - {real}

    def grant(self, path: str | os.PathLike, *, write: bool) -> Path:
        """An "always" answer at a file-tool question: the file tools may read (write=False) or read and write
        (write=True) under this directory for the rest of the session. Bash gets nothing from it."""
        real = Path(os.path.realpath(os.path.expanduser(os.fspath(path))))
        with self._lock:
            if write:
                self._write_dirs = (*self._write_dirs, real)
            else:
                self._read_dirs = (*self._read_dirs, real)
        return real

    @property
    def grants(self) -> tuple[tuple[Path, bool], ...]:
        """The directories allowed at a file-tool question, as (directory, writable)."""
        return (*((d, True) for d in self._write_dirs), *((d, False) for d in self._read_dirs))

    def allows(self, real: str | os.PathLike, *, write: bool = False) -> bool:
        """Whether the file tools may use this real path without asking: inside a root, or under a directory
        granted for this kind of access."""
        s = os.fspath(real)
        if self.contains(s):
            return True
        dirs = self._write_dirs if write else (*self._write_dirs, *self._read_dirs)
        return any(self._inside(s, str(d)) for d in dirs)

    def add_root(self, path: str | os.PathLike) -> Path:
        """Add a directory (by its real path) to the allowed ones; returns that real path."""
        real = Path(os.path.realpath(os.path.expanduser(os.fspath(path))))
        with self._lock:
            if not any(self._inside(str(real), str(r)) for r in self._roots):
                self._roots = (*self._roots, real)
        return real

    def _inside(self, path: str, base: str) -> bool:
        return _under(_fold(path, self.case_insensitive), _fold(base, self.case_insensitive))

    def compiled(self) -> _Compiled:
        home = self.home if self.home is not None else os.path.expanduser("~")
        return _compile(home, self.extra_refused, self.platform, self.case_insensitive)

    def refused_reason(self, path: str | os.PathLike, real: str | None = None, *, links: bool = True) -> str | None:
        """Why `path` is always refused, or None. Checks the lexical and the real path against the table and
        the key files (keyfile.is_key_file); links=True also compares a multiply linked file by inode."""
        from .keyfile import is_key_file

        lexical = os.path.abspath(os.fspath(path))
        reason = self.lexical_reason(lexical)  # first, so a refused path is not even resolved (see _TCC_PROTECTED)
        if reason:
            return reason
        real = os.path.realpath(lexical) if real is None else real
        reason = process_info_reason(real)  # a symlink in the project pointing at /proc/1/environ
        if reason:
            return reason
        compiled = self.compiled()
        reason = _match(_fold(real, self.case_insensitive), compiled)
        if reason:
            return reason
        if is_key_file(Path(lexical)):
            return KEY_REASON
        if links:
            try:
                st = os.stat(real)
            except OSError:
                return None
            if stat.S_ISREG(st.st_mode) and st.st_nlink > 1 and (st.st_dev, st.st_ino) in _refused_inodes(compiled):
                return "a hard link to an always-refused file"
        return None

    def own_code_reason(self, path: str | os.PathLike, real: str | None = None, *, links: bool = True) -> str | None:
        """OWN_CODE_REASON when writing `path` would change shh-code's own installation (own_code_dirs: the
        lexical or the real path is inside it), OWN_CODE_LINK_REASON for a file there under another name (by
        inode, links=True); else None. For writes only: the file tools may read shh-code's code like any other.
        In shh-code's own checkout with an editable install the package is the checkout's src/shh_code, so that
        is refused too: run a separate install to work on it (OWN_CODE_HELP)."""
        lexical = os.path.abspath(os.fspath(path))
        real = os.path.realpath(lexical) if real is None else real
        dirs = own_code_dirs()
        if any(self._inside(p, d) for d in dirs for p in (lexical, real)):
            return OWN_CODE_REASON
        if links:
            try:
                st = os.stat(real)
            except OSError:
                return None
            if stat.S_ISREG(st.st_mode) and st.st_nlink > 1 and (st.st_dev, st.st_ino) in _own_code_inodes(dirs):
                return OWN_CODE_LINK_REASON
        return None

    def lexical_reason(self, path: str | os.PathLike) -> str | None:
        """The table's verdict on a path as written (made absolute, nothing resolved or touched)."""
        absolute = os.path.abspath(os.fspath(path))
        if process_info_reason(absolute):
            return PROC_REASON
        return _match(_fold(absolute, self.case_insensitive), self.compiled())

    def contains(self, real: str | os.PathLike) -> bool:
        """Whether a real path is inside one of the allowed directories."""
        s = os.fspath(real)
        return any(self._inside(s, str(r)) for r in self._roots)

    def classify(self, path: str | os.PathLike, *, write: bool = False) -> tuple[str, Path, str]:
        """("refused", real, reason), ("outside", real, "") or ("ok", real, "") for a path as it is now, for
        reading or (write=True) writing."""
        reason = self.lexical_reason(path)
        if reason:
            return "refused", Path(os.path.abspath(os.fspath(path))), reason
        real = os.path.realpath(os.path.abspath(os.fspath(path)))
        reason = self.refused_reason(path, real) or (self.own_code_reason(path, real) if write else None)
        if reason:
            return "refused", Path(real), reason
        return ("ok" if self.allows(real, write=write) else "outside"), Path(real), ""

    def has_refused_below(self, real_dir: str) -> bool:
        """Whether some refused path lies under this real directory (a walk then checks every entry)."""
        d = _fold(real_dir.rstrip("/") + "/", self.case_insensitive)
        if d in ("/", "/proc/", "/dev/") or d.startswith(("/proc/", "/dev/fd/")):  # _PROC_SECRET
            return True
        compiled = self.compiled()
        return any(p.startswith(d) or d == "/" for p, _ in compiled.plain) or \
            any(p.startswith(d) or d == "/" for p, _ in compiled.globs)

    def describe_roots(self) -> str:
        out = ", ".join(str(r) for r in self._roots) or "(none)"
        if self._write_dirs or self._read_dirs:
            out += "; allowed at a question: " + ", ".join(
                [f"{d} (read and write)" for d in self._write_dirs] + [f"{d} (read)" for d in self._read_dirs])
        return out


# ---------------------------------------------------------------- the access of one tool call

@dataclass
class Access:
    """What one tool call may touch: the session's scope plus paths the user allowed once for this call
    (a file grant covers that file, a directory grant the directory and everything under it)."""
    scope: Scope
    grants: tuple[tuple[Path, bool], ...] = field(default_factory=tuple)  # (real path, is a directory)
    # Bash only: how this call runs (tools.BashRun: in the OS sandbox or not, with the network or not), as the
    # agent decided it after asking the user; None runs sandboxed without network
    bash: Any = None
    # the call writes (Write, Edit, MultiEdit): directories granted for reading only do not count
    write: bool = False
    # the session's sandbox.BashSandbox (the Git tool runs git inside it); None: the defaults
    sandbox: Any = None
    # Write, Edit and MultiEdit: called with the real path open_checked opened, before anything is written; a
    # non-empty answer refuses the write (agent.Agent._recheck_write: the real target needs a question this call
    # did not get, such as an instruction file swapped in after the check)
    recheck: Any = None

    def allows(self, real: str | os.PathLike) -> bool:
        s = os.fspath(real)
        if self.scope.allows(s, write=self.write):
            return True
        ci = self.scope.case_insensitive
        for g, is_dir in self.grants:
            if is_dir and self.scope._inside(s, str(g)) or _fold(s, ci) == _fold(str(g), ci):
                return True
        return False


_local = threading.local()


def current() -> Access | None:
    stack = getattr(_local, "stack", None)
    return stack[-1] if stack else None


class using:
    """Context manager: make `access` the current one on this thread for the duration (tools.run_tool)."""

    def __init__(self, access: Access) -> None:
        self.access = access

    def __enter__(self) -> Access:
        if not hasattr(_local, "stack"):
            _local.stack = []
        _local.stack.append(self.access)
        return self.access

    def __exit__(self, *exc) -> None:
        _local.stack.pop()


def scoped(func: Callable[[dict, Path], str]) -> Callable[[dict, Path], str]:
    """A tool function that always runs with a current Access: the caller's (run_tool's) or, for a direct call,
    one whose only allowed directory is `cwd`."""
    @functools.wraps(func)
    def wrapper(args: dict, cwd: Path) -> str:
        if current() is not None:
            return func(args, cwd)
        with using(Access(Scope([cwd]))):
            return func(args, cwd)
    return wrapper


def _access() -> Access:
    acc = current()
    return acc if acc is not None else Access(Scope([os.getcwd()]))


def _tool_error(msg: str) -> Exception:
    from .tools import ToolError  # here: tools.py imports this module

    return ToolError(msg)


def refused_message(path: str | os.PathLike, reason: str) -> str:
    if reason in OWN_CODE_REASONS:
        return f"{path} is refused for writing: it is {reason}. {OWN_CODE_HELP}"
    return (f"{path} is an always-refused sensitive path ({reason}). shh-code's file tools never read, list or "
            "change it, and the user cannot approve it; do not try to reach it another way.")


def outside_message(real: str | os.PathLike, scope: Scope) -> str:
    return (f"{real} is outside the directories this session may use ({scope.describe_roots()}) and the user has "
            "not allowed it for this call")


def guard(path: str | os.PathLike, *, links: bool = True, write: bool = False) -> Path:
    """The real path of `path` if the current call may use it; otherwise ToolError (always refused, or outside
    the allowed directories and not granted). write=True: also refused inside shh-code's own installation
    (Scope.own_code_reason)."""
    acc = _access()
    reason = acc.scope.lexical_reason(path)
    if reason:
        raise _tool_error(refused_message(path, reason))
    real = os.path.realpath(os.path.abspath(os.fspath(path)))
    reason = acc.scope.refused_reason(path, real, links=links)
    if not reason and write:
        reason = acc.scope.own_code_reason(path, real, links=links)
    if reason:
        raise _tool_error(refused_message(path, reason))
    if not acc.allows(real):
        raise _tool_error(outside_message(real, acc.scope))
    return Path(real)


def walk_ok(path: str | os.PathLike, *, check_refused: bool = True) -> bool:
    """For a directory walk (Glob, Grep, LS): whether an entry may be listed or entered. A symlink counts by
    where it leads; check_refused=False skips the table for a plain entry of a directory known to hold no
    refused path (Scope.has_refused_below)."""
    acc = _access()
    s = os.fspath(path)
    if os.path.islink(s):
        real = os.path.realpath(s)
        return acc.scope.refused_reason(s, real) is None and acc.allows(real)
    if not check_refused:
        return True
    return acc.scope.refused_reason(s, s, links=False) is None


def fd_path(fd: int) -> str | None:
    """Where an open file really is, from the kernel: /proc/self/fd on Linux, F_GETPATH on macOS; None if
    neither works."""
    if sys.platform == DARWIN:
        try:
            import fcntl

            raw = fcntl.fcntl(fd, getattr(fcntl, "F_GETPATH", 50), b"\0" * 1024)
            return os.fsdecode(raw.split(b"\0", 1)[0]) or None
        except (OSError, ImportError, ValueError):
            return None
    try:
        p = os.readlink(f"/proc/self/fd/{fd}")
    except OSError:
        return None
    if p.endswith(" (deleted)"):
        p = p[:-len(" (deleted)")]
    return p if p.startswith("/") else None


def verify_fd(fd: int, path: str | os.PathLike, real: Path) -> None:
    """After the open: the file must still be inside what the call may use (TOCTOU). Raises ToolError."""
    acc = _access()
    where = fd_path(fd)
    if where is None:  # no way to ask the kernel: the file opened must be the one that was checked
        try:
            st, now = os.fstat(fd), os.stat(real)
        except OSError:
            raise _tool_error(f"{path} changed while it was being opened; not used") from None
        if (st.st_dev, st.st_ino) != (now.st_dev, now.st_ino):
            raise _tool_error(f"{path} changed while it was being opened; not used")
        return
    reason = acc.scope.refused_reason(where, where, links=False)
    if reason:
        raise _tool_error(refused_message(path, reason))
    if not acc.allows(where):
        raise _tool_error(f"{path} turned out to be {where} once opened (it changed after it was checked), which "
                          f"is outside the directories this session may use; not used")


def fd_in_dir(fd: int, real_dir: str | os.PathLike) -> bool:
    """Whether an open file sits directly in this real directory (True when the kernel cannot say)."""
    where = fd_path(fd)
    if where is None:
        return True
    ci = _access().scope.case_insensitive
    return _fold(os.path.dirname(where), ci) == _fold(os.fspath(real_dir), ci)


def open_checked(path: str | os.PathLike, flags: int, mode: int = 0o666) -> tuple[int, Path]:
    """Open `path` for the current call: guard() it, open its real path with O_NOFOLLOW (a last component
    swapped for a symlink fails) and verify the open file's real location. Returns (fd, real path)."""
    real = guard(path)
    flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(real, flags, mode)
    except OSError as e:
        if e.errno == errno.ELOOP:
            raise _tool_error(f"{path} was replaced by a symlink after it was checked; not used") from None
        raise
    try:
        verify_fd(fd, path, real)
    except BaseException:
        os.close(fd)
        raise
    return fd, real


# ---------------------------------------------------------------- what a tool call touches

@dataclass(frozen=True)
class Target:
    path: Path  # as the call names it (absolute)
    verb: str  # "read", "write", "list" or "search", for the question


_FILE_ARGS: dict[str, tuple[tuple[str, str], ...]] = {
    "Read": (("path", "read"),), "Write": (("path", "write"),), "Edit": (("path", "write"),),
    "MultiEdit": (("path", "write"),), "FileInfo": (("path", "read"),), "Diff": (("path", "read"),
                                                                                  ("other_path", "read")),
    "Data": (("path", "read"),),
}
_DIR_ARGS = {"Glob": "list", "Grep": "search", "LS": "list"}
SCOPED_TOOLS = frozenset({*_FILE_ARGS, *_DIR_ARGS, "Git"})
WRITE_TOOLS = frozenset(name for name, args in _FILE_ARGS.items() if any(v == "write" for _, v in args))


def _abs(raw, cwd: Path) -> Path | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    p = Path(os.path.expanduser(raw.strip()))
    return p if p.is_absolute() else Path(cwd) / p


def split_glob(pattern: str) -> tuple[str, str]:
    """A glob's leading literal directories that climb out (../ or ~) and the rest: ("../other", "*.py") for
    "../other/*.py"; ("", pattern) for a pattern that stays below its directory."""
    parts = pattern.split("/")
    lead = []
    for part in parts[:-1]:
        if _has_magic(part) or "{" in part:
            break
        lead.append(part)
    if not lead or not any(p in ("..", "~") or p.startswith("~") for p in lead):
        return "", pattern
    return "/".join(lead), "/".join(parts[len(lead):])


def call_targets(name: str, args: dict, cwd: Path) -> list[Target]:
    """The paths a call of a file tool would touch, as they can be known before it runs (the tool checks
    again itself, at use time)."""
    if not isinstance(args, dict):
        return []
    out: list[Target] = []
    if name in _FILE_ARGS:
        for key, verb in _FILE_ARGS[name]:
            p = _abs(args.get(key), cwd)
            if p is not None:
                out.append(Target(p, verb))
    elif name in _DIR_ARGS:
        p = _abs(args.get("path"), cwd) or Path(cwd)
        whole = None
        if name == "Glob" and isinstance(args.get("pattern"), str):
            lead, rest = split_glob(args["pattern"].strip())
            if lead:
                p = Path(os.path.expanduser(lead)) if lead.startswith("~") else p / lead
            whole = os.path.join(p, rest) if rest else None
        if whole is not None and process_info_reason(whole):  # /proc/*/environ: refused, never asked about
            out.append(Target(Path(whole), _DIR_ARGS[name]))
        out.append(Target(p, _DIR_ARGS[name]))
    elif name == "Git":
        from .safetools import git_targets

        out += [Target(p, "read") for p in git_targets(args, Path(cwd))]
    return out

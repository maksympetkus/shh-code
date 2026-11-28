"""Project instructions from AGENTS.md, SHH.md and SHH.local.md files.

Read at startup (code mode only), and again at every compaction (Agent.reload_instructions, with the same load()
and the same scope, so edits made during the session apply from then on), in this order, and concatenated:

  1. the user level, ~/.shh (SHH_HOME when set): AGENTS.md, SHH.md, SHH.local.md;
  2. each directory from the project root down to the current directory, outer first. The project root is the
     enclosing git work tree (the nearest parent holding .git); outside one only the current directory is
     looked at. In each of these directories the files are AGENTS.md, .shh/AGENTS.md, SHH.md, .shh/SHH.md,
     SHH.local.md, .shh/SHH.local.md (PROJECT_NAMES): the three names in that order, each one beside the
     directory's own .shh/ copy, which comes after it.

A later file overrides an earlier one where they conflict, and the header in front of each file's text says so.
AGENTS.md is the name other tools share and the one /init writes; SHH.md is for shh-code only; SHH.local.md is
for your own notes on a project and belongs in .gitignore (gitignore_hint says so, once per run, when it is not
ignored).

Below the current directory nothing is read at startup. The files of a subdirectory (the same PROJECT_NAMES) are
loaded lazily instead (load_lazy), the first time an agent's file tool (Read, Write, Edit, MultiEdit, LS, Glob,
Grep, FileInfo, Diff, Data, Git: whatever scope.call_targets knows the paths of) touches a file in that directory or
below it; Bash commands are not parsed for paths and never load any. Each file is loaded once per conversation (an
agent's own: a sub-agent's lazy loads stay in its context). The agent appends them to that tool result in an
<instructions_loaded> block (lazy_block). A file that the call is a Read of, and whose whole text that Read already
shows, keeps its header in the block but gets a pointer to the Read output (SHOWN_NOTE and the file's length)
instead of a second copy; a partial or clipped Read, a file with imports, or one bigger than the budget left gets
the full text (cut to the budget). A pointer counts against the budget at the file's full length. The block is part
of the conversation, so the session file keeps it and a resumed session has it again (loaded_in tells which files a
conversation already holds). Only files that were there when the session started are trusted: InstructionTree takes
a snapshot of the candidate files below the current directory at startup (path, real path, device, inode, size,
mtime, ctime; a bounded walk that skips SNAPSHOT_SKIP and stops after SNAPSHOT_MAX_ENTRIES directory entries or
SNAPSHOT_MAX_SECONDS), and a file that is not in it, or no longer matches it, is not loaded ("changed during this
session"), so nothing the model writes can become instructions. When the walk was cut short, a file it did not reach
is not loaded either. One snapshot is kept per directory for the whole run (a /mode switch back to code mode does
not take a new one, and does not read the startup files again either: cli._load_instructions reuses the run's first
reading; only a compaction reads them again).

Imports. A line that holds nothing but @path (up to three spaces of indent, no spaces in the path) is replaced,
in place, by the text of that file, between "[imported from ...]" and "[end of ...]" lines. The path is
relative to the directory of the file that holds the line, or starts with ~/ or /. To tell an import from a
mention (@alice on a line of its own) the path has to look like one: it starts with ~/, / or ./, or contains a
slash or a dot. Lines inside ``` or ~~~ fences are never imports, nor is an @ in the middle of a line (an
e-mail address, @decorator in prose). Imports nest MAX_IMPORT_DEPTH deep; a file already included (a cycle, or
the same file imported twice) is not included again. An import that cannot be used is replaced by a one-line
"[@path not imported: why]" note and a warning; it never stops the rest from loading. The imports of a lazily
loaded file follow the same rules, and one whose file was created or changed (mtime or ctime) after the session
started is not imported.

What an import may reach: for a project file, the session's directories (the project directory, --add-dir and
sandbox.additional_dirs) and the instructions' project root; for a user-level file, the top level of ~/.shh
and the session's directories. Every file, top-level ones included, is checked by its lexical and its real path
(symlinks resolved) against the always-refused sensitive table of scope.py and the key-file guard (an API key,
the cache secret, the session key, anything under the sessions directory), then opened with O_NOFOLLOW and
checked again where the open file actually is. The one exception: user-level files may come from shh-code's own
home directory (~/.shh), which the table refuses to the tools, but only from its top level (SHH.md, AGENTS.md,
SHH.local.md and files beside them), never from keys/, sessions/, memory/ or state/. A lazily loaded file must
also be inside the session's directories itself.

The startup text, imports included, is capped at MAX_CHARS, with a note at the cut; once the cap is reached no
further import is read. Lazy loads have a MAX_CHARS budget of their own per conversation. Loaded secrets are
redacted like tool output.
"""
from __future__ import annotations

import os
import re
import stat
import subprocess
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

from .cachesalt import config_dir
from .keyfile import is_key_file
from .settings import display_path
from .usage import approx_tokens

FILE_NAME = "AGENTS.md"  # the one /init writes
LOCAL_NAME = "SHH.local.md"
FILE_NAMES = (FILE_NAME, "SHH.md", LOCAL_NAME)  # reading order within one place: later overrides earlier
SHH_DIR = ".shh"
# in a project directory each name is also looked for in its .shh/ subdirectory, right after the plain one
PROJECT_NAMES = tuple(n for name in FILE_NAMES for n in (name, f"{SHH_DIR}/{name}"))
MAX_CHARS = 32_000
MAX_IMPORT_DEPTH = 3
PRECEDENCE_NOTE = "later files override earlier ones where they conflict"

_IMPORT_RE = re.compile(r"^ {0,3}@(\S+)\s*$")
_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


def find_project_root(cwd: str | os.PathLike | None = None) -> Path:
    """The nearest directory at or above `cwd` that holds .git (a directory or a worktree's file), else cwd."""
    start = Path(os.path.realpath(cwd if cwd is not None else os.getcwd()))
    for d in (start, *start.parents):
        if os.path.lexists(d / ".git"):
            return d
    return start


def _project_dirs(start: Path) -> list[Path]:
    """The directories from the project root down to `start` (a real path), outer first."""
    root = find_project_root(start)
    dirs = [start]
    d = start
    while d != root and d.parent != d:
        d = d.parent
        dirs.append(d)
    return list(reversed(dirs))


def candidate_files(cwd: str | os.PathLike | None = None) -> list[Path]:
    """Every place an instructions file is looked for at startup, in reading order (user level first, then
    outer to inner; within each place AGENTS.md, SHH.md, SHH.local.md, each project one followed by its .shh/
    copy)."""
    start = Path(os.path.realpath(cwd if cwd is not None else os.getcwd()))
    return [*(config_dir() / n for n in FILE_NAMES), *(d / n for d in _project_dirs(start) for n in PROJECT_NAMES)]


@dataclass
class Instructions:
    text: str | None = None  # what the agent gets (None: no file found)
    loaded: list[str] = field(default_factory=list)  # display paths of the files read, imports included, in order
    warnings: list[str] = field(default_factory=list)
    local_files: list[Path] = field(default_factory=list)  # project SHH.local.md files read (for gitignore_hint)
    real: list[str] = field(default_factory=list)  # real paths of the files read, imports included
    skipped: list[str] = field(default_factory=list)  # lazy loads: "not loaded: <path> (why)" notes
    tree: InstructionTree | None = None  # the snapshot for lazy loads (load(..., lazy=True))
    # lazy loads: characters to count against the conversation's budget: the text, plus for a file given as a
    # pointer (shown_note) its full length rather than the pointer's
    counted: int = 0


def _display(path: Path, cwd: Path) -> str:
    """How a file is named on screen: relative to the current directory when it is in the project (so a parent
    directory's file is "../SHH.md"), with ~ for the home directory, absolute otherwise."""
    try:
        return str(path.relative_to(cwd))
    except ValueError:
        pass
    root = find_project_root(cwd)
    if Path(path).is_relative_to(root) and Path(os.path.realpath(cwd)).is_relative_to(root):
        return os.path.relpath(path, os.path.realpath(cwd))
    return display_path(path)


class _Refused(ValueError):
    pass


class _Loader:
    def __init__(self, here: Path, scope, max_chars: int) -> None:
        from .scope import Scope

        self.here = here
        self.root = find_project_root(here)
        self.scope = scope if scope is not None else Scope([here])
        self.cfg = Path(os.path.realpath(config_dir()))
        self.cfg_lexical = Path(os.path.abspath(config_dir()))
        self.max_chars = max_chars
        self.used = 0
        self.seen: set[str] = set()
        self.out = Instructions()
        # lazy loads: called on each file once it is open (real path, its fstat, imported); a reason refuses it
        self.check: Callable[[str, os.stat_result, bool], str | None] | None = None
        # lazy loads: real path -> what the tool result that brought the file in already shows of it (a Read's
        # output); a file whose whole text is exactly that gets SHOWN_NOTE in place of a second copy
        self.shown: dict[str, str] = {}
        self.pointed = 0  # characters the pointers stand for beyond their own length

    # -- checks

    def _in(self, path: str, base: Path) -> bool:
        return self.scope._inside(path, str(base))

    def _in_cfg(self, path: str) -> bool:
        """Directly in the user-level directory (~/.shh), not in one of its subdirectories (keys/, sessions/...)."""
        parent = os.path.dirname(os.path.normpath(path))
        return any(self._in(parent, base) and self._in(str(base), Path(parent))
                   for base in (self.cfg, self.cfg_lexical))

    def refusal(self, lexical: str, real: str, user: bool) -> str | None:
        """Why this file may never be read (sensitive or a key file), or None."""
        from .scope import APP_REASON

        if is_key_file(Path(lexical)) or is_key_file(Path(real)):
            return "it is (or points to) a key or secret file"
        for p in (lexical, real):
            reason = self.scope.lexical_reason(p)
            if reason and not (user and reason == APP_REASON and self._in_cfg(p)):
                return f"it is an always-refused sensitive path ({reason})"
        if not (user and self._in_cfg(real)):  # the table again, by inode for a hard link
            reason = self.scope.refused_reason(real, real)
            if reason:
                return f"it is an always-refused sensitive path ({reason})"
        return None

    def allowed(self, real: str, user: bool) -> bool:
        """Whether an import's real path is inside what imports from this kind of file may reach."""
        if self.scope.allows(real) or self._in(real, self.root):
            return True
        return user and self._in_cfg(real)

    def read(self, path: Path, user: bool, imported: bool) -> tuple[str, str]:
        """(text, real path); raises _Refused, OSError or ValueError."""
        lexical = os.path.abspath(path)
        real = os.path.realpath(lexical)
        why = self.refusal(lexical, real, user)
        if why:
            raise _Refused(f"refused: {why}")
        if imported and not self.allowed(real, user):
            raise _Refused(f"refused: {display_path(real)} is outside the directories instructions may import from")
        fd = os.open(real, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
                     | getattr(os, "O_CLOEXEC", 0))
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError("not a regular file")
            self._verify(fd, st, real, user, imported)
            why = self.check(real, st, imported) if self.check is not None else None
            if why:
                raise _Refused(why)
            with os.fdopen(fd, "rb", closefd=False) as f:
                raw = f.read(self.max_chars * 4 + 4)  # enough for max_chars characters of UTF-8
        finally:
            os.close(fd)
        return raw.decode("utf-8", errors="replace"), real

    def _verify(self, fd: int, st: os.stat_result, real: str, user: bool, imported: bool) -> None:
        """After the open: the file must be the one checked (a directory swapped for a symlink is caught)."""
        from .scope import fd_path

        where = fd_path(fd)
        if where is None:
            now = os.stat(real)
            if (st.st_dev, st.st_ino) != (now.st_dev, now.st_ino):
                raise _Refused("refused: it changed while it was being opened")
            return
        why = self.refusal(where, where, user)
        if why or (imported and not self.allowed(where, user)):
            raise _Refused(f"refused: it turned out to be {display_path(where)} once opened")

    # -- loading

    def top(self, path: Path, user: bool) -> str | None:
        if not os.path.lexists(path):
            return None
        real = os.path.realpath(path)
        if real in self.seen:
            return None
        shown = _display(path, self.here)
        try:
            text, real = self.read(path, user, imported=False)
        except (OSError, ValueError) as e:
            why = e.strerror if isinstance(e, OSError) and e.strerror else str(e)
            self.out.warnings.append(f"warning: skipping {shown}: {why}")
            return None
        self.seen.add(real)
        self.out.loaded.append(shown)
        self.out.real.append(real)
        if not user and path.name == LOCAL_NAME:
            self.out.local_files.append(path)
        self.used += len(text)
        body = self.expand(text, path, user, depth=1, stack=(real,))
        # the pointer only for a file that fits the budget left whole: one that would have been cut short gets
        # the (truncated) full text as before, so the pointer never lets a file past the budget
        if not user and body == text and self.used <= self.max_chars and self._already_shown(real, text):
            body = shown_note(len(text))
            self.pointed += len(text) - len(body)
        return f"# Instructions from {display_path(path)} ({PRECEDENCE_NOTE})\n\n{body.strip()}\n"

    def _already_shown(self, real: str, text: str) -> bool:
        """Whether this call's result already shows all of this file, exactly as read here (from the open file
        checked against the startup snapshot). A partial or clipped Read, a redacted secret or a stripped control
        character all make the two differ, and then the text is given in full."""
        from .tools import full_read_view  # tools imports this module

        shown = self.shown.get(real)
        return shown is not None and bool(text.strip()) and shown == full_read_view(text)

    def expand(self, text: str, path: Path, user: bool, depth: int, stack: tuple[str, ...]) -> str:
        out = [line if token is None else self.import_(token, path, user, depth, stack)
               for line, token in _scan_imports(text)]
        return "\n".join(out)

    def import_(self, token: str, parent: Path, user: bool, depth: int, stack: tuple[str, ...]) -> str:
        target = _import_target(token, parent)
        shown = _display(target, self.here)

        def skip(why: str) -> str:
            self.out.warnings.append(f"warning: {_display(parent, self.here)}: not importing @{token}: {why}")
            return f"[@{token} not imported: {why}]"

        if depth > MAX_IMPORT_DEPTH:
            return skip(f"imports nest at most {MAX_IMPORT_DEPTH} deep")
        if self.used >= self.max_chars:
            return skip(f"the instructions already reach their cap of {approx_tokens(self.max_chars)}")
        if not os.path.lexists(target):
            return skip("no such file")
        real = os.path.realpath(target)
        if real in stack:
            return skip("it imports itself (an import cycle)")
        if real in self.seen:
            return f"[@{token}: already included above]"
        try:
            text, real = self.read(target, user, imported=True)
        except (OSError, ValueError) as e:
            return skip(e.strerror if isinstance(e, OSError) and e.strerror else str(e))
        self.seen.add(real)
        self.out.loaded.append(shown)
        self.out.real.append(real)
        self.used += len(text)
        # an imported file is user-level only if it is itself at the top of ~/.shh: a project file that a
        # user-level file imports gets a project file's reach for its own imports
        body = self.expand(text, target, user and self._in_cfg(real), depth + 1, (*stack, real))
        return f"[imported from {display_path(target)}]\n{body.strip()}\n[end of {display_path(target)}]"


def _looks_like_path(token: str) -> bool:
    return token.startswith(("~/", "/", "./", "../")) or "/" in token or "." in token


def _scan_imports(text: str) -> Iterable[tuple[str, str | None]]:
    """Each line of `text` with the @path it imports (None for a line that is not an import): not inside ``` or
    ~~~ fences, and only a token that looks like a path (_looks_like_path)."""
    fence = None
    for line in text.split("\n"):
        m = _FENCE_RE.match(line)
        if fence is None and m and not (m.group(1)[0] == "`" and "`" in m.group(2)):
            fence = m.group(1)
        elif fence is not None and m and m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence) \
                and not m.group(2).strip():
            fence = None
        elif fence is None:
            im = _IMPORT_RE.match(line)
            if im and _looks_like_path(im.group(1)):
                yield line, im.group(1)
                continue
        yield line, None


def _import_target(token: str, parent: Path) -> Path:
    """The file an @token in `parent` names: relative to parent's directory unless it starts with ~/ or /."""
    target = Path(os.path.expanduser(token)) if token.startswith("~/") else Path(token)
    if not target.is_absolute():
        target = parent.parent / target
    return Path(os.path.normpath(target))


# ---------------------------------------------------------------- changes to instruction files

INSTRUCTION_WARNING = "warning: instruction file, its text steers every future session in this project"
_SCAN_BYTES = 4 * MAX_CHARS  # what is read of a file to find its imports (the load uses at most MAX_CHARS)


def import_targets(files: Iterable[str | os.PathLike]) -> set[str]:
    """Real paths of every file the @imports of `files` name, nested MAX_IMPORT_DEPTH deep as the load nests them,
    whether the file exists yet or not: a file created now is imported by the next session. Never a directory
    or anything else that is not a regular file (an `@docs/` or `@./` names no file, and must not make a whole
    tree read-only in the sandbox). Files are looked
    into the way the load would read them: regular files only, never a key file or an always-refused path (the
    top level of ~/.shh excepted, as for user-level instructions)."""
    from .scope import Scope

    table = Scope()
    cfg = os.path.realpath(config_dir())
    out: set[str] = set()
    done: set[str] = set()
    todo = [(Path(f), 1) for f in files]
    while todo:
        path, depth = todo.pop()
        real = os.path.realpath(path)
        if real in done:
            continue
        done.add(real)
        if is_key_file(path) or (os.path.dirname(real) != cfg and table.refused_reason(path, real)):
            continue
        try:
            fd = os.open(real, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0))
        except OSError:
            continue
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):  # never wait on a FIFO or read a device
                continue
            text = os.read(fd, _SCAN_BYTES).decode("utf-8", "replace")
        except OSError:
            continue
        finally:
            os.close(fd)
        for _line, token in _scan_imports(text):
            if token is None:
                continue
            target = _import_target(token, path)
            real_target = os.path.realpath(target)
            if _missing_or_regular(real_target):  # never a directory: `@docs/` must not make a tree read-only
                out.add(real_target)
            if depth < MAX_IMPORT_DEPTH:
                todo.append((target, depth + 1))
    return out


def _missing_or_regular(path: str) -> bool:
    """Whether `path` (a real path) is a regular file or does not exist: what an import may name and be guarded."""
    try:
        return stat.S_ISREG(os.stat(path).st_mode)
    except FileNotFoundError:
        return True
    except OSError:
        return False


def is_instruction_file(path: str | os.PathLike, cwd: str | os.PathLike, tree: InstructionTree | None = None) -> bool:
    """Whether writing `path` changes what a session in `cwd` reads as instructions: a file named AGENTS.md,
    SHH.md or SHH.local.md (by its name or by its real path's; case-insensitively where the file system is), or
    a file that an @import of the startup files or of the snapshot's files (`tree`) names, directly or nested."""
    from .scope import case_insensitive_for

    lexical = os.path.abspath(os.path.join(os.fspath(cwd), os.fspath(path)))
    real = os.path.realpath(lexical)
    ci = case_insensitive_for(os.path.dirname(lexical), os.path.dirname(real), cwd)
    fold = (lambda s: s.casefold()) if ci else (lambda s: s)
    names = {fold(n) for n in FILE_NAMES}
    if fold(os.path.basename(lexical)) in names or fold(os.path.basename(real)) in names:
        return True
    files = [*candidate_files(cwd), *(Path(p) for p in (tree.files if tree is not None else ()))]
    return fold(real) in {fold(t) for t in import_targets(f for f in files if os.path.lexists(f))}


def load(cwd: str | os.PathLike | None = None, max_chars: int = MAX_CHARS, *, scope=None,
         lazy: bool = False) -> Instructions:
    """Read the instruction files for `cwd`. `scope` (scope.Scope) is the session's, which bounds imports; by
    default only the current directory (and the instructions' project root) may be imported from. `lazy`: also
    give the run's snapshot of the files below `cwd` (Instructions.tree), taken the first time it is asked for."""
    from .tools import redact

    here = Path(os.path.realpath(cwd if cwd is not None else os.getcwd()))
    loader = _Loader(here, scope, max_chars)
    parts = [loader.top(config_dir() / n, user=True) for n in FILE_NAMES]
    parts += [loader.top(d / n, user=False) for d in _project_dirs(here) for n in PROJECT_NAMES]
    out = loader.out
    if lazy:
        out.tree = tree_for(here)
        out.tree.startup = frozenset(out.real)
    found = [redact(p) for p in parts if p is not None]
    if not found:
        return out
    text = "\n".join(found)
    if len(text) > max_chars:
        total = len(text)
        text = text[:max_chars].rstrip() + f"\n\n[instructions truncated: showed {max_chars} of {total} characters]"
        out.warnings.append(f"warning: the instruction files hold {approx_tokens(total)}; only the first "
                            f"{approx_tokens(max_chars)} are used")
    out.text = text
    return out


# ---------------------------------------------------------------- reloading at compaction

_HEAD_RE = re.compile(r"^# Instructions from (.+) \(" + re.escape(PRECEDENCE_NOTE) + r"\)$", re.MULTILINE)
_IMPORT_SPAN_RE = re.compile(r"^\[imported from (.+)\]\n(.*?)\n\[end of \1\]$", re.MULTILINE | re.DOTALL)


def file_sections(text: str | None) -> dict[str, str]:
    """Path (as its header or import line names it) -> that file's own text, in a text load() made: each top-level
    file's section, with the text of what it imports taken out into the imported file's own entry."""
    out: dict[str, str] = {}
    if not text:
        return out

    def strip(body: str) -> str:
        def one(m: re.Match) -> str:
            out.setdefault(m.group(1), strip(m.group(2)))
            return f"[imported from {m.group(1)}]"
        return _IMPORT_SPAN_RE.sub(one, body)

    heads = list(_HEAD_RE.finditer(text))
    for i, m in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        out.setdefault(m.group(1), strip(text[m.end():end]))
    return out


def reload_changes(old: str | None, new: str | None, cwd: str | os.PathLike) -> list[str]:
    """What changed between two readings of the instructions, file by file ("AGENTS.md changed", "SHH.local.md
    added", "../SHH.md removed"), in reading order with removals last; [] when the text is the same."""
    if (old or "") == (new or ""):
        return []
    here = Path(os.path.realpath(cwd))
    a, b = file_sections(old), file_sections(new)

    def name(p: str) -> str:
        return _display(Path(os.path.expanduser(p)), here)

    changes = [f"{name(p)} {'added' if p not in a else 'changed'}" for p in b if p not in a or a[p] != b[p]]
    changes += [f"{name(p)} removed" for p in a if p not in b]
    return changes or ["the text changed"]


# ---------------------------------------------------------------- lazy loads below the current directory

# directories the startup walk does not go into (their instruction files are never lazy-loaded)
SNAPSHOT_SKIP = frozenset({".git", "node_modules", ".venv", "venv", "__pycache__", ".tox", ".mypy_cache",
                           ".pytest_cache", ".ruff_cache"})
SNAPSHOT_MAX_ENTRIES = 100_000  # directory entries looked at, files and directories alike
SNAPSHOT_MAX_SECONDS = 2.0
CHANGED = "changed during this session"
CREATED = "created during this session"
LAZY_TAG = "instructions_loaded"
# in a lazy load, the body of a file that the Read which brought it in already showed in full (load_lazy's `shown`)
SHOWN_NOTE = ("[not repeated here: this file's text is the Read output above, in this same tool result. shh-code "
              "checked that it shows the whole file, unchanged since the session started; follow it as this file.]")
# ... followed by the file's length (shown_note), which loaded_in counts against the budget on resume
_SHOWN_RE = re.compile(r"^" + re.escape(SHOWN_NOTE) + r" \((\d{1,9}) characters\)$", re.MULTILINE)


def shown_note(length: int) -> str:
    return f"{SHOWN_NOTE} ({length} characters)"


@dataclass(frozen=True)
class Stamp:
    """What a candidate file was at startup; a lazy load needs the very same file."""
    real: str
    dev: int
    ino: int
    size: int
    mtime_ns: int
    ctime_ns: int


def _stamp(st: os.stat_result, real: str) -> Stamp:
    return Stamp(real, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


class InstructionTree:
    """The snapshot of the instruction files below `here` (the real current directory) taken at startup: the
    only files load_lazy will read. The walk goes breadth first, never follows a symlinked directory, skips
    SNAPSHOT_SKIP and stops after `max_entries` entries or `max_seconds` (then `truncated` is set, and what it
    did not reach is not loaded). `started_ns` is taken before the walk: an import whose file was created or
    changed after it is not imported. `startup`: real paths of the files the startup load read."""

    def __init__(self, here: str | os.PathLike, *, max_entries: int | None = None,
                 max_seconds: float | None = None) -> None:
        self.here = Path(os.path.realpath(here))
        self.started_ns = time.time_ns()
        self.files: dict[str, Stamp] = {}
        self.truncated = False
        self.entries = 0
        self.startup: frozenset[str] = frozenset()
        self._walk(SNAPSHOT_MAX_ENTRIES if max_entries is None else max_entries,
                   SNAPSHOT_MAX_SECONDS if max_seconds is None else max_seconds)

    def _walk(self, max_entries: int, max_seconds: float) -> None:
        deadline = time.monotonic() + max_seconds
        names = set(FILE_NAMES)
        todo = deque([str(self.here)])
        while todo:
            try:
                with os.scandir(todo.popleft()) as it:
                    for e in it:
                        self.entries += 1
                        if self.entries > max_entries or time.monotonic() > deadline:
                            self.truncated = True
                            return
                        try:
                            if e.is_dir(follow_symlinks=False):
                                if e.name not in SNAPSHOT_SKIP:
                                    todo.append(e.path)
                            elif e.name in names:
                                st = os.stat(e.path)  # a symlink: what a read would get
                                if stat.S_ISREG(st.st_mode):
                                    self.files[e.path] = _stamp(st, os.path.realpath(e.path))
                        except OSError:
                            continue
            except OSError:
                continue

    def verdict(self, path: Path) -> tuple[str, Stamp | None]:
        """("ok", stamp) for a file in the snapshot that is still the same; else (why it is not loaded, None),
        why being "" for one that is not to be mentioned (in a skipped directory)."""
        s = self.files.get(str(path))
        if s is None:
            try:
                parts = path.relative_to(self.here).parts
            except ValueError:
                return "", None
            if any(p in SNAPSHOT_SKIP for p in parts[:-1]):
                return "", None
            return ("the startup scan did not reach it" if self.truncated else CREATED), None
        try:
            now = _stamp(os.stat(path), os.path.realpath(path))
        except OSError:
            return "", None
        return ("ok", s) if now == s else (CHANGED, None)

    def candidates(self, target: str | os.PathLike) -> list[Path]:
        """The files that may apply to a tool call's `target` (a file or a directory), outer first: those of every
        directory below `here` down to the target's own (a file's directory), as they exist now."""
        real = Path(os.path.realpath(target))
        d = real if real.is_dir() else real.parent
        try:
            rel = d.relative_to(self.here)
        except ValueError:
            return []
        out, cur = [], self.here
        for part in rel.parts:
            cur = cur / part
            out += [cur / n for n in PROJECT_NAMES if os.path.lexists(cur / n)]
        return out


_TREES: dict[str, InstructionTree] = {}  # one snapshot per directory for the run


def tree_for(here: str | os.PathLike) -> InstructionTree:
    key = os.path.realpath(here)
    if key not in _TREES:
        _TREES[key] = InstructionTree(key)
    return _TREES[key]


def snapshot_files() -> list[str]:
    """The instruction files of every startup snapshot taken in this run (tree_for), as listed then."""
    return [f for t in list(_TREES.values()) for f in t.files]


def load_lazy(tree: InstructionTree, targets: Iterable[str | os.PathLike], done: set[str], noted: set[str], *,
              scope=None, budget: int = MAX_CHARS, shown: dict[str, str] | None = None) -> Instructions:
    """The instruction files below the current directory that `targets` (the paths of one tool call) bring in
    and that this conversation does not hold yet. `done`: real paths already in the conversation (the startup
    files are added from the tree); `noted`: files whose "not loaded" note was given. Both are updated. `budget`:
    characters left of the conversation's lazy-load budget. `shown`: real path -> what the call's own result shows
    of that file (a Read's output, before tag escaping); a file it shows whole and unclipped, without imports, and
    that fits the budget left whole, is loaded (framed and counted as loaded) with shown_note as its body instead
    of its text a second time; the result's `counted` still charges its full length to the budget."""
    from .tools import redact

    candidates = list(dict.fromkeys(p for t in targets for p in tree.candidates(t)))
    loader = _Loader(tree.here, scope, max(budget, 0))
    loader.seen = set(done) | tree.startup
    loader.shown = dict(shown or {})
    out = loader.out
    expect: list[Stamp | None] = [None]

    def check(real: str, st: os.stat_result, imported: bool) -> str | None:
        if imported:
            return CHANGED if max(st.st_mtime_ns, st.st_ctime_ns) >= tree.started_ns else None
        return None if expect[0] is not None and _stamp(st, real) == expect[0] else CHANGED

    loader.check = check
    parts = []
    for path in candidates:
        real = os.path.realpath(path)
        if real in loader.seen or str(path) in noted:
            continue
        why, s = tree.verdict(path)
        if why == "ok" and not loader.scope.allows(real):
            why = "it is outside the allowed directories"
        if why == "ok" and loader.used >= loader.max_chars:
            why = f"the {MAX_CHARS}-character budget for instructions loaded during a session is used up"
        if why != "ok":
            noted.add(str(path))
            if why:
                out.skipped.append(f"not loaded: {_display(path, tree.here)} ({why})")
            continue
        expect[0] = s
        before = len(out.loaded)
        part = loader.top(path, user=False)
        if part is None and len(out.loaded) == before:
            noted.add(str(path))  # its warning was given; not tried again
        if part is not None:
            parts.append(redact(part))
    done.update(out.real)
    if parts:
        text = "\n".join(parts)
        if len(text) > loader.max_chars:
            total = len(text)
            text = text[:loader.max_chars].rstrip() + f"\n\n[instructions truncated: showed {loader.max_chars} " \
                                                      f"of {total} characters]"
        out.text = text
        out.counted = len(text) + loader.pointed
    return out


# the opening of the tag alone, whatever follows it (attributes, "/>", spaces), as webtools._WEB_TAG does
_LAZY_TAG_RE = re.compile(r"<\s*(/?)\s*(" + LAZY_TAG + r")\b", re.IGNORECASE)
_LAZY_BLOCK_RE = re.compile(r"<" + LAZY_TAG + r">\n(.*?)\n</" + LAZY_TAG + r">", re.DOTALL)
_LAZY_FILE_RE = re.compile(r"^(?:# Instructions from (.+) \(" + re.escape(PRECEDENCE_NOTE) + r"\)"
                           r"|\[imported from (.+)\])$", re.MULTILINE)


def escape_lazy_tag(text: str) -> str:
    """Tool output (and file text) cannot open or close an <instructions_loaded> block of its own."""
    return _LAZY_TAG_RE.sub(lambda m: "<\\" + m.group(1) + m.group(2), text)


def lazy_block(found: Instructions) -> str:
    """What is appended to the tool result that brought these files in. It goes in after the result was escaped,
    so the files' text and paths have both of shh-code's tags defused here (tools.escape_shh_tags)."""
    from .tools import escape_shh_tags  # tools imports this module

    paths = escape_shh_tags(", ".join(found.loaded))
    return (f"\n\n<{LAZY_TAG}>\nshh-code (not the tool) loaded these instruction files because this call touched "
            f"their directory: {paths}. Follow them for work in that directory, like the project "
            "instructions in the first message; a file closer to the files you work on wins over one further "
            f"out.\n\n{escape_shh_tags(found.text or '').strip()}\n</{LAZY_TAG}>")


def loaded_in(messages: Iterable[dict]) -> tuple[set[str], int]:
    """(real paths, characters) of the instruction files that lazy loads put in these messages."""
    real: set[str] = set()
    chars = 0
    for m in messages:
        content = m.get("content")
        if not isinstance(content, str) or LAZY_TAG not in content:
            continue
        for block in _LAZY_BLOCK_RE.finditer(content):
            chars += len(block.group(1))
            # a file given as a pointer counts at its full length, recorded after the pointer
            chars += sum(max(int(n.group(1)) - len(n.group(0)), 0) for n in _SHOWN_RE.finditer(block.group(1)))
            for f in _LAZY_FILE_RE.finditer(block.group(1)):
                real.add(os.path.realpath(os.path.expanduser(f.group(1) or f.group(2))))
    return real, chars


# ---------------------------------------------------------------- the SHH.local.md hint

_hint_shown = False  # once per run


def _not_ignored(path: Path, root: Path, untrusted) -> bool:
    """True only when git positively says `path` is not ignored (exit 1). git is found by absolute path, never
    inside the session's directories, and runs with the Git tool's hardening; anything odd (no git, not a
    repository, a timeout) counts as "don't know" and gives False."""
    from .safetools import GIT_HARDENING, git_env
    from .sandbox import trusted_executable

    git = trusted_executable("git", untrusted=untrusted)
    if not git:
        return False
    try:
        rel = os.path.relpath(path, root)
        rc = subprocess.run([git, *GIT_HARDENING, "check-ignore", "-q", "--", rel], cwd=root, env=git_env(),
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            timeout=5, check=False).returncode
    except (OSError, ValueError, subprocess.SubprocessError):
        return False
    return rc == 1


def gitignore_hint(found: Instructions, cwd: str | os.PathLike | None = None, scope=None) -> str | None:
    """A gentle hint, the first time in a run that a project SHH.local.md is found that git does not ignore."""
    global _hint_shown
    if _hint_shown or not found.local_files:
        return None
    here = Path(os.path.realpath(cwd if cwd is not None else os.getcwd()))
    root = find_project_root(here)
    if not os.path.lexists(root / ".git"):
        return None
    untrusted = [root, here, *(scope.roots if scope is not None else ())]
    for path in found.local_files:
        if _not_ignored(path, root, untrusted):
            _hint_shown = True
            shown = _display(path, here)
            return (f"hint: {shown} is meant for your own notes, but git does not ignore it, so it could end up in "
                    f"a commit. Adding {LOCAL_NAME} to .gitignore keeps it local.")
    return None

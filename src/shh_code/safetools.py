"""Safe tools that save the model a trip through Bash: listing, file facts, diffs, data queries, a
calculator, dates, encodings, regex tests, read-only git, a todo list and multi-edit.

None of them touch the network. All except MultiEdit are read-only or pure functions and run without
a permission prompt. Every tool that takes a path refuses API key files, and listings never show a key
file's size, content or hash.
"""
from __future__ import annotations

import ast
import base64
import binascii
import codecs
import csv
import difflib
import hashlib
import io
import json
import math
import operator
import os
import re
import shlex
import stat
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import urllib.parse
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, InvalidOperation, localcontext
from fractions import Fraction
from pathlib import Path
from typing import IO, Any, cast
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from . import jsondepth, scope as _scope
from .keyfile import KEY_FILE_RE, is_key_file
from .scope import scoped
from .tools import (
    _API_KEY_WORD,
    MAX_RESULT_CHARS,
    SKIP_DIRS,
    Param,
    Tool,
    ToolError,
    _arg,
    _glob_regex,
    _is_binary,
    _kill_group,
    _refuse_key_file,
    _refuse_special,
    _resolve,
    _running,
    _running_lock,
    read_regular,
    truncate,
)


def _list_arg(args: dict, name: str, default: Any = ...) -> list:
    """An array argument; emulated tool calls may send it as a JSON string."""
    value = args.get(name)
    if value is None:
        if default is ...:
            raise ToolError(f"missing required argument '{name}'")
        return default
    if isinstance(value, str):
        try:
            value = jsondepth.loads(value)
        except (ValueError, RecursionError):  # incl. jsondepth.TooDeep
            raise ToolError(f"argument '{name}' must be a JSON array") from None
    if not isinstance(value, list):
        raise ToolError(f"argument '{name}' must be an array")
    return value


MAX_PROC_OUTPUT = 4 * 1024 * 1024


def _run_proc(argv: list[str], *, cwd: Path | None, env: dict, timeout: float, stdin: bytes | None = None,
              max_out: int = MAX_PROC_OUTPUT) -> tuple[int | None, bytes, bytes]:
    """Run a command without a shell in its own process group; returncode None means it timed out
    and was killed. Registered like Bash commands so a cancelled sub-agent kills it too. At most
    `max_out` bytes of stdout are kept: past that the process is killed (callers see len(out) == max_out),
    so a huge output never sits in memory. Stderr keeps its first max_out // 8 bytes."""
    proc = subprocess.Popen(argv, cwd=str(cwd) if cwd else None, env=env, start_new_session=True,
                            stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out_pipe, err_pipe = cast("IO[bytes]", proc.stdout), cast("IO[bytes]", proc.stderr)  # both PIPE above
    me = threading.get_ident()
    with _running_lock:
        _running[me] = proc
    bufs = (bytearray(), bytearray())

    def pump(stream, buf: bytearray, cap: int, kill: bool) -> None:
        fd = stream.fileno()
        try:
            while chunk := os.read(fd, 1 << 16):
                room = cap - len(buf)
                if len(chunk) > room:
                    buf += chunk[:max(room, 0)]
                    if kill:
                        _kill_group(proc)
                        return
                    continue  # keep draining stderr so the process never blocks on it
                buf += chunk
        except OSError:
            pass

    def feed() -> None:
        pipe = cast("IO[bytes]", proc.stdin)  # PIPE whenever there is stdin to feed
        try:
            pipe.write(cast(bytes, stdin))
        except (BrokenPipeError, OSError):
            pass
        finally:
            try:
                pipe.close()
            except OSError:
                pass

    threads = [threading.Thread(target=pump, args=(out_pipe, bufs[0], max_out, True), daemon=True),
               threading.Thread(target=pump, args=(err_pipe, bufs[1], max(max_out // 8, 4096), False),
                                daemon=True)]
    if stdin is not None:
        threads.append(threading.Thread(target=feed, daemon=True))
    try:
        for t in threads:
            t.start()
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_group(proc)
            proc.wait()
            return None, b"", b""
        finally:
            for t in threads:
                t.join(5)
        return proc.returncode, bytes(bufs[0]), bytes(bufs[1])
    except BaseException:
        _kill_group(proc)
        proc.wait()
        raise
    finally:
        for stream in (out_pipe, err_pipe):
            try:
                stream.close()
            except OSError:
                pass
        with _running_lock:
            _running.pop(me, None)


def _human(n: float) -> str:
    for unit in ("B", "K", "M", "G", "T"):
        if n < 1024 or unit == "T":
            return f"{n}{unit}" if unit == "B" else f"{n:.1f}{unit}"
        n /= 1024
    return str(n)


# ---------------------------------------------------------------- LS

MAX_LS_ENTRIES = 400
MAX_LS_DEPTH = 8


def _compile_ignore(line: str, base: Path):
    line = line.rstrip("\n").rstrip()
    if not line or line.startswith("#"):
        return None
    neg = line.startswith("!")
    if neg:
        line = line[1:]
    elif line.startswith(("\\#", "\\!")):
        line = line[1:]
    dir_only = line.endswith("/")
    line = line.rstrip("/")
    if not line:
        return None
    anchored = "/" in line
    try:
        rx = _glob_regex(line.lstrip("/"))
    except ToolError:  # an invalid range such as [z-a]: git ignores the line too
        return None
    return base, rx, neg, dir_only, anchored


def _read_ignores(d: Path) -> list:
    f = d / ".gitignore"
    try:
        if not f.is_file() or is_key_file(f):
            return []
        lines = read_regular(f, 1024 * 1024)[0].decode("utf-8", errors="replace").splitlines()[:5000]
    except (OSError, ToolError):
        return []
    return [r for r in (_compile_ignore(x, d) for x in lines) if r]


def _ignored(path: Path, is_dir: bool, rules: list) -> bool:
    result = False
    for base, rx, neg, dir_only, anchored in rules:
        if dir_only and not is_dir:
            continue
        try:
            rel = path.relative_to(base).as_posix()
        except ValueError:
            continue
        if rx.match(rel if anchored else path.name):
            result = not neg
    return result


def _parent_ignores(root: Path) -> list:
    """Rules from .gitignore files between the enclosing repository's top and root (exclusive)."""
    top = next((p for p in [root, *root.parents] if (p / ".git").exists()), None)
    if top is None or top == root:
        return []
    chain = [p for p in root.parents if p == top or p.is_relative_to(top)]
    return [r for d in reversed(chain) for r in _read_ignores(d)]


@scoped
def ls_tool(args: dict, cwd: Path) -> str:
    root = _resolve(args["path"], cwd) if args.get("path") else cwd
    depth = max(1, min(_arg(args, "depth", int, 2, coerce_int=True), MAX_LS_DEPTH))
    show_ignored = _arg(args, "show_ignored", bool, False)
    _refuse_key_file(root)
    _scope.guard(root)
    if not root.exists():
        raise ToolError(f"path not found: {root}")
    if not root.is_dir():
        raise ToolError(f"{root} is a file; use FileInfo for details")
    root = root.resolve()
    lines = [f"{root}/"]
    shown = more = ignored = 0

    def walk(d: Path, level: int, rules: list) -> None:
        nonlocal shown, more, ignored
        rules = rules + _read_ignores(d)
        try:
            entries = list(os.scandir(d))
        except OSError as err:
            lines.append("  " * level + f"[cannot list: {err.strerror}]")
            return
        entries.sort(key=lambda e: (not e.is_dir(follow_symlinks=False), e.name))
        access = _scope.current()
        check = access is None or access.scope.has_refused_below(str(d))
        for e in entries:
            p = Path(e.path)
            is_dir = e.is_dir(follow_symlinks=False)
            if not show_ignored and _ignored(p, is_dir, rules):
                ignored += 1
                continue
            if shown >= MAX_LS_ENTRIES:
                more += 1
                continue
            shown += 1
            pad = "  " * level
            if e.is_symlink():
                lines.append(f"{pad}{e.name}@ -> {os.readlink(e.path)}")
            elif check and not is_key_file(p) and not _scope.walk_ok(e.path):
                lines.append(f"{pad}{e.name}{'/' if is_dir else ''}  (always refused: not listed)")
            elif is_dir:
                skipped = e.name in SKIP_DIRS
                lines.append(f"{pad}{e.name}/" + ("  (not listed)" if skipped or level >= depth else ""))
                if not skipped and level < depth:
                    walk(p, level + 1, rules)
            elif is_key_file(p):
                lines.append(f"{pad}{e.name}  (" + ("API key file" if KEY_FILE_RE.search(e.name) else "secret file")
                             + ")")
            else:
                try:
                    size = _human(e.stat(follow_symlinks=False).st_size)
                except OSError:
                    size = "?"
                lines.append(f"{pad}{e.name}  {size}")

    walk(root, 1, _parent_ignores(root))
    notes = []
    if more:
        notes.append(f"{more} more entries not shown (list a subdirectory or lower depth)")
    if ignored:
        notes.append(f"{ignored} entries hidden by .gitignore")
    if notes:
        lines.append("(" + "; ".join(notes) + ")")
    return truncate("\n".join(lines))


# ---------------------------------------------------------------- FileInfo

MAX_HASH_BYTES = 512 * 1024 * 1024


@scoped
def fileinfo_tool(args: dict, cwd: Path) -> str:
    path = _resolve(args.get("path"), cwd)
    _refuse_key_file(path)
    _refuse_special(path)
    _scope.guard(path)  # a symlink is judged by where it leads
    if not path.exists() and not path.is_symlink():
        raise ToolError(f"path not found: {path}")
    st = path.lstat()
    mtime = datetime.fromtimestamp(st.st_mtime).astimezone().isoformat(timespec="seconds")
    out = [f"path: {path}"]
    if path.is_symlink():
        out.append(f"type: symlink -> {os.readlink(path)}")
        if not path.exists():
            return "\n".join(out + ["(target does not exist)"])
        st = path.stat()
    if path.is_dir():
        n: int | str
        try:
            n = len(os.listdir(path))
        except OSError:
            n = "?"
        out += ["type: directory", f"entries: {n}", f"modified: {mtime}", f"mode: {stat.filemode(st.st_mode)}"]
        return "\n".join(out)
    out += [f"size: {st.st_size} bytes ({_human(st.st_size)})", f"modified: {mtime}",
            f"mode: {stat.filemode(st.st_mode)}"]
    if not path.is_file():
        return "\n".join(out + ["type: special file (not read)"])
    if st.st_size > MAX_HASH_BYTES:
        return "\n".join(out + ["(too large to hash or count lines)"])
    h, lines, head, last, utf8 = hashlib.sha256(), 0, b"", b"", True
    dec = codecs.getincrementaldecoder("utf-8")()
    fd, _real = _scope.open_checked(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    if not stat.S_ISREG(os.fstat(fd).st_mode):  # swapped for a FIFO since the check above
        os.close(fd)
        return "\n".join(out + ["type: special file (not read)"])
    with os.fdopen(fd, "rb") as f:
        while chunk := f.read(1 << 20):
            if not head:
                head = chunk[:8192]
            h.update(chunk)
            lines += chunk.count(b"\n")
            last = chunk[-1:]
            if utf8:
                try:
                    dec.decode(chunk)
                except UnicodeDecodeError:
                    utf8 = False
    if last and last != b"\n":
        lines += 1
    binary = _is_binary(head)
    out.append("content: " + ("binary" if binary else "text" + (", UTF-8" if utf8 else ", not valid UTF-8")))
    if not binary:
        out.append(f"lines: {lines}")
    out.append(f"sha256: {h.hexdigest()}")
    return "\n".join(out)


# ---------------------------------------------------------------- Diff

MAX_DIFF_BYTES = 5 * 1024 * 1024


def _read_for_diff(path: Path) -> list[str]:
    _refuse_key_file(path)
    _scope.guard(path)
    if not path.exists():
        raise ToolError(f"file not found: {path}")
    data, cut = read_regular(path, MAX_DIFF_BYTES)
    if cut:
        raise ToolError(f"{path} is larger than {MAX_DIFF_BYTES // 1024 // 1024} MB")
    if _is_binary(data):
        raise ToolError(f"{path} looks like a binary file")
    return data.decode("utf-8", errors="replace").splitlines(keepends=True)


@scoped
def diff_tool(args: dict, cwd: Path) -> str:
    path = _resolve(args.get("path"), cwd)
    context = max(0, min(_arg(args, "context", int, 3, coerce_int=True), 100))
    a = _read_for_diff(path)
    if args.get("other_path"):
        other = _resolve(args["other_path"], cwd)
        b, label = _read_for_diff(other), str(other)
    elif args.get("text") is not None:
        text = _arg(args, "text", str)
        if len(text) > MAX_DIFF_BYTES:
            raise ToolError("text is too large")
        b, label = text.splitlines(keepends=True), "(given text)"
    else:
        raise ToolError("give either 'other_path' or 'text' to compare against")
    lines = []
    for line in difflib.unified_diff(a, b, str(path), label, n=context):
        lines.append(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n")
    return truncate("".join(lines).rstrip("\n")) if lines else "No differences."


# ---------------------------------------------------------------- Data

MAX_DATA_BYTES = 10 * 1024 * 1024
MAX_DATA_OUTPUT = 20_000
_QTOK = re.compile(r"""\.([A-Za-z_][\w-]*)|\[\s*(-?\d+)\s*\]|\[\s*(-?\d*)\s*:\s*(-?\d*)\s*\]|(\[\s*\*\s*\]|\.\*)"""
                   r"""|\[\s*"((?:[^"\\]|\\.)*)"\s*\]|\[\s*'([^']*)'\s*\]|\.(?=\[)""")


def _parse_query(q: str) -> list[tuple]:
    q = q.strip()
    if q in ("", "."):
        return []
    if not q.startswith((".", "[")):
        q = "." + q
    toks: list[tuple] = []
    pos = 0
    while pos < len(q):
        m = _QTOK.match(q, pos)
        if not m or m.end() == pos:
            raise ToolError(f"cannot parse query at {q[pos:]!r}; use .key, [0], [*], [1:3] or [\"key\"]")
        key, idx, s0, s1, star, dq, sq = m.groups()
        if key is not None:
            toks.append(("key", key))
        elif idx is not None:
            toks.append(("idx", int(idx)))
        elif s0 is not None:
            toks.append(("slice", int(s0) if s0 else None, int(s1) if s1 else None))
        elif star:
            toks.append(("all",))
        elif dq is not None:
            toks.append(("key", json.loads(f'"{dq}"')))
        elif sq is not None:
            toks.append(("key", sq))
        pos = m.end()
    return toks


def _query(data: Any, toks: list[tuple]) -> tuple[Any, bool]:
    values, multi = [data], False
    for tok in toks:
        nxt = []
        for v in values:
            kind = tok[0]
            if kind == "key":
                if isinstance(v, dict) and tok[1] in v:
                    nxt.append(v[tok[1]])
                elif multi:
                    nxt.append(None)
                else:
                    have = f"; keys: {', '.join(map(str, list(v)[:30]))}" if isinstance(v, dict) else ""
                    raise ToolError(f"key {tok[1]!r} not found in {type(v).__name__}{have}")
            elif kind == "idx":
                if isinstance(v, list) and -len(v) <= tok[1] < len(v):
                    nxt.append(v[tok[1]])
                elif multi:
                    nxt.append(None)
                else:
                    raise ToolError(f"index {tok[1]} out of range for {type(v).__name__}"
                                    + (f" of length {len(v)}" if isinstance(v, list) else ""))
            elif kind == "slice":
                if not isinstance(v, list):
                    raise ToolError(f"cannot slice a {type(v).__name__}")
                nxt.append(v[tok[1]:tok[2]])
            else:
                if isinstance(v, list):
                    nxt.extend(v)
                elif isinstance(v, dict):
                    nxt.extend(v.values())
                elif not multi:
                    raise ToolError(f"cannot iterate over a {type(v).__name__}")
        if tok[0] == "all":
            multi = True
        values = nxt
    return (values if multi else values[0]), multi


def _load_data(text: str, fmt: str, header: bool) -> Any:
    try:
        if fmt == "json":
            return json.loads(text)
        if fmt == "toml":
            return tomllib.loads(text)
        if fmt in ("csv", "tsv"):
            if fmt == "tsv":
                delim = "\t"
            else:
                try:
                    delim = csv.Sniffer().sniff(text[:8192], delimiters=",;\t|").delimiter
                except csv.Error:
                    delim = ","
            buf = io.StringIO(text, newline="")
            return list(csv.DictReader(buf, delimiter=delim)) if header else list(csv.reader(buf, delimiter=delim))
        if fmt in ("yaml", "yml"):
            raise ToolError("YAML is not supported (no YAML parser in the standard library); use JSON, TOML or CSV")
    except (json.JSONDecodeError, tomllib.TOMLDecodeError, csv.Error) as e:
        raise ToolError(f"could not parse as {fmt.upper()}: {e}") from None
    except RecursionError:
        raise ToolError(f"the {fmt.upper()} input is nested too deeply") from None
    raise ToolError(f"unknown format {fmt!r}; use json, toml, csv or tsv")


@scoped
def data_tool(args: dict, cwd: Path) -> str:
    fmt = _arg(args, "format", str, "").strip().lower()
    query = _arg(args, "query", str, "")
    header = _arg(args, "header", bool, True)
    if args.get("path"):
        path = _resolve(args["path"], cwd)
        _refuse_key_file(path)
        _scope.guard(path)
        if not path.exists():
            raise ToolError(f"file not found: {path}")
        raw, cut = read_regular(path, MAX_DATA_BYTES)
        if cut:
            raise ToolError(f"{path} is larger than {MAX_DATA_BYTES // 1024 // 1024} MB")
        if _is_binary(raw) or b"\x00" in raw:
            raise ToolError(f"{path} looks like a binary file; Data reads JSON, TOML, CSV or TSV text")
        text = raw.decode("utf-8-sig")
        fmt = fmt or {".json": "json", ".toml": "toml", ".csv": "csv", ".tsv": "tsv", ".yaml": "yaml",
                      ".yml": "yaml", ".lock": "toml"}.get(path.suffix.lower(), "")
    elif args.get("text") is not None:
        text = _arg(args, "text", str)
        if len(text) > MAX_DATA_BYTES:
            raise ToolError("text is too large")
        if "\x00" in text:
            raise ToolError("text contains NUL characters; Data reads JSON, TOML, CSV or TSV text")
    else:
        raise ToolError("give either 'path' or 'text'")
    if fmt:
        data = _load_data(text, fmt, header)
    else:  # guess: JSON, then TOML
        try:
            data = _load_data(text, "json", header)
        except ToolError as json_err:
            try:
                data = _load_data(text, "toml", header)
            except ToolError:
                raise ToolError(f"{json_err} (TOML did not parse either; set 'format')") from None
    result, multi = _query(data, _parse_query(query))
    try:
        out = json.dumps(result, indent=2, ensure_ascii=False, default=str)
    except (ValueError, RecursionError) as e:
        raise ToolError(f"cannot render the result: {e}") from None
    if multi:
        out = f"{len(result)} results:\n{out}"
    return truncate(out, MAX_DATA_OUTPUT)


# ---------------------------------------------------------------- Calc

CALC_MAX_CHARS = 1_000
CALC_MAX_NODES = 300
CALC_MAX_DEPTH = 60
CALC_MAX_BITS = 100_000          # about 30,000 decimal digits
CALC_MAX_SECONDS = 1.0
CALC_MAX_FACTORIAL = 5_000
CALC_MAX_COMB = 20_000
_SHOW_DIGITS = 4_000             # below Python's 4300-digit int->str limit


def _bits(v) -> int:
    if isinstance(v, Fraction):
        return max(v.numerator.bit_length(), v.denominator.bit_length())
    return v.bit_length() if isinstance(v, int) else 0


def _norm(v):
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, Fraction) and v.denominator == 1:
        v = v.numerator
    if _bits(v) > CALC_MAX_BITS:
        raise ToolError(f"intermediate result exceeds {CALC_MAX_BITS} bits")
    return v


def _exact(v) -> bool:
    return isinstance(v, (int, Fraction))


def _flt(v) -> float:
    try:
        return float(v)
    except OverflowError:
        raise ToolError("number too large for floating point") from None


def _int(v, what: str) -> int:
    if isinstance(v, Fraction) and v.denominator == 1:
        v = v.numerator
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    if not isinstance(v, int):
        raise ToolError(f"{what} needs an integer")
    return v


def _root(v, n: int):
    """Exact n-th root of a non-negative rational, or None."""
    if not _exact(v) or v < 0:
        return None
    v = Fraction(v)
    parts = []
    for x in (v.numerator, v.denominator):
        if n == 2:
            cands = [math.isqrt(x)]
        elif x.bit_length() < 1000:
            r = round(x ** (1.0 / n))
            cands = [r - 1, r, r + 1]
        else:
            return None
        r = next((c for c in cands if c >= 0 and c ** n == x), None)
        if r is None:
            return None
        parts.append(r)
    return Fraction(parts[0], parts[1])


def _pow(a, b):
    if _exact(a) and isinstance(b, int):
        if a in (0, 1, -1):
            if a == 0 and b < 0:
                raise ToolError("division by zero")
            return Fraction(a) ** b
        a = Fraction(a)
        if abs(b) * max(math.log2(abs(a.numerator)), math.log2(a.denominator)) > CALC_MAX_BITS:
            raise ToolError(f"result of ** would exceed {CALC_MAX_BITS} bits")
        return Fraction(a) ** b
    if _exact(a) and isinstance(b, Fraction) and b.denominator <= 64 and a >= 0:
        r = _root(a, b.denominator)
        if r is not None:
            return _pow(r, b.numerator)
    try:
        return math.pow(_flt(a), _flt(b))
    except OverflowError:
        raise ToolError("result too large for floating point") from None
    except ValueError:
        raise ToolError("math domain error in ** (e.g. negative base with fractional exponent)") from None


def _sqrt(x):
    r = _root(x, 2)
    if r is not None:
        return r
    if x < 0:
        raise ToolError("sqrt of a negative number")
    return math.sqrt(x) if isinstance(x, int) else math.sqrt(_flt(x))


def _log(x, base=None):
    if x <= 0 or (base is not None and (base <= 0 or base == 1)):
        raise ToolError("log needs a positive argument (and a positive base other than 1)")
    lx = math.log(x) if isinstance(x, int) else math.log(_flt(x))
    return lx if base is None else lx / (math.log(base) if isinstance(base, int) else math.log(_flt(base)))


def _capped(name: str, limit: int, f):
    def g(*a):
        ints = [_int(x, name) for x in a]
        if any(abs(i) > limit for i in ints):
            raise ToolError(f"{name} arguments are capped at {limit}")
        return f(*ints)
    return g


def _fl(f):
    return lambda *a: f(*(_flt(x) for x in a))


def _lcm(*ints: int) -> int:
    # the result can need up to the sum of the inputs' sizes; refuse before computing it
    # (gcd, min, max, abs, floor and friends never grow beyond their largest input)
    if sum(i.bit_length() for i in ints) > CALC_MAX_BITS:
        raise ToolError(f"lcm of these numbers could exceed {CALC_MAX_BITS} bits")
    return math.lcm(*ints)


def _round(x, n=None):
    if n is None:
        return round(x)
    n = _int(n, "round")
    if abs(n) > 1000:
        raise ToolError("round digits are capped at 1000")
    return round(Fraction(x) if _exact(x) else x, n)


_CALC_FUNCS = {
    "sqrt": _sqrt, "cbrt": lambda x: (r if (r := _root(abs(x), 3)) is not None else _flt(abs(x)) ** (1 / 3))
    * (-1 if x < 0 else 1),
    "exp": _fl(math.exp), "log": _log, "ln": lambda x: _log(x),
    "log2": lambda x: _log(x, 2), "log10": lambda x: _log(x, 10),
    "sin": _fl(math.sin), "cos": _fl(math.cos), "tan": _fl(math.tan), "asin": _fl(math.asin),
    "acos": _fl(math.acos), "atan": _fl(math.atan), "atan2": _fl(math.atan2), "sinh": _fl(math.sinh),
    "cosh": _fl(math.cosh), "tanh": _fl(math.tanh), "hypot": _fl(math.hypot),
    "degrees": _fl(math.degrees), "radians": _fl(math.radians),
    "abs": abs, "round": _round, "floor": math.floor, "ceil": math.ceil, "trunc": math.trunc,
    "int": math.trunc, "float": _flt, "min": min, "max": max,
    "gcd": lambda *a: math.gcd(*(_int(x, "gcd") for x in a)),
    "lcm": lambda *a: _lcm(*(_int(x, "lcm") for x in a)),
    "isqrt": lambda x: math.isqrt(_int(x, "isqrt")),
    "factorial": _capped("factorial", CALC_MAX_FACTORIAL, math.factorial),
    "comb": _capped("comb", CALC_MAX_COMB, math.comb),
    "perm": _capped("perm", CALC_MAX_FACTORIAL, math.perm),
}
_CALC_CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau}
_BASE_FUNCS = {"hex": 16, "oct": 8, "bin": 2}
_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Mod: operator.mod,
           ast.FloorDiv: operator.floordiv, ast.BitAnd: operator.and_, ast.BitOr: operator.or_,
           ast.BitXor: operator.xor}
_CMPOPS = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
           ast.Gt: operator.gt, ast.GtE: operator.ge}


class _Calc:
    def __init__(self, src: str):
        self.src = src
        self.deadline = time.monotonic() + CALC_MAX_SECONDS

    def ev(self, node, depth: int = 0):
        if depth > CALC_MAX_DEPTH:
            raise ToolError("expression is nested too deeply")
        if time.monotonic() > self.deadline:
            raise ToolError(f"calculation took longer than {CALC_MAX_SECONDS}s")
        d = depth + 1
        if isinstance(node, ast.Constant):
            return self.const(node)
        if isinstance(node, ast.Name):
            if node.id in _CALC_CONSTS:
                return _CALC_CONSTS[node.id]
            raise ToolError(f"unknown name {node.id!r}; known constants: {', '.join(_CALC_CONSTS)}")
        if isinstance(node, ast.UnaryOp):
            v = self.ev(node.operand, d)
            if isinstance(node.op, ast.USub):
                return _norm(-v)
            if isinstance(node.op, ast.UAdd):
                return v
            if isinstance(node.op, ast.Invert):
                return ~_int(v, "~")
            raise ToolError("'not' is not supported")
        if isinstance(node, ast.BinOp):
            a, b = self.ev(node.left, d), self.ev(node.right, d)
            return _norm(self.binop(node.op, a, b))
        if isinstance(node, ast.Compare):
            left = self.ev(node.left, d)
            for op, right in zip(node.ops, node.comparators, strict=True):
                if type(op) not in _CMPOPS:
                    raise ToolError("only == != < <= > >= comparisons are supported")
                r = self.ev(right, d)
                if not _CMPOPS[type(op)](left, r):
                    return False
                left = r
            return True
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _CALC_FUNCS:
                name = node.func.id if isinstance(node.func, ast.Name) else "this"
                raise ToolError(f"calling {name!r} is not allowed; functions: {', '.join(_CALC_FUNCS)}")
            if node.keywords or any(isinstance(a, ast.Starred) for a in node.args):
                raise ToolError("only positional arguments are supported")
            vals = [self.ev(a, d) for a in node.args]
            try:
                return _norm(_CALC_FUNCS[node.func.id](*vals))
            except TypeError as e:
                raise ToolError(f"{node.func.id}: {e}") from None
            except (ValueError, OverflowError) as e:
                raise ToolError(f"{node.func.id}: {e}") from None
        raise ToolError(f"{type(node).__name__} is not allowed in a calculation")

    def const(self, node):
        v = node.value
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ToolError(f"only numbers are allowed, not {type(v).__name__}")
        if isinstance(v, int):
            return _norm(v)
        seg = (ast.get_source_segment(self.src, node) or repr(v)).replace("_", "")
        try:
            dec = Decimal(seg)
        except InvalidOperation:
            return v
        if not dec.is_finite() or abs(dec.adjusted()) > 10_000:
            raise ToolError(f"number {seg} is out of range")
        return _norm(Fraction(dec))

    def binop(self, op, a, b):
        try:
            if isinstance(op, ast.Pow):
                return _pow(a, b)
            if isinstance(op, ast.Div):
                return Fraction(a) / Fraction(b) if _exact(a) and _exact(b) else _flt(a) / _flt(b)
            if isinstance(op, (ast.LShift, ast.RShift)):
                a, b = _int(a, "<<"), _int(b, "<<")
                if isinstance(op, ast.RShift):
                    return a >> b
                if a.bit_length() + b > CALC_MAX_BITS:
                    raise ToolError(f"result of << would exceed {CALC_MAX_BITS} bits")
                return a << b
            if type(op) in (ast.BitAnd, ast.BitOr, ast.BitXor):
                return _BINOPS[type(op)](_int(a, "bitwise"), _int(b, "bitwise"))
            if type(op) in _BINOPS:
                if not (_exact(a) and _exact(b)):
                    a, b = _flt(a), _flt(b)
                return _BINOPS[type(op)](a, b)
        except ZeroDivisionError:
            raise ToolError("division by zero") from None
        except OverflowError:
            raise ToolError("result too large for floating point") from None
        raise ToolError(f"operator {type(op).__name__} is not supported")


def _fmt_int(n: int) -> str:
    if n.bit_length() < _SHOW_DIGITS * 3.3:
        return str(n)
    a = abs(n)
    digits = int(a.bit_length() * math.log10(2)) + 1
    if 10 ** (digits - 1) > a:
        digits -= 1
    head = str(a // 10 ** (digits - 40))
    tail = str(a % 10 ** 20).zfill(20)
    return f"{'-' if n < 0 else ''}{head}...{tail} ({digits} digits)"


def _fmt_num(v) -> str:
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int):
        return _fmt_int(v)
    if isinstance(v, float):
        return f"≈ {v!r}"
    num, den = v.numerator, v.denominator
    d = den
    for p in (2, 5):
        while d % p == 0:
            d //= p
    with localcontext() as ctx:
        ctx.prec = 34
        approx = Decimal(num) / Decimal(den)
        if d == 1 and den.bit_length() < 200:  # terminating decimal: show it exactly
            ctx.prec = 200
            exact = Decimal(num) / Decimal(den)
            if len(str(exact)) < 120:
                return format(exact, "f") if abs(exact.adjusted()) < 40 else str(exact)
    return f"{_fmt_int(num)}/{_fmt_int(den)} ≈ {approx:g}"


# units: name -> (dimension, factor to the base unit); temperatures are handled separately
_U = Fraction
_UNITS: dict[str, tuple[str, Fraction]] = {}
for _dim, _table in {
    "length": {"m": 1, "km": 1000, "cm": _U(1, 100), "mm": _U(1, 1000), "um": _U(1, 10**6), "µm": _U(1, 10**6),
               "nm": _U(1, 10**9), "in": _U("0.0254"), "ft": _U("0.3048"), "yd": _U("0.9144"),
               "mi": _U("1609.344"), "nmi": 1852},
    "mass": {"kg": 1, "g": _U(1, 1000), "mg": _U(1, 10**6), "t": 1000, "lb": _U("0.45359237"),
             "oz": _U("0.45359237") / 16, "st": _U("0.45359237") * 14},
    "time": {"s": 1, "ms": _U(1, 1000), "us": _U(1, 10**6), "ns": _U(1, 10**9), "min": 60, "h": 3600,
             "d": 86400, "wk": 604800, "yr": 31557600},
    "data": {"bit": _U(1, 8), "B": 1, "KB": 10**3, "MB": 10**6, "GB": 10**9, "TB": 10**12, "PB": 10**15,
             "KiB": 2**10, "MiB": 2**20, "GiB": 2**30, "TiB": 2**40, "PiB": 2**50,
             "kbit": 125, "Mbit": 125 * 10**3, "Gbit": 125 * 10**6},
}.items():
    for _name, _f in cast("dict[str, Any]", _table).items():
        _UNITS[_name] = (_dim, _U(_f))
_UNIT_ALIASES = {
    "meter": "m", "meters": "m", "metre": "m", "metres": "m", "kilometer": "km", "kilometers": "km",
    "centimeter": "cm", "millimeter": "mm", "inch": "in", "inches": "in", "foot": "ft", "feet": "ft",
    "yard": "yd", "yards": "yd", "mile": "mi", "miles": "mi", "gram": "g", "grams": "g", "kilogram": "kg",
    "kilograms": "kg", "tonne": "t", "pound": "lb", "pounds": "lb", "lbs": "lb", "ounce": "oz", "ounces": "oz",
    "sec": "s", "second": "s", "seconds": "s", "minute": "min", "minutes": "min", "hour": "h", "hours": "h",
    "hr": "h", "day": "d", "days": "d", "week": "wk", "weeks": "wk", "year": "yr", "years": "yr",
    "byte": "B", "bytes": "B", "bits": "bit", "b": "bit", "kib": "KiB", "mib": "MiB", "gib": "GiB", "tib": "TiB",
    "kb": "KB", "mb": "MB", "gb": "GB", "tb": "TB", "pb": "PB",
    "c": "C", "°c": "C", "celsius": "C", "f": "F", "°f": "F", "fahrenheit": "F", "kelvin": "K",
}
_TEMPS = ("C", "F", "K")


def _unit(name: str) -> str:
    name = name.strip()
    if name in _UNITS or name in _TEMPS:
        return name
    alias = _UNIT_ALIASES.get(name) or _UNIT_ALIASES.get(name.lower())
    if alias is None and name.lower() in _UNITS:
        alias = name.lower()
    if alias is None:
        raise ToolError(f"unknown unit {name!r}; known: {', '.join([*_UNITS, *_TEMPS])}")
    return alias


def _convert(v, src: str, dst: str):
    src, dst = _unit(src), _unit(dst)
    if src in _TEMPS or dst in _TEMPS:
        if not (src in _TEMPS and dst in _TEMPS):
            raise ToolError(f"cannot convert {src} to {dst}")
        v = Fraction(v) if _exact(v) else v
        k = {"C": lambda x: x + _U("273.15"), "F": lambda x: (x - 32) * _U(5, 9) + _U("273.15"),
             "K": lambda x: x}[src](v)
        return {"C": lambda x: x - _U("273.15"), "F": lambda x: (x - _U("273.15")) * _U(9, 5) + 32,
                "K": lambda x: x}[dst](k), dst
    (d1, f1), (d2, f2) = _UNITS[src], _UNITS[dst]
    if d1 != d2:
        raise ToolError(f"cannot convert {d1} ({src}) to {d2} ({dst})")
    return (v * f1 / f2 if _exact(v) else v * float(f1 / f2)), dst


def _to_base(n: int, base: int) -> str:
    if base == 16:
        return hex(n)
    if base == 8:
        return oct(n)
    if base == 2:
        return bin(n)
    digits, a, out = "0123456789abcdefghijklmnopqrstuvwxyz", abs(n), []
    while True:
        a, r = divmod(a, base)
        out.append(digits[r])
        if not a:
            break
    return ("-" if n < 0 else "") + "".join(reversed(out))


def calc_tool(args: dict, cwd: Path) -> str:
    expr = _arg(args, "expression", str).strip()
    to_base = args.get("to_base")
    if len(expr) > CALC_MAX_CHARS:
        raise ToolError(f"expression is longer than {CALC_MAX_CHARS} characters")
    if not expr:
        raise ToolError("'expression' must not be empty")
    try:
        tree = ast.parse(expr, mode="eval")
    except (SyntaxError, RecursionError, MemoryError, ValueError) as e:
        raise ToolError(f"cannot parse expression: {getattr(e, 'msg', e)}") from None
    if sum(1 for _ in ast.walk(tree)) > CALC_MAX_NODES:
        raise ToolError(f"expression has more than {CALC_MAX_NODES} parts")
    body = tree.body
    if (isinstance(body, ast.Call) and isinstance(body.func, ast.Name) and body.func.id in _BASE_FUNCS
            and len(body.args) == 1 and not body.keywords):
        to_base, body = _BASE_FUNCS[body.func.id], body.args[0]
    calc = _Calc(expr)
    try:
        value = calc.ev(body)
    except RecursionError:
        raise ToolError("expression is nested too deeply") from None
    if args.get("from_unit") or args.get("to_unit"):
        if not (args.get("from_unit") and args.get("to_unit")):
            raise ToolError("unit conversion needs both from_unit and to_unit")
        value, unit = _convert(value, _arg(args, "from_unit", str), _arg(args, "to_unit", str))
        value = _norm(value)
        return f"{_fmt_num(value)} {unit}"
    if to_base not in (None, ""):
        if isinstance(to_base, str):
            to_base = {"hex": 16, "oct": 8, "bin": 2, "dec": 10}.get(to_base.lower(), to_base)
        base = _int(int(to_base) if isinstance(to_base, str) and to_base.isdigit() else to_base, "to_base")
        if not 2 <= base <= 36:
            raise ToolError("to_base must be between 2 and 36 (or hex, oct, bin)")
        n = _int(value, f"base {base} output")
        if n.bit_length() > 20_000:
            raise ToolError("number too large to show in another base")
        return f"{_to_base(n, base)} (decimal {_fmt_int(n)})"
    return _fmt_num(value)


# ---------------------------------------------------------------- DateTime

def _tz(name: str | None):
    if name is None or not name.strip() or name.strip().lower() == "local":
        return datetime.now().astimezone().tzinfo
    name = name.strip()
    if name.upper() in ("UTC", "Z", "GMT"):
        return UTC
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        raise ToolError(f"unknown time zone {name!r}; use an IANA name like 'Europe/Berlin', 'UTC' or 'local'") \
            from None


def _parse_dt(s: str | None, tz) -> tuple[datetime, bool]:
    """Returns (aware datetime, date_only)."""
    if s is None or s.strip().lower() in ("", "now"):
        return datetime.now(tz), False
    s = s.strip()
    try:
        if len(s) == 10:
            return datetime.combine(date.fromisoformat(s), datetime.min.time(), tz), True
        dt = datetime.fromisoformat(s.replace(" ", "T", 1) if " " in s and "T" not in s else s)
    except ValueError:
        raise ToolError(f"cannot parse {s!r}; use ISO 8601 like 2026-10-07, 2026-10-07T14:30 or "
                        "2026-10-07T14:30:00+02:00") from None
    return (dt if dt.tzinfo else dt.replace(tzinfo=tz)), False


def _show(dt: datetime) -> str:
    return f"{dt.isoformat(timespec='seconds')} ({dt:%A}, {dt.tzname() or dt.tzinfo})"


def _num_arg(args: dict, name: str) -> float:
    v = args.get(name)
    if v in (None, ""):
        return 0
    try:
        return float(v) if not isinstance(v, bool) else 0
    except (TypeError, ValueError):
        raise ToolError(f"argument '{name}' must be a number") from None


def datetime_tool(args: dict, cwd: Path) -> str:
    action = _arg(args, "action", str, "now").strip().lower()
    tz = _tz(args.get("tz"))
    try:
        if action == "now":
            now = datetime.now(tz)
            utc = now.astimezone(UTC)
            return f"{_show(now)}\nUTC: {utc.isoformat(timespec='seconds')}\nUnix time: {int(now.timestamp())}"
        if action == "convert":
            dt, _ = _parse_dt(args.get("datetime"), tz)
            to = _tz(_arg(args, "to_tz", str))
            return f"{_show(dt)}\n= {_show(dt.astimezone(to))}"
        if action in ("add", "subtract"):
            dt, date_only = _parse_dt(args.get("datetime"), tz)
            delta = timedelta(weeks=_num_arg(args, "weeks"), days=_num_arg(args, "days"),
                              hours=_num_arg(args, "hours"), minutes=_num_arg(args, "minutes"),
                              seconds=_num_arg(args, "seconds"))
            res = dt - delta if action == "subtract" else dt + delta
            if date_only and delta % timedelta(days=1) == timedelta(0):
                return f"{res.date().isoformat()} ({res:%A})"
            return _show(res)
        if action == "diff":
            a, a_date = _parse_dt(_arg(args, "datetime", str), tz)
            b, b_date = _parse_dt(args.get("end"), tz)
            delta = b - a
            secs = int(delta.total_seconds())
            if a_date and b_date:
                return f"{delta.days} days ({delta.days / 7:.2f} weeks) from {a.date()} to {b.date()}"
            sign, s = ("-" if secs < 0 else ""), abs(secs)
            return (f"{sign}{s // 86400}d {s % 86400 // 3600}h {s % 3600 // 60}m {s % 60}s "
                    f"(total {secs} seconds, {secs / 86400:.4f} days)")
    except OverflowError:
        raise ToolError("date out of range") from None
    raise ToolError("action must be one of: now, convert, add, subtract, diff")


# ---------------------------------------------------------------- Encode

MAX_ENCODE_CHARS = 1_000_000


def _bytes_out(b: bytes) -> str:
    try:
        s = b.decode("utf-8")
    except UnicodeDecodeError:
        return f"(not UTF-8; {len(b)} bytes as hex) {b.hex()}"
    if _CONTROL_CHARS.search(s):  # tool output is stripped of these, so show them escaped instead
        return f"(contains control characters; shown escaped) {s!r}"
    return s


_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def _b64(text: str, alt: bytes | None) -> bytes:
    s = "".join(text.split())
    s += "=" * (-len(s) % 4)
    try:
        return base64.b64decode(s, altchars=alt, validate=True)
    except binascii.Error as e:
        raise ToolError(f"invalid base64: {e}") from None


_ENCODE_OPS = {
    "base64_encode": lambda t: base64.b64encode(t.encode()).decode(),
    "base64_decode": lambda t: _bytes_out(_b64(t, None)),
    "base64url_encode": lambda t: base64.urlsafe_b64encode(t.encode()).decode(),
    "base64url_decode": lambda t: _bytes_out(_b64(t, b"-_")),
    "hex_encode": lambda t: t.encode().hex(),
    "hex_decode": lambda t: _bytes_out(bytes.fromhex("".join(t.split()).removeprefix("0x"))),
    "url_encode": lambda t: urllib.parse.quote(t, safe=""),
    "url_decode": lambda t: urllib.parse.unquote(t, errors="strict"),
    "sha256": lambda t: hashlib.sha256(t.encode()).hexdigest(),
    "sha1": lambda t: hashlib.sha1(t.encode(), usedforsecurity=False).hexdigest(),
    "md5": lambda t: hashlib.md5(t.encode(), usedforsecurity=False).hexdigest(),
}


def encode_tool(args: dict, cwd: Path) -> str:
    op = _arg(args, "op", str).strip().lower()
    text = _arg(args, "text", str)
    if op not in _ENCODE_OPS:
        raise ToolError(f"unknown op {op!r}; use one of: {', '.join(_ENCODE_OPS)}")
    if len(text) > MAX_ENCODE_CHARS:
        raise ToolError(f"text is longer than {MAX_ENCODE_CHARS} characters")
    try:
        return truncate(_ENCODE_OPS[op](text))
    except (ValueError, UnicodeError) as e:
        raise ToolError(f"{op} failed: {e}") from None


# ---------------------------------------------------------------- RegexTest

REGEX_TIMEOUT = 2.0
MAX_REGEX_TEXT = 200_000
MAX_REGEX_PATTERN = 2_000
_REGEX_FLAGS = {"i": re.IGNORECASE, "m": re.MULTILINE, "s": re.DOTALL, "x": re.VERBOSE, "a": re.ASCII}
REGEX_MAX_MEMORY = 1 << 30
REGEX_SHOW_CHARS = 200
REGEX_SHOW_GROUPS = 20
_REGEX_CHILD = r"""
import json, re, sys
try:
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (%(mem)d, %(mem)d))
except Exception:  # not available (Windows) or not allowed (some macOS versions): the timeout still applies
    pass
def cut(s):
    return None if s is None else [s[:%(show)d], len(s)]
try:
    d = json.loads(sys.stdin.buffer.read())
    try:
        rx = re.compile(d["p"], d["f"])
    except re.error as e:
        out = {"error": "invalid regular expression: %%s" %% e}
    else:
        ms, n, groups = [], 0, min(rx.groups, %(groups)d)
        for m in rx.finditer(d["t"]):
            n += 1
            if len(ms) < d["m"]:
                ms.append([m.span(), cut(m.group(0)), [[m.span(i), cut(m.group(i))] for i in range(1, groups + 1)]])
        out = {"n": n, "ms": ms, "groups": rx.groups, "names": {v: k for k, v in rx.groupindex.items()}}
except MemoryError:
    out = {"error": "the regex worker ran out of memory"}
sys.stdout.buffer.write(json.dumps(out).encode())
""" % {"mem": REGEX_MAX_MEMORY, "show": REGEX_SHOW_CHARS, "groups": REGEX_SHOW_GROUPS}  # noqa: UP031 - the child code is full of braces
MAX_REGEX_OUTPUT = 2 * 1024 * 1024


def _scrubbed_env() -> dict:
    keep = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "SYSTEMROOT", "TMPDIR")
    return {k: os.environ[k] for k in keep if k in os.environ and not KEY_FILE_RE.search(k)}


def regex_tool(args: dict, cwd: Path) -> str:
    pattern = _arg(args, "pattern", str)
    text = _arg(args, "text", str)
    flags_s = _arg(args, "flags", str, "")
    limit = max(1, min(_arg(args, "max_matches", int, 20, coerce_int=True), 200))
    if len(pattern) > MAX_REGEX_PATTERN:
        raise ToolError(f"pattern is longer than {MAX_REGEX_PATTERN} characters")
    if len(text) > MAX_REGEX_TEXT:
        raise ToolError(f"text is longer than {MAX_REGEX_TEXT} characters")
    flags = 0
    for c in flags_s.replace(",", "").replace(" ", "").lower():
        if c not in _REGEX_FLAGS:
            raise ToolError(f"unknown flag {c!r}; use letters from 'imsxa'")
        flags |= _REGEX_FLAGS[c]
    payload = json.dumps({"p": pattern, "t": text, "f": flags, "m": limit}).encode()
    rc, out, err = _run_proc([sys.executable, "-I", "-S", "-c", _REGEX_CHILD], cwd=None, env=_scrubbed_env(),
                             timeout=REGEX_TIMEOUT, stdin=payload, max_out=MAX_REGEX_OUTPUT)
    if rc is None:
        raise ToolError(f"matching took longer than {REGEX_TIMEOUT:g}s and was stopped (catastrophic "
                        "backtracking? try possessive quantifiers or atomic groups)")
    if rc != 0:
        raise ToolError("the regex worker failed: " + err.decode("utf-8", "replace").strip()[-500:])
    try:
        res = json.loads(out)
    except json.JSONDecodeError:
        raise ToolError("the regex worker returned too much output; lower max_matches") from None
    if "error" in res:
        raise ToolError(res["error"])
    if not res["n"]:
        return "No matches."
    names = {int(k): v for k, v in res["names"].items()}
    lines = [f"{res['n']} match{'es' if res['n'] != 1 else ''}" +
             (f" (showing first {len(res['ms'])})" if res["n"] > len(res["ms"]) else "") + ":"]
    def show(s):
        text, n = s
        return f"{text!r}" + (f"… ({n} chars)" if n > len(text) else "")

    for (span, whole, groups) in res["ms"]:
        lines.append(f"[{span[0]}:{span[1]}] {show(whole)}")
        for i, (gspan, g) in enumerate(groups, 1):
            label = f"{i}" + (f" <{names[i]}>" if i in names else "")
            lines.append(f"    group {label}: " + ("(no match)" if g is None else f"[{gspan[0]}:{gspan[1]}] {show(g)}"))
        if res["groups"] > len(groups):
            lines.append(f"    ({res['groups'] - len(groups)} more groups not shown)")
    return truncate("\n".join(lines))


# ---------------------------------------------------------------- Git (read-only)

GIT_TIMEOUT = 30
_EMPTY_TREES = ("4b825dc642cb6eb9a060e54bf8d69288fbee4904",
                "6ef19b41225c5369f1c104d45d8d85efa9b057b53b14b4b9b939dd74decc5321")
GIT_HARDENING = ["--no-pager", "-c", "core.fsmonitor=false", "-c", f"core.hooksPath={os.devnull}",
                 "-c", "diff.external=", "-c", "core.pager=cat", "-c", "protocol.allow=never",
                 *[x for proto in ("ext", "file", "ssh", "git", "http", "https")
                   for x in ("-c", f"protocol.{proto}.allow=never")],
                 "-c", "diff.submodule=short", "-c", "status.submoduleSummary=false",
                 "-c", "diff.ignoreSubmodules=all",
                 "-c", "log.showSignature=false", "-c", f"core.attributesFile={os.devnull}",
                 "-c", "color.ui=false", "-c", "core.askPass=", "-c", "credential.helper=",
                 "-c", "submodule.recurse=false",
                 # nothing that verifies a signature can run, whatever reaches it (pretty.<alias>=%G?, ...)
                 "-c", f"gpg.program={os.devnull}", "-c", f"gpg.openpgp.program={os.devnull}",
                 "-c", f"gpg.ssh.program={os.devnull}", "-c", f"gpg.x509.program={os.devnull}",
                 "-c", f"gpg.ssh.allowedSignersFile={os.devnull}"]
MAX_GIT_OUTPUT = 2 * 1024 * 1024
# config keys that make git run a command we cannot switch off generically: clean/smudge filters and diff
# drivers can be enabled from .git/info/attributes, which GIT_ATTR_SOURCE does not cover
_GIT_CONFIG_REFUSED = re.compile(r"^(?:filter\..+\.(?:clean|smudge|process)|diff\..+\.(?:command|textconv))$",
                                 re.IGNORECASE)

_DIFF_FLAGS = {"-p", "--patch", "-u", "-s", "--no-patch", "--raw", "--stat", "--numstat", "--shortstat", "--summary",
               "--name-only", "--name-status", "--compact-summary", "--no-renames", "-w", "--ignore-all-space", "-b",
               "--ignore-space-change", "--ignore-space-at-eol", "--ignore-cr-at-eol", "--ignore-blank-lines",
               "--minimal", "--patience", "--histogram", "-R", "-a", "--text", "--full-index", "--abbrev",
               "--no-abbrev", "-W", "--function-context", "--no-prefix", "-M", "--find-renames", "-B",
               "-D", "--irreversible-delete", "--word-diff", "-z", "--relative",
               "--no-relative", "--no-color", "--no-ext-diff", "--no-textconv"}
_DIFF_VALUE = {"--stat", "--unified", "-U", "-M", "--find-renames", "-B", "--word-diff", "--diff-filter",
               "--diff-algorithm", "--abbrev", "--relative", "--inter-hunk-context"}
_LOG_FLAGS = {"--oneline", "--graph", "--decorate", "--no-decorate", "--all", "--branches", "--tags", "--remotes",
              "--first-parent", "--no-merges", "--merges", "--reverse", "--abbrev-commit", "--no-abbrev-commit",
              "--follow", "-i", "--regexp-ignore-case", "--all-match", "--invert-grep", "-E", "--extended-regexp",
              "-F", "--fixed-strings", "--relative-date", "--topo-order", "--date-order", "--full-history",
              "--simplify-merges", "--simplify-by-decoration", "--left-right", "--cherry-pick", "--cherry-mark",
              "--boundary", "--source", "--parents", "--children", "--ancestry-path", "--no-notes", "--no-walk"}
_LOG_VALUE = {"--max-count", "-n", "--skip", "--since", "--until", "--after", "--before", "--author", "--committer",
              "--grep", "--format", "--pretty", "--date", "--decorate", "--branches", "--tags", "--remotes",
              "--glob", "--exclude", "--min-parents", "--max-parents", "-L"}
_REF_GLOBS = {"--all", "--branches", "--tags", "--remotes", "--glob", "--exclude"}
# per subcommand: (flags, options taking an attached value: --opt=v or -Xv, options taking the next token)
_GIT_SPECS: dict[str, tuple[set, set, set]] = {
    "status": ({"-s", "--short", "-b", "--branch", "--show-stash", "--porcelain", "--long", "-v", "--verbose",
                "-u", "--untracked-files", "--ignored", "--no-renames", "--renames", "--ahead-behind",
                "--no-ahead-behind", "-z", "--no-column"},
               {"--porcelain", "--untracked-files", "-u", "--ignored", "--find-renames"},
               set()),
    "log": (_DIFF_FLAGS | _LOG_FLAGS, _DIFF_VALUE | _LOG_VALUE, {"-n", "-L"}),
    # show prints whatever a ref points at, so no ref globs: a tag can point straight at a blob
    "show": (_DIFF_FLAGS | _LOG_FLAGS - _REF_GLOBS, _DIFF_VALUE | _LOG_VALUE - _REF_GLOBS, {"-n"}),
    "diff": (_DIFF_FLAGS | {"--cached", "--staged", "--merge-base", "--exit-code"}, _DIFF_VALUE, set()),
    "blame": ({"-w", "-M", "-s", "-e", "-l", "-t", "-f", "-n", "-p", "--porcelain", "--line-porcelain", "--root",
               "--show-email", "--show-name", "--show-number", "--no-textconv"},
              {"-L", "--date", "--abbrev", "-M"}, {"-L"}),
    "branch": ({"-a", "--all", "-r", "--remotes", "-v", "--verbose", "--list", "-l", "--show-current",
                "--no-column", "-i", "--ignore-case", "--no-abbrev", "--merged", "--no-merged", "--contains",
                "--no-contains", "--points-at", "--no-color"},
               {"--sort", "--format", "--abbrev", "--merged", "--no-merged", "--contains", "--no-contains",
                "--points-at"}, set()),
    "rev-parse": ({"--abbrev-ref", "--short", "--verify", "-q", "--quiet", "--symbolic", "--symbolic-full-name",
                   "--show-toplevel", "--show-prefix", "--show-cdup", "--is-inside-work-tree", "--is-inside-git-dir",
                   "--is-bare-repository", "--is-shallow-repository", "--show-object-format", "--all", "--branches",
                   "--tags", "--remotes"},
                  {"--short", "--abbrev-ref", "--branches", "--tags", "--remotes", "--show-object-format"}, set()),
    "ls-files": ({"-c", "--cached", "-d", "--deleted", "-m", "--modified", "-o", "--others", "-i", "--ignored",
                  "-s", "--stage", "-u", "--unmerged", "-k", "--killed", "-z", "-t", "-v", "-f", "--directory",
                  "--no-empty-directory", "--exclude-standard", "--full-name", "--eol", "--deduplicate",
                  "--error-unmatch"},
                 {"--abbrev", "--format", "--exclude", "-x"}, set()),
}
# extra options always added after the subcommand
_GIT_FORCED = {"status": ["--ignore-submodules=all"],
               "diff": ["--no-ext-diff", "--no-textconv", "--no-color", "--ignore-submodules=all"],
               "log": ["--no-ext-diff", "--no-textconv", "--no-color", "--ignore-submodules=all"],
               "show": ["--no-ext-diff", "--no-textconv", "--no-color", "--ignore-submodules=all"],
               "blame": ["--no-textconv"], "branch": ["--no-color"]}
_KEY_NAME_RE = re.compile(r"\S*(?:_api_key|cache_secret)\b", re.IGNORECASE)
_HEX_RE = re.compile(r"(?<![0-9a-f])[0-9a-f]{4,64}")  # --abbrev goes down to 4
_DIFF_HEAD_RE = re.compile(r"^diff --(?:git|cc|combined) ")


def _check_git_value(tok: str, cwd: Path) -> None:
    if not isinstance(tok, str):
        raise ToolError("git arguments must be strings")
    if any(ord(c) < 32 or ord(c) == 127 for c in tok):
        raise ToolError("git arguments may not contain newlines or other control characters")
    if _API_KEY_WORD.search(tok):
        raise ToolError("git arguments that mention an *_API_KEY file or the cache secret are refused; the tools "
                        "never read API keys or secrets")
    for part in {tok, tok.split(":")[-1]}:
        if part and not part.startswith("-") and len(part) < 4096:
            try:
                if is_key_file(cwd / part):
                    raise ToolError(f"{part} is an API key file; the tools never read it")
            except OSError:
                pass
    low = tok.lower()
    if ("--format" in low or "--pretty" in low) and ("%g" in low or "signature" in low):
        raise ToolError("signature placeholders (%G…) in formats are refused; they run gpg")
    if re.match(r"-[SG]|--pickaxe", tok):
        raise ToolError("pickaxe searches (-S, -G, --pickaxe-*) are refused: they tell which files contain a "
                        "string without showing them, which would reveal the content of files the tools never read. "
                        "Use Grep on the work tree, or log -p and read the diffs")


def git_validate(sub: str, args: list, cwd: Path) -> list[str]:
    """Check git arguments against the per-subcommand allowlist; returns the argument list to run."""
    if sub not in _GIT_SPECS:
        raise ToolError(f"subcommand must be one of: {', '.join(_GIT_SPECS)}")
    flags, value_opts, next_opts = _GIT_SPECS[sub]
    singles = {f[1] for f in flags if len(f) == 2 and f[0] == "-"}
    out, i, after_dd = [], 0, False
    while i < len(args):
        tok = args[i]
        _check_git_value(tok, cwd)
        i += 1
        if after_dd or tok == "--" or not tok.startswith("-") or tok == "-":
            after_dd = after_dd or tok == "--"
            out.append(tok)
            continue
        name = tok.split("=", 1)[0]
        ok = (tok in flags
              or (tok.startswith("--") and "=" in tok and name in value_opts)
              or (not tok.startswith("--") and len(tok) > 2 and tok[:2] in value_opts)
              or (sub in ("log", "show") and re.fullmatch(r"-\d+", tok) is not None)
              or (not tok.startswith("--") and len(tok) > 2 and all(c in singles for c in tok[1:])))
        if tok in next_opts and i < len(args):
            _check_git_value(args[i], cwd)
            out += [tok, args[i]]
            i += 1
            continue
        if not ok:
            raise ToolError(f"option {tok!r} is not allowed for git {sub} (read-only allowlist)")
        out.append(tok)
    for a in out:
        m = re.fullmatch(r"--(?:abbrev|short)=(\d+)", a)
        if m and int(m.group(1)) < 7:
            raise ToolError("--abbrev and --short below 7 are refused (hashes that short are not hidden reliably)")
    if sub == "ls-files":
        for a in out:
            if a.startswith("--format") and re.search(r"%n|%x|%\(objectname\)|%\(objectsize", a):
                raise ToolError("ls-files --format may not use %n, %x, %(objectname) or %(objectsize); use -s "
                                "for object names (hashes of key files are hidden there)")
    if sub == "branch":
        positional = [a for a in out if not a.startswith("-")]
        if "--show-current" in out:
            if positional:
                raise ToolError("git branch --show-current takes no other arguments")
        else:
            out.insert(0, "--list")  # positional names are then patterns, never new branches
    return out


def _git_path_parts(tok: str, cwd: Path, top: Path) -> list[str]:
    """The filesystem paths a git argument could name, as strings relative to cwd or absolute: the token
    itself, the path with pathspec magic stripped (":(top)" and ":/" are relative to the top), the path of
    a rev:path, and the value of --relative."""
    if tok.startswith("--relative="):
        return [tok.split("=", 1)[1]]
    if tok.startswith("-") and tok != "-":
        return []
    out = [tok]
    if tok.startswith(":("):
        close = tok.find(")")
        magic, rest = (tok[2:close], tok[close + 1:]) if close > 0 else ("", tok[2:])
        out.append(rest if rest.startswith("/") or "top" not in magic.split(",") else str(top / rest))
    elif tok.startswith(":/"):
        out.append(str(top / tok[2:].lstrip("/")))
    elif tok.startswith((":!", ":^")):
        out.append(tok[2:])
    if ":" in tok and not tok.startswith(":"):  # rev:path is relative to the top, unless it starts with ./ or ../
        path = tok.split(":", 1)[1]
        out.append(path if path.startswith(("./", "../", "/")) else str(top / path))
    return out


def _check_git_paths(argv: list[str], cwd: Path, top: Path, sub: str = "") -> None:
    """No argument may name a path outside the work tree: git diff would silently turn into diff --no-index
    and compare (or, with --stat and friends, describe) any file on the machine."""
    prev, after_dd = "", False
    for tok in argv:
        if after_dd:
            parts = [tok]  # everything after -- is a path, even when it starts with -
        elif tok == "--":
            after_dd, parts = True, []
        # a line range; only log's <range>:<file> names a file
        elif prev in _GIT_SPECS.get(sub, ((), (), {"-L", "-n"}))[2] or tok.startswith("-L"):
            value = tok[2:] if tok.startswith("-L") else tok
            parts = [value.rsplit(":", 1)[1]] if ":" in value else []
        else:
            parts = _git_path_parts(tok, cwd, top)
        prev = tok
        for part in parts:
            try:
                real = (cwd / part).resolve()
            except (OSError, RuntimeError):
                real = Path(os.path.normpath(cwd / part))
            if not real.is_relative_to(top):
                raise ToolError(f"{tok!r} points outside the work tree {top} (through .. or a symlink); the "
                                "Git tool only looks inside it")
            _scope.guard(cwd / part)  # and inside what this session may use (scope.py)


def git_targets(args: dict, cwd: Path) -> list[Path]:
    """For the outside-path question before a Git call runs (scope.call_targets): the work tree's top (found
    as git would, by the nearest .git above cwd) and every path the arguments name. [] for a call that will
    fail its own checks anyway."""
    from .instructions import find_project_root

    sub = args.get("subcommand")
    raw = args.get("args")
    try:
        if isinstance(raw, str) and not raw.strip().startswith("["):
            raw = shlex.split(raw)
        argv = git_validate(sub.strip() if isinstance(sub, str) else "", _list_arg({"args": raw}, "args", []), cwd)
    except (ToolError, ValueError, AttributeError):
        return []
    top = find_project_root(cwd)
    if not os.path.lexists(top / ".git"):
        return []
    out, after_dd = [top], False
    for tok in argv:
        if tok == "--" and not after_dd:
            after_dd = True
            continue
        for part in ([tok] if after_dd else _git_path_parts(tok, cwd, top)):
            p = Path(part)
            out.append(p if p.is_absolute() else cwd / p)
    return out


def git_env() -> dict:
    env = {k: v for k, v in os.environ.items()
           if k in ("PATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE", "LC_MESSAGES", "TZ", "USER", "LOGNAME",
                    "TMPDIR", "SYSTEMROOT") and not KEY_FILE_RE.search(k)}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_TERMINAL_PROMPT="0", GIT_PAGER="cat",
               PAGER="cat", GIT_OPTIONAL_LOCKS="0", GIT_ASKPASS="", SSH_ASKPASS="", GIT_ATTR_NOSYSTEM="1",
               GIT_NO_LAZY_FETCH="1", GIT_PROTOCOL_FROM_USER="0", GIT_NO_REPLACE_OBJECTS="1")
    return env


def _hide_key_content(text: str) -> str:
    """Drop diff bodies of key files and object hashes on lines naming one (defence in depth)."""
    out, hiding = [], False
    for line in text.split("\n"):
        if _DIFF_HEAD_RE.match(line) or line.startswith("commit "):
            hiding = bool(_KEY_NAME_RE.search(line)) and not line.startswith("commit ")
            if hiding:
                out.append(line)
                out.append("[content of an API key file hidden]")
                continue
        if hiding:
            continue
        out.append(_HEX_RE.sub("<hash hidden>", line) if _KEY_NAME_RE.search(line) else line)
    return "\n".join(out)


def _git_binary() -> str:
    """git by absolute path: the system's copy first, then the absolute PATH entries, never one inside the
    session's directories or a temporary directory (a planted git there would run with no sandbox at all)."""
    from .sandbox import trusted_executable

    acc = _scope.current()
    found = trusted_executable("git", untrusted=acc.scope.roots if acc is not None else [os.getcwd()])
    if not found:
        raise ToolError("git is not installed (outside the project and temporary directories)")
    return found


_git_local = threading.local()  # the OS sandbox plan of the Git call running on this thread, if any


def _git_proc(cmd: list[str], *, cwd: Path, env: dict, **kw) -> tuple[int | None, bytes, bytes]:
    """_run_proc for git: inside the call's OS sandbox when there is one (see _git_sandbox)."""
    plan = getattr(_git_local, "plan", None)
    if plan is not None:
        cmd, env = plan.argv_for(cmd, cwd), plan.environ(env)
    return _run_proc(cmd, cwd=cwd, env=env, timeout=GIT_TIMEOUT, **kw)


def _git_sandbox(git: str, cwd: Path, env: dict):
    """The OS sandbox for this call's git commands: every directory read-only, no network, the refused paths
    and key files hidden, so whatever a repository points git at (a symlink, an include, an alternate) it reads
    nothing a sandboxed Bash command could not. None when the session's sandbox is off (--no-sandbox) or
    unavailable; the symlink and directory checks still apply then."""
    from . import sandbox
    from .tools import sandbox_deny_paths

    acc = _scope.current()
    box = acc.sandbox if acc is not None and acc.sandbox is not None else sandbox.BashSandbox()
    if not box.enabled or not box.available()[0]:
        return None
    sc = acc.scope if acc is not None else _scope.Scope([cwd])
    try:
        return sandbox.wrap_command([git], cwd=cwd, rw_roots=[], deny_paths=sandbox_deny_paths(sc), network=False,
                                    home=sc.home or os.path.expanduser("~"), platform=box.platform, env=env,
                                    private_tmp=False)
    except sandbox.SandboxError as e:
        raise ToolError(f"the OS sandbox could not be set up for git, so it was not run: {e}") from None


def _git_run(git: str, args: list[str], cwd: Path, env: dict,
             stdin: bytes | None = None) -> tuple[int, str, bool]:
    """(returncode, stdout, whether stdout reached the cap and was cut)."""
    rc, out, _err = _git_proc([git, *GIT_HARDENING, *args], cwd=cwd, env=env, stdin=stdin,
                              max_out=MAX_PROC_OUTPUT)
    if rc is None:
        raise ToolError(f"git {args[0]} took longer than {GIT_TIMEOUT}s and was stopped")
    return rc, out.decode("utf-8", errors="replace"), len(out) >= MAX_PROC_OUTPUT


def _git_preflight(git: str, cwd: Path, env: dict) -> Path:
    """The work tree's top directory, after checking that cwd is inside one and that its config sets no
    filter or diff command that git might run."""
    rc, out, _ = _git_run(git, ["rev-parse", "--is-inside-work-tree", "--show-toplevel"], cwd, env)
    lines = out.splitlines()
    if rc != 0 or len(lines) < 2 or lines[0].strip() != "true":
        raise ToolError("the working directory is not inside a git work tree; the Git tool only reads a "
                        "repository from inside its work tree")
    top = Path(lines[1]).resolve()
    _check_git_dirs(git, cwd, env, top)
    rc, out, cut = _git_run(git, ["config", "--list", "--show-scope", "--show-origin", "--includes", "-z"], cwd, env)
    if rc != 0 or cut:
        raise ToolError("could not read this repository's git config, so the Git tool will not run here")
    bad, items = set(), out.split("\0")
    # -z: scope NUL origin NUL key LF value NUL
    for scope, origin, entry in zip(items[0::3], items[1::3], items[2::3], strict=False):
        key = entry.split("\n", 1)[0]
        if origin.startswith("file:"):  # the repository's config, or a file it includes (include.path, includeIf)
            _check_git_file(cwd / origin[len("file:"):], "this repository's git config includes", top)
        if scope != "command" and _GIT_CONFIG_REFUSED.match(key):
            bad.add(key)
        if scope != "command" and re.fullmatch(r"remote\..+\.promisor|extensions\.partialclone", key, re.I):
            raise ToolError(f"this repository is a partial clone ({key} is set): git could fetch missing objects "
                            "over the network, so the Git tool refuses to run here")
    if bad:
        raise ToolError(f"this repository's git config sets {', '.join(sorted(bad))}; git could run that "
                        "command (filters and diff drivers can be switched on from .git/info/attributes), so the "
                        "Git tool refuses to run here. Use Bash if you trust this repository")
    # a submodule has its own config and attributes, which status and diff would act on in child gits
    rc, out, cut = _git_run(git, ["ls-files", "--stage", "-z"], top, env)  # the whole index, not just cwd
    if rc != 0 or cut:
        raise ToolError("could not list this repository's index to check for submodules, so the Git tool will "
                        "not run here")
    if (top / ".gitmodules").exists() or any(e.startswith("160000 ") for e in out.split("\0")):
        raise ToolError("this repository has submodules; git would run inside them with their own config, so "
                        "the Git tool refuses to run here. Use Bash if you trust the submodules")
    return top


def _check_git_file(path: Path, what: str, top: Path) -> None:
    """A file git reads besides the work tree (an included config, the git directory, an alternate object
    store) must be one the call may use: otherwise the Git tool, which asks nobody, would read outside the
    session's directories. Paths inside the work tree `top` are left to git_tool's own check of top."""
    real = Path(os.path.realpath(path))
    if real == top or top in real.parents:
        return
    try:
        _scope.guard(path)
    except ToolError as e:
        raise ToolError(f"{what} {path}, and {e}; the Git tool refuses to run here. Use Bash (which asks) "
                        "if this repository is meant to reach it") from None


GIT_SYMLINK_SCAN_LIMIT = 50000
_LOOSE_OBJECT_DIR = re.compile(r"^[0-9a-f]{2}$")


def _read_nofollow(path: Path, limit: int = 1 << 20) -> str | None:
    """A small file's text, opened with O_NOFOLLOW (a symlink fails); None when it does not exist."""
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0))
    except FileNotFoundError:
        return None
    except OSError as e:
        why = os.strerror(e.errno) if e.errno is not None else str(e)
        raise ToolError(f"{path} could not be read safely ({why}); the Git tool refuses to run "
                        "here") from None
    with os.fdopen(fd, "rb") as f:
        return f.read(limit).decode("utf-8", errors="replace")


def _find_git_dir(cwd: Path) -> tuple[Path, Path] | None:
    """(git directory, common directory) of the repository around cwd, found without running git, reading
    every file involved with O_NOFOLLOW. None when there is no .git above cwd."""
    for d in [cwd, *cwd.parents]:
        dot = d / ".git"
        if not os.path.lexists(dot):
            continue
        if dot.is_symlink():
            git_dir = Path(os.path.realpath(dot))
        elif dot.is_dir():
            git_dir = dot
        else:
            text = _read_nofollow(dot) or ""
            first = text.splitlines()[0] if text else ""
            if not first.startswith("gitdir:"):
                return None
            git_dir = Path(os.path.normpath(d / first[len("gitdir:"):].strip()))
        common_rel = _read_nofollow(git_dir / "commondir") if not os.path.islink(git_dir / "commondir") else None
        common = Path(os.path.normpath(git_dir / common_rel.strip())) if common_rel and common_rel.strip() else git_dir
        return git_dir, common
    return None


def _refuse_git_symlinks(*dirs: Path) -> None:
    """No file git reads in these git directories may be a symlink: HEAD, config, packed-refs, shallow,
    commondir, gitdir, objects/info/alternates, info/grafts, every ref and reflog... git prints a bad line of
    such a file in its error messages, so a symlink to ~/.aws/credentials would show the credentials. Loose
    objects and packs are not walked (git cannot print them when they are not valid objects)."""
    seen = 0
    for top in dict.fromkeys(dirs):
        for path in (top, *[top / n for n in ("commondir", "gitdir")]):
            if path != top and os.path.islink(path):
                raise ToolError(f"{path} is a symlink; git would read whatever it points to and could print it, "
                                "so the Git tool refuses to run here")
        stack = [top]
        while stack:
            d = stack.pop()
            try:
                entries = list(os.scandir(d))
            except OSError:
                continue
            for e in entries:
                seen += 1
                if seen > GIT_SYMLINK_SCAN_LIMIT:
                    raise ToolError("this repository's git directory has too many files to check for symlinks, "
                                    "so the Git tool will not run here; use Bash")
                if e.is_symlink():
                    raise ToolError(f"{e.path} is a symlink; git would read whatever it points to and could print "
                                    "it, so the Git tool refuses to run here")
                if e.is_dir(follow_symlinks=False):
                    if os.path.basename(d) == "objects" and (_LOOSE_OBJECT_DIR.match(e.name) or e.name == "pack"):
                        continue
                    stack.append(Path(e.path))


def _check_git_dirs(git: str, cwd: Path, env: dict, top: Path) -> None:
    """The git directory and the common directory (a .git file or a worktree can point anywhere) and every
    alternate object store must lie where the call may read."""
    rc, out, _ = _git_run(git, ["rev-parse", "--absolute-git-dir", "--git-common-dir"], cwd, env)
    lines = out.splitlines()
    if rc != 0 or len(lines) < 2:
        raise ToolError("could not find this repository's git directory, so the Git tool will not run here")
    git_dir, common = cwd / lines[0], cwd / lines[1]
    _check_git_file(git_dir, "this repository's git directory is", top)
    _check_git_file(common, "this repository's common git directory is", top)
    _refuse_git_symlinks(git_dir, common)
    alternates = common / "objects" / "info" / "alternates"
    text = _read_nofollow(alternates)
    if text is not None:
        for line in text.splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                _check_git_file(common / "objects" / line, "this repository borrows objects from", top)


def _check_git_objects(git: str, sub: str, argv: list[str], cwd: Path, env: dict) -> None:
    """show and diff print blobs given by hash (or a tag pointing at one) without any name to check, so
    every revision they get must be a commit or a tree; files are named as rev:path, which is guarded."""
    if sub not in ("show", "diff"):
        return
    revs = []
    for tok in argv:
        if tok == "--":
            break
        if tok.startswith("-") or ":" in tok:
            continue
        revs += [r.lstrip("^") for r in re.split(r"\.\.\.?", tok) if r.lstrip("^")]
    if not revs:
        return
    rc, out, _ = _git_run(git, ["cat-file", "--batch-check=%(objecttype)"], cwd, env,
                       stdin="".join(f"{r}^{{}}\n" for r in revs).encode())
    if rc != 0:
        raise ToolError("could not check the revisions given to git")
    answers = out.split("\n")
    if answers and answers[-1] == "":
        answers.pop()
    if len(answers) != len(revs):
        raise ToolError("could not check the revisions given to git")
    for rev, kind in zip(revs, answers, strict=True):
        kind = kind.strip()
        if kind in ("blob",) or (kind not in ("commit", "tree") and not kind.endswith(("missing", "ambiguous"))):
            raise ToolError(f"{rev!r} is a {kind} object; git {sub} only takes commits and trees here. Name a "
                            "file as <rev>:<path> instead")


@scoped
def git_tool(args: dict, cwd: Path) -> str:
    sub = _arg(args, "subcommand", str).strip()
    raw = args.get("args")
    if isinstance(raw, str) and not raw.strip().startswith("["):
        try:
            raw = shlex.split(raw)
        except ValueError as e:
            raise ToolError(f"cannot split args: {e}") from None
        args = {**args, "args": raw}
    argv = git_validate(sub, _list_arg(args, "args", []), cwd)
    git = _git_binary()
    env = git_env()
    _scope.guard(cwd)
    found = _find_git_dir(Path(cwd))
    if found is not None:  # before git reads anything: no symlink in the git directory may lead elsewhere
        _refuse_git_symlinks(*found)
    plan = _git_sandbox(git, cwd, env)
    _git_local.plan = plan
    try:
        top = _git_preflight(git, cwd, env)
        _scope.guard(top)  # git reads the whole work tree (status, diff) and its .git directory
        _check_git_paths(argv, cwd, top, sub)
        _check_git_objects(git, sub, argv, cwd, env)
        cmd = [git, *GIT_HARDENING, sub, *_GIT_FORCED.get(sub, []), *argv]
        for tree in _EMPTY_TREES:  # in-tree .gitattributes are ignored, so no filter or diff driver runs
            env["GIT_ATTR_SOURCE"] = tree
            rc, out, err = _git_proc(cmd, cwd=cwd, env=env, max_out=MAX_GIT_OUTPUT)
            if rc is None or b"bad --attr-source" not in err:
                break
    finally:
        _git_local.plan = None
        if plan is not None:
            plan.cleanup()
    if rc is None:
        raise ToolError(f"git {sub} took longer than {GIT_TIMEOUT}s and was stopped")
    cut = len(out) >= MAX_GIT_OUTPUT
    text = _hide_key_content(out.decode("utf-8", errors="replace")).rstrip("\n")
    errs = _hide_key_content(err.decode("utf-8", errors="replace")).strip()
    parts = []
    if cut:
        parts.append(f"(output stopped after {MAX_GIT_OUTPUT // 1024 // 1024} MB; narrow the command)")
    elif rc != 0:
        parts.append(f"git exited with code {rc}")
    if text:
        parts.append(truncate(text, MAX_RESULT_CHARS * 5 // 6))
    if errs:
        parts.append("stderr:\n" + truncate(errs, MAX_RESULT_CHARS // 6))
    return "\n".join(parts) if parts else "(no output)"


# ---------------------------------------------------------------- TodoWrite

TODO_STATUSES = ("pending", "in_progress", "completed", "dropped")
MAX_TODOS = 20  # a longer list keeps its first MAX_TODOS items (and the reply says so)
MAX_TODO_CHARS = 120  # of an item's text, and of the "now" note
_TODO_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]+")


def clean_todo_text(text: str, limit: int = MAX_TODO_CHARS) -> str:
    """One short line of plain text: escape sequences dropped, control, bidi and zero-width characters turned
    into spaces, whitespace collapsed, cut to `limit` with "…"."""
    from .tools import plain_text

    text = " ".join(_TODO_CONTROL.sub(" ", plain_text(text)).split())
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


class TodoList:
    """A per-agent todo list: an ordered list of steps, each pending, in_progress, completed or dropped, plus an
    optional one-line "now" note. The TodoWrite tool replaces it wholesale on each call. The status line, the
    checklist printed when it changes, /todos and compaction all read it from here."""

    def __init__(self):
        self._lock = threading.Lock()
        self._items: list[dict] = []
        self._now = ""
        self.cut = 0  # items left out of the last replace() because the list was longer than MAX_TODOS

    def replace(self, items: list, now: object = None) -> None:
        """Set the list. Raises ToolError (and keeps the old list) on an item that is not an object, has no
        text or has an unknown status. "content" holds the text ("title" is taken for it too); the "activeForm"
        that older versions saved is ignored, so their sessions still load."""
        clean = []
        for n, it in enumerate(items[:MAX_TODOS], 1):
            if not isinstance(it, dict):
                raise ToolError(f"todo {n} must be an object with content and status")
            content, status = it.get("content", it.get("title")), it.get("status", "pending")
            if not isinstance(content, str) or not clean_todo_text(content):
                raise ToolError(f"todo {n} needs a non-empty 'content' string")
            if status not in TODO_STATUSES:
                raise ToolError(f"todo {n} has status {str(status)[:40]!r}; use one of: {', '.join(TODO_STATUSES)}")
            clean.append({"content": clean_todo_text(content), "status": status})
        if sum(1 for it in clean if it["status"] == "in_progress") > 1:
            raise ToolError("only one todo may be in_progress at a time")
        if now is not None and not isinstance(now, str):
            raise ToolError("'now' must be a string")
        with self._lock:
            self._items = clean
            self._now = clean_todo_text(now) if now else ""
            self.cut = max(0, len(items) - MAX_TODOS)

    def items(self) -> list[dict]:
        with self._lock:
            return [dict(it) for it in self._items]

    @property
    def now(self) -> str:
        with self._lock:
            return self._now

    def state(self) -> tuple[tuple[tuple[str, str], ...], str]:
        """What the checklist compares to tell whether the list changed."""
        with self._lock:
            return tuple((it["content"], it["status"]) for it in self._items), self._now

    def position(self) -> tuple[int, int, str, str] | None:
        """(number of the step in hand, steps counted, its text, the next pending step's text or ""), or None
        without a list. The step in hand is the first in_progress one, else the first pending one; dropped
        steps are not counted. A list with every step completed gives the last one, numbered total/total."""
        with self._lock:
            live = [it for it in self._items if it["status"] != "dropped"]
        if not live:
            return None
        at = next((i for i, it in enumerate(live) if it["status"] == "in_progress"), None)
        if at is None:
            at = next((i for i, it in enumerate(live) if it["status"] == "pending"), len(live) - 1)
        nxt = next((it["content"] for it in live[at + 1:] if it["status"] == "pending"), "")
        return at + 1, len(live), live[at]["content"], nxt

    def current(self) -> str | None:
        """The text of the first in_progress item, or None."""
        with self._lock:
            return next((it["content"] for it in self._items if it["status"] == "in_progress"), None)

    def progress(self) -> str | None:
        """The step in progress as "2/4 text" (a sub-agent's row), or None when nothing is in progress."""
        pos = self.position()
        return f"{pos[0]}/{pos[1]} {pos[2]}" if pos and self.current() is not None else None

    def done(self) -> bool:
        with self._lock:
            return bool(self._items) and all(it["status"] in ("completed", "dropped") for it in self._items)

    def render(self) -> str:
        """The list as plain text (/todos, compaction): one "[x] text" line per item, then "now: ..." if set."""
        marks = {"pending": "[ ]", "in_progress": "[>]", "completed": "[x]", "dropped": "[-]"}
        items = self.items()
        if not items:
            return "(no todos)"
        lines = [f"{marks[it['status']]} {it['content']}" for it in items]
        now = self.now
        return "\n".join(lines + ([f"now: {now}"] if now else []))

    def ack(self) -> str:
        """TodoWrite's reply to the model: short, since the model has just sent the list itself."""
        items = self.items()
        if not items:
            return "Todo list cleared."
        done = sum(1 for it in items if it["status"] == "completed")
        pos = self.position()
        where = f"; step {pos[0]}/{pos[1]} in hand" if pos and not self.done() else ""
        cut = f" Only the first {MAX_TODOS} items were kept ({self.cut} left out)." if self.cut else ""
        return f"Todo list saved: {done}/{len(items)} completed{where}.{cut}"


def make_todo_tool(todo_list: TodoList) -> Tool:
    def todo_tool(args: dict, cwd: Path) -> str:
        todo_list.replace(_list_arg(args, "todos"), args.get("now"))
        return todo_list.ack()

    return Tool("TodoWrite", "The todo list for a task of several steps, shown to the user: short steps in order, "
                "each pending, in_progress, completed or dropped. Send the whole list each time. It needs no "
                "permission, so send it beside the calls doing the work, not in a reply of its own.",
                [Param("todos", "array", f"the whole list, at most {MAX_TODOS} {{content, status}} objects", items={
                    "type": "object", "properties": {"content": {"type": "string"},
                                                     "status": {"type": "string", "enum": list(TODO_STATUSES)}},
                    "required": ["content", "status"]}),
                 Param("now", "string", "one line on what you are doing now", False)],
                todo_tool, summary_keys=())


DEFAULT_TODO_LIST = TodoList()


# ---------------------------------------------------------------- MultiEdit

def _new_file_gid(d: Path) -> int:
    """The group a new file in d gets: the directory's on setgid directories (and BSD/macOS), else ours."""
    st = d.stat()
    if st.st_mode & stat.S_ISGID or sys.platform == "darwin" or "bsd" in sys.platform:
        return st.st_gid
    return os.getegid()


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


_edit_locks: dict[str, threading.Lock] = {}
_edit_locks_guard = threading.Lock()


def _edit_lock(target: Path) -> threading.Lock:
    """One lock per file, so parallel sub-agents editing the same file never lose each other's changes."""
    with _edit_locks_guard:
        return _edit_locks.setdefault(str(target), threading.Lock())


@scoped
def multiedit_tool(args: dict, cwd: Path) -> str:
    path, target, edits = _multiedit_args(args, cwd)
    with _edit_lock(target):
        return _multiedit_locked(path, target, edits)


def multiedit_prematch(args: dict, cwd: Path) -> None:
    """Everything MultiEdit checks before it writes, each edit against the text the ones before it leave, so a
    call that cannot apply fails before the user is asked. The run checks it all again under the file's lock."""
    _multiedit_plan(*_multiedit_args(args, cwd))


def _multiedit_args(args: dict, cwd: Path) -> tuple[Path, Path, list]:
    path = _resolve(args.get("path"), cwd)
    edits = _list_arg(args, "edits")
    _refuse_key_file(path)
    target = _scope.guard(path, write=True)  # write through a symlink rather than replacing it
    if not path.exists():
        raise ToolError(f"file not found: {path}")
    if not edits:
        raise ToolError("'edits' must contain at least one edit")
    _refuse_key_file(target)
    return path, target, edits


def _multiedit_plan(path: Path, target: Path, edits: list) -> tuple[str, int, os.stat_result]:
    """(the file's text after every edit, the number of replacements, its stat), or the ToolError MultiEdit
    gives."""
    from . import tools as _tools

    data, cut = read_regular(target, _tools.MAX_READ_BYTES)
    if cut:
        raise ToolError(f"{path} is larger than {_tools.MAX_READ_BYTES // 1024 // 1024} MB; edit it with Bash")
    st = target.stat()
    if st.st_nlink > 1:  # the rename below would split the hard link
        raise ToolError(f"{path} has other hard links, which replacing it would break (and Edit refuses to write "
                        "through them); not changed")
    if hasattr(os, "getuid") and st.st_uid != os.getuid():  # the rename would change the owner
        raise ToolError(f"{path} belongs to another user, which replacing it would change; use Edit instead")
    text = data.decode("utf-8")  # bytes in, bytes out: CRLF and lone CR line endings are kept as they are
    total = 0
    for n, e in enumerate(edits, 1):
        if not isinstance(e, dict):
            raise ToolError(f"edit {n}: must be an object with old_string and new_string")
        try:
            old, new = _arg(e, "old_string", str), _arg(e, "new_string", str)
            replace_all = _arg(e, "replace_all", bool, False)
        except ToolError as err:
            raise ToolError(f"edit {n}: {err}") from None
        if old == "":
            raise ToolError(f"edit {n}: old_string must not be empty; use Write to create or overwrite a file")
        if old == new:
            raise ToolError(f"edit {n}: old_string and new_string are identical; nothing to change")
        count = text.count(old)
        if count == 0:
            hint = ""
            if old.strip() and old.strip() in text:
                hint = " (it does appear with different surrounding whitespace; copy it exactly)"
            raise ToolError(f"edit {n}: old_string not found in {path}{hint} (after the earlier edits). "
                            "Nothing was written.")
        if count > 1 and not replace_all:
            raise ToolError(f"edit {n}: old_string occurs {count} times in {path}; add surrounding context to "
                            "make it unique, or set replace_all to true. Nothing was written.")
        text = text.replace(old, new) if replace_all else text.replace(old, new, 1)
        total += count if replace_all else 1
    return text, total, st


def _multiedit_locked(path: Path, target: Path, edits: list) -> str:
    text, total, st = _multiedit_plan(path, target, edits)
    mode = stat.S_IMODE(st.st_mode)
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    try:
        try:
            if not _scope.fd_in_dir(fd, target.parent):  # the directory was not swapped for a link since the check
                raise ToolError(f"{path} changed while it was being edited; nothing was written")
        except BaseException:
            os.close(fd)
            raise
        if hasattr(os, "chown") and _new_file_gid(target.parent) != st.st_gid:
            try:  # keep the file's group, as an in-place write would
                os.chown(tmp, -1, st.st_gid)
            except OSError:
                raise ToolError(f"{path} belongs to group {st.st_gid}, which a replaced file could not keep; "
                                "use Edit instead") from None
        with os.fdopen(fd, "wb") as f:
            f.write(text.encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())  # the new content is on disk before the rename makes it visible
        os.chmod(tmp, mode)
        if _scope.guard(path, write=True) != target:
            raise ToolError(f"{path} changed while it was being edited; nothing was written")
        os.replace(tmp, target)
        _fsync_dir(target.parent)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return f"Edited {path}: applied {len(edits)} edit(s), {total} replacement(s)."


# ---------------------------------------------------------------- registry

SAFE_TOOLS: dict[str, Tool] = {t.name: t for t in [
    Tool("LS", "Directory tree with sizes; honours .gitignore, skips .git, virtualenvs and build directories.",
         [Param("path", "string", "directory (default: working directory)", False),
          Param("depth", "integer", f"levels to descend (default 2, max {MAX_LS_DEPTH})", False),
          Param("show_ignored", "boolean", "also list .gitignored entries (default false)", False)],
         ls_tool, summary_keys=("path",)),
    Tool("FileInfo", "Size, modification time, permissions, line count, text/binary and sha256 of a file.",
         [Param("path", "string", "file or directory path")],
         fileinfo_tool, summary_keys=("path",)),
    Tool("Diff", "Unified diff of a file against another file or against given text.",
         [Param("path", "string", "the original file"),
          Param("other_path", "string", "file to compare with", False),
          Param("text", "string", "text to compare with, instead of other_path", False),
          Param("context", "integer", "context lines (default 3)", False)],
         diff_tool, summary_keys=("path",)),
    Tool("MultiEdit", "Apply several exact-string edits to one file in order, all or nothing. Each edit is "
         "{old_string, new_string, replace_all?} with the same rules as Edit and "
         "applies to the text the edits before it left.",
         [Param("path", "string", "file path"),
          Param("edits", "array", "list of {old_string, new_string, replace_all?} objects", items={
              "type": "object", "properties": {"old_string": {"type": "string"}, "new_string": {"type": "string"},
                                               "replace_all": {"type": "boolean"}},
              "required": ["old_string", "new_string"]})],
         multiedit_tool, gated=True, summary_keys=("path",), prematch=multiedit_prematch),
    Tool("Data", "Parse JSON, TOML or CSV from a file or text and query it with a path like .a.b, .items[0], "
         ".items[*].name or [\"some key\"].",
         [Param("path", "string", "file to read", False),
          Param("text", "string", "inline data instead of a file", False),
          Param("format", "string", "json, toml, csv or tsv (default: guessed)", False),
          Param("query", "string", "path to select (default: all)", False),
          Param("header", "boolean", "CSV has a header row (default true)", False)],
         data_tool, summary_keys=("path", "query")),
    Tool("Git", "Read-only git: status, log, diff, show, blame, branch, rev-parse or ls-files, with allowlisted "
         "options. No writes, no network.",
         [Param("subcommand", "string", "status, log, diff, show, blame, branch, rev-parse or ls-files"),
          Param("args", "array", "arguments as a list of strings, e.g. [\"--oneline\", \"-n\", \"5\"]", False,
                items={"type": "string"})],
         git_tool, summary_keys=("subcommand",)),
    Tool("Calc", "Exact calculator: + - * / // % ** with integers and fractions, math functions (sqrt, log, sin, "
         "gcd, factorial, comb...), base conversion (0x/0o/0b input, to_base output) and unit conversion.",
         [Param("expression", "string", "arithmetic expression, e.g. 2**64/3 or sqrt(2)*pi"),
          Param("to_base", "string", "show an integer result in base 2-36, or hex/oct/bin", False),
          Param("from_unit", "string", "convert the result from this unit (km, lb, h, GiB, C...)", False),
          Param("to_unit", "string", "unit to convert to", False)],
         calc_tool, summary_keys=("expression",)),
    Tool("DateTime", "Current time in any zone, convert between zones, add or subtract durations, or the "
         "difference between two dates.",
         [Param("action", "string", "now, convert, add, subtract or diff (default now)", False),
          Param("datetime", "string", "ISO date or datetime (default now)", False),
          Param("end", "string", "second datetime for diff (default now)", False),
          Param("tz", "string", "IANA zone, UTC or local (default) for now and for input without an offset", False),
          Param("to_tz", "string", "target zone for convert", False),
          Param("weeks", "number", "amounts for add/subtract (with days, hours, minutes, seconds)", False),
          Param("days", "number", "", False), Param("hours", "number", "", False),
          Param("minutes", "number", "", False), Param("seconds", "number", "", False)],
         datetime_tool, summary_keys=("action",)),
    Tool("Encode", "Encode, decode or hash given text: base64, base64url, hex, url (encode/decode), sha256, sha1, "
         "md5.",
         [Param("op", "string", "e.g. base64_encode, base64url_decode, hex_encode, url_decode, sha256"),
          Param("text", "string", "the input text")],
         encode_tool, summary_keys=("op",)),
    Tool("RegexTest", "Test a Python regular expression on given text and show matches with spans and groups. "
         f"Stopped after {REGEX_TIMEOUT:g}s.",
         [Param("pattern", "string", "the regular expression"),
          Param("text", "string", "text to search"),
          Param("flags", "string", "letters from imsxa (ignorecase, multiline, dotall, verbose, ascii)", False),
          Param("max_matches", "integer", "matches to show (default 20)", False)],
         regex_tool, summary_keys=("pattern",)),
    make_todo_tool(DEFAULT_TODO_LIST),
]}

"""Live dogfood: try each feature of shh-code once against the real Tinfoil enclaves, in tiny, capped turns, and
log what every step cost to a ledger. Not part of the test suite; tests/test_live_dogfood_script.py checks it
offline (--dry-run, --list, the cap, the ledger and the redaction).

    .venv/bin/python scripts/live_dogfood.py --dry-run          # the plan, estimates and bounds; no network
    .venv/bin/python scripts/live_dogfood.py --list             # the step names
    .venv/bin/python scripts/live_dogfood.py --cap 400000 --ledger ledger.md               # everything
    .venv/bin/python scripts/live_dogfood.py --only account,chat --cap 25000 --ledger ledger.md --start-total 5538

Isolation. Every step runs with its working directory in a fresh temporary project, and all steps share one
temporary HOME, SHH_HOME, XDG_CONFIG_HOME, XDG_DATA_HOME and XDG_CACHE_HOME, so sessions, memories, settings,
release floors, lock files and the Sigstore cache never touch your own home, and the one-time move of old XDG
directories only ever sees the empty temporary ones. (The app also refuses, and hides from Bash, the ~/.shh and
~/.ssh of the home directory the password database names, so the real ones stay out of reach with the temporary
HOME too.) PATH and the proxy and CA variables (HTTPS_PROXY, SSL_CERT_FILE and the like) are passed on as they
are; every other *_API_KEY variable (OPENAI_API_KEY, ANTHROPIC_API_KEY, ...), every *_TOKEN and *_SECRET*
variable, and every SHH_* and XDG_* variable are dropped.

The API key. The app looks for TINFOIL_API_KEY in the environment first, then in the keys directories, then in
the editable checkout. To make the lookup deterministic, this script hands every child the key in the
TINFOIL_API_KEY variable: taken from this process's own TINFOIL_API_KEY when that is set, otherwise read from
the checkout's TINFOIL_API_KEY file (or --key-file), which must be 0600. The key is never printed or written,
and everything this script prints or saves is passed through redact() first.

Budget. --cap (required for a live run) bounds the tokens this run may spend, in plus out. Each step has a
worst-case bound besides its estimate: every child gets --max-turns and --subagent-max-turns (SUB_TURNS unless
the step needs more), so a typed turn makes at most that many model requests, and a conversation of n requests
is bounded by conversation_bound(n): a first request of at most FIRST_PROMPT tokens, each later one larger by at
most one reply (MAX_OUT, the --max-tokens every child gets, which caps sub-agents' replies too) and TOOL_OUT
tokens of tool output, plus MAX_OUT out per request. In code mode every main request may start a sub-agent, so
each step counts one sub-agent conversation per main request (the bound assumes at most one Agent call per
reply; a -p step that is not meant to start one fails when its stderr shows an Agent call). A web reader gets
READER_BOUND (a fetched page of up to 40,000 characters plus its prompt), and the websearch enclave's PII and
injection checks, billed but never reported back, are counted at a fixed WEB_CHECK allowance per search, noted
in the ledger. A step may start only if what was spent plus its bound (or its estimate, if larger) stays within the
cap; the first step that does not fit stops the run, and every later step is skipped too. After each step the
real usage is read: from `--output-format json` for -p runs, and from the `/usage` line of a REPL session
(rounded to the display's precision, such as 4.6K); when it cannot be read, or a typed turn did not finish in
time (its usage would be a stale one; the step fails), the step counts at its bound. A
step that turns out to have used more than its bound (its assumptions did not hold: malformed-call repairs,
say, which the bound does not count, or a larger tool output) stops the run as well.

The cap is therefore not a hard limit. It is checked before a step on the step's bound and after it on what the
step really used, never during it, and the bounds assume one Agent call and one web search or fetch per reply.
The app limits how many sub-agents run at once (MAX_PARALLEL), not how many one reply may start, so a reply that
starts several sub-agents, or makes several web calls, spends them all before the step ends; the unexpected-Agent
check and the overrun stop only fire afterwards. The overrun of one step is at most what such a reply adds
(a few sub-agent or reader conversations, see conversation_bound and READER_BOUND); keep the cap that far below
what you can afford. The account check comes
first, and an out-of-credit, rejected-key or rate-limit refusal (exit code 5, or the message in the REPL) stops
the run.

Ledger. One markdown row per step that ran (or was skipped) is appended to --ledger (required for a live run),
keeping its columns: | # | when | what | model | in | out | total | running total | note |. The running total
starts from --start-total, or from the last row's running total when that is not given. Logs of every step,
redacted, go to <workdir>/logs; the work directory is kept and its path printed at the end.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as _dt
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SHH = ROOT / ".venv" / "bin" / "shh-code"
DEFAULT_KEY_FILE = ROOT / "TINFOIL_API_KEY"
DEFAULT_MODEL = "glm-5-3"
KEY_ENV = "TINFOIL_API_KEY"

P_TIMEOUT = 360.0  # one -p run, attestation included
START_TIMEOUT = 240.0  # a REPL's startup attestation
TURN_TIMEOUT = 300.0  # one REPL turn
MAX_OUT = 2048  # --max-tokens of every model run (sub-agents' replies included)
SUB_TURNS = 1  # --subagent-max-turns of every model run, unless a step needs more
FIRST_PROMPT = 8_000  # tokens in a conversation's first request: system prompt, tools, instructions (~5.5K measured)
TOOL_OUT = 4_000  # tokens of tool output one round of tool calls adds, at most, in these tiny projects
READER_BOUND = FIRST_PROMPT + 12_000 + MAX_OUT  # one web reader request: its prompt and up to 40,000 chars of page
WEB_CHECK = 8_000  # assumed, not measured: the websearch enclave's PII and injection checks of one search


def common(sub_turns: int = SUB_TURNS) -> list[str]:
    """The options every model run gets: low effort, the reply cap, the sub-agent round cap, no animations."""
    return ["--effort", "low", "--max-tokens", str(MAX_OUT), "--subagent-max-turns", str(sub_turns),
            "--no-animations"]



def conversation_bound(requests: int) -> int:
    """Tokens in + out that a conversation of `requests` model requests can use, at most: request k (from 1)
    carries at most FIRST_PROMPT + (k - 1) * (MAX_OUT + TOOL_OUT) tokens in, and each gives MAX_OUT out."""
    n = max(0, requests)
    return n * FIRST_PROMPT + n * (n - 1) // 2 * (MAX_OUT + TOOL_OUT) + n * MAX_OUT


# ------------------------------------------------------------------------------------------- redaction

REDACTED = "<redacted>"
_KEY_PATTERNS = [
    re.compile(r"\btk_[A-Za-z0-9_\-]{6,}"),  # Tinfoil keys
    re.compile(r"\bsk-[A-Za-z0-9_\-]{10,}"),  # OpenAI-style keys
    re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{8,}"),  # an Authorization header
    re.compile(r"(?<![A-Za-z0-9+/=_\-])[A-Za-z0-9+/_\-]{40,}={0,2}(?![A-Za-z0-9+/=_\-])"),  # long base64/hex runs
]


def redact(text: str, secrets: list[str] | tuple[str, ...] = ()) -> str:
    """`text` with every known secret value and anything that looks like a key replaced by <redacted>. Long
    base64 or hex runs go too, so a fingerprint in a banner is redacted as well; that is the safe side."""
    for s in sorted((s for s in secrets if s and len(s) >= 8), key=len, reverse=True):
        text = text.replace(s, REDACTED)
    for p in _KEY_PATTERNS:
        text = p.sub(REDACTED, text)
    return text


# ------------------------------------------------------------------------------------------- budget

@dataclasses.dataclass
class Usage:
    inp: int = 0
    out: int = 0
    cached: int = 0
    cost: float | None = None
    source: str = "json"  # json (exact), usage (the /usage line, rounded) or estimate

    @property
    def total(self) -> int:
        return self.inp + self.out


class Budget:
    """The run's token cap: a step may start only if what was spent plus its bound stays within it."""

    def __init__(self, cap: int) -> None:
        if cap < 0:
            raise ValueError("the cap cannot be negative")
        self.cap = cap
        self.spent = 0

    def allows(self, estimate: int) -> bool:
        return self.spent + estimate <= self.cap

    def add(self, tokens: int) -> None:
        self.spent += max(0, tokens)

    @property
    def left(self) -> int:
        return self.cap - self.spent


# ------------------------------------------------------------------------------------------- ledger

_ROW = re.compile(r"^\|\s*(\d+)\s*\|")


def _number(cell: str) -> int | None:
    digits = re.sub(r"[^\d]", "", cell)
    return int(digits) if digits else None


class Ledger:
    """The markdown ledger: a header and rows | # | when | what | model | in | out | total | running total |
    note |. Rows are only ever appended."""

    COLUMNS = ("#", "when", "what", "model", "in", "out", "total", "running total", "note")

    def __init__(self, path: Path) -> None:
        self.path = path

    def _rows(self) -> list[list[str]]:
        if not self.path.exists():
            return []
        rows = []
        for line in self.path.read_text().splitlines():
            if _ROW.match(line):
                rows.append([c.strip() for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))])
        return rows

    def next_number(self) -> int:
        nums = [int(r[0]) for r in self._rows() if r and r[0].isdigit()]
        return max(nums) + 1 if nums else 1

    def last_running_total(self) -> int:
        rows = self._rows()
        for r in reversed(rows):
            if len(r) >= 8:
                n = _number(r[7])
                if n is not None:
                    return n
        return 0

    def append(self, *, when: str, what: str, model: str, usage: Usage | None, running: int, note: str) -> str:
        if not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("# Live ledger\n\n| " + " | ".join(self.COLUMNS) + " |\n|"
                                 + "|".join("---" for _ in self.COLUMNS) + "|\n")

        def cell(s: str) -> str:
            return s.replace("|", "\\|").replace("\n", " ")

        approx = "~" if usage is not None and usage.source != "json" else ""
        nums = (["", "", ""] if usage is None else
                [f"{approx}{usage.inp:,}", f"{approx}{usage.out:,}", f"{approx}{usage.total:,}"])
        row = "| " + " | ".join([str(self.next_number()), cell(when), cell(what), cell(model), *nums,
                                 f"{running:,}", cell(note)]) + " |"
        text = self.path.read_text()
        with self.path.open("a") as f:
            f.write(("" if text.endswith("\n") or not text else "\n") + row + "\n")
        return row


# ------------------------------------------------------------------------------------------- running things

@dataclasses.dataclass
class Result:
    ok: bool
    note: str = ""
    usage: Usage | None = None
    model: str = DEFAULT_MODEL
    stop: bool = False  # the provider refused (credit, key, rate limit): stop the whole run


REFUSALS = ("out of credit", "API key rejected", "rate limited", "insufficient_quota")


class Ctx:
    """What the steps share: the shh-code command, the temporary directories and the children's environment."""

    def __init__(self, shh: Path, workdir: Path, key: str, verbose: bool = False) -> None:
        self.shh = shh
        self.workdir = workdir
        self.key = key
        self.verbose = verbose
        self.user_home = workdir / "home"  # HOME for the children, apart from the real one
        self.home = workdir / "shh-home"
        self.logs = workdir / "logs"
        for d in (self.user_home, self.home, self.logs, workdir / "xdg-config", workdir / "xdg-data",
                  workdir / "xdg-cache"):
            d.mkdir(parents=True, exist_ok=True)
        os.chmod(self.home, 0o700)
        os.chmod(self.user_home, 0o700)
        base = {k: v for k, v in os.environ.items()
                if not k.startswith(("SHH_", "XDG_")) and not _secret_name(k)
                and k not in ("HOME", "NO_COLOR")}
        base.update(HOME=str(self.user_home), SHH_HOME=str(self.home), XDG_CONFIG_HOME=str(workdir / "xdg-config"),
                    XDG_DATA_HOME=str(workdir / "xdg-data"), XDG_CACHE_HOME=str(workdir / "xdg-cache"),
                    NO_COLOR="1", TERM="xterm-256color", LANG="C.UTF-8", PYTHONIOENCODING="utf-8",
                    COLUMNS="200", INPUTRC=os.devnull)
        base[KEY_ENV] = key
        self.env = base

    def project(self, name: str, files: dict[str, str] | None = None) -> Path:
        p = self.workdir / "projects" / name
        p.mkdir(parents=True, exist_ok=True)
        for rel, text in (files or {}).items():
            f = p / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(text)
        return p

    def scrub(self, text: str) -> str:
        return redact(text, [self.key])

    def log(self, step: str, text: str) -> None:
        with (self.logs / f"{step}.log").open("a") as f:
            f.write(self.scrub(text) + "\n")

    def run(self, step: str, args: list[str], cwd: Path, timeout: float = P_TIMEOUT) -> tuple[int, str, str]:
        """A non-interactive run: (exit code, stdout, stderr), redacted and logged."""
        try:
            r = subprocess.run([str(self.shh), *args], cwd=cwd, env=self.env, stdin=subprocess.DEVNULL,
                               capture_output=True, text=True, timeout=timeout)
            code, out, err = r.returncode, r.stdout, r.stderr
        except subprocess.TimeoutExpired as e:
            code, out, err = -1, _text(e.stdout), _text(e.stderr) + f"\n[timed out after {timeout:.0f}s]"
        out, err = self.scrub(out), self.scrub(err)
        self.log(step, f"$ shh-code {' '.join(_shown(args))}\n[exit {code}]\n--- stdout\n{out}\n--- stderr\n{err}")
        return code, out, err

    def run_json(self, step: str, args: list[str], cwd: Path) -> tuple[int, dict[str, Any], str]:
        code, out, err = self.run(step, [*args, "--output-format", "json"], cwd)
        try:
            data = json.loads(out)
        except ValueError:
            data = {}
        return code, data, err


def _secret_name(name: str) -> bool:
    """*_API_KEY, *_TOKEN and *_SECRET* variables: never handed to a child (the key goes in by name, KEY_ENV)."""
    upper = name.upper()
    return upper.endswith(("_API_KEY", "_TOKEN")) or "_SECRET" in upper or upper.startswith("SECRET")


def _text(b: bytes | str | None) -> str:
    if b is None:
        return ""
    return b.decode(errors="replace") if isinstance(b, bytes) else b


def _shown(args: list[str]) -> list[str]:
    return [a if len(a) <= 80 else a[:77] + "..." for a in args]


def json_usage(data: dict[str, Any]) -> Usage | None:
    u = data.get("usage") or {}
    if not u:
        return None
    return Usage(inp=int(u.get("input_tokens") or 0), out=int(u.get("output_tokens") or 0),
                 cached=int(u.get("cached_tokens") or 0), cost=u.get("estimated_cost_usd"), source="json")


AGENT_CALL = "Agent ["  # how a started sub-agent shows on stderr: "Agent [explore#1 · glm-5-3] ..."


def p_result(data: dict[str, Any], code: int, err: str, ok: bool, note: str) -> Result:
    """A -p step's Result. None of these steps is meant to start a sub-agent: one on stderr fails the step."""
    usage = json_usage(data)
    stop = code == 5 or any(r in err for r in REFUSALS)
    if "Traceback" in err:
        ok, note = False, "traceback on stderr; " + note
    if AGENT_CALL in err:
        ok, note = False, "an unexpected Agent call on stderr; " + note
    if code not in (0,):
        ok = False
        note = f"exit {code} ({data.get('status', '?')}); " + note
    return Result(ok=ok, note=note, usage=usage, model=data.get("model") or DEFAULT_MODEL, stop=stop)


_COUNT = r"([\d.]+[KM]?)"
USAGE_LINE = re.compile(r"billed in " + _COUNT + r"(?: \(" + _COUNT + r" cached\))? · out " + _COUNT
                        + r"(?:[^$\n]*?\$(\d+(?:\.\d+)?))?")


def parse_count(s: str) -> int:
    mult = {"K": 1_000, "M": 1_000_000}.get(s[-1:], 1)
    return round(float(s.rstrip("KM")) * mult)


def parse_usage_line(text: str) -> Usage | None:
    """The last 'billed in X (Y cached) · out Z · $C' in a screen, as a rounded Usage."""
    found = USAGE_LINE.findall(re.sub(r"[ \t]+", " ", text))
    if not found:
        return None
    inp, cached, out, cost = found[-1]
    return Usage(inp=parse_count(inp), out=parse_count(out), cached=parse_count(cached) if cached else 0,
                 cost=float(cost) if cost else None, source="usage")


# ------------------------------------------------------------------------------------------- the REPL

CPR = b"\x1b[6n"
QUESTIONS = ("Send this search?", "Fetch this page?", "Fetch it from this machine?", "Allow ")


class Repl:
    """shh-code's REPL under a pseudo-terminal (pexpect), its screen kept by pyte. Cursor position requests
    are answered as a terminal would. Every question the harness knows is answered from `answers`."""

    def __init__(self, ctx: Ctx, step: str, args: list[str], cwd: Path, cols: int = 200, rows: int = 300) -> None:
        import pexpect
        import pyte

        self.ctx, self.step = ctx, step
        self.pexpect = pexpect
        self.screen = pyte.Screen(cols, rows)
        self.stream = pyte.ByteStream(self.screen)
        self.raw = b""
        self.held = b""
        self.refused = False
        self.stuck = False  # a typed line's turn did not finish in time: it may still be running
        self.p = pexpect.spawn(str(ctx.shh), [*args], cwd=str(cwd), env=ctx.env, dimensions=(rows, cols))
        self.p.delaybeforesend = None
        ctx.log(step, f"$ shh-code {' '.join(_shown(args))}  (REPL)")

    def text(self) -> str:
        return "\n".join(r.rstrip() for r in self.screen.display)

    def flat(self) -> str:
        return re.sub(r" +", " ", "".join(self.screen.display))

    def transcript(self) -> str:
        """Everything the REPL wrote, without escape sequences (for checks of text that scrolled away)."""
        s = self.raw.decode(errors="replace")
        return re.sub(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b[()][A-Z0-9]|\x1b[=>]|\r", "", s)

    def has(self, needle: str) -> bool:
        return needle in self.transcript() or re.sub(r" +", " ", needle) in self.flat()

    def rows(self) -> list[str]:
        return [r.rstrip() for r in self.screen.display if r.strip()]

    def _feed(self, timeout: float = 0.05) -> bool:
        try:
            data = self.p.read_nonblocking(65536, timeout=timeout)
        except self.pexpect.TIMEOUT:
            return True
        except self.pexpect.EOF:
            return False
        self.raw += data
        data, self.held = self.held + data, b""
        while CPR in data:
            before, data = data.split(CPR, 1)
            self.stream.feed(before)
            self.p.send(f"\x1b[{self.screen.cursor.y + 1};{self.screen.cursor.x + 1}R")
        for k in range(len(CPR) - 1, 0, -1):
            if data.endswith(CPR[:k]):
                data, self.held = data[:-k], data[-k:]
                break
        self.stream.feed(data)
        if any(r in self.transcript()[-4000:] for r in REFUSALS):
            self.refused = True
        return True

    def at_prompt(self) -> bool:
        rows = self.rows()
        return bool(rows) and rows[-1] == "›"

    def _question(self) -> str | None:
        rows = self.rows()
        if not rows or not rows[-1].endswith(":"):
            return None
        tail = " ".join(rows[-4:])
        return next((q for q in QUESTIONS if q in tail), None)

    def wait_prompt(self, timeout: float, answers: dict[str, int] | None = None) -> bool:
        """Until the prompt is back and stays for a second. A known question is answered y while its entry in
        `answers` has yes-answers left, n otherwise. False on timeout or exit."""
        left = dict(answers or {})
        end = time.time() + timeout
        stable_since: float | None = None
        while time.time() < end:
            if not self._feed():
                return False
            q = self._question()
            if q is not None:
                yes = left.get(q, 0) > 0
                if yes:
                    left[q] -= 1
                self.p.send("y\r" if yes else "n\r")
                self.ctx.log(self.step, f"[harness answered {'y' if yes else 'n'} to {q!r}]")
                stable_since = None
                time.sleep(0.3)
                continue
            if self.at_prompt():
                stable_since = stable_since or time.time()
                if time.time() - stable_since >= 1.0:
                    return True
            else:
                stable_since = None
        return False

    def start(self) -> bool:
        end = time.time() + START_TIMEOUT
        while time.time() < end:
            if not self._feed():
                return False
            if "/help commands" in self.transcript() and self.at_prompt():
                return True
        return False

    def say(self, line: str, timeout: float = TURN_TIMEOUT, answers: dict[str, int] | None = None) -> bool:
        """Type a line and Enter, then wait for the prompt to come back. False (and `stuck` from then on) when it
        did not come back in time or the REPL ended."""
        before = len(self.raw)
        self.p.send(line + "\r")
        end = time.time() + 3.0
        while time.time() < end and (len(self.raw) == before or self.at_prompt()):
            if not self._feed():
                self.stuck = True
                return False
        if not self.wait_prompt(timeout, answers):
            self.stuck = True
            return False
        return True

    def usage(self) -> Usage | None:
        """The session's usage from /usage; None once a turn got stuck (the REPL may still be busy with it, and
        the line on screen would be a stale one), so the step counts at its bound."""
        if self.stuck or not self.say("/usage", 30):
            return None
        return parse_usage_line(self.text())

    def close(self) -> None:
        try:
            if self.p.isalive():
                self.p.send("/exit\r")
                end = time.time() + 15
                while time.time() < end and self._feed():
                    pass
        finally:
            self.p.close(force=True)
            self.ctx.log(self.step, "--- screen\n" + self.transcript())


def repl_result(r: Repl, ok: bool, note: str, usage: Usage | None, model: str = DEFAULT_MODEL) -> Result:
    """The step's Result; usage None (unreadable) is counted at the step's bound by main()."""
    if "Traceback" in r.transcript():
        ok, note = False, "traceback in the REPL; " + note
    if r.stuck:
        ok, note, usage = False, "a typed line did not finish in time; " + note, None
    return Result(ok=ok, note=note, usage=usage, model=model, stop=r.refused)


# ------------------------------------------------------------------------------------------- the steps

@dataclasses.dataclass
class Step:
    name: str
    what: str
    estimate: int  # tokens in + out, as expected
    run: Callable[[Ctx], Result]
    critical: bool = False  # a failure stops the run
    # the most model requests of each conversation the step can have (from the --max-turns it passes and the
    # turns it types); a sub-agent is a conversation of its own (one per main request in code mode)
    conversations: tuple[int, ...] = ()
    readers: int = 0  # web reader requests (one per WebSearch or WebFetch result), READER_BOUND each
    allowance: int = 0  # tokens billed but not reported (the websearch enclave's checks), added to the count

    @property
    def bound(self) -> int:
        """The most tokens the step can use (conversation_bound, the readers and the allowance), or its estimate
        if that is larger."""
        return max(self.estimate, sum(conversation_bound(n) for n in self.conversations)
                   + self.readers * READER_BOUND + self.allowance)


def s_account(ctx: Ctx) -> Result:
    cwd = ctx.project("account")
    code, data, err = ctx.run_json("account", ["-p", "Reply with the single word OK.", "--max-turns", "1",
                                               "--no-web", "--no-memory", *common()], cwd)
    ok = (re.search(r"\bok\b", str(data.get("result", "")), re.IGNORECASE) is not None
          and data.get("verification", {}).get("attestation_ok") is not False)
    return p_result(data, code, err, ok, "startup attestation and one turn; account works" if ok else
                    "no OK in the answer")


def s_code(ctx: Ctx) -> Result:
    cwd = ctx.project("code", {"hello.py": 'def greet():\n    return "Hello, world"\n'})
    code, data, err = ctx.run_json("code", ["-p", "Read hello.py, then use the Edit tool to change Hello to Howdy "
                                            "in it. Reply with DONE and nothing else.", "--yes", "--max-turns", "3",
                                            "--no-web", "--no-memory", *common()], cwd)
    edited = "Howdy" in (cwd / "hello.py").read_text()
    return p_result(data, code, err, edited, f"file edited={edited}; tool lines Read/Edit on stderr="
                    f"{'Read' in err}/{'Edit' in err}")


def s_sandbox(ctx: Ctx) -> Result:
    cwd = ctx.project("sandbox", {"a.txt": "a\n", "b.txt": "b\n"})
    code, data, err = ctx.run_json("sandbox", ["-p", "Run the shell command `ls -1` with the Bash tool, then reply "
                                               "with the number of entries it printed and nothing else.",
                                               "--allow-bash", "--max-turns", "2", "--no-web", "--no-memory",
                                               *common()], cwd)
    boxed = "sandboxed · no network" in err
    commands = bash_commands(err)
    only_ls = commands == ["ls -1"]
    ok = boxed and only_ls and "2" in str(data.get("result", ""))
    return p_result(data, code, err, ok, "Bash ls ran sandboxed, no network, and nothing else ran" if ok else
                    f"sandboxed line={boxed}, commands={commands!r}, answer={str(data.get('result', ''))[:40]!r}")


BASH_HARMLESS = {"timeout", "description"}  # Bash arguments that do not change where or how the command runs
BASH_DEFAULTS = {"sandbox": True, "network": False}  # allowed only at these values (they are the defaults)
_SHOWN_ARG = re.compile(r"""(\w+)=('(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*"|[^,'"]*)(?:, |$)""")


def shown_args(shown: str) -> dict[str, Any] | None:
    """The arguments of a call as the app shows them ("command='ls -1', timeout=30"; strings as Python reprs,
    everything else as JSON), or None when they do not parse (a cut-short value, another shape)."""
    import ast

    args: dict[str, Any] = {}
    pos = 0
    while pos < len(shown):
        a = _SHOWN_ARG.match(shown, pos)
        if a is None or a.end() == pos:
            return None
        raw = a.group(2)
        try:
            args[a.group(1)] = ast.literal_eval(raw) if raw[:1] in "'\"" else json.loads(raw)
        except (ValueError, SyntaxError):
            return None
        pos = a.end()
    return args


def bash_commands(err: str) -> list[str]:
    """The commands of the Bash calls shown on stderr, as the app shows a call (toolcalls.summarize_call:
    "Bash(command='ls -1', timeout=30)"). A call counts as its command only when every other argument is
    harmless (timeout, description) or the default (sandbox=true, network=false); a call that asks for the network
    or a run outside the sandbox, one with an unknown argument, a cut-short value or any other shape counts as
    "?", so it can never pass for the expected one."""
    out = []
    for m in re.finditer(r"Bash\((.*)\)\s*$", err, re.MULTILINE):
        args = shown_args(m.group(1))
        good = (args is not None and isinstance(args.get("command"), str)
                and all(k == "command" or k in BASH_HARMLESS or (k in BASH_DEFAULTS and v is BASH_DEFAULTS[k])
                        for k, v in args.items()))
        out.append(args["command"] if good and args is not None else "?")
    return out


def s_chat(ctx: Ctx) -> Result:
    cwd = ctx.project("chat")
    # two requests: the model may spend the first on a Calc call and give the answer in the second
    code, data, err = ctx.run_json("chat", ["chat", "-p", "What is 17 + 25? Reply with the number only.",
                                            "--max-turns", "2", "--no-web", "--no-memory", *common()], cwd)
    ok = "42" in str(data.get("result", ""))
    return p_result(data, code, err, ok, "chat mode answered 42" if ok else "no 42 in the answer")


def s_subagent(ctx: Ctx) -> Result:
    cwd = ctx.project("subagent")
    extra = ctx.project("subagent-extra", {"notes.txt": "The secret word is AUBERGINE.\n"})
    r = Repl(ctx, "subagent", ["--no-web", "--no-memory", "--max-turns", "2", *common(2)], cwd)
    notes, usage, ok = [], None, False
    try:
        if not r.start():
            return repl_result(r, False, "the REPL did not start", None)
        r.say(f"/add-dir {extra}", 30)
        added = r.has(f"Added {extra.resolve()}")
        mark = len(r.transcript())
        r.say("/add-dir", 30)
        # only what the bare /add-dir printed: the path itself was echoed by the first one and its "Added" line
        listed = str(extra.resolve()) in r.transcript()[mark:].split("/add-dir", 1)[-1]
        notes.append(f"/add-dir added={added} listed={listed}")
        r.say(f"Use the Agent tool exactly once, with subagent_type explore, to read the file "
              f"{extra.resolve()}/notes.txt and report the secret word in it. Then reply with that word only.")
        ran = r.has("Agent [explore#1")
        word = "AUBERGINE" in r.transcript().split("Use the Agent tool", 1)[-1].replace("AUBERGINE.\n", "")
        usage = r.usage()
        split = r.has("sub-agents $")
        notes.append(f"explore sub-agent ran={ran}, word={word}, /usage shows 'sub-agents $'={split}")
        ok = added and listed and ran and word and split
    finally:
        r.close()
    return repl_result(r, ok, "; ".join(notes), usage)


def s_web(ctx: Ctx) -> Result:
    cwd = ctx.project("web")
    r = Repl(ctx, "web", ["chat", "--web-fetch", "local", "--no-memory", "--max-turns", "2", *common()], cwd)
    notes, usage, ok = [], None, False
    try:
        if not r.start():
            return repl_result(r, False, "the REPL did not start", None)
        r.say("Use WebSearch once to find out what the domain example.com is reserved for, then answer in one "
              "short sentence.", answers={"Send this search?": 1})
        r.say("/web", 30)
        attested = r.has("websearch enclave ") and not r.has("not attested yet")
        r.say("Use WebFetch once on https://example.com and tell me the page's main heading, nothing else.",
              answers={"Fetch this page?": 1, "Fetch it from this machine?": 1})
        fetched = "Example Domain" in r.transcript().split("Use WebFetch once", 1)[-1]
        usage = r.usage()
        split = r.has("web $")
        notes.append(f"websearch enclave attested={attested}, local fetch of example.com={fetched}, "
                     f"/usage shows 'web $'={split}")
        ok = attested and fetched and split
    finally:
        r.close()
    return repl_result(r, ok, "; ".join(notes), usage)


def s_compact(ctx: Ctx) -> Result:
    cwd = ctx.project("compact")
    r = Repl(ctx, "compact", ["chat", "--no-web", "--no-memory", "--max-turns", "1", *common()], cwd)
    notes, usage, ok = [], None, False
    try:
        if not r.start():
            return repl_result(r, False, "the REPL did not start", None)
        r.say("Name one primary colour, in one word.")
        r.say("Name another one, in one word.")
        r.say("/rename dogfood-compact", 30)
        renamed = r.has("Renamed session")
        r.say("/compact", 120)
        compacted = r.has("Compacted")
        r.say("/audit", 30)
        audited = r.has("strict on")
        usage = r.usage()
        notes.append(f"renamed={renamed}, compacted={compacted}, /audit shows records={audited}")
        ok = renamed and compacted and audited
    finally:
        r.close()
    if ok:
        code, out, err = ctx.run("compact", ["sessions", "list", "--chat"], cwd, 60)
        listed = code == 0 and "dogfood-compact" in out + err
        notes.append(f"sessions list --chat shows the title={listed}")
        ok = listed
    return repl_result(r, ok, "; ".join(notes), usage)


def s_model(ctx: Ctx) -> Result:
    cwd = ctx.project("model")
    r = Repl(ctx, "model", ["chat", "--no-web", "--no-memory", "--max-turns", "1", *common()], cwd)
    ok, note = False, ""
    try:
        if not r.start():
            return repl_result(r, False, "the REPL did not start", None)
        start = len(r.transcript())
        r.say(f"{MODEL_TO} --session-only", START_TIMEOUT)
        mark = len(r.transcript())
        switched = switched_to(r.transcript()[start:mark], MODEL_TO, "deepseek-v4-1-flash")
        r.say(f"{MODEL_BACK} --session-only", 60)
        back = r.transcript()[mark:]
        reused = switched_to(back, MODEL_BACK, DEFAULT_MODEL) and "attested" in back and "ago" in back
        note = f"attested and switched to deepseek={switched}; switch back reused the pool ('attested … ago')={reused}"
        ok = switched and reused
    finally:
        r.close()
    return repl_result(r, ok, note, Usage(source="json"))


# the app's banner for --sealed (sealed.BANNER), word for word: any other "sealed" on stderr does not count
SEALED_BANNER = ("sealed: no web tools, Bash without network or unsandboxed runs, no memory, nothing written to "
                 "disk; only inference and attestation lookups leave this machine")


MODEL_TO, MODEL_BACK = "/model deepseek-v4-1-flash", f"/model {DEFAULT_MODEL}"
SWITCH_FAILED = ("✗", "ATTESTATION FAILED", "staying on", "error:", "not allowed", "Cancelled")


def switched_to(out: str, command: str, model: str) -> bool:
    """`out` (the transcript from typing `command` on) shows the switch to `model` succeeding: the app's own
    "Switched to <model>." after the echo of the command, and no failure marker there."""
    after = out.split(command, 1)[1] if command in out else ""
    return f"Switched to {model}." in after and not any(m in after for m in SWITCH_FAILED)


def s_sessions(ctx: Ctx) -> Result:
    cwd = ctx.project("sessions")
    args = ["--max-turns", "1", "--no-web", "--no-memory", *common()]
    code1, d1, err1 = ctx.run_json("sessions", ["chat", "-p", "Remember the word KIWI for this conversation. "
                                                "Reply with OK only.", *args], cwd)
    code2, d2, err2 = ctx.run_json("sessions", ["chat", "-c", "-p", "Which word did I ask you to remember? "
                                                "Reply with that word only.", *args], cwd)
    resumed = "kiwi" in str(d2.get("result", "")).lower()
    code3, out3, _ = ctx.run("sessions", ["sessions", "list", "--chat"], cwd, 60)
    ids = re.findall(r"\b([0-9a-f]{16})\b", out3)
    shown = False
    if ids:
        code4, out4, _ = ctx.run("sessions", ["sessions", "show", "--chat", ids[0]], cwd, 60)
        shown = code4 == 0 and "KIWI" in out4
    u1, u2 = json_usage(d1), json_usage(d2)
    usage = None  # either run's usage unreadable: main() counts the step at its bound
    if u1 is not None and u2 is not None:
        usage = Usage(u1.inp + u2.inp, u1.out + u2.out, u1.cached + u2.cached,
                      (u1.cost or 0) + (u2.cost or 0) if u1.cost is not None or u2.cost is not None else None)
    ok = code1 == 0 and code2 == 0 and resumed and code3 == 0 and shown
    stop = 5 in (code1, code2) or any(x in err1 + err2 for x in REFUSALS)
    return Result(ok, f"saved, -c resumed and recalled KIWI={resumed}, sessions list/show={bool(ids)}/{shown}",
                  usage, d2.get("model") or DEFAULT_MODEL, stop)


def s_memory(ctx: Ctx) -> Result:
    cwd = ctx.project("memory")
    r = Repl(ctx, "memory", ["chat", "--no-web", "--max-turns", "1", *common()], cwd)
    try:
        if not r.start():
            return repl_result(r, False, "the REPL did not start", None)
        r.say("# My favourite fruit is the mango.", 30)
        saved = r.has("Saved memory")
    finally:
        r.close()
    code_l, out_l, _ = ctx.run("memory", ["memory", "list"], cwd, 60)
    listed = code_l == 0 and "favourite fruit" in out_l
    code, data, err = ctx.run_json("memory", ["chat", "-p", "According to my saved memories, what is my favourite "
                                              "fruit? Use MemoryRead if you need to. Reply with one word.",
                                              "--max-turns", "2", "--no-web", *common()], cwd)
    recalled = "mango" in str(data.get("result", "")).lower()
    return p_result(data, code, err, saved and listed and recalled,
                    f"# note saved={saved}, memory list={listed}, recalled in a new run={recalled}")


def _tree(d: Path) -> dict[str, tuple[int, float]]:
    out = {}
    for p in d.rglob("*"):
        try:
            st = p.lstat()
        except OSError:
            continue
        out[str(p.relative_to(d))] = (st.st_size, st.st_mtime)
    return out


def s_sealed(ctx: Ctx) -> Result:
    cwd = ctx.project("sealed")
    watched = [ctx.home, ctx.user_home, *(ctx.workdir / x for x in ("xdg-config", "xdg-data", "xdg-cache"))]
    before = [_tree(d) for d in watched]
    code, data, err = ctx.run_json("sealed", ["-p", "List the names of the tools you can call, comma-separated, "
                                              "nothing else.", "--sealed", "--max-turns", "1", *common()], cwd)
    answer = str(data.get("result", ""))
    no_web = "WebSearch" not in answer and "WebFetch" not in answer and bool(answer)
    untouched = [_tree(d) for d in watched] == before
    banner = SEALED_BANNER in err
    ok = no_web and untouched and banner
    return p_result(data, code, err, ok, f"no web tools offered={no_web}, SHH_HOME, HOME and XDG dirs "
                    f"untouched={untouched}, banner says sealed={banner}")


def s_instructions(ctx: Ctx) -> Result:
    cwd = ctx.project("instructions", {
        "SHH.md": "Always start every answer with the word PINEAPPLE.\n",
        "sub/SHH.md": "When you answer about a file in this directory, end your answer with the word BANANA.\n",
        "sub/data.txt": "forty-two\n",
    })
    code, data, err = ctx.run_json("instructions", ["-p", "Read sub/data.txt and tell me what it says, in a few "
                                                    "words.", "--max-turns", "2", "--no-web", "--no-memory", *common()],
                                   cwd)
    answer = str(data.get("result", "")).strip().lstrip("*#_ ")
    first = answer.startswith("PINEAPPLE")
    lazy = "loaded instructions: sub/SHH.md" in err
    banana = "BANANA" in answer
    return p_result(data, code, err, first and lazy,
                    f"answer starts with PINEAPPLE={first}, lazy sub/SHH.md loaded={lazy}, BANANA followed={banana}")


def s_prices(ctx: Ctx) -> Result:
    cwd = ctx.project("prices")
    code, out, err = ctx.run("prices", ["prices", "--check"], cwd, 60)
    if code == 0 and "matches" in out:
        return Result(True, "Tinfoil's list matches the pinned table", Usage(source="json"), "-")
    if code == 1 and "difference" in out:
        diffs = [ln.strip() for ln in out.splitlines() if ln.startswith("  ") and ":" in ln][-3:]
        return Result(True, "the check works; differences: " + "; ".join(diffs), Usage(source="json"), "-")
    return Result(False, f"exit {code}: {(err or out).strip()[:160]}", Usage(source="json"), "-")


# conversations: the most requests of each conversation, from the --max-turns each step passes (a round of tool
# calls is one request; the final answer comes in the last allowed one) and the turns it types
STEPS: list[Step] = [
    # code mode: each main request may start one sub-agent of SUB_TURNS requests (the 1s after the main conversation)
    Step("account", "startup attestation and one tiny -p turn (account check)", 6_000, s_account, critical=True,
         conversations=(1, 1)),
    Step("code", "code mode: Read and Edit in a temp project (--yes)", 19_000, s_code, conversations=(3, 1, 1, 1)),
    Step("sandbox", "one Bash ls under the OS sandbox (--allow-bash)", 11_000, s_sandbox,
         conversations=(2, 1, 1)),
    Step("chat", "chat mode, one -p turn (a Calc call may take its first request)", 5_000, s_chat,
         conversations=(2,)),
    Step("subagent", "REPL: /add-dir, an explore sub-agent reading there, /usage shows sub-agents $", 20_000,
         s_subagent, conversations=(2, 2, 2)),  # the main turn of two; a sub-agent of two per main request
    Step("web", "chat REPL: one Tinfoil WebSearch, one local WebFetch of example.com, /usage shows web $", 19_000,
         s_web, conversations=(4,), readers=2, allowance=WEB_CHECK),  # two turns of two; a reader per result
    Step("compact", "chat REPL: two turns, /rename, /compact, /audit; sessions list", 6_000, s_compact,
         conversations=(3,)),  # two turns of one, and the summary request
    Step("model", "REPL: /model to deepseek (attests) and back (pool reuse); no tokens", 0, s_model),
    Step("sessions", "chat -p save, -c resume and recall, sessions list and show", 4_000, s_sessions,
         conversations=(2,)),  # the -c run carries the first one's history
    Step("memory", "chat REPL # note, memory list, recall in a new -p run", 5_000, s_memory, conversations=(2,)),
    Step("sealed", "--sealed coding turn: no web tools, SHH_HOME, HOME and XDG untouched", 5_000, s_sealed,
         conversations=(1, 1)),
    Step("instructions", "SHH.md (PINEAPPLE) and a lazily loaded sub/SHH.md", 12_000, s_instructions,
         conversations=(2, 1, 1)),
    Step("prices", "prices --check (no tokens)", 0, s_prices),
]


# ------------------------------------------------------------------------------------------- main

def read_key(key_file: Path) -> str:
    """The key for the children: this process's TINFOIL_API_KEY, else the key file (which must be 0600)."""
    env = os.environ.get(KEY_ENV, "").strip()
    if env:
        return env
    st = key_file.stat()
    if st.st_mode & 0o077:
        raise SystemExit(f"{key_file} is readable by others (mode {stat.S_IMODE(st.st_mode):o}); chmod 600 it")
    key = key_file.read_text().strip()
    if not key or "\n" in key:
        raise SystemExit(f"{key_file} does not hold one key on one line")
    return key


def select(only: str | None) -> list[Step]:
    if not only:
        return list(STEPS)
    names = [n.strip() for n in only.split(",") if n.strip()]
    known = {s.name for s in STEPS}
    bad = [n for n in names if n not in known]
    if bad:
        raise SystemExit(f"unknown step(s): {', '.join(bad)}; --list shows them")
    return [s for s in STEPS if s.name in names]


def plan(steps: list[Step], cap: int | None) -> list[tuple[Step, int, bool]]:
    """(step, cumulative bound, fits under the cap) for each step, in order. The first step that does not fit
    stops the run, so none after it does either. No cap: everything fits."""
    budget, out, stopped = Budget(cap if cap is not None else sum(s.bound for s in steps)), [], False
    for s in steps:
        fits = not stopped and budget.allows(s.bound)
        if fits:
            budget.add(s.bound)
        stopped = not fits
        out.append((s, budget.spent if fits else budget.spent + s.bound, fits))
    return out


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="live_dogfood.py", description=__doc__.split("\n\n")[0])
    p.add_argument("--cap", type=int, default=None,
                   help="token cap for this run (in + out), gated on each step's worst-case bound; required for "
                        "a live run. Not hard: a reply that starts several sub-agents or web calls can take one "
                        "step past its bound before the run stops")
    p.add_argument("--ledger", type=Path, default=None, help="markdown ledger to append to; required for a live run")
    p.add_argument("--start-total", type=int, default=None,
                   help="running total before this run (default: the ledger's last running total)")
    p.add_argument("--only", help="comma-separated step names")
    p.add_argument("--list", action="store_true", help="list the steps and exit")
    p.add_argument("--dry-run", action="store_true", help="print the plan and estimates; no network")
    p.add_argument("--shh", type=Path, default=DEFAULT_SHH, help="the shh-code command (the editable checkout's)")
    p.add_argument("--key-file", type=Path, default=DEFAULT_KEY_FILE,
                   help=f"used when {KEY_ENV} is not set in the environment")
    p.add_argument("--workdir", type=Path, default=None, help="parent of the temporary work directory")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.list:
        for s in STEPS:
            print(f"{s.name:<13} ~{s.estimate:>6,} tokens (bound {s.bound:>7,})  {s.what}")
        return 0
    steps = select(args.only)
    if args.cap is not None and args.cap < 0:
        raise SystemExit("--cap cannot be negative")
    if args.dry_run:
        cap = "no cap given" if args.cap is None else f"cap {args.cap:,} tokens"
        print(f"plan ({cap}; nothing is run, no network):")
        print(f"  {'step':<13} {'estimate':>9}  {'bound':>8}  {'cum. bound':>10}")
        for s, cum, fits in plan(steps, args.cap):
            print(f"  {s.name:<13} {'~' + format(s.estimate, ','):>9}  {s.bound:>8,}  {cum:>10,}  "
                  f"{'run' if fits else 'SKIP (cap)'}  {s.what}")
        print(f"  total estimate ~{sum(s.estimate for s in steps):,} tokens; a cap of at least "
              f"{sum(s.bound for s in steps):,} runs every step")
        return 0
    if args.cap is None or args.ledger is None:
        raise SystemExit("a live run needs --cap and --ledger (--dry-run shows the cap every step needs)")

    if not args.shh.exists():
        raise SystemExit(f"{args.shh} not found")
    for mod in ("pexpect", "pyte"):
        try:
            __import__(mod)
        except ImportError:
            raise SystemExit(f"{mod} is needed for the REPL steps (pip install -e '.[test]')") from None
    key = read_key(args.key_file)
    workdir = Path(tempfile.mkdtemp(prefix="shh-live-dogfood-", dir=args.workdir))
    ctx = Ctx(args.shh, workdir, key)
    ledger = Ledger(args.ledger)
    running = args.start_total if args.start_total is not None else ledger.last_running_total()
    budget = Budget(args.cap)
    summary: list[tuple[str, str, str, str]] = []
    failed = skipped = 0
    stop_reason = ""
    for s in steps:
        when = _dt.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M")
        if not stop_reason and not budget.allows(s.bound):
            stop_reason = f"cap: spent {budget.spent:,} + bound {s.bound:,} > {budget.cap:,}; run stopped"
        if stop_reason:
            ledger.append(when=when, what=f"live dogfood: {s.name}", model="-", usage=None, running=running,
                          note=f"SKIPPED ({stop_reason})")
            summary.append((s.name, "SKIP", "-", stop_reason))
            skipped += 1
            continue
        print(f"[{s.name}] {s.what} (estimate ~{s.estimate:,}, bound {s.bound:,})", flush=True)
        t0 = time.time()
        try:
            res = s.run(ctx)
        except Exception as e:  # noqa: BLE001 - a broken step is a failed step, the run goes on
            res = Result(False, ctx.scrub(f"harness error: {type(e).__name__}: {e}")[:200], None)
        usage = res.usage or Usage(inp=s.bound, source="bound")  # unreadable: the worst it can have been
        extra = ""
        if res.usage is not None and s.allowance:  # billed but never reported: counted at the fixed allowance
            usage = dataclasses.replace(usage, inp=usage.inp + s.allowance,
                                        source="usage" if usage.source == "json" else usage.source)
            extra = f"; incl. a fixed {s.allowance:,}-token allowance for the websearch enclave's checks"
        budget.add(usage.total)
        running += usage.total
        cost = "" if usage.cost is None else f"; ${usage.cost:.4f}"
        src = {"usage": "; counts from /usage, rounded",
               "bound": "; usage unreadable, counted at the bound"}.get(usage.source, "")
        note = ctx.scrub(f"{'PASS' if res.ok else 'FAIL'}; cached {usage.cached:,}{cost}{src}{extra}; {res.note}; "
                         f"{time.time() - t0:.0f}s")
        ledger.append(when=when, what=f"live dogfood: {s.name}", model=ctx.scrub(res.model), usage=usage,
                      running=running, note=note)
        summary.append((s.name, "PASS" if res.ok else "FAIL", f"{usage.total:,}", ctx.scrub(res.note)))
        print(f"  -> {'PASS' if res.ok else 'FAIL'} · {usage.total:,} tokens · {ctx.scrub(res.note)}", flush=True)
        if not res.ok:
            failed += 1
        if res.stop:
            stop_reason = "Tinfoil refused (credit, key or rate limit); run stopped"
        elif s.critical and not res.ok:
            stop_reason = f"{s.name} failed; run stopped"
        elif usage.total > s.bound:
            stop_reason = f"{s.name} used {usage.total:,} tokens, over its bound {s.bound:,}; run stopped"
        elif budget.spent > budget.cap:
            stop_reason = f"spent {budget.spent:,}, over the cap {budget.cap:,}; run stopped"

    print("\n| step | result | tokens | note |\n|---|---|---|---|")
    for row in summary:
        print("| " + " | ".join(c.replace("|", "\\|") for c in row) + " |")
    print(f"\nspent {budget.spent:,} of the cap {budget.cap:,}; running total {running:,}")
    print(f"ledger: {args.ledger}\nwork directory (logs, temp SHH_HOME): {workdir}")
    return 1 if failed or skipped else 0


if __name__ == "__main__":
    sys.exit(main())

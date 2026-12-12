"""Permission prompts for tools that change things (Write, Edit, MultiEdit, Bash, and the memory writes
MemoryWrite, MemoryUpdate and MemoryDelete).

Read, Glob, Grep and the read-only or pure helpers (LS, Git, Calc, ...) run without asking. For the gated tools
the user answers y (this call), n (no: refuse this call, and the agent finds another way), s (no, and stop
everything) or a (always allow this tool for the rest of the session; for MemoryWrite that does not cover
MemoryUpdate or MemoryDelete). Without a terminal to ask on, gated tools are denied unless the session was started
with --yes, which covers file writes and edits and the memory writes but never Bash or a web request, or with
--allow-bash, which covers Bash.

"n" (USER_DENIED) refuses that one call: the model gets a result telling it not to try the same access again by
any route and to carry on another way or explain what it needed; the turn and any other sub-agents go on
(agent.Agent._denied, which also refuses a repeat of a refused call unasked and stops an agent after
agent.DENIAL_CAP refusals in one turn). "s" (USER_STOPPED), Esc, an empty answer and Ctrl-D stop the turn as a
denial always did: the denied call and every call after it get a result saying so, every sub-agent of the batch
stops, and the turn ends without another model round. A denial without a terminal ends the turn the same way and
the CLI exits with agent.PERMISSION_EXIT.

Answers always come from the keyboard (input_fn). In voice mode speech is stopped before each question
(before_ask) and push-to-talk only works at the REPL's own prompt, so a question can never be answered by
voice.

Ctrl-C at the prompt is not an answer: KeyboardInterrupt propagates and cancels the whole turn,
sub-agents included, for the main agent and sub-agents alike (subagent.LabelledPermissions asks on
the main thread, where the interrupt arrives). An EOF (Ctrl-D), an empty answer and Esc at an approval question
answer "no, and stop" (escwatch.EscWatcher.ask reads the answer key by key for that, so keys typed before the
question appeared never answer it; without the Esc watcher input_fn reads it as before).

WebSearch and WebFetch ask through ask() instead of check(): one question per outgoing query or URL, with
"always" scoped to a (tool, backend) pair such as "WebFetch via tinfoil" ("WebFetch from this machine" for the
local route and the local fallback alike), and some questions (a plain http:// page fetched from this machine, a
URL with personal details, a redirect to another host) that "always" cannot answer (see web/webtools.py).
--yes never answers a web question, so a web call without a terminal is denied.
check(once=True) does the same for a tool call: the memory writes after web content, and a change to an
instruction file, to a file read or run outside the sandbox (sandbox.persistence_reason) or inside a .git
directory, whatever --yes, auto mode or an earlier "always" said (agent.py).

Paths outside the session's allowed directories (scope.py) are asked through ask_path(), before the tool's own question:
[y]es once (this call only) / [n]o, another way / [s]top / [a]lways for that directory (the file's directory, or the
directory itself) for the rest of the session, which adds it to the allowed directories. Nothing else answers that
question: not --yes, not --allow-bash, not an earlier "always" for the tool; without a terminal the call is denied.
Always-refused paths are never asked about (agent.py refuses them outright).

Bash runs in the OS sandbox (sandbox.py; agent._bash_decision) and has two questions of its own, both through
ask(): a command that asks for the network ("always" for "Bash with network" this session; --yes and
--allow-bash never answer it; sandbox.network_default skips it, except in auto mode), and a command to run
outside the sandbox (sandbox: false, or any command when the sandbox cannot start here), asked for that very call
with [y]es / [n]o, another way / [s]top only: nothing else answers it, not --yes, not --allow-bash, not any
"always", and without a terminal it is denied. --no-sandbox (or sandbox.enabled false) leaves only the usual Bash
question.

What a question is about (its detail: a Write, Edit or MultiEdit preview, a Bash command, a web query) is written
to the terminal just before the question (_show_detail). A Write, Edit or MultiEdit detail may come as a
preview.StyledDetail: on a colour terminal wide enough for it, its styled preview (built from sanitised text, see
preview.py) is drawn for the terminal's width at that moment; otherwise the plain detail is written, sanitised and
wrapped (preview.plain_rows). Every line of a detail that comes from the model starts after something of ours,
never at column 0: a prefix its builder puts there (two spaces, a Bash command's further lines under its "$", a
Write's lines after ": ", a diff line's own prefix, paths escaped onto one line), and preview.guard_lines indents
any line that still starts like one of our rows; a row that plain_rows wraps starts with its continuation marker.
Plain text cannot show blanks at the end of a line, a tab, or a character drawn in no cell, and a look-alike can
pass for a \\, so a Bash command and the Write, Edit and MultiEdit previews (plain and styled) end with our note
naming the lines whose end could mislead (preview.whitespace_note: an allow-list rule for Bash and shell-like files).

The question line itself holds no model text at all: only our own words and the tool's name, which comes from our
registry ("Allow Write? [y]es / [n]o, another way / [s]top / [a]lways for Write: "). What the call is about in full (the
tool's summary uncut) is written on its own line just above the question (_show_about): escaped onto one line after our
own lead "call: " (preview.ABOUT_LEAD) at column 0, where no detail row starts with that lead, and wrapped with
continuation markers, so a long path is shown whole and never shortened. A Bash question with its `  $ ...` detail has
no such line: the detail shows the whole command already. ask_path names the directory an "always" would allow in its
detail. A question of our own text that a very narrow terminal wraps can only wrap our own words.

The main agent's AskUser questions (askuser.py) go through ask_user(): the same detail-then-question path and Esc
watcher, so keys typed ahead never answer them, but the answer is free text, and Esc, Ctrl-C, Ctrl-D or an empty
answer mean "declined" rather than stopping the turn. --yes, auto mode and "always" never answer them.

Sub-agents share their parent's Permissions (and so its scope), so an "always" answer covers them too. Parallel
sub-agents can ask at the same moment; the lock makes them wait their turn, one question at a time.
"""
from __future__ import annotations

import re
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import escwatch
from .lineinput import prompt_input
from .memory import WRITE_TOOLS as MEMORY_WRITE_TOOLS
from .safetools import SAFE_TOOLS
from .tools import AGENT_TOOL, TOOLS
from .ui import Marked, color_for, ink, sanitize, sanitize_line, unmark
from .web.webtools import WEB_TOOL_NAMES

GATED_TOOLS = frozenset(t.name for t in [*TOOLS.values(), *SAFE_TOOLS.values(), AGENT_TOOL] if t.gated) \
    | MEMORY_WRITE_TOOLS | frozenset(WEB_TOOL_NAMES)


BASH = "Bash"
USER_DENIED = "permission denied by the user"  # "n": this call only; the agent carries on another way
USER_STOPPED = "permission denied by the user, who stopped the turn"  # "s", Esc, Enter alone, Ctrl-D: stop everything
USER_REFUSALS = frozenset({USER_DENIED, USER_STOPPED})
ESC = "\x1b"  # what Permissions._answer returns for Esc
NO_OTHER_WAY = "[n]o, another way"
STOP_ALL = "[s]top"
APPROVED_BY_USER = "allowed by the user"  # the user said yes to this very call
AUTO_APPROVED = "allowed by auto mode"
BASH_NO_TERMINAL = ("permission denied: no terminal to ask the user on and --allow-bash was not given (--yes does not "
                    "cover Bash)")
WEB_NO_TERMINAL = ("permission denied: no terminal to ask the user on. Every outgoing web query and URL needs the "
                   "user's answer at a terminal (or an \"always\" given there earlier this session); --yes does "
                   "not approve web requests")


_TOOL_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}")
_ASKER = re.compile(r"[a-z]{1,32}#[0-9]{1,9}")  # a sub-agent's label (subagent.py: its type and number)


def tool_label(tool: str) -> str:
    """The tool's name for a question line, which holds no model or server text: a gated tool from our own
    registry with a plain identifier for a name, else "this tool" (the summary above the question names it)."""
    return tool if tool in GATED_TOOLS and _TOOL_NAME.fullmatch(tool) else "this tool"


def outside_no_terminal(real: Path, scope) -> str:
    return (f"permission denied: {real} is outside the directories this session may use "
            f"({scope.describe_roots()}) and there is no terminal to ask the user on. --yes does not cover this; "
            "start shh-code with --add-dir for that directory to allow it")


@dataclass
class Decision:
    allowed: bool
    reason: str = ""


@dataclass
class Permissions:
    interactive: bool
    auto_yes: bool = False  # --yes: everything gated except Bash and the web tools
    allow_bash: bool = False  # --allow-bash: Bash
    # auto mode (--auto, /auto): --yes and --allow-bash together, changeable during the session, except that it
    # approves Bash only while the OS sandbox is on (with --no-sandbox every command still asks). It answers
    # exactly the questions those two flags answer, through the same branch below; everything they never
    # answer (a call asked once, Bash outside the sandbox or with network, a path outside the session's
    # directories, web calls, release questions) it never answers either. Sub-agents ask through this object,
    # so they follow its current state.
    auto: bool = False
    input_fn: Callable[[str], str] = prompt_input
    always: set[str] = field(default_factory=set)
    # called right before a question is put to the user: voice mode stops speaking so the question has the
    # user's attention. The answer always comes from input_fn (the keyboard), never from voice.
    before_ask: Callable[[], None] | None = None
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False, compare=False)
    # the session's allowed directories (scope.Scope), shared with sub-agents; Agent sets one up when None
    scope: Any = None
    # the session's Bash sandbox settings (sandbox.BashSandbox), shared with sub-agents; Agent sets one up
    bash_sandbox: Any = None
    # where a styled Write/Edit preview (preview.StyledDetail) is printed before its question; None: sys.stdout,
    # where input() writes the question itself
    out: Any = None

    def auto_covers_bash(self) -> bool:
        """Whether auto mode approves Bash here: only with the OS sandbox on. Under --no-sandbox a command runs
        with the user's full permissions, so it is always asked."""
        box = self.bash_sandbox
        return box is not None and bool(getattr(box, "enabled", False))

    def check(self, tool: str, summary: str, detail: str = "", *, once: bool = False, why: str = "",
              asker: str = "") -> Decision:
        """Allow or deny one call. Raises KeyboardInterrupt if the user presses Ctrl-C at the prompt: that
        cancels the turn rather than denying the call. once=True: the user must answer this very call at a
        terminal; --yes and an earlier "always" do not count, "always" is not offered, and `why` says why in
        the denial without a terminal (memory writes after web content, see agent.py). `asker`: the sub-agent
        that asks (its label, "general#1"), named in the question."""
        if tool not in GATED_TOOLS:
            return Decision(True)
        with self.lock:
            return self._check(tool, summary, detail, once, why, asker)

    def _check(self, tool: str, summary: str, detail: str, once: bool = False, why: str = "",
               asker: str = "") -> Decision:
        if once:
            if not self.interactive:
                return Decision(False, f"permission denied: {why or 'this call'} needs the user's answer at a "
                                       "terminal each time (--yes and always do not cover it)")
        elif tool == BASH and self.allow_bash:
            return Decision(True, "allowed by --allow-bash")
        elif tool == BASH and self.auto and self.auto_covers_bash():
            return Decision(True, AUTO_APPROVED)
        elif self.auto_yes and tool != BASH:
            return Decision(True, "allowed by --yes")
        elif self.auto and tool != BASH:
            return Decision(True, AUTO_APPROVED)
        elif tool in self.always:
            return Decision(True, "always allowed this session")
        if not self.interactive:
            if tool == BASH:
                return Decision(False, BASH_NO_TERMINAL)
            return Decision(False, "permission denied: no terminal to ask the user on and --yes was not given")
        # summary and detail come from the model: both are written above the question, made safe to print
        if self.before_ask is not None:
            try:
                self.before_ask()
            except Exception:  # noqa: BLE001 - a speech problem must never decide a permission
                pass
        name = tool_label(tool)
        choices = (f"[y]es / {NO_OTHER_WAY} / {STOP_ALL}" if once
                   else f"[y]es / {NO_OTHER_WAY} / {STOP_ALL} / [a]lways for {name}")
        who = f"[{asker}] " if _ASKER.fullmatch(asker) else ""
        # the question holds our own words and the tool's name only; the summary (model text) goes above it, whole,
        # except for Bash with a command shown: its `  $ ...` detail already shows the whole command, faithfully
        shown = self._show_detail(detail)  # written first: the call's line goes between it and the question
        about = "" if tool == BASH and detail else self._show_about(summary)
        prompt = shown + about + self._encodable(f"Allow {who}{name}? {choices}: ")
        while True:
            try:
                answer = self._answer(prompt)
            except EOFError:
                return Decision(False, USER_STOPPED)
            if answer in ("y", "yes"):
                return Decision(True, APPROVED_BY_USER)
            if not once and answer in ("a", "always"):
                self.always.add(tool)  # this tool only: MemoryWrite 'always' does not cover MemoryDelete
                return Decision(True, "always allowed this session")
            refusal = _refusal(answer)
            if refusal:
                return Decision(False, refusal)

    def _show_detail(self, detail: str, *, guard: bool = True) -> str:
        """Write what the question is about to the terminal, before the question, and return "" (or, if it
        cannot be written, the plain detail to put into the question instead, so the user still sees it).

        A styled preview (preview.StyledDetail) is drawn for the terminal's width now, if that is still wide
        enough; otherwise the plain detail, sanitised, made encodable for the output (a character it cannot
        take shows as an escape such as \\u65e5) and laid out by preview.plain_rows, so no row is left for the
        terminal to wrap and the text never starts a row at column 0, where it could pass for our own lines.
        Neither goes into the question itself: input() writes its prompt with strict encoding, readline (libedit
        on macOS) would strip or mangle colour codes in it, and the question stays one short line to redraw."""
        if not detail:
            return ""
        from .preview import guard_lines, plain_rows
        from .status import _utf8

        out = self.out or sys.stdout
        width = self._width()
        styled_for = getattr(detail, "styled_for", None)  # preview.StyledDetail: built from sanitised text
        if styled_for is not None:
            try:
                styled = styled_for(width)
                if styled:
                    out.write(styled + "\n")
                    out.flush()
                    return ""
            except Exception:  # noqa: BLE001 - the plain detail still shows what is asked about
                pass
        # a Marked detail (ui.emph) is sanitised already and may hold our own bold words; anything else is not
        plain = str(detail) if isinstance(detail, Marked) else sanitize(str(detail))
        if guard:
            plain = guard_lines(plain)
        try:
            out.write(ink(plain_rows(self._encodable(plain), width, _utf8(out)), color_for(out)) + "\n")
            out.flush()
            return ""
        except Exception:  # noqa: BLE001 - the question must be asked whatever the stream's trouble
            return plain_rows(unmark(plain).encode("ascii", "backslashreplace").decode("ascii"), width, False) + "\n"

    def _width(self) -> int:
        from .preview import terminal_width

        try:
            return terminal_width(self.out or sys.stdout)
        except Exception:  # noqa: BLE001 - the question must be asked whatever the terminal's trouble
            return 80

    def _show_about(self, text: str) -> str:
        """Write `text` (model text: a tool's summary) on a line of its own above the question: escaped onto one
        line, after our own lead preview.ABOUT_LEAD ("call: ") at column 0 and wrapped by _show_detail with
        continuation markers, never shortened. No detail row can start with that lead: a diff, Write or count row
        starts otherwise, and guard_lines indents any detail line that starts like it."""
        from .preview import ABOUT_LEAD

        return self._show_detail(ABOUT_LEAD + sanitize_line(text), guard=False) if text else ""

    def _encodable(self, text: str) -> str:
        """`text` with every character the output's encoding cannot take shown as an escape (\\u65e5)."""
        enc = getattr(self.out or sys.stdout, "encoding", None)
        if not enc:
            return text
        try:
            return text.encode(enc, "backslashreplace").decode(enc)
        except (LookupError, UnicodeError):
            return text.encode("ascii", "backslashreplace").decode("ascii")

    def _answer(self, question: str) -> str:
        """One answer from the keyboard. Esc here never stops the turn behind the question: with the Esc
        watcher on (escwatch.py, the real terminal) the answer is read key by key and a lone Esc answers
        "no"; otherwise the watcher, if any, lets go of the terminal while input_fn reads the answer."""
        watcher = escwatch.current()
        if watcher is not None and self.input_fn is prompt_input:
            answer = watcher.ask(question, esc=ESC)
        else:
            with escwatch.paused():
                answer = self.input_fn(question)
        if ESC in answer:  # a lone Esc, or one that reached the answer some other way
            return ESC
        return answer.strip().lower()

    def ask(self, scope: str, detail: str, question: str, *, always_ok: bool = True,
            no_terminal: str = "", denial: bool = True) -> Decision:
        """A question that is not about a tool as a whole (the web tools): `scope` is what "always" covers for
        the rest of the session, `detail` the lines shown above the question (already made safe to print).
        --yes never answers these questions: each outgoing query or URL is asked, unless the user answered
        "always" for this scope earlier in the session, and without a terminal the call is denied.
        always_ok=False: the user must answer this very call; "always" is not offered and an earlier "always"
        does not count. `no_terminal`: the denial reason without a terminal (default: the web tools' one).
        `denial`: whether a no denies a call. Then the question offers [s]top as well, as check() does; otherwise
        (agent.Agent._settle_created's "Keep it?") a plain no, Esc or an empty answer all mean no.
        Raises KeyboardInterrupt on Ctrl-C like check()."""
        with self.lock:
            # --yes (auto_yes) is deliberately not consulted: every outgoing web query or URL is the user's own
            # decision, at a terminal, or an "always" they gave earlier in this session
            if always_ok and scope in self.always:
                return Decision(True, "always allowed this session")
            if not self.interactive:
                if no_terminal:
                    return Decision(False, no_terminal)
                if always_ok:
                    return Decision(False, WEB_NO_TERMINAL)
                return Decision(False, "permission denied: this needs the user's answer at a terminal for each call "
                                       "(--yes does not cover it)")
            if self.before_ask is not None:
                try:
                    self.before_ask()
                except Exception:  # noqa: BLE001 - a speech problem must never decide a permission
                    pass
            no = f"{NO_OTHER_WAY} / {STOP_ALL}" if denial else "[n]o"
            choices = f"[y]es / {no} / [a]lways for {scope} this session" if always_ok else f"[y]es / {no}"
            prompt = self._show_detail(detail) + self._encodable(f"{question} {choices}: ")
            while True:
                try:
                    answer = self._answer(prompt)
                except EOFError:
                    return Decision(False, USER_STOPPED if denial else USER_DENIED)
                if answer in ("y", "yes"):
                    return Decision(True, APPROVED_BY_USER)
                if always_ok and answer in ("a", "always"):
                    self.always.add(scope)
                    return Decision(True, "always allowed this session")
                if not denial:
                    if answer in ("n", "no", "", ESC):
                        return Decision(False, USER_DENIED)
                    continue
                refusal = _refusal(answer)
                if refusal:
                    return Decision(False, refusal)

    def ask_yes_no(self, detail: str, question: str) -> bool | None:
        """A plain yes or no that is not about a tool call (kept.py: resume the sub-agents stopped mid-task?): True,
        False, or None for no answer (no terminal, Esc, an empty answer, Ctrl-D), which the caller takes as "not
        now" rather than as a no. --yes, auto mode and "always" never answer it, and keys typed ahead never do
        either (_show_detail, _answer). Raises KeyboardInterrupt on Ctrl-C like ask()."""
        with self.lock:
            if not self.interactive:
                return None
            if self.before_ask is not None:
                try:
                    self.before_ask()
                except Exception:  # noqa: BLE001 - a speech problem must never decide a question
                    pass
            prompt = self._show_detail(detail) + self._encodable(f"{question} [y]es / [n]o: ")
            while True:
                try:
                    answer = self._answer(prompt)
                except EOFError:
                    return None
                if answer in ("y", "yes"):
                    return True
                if answer in ("n", "no"):
                    return False
                if answer in ("", ESC):
                    return None

    def choose(self, detail: str, question: str, options: tuple[tuple[str, str, str], ...], default: str) -> str:
        """A question with more answers than yes and no (a blocked web request: retry, skip, skip all).
        `options` are (key, word, label) with the label shown, e.g. ("r", "retry", "[r]etry"); the answer is
        the chosen word. Without a terminal, at EOF, on Esc or an empty answer it is `default`, never a
        wait. --yes and "always" never answer it. Raises KeyboardInterrupt on Ctrl-C like ask()."""
        with self.lock:
            if not self.interactive:
                return default
            if self.before_ask is not None:
                try:
                    self.before_ask()
                except Exception:  # noqa: BLE001 - a speech problem must never decide a question
                    pass
            labels = " / ".join(label for _key, _word, label in options)
            prompt = self._show_detail(detail) + self._encodable(f"{question} {labels}: ")
            while True:
                try:
                    answer = self._answer(prompt)
                except EOFError:
                    return default
                if answer in ("", "n", "no", ESC):
                    return default
                for key, word, _label in options:
                    if answer in (key, word):
                        return word

    def ask_user(self, question: str, choices: list[str]) -> str | None:
        """The model's AskUser question (askuser.py; `question` and `choices` already made safe, one line each):
        the answer as typed (a choice's number or text of the user's own), or None when the user declined: Esc,
        Ctrl-C, Ctrl-D or an empty answer. Ctrl-C here does not stop the turn. Asked like the other special
        questions, through _show_detail and the Esc watcher, so keys typed ahead never answer it; --yes, auto mode
        and "always" never answer it. The caller handles the no-terminal case."""
        from .askuser import ANSWER_MAX, answer_prompt, detail_lines

        with self.lock:
            if not self.interactive:
                return None
            if self.before_ask is not None:
                try:
                    self.before_ask()
                except Exception:  # noqa: BLE001 - a speech problem must never stop a question
                    pass
            prompt = self._show_detail(detail_lines(question, choices)) + self._encodable(answer_prompt(choices))
            try:
                watcher = escwatch.current()
                if watcher is not None and self.input_fn is prompt_input:
                    answer = watcher.ask(prompt, limit=ANSWER_MAX, esc="\x1b")
                else:
                    with escwatch.paused():
                        answer = self.input_fn(prompt)
            except (EOFError, KeyboardInterrupt):
                return None
            if "\x1b" in answer or not answer.strip():
                return None
            return answer.strip()[:ANSWER_MAX]

    def ask_path(self, tool: str, verb: str, real: Path, directory: Path, *, asker: str = "") -> Decision:
        """May `tool` `verb` the real path `real`, outside the allowed directories? "always" adds `directory`
        (the file's directory, or the directory itself) to self.scope. --yes and --allow-bash never answer
        this; without a terminal it is denied. Raises KeyboardInterrupt on Ctrl-C like check(). `asker`: the
        sub-agent that asks (its label), named in the detail and in the question."""
        write = verb == "write"
        with self.lock:
            if self.scope is not None and self.scope.allows(real, write=write):  # an "always" given meanwhile
                return Decision(True, "inside a directory allowed this session")
            if not self.interactive:
                return Decision(False, outside_no_terminal(real, self.scope))
            if self.before_ask is not None:
                try:
                    self.before_ask()
                except Exception:  # noqa: BLE001 - a speech problem must never decide a permission
                    pass
            what = "read and change files" if write else "read (not change) files"
            # paths on one line each, whatever they hold (as in a preview's header), indented under our own words
            who = f"[{asker}] " if _ASKER.fullmatch(asker) else ""
            detail = (f"{who}{sanitize_line(tool)} wants to {verb} a path outside the directories this session may "
                      f"use:\n  {sanitize_line(str(real))}\n"
                      f"[a]lways lets the file tools {what} in this directory for the rest of the session (Bash "
                      f"commands still cannot write there):\n  {sanitize_line(str(directory))}")
            # the directory (model text) is shown whole in the detail; the question holds our own words only
            prompt = self._show_detail(detail) + self._encodable(
                f"Allow{' ' + who.rstrip() if who else ''}? [y]es once / {NO_OTHER_WAY} / {STOP_ALL} / [a]lways for "
                "this directory this session: ")
            while True:
                try:
                    answer = self._answer(prompt)
                except EOFError:
                    return Decision(False, USER_STOPPED)
                if answer in ("y", "yes"):
                    return Decision(True, "allowed by the user for this call")
                if answer in ("a", "always"):
                    if self.scope is not None:
                        self.scope.grant(directory, write=write)
                    return Decision(True, f"{directory} allowed for the rest of the session "
                                          f"({'reading and writing' if write else 'reading'}, file tools only)")
                refusal = _refusal(answer)
                if refusal:
                    return Decision(False, refusal)


def _refusal(answer: str) -> str:
    """The refusal an approval answer gives ("" for none): "n" refuses this call only (USER_DENIED); "s", Esc and
    an empty answer stop everything (USER_STOPPED), as any no did before "n" let the agent go on."""
    if answer in ("n", "no"):
        return USER_DENIED
    if answer in ("s", "stop", "", ESC):
        return USER_STOPPED
    return ""


def auto_summary(*, on: bool, code: bool, memory_writes: bool, sealed: bool, web: bool, auto_yes: bool = False,
                 allow_bash: bool = False, no_sandbox: bool = False, network_default: bool = False) -> str:
    """One plain line for /auto and --auto: what runs without asking here, given auto mode (`on`) and the flags
    the session started with, and what is still asked. `code`: code mode (file tools and Bash exist);
    `memory_writes`: the model can write memories; `web`: web tools exist; `auto_yes`: --yes; `allow_bash`:
    --allow-bash; `no_sandbox`: the OS sandbox is off (--no-sandbox or sandbox.enabled false), so a command runs
    with the user's full permissions; `network_default`: sandbox.network_default (auto mode asks the network
    anyway, --allow-bash does not)."""
    covered: list[str] = []
    asked: list[str] = []
    usual: list[str] = []  # what is asked as usual, for the line with nothing covered and auto mode off
    files_ok = on or auto_yes
    if code:
        (covered if files_ok else usual).append("file edits in this session's directories" if files_ok
                                                else "file edits")
    if memory_writes:
        (covered if files_ok else usual).append("memory writes")
    if code:
        if sealed:
            if allow_bash or (on and not no_sandbox):
                covered.append("sandboxed Bash")
            else:
                usual.append("Bash")
            asked.append("Bash outside the sandbox or with network (refused in sealed mode anyway)")
        elif no_sandbox:
            if allow_bash:
                covered.append("every Bash command, UNSANDBOXED with your full permissions (--allow-bash with the "
                               "sandbox off)")
            else:
                usual.append("Bash")
                asked.append("every Bash command (the sandbox is off, so nothing runs unsandboxed without your "
                             "yes)")
        else:
            net_asked = on or not network_default
            if allow_bash or on:
                covered.append("sandboxed Bash" if net_asked else "sandboxed Bash, with the network when a command "
                               "asks for it (sandbox.network_default)")
                asked.append("Bash outside the sandbox or with network" if net_asked else
                             "Bash outside the sandbox")
            else:
                usual.append("Bash")
                asked.append("every Bash command" + ("" if net_asked else
                                                      " (the network then without a question of its own)"))
        asked += ["files outside this session's directories",
                  "instruction files, shell start-up files and other dot-files of the home directory, and files "
                  "inside .git directories"]
    if web and not sealed:
        asked.append("every web search and fetch")
    asked.append("withdrawn releases and new build lines")
    state = "Auto mode is on" if on else "Auto mode is off"
    flags = [f for f, given in (("--yes", auto_yes and (code or memory_writes)),
                                ("--allow-bash", allow_bash and code)) if given]
    if covered and on:
        head = f"{state}: {_series(covered)} run without asking."
    elif covered:
        head = (f"{state}, but {_series(flags)} still {'let' if len(flags) > 1 else 'lets'} {_series(covered)} run "
                "without asking.")
    elif on:
        head = f"{state}, but nothing here runs without asking in this mode."
    else:
        return f"{state}: {_series(usual)} ask as usual." if usual else f"{state}."
    return f"{head} Still asked: {_series(asked)}."


def _series(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]

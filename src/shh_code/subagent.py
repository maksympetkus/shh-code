"""Sub-agents behind the Agent tool: a fresh agent with its own history works on one task and reports back.

The main agent can hand a self-contained task to an "explore" sub-agent (read-only and pure tools:
Read, Glob, Grep, LS, FileInfo, Diff, Data, Git, Calc, DateTime, Encode, RegexTest) or a "general" one (every tool
except Agent, so sub-agents never start sub-agents). Each sub-agent runs in its own thread with its own message
history, and its final reply becomes the result of the parent's tool call. Several Agent calls in one reply run at
the same time.

Nothing about trust changes. Sub-agents send their requests through the parent's backend, so they use
the session that was already attested (and, on Tinfoil, the TLS pin to the attested key) and every
reply goes through exactly the same checks as the parent's. A sub-agent whose reply fails verification
raises the VerificationError instead of handling it; the batch is cancelled and the parent ends the turn
the way it does for its own replies (reply discarded, session dropped, re-attestation before the next
request). Tool calls only run after their reply has been verified, as in the parent. The same goes for an
account-wide refusal (out of credit, API key rejected): every sub-agent stops, and the parent's turn says so
once. Reports that siblings finished before such a stop are kept.

Everything else fails one sub-agent at most, never the batch or the parent's turn: each sub-agent ends
finished, cut (its report hit max_tokens even after being asked to go on) or failed with a reason, plus what
it had done so far (partial_work). Network trouble is retried first: the backend resends a request that got a
429, a busy front end (502/503/504 without EHBP sealing), an authenticated 5xx or no reply headers in time,
and the sub-agent resends a reply that broke off half way, each with backoff, out of one budget of MAX_ATTEMPTS
sends per reply. After a 429, no new sub-agent starts until fewer than RATE_LIMITED_PARALLEL are running.

The terminal stays with the main thread. Workers report progress to a shared status board (one status
row per running sub-agent) and hand permission prompts and notes to the main thread, which asks
them one at a time while it waits for the batch. At most MAX_PARALLEL sub-agents run at once (the pinned
client's connection limit); the rest queue. Ctrl-C, or a verification failure in one sub-agent, stops
them all: in-flight responses are cut off at the socket, running commands are killed, and the main
thread waits a bounded time for the threads to finish. A call denied with "stop" (permissions.USER_STOPPED: the
[s]top answer, Esc, an empty answer, or no terminal to ask on) stops them too, the moment it is denied: nothing
more is asked, responses are cut off, and commands the user had already approved run to the end (as after a
denial in the main agent) but their results are not used. The user's "no, another way" (permissions.USER_DENIED)
refuses that one call only: the sub-agent is told to go on without it and its siblings never notice. A sub-agent
that reaches agent.DENIAL_CAP refused calls ends on its own with that reason; the rest of the batch goes on.
"""
from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import cast

from . import sublog
from .activity import WEB, web_label
from .agent import (
    BASE_TOOLS,
    MAX_DEPTH,
    MAX_REPORT_CHARS,
    NO_NESTING,
    Agent,
    ProtectedRecord,
    TurnResult,
    max_tokens_problem,
    rate_limited_text,
    short_todo,
)
from .backends.base import (
    AGENTS,
    ATTEST,
    IDLE,
    RATE_LIMIT,
    THINK,
    TOOL,
    WRITE,
    Backend,
    BackendError,
    ProviderRefusal,
    VerificationError,
    model_text,
)
from .backends.sampling import EFFORT_NOTES, check_sampling, reasoning_params
from .banner import check_tone
from .batchbox import bar, call_marker
from .kept import KeptAgent, restore_into
from .permissions import GATED_TOOLS, USER_DENIED, USER_REFUSALS, Decision, Permissions
from .status import LABELS, MODEL_PHASES, Row
from .timing import fmt_secs
from .tlspin import MAX_CONNECTIONS
from .toolcalls import ToolCall, parse_tool_calls
from .tools import (
    AGENT_TOOL_NAME,
    MAX_BASH_TIMEOUT,
    SUBAGENT_TYPES,
    Tool,
    cut_summary,
    cut_value,
    escape_shh_tags,
    kill_commands,
    plain_text,
    redact,
)
from .ui import UI, UPDATE_MARK, UPDATE_MARK_ASCII
from .usage import context_window

EXPLORE_TOOLS = ("Read", "Glob", "Grep", "Calc", "DateTime", "LS", "FileInfo", "Diff", "Data", "Encode",
                 "RegexTest", "Git")
CANCEL_GRACE = 5.0  # seconds to wait for sub-agents to stop after Ctrl-C or a verification failure
MAX_PARALLEL = MAX_CONNECTIONS
# after a 429 in this batch, no new sub-agent starts until fewer than this many are running (those already
# running are not stopped)
RATE_LIMITED_PARALLEL = 2
POLL = 0.1
UPDATE_ROW_MAX = 40  # characters of a sub-agent's update shown on its status row
PARTIAL_TEXT_CHARS = 2_000  # of a failed sub-agent's last text in its result (partial_work)
PARTIAL_FILES = 30  # files read (and files changed) named in it
SUB_CHANGED_HEAD = "[shh-code: files this sub-agent changed: "  # compaction.py reads it back
FILE_CHANGING = ("Write", "Edit", "MultiEdit")  # tools whose ok result means the file at "path" changed
# one more request, without tools, when a sub-agent's run ends without a report (no text, or the turn limit)
REPORT_NOW = ("[shh-code: {why}. Only your final reply reaches the agent that gave you the task, so write your "
              "final report now in plain text: what you did or found, and which files you changed. You cannot "
              "call tools any more.]")
REASONING_ONLY = ("[shh-code: the sub-agent wrote no report text, only reasoning; this is that reasoning, "
                  "passed on as its report]")

ROLE = """
# Your role: {kind} sub-agent
Another agent (the parent) gave you the task in the next message. You cannot see its conversation, and \
the user does not see your messages: only your final reply goes back to the parent, as the result of \
its tool call. {access}
Do the task with your tools: search with Grep before reading, and read a large file in ranges (offset and \
limit), not whole. Then end with a concise final report in plain text, without a tool call: what \
you found or did, with file:line references where they help. Keep the report under about {budget} \
characters: it is the only thing the parent sees. If the user refuses one of your tool calls, respect it: \
never retry it or get the same thing another way; finish the task without it, or say in your report what is \
blocked and why you needed it.
"""
ACCESS = {
    "explore": "You are read-only: you can read, search, list, diff and query files, run read-only git and use "
               "Calc, DateTime, Encode and RegexTest, but you cannot change files or run shell commands.",
    "general": "You can read, search and change files and run commands; Write, Edit, MultiEdit and Bash ask the "
               "user first. You cannot start sub-agents yourself.",
}
# a general sub-agent of a session without Bash (--sealed where no OS sandbox can start)
ACCESS_NO_BASH = ("You can read, search and change files; Write, Edit and MultiEdit ask the user first. Bash is not "
                  "available in this session, so you cannot run shell commands. You cannot start sub-agents yourself.")


def tools_for(kind: str) -> dict[str, Tool]:
    """The tools a sub-agent of this kind gets. Never includes Agent."""
    if kind == "explore":
        return {n: BASE_TOOLS[n] for n in EXPLORE_TOOLS}
    return {n: t for n, t in BASE_TOOLS.items() if n != AGENT_TOOL_NAME}


def cap_report(text: str, label: str, limit: int = MAX_REPORT_CHARS) -> str:
    """The report as the parent's tool result: cut at `limit`, saying how to read the rest (the parent keeps
    the full text, see Agent.keep_report)."""
    if len(text) <= limit:
        return text
    return (f"{text[:limit]}\n\n[report truncated at {limit} of {len(text)} chars; full text saved; call "
            f'AgentResult(id="{label}", offset={limit}) to read more]')


# ---------------------------------------------------------------- plumbing between threads

class MainThread:
    """Work the workers hand to the main thread: permission prompts (answered) and notes (fire and forget)."""

    def __init__(self, cancel: threading.Event) -> None:
        self.cancel = cancel
        self.ident = threading.get_ident()
        self._q: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self.closed = False  # set once the batch is over and nothing drains the queue any more
        self.errors: list[Exception] = []  # what failed while showing posted lines (shown once, after the batch)

    def post(self, fn: Callable[[], object], *, urgent: bool = False) -> None:
        """Run fn on the main thread. Once the batch is closed, an urgent fn (a protected-change alarm from a
        sub-agent that outlived the batch) runs right away on the caller's thread, and anything else is dropped."""
        if threading.get_ident() == self.ident:
            fn()
            return
        with self._lock:
            if not self.closed:
                self._q.put((fn, None, None))
                return
        if urgent:
            fn()

    def call(self, fn: Callable[[], object], default):
        """Run fn on the main thread and return its result; `default` if the batch is cancelled first."""
        if threading.get_ident() == self.ident:
            return fn()
        box = [default]
        done = threading.Event()
        self._q.put((fn, done, box))
        while not done.wait(POLL):
            if self.cancel.is_set():
                # fn itself may have cancelled the batch (a denial) and be about to hand back its answer
                return box[0] if done.wait(POLL) else default
        return box[0]

    def serve(self, timeout: float = POLL) -> None:
        try:
            fn, done, box = self._q.get(timeout=timeout)
        except queue.Empty:
            return
        try:
            if done is None:
                try:
                    fn()
                except Exception as e:  # noqa: BLE001 - a line that cannot be shown must not lose the reports
                    self.errors.append(e)
            elif not self.cancel.is_set():
                box[0] = fn()
        finally:
            if done is not None:
                done.set()

    def drain(self) -> None:
        while not self._q.empty():
            self.serve(0)

    def close(self) -> None:
        """The batch is over: show what was posted so far; later urgent posts go straight to the screen."""
        from .recorder import _defer_sigint

        with self._lock:
            self.closed = True
        with _defer_sigint():  # a second Ctrl-C waits until every queued line (an alarm above all) is shown
            self.drain()


class StatusBoard:
    """Every running sub-agent's phase: one row each in the status block (status.Row), and the rows joined into one
    AGENTS label for the plain --verbose line.

    Each row carries its own sub-agent's backend (set_backend), so what the row may claim (the sealed animation)
    is decided from that sub-agent's attested session, never from the parent's."""

    def __init__(self, ui) -> None:
        self.ui = ui
        self.lock = threading.Lock()
        self.rows: dict[str, Row] = {}
        self.backends: dict[str, object] = {}  # label -> the backend that sub-agent's requests go through
        self.todos: dict[str, Callable[[], str | None]] = {}  # label -> its agent's in-progress todo
        # label -> (its agent's latest update on a tool call, the todo in progress when it came): the row's activity
        # until the todo in progress moves on
        self.updates: dict[str, tuple[str, str]] = {}
        self._snapshot: tuple[Row, ...] = ()
        self._shown = ""
        self._closed = False  # after the batch: a straggler cancelled by Ctrl-C must not redraw the line
        self.status = getattr(ui, "status", None)
        self.utf8 = getattr(ui, "utf8", False) is True
        self._clock = getattr(self.status, "_clock", time.monotonic)
        if self.status is not None and hasattr(self.status, "rows"):
            self.status.rows = self.snapshot

    def snapshot(self) -> tuple[Row, ...]:
        """The rows as last updated; read by the status line's thread without taking this board's lock."""
        return self._snapshot

    def update(self, label: str, phase: str, detail: str = "", count: int | None = None) -> None:
        with self.lock:
            if self._closed or label not in self.rows:
                return
            old = self.rows[label]
            todo = short_todo(self.todos[label](), 30) if label in self.todos else ""
            said, at = self.updates.get(label, ("", ""))
            if said and at == todo:  # the latest update, while the step it came in is still the one in hand
                todo = said
            # a reply's phases (sending … verifying) count on from its start, as on the main line
            same = old.phase == phase or (old.phase in MODEL_PHASES and phase in MODEL_PHASES)
            self.rows[label] = Row(label, phase, phrase(phase, detail) + (f" {todo}" if todo else ""), detail, count,
                                   old.started if same else self._clock(), self.backends.get(label), todo, old.model)
            self._show()

    def add(self, label: str, text: str = "Starting…", model: str = "") -> None:
        """A row for sub-agent `label`; `model` ("deepseek-v4-1-flash", maybe "· low" after it) is shown next to
        the label, as far as the terminal's width allows (status.StatusLine._row)."""
        with self.lock:
            self.rows[label] = Row(label, IDLE, text, started=self._clock(), backend=self.backends.get(label),
                                   model=model)
            self._show()

    def set_backend(self, label: str, backend) -> None:
        """The backend this sub-agent now uses (None while its own model's enclave is being attested)."""
        with self.lock:
            self.backends[label] = backend
            if label in self.rows:
                self.rows[label] = replace(self.rows[label], backend=backend)
                self._show()

    def set_update(self, label: str, text: str) -> None:
        """Sub-agent `label` gave an update on a tool call: its row shows it in place of its todo until the todo in
        progress moves on or another update comes."""
        with self.lock:
            if label not in self.rows:
                return
            todo = short_todo(self.todos[label](), 30) if label in self.todos else ""
            text = " ".join(text.split())
            text = text if len(text) <= UPDATE_ROW_MAX else text[:UPDATE_ROW_MAX - 1] + "…"
            self.updates[label] = (f"{UPDATE_MARK if self.utf8 else UPDATE_MARK_ASCII} {text}", todo)
            row = self.rows[label]
        self.update(label, row.phase, row.detail, row.count)  # shown now, not only from the next phase on

    def track_todos(self, label: str, current: Callable[[], str | None]) -> None:
        with self.lock:
            self.todos[label] = current

    def remove(self, label: str) -> None:
        with self.lock:
            self.rows.pop(label, None)
            self.todos.pop(label, None)
            self.updates.pop(label, None)
            self.backends.pop(label, None)
            self._show()

    def close(self) -> None:
        with self.lock:
            self.rows.clear()
            self._show()
            self._closed = True
            if self.status is not None and getattr(self.status, "rows", None) == self.snapshot:
                self.status.rows = None

    def _show(self) -> None:
        self._snapshot = tuple(self.rows.values())
        n = len(self.rows)
        line = (" · ".join(f"[{' · '.join(filter(None, (k, v.model)))}] {v.text}" for k, v in self.rows.items())
                + (f" ({n} agents)" if n > 1 else ""))
        if line == self._shown:
            return
        self._shown = line
        self.ui.set_status(AGENTS, line) if n else self.ui.set_status(IDLE)


def phrase(phase: str, detail: str = "") -> str:
    """Short per-agent text for the shared line (no sizes or hosts: there is room for several agents)."""
    if phase == TOOL:
        return f"Running {detail or 'tool'}"
    if phase == THINK:
        return "Thinking…"
    if phase == WRITE:
        return "Writing…"
    if phase == IDLE:
        return "Working…"
    if phase == WEB:
        return web_label(detail) + "…"
    return LABELS.get(phase, phase) + "…"


class SubUI:
    """The UI a sub-agent's loop talks to: progress goes to the board, its text is not shown.

    With --verbose, each tool call and each verified reply becomes one line on stderr."""

    def __init__(self, parent_ui, board: StatusBoard, main: MainThread, label: str, verbose: bool,
                 key: str | None = None) -> None:
        self.parent = parent_ui
        self.status = parent_ui.status
        self.board = board
        self.main = main
        self.label = label  # how its --verbose lines are tagged: "explore#1 · deepseek-v4-1-flash"
        self.key = key or label  # its row on the board: "explore#1"
        self.verbose = verbose
        self.last_error = ""
        self.box_prefix = ""  # the sub-agent's own batch (batchbox.py): its lines carry their own bar after the tag
        self.utf8 = getattr(parent_ui, "utf8", False) is True  # box-drawing characters, like the parent's box
        self.alarms: list = []  # the protected changes its Bash calls made (sandbox.ProtectedChange), for the parent

    def set_status(self, phase: str, detail: str = "", count: int | None = None) -> None:
        self.board.update(self.key, phase, detail, count)

    def note(self, text: str) -> None:
        if self.verbose:
            # formatted here, on the sub-agent's thread: the bar is the one of this sub-agent's batch at this moment
            line = f"  [{self.label}] {self.box_prefix}{text}"
            self.main.post(lambda: self.parent.note(line))

    def open_box(self, text: str) -> None:
        """A batch of this sub-agent's calls, on its --verbose lines: tagged like them, its calls behind a bar of
        their own (inside the parent's bar when the Agent call is part of the parent's batch)."""
        self.box_prefix = ""
        self.note(text)
        self.box_prefix = bar(self.utf8)

    def close_box(self, text: str) -> None:
        self.box_prefix = ""
        self.note(text)

    def tool(self, text: str) -> None:
        self.note(f"{call_marker(self.utf8) if self.box_prefix else '●'} {text}")

    def model_update(self, text: str) -> None:
        """The sub-agent's update on a tool call (toolcalls.UPDATE_PARAM, one clean line): the activity on its status
        row (StatusBoard.set_update) and, with --verbose, a line of its own like its call lines."""
        self.board.set_update(self.key, text)
        self.note(f"  {UPDATE_MARK if self.utf8 else UPDATE_MARK_ASCII} {text}")

    def warn(self, text: str) -> None:
        if self.main.cancel.is_set():
            return  # the batch is stopping (Esc, Ctrl-C, a denial): the parent's one notice says so
        self.note(text.strip())

    def protected_changes(self, changes: list) -> None:
        """The protected changes one of its Bash calls made, as data (Agent._protected_report): kept in `alarms`,
        which the parent's record of this Agent call shares, so the parent's model hears of them whatever the
        sub-agent's report says and however the batch ends."""
        self.alarms.extend(changes)

    def alarm(self, text: str) -> None:
        """A security warning line (a command changed a git hook or a shell startup file): always shown, tagged,
        with or without --verbose, even when the batch is stopping and also after it is over (a command killed
        late by _halt)."""
        line = f"  [{self.label}] {text.strip()}"
        self.main.post(lambda: self.parent.warn(line), urgent=True)

    def error(self, text: str, *, wrap: bool = False) -> None:  # wrap: as UI.error's; a sub-agent's row is one line
        self.last_error = text.strip()
        if self.main.cancel.is_set():
            return  # the batch is stopping: its one message says why, not each sub-agent's fallout
        self.note(self.last_error)

    def write(self, text: str, *styles: str) -> None:
        pass

    def line(self, text: str = "", *styles: str) -> None:
        pass

    def reply(self, text: str) -> None:
        pass

    def end_reply(self) -> None:
        pass

    def discard_reply(self) -> int:
        return 0

    def flush_reply_plain(self) -> None:
        pass

    info = success = line

    def wrap(self, text: str, indent: str = "  ", hang: str = "    ", stream=None) -> list[str]:
        """Rows for line(), which shows nothing here: Agent._show_result wraps a failed call's result with it."""
        return [text]

    def ensure_newline(self) -> None:
        pass


class LabelledPermissions:
    """The parent's Permissions, asked on the main thread with the sub-agent's label in the question.

    Ctrl-C at the prompt behaves as it does for the main agent: it cancels the whole turn. The interrupt
    is raised on the main thread (which stops every sub-agent of the batch) and the asking sub-agent sees
    a KeyboardInterrupt too, never a denial.

    A denial that stops (anything but the user's "no, another way", USER_DENIED) stops the batch right there,
    still on the main thread: `batch` records it and is cancelled before any other question is taken, so a
    sibling's queued or later gated call is never asked or run (not even one the user allowed "always"). After
    "no, another way" the asking sub-agent alone hears of it (agent.Agent._denied) and the batch goes on."""

    def __init__(self, inner: Permissions, label: str, ui, main: MainThread, batch: Batch | None = None) -> None:
        self.inner = inner
        self.label = label
        self.ui = ui
        self.main = main
        self.batch = batch

    @property
    def interactive(self) -> bool:
        return self.inner.interactive

    @property
    def scope(self):
        """The parent's allowed directories: a sub-agent can only widen them through the user's own answer."""
        return self.inner.scope

    @property
    def auto(self) -> bool:
        """The parent's auto mode as it is now: /auto during the batch applies to sub-agents' next calls too."""
        return self.inner.auto

    def auto_covers_bash(self) -> bool:
        return self.inner.auto_covers_bash()

    @property
    def bash_sandbox(self):
        """The parent's Bash sandbox settings: the same for every sub-agent, changed only by the user."""
        return self.inner.bash_sandbox

    def ask_path(self, tool: str, verb: str, real, directory) -> Decision:
        """Permissions.ask_path on the main thread, labelled, like check()."""
        def ask() -> Decision:
            with self.inner.lock, self.ui.status.paused():
                self.ui.ensure_newline()
                decision = self.inner.ask_path(tool, verb, real, directory, asker=self.label)
            if _stops(decision) and self.batch is not None:
                self.batch.denied = self.batch.denied or (
                    self.label, (tool, cut_value(real), decision.reason in USER_REFUSALS))
                self.batch.cancel.set()
            return decision

        decision = self.main.call(ask, None)
        if decision is None:
            raise KeyboardInterrupt
        return decision

    def check(self, tool: str, summary: str, detail: str = "", **kw) -> Decision:
        if tool not in GATED_TOOLS:
            return self.inner.check(tool, summary, detail, **kw)

        def ask() -> Decision:
            with self.inner.lock, self.ui.status.paused():
                self.ui.ensure_newline()
                decision = self.inner.check(tool, f"[{self.label}] {summary}", detail, asker=self.label, **kw)
            if _stops(decision) and self.batch is not None:
                # the cut, one-line form, as the main agent records its own denials (summary is the full one)
                self.batch.denied = self.batch.denied or (
                    self.label, (tool, cut_summary(summary), decision.reason in USER_REFUSALS))
                self.batch.cancel.set()
            return decision

        decision = self.main.call(ask, None)
        if decision is None:  # Ctrl-C at the prompt, or the batch was stopped before it was asked
            raise KeyboardInterrupt
        return decision

    def ask(self, scope: str, detail: str, question: str, *, always_ok: bool = True,
            no_terminal: str = "", denial: bool = True) -> Decision:
        """Permissions.ask (the web tools' and Bash's own questions) on the main thread, labelled, like check().
        denial=False: a no is not a denied call (agent.Agent._settle_created's "Keep it?"), so the batch goes on."""
        def ask() -> Decision:
            with self.inner.lock, self.ui.status.paused():
                self.ui.ensure_newline()
                decision = self.inner.ask(scope, f"[{self.label}] {detail}", question, always_ok=always_ok,
                                          no_terminal=no_terminal)
            if denial and _stops(decision) and self.batch is not None:
                self.batch.denied = self.batch.denied or (
                    self.label, (scope, detail.splitlines()[0] if detail else scope,
                                 decision.reason in USER_REFUSALS))
                self.batch.cancel.set()
            return decision

        decision = self.main.call(ask, None)
        if decision is None:
            raise KeyboardInterrupt
        return decision


def _stops(decision: Decision) -> bool:
    """Whether a decision stops the batch: every denial except the user's "no, another way"."""
    return not decision.allowed and decision.reason != USER_DENIED


# ---------------------------------------------------------------- the sub-agent and the runner

class SubAgent(Agent):
    """`settings`: what the parent chose for this sub-agent (model, effort, temperature, top_p, max_tokens);
    `backend`: the attested backend for that model (default: the parent's)."""

    def __init__(self, parent: Agent, kind: str, label: str, ui: SubUI, main: MainThread,
                 cancel: threading.Event, *, backend: Backend | None = None, settings: dict | None = None,
                 batch: Batch | None = None) -> None:
        settings = settings or {}
        backend = backend or parent.backend
        # LabelledPermissions and SubUI are duck-typed stand-ins for Permissions and UI
        super().__init__(backend, cast(Permissions, LabelledPermissions(parent.permissions, label, parent.ui, main,
                                                                        batch)), cast(UI, ui),
                         cwd=parent.cwd, tools=tools_for(kind),
                         max_tokens=settings.get("max_tokens") or parent.max_tokens,
                         signing_address=parent.signing_address, max_iterations=parent.max_agent_turns,
                         max_repairs=parent.max_repairs, depth=1, usage=parent.usage,
                         project_instructions=parent.project_instructions,
                         effort=settings.get("effort", parent.effort), compact_threshold=parent.compact_threshold,
                         memory=parent.memory, web=parent.web,
                         # the same startup instructions; what it loads on the way stays in its own context
                         lazy_instructions=parent.lazy_instructions, steps=parent.steps,
                         # its own conversation only: the parent's archive and history are never handed over
                         history_search=parent.history_search)
        self.sessions = parent.sessions
        model = settings.get("model")
        if model and model != parent.model:
            self._model = model
            report = getattr(backend, "last_report", None)
            self.signing_address = getattr(report, "signing_address", "") or self.signing_address
            window = parent.sessions.context_length(model) if parent.sessions is not None else None
            self.window = window or context_window(model)[0]
        else:
            self._model = parent.model
            self.window = parent.window
        self.temperature = settings.get("temperature", parent.temperature)
        self.top_p = settings.get("top_p", parent.top_p)
        self.kind = kind
        self.label = label
        self.verification_log = parent.verification_log  # the parent's turn audit counts these replies too
        self.web_log = parent.web_log  # and lists their web calls
        self.instructions_log = parent.instructions_log  # and the instruction files they loaded
        self.parent_agent = parent  # a web result here taints the parent's conversation
        self.refused_calls = parent.refused_calls  # a call refused anywhere in the turn is not asked again here
        self.cancel = cancel
        self.raise_verification = True  # a failed reply ends the parent's whole turn
        self.verified_lines: list[str] = []
        self.calls_made: list[tuple[str, dict]] = []  # (tool, arguments) of every call it ran or asked for
        self.files_read: list[str] = []  # paths whose Read returned ok (a refused or failed Read is not here)
        self.files_changed: list[str] = []  # paths whose Write, Edit or MultiEdit returned ok
        access = ACCESS_NO_BASH if kind == "general" and "Bash" not in self.tools else ACCESS[kind]
        self.history[0]["content"] += ROLE.format(kind=kind, access=access, budget=f"{MAX_REPORT_CHARS:,}")
        if "TodoWrite" in self.tools:
            parent.keep_sub_todos(label, self.todos)  # /todos shows it, also after the sub-agent finished
            board = getattr(ui, "board", None)
            if board is not None:
                board.track_todos(getattr(ui, "key", label), self.todos.progress)

    def _instructions_note(self, text: str) -> None:
        """Shown on the main screen whatever --verbose says, tagged with the sub-agent's label."""
        ui = cast(SubUI, self.ui)
        line = f"  [{self.label}] {text}"
        ui.main.post(lambda: ui.parent.info(line))

    def _verified(self, line: str) -> None:
        self.responses_verified += 1
        self.verified_lines.append(line)
        self.ui.note(f"reply {self.responses_verified} {line}")

    def _execute(self, call: ToolCall) -> tuple[str, str]:
        self.calls_made.append((call.name, call.arguments))  # for partial_work, should the sub-agent fail
        return self._note_read(call, super()._execute(call))

    def _collect(self, call: ToolCall) -> tuple[str, str]:
        """A no-prompt call started early (a Read among them) is counted like the others."""
        self.calls_made.append((call.name, call.arguments))
        return self._note_read(call, super()._collect(call))

    def _note_read(self, call: ToolCall, result: tuple[str, str]) -> tuple[str, str]:
        """Keep the path of a Read that returned ok, for partial_work; a refused one (a key file, a path out of
        scope) or a failed one is never listed."""
        path = call.arguments.get("path") if isinstance(call.arguments, dict) else None
        if result[0] == "ok" and isinstance(path, str) and path:
            if call.name == "Read":
                self.files_read.append(path)
            elif call.name in FILE_CHANGING:
                self.files_changed.append(path)
        return result

    def _stream_one_reply(self):
        reply = super()._stream_one_reply()
        if isinstance(reply, str):  # verified
            sublog.log("reply", self.label, finish_reason=getattr(self.backend, "last_finish_reason", None),
                       text_chars=len(reply), reasoning_chars=len(self.last_reasoning),
                       tool_calls=len(self._native_calls), tools_offered=not self._no_tools)
        else:
            sublog.log("reply_failed", self.label, outcome=getattr(reply, "status", type(reply).__name__))
        return reply

    def resume_turn(self, note: str | None) -> TurnResult:
        """Go on from a kept conversation (kept.restore_into put it in): `note` is appended first where the
        conversation would not go on by itself; without one the next request is the one that was cut off."""
        return self.run_turn(note or "", add=note is not None)

    def ask_for_report(self, why: str) -> tuple[str, bool]:
        """The run ended without a report: one more request, without tools, asks for it. Returns (report,
        from_reasoning): the reply's text, else the reasoning of that reply or of the last one before it (a model
        whose answer arrived only as reasoning), else ("", False). Nothing is asked once the batch was stopped."""
        earlier = self.last_reasoning.strip()
        if self._cancelled():
            return earlier, bool(earlier)
        sublog.log("ask_report", self.label)
        self._add_user(REPORT_NOW.format(why=why))
        self._no_tools = True
        try:
            reply = self._stream_whole_reply()
        finally:
            self._no_tools = False
            self._native_calls = []  # a call it made anyway is never run
        text = ""
        if not isinstance(reply, TurnResult):
            self.history.append({"role": "assistant", "content": reply})
            text = (reply if self.native else parse_tool_calls(reply, list(BASE_TOOLS)).text).strip()
        if text:
            return text, False
        reasoning = self.last_reasoning.strip() or earlier
        return reasoning, bool(reasoning)


@dataclass
class Job:
    call: ToolCall
    kind: str
    label: str
    description: str
    prompt: str
    settings: dict = field(default_factory=dict)  # model, effort, temperature, top_p, max_tokens if given
    model: str = ""  # the model it runs on: the one in settings, else the parent's
    note: str = ""  # e.g. "glm-5-3 can't turn reasoning off; using low", put above the report
    status: str = "error"
    text: str = "the sub-agent did not finish"
    error: BaseException | None = None
    started: float = 0.0
    alarms: list = field(default_factory=list)  # the protected changes its Bash calls made (SubUI.protected_changes)
    sub: SubAgent | None = None  # once it was made: for its partial work if the batch stops on an internal error
    resume: KeptAgent | None = None  # a kept sub-agent going on from its kept conversation (kept.py)
    backend_failed: bool = False  # a request of its own failed (BackendError, not a refusal): it is kept
    kept: KeptAgent | None = None  # what was kept of it when it stopped

    @property
    def runs_on(self) -> str:
        """'deepseek-v4-1-flash · low': the short id of the model it runs on (chosen or inherited), and the effort
        when the parent chose one."""
        effort = self.settings.get("effort")
        return " · ".join(filter(None, [short_model(self.model), str(effort) if effort else ""]))

    @property
    def display(self) -> str:
        """'explore#1 · deepseek-v4-1-flash · low': its label and runs_on."""
        return " · ".join(filter(None, [self.label, self.runs_on]))

    @property
    def chosen(self) -> str:
        """'deepseek-v4-1-flash · low': only the model and effort the parent chose ("" for neither)."""
        return " · ".join(str(self.settings[k]) for k in ("model", "effort") if self.settings.get(k))


def short_model(model: str | None) -> str:
    """A model id as the UI shows it: without a vendor or path prefix ("org/name" -> "name")."""
    return (model or "").rstrip("/").rsplit("/", 1)[-1]


SETTINGS = ("model", "effort", "temperature", "top_p", "max_tokens")


def check_args(args: dict) -> tuple[str, str, str, str]:
    """(kind, description, prompt, error)."""
    kind = args.get("subagent_type") or "general"
    desc, prompt = args.get("description"), args.get("prompt")
    if not isinstance(kind, str) or kind not in SUBAGENT_TYPES:
        return "", "", "", f"subagent_type must be one of {', '.join(SUBAGENT_TYPES)}"
    if not isinstance(prompt, str) or not prompt.strip():
        return "", "", "", "a non-empty 'prompt' string is required"
    if desc is not None and not isinstance(desc, str):
        return "", "", "", "'description' must be a string"
    desc = " ".join((desc or prompt).split())
    return kind, (desc[:57] + "...") if len(desc) > 60 else desc, prompt, ""


def check_settings(parent: Agent, args: dict) -> tuple[dict, str, str]:
    """(the model and sampling settings given in an Agent call, error, note). Nothing is started on an error.
    A max_tokens above the run's --max-tokens is lowered to it first (the note says so), so only what is left
    is held against the model's limit."""
    settings = {k: args[k] for k in SETTINGS if args.get(k) is not None}
    if isinstance(settings.get("effort"), str):
        settings["effort"] = settings["effort"].lower()
    model = settings.get("model")
    if model is not None:
        if not isinstance(model, str):
            return {}, "'model' must be a string", ""
        if parent.sessions is not None:
            try:
                allowed = [m.id for m in parent.sessions.list_models()]
            except Exception as e:  # noqa: BLE001 - reported as the tool's error
                return {}, f"cannot list the allowed models ({e})", ""
        else:
            allowed = [parent.model] if parent.model else []
        if model not in allowed:
            return {}, f"model {model!r} is not allowed; use one of: {', '.join(allowed) or '(only your own)'}", ""
    try:
        check_sampling(temperature=settings.get("temperature"), top_p=settings.get("top_p"),
                       max_tokens=settings.get("max_tokens"), effort=settings.get("effort"))
    except ValueError as e:
        return {}, str(e), ""
    capped = _cap_max_tokens(parent, settings)
    target = model or parent.model
    max_tokens = settings.get("max_tokens") or parent.max_tokens
    if target and max_tokens is not None:
        limit = (parent.sessions.context_length(target) if parent.sessions is not None else None) \
            or parent.backend.max_tokens_limit(target)
        problem = max_tokens_problem(max_tokens, limit, target)
        if problem:
            if "max_tokens" not in settings:
                whose = " (the main agent's, inherited)"
            else:
                whose = " (the --max-tokens of this run)" if capped else ""
            return {}, problem + whose, ""
    return settings, "", capped


def _cap_max_tokens(parent: Agent, settings: dict) -> str:
    """The user's --max-tokens is the most any reply of the run may use, a sub-agent's too: a larger max_tokens
    in the Agent call is lowered to it. The note saying so ("" when nothing changed)."""
    asked, ceiling = settings.get("max_tokens"), parent.max_tokens
    if asked is None or ceiling is None or asked <= ceiling:
        return ""
    settings["max_tokens"] = ceiling
    return f"max_tokens {asked} lowered to {ceiling}, the --max-tokens of this run"


def run_agents(parent: Agent, calls: list[ToolCall]) -> dict[str, tuple[str, str]]:
    """Run the Agent calls of one reply (concurrently) and return {call id: (status, text)}.

    Raises VerificationError if any sub-agent's reply failed verification, ProviderRefusal if the provider
    refused a sub-agent's request (out of credit, key rejected, rate limited), and KeyboardInterrupt if the
    user pressed Ctrl-C; in every case all sub-agents have been stopped first. A refusal raised by several
    sub-agents at once is raised once: the parent's turn shows one message."""
    if parent.depth >= MAX_DEPTH:  # the loop never gets here for a sub-agent; refuse anyway
        return {c.id: ("error", NO_NESTING) for c in calls}
    results: dict[str, tuple[str, str]] = {}
    jobs: list[Job] = []
    for call in calls:
        kind, desc, prompt, err = check_args(call.arguments)
        settings, bad, capped = check_settings(parent, call.arguments) if not err else ({}, "", "")
        err = err or bad
        if err:
            parent.ui.warn(f"  Agent call not run: {err}")
            results[call.id] = ("error", err)
            continue
        parent._agent_seq += 1
        target = settings.get("model") or parent.model or ""
        job = Job(call, kind, f"{kind}#{parent._agent_seq}", desc, prompt, settings, target)
        # the parent's record of this call shares the job's list: whatever the sub-agent's commands change goes
        # into the parent's result for it, however the batch ends (Agent._with_warning)
        parent._protected[call.id] = ProtectedRecord(AGENT_TOOL_NAME, job.alarms, source=job.label)
        if "effort" in settings:
            job.note = reasoning_params(target, settings["effort"])[1] or ""
        elif parent.effort is not None and (target, parent.effort) in EFFORT_NOTES:
            # an inherited effort the model cannot take (glm-5-3 and "off"): say what it falls back to
            job.note = EFFORT_NOTES[(target, parent.effort)]
        job.note = "; ".join(filter(None, [job.note, capped]))
        jobs.append(job)
        if job.chosen:
            parent.usage.set_detail(job.label, job.chosen)
        parent.show_update(call.update)  # the model's update on this Agent call, above its line
        parent.ui.tool(f"Agent [{job.display}] {desc}")
        if job.note:
            parent.ui.info(f"  [{job.label}] note: {job.note}")
    if not jobs:
        return results
    return _run_batch(parent, jobs, results)


def _run_batch(parent: Agent, jobs: list[Job], results: dict[str, tuple[str, str]],
               batch: Batch | None = None) -> dict[str, tuple[str, str]]:
    """Run `jobs` as one batch (run_agents, resume_kept); see run_agents for what it returns and raises."""
    batch = batch or Batch()
    main = MainThread(batch.cancel)
    board = StatusBoard(parent.ui)
    # At most as many sub-agents at once as the pinned client has connections; the rest queue. With
    # --reattest-every-request each request replaces the session (and its connections), so they take turns.
    limit = 1 if parent.backend.reattest_every_request else MAX_PARALLEL
    for i, job in enumerate(jobs):
        board.add(job.label, "Starting…" if i < limit else "Queued…", job.runs_on)
    waiting = list(jobs)
    running: list[threading.Thread] = []
    try:
        slowed = False
        while (waiting or running) and not batch.cancel.is_set():
            if batch.rate_limited.is_set() and not slowed:
                slowed = True
                limit = min(limit, RATE_LIMITED_PARALLEL)
                if waiting:
                    parent.ui.info(f"  The provider is rate limiting requests: no new sub-agent starts until fewer "
                                   f"than {limit} are running.")
            while waiting and len(running) < limit:
                job = waiting.pop(0)
                t = threading.Thread(target=_work, args=(job, parent, board, main, batch), daemon=True,
                                     name=f"subagent-{job.label}")
                t.start()
                parent._agents_started.add(job.call.id)  # one still queued at a Ctrl-C was "not run"
                batch.threads.append(t)
                running.append(t)
            main.serve()
            running = [t for t in running if t.is_alive()]
        if batch.cancel.is_set():  # a sub-agent's reply failed verification, a request was refused, or a denial
            # after a denial, commands the user already approved run to the end, as they do for the main agent
            _halt(parent, batch, kill=batch.denied is None)
    except KeyboardInterrupt:
        batch.user_cancel.set()
        try:
            _halt(parent, batch)
        finally:
            # also after a second Ctrl-C during the wait: what was posted is shown, and a sub-agent that
            # finished before the Ctrl-C keeps its report (_interrupted_result); the protected changes of
            # the others reach the parent's model through its records of their calls anyway
            try:
                main.close()
            except KeyboardInterrupt:  # one more, held off until the lines were shown: this one goes on anyway
                pass
            for job in jobs:
                if job.status in ("ok", "cut"):
                    results[job.call.id] = _keep(parent, job)
            parent._agent_results.update(results)
        failed = _verification_error(jobs)
        if failed is not None:  # a forged reply outranks the Ctrl-C: the exit code must say so
            raise failed from None
        raise
    except Exception as e:  # noqa: BLE001 - a bug on the main thread: every call still gets a clear result
        batch.cancel.set()
        _halt(parent, batch)
        detail = _scrubbed(f"{type(e).__name__}: {e}")[:300]
        parent.ui.error(f"Internal error while running the sub-agents ({detail}); they were stopped.")
        for job in jobs:
            if job.status not in ("ok", "cut"):
                job.status, job.text = "error", _failed(
                    f"shh-code hit an internal error while running the sub-agents ({detail}), so this one was "
                    "stopped", job.sub)
    finally:
        # what the sub-agents posted (a protected-change warning above all) is shown before the batch ends,
        # also on the way out of an error; a straggler's later alarm goes straight to the screen
        try:
            main.close()
        finally:  # a held Ctrl-C raised out of main.close() still takes the status rows away
            board.close()
    failed = _verification_error(jobs)
    refused = _refusal(jobs)
    _keep_stopped(parent, jobs, batch, failed)
    if failed is not None or refused is not None:
        # the run's hard stop (a forged reply) or the account's refusal ends the turn; what siblings had
        # finished, each reply verified, still goes into the history (Agent._pending_result)
        for job in jobs:
            if job.status in ("ok", "cut"):
                results[job.call.id] = _keep(parent, job)
            elif job.kept is not None:  # its result says it was kept, in place of "not run: ..."
                results[job.call.id] = ("error", job.text)
        parent._agent_results.update(results)
        raise failed if failed is not None else cast(ProviderRefusal, refused)
    if batch.denied is not None:  # the parent's turn ends too: Agent._run_*_turn skip the rest of the reply
        label, parent._denial = batch.denied
        parent.ui.warn(f"  [{label}] {_on_screen(next(j.text for j in jobs if j.label == label))}")
        for job in jobs:
            if job.label != label and job.status not in ("ok", "cut"):
                job.status, job.text = "error", f"stopped: {parent._denial_phrase()} in {label}"
    if main.errors:
        shown = _scrubbed(f"{type(main.errors[0]).__name__}: {main.errors[0]}")[:300]
        parent.ui.warn(f"  Part of the sub-agents' output could not be shown ({shown}); their results are unaffected.")
    for job in jobs:
        results[job.call.id] = _keep(parent, job)
    return results


KEPT_RESULT = ("stopped: {reason}. shh-code kept this sub-agent's conversation so the user can resume it later; its "
               "report (or, if the user drops it, its partial work) reaches you then. Don't start another sub-agent "
               "on the same task unless the user asks.")
# a sub-agent whose own request failed: its result keeps the partial work (the parent's turn goes on) and says this
KEPT_AFTER_FAILURE = ("\n\nshh-code kept this sub-agent's conversation, so the user can resume it at their next "
                      "message.")


def _keep_stopped(parent: Agent, jobs: list[Job], batch: Batch, failed: VerificationError | None) -> None:
    """Keep the sub-agents this batch stopped through no choice of the user's (kept.py): after a verification
    failure, every one that had started and not finished (the one whose reply failed, minus that reply, and its
    siblings); otherwise each whose own request failed. Not after Ctrl-C, a denial or a refusal by the provider."""
    from .kept import snapshot

    kept = getattr(parent, "kept", None)
    if kept is None or batch.user_cancel.is_set():
        return
    pushed: list = []
    new = []
    for job in jobs:
        if job.status in ("ok", "cut") or job.sub is None:
            continue
        if failed is not None:
            own = isinstance(job.error, VerificationError)
            reason = ("a reply of its failed verification and was discarded" if own
                      else "a sibling sub-agent's reply failed verification, so the batch was stopped")
            sibling = not own
        elif job.backend_failed:
            first = job.text.split("\n", 1)[0].removeprefix("failed: ").rstrip(".")
            reason, sibling = f"its request failed ({first})", False
        else:
            continue
        k = snapshot(job, reason, sibling=sibling, previous=job.resume)
        if k is None:
            continue
        job.kept = k
        new.append(k)
        pushed += kept.keep(k)
        job.status = "error"
        job.text = job.text + KEPT_AFTER_FAILURE if failed is None else KEPT_RESULT.format(reason=_scrubbed(reason))
    if pushed:
        parent.ui.warn(f"  Kept sub-agents are capped at {len(kept.items)}: dropped the oldest "
                       f"({', '.join(k.label for k in pushed)}).")
    if new and parent.permissions.interactive:
        names = ", ".join(k.label for k in new)
        them = "it" if len(new) == 1 else "them"
        parent.ui.info(f"  Kept {names}: stopped mid-task. Your next message asks whether to resume {them} "
                       f"(or see /agents).")
    if new and not parent.permissions.interactive:
        from .kept import no_terminal_text

        recorder = getattr(parent, "recorder", None)
        parent.ui.warn(no_terminal_text(new, incognito=recorder is None or bool(getattr(recorder, "incognito", True))))


def resume_kept(parent: Agent, items: list[KeptAgent]) -> list[tuple[KeptAgent, str, str]]:
    """Run kept sub-agents as one batch, each from its kept conversation; returns (kept, outcome, text) for each
    that ran, for the parent's note (kept.block). Those that finished or failed for good are dropped from
    parent.kept; one stopped again is kept again (its newer state); one that never started stays as it was.
    Raises like run_agents (VerificationError, ProviderRefusal, KeyboardInterrupt) after putting what finished
    first into parent.resumed_parts, so the caller can still hand it on."""
    jobs = []
    for k in items:
        call = ToolCall(AGENT_TOOL_NAME, {"description": k.description, "prompt": k.prompt, **k.settings},
                        id=f"resume-{k.id}")
        job = Job(call, k.kind, k.label, k.description, k.prompt, dict(k.settings), k.model or parent.model or "",
                  resume=k)
        if job.chosen:
            parent.usage.set_detail(job.label, job.chosen)
        parent.ui.tool(f"Agent [{job.display}] resuming: {k.description}")
        jobs.append(job)
    parts: list[tuple[KeptAgent, str, str]] = []
    parent.resumed_parts = parts
    batch = Batch()
    error: BaseException | None = None
    try:
        _run_batch(parent, jobs, {}, batch)
    except (VerificationError, ProviderRefusal) as e:  # Ctrl-C goes straight up: every one stays as it was kept
        error = e
    denied = batch.denied[0] if batch.denied is not None else None
    for job in jobs:
        k = cast(KeptAgent, job.resume)
        if job.kept is not None:
            parts.append((k, "stopped again; kept", job.text))
        elif job.status in ("ok", "cut"):
            status, text = _keep(parent, job)
            parent.kept.drop(k.id, "resumed")
            parts.append((k, "finished" if status == "ok" else "finished, report cut", escape_shh_tags(text)))
        elif job.sub is None or error is not None or (denied is not None and job.label != denied):
            # never started, or stopped by another's failure or denial: it stays as it was kept
            if not job.alarms:
                continue
            parts.append((k, "stopped; still kept as before", ""))  # its protected changes are told all the same
        else:
            parent.kept.drop(k.id, "resumed")
            parts.append((k, "stopped: the user denied a call" if job.status == "denied" else "failed",
                          escape_shh_tags(job.text)))
        if job.alarms:
            warning = ProtectedRecord(AGENT_TOOL_NAME, job.alarms, source=job.label).warning()
            parts[-1] = (k, parts[-1][1], parts[-1][2] + warning)
    if error is not None:
        raise error
    return parts


def _keep(parent: Agent, job: Job) -> tuple[str, str]:
    """Keep a sub-agent's report (for AgentResult and the turn's record); returns its call's result."""
    parent.keep_report(job.label, job.text)
    used = parent.usage.session(job.label)
    parent.subagent_reports.append({
        "label": job.label, "kind": job.kind, **{k: job.settings[k] for k in ("model", "effort") if k in job.settings},
        "description": job.description, "status": job.status,
        "report": job.text, "tokens_in": used.prompt, "tokens_out": used.completion})
    header = f"[note: {job.note}]\n\n" if job.note else ""
    return job.status, header + cap_report(job.text, job.label) + _changed_footer(job)


def _changed_footer(job: Job) -> str:
    """For a finished sub-agent that changed files: a line shh-code writes (not the sub-agent) naming them, so the
    parent's history records them and compaction's file ledger can list them. A failed one names them in its
    partial work already."""
    changed = list(dict.fromkeys(job.sub.files_changed)) if job.sub is not None else []
    if job.status not in ("ok", "cut") or not changed:
        return ""
    rest = f" and {len(changed) - PARTIAL_FILES} more" if len(changed) > PARTIAL_FILES else ""
    return _scrubbed(f"\n\n{SUB_CHANGED_HEAD}{', '.join(changed[:PARTIAL_FILES])}{rest}]")


@dataclass
class Batch:
    cancel: threading.Event = field(default_factory=threading.Event)       # stop every sub-agent
    user_cancel: threading.Event = field(default_factory=threading.Event)  # ... because of Ctrl-C
    threads: list[threading.Thread] = field(default_factory=list)
    backends: list[Backend] = field(default_factory=list)  # other models' backends the sub-agents use
    # (label, (tool, summary, by the user)) of the sub-agent whose tool call was denied: the batch stops
    denied: tuple[str, tuple[str, str, bool]] | None = None
    # set at the batch's first 429: from then on no new sub-agent starts until fewer than RATE_LIMITED_PARALLEL
    # are running
    rate_limited: threading.Event = field(default_factory=threading.Event)


def _halt(parent: Agent, batch: Batch, *, kill: bool = True) -> None:
    """Stop every sub-agent: cut its in-flight response, kill its running command, wait a bounded time.
    kill=False (after a denial): running commands are not killed but waited for (at most as long as a command
    may run, then they are killed after all); their results are not used. Ctrl-C during that wait raises
    KeyboardInterrupt, and the caller halts again with kill=True."""
    batch.cancel.set()
    idents = {t.ident for t in batch.threads if t.ident is not None}
    for backend in [parent.backend, *batch.backends]:
        backend.abort_requests(batch.threads)  # thread objects: a dead thread's ident may belong to another
    if not kill:
        if any(t.is_alive() for t in batch.threads):
            parent.ui.info("  Waiting for approved commands to finish; Ctrl-C kills them.")
        deadline = time.monotonic() + MAX_BASH_TIMEOUT + CANCEL_GRACE  # no command may run longer than that
        for t in batch.threads:
            while t.is_alive() and time.monotonic() < deadline:
                t.join(POLL)
        if not any(t.is_alive() for t in batch.threads):
            return
    kill_commands(idents)
    deadline = time.monotonic() + CANCEL_GRACE
    for t in batch.threads:
        t.join(max(0.0, deadline - time.monotonic()))


def _verification_error(jobs: list[Job]) -> VerificationError | None:
    return next((j.error for j in jobs if isinstance(j.error, VerificationError)), None)


def _refusal(jobs: list[Job]) -> ProviderRefusal | None:
    """The first account-wide provider refusal of the batch (the others, usually the same one, are not shown).
    A sub-agent still rate limited after its retries failed on its own and is not one of these."""
    return next((j.error for j in jobs if isinstance(j.error, ProviderRefusal) and j.error.kind != RATE_LIMIT), None)


def _work(job: Job, parent: Agent, board: StatusBoard, main: MainThread, batch: Batch) -> None:
    backend = parent.backend
    cancel = batch.cancel
    ui = SubUI(parent.ui, board, main, job.display, parent.verbose, key=job.label)
    ui.alarms = job.alarms
    board.set_backend(job.label, None)  # no claim about an enclave until it is known which one it talks to
    backend.bind_thread_status(ui.set_status)

    def note(text: str) -> None:  # a skipped enclave host: one dim line on the main thread, tagged
        main.post(lambda: parent.ui.note(f"[{job.display}] {text}"))

    backend.bind_thread_note(note)

    def on_retry(error: BackendError, delay: float, attempt: int) -> None:
        if isinstance(error, ProviderRefusal) and error.kind == RATE_LIMIT:
            batch.rate_limited.set()  # run_agents starts fewer sub-agents at once from now on

    backend.bind_thread_retry(on_retry)
    # a release or collateral question met by this sub-agent's (re-)attestation is put on the main thread like its
    # permission questions; with the batch stopped first it is a no (backends/tinfoil.py WithdrawnPolicy._put)
    policy = getattr(parent.backend, "withdrawn", None)
    if policy is not None and hasattr(policy, "bind_thread_hop"):
        def hop(question):
            def ask():
                with parent.ui.status.paused():
                    parent.ui.ensure_newline()
                    return question()
            return main.call(ask, None)

        policy.bind_thread_hop(hop)
    job.started = time.monotonic()
    sub = None
    failure = ""  # the class of the exception that ended it, for the lifecycle log
    sublog.log("start", job.label, kind=job.kind, model=job.model or None)
    try:
        if cancel.is_set():
            job.status, job.text = "error", "not run: the sub-agents were cancelled"
            return
        model = job.settings.get("model")
        if model and model != parent.model:
            if parent.sessions is None:  # check_settings only lets the parent's own model through then
                raise BackendError(f"no session pool to attest {model}")
            ui.set_status(ATTEST, model)
            try:
                # attests the enclave the first time in this run, reporting progress to this sub-agent's
                # status; that attestation is shown and recorded
                backend = parent.sessions.backend_for(model, on_new=lambda r: _attested(parent, job, main, r),
                                                      on_status=ui.set_status, on_note=note)
            except BackendError as e:
                job.status, job.text = "error", f"could not start a sub-agent on {model}: {model_text(e)}"
                return
            batch.backends.append(backend)
            backend.bind_thread_status(ui.set_status)
            backend.bind_thread_note(note)
            backend.bind_thread_retry(on_retry)
            # a re-attestation during the turn (after a dropped session, or with --reattest-every-request)
            # is recorded too, since the turn's audit only reads the main backend's latest attestation
            backend.bind_thread_attested(lambda r: _attested(parent, job, main, r, again=True))
        board.set_backend(job.label, backend)  # the row's claims come from this backend's own session
        sub = job.sub = SubAgent(parent, job.kind, job.label, ui, main, cancel, backend=backend,
                                 settings=job.settings, batch=batch)
        if job.resume is not None:
            restore_into(sub, job.resume)
            result = sub.resume_turn(job.resume.resume_note())
        else:
            result = sub.run_turn(job.prompt)
        if result.status == "backend_error" and not cancel.is_set():
            job.backend_failed = True  # its own request failed (ChecksUnavailable included): kept for resume
        job.status, job.text = _outcome(result, sub, ui)
        if result.status == "denied" and sub._denial is not None and not sub._denial_capped:
            batch.denied = batch.denied or (job.label, sub._denial)
            cancel.set()  # a denial ends the parent's turn: stop the siblings too
    except VerificationError as e:
        failure = type(e).__name__
        cancel.set()  # SubAgent already did this before unwinding; the whole turn ends
        job.status, job.text = "error", f"verification failed: {model_text(e)}"
        if not batch.user_cancel.is_set():  # after Ctrl-C cut the connection, a broken reply is expected
            job.error = e
    except ProviderRefusal as e:
        failure = type(e).__name__
        if e.kind == RATE_LIMIT:  # (from a tool's own request, e.g. the web reader) only this sub-agent fails
            job.status, job.text = "error", _failed(rate_limited_text(e), sub)
            return
        cancel.set()  # out of credit, key rejected: every sub-agent and the parent's turn stop
        job.status, job.text = "error", f"stopped: the provider refused the request ({e.kind})"
        if not batch.user_cancel.is_set():
            job.error = e
    except BackendError as e:  # a request of one of its tools failed: this sub-agent fails, the rest go on
        failure = type(e).__name__
        job.status, job.text = "error", _failed(model_text(e), sub)
        job.backend_failed = not cancel.is_set()
    except Exception as e:  # noqa: BLE001 - a bug in one sub-agent should not take the others down
        failure = type(e).__name__
        job.status, job.text = "error", _failed(f"the sub-agent crashed ({type(e).__name__}: {e})", sub)
        if not cancel.is_set():
            job.error = e
    finally:
        if policy is not None and hasattr(policy, "bind_thread_hop"):
            policy.bind_thread_hop(None)
        backend.bind_thread_status(None)
        backend.bind_thread_note(None)
        backend.bind_thread_attested(None)
        backend.bind_thread_retry(None)
        parent.backend.bind_thread_status(None)
        parent.backend.bind_thread_note(None)
        parent.backend.bind_thread_retry(None)
        board.remove(job.label)
        sublog.log("end", job.label, status=job.status, report_chars=len(job.text),
                   reasoning_only=REASONING_ONLY in job.text, error=failure or None,
                   seconds=round(time.monotonic() - job.started, 1))
        if job.error is None and not cancel.is_set():
            main.post(lambda: _show_done(parent, job, sub))


def _attested(parent: Agent, job: Job, main: MainThread, report, *, again: bool = False) -> None:
    """A sub-agent's model was attested (for the first time in this run, or again=True: once more during the
    sub-agent's run): record it for the turn's audit and show a one-line summary (every check with --verbose)
    on the main thread. With --reattest-every-request the repeats are recorded but only shown with --verbose."""
    from .recorder import attestation_facts

    facts = attestation_facts(report)
    parent.attested_log.append({**facts, "for": job.label})
    if again and parent.backend.reattest_every_request and not parent.verbose:
        return
    bits = [str(facts[k]) for k in ("platform",) if facts.get(k)]
    if facts.get("gpus") is not None:
        bits.append(f"{facts['gpus']} GPU{'' if facts['gpus'] == 1 else 's'}")
    bits += [f"{name} {facts[k]}" for k, name in (("release", "release"), ("enclave_host", "host")) if facts.get(k)]
    line = (f"✓ {'re-' if again else ''}attested {report.model}" + (f" ({', '.join(bits)})" if bits else "")
            + f" for {job.label}")
    if again and report.checks:  # a renewal looks like one: what passed and how long it took, as for the main agent
        line += f" · {sum(c.ok for c in report.checks)}/{len(report.checks)} checks"
        if getattr(report, "seconds", None) is not None:
            line += f" · {report.seconds:.1f}s"
        if getattr(report, "reused", None):
            line += f" · reused {', '.join(report.reused)}"

    if facts.get("withdrawn"):  # a withdrawn release the user chose to keep: yellow, with the detail
        line += f" · withdrawn release: {facts['withdrawn']}"
    elif facts.get("release_grace"):  # an older release still listed: fully verified, noted in the dim line
        line += f" · {facts['release_grace']}"

    def show() -> None:
        if facts.get("withdrawn"):
            parent.ui.line(f"  {line}", "yellow")
        else:
            parent.ui.info(f"  {line}")
        if parent.verbose:
            for c in report.checks:
                text = c.name + (f": {c.detail}" if c.detail else "")
                parent.ui.check(c.ok, text, tone=check_tone(c))

    main.post(show)


def _outcome(result: TurnResult, sub: SubAgent, ui: SubUI) -> tuple[str, str]:
    """(status, text) of a sub-agent's run: "ok" (finished), "cut" (its report still hit max_tokens after the
    continuations and ends with CUT_MARK), "denied", or "error" with the reason and its partial work."""
    if result.status == "done":
        text = result.text.strip()
        if text:
            return ("cut" if result.cut else "ok"), text
        report, from_reasoning = sub.ask_for_report("you ended without writing a final report")
        if not report:
            return "error", _failed("it ended without writing a report, also when asked once more for one", sub,
                                    unfinished=False)
        if from_reasoning:
            return "ok", f"{REASONING_ONLY}\n\n{_scrubbed(report)}"
        return ("cut" if sub.last_reply_cut else "ok"), report
    if result.status == "denied" and sub._denial_capped:  # this sub-agent alone; its siblings go on
        return "error", _failed(f"{sub._denial_phrase()}, so it was stopped before it could ask again", sub)
    if result.status == "denied":
        return "denied", f"stopped: {sub._denial_phrase()} ({sub._denial[1] if sub._denial else result.tool})"
    if result.status == "max_iterations":
        head = f"stopped at turn limit: the sub-agent used all {sub.max_iterations} turns without finishing."
        report, from_reasoning = sub.ask_for_report(f"you have used all {sub.max_iterations} rounds of tool calls "
                                                    "this task allows")
        if report:
            body = f"{REASONING_ONLY}\n\n{_scrubbed(report)}" if from_reasoning else report
            return "error", f"{head} Its report when asked for one:\n{body}" + _partial_files(sub)
        return "error", f"{head} Its last message:\n{result.text.strip() or '(none)'}" + _partial_files(sub)
    if result.status == "cancelled":
        return "error", "cancelled before the sub-agent finished"
    if result.status == "malformed":
        return "error", _failed("it kept sending tool calls that could not be parsed", sub)
    reason = result.reason or ui.last_error or result.status
    return "error", _failed(reason, sub)


def _failed(reason: str, sub: SubAgent | None, *, unfinished: bool = True) -> str:
    """'failed: <reason>' and what the sub-agent had done (partial_work), so the parent can hand the rest on."""
    reason = _scrubbed(" ".join(reason.split())).rstrip(".")
    return f"failed: {reason}." + (partial_work(sub, unfinished=unfinished) if sub is not None else "")


def partial_work(sub: SubAgent, *, unfinished: bool = True) -> str:
    """What a sub-agent that failed had got done, for its parent: its last text (the first PARTIAL_TEXT_CHARS),
    the files it read and changed and the tools it used. "" when it had done nothing. unfinished=False: it may well
    have done the task and only the report is missing, so the parent is told to check rather than redo it."""
    last = sub.partial_text.strip()
    if not last:
        last = next((str(m.get("content") or "").strip() for m in reversed(sub.history[1:])
                     if m.get("role") == "assistant" and str(m.get("content") or "").strip()), "")
    out = ""
    if last:
        last = _scrubbed(last)
        cut = len(last) - PARTIAL_TEXT_CHARS
        more = f"\n[... {cut} more chars not shown]" if cut > 0 else ""
        out += f"\n\nIts last text before it stopped:\n{last[:PARTIAL_TEXT_CHARS]}{more}"
    out += _partial_files(sub)
    if out and unfinished:
        out += "\n\nHand the unfinished part to a new sub-agent with a narrower task, or do it yourself."
    elif out:
        out += ("\n\nIts work may be complete: check the files it changed before redoing anything; the missing "
                "report is not a sign that the tool is broken.")
    return out


def _partial_files(sub: SubAgent) -> str:
    """'Files read: a.py, b.py' and 'Tools used: Read x3, Grep x1' lines ("" when it ran no tools)."""
    if not sub.calls_made:
        return ""
    files = list(dict.fromkeys(sub.files_read))  # only Reads that returned ok (SubAgent._note_read)
    counts: dict[str, int] = {}
    for name, _args in sub.calls_made:
        counts[name] = counts.get(name, 0) + 1
    out = ""
    if files:
        rest = f" and {len(files) - PARTIAL_FILES} more" if len(files) > PARTIAL_FILES else ""
        out += _scrubbed(f"\nFiles read: {', '.join(files[:PARTIAL_FILES])}{rest}")
    changed = list(dict.fromkeys(sub.files_changed))
    if changed:
        rest = f" and {len(changed) - PARTIAL_FILES} more" if len(changed) > PARTIAL_FILES else ""
        out += _scrubbed(f"\nFiles changed: {', '.join(changed[:PARTIAL_FILES])}{rest}")
    out += "\nTools used: " + ", ".join(f"{n} x{c}" for n, c in counts.items())
    return "\n" + out


def _scrubbed(text: str) -> str:
    """Model-chosen text (a path, its last words) as a tool result carries it: escape sequences dropped, any
    loaded key taken out, shh-code's own tags defused."""
    return escape_shh_tags(redact(plain_text(text)))


def _on_screen(text: str) -> str:
    """A sub-agent's result as the user sees it: the model reads "stopped: the user denied Write", the user
    "stopped: you denied Write"."""
    if not text.startswith("stopped: the user denied "):
        return text
    return "stopped: you denied " + text[len("stopped: the user denied "):]


def _show_done(parent: Agent, job: Job, sub: SubAgent | None) -> None:
    # how many replies this sub-agent got through, from the turn's verification log (each one strictly verified
    # on whichever backend it ran, or the turn would have stopped)
    entries = [e for e in list(parent.verification_log) if e.get("agent") == job.label]
    n = len(entries)
    replies = f"{n} repl{'y' if n == 1 else 'ies'}"
    if n:  # no clause for a sub-agent that got no reply through
        replies += ", each verified ✓ (strict)"
    state = {"ok": "finished", "cut": "finished, report cut at max_tokens", "error": "failed"}.get(job.status,
                                                                                                "stopped")
    used = parent.usage.session(job.label)
    tokens = f" · {used.summary('').strip()}" if used.requests else ""
    parent.ui.info(f"  [{job.display}] {state} in {fmt_secs(time.monotonic() - job.started)} · {replies}{tokens}")
    parent._show_result(job.status in ("ok", "cut"), _on_screen(job.text))

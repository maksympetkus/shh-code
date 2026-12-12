"""The agent loop: send history, stream the verified reply, run tool calls, repeat.

Tool calls are only acted on after the backend's stream has been fully consumed
without a VerificationError, because the backend checks the response signature
(or, on Tinfoil, the end of the authenticated stream) after the last chunk. Anything
shown on screen before that is provisional, and a failed verification discards the
whole reply.

Backends with native tool calling (Tinfoil) get the tool schemas through the API and
return structured calls; results go back as role "tool" messages. A backend without native tools would use
the emulated <tool_call> text format described in the system prompt.

How a turn ends (TurnResult.status):

  done                 the model answered without a tool call. An answer that hit max_tokens (finish_reason
                       "length") was asked to go on first (MAX_CONTINUATIONS); one still cut after that ends
                       with CUT_MARK and TurnResult.cut is set
  cut                  the reply hit max_tokens with nothing usable: it spent the cap on reasoning, or was cut
                       inside a tool call (which is not run); TurnResult.reason says which
  denied               a gated tool call was denied with "stop" (or Esc, or because there was no one to ask and no
                       --yes, or --allow-bash for Bash), or DENIAL_CAP calls were refused in the turn; TurnResult.tool
                       names the last one. The denied call and every call after it get a result saying so, and no
                       further request is made: the user decides how to go on. A "stop" inside a sub-agent ends that
                       sub-agent, its siblings and the parent's turn the same way. A non-interactive run ends with
                       exit code PERMISSION_EXIT. The user's "no, another way" is not an end: the model is told to go
                       on without that call (Agent._denied).
  cancelled            Ctrl-C (also at a permission prompt) or the batch was stopped
  verification_failed  a reply (or a sub-agent's reply) failed verification: a hard stop for the turn and its
                       sub-agents, the session is dropped
  backend_error        the request failed. A TransportError (a busy front end, the network) only ends up here
                       after the backend's retries; TurnResult.dropped when the connection broke mid-reply
  provider_refused     the provider turned the request down (out of credit, API key rejected, or still rate
                       limited after the backend's retries: backends.base.ProviderRefusal). It ends the turn,
                       sub-agents included, without telling the model; the user gets one message for the
                       turn (refusal.py), after the session was saved. A -p run ends with EXIT_REFUSED. A
                       sub-agent still rate limited fails on its own instead (subagent.py).
  max_iterations       --max-turns rounds of tool calls were used up
  malformed            the model kept sending tool calls that could not be parsed

After "denied" and "cancelled" the history ends with a short assistant note ("[interrupted by user]" or
"[stopped: ...]") and every tool call has a result, so the next user message (or a resumed session) starts
from a well-formed conversation and the model does not pick up the stale request on its own.
"""
from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, Any

from . import escwatch, historysearch, jsondepth, scope as _scope
from .activity import fold_ascii
from .askuser import (
    ASK_USER_NAME,
    ASK_USER_TOOL,
    NO_TERMINAL as ASK_NO_TERMINAL,
    NOT_ALONE as ASK_NOT_ALONE,
    SUB_AGENT as ASK_SUB_AGENT,
    answer_text,
    parse_ask,
)
from .attestation import configpolicy
from .attestation.tinfoil import LAYOUT_UNSUPPORTED
from .backends.base import (
    CONNECTION_DROPPED,
    IDLE,
    MAX_ATTEMPTS,
    RATE_LIMIT,
    RETRY_DELAYS,
    THINK,
    TOOL,
    WAIT,
    WRITE,
    AttestationReport,
    Backend,
    BackendError,
    ChecksUnavailable,
    ConnectionDropped,
    EnclaveUnreachable,
    ProviderRefusal,
    Renewal,
    ResponseVerification,
    TransportError,
    VerificationError,
    jittered,
)
from .backends.sampling import SamplingError, check_effort, reasoning_params
from .batchbox import STEP_NOT_RUN, BatchBox, start_line
from .instructions import INSTRUCTION_WARNING, InstructionTree, is_instruction_file
from .kept import KeptAgents, offer as kept_offer
from .memory import TOOL_NAMES as MEMORY_TOOL_NAMES, WRITE_TOOLS as MEMORY_WRITE_TOOLS, CommittedInterrupt
from .permissions import APPROVED_BY_USER, GATED_TOOLS, USER_DENIED, USER_REFUSALS, Permissions
from .preview import (
    MAX_STYLED_CHARS,
    TRIMMED,
    EditParts,
    StyledDetail,
    edit_parts,
    edit_preview_styled,
    path_trimmed,
    plain_write_detail,
    shell_like,
    styling_for as preview_styling,
    terminal_width as preview_terminal_width,
    whitespace_note,
    write_preview,
)
from .prompt import CHAT_TOOL_NAMES, build_chat_system_prompt, build_system_prompt, first_turn_context
from .safetools import SAFE_TOOLS, TodoList, clean_todo_text, make_todo_tool
from .sandbox import ProtectedChange, in_git_dir as _sandbox_in_git_dir
from .timing import ReplyTiming, TurnTiming, fmt_secs, tool_suffix
from .todoview import checklist, doing, status_variants, todo_calls
from .toolcalls import (
    FORMAT_REMINDER,
    UPDATE_DESCRIPTION,
    UPDATE_PARAM,
    ParseResult,
    StreamFilter,
    ToolCall,
    parse_tool_calls,
    split_update,
    summarize_call,
)
from .tools import (
    AGENT_TOOL as _BASE_AGENT_TOOL,
    AGENT_TOOL_NAME,
    MAX_STEPS,
    STEP_NETWORK_MISSING,
    STEPS_TOOL,
    STEPS_TOOL_NAME,
    TOOLS,
    Param,
    SecretWordMemory,
    Tool,
    ToolError,
    agent_tool_without_bash,
    bash_mode,
    bash_tool_for,
    clean_path,
    dedupe_changes,
    diff_lines,
    edit_preview,
    edited_texts,
    escape_note_tag,
    escape_shh_tags,
    first_line,
    network_decision_missing,
    note_block,
    plain_text,
    prematch_error,
    protected_alarm_lines,
    protected_warning,
    redact,
    run_tool,
    safe_text,
)
from .ui import UI, Bold, Marked, emph, sanitize_line
from .usage import ESTIMATED, MAIN, SEP, CostMark, UsageTracker, approx_tokens
from .web.webtools import (
    MEMORY_AFTER_WEB,
    WEB_RESULT_OPEN,
    WEB_TOOL_NAMES,
    WEB_TOOLS,
    WebDenied,
    memory_intent,
    run_web_call,
)

if TYPE_CHECKING:
    from .backends.pool import ModelSessions
    from .compaction import CompactResult
    from .memory import Memory
    from .web.webtools import WebAccess

# Exit code of a non-interactive run (-p) whose turn ended because a gated tool call was denied: there was
# no terminal to ask on and --yes (for Bash, --allow-bash) was not given (TurnResult status "denied").
PERMISSION_EXIT = 4

# How many calls one agent (the main agent, or each sub-agent on its own) may have refused in one turn before it
# is stopped: the user's "no, another way" answers plus repeats of a refused call that were refused unasked. Three
# leaves room for one honest attempt at another route after a no, and a second one after that, while a model that
# keeps asking for what the user turned down is stopped before the user has to say no a fourth time. One is the
# old behaviour (any no stops), and five or more lets a looping model put a long run of questions to the user.
DENIAL_CAP = 3
# The result of a call the user refused with "no, another way" (permissions.USER_DENIED), in our own words
ANOTHER_WAY = ("The user refused this {tool} call. Do not try it again, and do not get the same access by another "
               "route (another tool, a shell command, a different path to the same data, or a sub-agent). Carry on "
               "with the task another way; if it cannot be done without this, stop and tell the user what you "
               "needed and why.")
REPEAT_REFUSED = ("{tool} was refused without asking: the user already refused the same call (the same tool and the "
                  "same path or command) earlier in this turn. Do not try it again or reach it by another route; "
                  "carry on another way, or stop and tell the user what you needed and why.")
CAP_NOTE = " That makes {n} refused calls in this turn, so you are stopped here."
INTERRUPTED = "[interrupted by user]"  # assistant note after a cancelled turn (recorder.INTERRUPTED is the same)

MAX_REPAIRS = 2  # malformed tool calls in a row before a turn is stopped (a parse loop, not a long task)
PREVIEW_LINES = 4
ERROR_LINE_MAX = 2000  # a failed call's line is wrapped, not cut, up to this length (a refusal is far shorter)
MAX_DEPTH = 1  # the main agent can start sub-agents; sub-agents cannot
MAX_TOOL_THREADS = 8  # no-prompt tool calls of one reply run concurrently on at most this many threads
COMPACT_RETRY_GROWTH = 0.1  # after an auto-compaction that could not help: wait for this share of the window
# every tool except Agent; the TodoWrite entry is replaced per agent so each has its own list
BASE_TOOLS: dict[str, Tool] = {**TOOLS, **SAFE_TOOLS}
MAX_REPORT_CHARS = 32_000  # of a sub-agent's report in the parent's tool result; AgentResult reads the rest
MAX_KEPT_REPORTS = 50
AGENT_RESULT_NAME = "AgentResult"
_AGENT_LABEL_RE = re.compile(r'AgentResult\(id="([a-z]+#\d+)"')  # a truncation note's label (subagent.cap_report)


def make_agent_result_tool(reports: dict[str, str]) -> Tool:
    """AgentResult: read-only access to the full reports of this agent's sub-agents (kept in memory)."""

    def run(args: dict, cwd: Path) -> str:
        rid = args.get("id")
        if not isinstance(rid, str) or rid not in reports:
            raise ToolError(f"no sub-agent report with id {rid!r}; known ids: {', '.join(reports) or 'none yet'}")
        offset, limit = args.get("offset", 0), args.get("limit", MAX_REPORT_CHARS)
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in (offset, limit)):
            raise ToolError("offset and limit must be integers")
        text = reports[rid]
        start = max(0, min(offset, len(text)))
        end = min(len(text), start + max(1, min(limit, MAX_REPORT_CHARS)))
        more = f'; call AgentResult(id="{rid}", offset={end}) for the rest' if end < len(text) else ""
        return f"{text[start:end]}\n\n[chars {start}–{end} of {len(text)}{more}]"

    return Tool(
        AGENT_RESULT_NAME,
        "Read a sub-agent's full report when the one you got from Agent was truncated. id is the sub-agent's "
        "label from the truncation note (e.g. explore#1); read from offset onwards.",
        [Param("id", "string", "the sub-agent's label, e.g. general#2"),
         Param("offset", "integer", "first character to return (default 0)", False),
         Param("limit", "integer", f"characters to return (default and max {MAX_REPORT_CHARS})", False)],
        run, summary_keys=("id",))


# The Agent tool with the per-call model and sampling settings the parent may choose for a sub-agent
AGENT_TOOL = replace(_BASE_AGENT_TOOL, params=[*_BASE_AGENT_TOOL.params,
    Param("model", "string", "model for the sub-agent (default: yours)", False),
    Param("effort", "string", "reasoning effort: low, medium, high or off (default: the model's)", False),
    Param("temperature", "number", "sampling temperature, 0 to 2 (default: the model's)", False),
    Param("top_p", "number", "nucleus sampling, above 0 and at most 1 (default: the model's)", False),
    Param("max_tokens", "integer", "cap on each reply's tokens; includes reasoning; leave unset unless you need a "
                                   "cap (default: yours)", False)])

PARENT_TOOLS: dict[str, Tool] = {**BASE_TOOLS, AGENT_TOOL_NAME: AGENT_TOOL,
                                 AGENT_RESULT_NAME: make_agent_result_tool({}),  # rebound per agent
                                 ASK_USER_NAME: ASK_USER_TOOL}  # the main agent only (askuser.py)
TODO_TOOL_NAME = "TodoWrite"
CODE, CHAT = "code", "chat"
MODES = (CODE, CHAT)
# chat mode: pure, no-prompt tools only (the memory tools are added per agent); no files, shell, Git or Agent
CHAT_TOOLS: dict[str, Tool] = {n: SAFE_TOOLS[n] for n in CHAT_TOOL_NAMES}
MAX_KEPT_TODO_LISTS = 10  # finished sub-agents whose todo lists /todos still shows
NO_NESTING = "sub-agents cannot start sub-agents; do the work yourself with the tools you have"
# turn endings that stop the reply being spoken and drop what is queued
SILENCING = frozenset({"cancelled", "verification_failed", "backend_error", "provider_refused", "cut"})
# A reply that stops because it hit max_tokens (finish_reason "length"): a final answer is asked to go on up to
# MAX_CONTINUATIONS times, each with CONTINUE_PROMPT, and if it is still cut after that it ends with CUT_MARK
MAX_CONTINUATIONS = 2
CONTINUE_PROMPT = ("[shh-code: your reply hit the max_tokens limit and was cut off. Continue exactly where you "
                   "stopped, mid-sentence if need be. Do not repeat anything you already wrote and do not "
                   "start over.]")
CUT_MARK = "[cut: the reply hit max_tokens]"
CUT_IN_CALL = "the reply hit max_tokens in the middle of a tool call, so the call was not run"
CUT_IN_REASONING = "reasoning used up max_tokens before any answer was written"

# What the user is told when a reply fails verification. The first part is printed where it happens (in red,
# by Agent._verification_failed or compaction); the REPL adds VERIFICATION_NEXT, which -p has no use for.
DISCARDED = "it was discarded and nothing it asked for was run"
SUB_SUMMARY = "a sub-agent's conversation summary"  # what failed when a sub-agent's auto-compaction did
# what the REPL adds instead of VERIFICATION_NEXT when the connection dropped (no doubt about the enclave)
DROP_NEXT = "Nothing from it was used. Send your message again to retry; the enclave's attestation still holds."
# what the REPL adds when no enclave host could be reached (backends.base.EnclaveUnreachable)
UNREACHABLE_NEXT = ("Nothing was sent. Your next message tries every enclave host again, from scratch, "
                    "before it goes out.")
VERIFICATION_NEXT = ("Your next message will verify the enclave again from scratch before anything is sent. "
                     "If this keeps happening, stop and run /attest.")
# what the REPL adds instead when the config policy met a setting it does not know (policy_outdated)
OUTDATED_NEXT = "Other models may still work: /model switches."


def verification_failed_text(reason: str = "", *, utf8: bool = True, what: str = "that reply",
                             outcome: str = DISCARDED) -> str:
    """'⚠ shh couldn't confirm that reply came from the verified enclave (<reason>), so <outcome>.' The
    parenthesis names the failed check and is left out when there is no reason; '!' replaces '⚠' when the
    terminal does not take UTF-8."""
    reason = " ".join(reason.split()).rstrip(".")
    sign = "⚠" if utf8 else "!"
    if policy_outdated(reason):  # not a doubt about the enclave: a release this version can't judge yet
        plain = reason[reason.index(configpolicy.OUTDATED):]
        stopped = ", and this turn was stopped" if outcome.endswith("this turn was stopped") else ""
        return f"{sign} {plain[:1].upper()}{plain[1:]}. Nothing was sent to that enclave{stopped}."
    if layout_unsupported(reason):  # no host it can verify, rather than a doubt about one: said as it is
        plain = reason[reason.index("every "):] if "every " in reason else reason
        where = (what[len("a reply "):] if what.startswith("a reply ") else
                 "" if what == "that reply" else f"while getting {what}")
        stopped = " This turn was stopped." if outcome.endswith("this turn was stopped") else ""
        return f"{sign} {plain[:1].upper()}{plain[1:]}.{f' (This happened {where}.)' if where else ''}{stopped}"
    why = f" ({reason})" if reason else ""
    return f"{sign} shh couldn't confirm {what} came from the verified enclave{why}, so {outcome}."


def layout_unsupported(reason: object) -> bool:
    """Whether a verification failure is that no host could be used because they are on an attestation layout
    this version can't verify yet (attestation.tinfoil.LAYOUT_UNSUPPORTED): the remedy is a newer shh-code or
    another model, not /attest."""
    return LAYOUT_UNSUPPORTED in str(reason)


def policy_outdated(reason: object) -> bool:
    """Whether a verification failure is the config policy meeting a setting it has not reviewed yet
    (configpolicy.OUTDATED): the remedy is updating shh-code, not /attest."""
    return configpolicy.OUTDATED in str(reason)


@dataclass
class ProtectedRecord:
    """The protected changes (sandbox.ProtectedChange) behind one tool call of this turn, kept as data from the
    moment the scan found them until the call's result is in the history: the warning the model gets is made
    from them when the result goes in (Agent._with_warning), never looked for in the result text, so nothing a
    command prints or a model writes can stand in for it or push it out. For an Agent call, `changes` is its
    sub-agent's own list (subagent.Job.alarms), filled while it runs, and `source` its label."""
    name: str
    changes: list = field(default_factory=list)
    source: str = ""
    result: tuple[str, str] | None = None  # (status, text) the call amounts to so far, without the warning
    committed: bool = False  # the result, warning included, is in the history
    told: int = 0  # how many of `changes` that warning covered: a sub-agent that outlives its batch can add more

    def warning(self) -> str:
        """The warning for the changes so far ("" for none), with shh-code's own tags defused: a path is the
        command's choice, and this text goes in after the result's own escaping (Agent._with_instructions)."""

        snapshot = list(self.changes)
        self.told = len(snapshot)
        changes = dedupe_changes(snapshot)
        if not changes:
            return ""
        if self.source:
            return escape_shh_tags(f"\n\n[shh-code, from {self.source}'s Bash calls:]" + protected_warning(changes))
        return escape_shh_tags(protected_warning(changes))

    def late_warning(self) -> str:
        """The warning for changes that came in after the result went into the history ("" for none), as a note
        of its own; each change is told once."""

        snapshot = list(self.changes)
        if not self.committed or len(snapshot) <= self.told:
            return ""
        earlier = set(snapshot[:self.told])
        new = [c for c in dedupe_changes(snapshot[self.told:]) if c not in earlier]
        self.told = len(snapshot)
        if not new:
            return ""
        who = f"{self.source}'s Bash calls" if self.source else "a Bash call"
        return escape_shh_tags(f"[shh-code: {who} changed more files after the call's result went in:]"
                               + protected_warning(new))


@dataclass
class TurnResult:
    # done | denied | cancelled | verification_failed | backend_error | provider_refused | max_iterations | malformed
    # (see the module docstring)
    status: str
    text: str = ""
    tool: str = ""  # status "denied": the tool whose call was denied
    dropped: bool = False  # status "backend_error": it was the connection dropping mid-reply
    # status "done": the final answer still hit max_tokens after the continuations and ends with CUT_MARK;
    # status "cut": nothing usable came (CUT_IN_CALL, CUT_IN_REASONING), `reason` says which
    cut: bool = False
    reason: str = ""
    outdated: bool = False  # status "verification_failed": the config policy does not know a setting yet, or
    # every host is on an attestation layout this version can't verify yet
    unreachable: bool = False  # status "backend_error": no enclave host could be reached (EnclaveUnreachable)

    @property
    def ok(self) -> bool:
        return self.status == "done"


# the turn's verification line; every reply has passed strict verification by then (an unbound one is rejected)
VERIFIED_HEAD = "✓ verified"
# the same, in yellow, when an enclave behind a reply runs a withdrawn release the user chose to keep
# (attestation/tinfoil.py). An older release that is still listed is fully verified: the line stays green and
# says so in its dim part. /attest and /audit say which release
WITHDRAWN_HEAD = "✓ verified (withdrawn release)"
OLDER_NOTE = "older release, still listed"


def strict_reply(v) -> bool:
    """Whether a reply passed strict verification: its bytes were bound to the attested key. The agent rejects
    any reply that was not, so for an accepted reply this is always True; it is recorded per reply all the same."""
    return getattr(v, "byte_binding_ok", None) is True


# the network question: what the command gets besides the internet. On Linux the command then shares the host's
# network namespace, so abstract unix sockets (the X server's, often the D-Bus session bus) are reachable again,
# and bubblewrap cannot hide those; through them a command can start programs outside the sandbox.
# It is shown above the question (our own words, the key ones bold on a terminal; the question line itself is
# written by input() and stays plain).
_NETWORK_WARNING_LINUX = emph("  This command will have ", Bold("network access"), ": it could send out anything "
                              "it can read, and reach local services on abstract sockets (the X server, the D-Bus "
                              "session bus) that can ", Bold("start programs outside the sandbox"), ".")
_NETWORK_WARNING_MAC = emph("  This command will have ", Bold("network access"), ": it could send out anything it "
                            "can read, and reach services listening on this machine's localhost.")
NETWORK_QUESTION = "Allow network access?"


def _joined(lines: list[str]) -> list[str]:
    """`lines` with newlines between them, as parts for ui.emph."""
    out: list[str] = []
    for i, ln in enumerate(lines):
        out += ([Marked("\n")] if i else []) + [ln]
    return out


class Agent:
    def __init__(self, backend: Backend, permissions: Permissions, ui: UI | None = None, *,
                 cwd: str | Path | None = None, tools: dict[str, Tool] | None = None,
                 max_tokens: int | None = None, show_reasoning: bool = False,
                 signing_address: str = "", max_iterations: int | None = None,
                 max_repairs: int = MAX_REPAIRS, max_agent_turns: int | None = None,
                 verbose: bool = False, depth: int = 0, usage: UsageTracker | None = None,
                 sessions: ModelSessions | None = None, project_instructions: str | None = None,
                 effort: str | None = None, compact_threshold: float = 0.8,
                 on_compaction: Callable[[dict], None] | None = None, memory: Memory | None = None,
                 mode: str = CODE, web: WebAccess | None = None, lazy_instructions: Any = None,
                 steps: bool = False, history_search: bool = False) -> None:
        self.backend = backend
        # SearchHistory (historysearch.py) over this agent's own conversation (settings "history_search")
        self.history_search = history_search
        self.archive: list[dict] = []  # the messages compactions replaced, oldest first
        # the Steps tool (ordered steps that stop at the first failure) is offered in code mode (settings "steps")
        self.steps = steps
        # one attested backend per model for the run (/model, sub-agents on another model); None: this one only
        self.sessions = sessions
        self._model = _model_of(backend, sessions)
        self.effort = check_effort(effort)
        self.temperature: float | None = None  # sampling overrides; None = the model's default
        self.top_p: float | None = None
        self.project_instructions = project_instructions  # AGENTS.md text for the <context> block
        # instructions.InstructionTree: the startup snapshot of the instruction files below the working directory,
        # which file tools load into this conversation as they reach them (None: none, as in chat mode)
        self.lazy_instructions = lazy_instructions
        # lazy loads of this turn, sub-agents' included (shared with them): {"agent", "files", "tool"}; the turn's
        # audit record lists them
        self.instructions_log: list[dict] = []
        self.compact_threshold = compact_threshold  # auto-compact above this share of the context window
        self.on_compaction = on_compaction  # called with the recorder's info after a compaction (main agent)
        # after an auto-compaction that failed or could not get under the threshold: the context size it must
        # pass before the next attempt (so it is not retried before every request)
        self._compact_retry_at: int | None = None
        # True while that size is still based on the estimate made right after the compaction: the next reply's
        # server-reported prompt count replaces it (see _record_usage)
        self._compact_retry_estimated = False
        # the last attempt was skipped as too short: it is tried again as soon as there is something to cut,
        # however little the context has grown (a few big tool results can fill it in one or two turns)
        self._compact_retry_short = False
        self.switch_attested = True  # whether the last switch_model() attested (False: it reused a live session)
        self.window: int | None = None  # this agent's context window if it differs from usage.window
        self.permissions = permissions
        self.ui = ui or UI()
        self.cwd = Path(cwd) if cwd is not None else Path.cwd()
        # where the file tools may go (scope.py): the Permissions' scope, shared with sub-agents; a session
        # started without one gets the working directory alone
        if getattr(permissions, "scope", None) is None:
            permissions.scope = _scope.Scope([self.cwd])
        self.scope: _scope.Scope = permissions.scope
        # the Bash sandbox settings (sandbox.py), shared the same way; the default runs Bash sandboxed
        if getattr(permissions, "bash_sandbox", None) is None:
            from .sandbox import BashSandbox

            permissions.bash_sandbox = BashSandbox()
        self.depth = depth
        # messages the user typed while this turn runs (msgqueue.py): set by the interactive REPL on the main
        # agent only; returns the queued plain messages, taking them off the queue. None: -p, pipes, sub-agents
        self.queued: Callable[[], list[str]] | None = None
        if mode not in MODES:
            raise ValueError(f"mode must be one of {', '.join(MODES)}")
        self.mode = mode
        # full reports of this agent's sub-agents, by label, for AgentResult
        self.agent_reports: dict[str, str] = {}
        # this agent's own todo list behind the same TodoWrite schema (so the prompt prefix stays shared)
        self.todos = TodoList()
        self.sub_todos: dict[str, TodoList] = {}  # label -> todo list of a sub-agent of this agent
        self._todos_shown: tuple | None = None  # the list as the checklist last printed it (todoview.checklist)
        self._turn_calls = 0  # tool calls of the current turn, TodoWrite not counted (the status line)
        self._last_doing = ""  # "editing parser.py": the last of them, for the status line without a todo list
        # TodoWrite calls so far, and how many of them came in a reply with no other call (a turn of their own)
        self.todo_stats = {"updates": 0, "alone": 0}
        self.memory = memory
        # web access (web/webtools.py): None, or the run's WebAccess shared with sub-agents; its tools are only
        # registered when it was enabled at startup
        self.web = web
        # True once a web result has entered this conversation (or a sub-agent's): memory writes then need the
        # user's own request in the latest message. Kept with the session (its audit records) for resume.
        self.web_tainted = False
        self.parent_agent: Agent | None = None  # set on sub-agents: their web use taints the parent
        self.web_log: list[dict] = []  # web calls of this turn, sub-agents' included (shared with them)
        self._turn_text: str | None = None  # the user's message of the current turn (main agent)
        self.tools = self._make_tools(tools)
        self.max_tokens = max_tokens
        self.show_reasoning = show_reasoning
        self.signing_address = signing_address
        # rounds of tool calls per turn (None: no limit; the turn ends when the model stops calling tools)
        self.max_iterations = max_iterations
        self.max_repairs = max_repairs
        self.max_agent_turns = max_agent_turns  # the same limit for this agent's sub-agents
        self.verbose = verbose
        # token accounting, shared with sub-agents (they pass the parent's tracker and their own label)
        self.usage = usage or UsageTracker()
        self.label = MAIN
        self._call_counter = 0
        self._agent_seq = 0  # numbers sub-agents for their labels (explore#1, general#2, ...)
        self._agent_results: dict[str, tuple[str, str]] = {}
        self._agents_started: set[str] = set()  # Agent call ids of this turn whose sub-agent was started
        self._protected: dict[str, ProtectedRecord] = {}  # call id -> its protected changes in this turn
        self.responses_verified = 0
        # (tool, summary, by the user) of the call denied in this turn; once set, nothing more runs
        self._denial: tuple[str, str, bool] | None = None
        self._refusals = 0  # calls refused in this turn that the agent went on after (DENIAL_CAP)
        self._denial_capped = False  # _denial was set because _refusals reached DENIAL_CAP
        # (tool, real paths or command) of every call the user refused in this turn with "no, another way"; a
        # repeat is refused unasked (_call_key). Sub-agents share their parent's set (subagent.SubAgent).
        self.refused_calls: set[tuple] = set()
        # set on sub-agents: stop at the next step once the event is set, and let a VerificationError
        # propagate to the parent instead of handling it here
        self.cancel: threading.Event | None = None
        self.raise_verification = False
        # the ProviderRefusal that ended this turn (status "provider_refused"), for its one message
        self.refusal: ProviderRefusal | None = None
        self.cancel_noticed = False  # this turn has said on screen that it was stopped (cli._turn)
        self.oneshot = False  # a -p run: the refusal message says how to go on from the shell, not the REPL
        self.native = bool(getattr(backend, "native_tools", False))
        self._native_calls: list[dict] = []
        self._continuing = False  # asking a cut reply to go on: no auto-compaction in between (_continue_cut)
        self._failed_sends = 0  # sends of the current reply that failed so far (_stream_retrying)
        self.last_reply_cut = False  # the last reply still hit max_tokens after the continuations
        self.partial_text = ""  # the text of a reply that was cut and could not be finished (for partial work)
        # the reasoning of the last verified reply (a sub-agent whose answer came only as reasoning reports it)
        self.last_reasoning = ""
        self._no_tools = False  # the next request goes out without tools (a sub-agent asked for its report)
        self._prefetched: dict[str, Future] = {}  # call id -> no-prompt call of this batch already started
        self._box: BatchBox | None = None  # the counts of the batch on screen (two or more calls; batchbox.py)
        self._step_prefix = ""  # in front of a step's call line while it runs ("2/3 ", _run_steps)
        self._steps_run: set[str] = set()  # Steps calls of this batch that _run_steps took on (their steps are counted)
        self._reply_names: list[str] = []  # tool names of the reply's calls (_begin_batch; AskUser must be alone)
        self._pool: ThreadPoolExecutor | None = None
        self.history: list[dict] = []
        # every reply that passed verification, sub-agents' included (shared with them, like usage):
        # {"agent", "byte_binding", "line"}; the session recorder turns it into the turn's audit record
        self.verification_log: list[dict] = []
        # reports sub-agents handed back to this agent (what the model received, not their transcripts)
        self.subagent_reports: list[dict] = []
        # sub-agents stopped mid-task through no choice of the user's, kept for resuming (kept.py; main agent)
        self.kept = KeptAgents(self)
        self.resumed_parts: list = []  # (kept, outcome, text) of the last resumed batch, for the parent's note
        # enclaves of other models first attested during this turn for a sub-agent (recorder.attestation_facts
        # plus "for": the sub-agent's label); the turn's audit record lists them
        self.attested_log: list[dict] = []
        # the secret words this agent's recent Bash calls were refused for (tools.SecretWordMemory)
        self.secret_words = SecretWordMemory()
        self.recorder = None  # sessions.SessionRecorder (or None): saves each turn when it ends
        # voice.speaker.ReplySpeech while voice is on (main agent only; sub-agents never speak): gets exactly
        # the reply text shown with ui.reply, and only speaks what the backend has authenticated (see there)
        self.speech: Any = None
        self.today = None  # date for the first user message; None = the current date (tests pin it)
        self.clock: Callable[[], float] = time.monotonic  # durations (timing.py); tests pass a fake clock
        self.turn_timing: TurnTiming | None = None  # the current or last main turn (shown after it, -p json)
        self.last_reply_timing: ReplyTiming | None = None
        self.turn_cost_mark: CostMark | None = None  # where the main turn's cost starts (UsageTracker.begin_turn)
        self.turn_cost_end: CostMark | None = None  # where it ends, once its usage line has settled it
        self.web_asked_secs = 0.0  # time the current web call's questions waited for an answer (webtools._ask)
        self._tool_secs: dict[str, float] = {}  # call id -> how long a prefetched no-prompt call ran
        if depth == 0 and getattr(backend, "on_status", None) is None:
            backend.on_status = self.ui.set_status
        if depth == 0 and getattr(backend, "on_note", None) is None:
            backend.on_note = self.ui.note
        if depth == 0 and getattr(backend, "on_renewed", None) is None:
            backend.on_renewed = self.show_renewal
        if depth == 0 and hasattr(self.ui.status, "set_segment"):
            self.ui.status.set_segment("usage", self.usage.status_variants)
            self.ui.status.set_segment("todo", self.todo_segment, first=True)
            if not getattr(self.ui, "oneshot", False):
                self.ui.status.activity = self._activity  # the secure-activity animation (status.py)
        self.reset()

    def _activity(self, phase: str, detail: str, count: int | None):
        """What the status line may claim about the work in progress (activity.py), from the live backend."""
        from .activity import activity_for

        return activity_for(self.backend, phase, detail, count)

    def _make_tools(self, tools: dict[str, Tool] | None) -> dict[str, Tool]:
        """This agent's tools: `tools` (default: by mode and depth) with the per-agent ones bound to it."""
        depth, sessions, memory = self.depth, self.sessions, self.memory
        if tools is None:
            if self.mode == CHAT:
                tools = CHAT_TOOLS
            else:
                tools = PARENT_TOOLS if depth < MAX_DEPTH else BASE_TOOLS
        if depth >= MAX_DEPTH:
            tools = {n: t for n, t in tools.items() if n not in (AGENT_TOOL_NAME, AGENT_RESULT_NAME, ASK_USER_NAME)}
        session = getattr(self.permissions, "bash_sandbox", None)
        no_bash = bash_mode(session) == "none"  # --sealed without an OS sandbox: no agent has Bash
        if AGENT_TOOL_NAME in tools and (sessions is not None or no_bash):
            agent = agent_tool_for(sessions) if sessions is not None else tools[AGENT_TOOL_NAME]
            tools = {**tools, AGENT_TOOL_NAME: agent_tool_without_bash(agent) if no_bash else agent}
        if AGENT_RESULT_NAME in tools:
            tools = {n: (make_agent_result_tool(self.agent_reports) if n == AGENT_RESULT_NAME else t)
                     for n, t in tools.items()}
        if TODO_TOOL_NAME in tools:
            tools = {n: (make_todo_tool(self.todos) if n == TODO_TOOL_NAME else t) for n, t in tools.items()}
        tools = {n: t for n, t in tools.items() if n != STEPS_TOOL_NAME}
        if self.steps and self.mode != CHAT:  # after the rest, so the tool list without it is unchanged
            tools = {**tools, STEPS_TOOL_NAME: STEPS_TOOL}
        # saved memories (memory.py): MemoryRead for every agent, the write tools only for the main agent and
        # only when memory is writable; they go last so the rest of the tool list (and the prompt) is unchanged
        if memory is not None:
            tools = {**{n: t for n, t in tools.items() if n not in MEMORY_TOOL_NAMES}, **memory.tools(depth == 0)}
        # Bash says what is true of this session's sandbox (the same for every agent of the session)
        if "Bash" in tools:
            if no_bash:
                tools = {n: t for n, t in tools.items() if n != "Bash"}
            else:
                bash = bash_tool_for(session)
                tools = {n: (bash if n == "Bash" else t) for n, t in tools.items()}
        # the web tools come after everything else, so the rest of the tool list (and the prompt) is unchanged
        tools = {n: t for n, t in tools.items() if n not in WEB_TOOL_NAMES}
        if self.web is not None and self.web.enabled:
            tools = {**tools, **WEB_TOOLS}
        # SearchHistory goes last of all, so the tool list (and the prompt) without it is unchanged
        tools = {n: t for n, t in tools.items() if n != historysearch.NAME}
        if self.history_search:
            tools = {**tools, historysearch.NAME: historysearch.make_tool(self)}
        return tools

    def set_mode(self, mode: str, *, memory: Memory | None, project_instructions: str | None,
                 lazy_instructions: Any = None) -> None:
        """Switch between code and chat mode: that mode's tools, system prompt, memory and instructions, and a
        fresh conversation (nothing carries over from the old one)."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {', '.join(MODES)}")
        self.mode = mode
        self.memory = memory
        self.project_instructions = project_instructions
        self.lazy_instructions = lazy_instructions
        self.tools = self._make_tools(None)
        self.reset()

    def system_prompt(self) -> str:
        if self.mode == CHAT:
            return build_chat_system_prompt(self.tools, native=self.native)
        return build_system_prompt(self.cwd, self.tools, native=self.native, main=self.depth == 0,
                                   user_shell=self.user_shell_offered())

    def user_shell_offered(self) -> bool:
        """Whether the user can run "! <command>" in this conversation (usershell.py): the main agent of a code-mode
        run with a prompt (not -p) that is not sealed. Only then does the system prompt mention it."""
        return (self.mode != CHAT and self.depth == 0 and not getattr(self.ui, "oneshot", False)
                and not getattr(getattr(self.permissions, "bash_sandbox", None), "sealed", False))

    def reset(self) -> None:
        self.history = [{"role": "system", "content": self.system_prompt()}]
        self.archive = []
        self.web_tainted = False
        self._compact_retry_at = None
        self.todos.replace([])
        self._todos_shown = None
        self.sub_todos.clear()
        self.agent_reports.clear()
        self._lazy_done: set[str] = set()  # real paths of the lazily loaded instruction files in the history
        self._lazy_noted: set[str] = set()  # files whose "not loaded" note was given in this conversation
        self._lazy_chars = 0  # of the lazy-load budget used
        self._protected = {}  # the last conversation's calls: their late changes are not this one's to hear
        self.kept.clear()  # its kept sub-agents stay in its own session record

    def sync_lazy_instructions(self) -> None:
        """After the history was replaced (resume, compaction): which lazily loaded instruction files it holds,
        so each is loaded again only once it is no longer in the conversation."""
        from .instructions import loaded_in

        self._lazy_done, self._lazy_chars = loaded_in(self.history)

    def reload_instructions(self) -> dict | None:
        """At a compaction, before the summary message is built: read the instruction files again from disk, with
        the loader and rules of startup (same directory, order, scope, budget, warnings), so edits made during
        the session apply from here on. The fresh reading replaces project_instructions whatever it holds (an
        unreadable or oversize file gets its startup warning; the old copy is never kept in silence), and the
        sub-agents started after this get it too. Returns {"files", "changes", "line"} for the caller to show
        and record ("line": the dim note, "" when nothing changed and not verbose), or None in chat mode, which
        has no instructions."""
        if self.mode == CHAT:
            return None
        from .instructions import gitignore_hint, load, reload_changes
        from .prompt import context_instructions, escaped_instructions

        try:
            found = load(self.cwd, scope=self.scope)
        except (OSError, ValueError, RuntimeError) as e:  # not expected: load() turns a bad file into a warning
            self.ui.warn(f"warning: could not read the instruction files again ({e}); the conversation keeps "
                         "the copy it had")
            return None
        # what the conversation held: the <context> block of its first message (after a resume, as saved)
        first = self.history[1].get("content") if len(self.history) > 1 else None
        held = (context_instructions(first) if isinstance(first, str) and first.startswith("<context>")
                else escaped_instructions(self.project_instructions))
        self.project_instructions = found.text
        if self.depth == 0 and self.lazy_instructions is not None:
            # the files read now are in the context: lazy loads leave them (and their imports) out
            self.lazy_instructions.startup = frozenset(found.real)
        for w in found.warnings:
            self.ui.warn(w)
        hint = gitignore_hint(found, self.cwd, self.scope)
        if hint:
            self.ui.info(hint)
        changes = reload_changes(held, escaped_instructions(found.text), self.cwd)
        line = (f"instructions reloaded: {', '.join(changes)}" if changes
                else "instructions reloaded (unchanged)" if self.verbose else "")
        return {"files": list(found.loaded), "changes": changes, "line": line}

    def restore(self, messages: list[dict], todos: list | None = None, reports: list[dict] | None = None,
                todos_now: str | None = None, earlier: list[dict] | None = None,
                kept: list[dict] | None = None) -> None:
        """Continue a saved conversation: a fresh system prompt, then the saved messages as they were sent before,
        except that a <shh_code_note> tag in tool output is defused (_defuse_saved_notes). A conversation with
        native tool calls cannot go to a backend that emulates them."""
        if not self.native and any(m.get("role") == "tool" or m.get("tool_calls") for m in messages):
            raise ValueError("this session used native tool calls; resume it on a backend that has them "
                             "(--backend tinfoil)")
        self.reset()
        self.history += [_defuse_saved_notes(dict(m)) for m in messages if m.get("role") != "system"]
        # what compactions replaced before the restored messages (historysearch.earlier_messages), for SearchHistory
        historysearch.archive_add(self.archive, [_defuse_saved_notes(dict(m)) for m in earlier or []
                                                 if m.get("role") != "system"])
        self.sync_lazy_instructions()  # their lazy loads are part of the conversation and stay in it
        highest = 0
        for m in messages:
            ids = [c.get("id") for c in m.get("tool_calls") or []] + [m.get("tool_call_id")]
            for i in ids:
                if isinstance(i, str) and i.startswith("call_") and i[5:].isdigit():
                    highest = max(highest, int(i[5:]))
        self._call_counter = max(self._call_counter, highest)
        self._restore_reports(messages, reports or [])
        self.kept.load(kept)  # the sub-agents stopped mid-task in it (LoadedSession.kept), offered at the next message
        for k in self.kept.items:
            n = k.label.rpartition("#")[2]
            if n.isdigit():
                self._agent_seq = max(self._agent_seq, int(n))
        # web content in the saved messages; callers add what the session's audit records say (session_tainted)
        self.web_tainted = any(WEB_RESULT_OPEN in str(m.get("content") or "") for m in messages)
        if todos:
            try:
                self.todos.replace(todos, todos_now if isinstance(todos_now, str) else None)
            except Exception:  # noqa: BLE001 - a todo list that no longer validates is simply not restored
                pass
            self._todos_shown = self.todos.state()  # /todos shows it; the checklist waits for a change

    def _restore_reports(self, messages: list[dict], reports: list[dict]) -> None:
        """The saved sub-agent reports (the session's subagent_summary records) back under their labels, so a
        truncation note in the saved messages still reads the rest through AgentResult; and new sub-agents are
        numbered after every label the conversation has used, so an old note never reads a new report."""
        highest = 0
        for r in reports:
            label, text = r.get("label"), r.get("report")
            if isinstance(label, str) and isinstance(text, str):
                self.keep_report(label, text)
        labels = [r.get("label") for r in reports]
        labels += _AGENT_LABEL_RE.findall("\n".join(str(m.get("content") or "") for m in messages))
        for label in labels:
            n = str(label or "").rpartition("#")[2]
            if n.isdigit():
                highest = max(highest, int(n))
        self._agent_seq = max(self._agent_seq, highest)

    # ------------------------------------------------------------ model, effort, context

    @property
    def model(self) -> str | None:
        """The model this agent talks to (None if the backend does not say)."""
        return self._model

    def set_effort(self, effort: str | None) -> str | None:
        """Set the reasoning effort (low, medium, high, off; None = the model's default) for later requests.
        Raises ValueError for anything else. Returns a note if the current model cannot do it as asked."""
        effort = check_effort(effort)
        self.effort = effort
        return reasoning_params(self._model or "", effort)[1] if effort is not None else None

    def switch_model(self, model: str) -> AttestationReport | None:
        """Continue the conversation on another model. Its enclave is attested first (full chain, fresh nonce;
        nothing is sent to it before that passes); on any error the agent is left exactly as it was."""
        if self.sessions is None:
            raise RuntimeError("switching models needs a session pool (ModelSessions)")
        infos = {m.id: m for m in self.sessions.list_models()}
        if model not in infos:
            raise ValueError(f"model {model!r} is not allowed; allowed: {', '.join(infos)}")
        backend, fresh = self.sessions.ready(model)  # attests unless a live session within its maximum age exists
        report = self.sessions.report(model)
        native = bool(getattr(backend, "native_tools", False))
        if native != self.native:
            raise ValueError(f"{model} is served by a backend with a different tool-call format")
        problem = max_tokens_problem(self.max_tokens, backend.max_tokens_limit(model), model)
        if problem:
            raise ValueError(f"{problem} (--max-tokens)")
        info = infos[model]
        window = self.sessions.context_length(model)
        if window:
            info = replace(info, context_length=window)
        if self.depth == 0 and getattr(backend, "on_status", None) is None:
            backend.on_status = self.ui.set_status
        if self.depth == 0 and getattr(backend, "on_note", None) is None:
            backend.on_note = self.ui.note
        if self.depth == 0 and getattr(backend, "on_renewed", None) is None:
            backend.on_renewed = self.show_renewal
        self.backend = backend
        self._model = model
        if report is not None and report.signing_address:
            self.signing_address = report.signing_address
        self.usage.set_model(info)
        self.window = None
        self._compact_retry_at = None  # another window: auto-compaction starts afresh
        self.switch_attested = fresh  # False: this run's live session for the model was reused (/model says so)
        return report

    def context_window(self) -> int:
        return self.window or self.usage.window

    def context_tokens(self) -> int:
        """How full the context is: the larger of the last request's prompt size (or the estimate after a
        compaction) and an estimate of the history as it stands (which includes newer tool results) plus the
        native tool schemas sent with it."""
        from .compaction import estimate
        used = self.usage.context(self.label)
        return max(used[0] if used else 0, estimate(self.history) + self.schema_tokens())

    def schema_tokens(self) -> int:
        """Estimated tokens of the native tool schemas every request carries (0 when tools are emulated: then
        they are part of the system prompt)."""
        from .usage import estimate_tokens
        return estimate_tokens(len(json.dumps(self.tool_schemas()))) if self.native else 0

    def compact(self, instructions: str | None = None, *, trigger: str = "manual") -> CompactResult:
        """Replace older history with a summary made by the current model (see compaction.py)."""
        from .compaction import compact
        if trigger == "manual":
            self._compact_retry_at = None  # the user asked: auto-compaction may try again on its own terms
        return compact(self, instructions, trigger=trigger)

    def _auto_compact(self) -> TurnResult | None:
        """Before a request: compact first if the context is above the threshold. Returns a TurnResult when
        the turn must end (cancelled, or the summary failed verification)."""
        window = self.context_window()
        if not window or self.compact_threshold <= 0 or self._continuing:
            return None
        used = self.context_tokens()
        limit = self.compact_threshold * window
        if used <= limit:
            self._compact_retry_at = None
            return None
        if self._compact_retry_at is not None and used < self._compact_retry_at:
            from .compaction import choose_cut

            if not (self._compact_retry_short and choose_cut(self.history) is not None):
                return None  # the last attempt failed or could not help; wait until the context has grown
        result = self.compact(trigger="auto")
        self._compact_retry_at = None
        self._compact_retry_estimated = False
        self._compact_retry_short = False
        growth = max(1, int(window * COMPACT_RETRY_GROWTH))
        if result.status == "done":
            after = self.context_tokens()
            if after > limit:  # it helped, but not enough: do not summarise again before every request
                self._compact_retry_at = after + growth
                self._compact_retry_estimated = True  # until the server has counted the compacted prompt
        if result.status == "cancelled":
            if self.depth == 0:
                self.ui.warn(escwatch.cancel_notice("compaction was stopped; the history is unchanged."))
                self.cancel_noticed = True
            return TurnResult("cancelled")
        if result.status == "verification_failed":
            if self.raise_verification:  # a sub-agent: its parent's turn says it, once, with the bare problem
                self._stop_siblings()
                e = VerificationError(str(result.error) if result.error is not None else "")
                e.what = SUB_SUMMARY
                raise e
            return self._verification_failed()
        if result.status == "provider_refused" and isinstance(result.error, ProviderRefusal):
            if self.raise_verification and result.error.kind == RATE_LIMIT:
                self.refusal = result.error  # only this sub-agent fails (see _stream_one_reply)
                return TurnResult("provider_refused", reason=rate_limited_text(result.error))
            if self.raise_verification:
                self._stop_siblings()
                raise result.error
            self.refusal = result.error
            return TurnResult("provider_refused")
        if result.status in ("backend_error", "skipped"):
            from .compaction import TOO_SHORT

            self._compact_retry_at = used + growth
            self._compact_retry_short = result.note == TOO_SHORT
            what = "failed" if result.status == "backend_error" else "skipped"
            self.ui.warn(f"Auto-compaction {what} ({result.note}); continuing without it.")
        return None

    def _sampling(self) -> dict:
        """Effort and sampling overrides for chat_stream; only those that are set."""
        return {k: v for k, v in (("effort", self.effort), ("temperature", self.temperature),
                                  ("top_p", self.top_p)) if v is not None}

    # ------------------------------------------------------------ todos

    def todo_segment(self) -> list:
        """The status-line segment (todoview.status_variants): the step in hand and the next, the turn's time
        and calls; without a todo list, after a long run, the time, calls and what the last call did."""
        timing = getattr(self, "turn_timing", None)
        elapsed = self.clock() - timing.started if timing is not None and timing.ended is None else None
        if elapsed is None:
            return []
        return status_variants(self.todos, elapsed, self._turn_calls, self._last_doing,
                               utf8=getattr(self.ui, "utf8", True) is True)

    def _todo_call(self, call: ToolCall) -> tuple[str, str]:
        """A TodoWrite call: no tool line and no permission; the checklist (todoview.checklist) when the list
        changed, on the main agent's screen only (a sub-agent's row shows its step), and with -p only with
        --verbose. Its result is the short acknowledgement."""
        if call.update:
            self.ui.set_status(IDLE)
            self.show_update(call.update)
        ok, text = run_tool(call.name, call.arguments, self.cwd, self.tools, access=_scope.Access(self.scope))
        if not ok:
            self.ui.set_status(IDLE)
            self.ui.warn(f"  TodoWrite refused: {clean_todo_text(text, 200)}")
            return "error", text
        self.todo_stats["updates"] += 1
        if self.depth == 0 and (self.verbose or not getattr(self.ui, "oneshot", False)):
            lines = checklist(self.todos, self._todos_shown, utf8=getattr(self.ui, "utf8", True) is True)
            if lines:
                self.ui.set_status(IDLE)
                for line in lines:
                    self.ui.info(line)
        self._todos_shown = self.todos.state()
        return "ok", text

    def keep_report(self, label: str, text: str) -> None:
        self.agent_reports[label] = text
        while len(self.agent_reports) > MAX_KEPT_REPORTS:
            self.agent_reports.pop(next(iter(self.agent_reports)))

    def keep_sub_todos(self, label: str, todos: TodoList) -> None:
        self.sub_todos[label] = todos
        while len(self.sub_todos) > MAX_KEPT_TODO_LISTS:
            self.sub_todos.pop(next(iter(self.sub_todos)))

    def todo_report(self) -> str:
        """Text for /todos (and /plan): this agent's list, then those of sub-agents that wrote one."""
        parts = [f"main:\n{_indent(self.todos.render())}"]
        for label, todos in list(self.sub_todos.items()):
            if todos.items():
                parts.append(f"{label}:\n{_indent(todos.render())}")
        return "\n".join(parts)

    def tool_schemas(self) -> list[dict]:
        """OpenAI-style function definitions for native tool calling."""
        out = []
        for t in self.tools.values():
            props = {p.name: {"type": p.type, "description": p.description, **({"items": p.items} if p.items else {})}
                     for p in t.params}
            # every tool takes the optional update (toolcalls.UPDATE_PARAM), added here rather than tool by tool; the
            # loop takes it out of the arguments before anything else sees them (toolcalls.split_update)
            props[UPDATE_PARAM] = {"type": "string", "description": UPDATE_DESCRIPTION}
            out.append({"type": "function", "function": {
                "name": t.name, "description": t.description,
                "parameters": {"type": "object", "properties": props,
                               "required": [p.name for p in t.params if p.required]}}})
        return out

    # ------------------------------------------------------------ history

    def _add_user(self, content: str) -> None:
        # after a discarded reply the last message can already be from the user;
        # merge so roles keep alternating
        if self.history and self.history[-1]["role"] == "user":
            self.history[-1]["content"] += "\n\n" + content
        elif len(self.history) == 1:  # the first user message carries the date (see build_system_prompt)
            self.history.append({"role": "user", "content": first_turn_context(
                self.today, self.project_instructions, self.memory_index()) + content})
        else:
            self.history.append({"role": "user", "content": content})

    def deliver_queued(self) -> bool:
        """At a safe point inside a turn (a tool round's results are in, the next request is about to go): the
        messages the user queued meanwhile go into the history as one user message (msgqueue.delivery_text),
        shown once on screen as the user's own message (msgqueue.shown_text: as typed, without the head).
        Emulated tool calls put their results in a user message, which this one joins (_add_user keeps the
        roles alternating). The main agent only; True if anything went."""
        if self.depth != 0 or self.queued is None:
            return False
        try:
            messages = self.queued()
        except Exception:  # noqa: BLE001 - a broken queue must never break the turn
            return False
        if not messages:
            return False
        from .msgqueue import delivery_text, shown_text

        text = delivery_text(messages)
        gap = getattr(self.ui, "gap", None)
        if callable(gap):
            gap()  # set apart from the tool output above, as a message typed at the prompt is
        self.ui.user_message(shown_text(messages))
        self._add_user(text)
        return True

    def add_user_shell(self, block: str) -> None:
        """A command the user ran with "! <command>" (usershell.block): into the conversation as part of the
        user's next message, so the model sees it then; it starts no reply by itself."""
        self._add_user(block)

    def memory_index(self) -> str | None:
        """The saved memories' index for the <context> block (None without memory or memories)."""
        return self.memory.index() if self.memory is not None else None

    # ------------------------------------------------------------ main loop

    def mark_web_tainted(self) -> None:
        """A web result entered this conversation; a sub-agent's taints its parent's too."""
        self.web_tainted = True
        if self.parent_agent is not None:
            self.parent_agent.mark_web_tainted()

    def run_turn(self, user_text: str, *, add: bool = True, kept_only: list[str] | None = None) -> TurnResult:
        """One turn on `user_text`. add=False: nothing is added for it (a sub-agent going on from a kept
        conversation, SubAgent.resume_turn; /agents resume). kept_only (main agent): resume these kept sub-agents
        (kept.py) and end there, without a reply of the model's; their reports wait in the history for the next
        message."""
        # a sub-agent of the last turn that went on after its result went in: after the user's own words, as a
        # note shh-code wrote (tools.note_block), never in front of them as if the user had typed it
        late = self._late_warnings()
        if add:
            self._add_user(f"{user_text}\n\n{note_block(late)}" if late else user_text)
        elif late:
            self._add_user(note_block(late))
        if self.depth == 0:
            self._turn_text = user_text
        self._agent_results = {}
        self._agents_started = set()
        self._protected = {}
        self._denial = None
        self._refusals, self._denial_capped = 0, False
        if self.depth == 0:
            self.refused_calls.clear()  # cleared in place: the turn's sub-agents hold the same set
        self.refusal = None
        self.cancel_noticed = False  # set when this turn has said on screen that it was stopped
        self._turn_calls, self._last_doing = 0, ""
        if self.depth == 0:
            self.turn_timing = TurnTiming(self.clock())
            self.turn_cost_mark, self.turn_cost_end = self.usage.begin_turn(), None
            self.verification_log.clear()
            self.attested_log.clear()
            self.subagent_reports.clear()
            self.web_log.clear()
            self.instructions_log.clear()
            if self.web is not None:
                self.web.new_turn()
        result = None
        try:
            # kept sub-agents first (kept.offer): attested again, asked about, resumed or dropped
            if self.depth == 0 and (self.kept or kept_only is not None):
                result = kept_offer(self, kept_only)
            if result is None:
                result = (TurnResult("done") if kept_only is not None
                          else self._run_native_turn() if self.native else self._run_emulated_turn())
            if result.status == "cancelled":
                from .recorder import _defer_sigint

                try:  # a second Ctrl-C cannot cut the clean-up short, nor run it again from the handler below
                    with _defer_sigint():
                        self._end_with_note(INTERRUPTED, "cancelled: the user interrupted")
                except KeyboardInterrupt:
                    pass  # the turn is cancelled already
            elif result.status == "denied":
                self._end_with_note(f"[stopped: {self._denial_phrase()}; waiting for the user]",
                                    f"skipped: {self._denial_phrase()} earlier in this turn")
        except KeyboardInterrupt:
            # outside the places that turn Ctrl-C into a "cancelled" result: leave the history consistent first,
            # with a second Ctrl-C held off until it is (the first one is raised either way)
            from .recorder import _defer_sigint

            try:
                with _defer_sigint():
                    self._end_with_note(INTERRUPTED, "cancelled: the user interrupted")
                    if self.depth == 0:  # what the turn cost so far, before the caller reports the interruption
                        self.ui.set_status(IDLE)
                        try:
                            self._show_turn_usage()
                        except Exception:  # noqa: BLE001 - a failing usage line must not replace the Ctrl-C
                            pass  # (-p would show a traceback instead of exiting 130 with its JSON)
            except KeyboardInterrupt:
                pass
            raise
        except VerificationError as e:
            # only sub-agents raise this out of a tool call; it ends the turn exactly like a failed reply
            if self.raise_verification:
                raise
            self._close_open_calls("not run: a sub-agent's reply failed verification and the turn was stopped")
            what = getattr(e, "what", None)  # a sub-agent's conversation summary asked for nothing to be run
            result = self._verification_failed(
                str(e), what=what or f"a reply {getattr(e, 'where', 'in a sub-agent')}",
                outcome=("it was discarded" if what else DISCARDED) + ", and this turn was stopped")
        except ProviderRefusal as e:
            # a sub-agent's (or the web reader's) request was refused: the whole turn stops here
            if self.raise_verification:
                raise
            self.refusal = e
            self._close_open_calls("not run: the provider refused a request and the turn was stopped")
            result = TurnResult("provider_refused")
        finally:
            self.ui.set_status(IDLE)  # also on Ctrl-C: clears the line and restores the cursor
            if self.depth == 0 and self.turn_timing is not None:
                self.turn_timing.ended = self.clock()
            if self._speech() is not None and (result is None or result.status in SILENCING):
                self.speech.abort()  # Ctrl-C (also at a prompt), a failed verification or backend error
            if self.depth == 0 and self.recorder is not None:
                # also after Ctrl-C: whatever is in the history will be re-sent, so it is saved too
                self.recorder.end_turn(self, user_text, result.status if result else "cancelled")
        if self.depth == 0:
            if result.status == "provider_refused" and self.refusal is not None:
                self.report_refusal(self.refusal)  # after the recorder above: "saved" is then true
            if result.status == "denied":
                go_on = "" if self.oneshot else " Say how you want to go on."  # -p: there is no next message
                self.ui.warn(f"Stopped: {self._denial_phrase(you=True)}, so the turn ended.{go_on}")
            self._show_verified(result)
            self._show_timing(result)
            self._show_turn_usage()
        return result

    def _speech(self):
        return self.speech if self.depth == 0 else None

    def report_refusal(self, e: ProviderRefusal) -> None:
        """The one message for a refused request (refusal.py); the raw detail only with --verbose."""
        from .refusal import message_lines

        self.ui.ensure_newline()
        first, *rest = message_lines(e, self.recorder, oneshot=self.oneshot, verbose=self.verbose)
        self.ui.error(first)
        for line in rest:
            self.ui.info(line)

    def _reply(self, text: str) -> None:
        """Show part of the reply. With voice on, the UI hands what it has actually put on screen to the speech
        gate (ui.on_shown, set by _stream_reply): text the Markdown renderer still holds back is not spoken,
        so a reply cut off by a failure is never heard beyond what was shown."""
        self.ui.reply(text)

    def _end_with_note(self, note: str, why: str) -> None:
        """Close the turn's history: results for any open native tool calls, then an assistant note."""
        self._close_open_calls(why)
        last = self.history[-1]
        if last["role"] == "assistant" and not last.get("tool_calls"):
            last["content"] = f"{last.get('content') or ''}\n\n{note}".lstrip()
        else:
            self.history.append({"role": "assistant", "content": note})

    def _denial_phrase(self, *, you: bool = False) -> str:
        """What stopped the turn: "the user denied Edit" for the model, "you denied Edit" (you=True) on screen."""
        tool, _, by_user = self._denial or ("a tool", "", True)
        if self._denial_capped:
            return f"{'you' if you else 'the user'} refused {DENIAL_CAP} tool calls in this turn"
        if by_user:
            return f"{'you' if you else 'the user'} denied {tool}"
        return f"{tool} was not allowed"

    def _after_denial(self, call_id: str) -> tuple[str, str]:
        """Result of a call that comes after a denial: an Agent call of the same batch keeps its report (the
        batch was already stopped); everything else is skipped. No-prompt calls only start once every call
        before them has finished (see _start_safe), so none of them has run."""
        if call_id in self._agent_results:
            return self._agent_results.pop(call_id)
        self._cancel_pending()
        self._prefetched.pop(call_id, None)
        return "skipped", f"skipped: {self._denial_phrase()} earlier in this turn"

    def _denied(self, call: ToolCall, summary: str, reason: str) -> tuple[str, str]:
        """The result of a call that was not allowed. The user's "no, another way" (USER_DENIED) refuses this call
        only: the agent goes on, a repeat of it in this turn is refused unasked, and after DENIAL_CAP refusals the
        agent stops (_refused). Anything else (the user's "stop", Esc, no terminal, a rule) ends the turn as before:
        calls after it are skipped and, in a sub-agent, the whole batch stops."""
        if reason == USER_DENIED:
            key = self._call_key(call)
            if key is not None:
                self.refused_calls.add(key)
            return self._refused(call.name, summary, ANOTHER_WAY.format(tool=call.name))
        self._cancel_pending()  # calls of the batch that have not started yet are skipped
        self._denial = (call.name, summary, reason in USER_REFUSALS)
        return "denied", self._denial_result(call.name, reason)

    def _refused(self, tool: str, summary: str, text: str) -> tuple[str, str]:
        """Count one refused call the agent may go on after; at DENIAL_CAP the agent stops here (the main agent's
        turn ends, a sub-agent ends on its own and its siblings go on, see subagent.py)."""
        self._refusals += 1
        if self._refusals < DENIAL_CAP:
            return "denied", text
        self._cancel_pending()
        self._denial_capped = True
        self._denial = (tool, summary, True)
        self.ui.warn(f"  {DENIAL_CAP} calls refused in this turn: stopping")
        return "denied", text + CAP_NOTE.format(n=DENIAL_CAP)

    def _call_key(self, call: ToolCall) -> tuple | None:
        """What makes two calls the same for a refusal: the tool and the real paths it names (symlinks and ..
        resolved) for the file tools, the command with its runs of blanks folded for Bash, else the arguments."""
        args = call.arguments if isinstance(call.arguments, dict) else {}
        if call.name in _scope.SCOPED_TOOLS:
            try:
                targets = _scope.call_targets(call.name, args, self.cwd)
            except (OSError, ValueError, RuntimeError, ToolError):
                targets = []
            if targets:
                return (call.name, tuple(sorted({os.path.realpath(os.path.join(self.cwd, os.fspath(t.path)))
                                                 for t in targets})))
        command = args.get("command")
        if call.name == "Bash" and isinstance(command, str):
            return (call.name, " ".join(command.split()))
        try:
            return (call.name, json.dumps(args, sort_keys=True, default=str))
        except (TypeError, ValueError):
            return None

    def _denial_result(self, tool: str, reason: str) -> str:
        if reason in USER_REFUSALS:
            return (f"The user denied {tool}. Do not retry this via other tools or sub-agents; "
                    "ask the user how to proceed.")
        return f"{tool} was not run: {reason}. Do not retry this via other tools or sub-agents."

    def _show_verified(self, result: TurnResult) -> None:
        """One line per turn for every reply verified in it, sub-agents' included: '✓ verified 5 responses · …'.
        A failure has already been reported on its own, so then there is no ✓ line."""
        if result.status != "verification_failed":
            self.show_verified_log(list(self.verification_log))

    def show_verified_log(self, log: list[dict]) -> None:
        """The '✓ verified N responses · …' line for these verification_log entries (nothing when empty)."""
        if not log:
            return
        lines = [e["line"] for e in log if e.get("agent") == self.label] or [e["line"] for e in log]
        n = len(log)
        last = lines[-1].removeprefix("✓").strip()
        models = list(dict.fromkeys(e["model"] for e in log if e.get("model")))
        which = f" ({', '.join(models)})" if len(models) > 1 else ""
        head, tone = ((WITHDRAWN_HEAD, "yellow") if any(e.get("withdrawn") for e in log)
                      else (VERIFIED_HEAD, "green"))
        older = any(e.get("grace") and not e.get("withdrawn") for e in log)
        text = self.ui.fit(f"{head} {n} response{'' if n == 1 else 's'}{which} · "
                           + (f"{OLDER_NOTE} · " if older else "") + last)
        verdict = getattr(self.ui, "verdict", None)
        if verdict is not None:
            verdict(text, len(head), tone)
        else:
            self.ui.info(text)

    def _show_timing(self, result: TurnResult) -> None:
        """'  reply 3.2s · first token 0.8s · 52 tok/s · turn 14.1s' under the ✓ line (timing.py)."""
        t = self.turn_timing
        if t is None or result.status == "verification_failed":
            return
        line = t.line()
        if line:
            self.ui.info(self.ui.fit(f"  {line}"))

    def _show_turn_usage(self) -> None:
        """'turn in 1.2K / out 310 · $0.0123 · context 1.2K of 128K (1%) · billed in … · out … · session $…'
        after a turn: the turn's own tokens and cost, then the session's tokens and total. Both of the turn's
        figures run from where the previous turn's line left off to now, so whatever came in between (a
        /compact, a sub-agent that went on after its turn, a turn whose line never made it out) is in this one,
        tokens and cost alike, and the turn lines add up to the session total. The span is only settled
        (UsageTracker.settle_turn_cost) once the line is out, with Ctrl-C held off until both are done, so the
        span is neither lost nor counted twice. On a terminal the session part shrinks to fit (like the status
        line) before the line would wrap; without UTF-8 output the line is plain ASCII."""
        if self.turn_cost_mark is None:
            return
        end = self.usage.cost_mark()
        turn = self.usage.span_totals(self.turn_cost_mark, end)
        utf8 = getattr(self.ui, "utf8", True)
        cost = self.usage.turn_cost_text(self.turn_cost_mark, end, utf8=utf8)
        if not turn.requests and not cost:
            return
        # the cancelled note once, on the session's billed tokens, not again on the turn's
        head = [(turn.summary("turn", note=False), None), *([(cost, None)] if cost else [])]
        variants = [*self.usage.status_variants(session_label=True), []]  # at the last, the turn's part alone
        sep = SEP if utf8 else " - "
        prefix = getattr(self.ui, "box_prefix", "") or ""
        for tail in variants:
            parts = head + tail
            if not utf8:
                parts = [(fold_ascii(t), c) for t, c in parts]
            text = prefix + sep.join(t for t, _ in parts)
            if self.ui.fit(text) == text:
                break
        from .recorder import _defer_sigint

        # the line and the settling go together: a Ctrl-C between them would count the span on the next turn too.
        # Nested inside the Ctrl-C handler's own deferral, a Ctrl-C held here is raised to that handler on exit
        with _defer_sigint():
            self.ui.parts(parts, sep=sep)
            self.turn_cost_end = self.usage.settle_turn_cost(end)

    def _cancelled(self) -> bool:
        return self.cancel is not None and self.cancel.is_set()

    def _stop_siblings(self) -> None:
        """A sub-agent's reply failed verification: tell the rest of the batch to stop before unwinding."""
        if self.cancel is not None:
            self.cancel.set()

    def _close_open_calls(self, why: str) -> None:
        """Give every unanswered native tool call of the last reply a result, so the history stays valid. A call
        whose command changed protected files gets what it amounted to and the warning; with emulated tool
        calls, such a result that never made it into the history goes in as a result block of its own."""
        for i in range(len(self.history) - 1, -1, -1):
            msg = self.history[i]
            if msg["role"] == "assistant":
                answered = {m.get("tool_call_id") for m in self.history[i + 1:] if m["role"] == "tool"}
                for c in msg.get("tool_calls") or []:
                    if c["id"] not in answered:
                        status, text = self._pending_result(c["id"], why)
                        self.history.append({"role": "tool", "tool_call_id": c["id"],
                                             "content": _status_text(status, self._with_warning(c["id"], text))})
                        self._committed([c["id"]])
                break
        if not self.native:
            pending = [(cid, rec) for cid, rec in self._protected.items() if rec.changes and not rec.committed]
            if pending:
                self._add_user("\n\n".join(_result_block(rec.name, cid, *self._pending_with_warning(cid, why))
                                            for cid, rec in pending))
                self._committed([cid for cid, _rec in pending])
        late = self._late_warnings()
        if late:
            self._add_user(note_block(late))

    def _late_warnings(self) -> str:
        """The notes for protected changes that reached a call's record after its result went in ("" for
        none): a sub-agent's command that ended after its batch (ProtectedRecord.late_warning)."""
        return "\n\n".join(filter(None, (rec.late_warning() for rec in list(self._protected.values()))))

    def _pending_result(self, call_id: str, why: str) -> tuple[str, str]:
        """What a call that is closed now amounts to. Its text skips _with_instructions, so it is escaped here."""

        rec = self._protected.get(call_id)
        if rec is not None and rec.changes and rec.result is not None:
            status, text = rec.result
            return status, escape_shh_tags(text)
        if call_id in self._agent_results:  # a sub-agent that finished before its batch was stopped keeps its report
            status, text = self._agent_results.pop(call_id)
            return status, escape_shh_tags(text)
        return "error", why

    def _pending_with_warning(self, call_id: str, why: str) -> tuple[str, str]:
        status, text = self._pending_result(call_id, why)
        return status, self._with_warning(call_id, text)

    def _with_warning(self, call_id: str, text: str) -> str:
        """A call's result as it goes into the history: with the warning for the protected changes behind it
        (ProtectedRecord), made from them, unless that result is in already."""
        rec = self._protected.get(call_id)
        if rec is None or rec.committed:
            return text
        return text + rec.warning()

    def _committed(self, call_ids) -> None:
        """These calls' results are in the history, warnings included; changes that come later are told in a
        note of their own (_late_warnings), and the call is never answered a second time."""
        for cid in call_ids:
            rec = self._protected.get(cid)
            if rec is not None:
                rec.committed = True

    def _run_emulated_turn(self) -> TurnResult:
        repairs = 0
        iterations = 0
        while True:
            reply = self._stream_reply()
            if isinstance(reply, TurnResult):
                return reply
            # sub-agents parse every tool name, so a call to one they lack gets an error result, not a repair
            # memory tools are parsed too, so a call to one this agent lacks is refused with a reason (_refusal)
            sub_known = [*BASE_TOOLS, AGENT_TOOL_NAME, AGENT_RESULT_NAME, STEPS_TOOL_NAME, historysearch.NAME,
                         ASK_USER_NAME]
            known = [*(self.tools if self.depth == 0 else sub_known),
                     *(n for n in MEMORY_TOOL_NAMES if n not in self.tools or self.depth), *WEB_TOOL_NAMES]
            known = list(dict.fromkeys(known))
            parsed = parse_tool_calls(reply, known)
            self.history.append({"role": "assistant", "content": reply})

            if parsed.malformed or (parsed.untagged and not parsed.calls):
                if repairs >= self.max_repairs:
                    if parsed.malformed:
                        self.ui.error("The model kept sending tool calls that could not be parsed; "
                                      "stopping this turn.")
                        return TurnResult("malformed", parsed.text)
                    return TurnResult("done", parsed.text)
                repairs += 1
                problems = parsed.errors or [parsed.untagged]
                self.ui.warn(f"Malformed tool call ({'; '.join(problems)}); asking the model to resend "
                             f"({repairs}/{self.max_repairs}).")
                self._add_user(self._repair_message(problems))
                continue

            if not parsed.calls:
                return TurnResult("done", parsed.text, cut=self.last_reply_cut)

            iterations += 1
            results, interrupted = self._run_calls(parsed)
            self._add_user("\n\n".join(results))
            self._committed(c.id for c in parsed.calls)
            if interrupted:
                self.ui.warn(escwatch.cancel_notice("the tool calls were stopped."))
                self.cancel_noticed = True  # one notice: the REPL adds no "interrupted (Esc)" (cli._turn)
                return TurnResult("cancelled", parsed.text)
            if self._denial:
                return TurnResult("denied", parsed.text, tool=self._denial[0])
            if self._limit_reached(iterations):
                return TurnResult("max_iterations", parsed.text)
            self.deliver_queued()

    def _run_native_turn(self) -> TurnResult:
        iterations = 0
        while True:
            reply = self._stream_reply()
            if isinstance(reply, TurnResult):
                return reply
            raw_calls = self._native_calls
            msg: dict = {"role": "assistant", "content": reply}
            if raw_calls:
                msg["tool_calls"] = [{"id": c["id"], "type": "function",
                                      "function": {"name": c["name"], "arguments": c["arguments"]}}
                                     for c in raw_calls]
            self.history.append(msg)
            if not raw_calls:
                return TurnResult("done", reply, cut=self.last_reply_cut)
            iterations += 1
            calls: list[dict] = []
            seen: set[str] = set()
            for c in raw_calls:
                self._call_counter += 1
                if not c.get("id") or c["id"] in seen:  # a missing or repeated id would mix up the results
                    while f"call_{self._call_counter}" in seen:
                        self._call_counter += 1
                    c["id"] = msg["tool_calls"][len(calls)]["id"] = f"call_{self._call_counter}"
                seen.add(c["id"])
                calls.append(c)
            interrupted = False
            parsed_calls = [_native_tool_call(c) for c in calls]
            self._begin_batch(parsed_calls)
            stopped = True  # also when an exception (a failed verification, a refusal) leaves the batch
            try:
                for i, c in enumerate(calls):
                    if interrupted:
                        status, text = self._interrupted_result(c["id"])
                    elif self._denial:
                        status, text = self._after_denial(c["id"])
                    else:
                        self._start_safe(parsed_calls, i)
                        status, text, interrupted = self._native_call(c, calls[i:])
                        if interrupted:
                            self._cancel_pending()
                    self._count_result(parsed_calls[i], status, text)
                    text = self._with_warning(c["id"], self._with_instructions(parsed_calls[i], status, text))
                    self.history.append({"role": "tool", "tool_call_id": c["id"],
                                         "content": _status_text(status, text)})
                    self._committed([c["id"]])
                stopped = interrupted
            finally:
                self._end_batch(stopped)
            if interrupted:
                self.ui.warn(escwatch.cancel_notice("the tool calls were stopped."))
                self.cancel_noticed = True  # one notice: the REPL adds no "interrupted (Esc)" (cli._turn)
                return TurnResult("cancelled", reply)
            if self._denial:
                return TurnResult("denied", reply, tool=self._denial[0])
            if self._limit_reached(iterations):
                return TurnResult("max_iterations", reply)
            self.deliver_queued()

    # ------------------------------------------------------------ instructions loaded on the way

    def _with_instructions(self, call: ToolCall | None, status: str, text: str) -> str:
        """A tool result as it goes into the history: an <instructions_loaded> or <shh_code_note> block in the
        output itself is defused (tools.escape_shh_tags), and a file tool call that went through gets the
        instruction files of the directories below the working directory that it reached for the first time
        (instructions.load_lazy)."""
        if call is not None and call.id in self._steps_run:  # escaped step by step, with each step's own block
            return text
        escaped = escape_shh_tags(text)
        if call is None or status != "ok" or self.lazy_instructions is None or call.name not in _scope.SCOPED_TOOLS:
            return escaped
        return escaped + self._lazy_instructions(call, text)

    def _lazy_instructions(self, call: ToolCall, output: str) -> str:
        """The lazy block for this call. When it is a Read of an instruction file that loads now, `output` (the
        Read's result) already holds that file's text, escaped as the block's body would be: the block then frames
        it with a pointer instead of a second copy, if it shows the whole file (instructions.SHOWN_NOTE)."""
        from .instructions import MAX_CHARS, gitignore_hint, lazy_block, load_lazy

        try:
            targets = [t.path for t in _scope.call_targets(call.name, call.arguments, self.cwd)]
            shown = {os.path.realpath(t): output for t in targets} if call.name == "Read" else None
            found = load_lazy(self.lazy_instructions, targets, self._lazy_done, self._lazy_noted, scope=self.scope,
                              budget=MAX_CHARS - self._lazy_chars, shown=shown)
        except (OSError, ValueError, RuntimeError, ToolError):
            return ""
        for w in found.warnings:
            self.ui.warn(f"  {w}")
        for note in found.skipped:
            self._instructions_note(note)
        if not found.text:
            return ""
        self._lazy_chars += found.counted or len(found.text)  # a pointer counts at its file's full length
        self._instructions_note(f"loaded instructions: {', '.join(found.loaded)}")
        self.instructions_log.append({"agent": self.label, "files": list(found.loaded), "tool": call.name})
        hint = gitignore_hint(found, self.cwd, self.scope)
        if hint:
            self._instructions_note(hint)
        return lazy_block(found)

    def _instructions_note(self, text: str) -> None:
        """A one-line note about instruction files, for the user (a sub-agent's goes to the main screen)."""
        self.ui.info(f"  {text}")

    def _limit_reached(self, iterations: int) -> bool:
        if self.max_iterations is None or iterations < self.max_iterations:
            return False
        self.ui.warn(f"Stopped after {self.max_iterations} rounds of tool calls in one turn. "
                     "Send another message to let the agent continue.")
        return True

    def _native_call(self, c: dict, rest: Sequence[dict] = ()) -> tuple[str, str, bool]:
        """Run one native tool call (`rest`: it and the calls after it). Returns (status, text, interrupted)."""
        name = c.get("name", "")
        refusal = self._refusal(name)
        if refusal:
            try:
                shown, update = split_update(jsondepth.loads(c.get("arguments") or "{}"))
            except (ValueError, RecursionError):
                shown, update = {}, ""
            self.ui.set_status(IDLE)
            self._show_call(ToolCall(name, shown if isinstance(shown, dict) else {}, c.get("id", ""), update))
            self.ui.warn(f"  {refusal}")
            return "error", refusal, False
        if name not in self.tools:
            self.ui.warn(f"  The model called an unknown tool {name!r}; not run.")
            return "error", f"unknown tool {name!r}; available: {', '.join(self.tools)}", False
        try:
            args = jsondepth.loads(c.get("arguments") or "{}")
        except (ValueError, RecursionError):  # incl. jsondepth.TooDeep
            args = None
        if not isinstance(args, dict):
            self.ui.warn(f"  {name}: the arguments are not a JSON object; not run.")
            return "error", "arguments must be a JSON object; nothing was run, please resend the call", False
        args, update = split_update(args)  # before anything else sees the arguments
        call = ToolCall(name, args, c["id"], update)
        if name == TODO_TOOL_NAME:
            return (*self._todo_call(call), False)
        self._turn_calls += 1
        self._last_doing = doing(name, args)
        try:
            if name == AGENT_TOOL_NAME:
                return (*self._agent_call(call, list(map(_native_agent_call, rest))), False)
            if name == STEPS_TOOL_NAME:
                return (*self._run_steps(call), False)
            if name == ASK_USER_NAME:
                return (*self._ask_user(call), False)
            if call.id in self._prefetched:
                return (*self._collect(call), False)
            self.ui.set_status(IDLE)
            self._show_call(call)
            status, text = self._execute(call)
        except KeyboardInterrupt:
            return (*self._interrupted_call(call.id), True)
        return status, text, False

    def _refusal(self, name: str) -> str:
        """Why this agent may not call `name` although the tool exists ("" if it may or it does not exist)."""
        if name == AGENT_TOOL_NAME and self.depth >= MAX_DEPTH:
            return NO_NESTING
        if name == AGENT_RESULT_NAME and name not in self.tools:
            return "AgentResult is only available to the main agent"
        if name == ASK_USER_NAME and name not in self.tools:
            return ASK_SUB_AGENT if self.depth else "AskUser is not available in this session"
        if name in MEMORY_TOOL_NAMES and name not in self.tools:
            if self.memory is None:
                return f"{name} is not available: memory is off in this session"
            if self.depth:
                return f"{name} is not available to sub-agents: only the main agent can change saved memories"
            return f"{name} is not available: {self.memory.read_only_reason or 'memory is read-only'}"
        if name in WEB_TOOL_NAMES and name not in self.tools:
            if getattr(getattr(self.permissions, "bash_sandbox", None), "sealed", False):
                return f"{name} is not available: this session is sealed (--sealed), so it has no web access"
            return f"{name} is not available: web access is off in this session"
        if name == "Bash" and name not in self.tools and bash_mode(
                getattr(self.permissions, "bash_sandbox", None)) == "none":
            return "Bash is not available: this session is sealed (--sealed) and no OS sandbox can start here"
        if self.depth and name in BASE_TOOLS and name not in self.tools:
            return f"{name} is not available to this sub-agent (an explore sub-agent is read-only); " \
                   f"available: {', '.join(self.tools)}"
        return ""

    def _agent_call(self, call: ToolCall, batch: Sequence[ToolCall | None]) -> tuple[str, str]:
        """Result of one Agent call (`batch`: it and the calls after it; None for one that does not parse).
        The first one reached runs, concurrently, the Agent calls that follow it without another call in
        between (the same rule as _start_safe): a call after a gated one runs only once that one is done,
        so it never prompts before it, never runs after a denial and sees the edits made before it."""
        if call.id not in self._agent_results:
            from .subagent import run_agents  # imported here: subagent.py builds on this module

            pending = [call]
            for c in batch[1:]:
                if c is None or c.name != AGENT_TOOL_NAME or c.id in self._agent_results:
                    break
                pending.append(c)
            self.ui.set_status(IDLE)
            self._agent_results.update(run_agents(self, pending))
        return self._agent_results.pop(call.id)

    def _ask_user(self, call: ToolCall) -> tuple[str, str]:
        """An AskUser call (askuser.py; the main agent only, _refusal stops a sub-agent's): refused when other calls
        share its reply (TodoWrite aside) or its arguments do not hold a question; with nobody at a terminal (-p,
        piped input) it answers at once that no answer is available; otherwise the question is put to the user
        and the answer, or that they declined, is the result. --yes and auto mode never answer it."""
        self.ui.set_status(IDLE)
        self._show_call(call)
        names = self._reply_names
        if any(n not in (ASK_USER_NAME, TODO_TOOL_NAME) for n in names) or names.count(ASK_USER_NAME) > 1:
            self.ui.warn("  AskUser refused: it must be the only call in its reply.")
            return "error", ASK_NOT_ALONE
        question, choices, problem = parse_ask(call.arguments)
        if problem:
            self.ui.warn(f"  AskUser refused: {problem}")
            return "error", f"AskUser refused: {problem}. Nothing was asked."
        if not self.permissions.interactive or getattr(self.ui, "oneshot", False):
            self.ui.info("  no terminal to ask on: the model is told to use its judgement")
            return "ok", ASK_NO_TERMINAL
        answer = self.permissions.ask_user(question, choices)
        if answer is None:
            self.ui.info("  you declined to answer")
        return "ok", answer_text(answer, choices)

    def _execute(self, call: ToolCall) -> tuple[str, str]:
        """Permission check, then run. May raise KeyboardInterrupt."""
        if self._cancelled():
            raise KeyboardInterrupt
        tool = self.tools[call.name]
        self.ui.set_status(IDLE)  # the permission prompt must have the terminal to itself
        if self.refused_calls and self._call_key(call) in self.refused_calls:
            self.ui.warn(f"  {call.name} refused without asking: the same call was refused earlier in this turn")
            return self._refused(call.name, tool.summarize(call.arguments), REPEAT_REFUSED.format(tool=call.name))
        if call.name in WEB_TOOL_NAMES:
            return self._web_call(call)
        if call.name in MEMORY_WRITE_TOOLS and self.web_tainted and not memory_intent(self._turn_text):
            self.ui.warn(f"  {call.name} refused: web content is in this conversation and your latest message "
                         "did not ask for a memory change")
            return "error", MEMORY_AFTER_WEB
        if tool.precheck is not None:  # a call that cannot work (or must not be shown) is refused unasked
            try:
                tool.precheck(call.arguments)
            except ToolError as e:
                text = redact(plain_text(str(e)))
                self._show_result(False, text)
                return "error", text
        access = self._scope_access(call, tool)
        if isinstance(access, tuple):  # refused, or the user said no to a path outside the allowed directories
            return access
        # an Edit or MultiEdit that cannot apply (old_string not found or not unique...) fails now, with the
        # tool's own error, rather than after a question whose diff could only be made up
        failed = prematch_error(tool, call.arguments, self.cwd, access)
        if failed is not None:
            self._show_result(False, failed)
            return "error", failed
        # after web content a memory change is asked for each call, at a terminal, whatever --yes or an
        # earlier "always" said: an injected instruction must not slip into a memory that outlives the session
        # so is a change to an instruction file (SHH.md, AGENTS.md, SHH.local.md or a file they import): its text
        # steers every later session in the project, so no earlier answer may stand in for the user's look at it
        memory_once = call.name in MEMORY_WRITE_TOOLS and self.web_tainted
        instruction = self._instruction_write(call.name, call.arguments)
        # and so is a change to a file that runs or is read later outside the sandbox (a shell start-up file, a
        # dot-file of the home directory, a launchd agent) or to anything inside a .git directory (hooks,
        # config), whatever --yes, auto mode or an "always" said: what it adds runs with the user's full
        # permissions, in every new shell or git command
        outside = self._outside_write(call.name, call.arguments)
        once = memory_once or instruction or bool(outside)
        why = ("a memory change after web content" if memory_once
               else "a change to an instruction file" if instruction else outside)
        if call.name in _FILE_WRITE_TOOLS:  # checked again on the real path once the file is open (_recheck_write)
            asked = self._asked_real(call.arguments) if once else None
            access = replace(access, recheck=partial(self._recheck_write, call.arguments.get("path"), asked))
        with _scope.using(access):
            detail = self._permission_detail(call.name, call.arguments, instruction=instruction)
        record = None
        if call.name == "Bash":
            decision, run = self._bash_decision(call, tool, detail)
            # the scan's changes come back as data, the moment it has them (_protected_report)
            record = ProtectedRecord(call.name)
            access = replace(access, bash=replace(run, on_protected=partial(self._protected_report, record),
                                                  secret_words=self.secret_words))
        else:
            decision = self.permissions.check(call.name, tool.summarize(call.arguments, full=True), detail, once=once,
                                              why=why)
        if not decision.allowed:  # an answer: a stopped batch raises KeyboardInterrupt instead (subagent.py)
            self.ui.warn(f"  {decision.reason}")
            return self._denied(call, tool.summarize(call.arguments), decision.reason)
        if self._cancelled():  # the batch may have been stopped while the user was being asked
            raise KeyboardInterrupt
        if record is not None:
            self._protected[call.id] = record
        self.ui.set_status(TOOL, call.name)
        started = self.clock()
        try:
            ok, text = run_tool(call.name, call.arguments, self.cwd, self.tools, access=access)
        except CommittedInterrupt as e:  # Ctrl-C during a memory write that went through: report it, then stop
            text = redact(plain_text(str(e.result)))
            self.ui.set_status(IDLE)
            self._show_result(True, text, self.clock() - started)
            self._agent_results[call.id] = ("ok", text)
            raise KeyboardInterrupt from None
        except KeyboardInterrupt:  # a file the command created is not kept unasked: moved aside, then stop
            if record is not None and decision.reason != APPROVED_BY_USER:
                self._settle_created(record, ask=False)
            raise
        if record is not None and decision.reason != APPROVED_BY_USER:
            self._settle_created(record, ask=True)
        status = "ok" if ok else "error"
        if record is not None and record.changes:
            record.result = (status, text)  # what a Ctrl-C from here on leaves the model (_interrupted_call)
        self.ui.set_status(IDLE)
        self._show_result(ok, text, self.clock() - started)
        return status, text

    def _protected_report(self, record: ProtectedRecord, changes: list, result: str, ok: bool) -> None:
        """tools.bash_tool's report of protected changes, the moment the scan has them and with Ctrl-C held
        off: kept for the model first (the warning goes in with the call's result, whatever ends the call),
        then shown, loudly, before the result's preview and whatever the command printed."""
        record.changes = list(changes)
        record.result = ("ok" if ok else "error", redact(plain_text(result)))
        keep = getattr(self.ui, "protected_changes", None)  # a sub-agent's: also for the parent's model
        if keep is not None:
            keep(record.changes)
        self._protected_alarm(record.changes)

    def _protected_alarm(self, changes: list) -> None:
        # alarm, not warn: a sub-agent's UI shows it even without --verbose and after its batch was stopped
        alarm = getattr(self.ui, "alarm", self.ui.warn)
        for ln in protected_alarm_lines(changes):
            alarm(ln)

    def _bash_decision(self, call: ToolCall, tool: Tool, detail: str):
        """(Decision, tools.BashRun) for a Bash call. In the sandbox: the usual Bash question (--allow-bash and
        "always" answer it), then, for network: true, a question of its own ("always" for the session; --yes
        and --allow-bash never answer it; none with sandbox.network_default, unless auto mode is on). Outside the
        sandbox (sandbox: false, or the sandbox is not available here): one explicit question for this very call,
        which nothing else answers and which is denied without a terminal. --no-sandbox: the usual question,
        nothing more."""
        from .tools import BashRun, bash_flags

        session = self.permissions.bash_sandbox
        summary = tool.summarize(call.arguments, full=True)  # shown whole above the question
        network, sandboxed = bash_flags(call.arguments)  # checked by the precheck already
        if getattr(session, "sealed", False):  # the precheck refused anything else; this is the backstop
            from .permissions import Decision
            from .tools import SEALED_REFUSAL

            if network or not sandboxed or not session.available()[0]:
                return Decision(False, SEALED_REFUSAL), BashRun(sandboxed=True, network=False, session=session)
            return self.permissions.check(call.name, summary, detail), BashRun(sandboxed=True, network=False,
                                                                                session=session)
        if not session.enabled:
            run = BashRun(sandboxed=False, network=True, session=session, why_unsandboxed=session.disabled_by)
            return self.permissions.check(call.name, summary, detail), run
        ok, why = session.available()
        if not sandboxed or not ok:
            lines = [detail] if detail else []
            if not ok:
                lines.append(f"  The OS sandbox is not available: {why}")
                self.ui.warn(f"  the OS sandbox is not available: {why}")
            # our own warning, its key words bold on a terminal (ui.emph sanitises the rest as before)
            lines.append(emph("  This command runs ", Bold("OUTSIDE the sandbox"), ", with your full permissions: "
                              "every file you can read or change, your keys and credentials, the network."))
            no_terminal = ("permission denied: running a command outside the OS sandbox needs the user's answer at "
                           "a terminal for each command (--yes, --allow-bash and \"always\" do not cover it)")
            if not ok:
                no_terminal += f". The sandbox is not available here: {why}"
            decision = self.permissions.ask("Bash outside the sandbox", emph(*_joined(lines)),
                                            "Run it unsandboxed?", always_ok=False, no_terminal=no_terminal)
            if decision.allowed:
                self.ui.warn("  running UNSANDBOXED, with your full permissions")
            label = "approved by the user" if ok else "approved by the user; the sandbox is not available"
            return decision, BashRun(sandboxed=False, network=True, session=session, why_unsandboxed=label)
        decision = self.permissions.check(call.name, summary, detail)
        # in auto mode the network is asked even with sandbox.network_default: commands go through unseen there
        auto = bool(getattr(self.permissions, "auto", False))
        if decision.allowed and network and (not session.network_default or auto):
            warning = _NETWORK_WARNING_LINUX if sys.platform.startswith("linux") else _NETWORK_WARNING_MAC
            decision = self.permissions.ask(
                "Bash with network", emph(*_joined([detail, warning] if detail else [warning])), NETWORK_QUESTION,
                no_terminal="permission denied: a Bash command with network access needs the user's answer at a "
                            "terminal (or an \"always\" given there earlier); --yes and --allow-bash do not cover "
                            "it" + (". In auto mode it is asked even with sandbox.network_default" if auto else
                                    ". sandbox.network_default in the user settings turns the network on for every "
                                    "command"))
        return decision, BashRun(sandboxed=True, network=network, session=session)

    def _scope_targets(self, call: ToolCall) -> list[tuple[_scope.Target, str, Path, str]]:
        """(target, state, real path, reason) for each path a file tool call names; state is "ok", "outside"
        or "refused" (scope.Scope.classify). [] for other tools or arguments no tool would accept."""
        if call.name not in _scope.SCOPED_TOOLS or not isinstance(call.arguments, dict):
            return []
        try:
            targets = _scope.call_targets(call.name, call.arguments, self.cwd)
            return [(t, *self.scope.classify(t.path, write=t.verb == "write")) for t in targets]
        except (OSError, ValueError, RuntimeError, ToolError):
            return []

    def _scope_access(self, call: ToolCall, tool: Tool) -> _scope.Access | tuple[str, str]:
        """Before a file tool runs: refuse an always-refused path, ask about each path outside the allowed
        directories (one question per path; "always" widens the session's scope, "yes" grants this call only).
        Returns the call's Access, or the (status, text) result when it must not run."""
        grants = []
        for t, state, real, reason in self._scope_targets(call):
            if state == "refused":
                what = (f"{reason}, which the file tools never change" if reason in _scope.OWN_CODE_REASONS
                        else f"an always-refused sensitive path ({reason})")
                self.ui.warn(f"  {call.name} refused: {t.path} is {what}; it cannot be approved")
                return "error", redact(plain_text(_scope.refused_message(t.path, reason)))
            if state == "outside":
                is_dir = real.is_dir()
                directory = real if is_dir else real.parent
                decision = self.permissions.ask_path(call.name, t.verb, real, directory)
                if not decision.allowed:
                    self.ui.warn(f"  {decision.reason}")
                    return self._denied(call, tool.summarize(call.arguments), decision.reason)
                if not self.scope.allows(real, write=t.verb == "write"):
                    grants.append((real, is_dir))
        return _scope.Access(self.scope, tuple(grants), write=call.name in _scope.WRITE_TOOLS,
                             sandbox=getattr(self.permissions, "bash_sandbox", None))

    def _web_call(self, call: ToolCall) -> tuple[str, str]:
        """WebSearch or WebFetch (web/webtools.py): its own questions, one per query or URL; a "no" is a denial
        like any other. May raise KeyboardInterrupt, and VerificationError when the reader's reply fails."""
        started, self.web_asked_secs = self.clock(), 0.0
        try:
            status, text = run_web_call(self, call.name, call.arguments)
        except WebDenied as d:
            self.ui.set_status(IDLE)
            self.ui.warn(f"  {d.reason}")
            return self._denied(call, d.summary, d.reason)
        self.ui.set_status(IDLE)
        secs = self.clock() - started - self.web_asked_secs  # without the time its questions waited for an answer
        if status != "ok":
            self._show_result(False, text, secs)
        elif tool_suffix(secs):
            self.ui.info(f"  {call.name} done in {fmt_secs(secs)}")
        return status, text

    def _repair_message(self, problems: list[str]) -> str:
        names = ", ".join(self.tools)
        return ("Your last reply contained a tool call I could not use, so none of its tool calls were run:\n"
                + "\n".join(f"- {p}" for p in problems)
                + f"\n\n{FORMAT_REMINDER}\nAvailable tools: {names}.\n"
                "Please resend every tool call from that reply in the correct format, or answer in plain "
                "text if you do not need a tool.")

    # ------------------------------------------------------------ streaming

    def _stream_reply(self) -> str | TurnResult:
        """Stream one reply. Returns the full text, or a TurnResult when the turn must end."""
        speech = self._speech()
        if speech is None:
            return self._stream_whole_reply()
        self.ui.on_shown = speech.feed  # speak only what the screen shows (and the gate allows)
        try:
            return self._stream_whole_reply()
        finally:
            self.ui.on_shown = None

    def _stream_whole_reply(self) -> str | TurnResult:
        """One reply, asked to go on when it hit max_tokens (_continue_cut)."""
        self.last_reply_cut = False
        self.partial_text = ""
        self._failed_sends = 0  # one budget of MAX_ATTEMPTS failed sends for the reply and its continuations
        reply = self._stream_retrying()
        if isinstance(reply, TurnResult) or getattr(self.backend, "last_finish_reason", None) != "length":
            return reply
        return self._continue_cut(reply)

    def _stream_retrying(self) -> str | TurnResult:
        """_stream_one_reply, sent again when a sub-agent's reply broke off half way (ConnectionDropped after
        part of it arrived; the backend itself resends what failed before anything arrived). What arrived is
        thrown away, never used, and the request goes out again after the backend has attested the enclave again
        (a drop mid-reply takes the session out of use), so the reply is checked from scratch. The main agent
        does not do this: its text is on the screen already, so its turn ends with a plain message instead.

        The agent and the backend share one budget: the backend is told how many sends of this reply have
        failed so far (share_attempts) and counts on from there, so a reply, its resends, the backend's own
        retries and the continuations of a cut reply (_continue_cut) together fail at most MAX_ATTEMPTS times."""
        while True:
            reply = self._stream_one_reply()
            if not isinstance(reply, _Dropped):
                if not isinstance(reply, TurnResult):
                    self._failed_sends = max(self._failed_sends, int(getattr(self.backend, "failed_sends", 0) or 0))
                return reply
            self._failed_sends = max(self._failed_sends + 1, reply.error.attempts)
            if self._failed_sends >= MAX_ATTEMPTS or self._cancelled():
                return self._transport_failed(reply.error, attempts=self._failed_sends)
            delay = jittered(RETRY_DELAYS[min(self._failed_sends - 1, len(RETRY_DELAYS) - 1)])
            why = (f"{CONNECTION_DROPPED}; retrying in {delay:.0f}s "
                   f"(attempt {self._failed_sends + 1} of {MAX_ATTEMPTS})")
            self.ui.set_status(WAIT, why)
            self.ui.note(why)
            if self._retry_wait(delay):
                return TurnResult("cancelled")

    def _retry_wait(self, delay: float) -> bool:
        """Wait before sending a reply again; True if the batch was stopped meanwhile."""
        if self.cancel is not None:
            return self.cancel.wait(delay)
        time.sleep(delay)
        return False

    def _transport_failed(self, e: TransportError, *, attempts: int = 1) -> TurnResult:
        """The request could not get through (a busy front end, the network), after every retry: one plain
        line, and the turn (or this sub-agent) ends. Never a verification failure: nothing of a reply was used."""
        text = str(e)
        if attempts > 1 and "gave up after" not in text:
            text += f"; gave up after {attempts} attempts"
        dropped = isinstance(e, ConnectionDropped)
        if dropped and self.depth == 0:
            sign = "⚠" if getattr(self.ui, "utf8", True) else "!"
            self.ui.error(f"{sign} The connection to the enclave dropped mid-reply; the partial reply was discarded "
                          "and nothing it asked for was run.")
        else:
            self.ui.error(f"Couldn't get a reply: {text}.")
        return TurnResult("backend_error", reason=text, dropped=dropped)

    def _continue_cut(self, reply: str) -> str | TurnResult:
        """The reply stopped at max_tokens (finish_reason "length"). A tool call it was writing is incomplete and
        is not run (CUT_IN_CALL); a reply with no text at all spent the cap on reasoning (CUT_IN_REASONING); both
        end the turn with a clear reason. A final answer is asked to go on, up to MAX_CONTINUATIONS times, and
        the parts are joined; if it is still cut after that, CUT_MARK goes at its end and last_reply_cut is set."""
        if self._native_calls:
            return self._cut(CUT_IN_CALL, reply)
        if not reply.strip():
            return self._cut(CUT_IN_REASONING, reply)
        parts = [reply]
        for _ in range(MAX_CONTINUATIONS):
            self.history.append({"role": "assistant", "content": "".join(parts)})
            self.history.append({"role": "user", "content": CONTINUE_PROMPT})
            self._continuing = True
            try:
                more = self._stream_retrying()
            finally:
                self._continuing = False
                del self.history[-2:]
            if isinstance(more, TurnResult):
                self.partial_text = "".join(parts)
                return more
            parts.append(more)
            if getattr(self.backend, "last_finish_reason", None) != "length":
                return "".join(parts)
            if self._native_calls:  # it went on into a tool call and was cut inside that one
                return self._cut(CUT_IN_CALL, "".join(parts))
        self.last_reply_cut = True
        self.ui.ensure_newline()
        self.ui.warn(CUT_MARK)
        return "".join(parts).rstrip() + "\n\n" + CUT_MARK

    def _cut(self, reason: str, text: str) -> TurnResult:
        self._native_calls = []
        self.partial_text = text
        hint = ("raise --max-tokens or lower --effort" if self.depth == 0
                else "raise the Agent call's max_tokens or lower its effort")
        self.ui.ensure_newline()
        self.ui.error(f"Stopped: {reason} ({hint}).")
        return TurnResult("cut", text, reason=reason)

    def _stream_one_reply(self) -> str | TurnResult | _Dropped:
        content: list[str] = []
        filt = StreamFilter()
        shown_calls = 0
        in_reasoning = False
        reasoning: list[str] = []
        stream = None
        thought = 0
        thought_chars = 0
        writing = False
        received = False  # the request reached the server: count its tokens even if the reply is cut off
        self._native_calls = []
        self.last_reasoning = ""
        if self._cancelled():
            return TurnResult("cancelled")
        stop = self._auto_compact()
        if stop is not None:
            return stop
        speech = self._speech()
        if speech is not None:
            # chunk-by-chunk speech only where the backend authenticates each chunk; otherwise held to the end
            speech.begin(bool(getattr(self.backend, "per_chunk_authenticated", False)))
        timing = ReplyTiming(self.clock())
        if self.depth == 0 and hasattr(self.ui.status, "set_anchor"):
            self.ui.status.set_anchor(timing.started)  # the status line counts from the start of the reply
        share = getattr(self.backend, "share_attempts", None)
        if share is not None:
            share(self._failed_sends)  # sends of this reply that failed already: the backend counts on from there
        try:
            if self.native:
                stream = self.backend.chat_stream(list(self.history), max_tokens=self.max_tokens,
                                                  tools=None if self._no_tools else self.tool_schemas(),
                                                  **self._sampling())
            else:
                stream = self.backend.chat_stream(list(self.history), max_tokens=self.max_tokens,
                                                  **self._sampling())
            for event in stream:
                received = True
                if self._cancelled():
                    raise KeyboardInterrupt  # handled below: the stream is closed and the reply discarded
                if event.text or event.kind == "tool_calls":
                    timing.token(self.clock())
                if event.kind == "tool_calls":
                    self._native_calls = [dict(c) for c in event.calls or []]
                    continue
                if event.kind == "reasoning":
                    thought_chars += len(event.text or "")
                    reasoning.append(event.text or "")
                    if self.show_reasoning and event.text:
                        in_reasoning = True
                        self.ui.write(event.text, "dim")
                    elif event.text:
                        thought += len(event.text)
                        self.ui.set_status(THINK, count=thought)
                    continue
                if not writing and event.text:
                    writing = True
                    self.ui.set_status(WRITE)
                if in_reasoning:
                    self.ui.ensure_newline()
                    in_reasoning = False
                content.append(event.text)
                if self.native:
                    self._reply(event.text)
                    continue
                self._reply(filt.feed(event.text))
                if filt.calls_seen and not shown_calls:  # once per reply, however many calls it batches
                    shown_calls = 1
                    self.ui.ensure_newline()
                    self.ui.write("… preparing tool call\n", "dim")
            self._reply(filt.flush())
            self.ui.end_reply()
        # What happens to the part of the reply the Markdown renderer still holds back (an unfinished
        # paragraph, table or code block) when the stream stops early. Raw mode prints text as it arrives, so
        # there everything that reached ui.reply is already on screen; Markdown mode keeps the same rule:
        #  * Ctrl-C: the user asked to stop, so the held part is dropped, not printed after the fact;
        #  * a verification failure: the held part is dropped and never printed, with a note saying how many
        #    characters went: after a failed check nothing more of the reply should reach the screen;
        #  * a backend error mid-stream (a reply cut short, typically): every chunk that reached ui.reply had
        #    been decrypted (and, on Tinfoil, authenticated) and raw mode would have shown it, so the held
        #    part is printed as plain text (not rendered, so it does not look like a finished reply) right
        #    before the error that says the reply was discarded.
        except KeyboardInterrupt:
            self.ui.set_status(IDLE)
            self._clear_anchor()
            if speech is not None:
                speech.abort()
            self._record_cancelled(received, content, thought_chars)
            self.ui.discard_reply()
            try:
                close_stream = getattr(stream, "close", None)
                if close_stream is not None:
                    close_stream()
            except Exception:  # noqa: BLE001 - the reply is being thrown away anyway
                pass
            self.ui.ensure_newline()
            self.ui.warn(escwatch.cancel_notice("the partial reply was discarded."))
            self.cancel_noticed = True  # the REPL then adds no second "interrupted" line (cli._turn)
            return TurnResult("cancelled")
        except VerificationError as e:
            self.ui.set_status(IDLE)
            self._clear_anchor()
            if speech is not None:
                speech.abort()
            self._native_calls = []
            if self.raise_verification:
                self.ui.discard_reply()
                self._stop_siblings()
                raise
            dropped = self.ui.discard_reply()
            self.ui.ensure_newline()
            if dropped:
                self.ui.warn(f"{approx_tokens(dropped)} of unverified text discarded (never shown).")
            # a re-attestation that failed before anything was sent has been shown in full (show_renewal)
            return self._verification_failed(None if getattr(e, "shown", False) else str(e), cause=str(e))
        except ProviderRefusal as e:  # out of credit, key rejected, rate limited: the turn ends, the model is not told
            self.ui.set_status(IDLE)
            self._clear_anchor()
            if speech is not None:
                speech.abort()
            self._native_calls = []
            self.ui.discard_reply()
            if self.raise_verification and e.kind == RATE_LIMIT:
                # a sub-agent still rate limited after the backend's retries: it alone fails, its siblings go on
                self.refusal = e
                return TurnResult("provider_refused", reason=rate_limited_text(e))
            if self.raise_verification:  # out of credit, key rejected: stop the batch, the parent's turn says it
                self._stop_siblings()
                raise
            if self._cancelled():
                self._record_cancelled(received, content, thought_chars)
                return TurnResult("cancelled")
            self.refusal = e
            return TurnResult("provider_refused")
        except TransportError as e:  # a busy front end or the network, after the backend's own retries
            self.ui.set_status(IDLE)
            self._clear_anchor()
            if speech is not None:
                speech.abort()
            self._native_calls = []
            self._record_cancelled(received, content, thought_chars)  # the prompt was probably billed
            self.ui.discard_reply()  # never used: what arrived of a broken reply is not shown either
            self.ui.ensure_newline()
            if self._cancelled():
                return TurnResult("cancelled")
            if isinstance(e, ConnectionDropped) and self.depth > 0:
                return _Dropped(e)  # _stream_retrying sends it again
            # e.attempts counts on from the sends of this reply that failed before (share_attempts)
            return self._transport_failed(e, attempts=max(e.attempts, self._failed_sends + 1))
        except (BackendError, SamplingError) as e:  # SamplingError: the backend refused a parameter before sending
            self.ui.set_status(IDLE)
            self._clear_anchor()
            if speech is not None:
                speech.abort()
            if self._cancelled():  # cut off by us (the batch was stopped), not a failure of the request
                self._record_cancelled(received, content, thought_chars)
            self.ui.flush_reply_plain()
            self.ui.ensure_newline()
            # a service attestation needs is down: say which, in plain words (it says nothing was sent and that
            # the next message tries again), never as a failed check
            self.ui.error(f"error: {e}" if isinstance(e, ChecksUnavailable) else f"Backend error: {e}", wrap=True)
            return TurnResult("backend_error", unreachable=isinstance(e, EnclaveUnreachable))

        self.ui.set_status(IDLE)
        self._clear_anchor()
        verification = self.backend.last_verification()
        problem = self._verification_problem(verification)
        if problem or verification is None:  # (no verification always is a problem)
            if speech is not None:
                speech.abort()
            self._native_calls = []
            if self.raise_verification:
                self._stop_siblings()
                self.backend.drop_session()
                raise VerificationError(problem)
            return self._verification_failed(problem)
        if speech is not None:
            speech.commit()  # verified: speak the rest, or (end-authenticated backends) all of it
        self._record_usage(content, thought_chars)
        self.ui.ensure_newline()
        line = self.verification_line(verification)
        self.verification_log.append({"agent": self.label, "model": self.model,
                                      "byte_binding": verification.byte_binding_ok,
                                      "strict": strict_reply(verification), "line": line,
                                      "grace": getattr(verification, "release_grace", ""),
                                      "withdrawn": getattr(verification, "release_withdrawn", "")})
        usage = getattr(self.backend, "last_usage", None)
        timing.finish(self.clock(), usage.get("completion_tokens") if isinstance(usage, dict) else None)
        self.last_reply_timing = timing
        if self.depth == 0 and self.turn_timing is not None:
            self.turn_timing.replies.append(timing)
        self._verified(line + self._reply_stats(timing, content))
        self.last_reasoning = "".join(reasoning)  # verified with the rest of the reply
        return "".join(content)

    def _clear_anchor(self) -> None:
        if self.depth == 0 and hasattr(self.ui.status, "set_anchor"):
            self.ui.status.set_anchor(None)

    def _record_usage(self, content: list[str], thought_chars: int) -> None:
        """Count a verified reply: the server's usage (this thread's), or an estimate if it sent none."""
        calls = sum(len(c.get("name") or "") + len(c.get("arguments") or "") for c in self._native_calls)
        req = self.usage.record_response(self.label, getattr(self.backend, "last_usage", None),
                                         getattr(self.backend, "usage_provenance", "unverified"),
                                         messages=self.history,
                                         reply_chars=sum(map(len, content)) + thought_chars + calls,
                                         model=self.model)
        if self._compact_retry_estimated and self._compact_retry_at is not None and req.provenance != ESTIMATED:
            # the first prompt counted by the server after a compaction that could not get under the threshold:
            # wait from that count, or an estimate that came in low would trigger another compaction at once
            self._compact_retry_at = req.prompt + max(1, int(self.context_window() * COMPACT_RETRY_GROWTH))
            self._compact_retry_estimated = False

    def _record_cancelled(self, received: bool, content: list[str], thought_chars: int) -> None:
        """Count a reply cut off by Ctrl-C or a stopped batch: the server's usage if it sent any before the
        cut, else an estimate, but only once something came back (so the prompt was processed). Nothing
        received means nothing was billed, and any usage the backend still holds belongs to an earlier reply.
        Marked as cancelled."""
        if not received:
            return
        usage = getattr(self.backend, "last_usage", None)
        provenance = getattr(self.backend, "usage_provenance", "unverified") if usage else ESTIMATED
        self.usage.record_response(self.label, usage, provenance, messages=self.history,
                                   reply_chars=sum(map(len, content)) + thought_chars, cancelled=True,
                                   model=self.model)

    def _verified(self, line: str) -> None:
        """Called once per reply that passed verification, with its status line. The turn's single ✓ line
        (_show_verified) sums them up; --verbose also prints each one."""
        self.responses_verified += 1
        if self.verbose:
            self.ui.info(line)

    def _reply_stats(self, timing: ReplyTiming, content: list[str]) -> str:
        """' · 3.2s · first token 0.8s · 52 tok/s · 41 tokens' for the --verbose per-reply line (estimated from
        the characters, '~40 tokens', if the server sent no usage)."""
        stats = f" · {timing.describe()}"
        usage = getattr(self.backend, "last_usage", None)
        tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
        if isinstance(tokens, int) and not isinstance(tokens, bool):
            return stats + f" · {tokens} tokens"
        chars = sum(len(c) for c in content)
        return stats + (f" · {approx_tokens(chars)}" if chars else "")

    def show_renewal(self, r: Renewal) -> None:
        """The outcome of a re-attestation a request waited for, under its reason line: one ✓ line with the
        checks that passed and how long it took (and what came from a cache, if anything), every check with
        --verbose. A failure lists every check as the startup does, then says nothing was sent."""
        from .banner import check_tone

        sep = " · " if getattr(self.ui, "utf8", True) else " - "
        if r.ok and r.report is not None:
            checks = r.report.checks
            line = f"{r.model} re-attested: {len(checks)}/{len(checks)} checks{sep}{r.seconds:.1f}s"
            if r.report.reused:
                line += f"{sep}reused {', '.join(r.report.reused)}"
            self.ui.check(True, line)
            if self.verbose:
                for c in checks:
                    self.ui.check(c.ok, c.name + (f": {c.detail}" if c.detail else ""), tone=check_tone(c))
            return
        passed = sum(c.ok for c in r.checks)
        head = f"{r.model} re-attestation failed" + (f": {passed}/{len(r.checks)} checks passed" if r.checks else "")
        self.ui.check(False, f"{head}{sep}{r.seconds:.1f}s")
        for c in r.checks:
            self.ui.check(c.ok, c.name + (f": {c.detail}" if c.detail else ""), tone=check_tone(c))
        error = ' '.join(r.error.split()).rstrip('.')
        if layout_unsupported(error) and error.startswith("every "):  # already says nothing was sent
            self.ui.error(f"ATTESTATION FAILED: {error}. This turn was stopped.", wrap=True)
            return
        self.ui.error(f"ATTESTATION FAILED: {error}. Nothing was sent to that enclave, and this turn was stopped.",
                      wrap=True)

    def _verification_failed(self, problem: str | None = None, *, what: str = "that reply",
                             outcome: str = DISCARDED, cause: str | None = None) -> TurnResult:
        """End the turn after a reply failed verification: drop the attested session and say so, once, in red
        (`problem` None: the caller has already said it; `cause`, the failure's text all the same, for choosing
        the advice). The REPL adds VERIFICATION_NEXT (cli._turn), or OUTDATED_NEXT when `outdated`."""
        self.backend.drop_session()  # the backend already does this; repeated here to fail closed
        if problem is not None:
            self.ui.error(verification_failed_text(problem, utf8=getattr(self.ui, "utf8", True), what=what,
                                                   outcome=outcome))
        # never a dropped connection: that is a TransportError (TurnResult "backend_error", dropped), whatever
        # a verification failure's message says
        return TurnResult("verification_failed",
                          outdated=(problem is not None and (policy_outdated(problem) or layout_unsupported(problem)))
                          or (cause is not None and layout_unsupported(cause)))

    def _verification_problem(self, v: ResponseVerification | None) -> str:
        # The backend raises on failure; this is a second, fail-closed look at its result.
        if v is None:
            return "the backend reported no verification result for this response"
        if not v.signature_ok:
            return v.detail or "response signature did not verify"
        if v.byte_binding_ok is not True:
            return v.detail or "the response bytes are not bound to the attested key"
        failed = [c for c in v.checks if not c.ok]
        if failed:
            return "; ".join(f"{c.name}: {c.detail}" for c in failed)
        return ""

    def verification_line(self, v: ResponseVerification) -> str:
        custom = self.backend.describe_verification(v)
        if custom:
            return custom
        report = getattr(self.backend, "last_report", None)  # current after a re-attestation
        addr = getattr(report, "signing_address", "") or self.signing_address
        who = f" ({addr[:6]}…{addr[-4:]})" if len(addr) > 12 else (f" ({addr})" if addr else "")
        binding = "ok" if v.byte_binding_ok is True else "not bound"  # an unbound reply is rejected before this
        return f"✓ signature ok{who}, byte binding: {binding}"

    # ------------------------------------------------------------ tools

    def _run_calls(self, parsed: ParseResult) -> tuple[list[str], bool]:
        results: list[str] = []
        for call in parsed.calls:
            self._call_counter += 1
            call.id = f"call_{self._call_counter}"
        todo = TODO_TOOL_NAME in self.tools
        self._begin_batch(parsed.calls)
        stopped = True  # also when an exception (a failed verification, a refusal) leaves the batch

        def add(call: ToolCall, status: str, text: str) -> None:
            self._count_result(call, status, text)
            text = self._with_warning(call.id, self._with_instructions(call, status, text))
            results.append(_result_block(call.name, call.id, status, text))

        try:
            for i, call in enumerate(parsed.calls):
                if self._denial:
                    add(call, *self._after_denial(call.id))
                    continue
                self._start_safe(parsed.calls, i)
                refusal = self._refusal(call.name)
                if refusal:
                    self.ui.set_status(IDLE)
                    self._show_call(call)  # the call's own line, as for every other call of the batch
                    self.ui.warn(f"  {refusal}")
                    add(call, "error", refusal)
                    continue
                if call.name != TODO_TOOL_NAME:
                    self._turn_calls += 1
                    self._last_doing = doing(call.name, call.arguments)
                try:
                    if call.name == TODO_TOOL_NAME and todo:
                        status, text = self._todo_call(call)
                    elif call.name == AGENT_TOOL_NAME:
                        status, text = self._agent_call(call, parsed.calls[i:])
                    elif call.name == STEPS_TOOL_NAME:
                        status, text = self._run_steps(call)
                    elif call.name == ASK_USER_NAME:
                        status, text = self._ask_user(call)
                    elif call.id in self._prefetched:
                        status, text = self._collect(call)
                    else:
                        self.ui.set_status(IDLE)
                        self._show_call(call)
                        status, text = self._execute(call)
                except KeyboardInterrupt:
                    self._cancel_pending()
                    add(call, *self._interrupted_call(call.id))
                    for rest in parsed.calls[i + 1:]:
                        add(rest, *self._interrupted_result(rest.id))
                    return results, True
                add(call, status, text)
            stopped = False
            return results, False
        finally:
            self._end_batch(stopped)

    # ------------------------------------------------------------ concurrent no-prompt calls

    def _is_safe(self, call: ToolCall) -> bool:
        """True for a call that needs no permission and may run at the same time as others (read-only and
        pure tools). TodoWrite and Agent keep their own, ordered paths."""
        tool = self.tools.get(call.name)
        return (tool is not None and not tool.gated and call.name not in GATED_TOOLS
                and call.name not in (AGENT_TOOL_NAME, TODO_TOOL_NAME, STEPS_TOOL_NAME, ASK_USER_NAME)
                and not self._refusal(call.name)
                and isinstance(call.arguments, dict)
                # a path outside the allowed directories needs a question, a refused one a message: in order
                and all(state == "ok" for _t, state, _r, _w in self._scope_targets(call)))

    def _begin_batch(self, calls: Sequence[ToolCall | None] = ()) -> None:
        """Before the calls of one reply: two or more get a box on screen (batchbox.py), opened here."""
        self._prefetched = {}
        self._box = None
        self._steps_run = set()
        # the tool names of the reply's calls ("" for one that does not parse): AskUser must be alone (_ask_user)
        self._reply_names = [c.name if c is not None else "" for c in calls]
        if calls and todo_calls(calls) == len(calls):  # a reply that only updated the todo list
            self.todo_stats["alone"] += len(calls)
        ordered = sum(self._steps_in(c) for c in calls)  # a Steps call counts as its steps
        # a Steps call counts as its steps; a TodoWrite call shows as the checklist, not as a call of the box
        shown = len(calls) - sum(1 for c in calls if self._steps_in(c)) + ordered - todo_calls(calls)
        if shown >= 2:
            utf8 = getattr(self.ui, "utf8", False) is True
            self._box = BatchBox(shown, self.clock(), utf8=utf8)
            line = start_line(shown, self._parallel_count(calls), utf8=utf8, ordered=ordered)
            opener = getattr(self.ui, "open_box", None)
            opener(line) if opener is not None else self.ui.info(line)

    def _parallel_count(self, calls: Sequence[ToolCall | None]) -> int:
        """How many calls of the batch run at the same time as another: runs of two or more no-prompt calls
        (_start_safe) and of two or more Agent calls (run_agents), as far as that can be told before any runs."""
        agents = self.depth < MAX_DEPTH and not getattr(self.backend, "reattest_every_request", False)

        def kind(c: ToolCall | None) -> str:
            if c is None or not c.id:
                return ""
            if c.name == AGENT_TOOL_NAME:
                return "agent" if agents else ""
            return "safe" if self._is_safe(c) else ""

        n, run, last = 0, 0, ""
        calls = [c for c in calls if c is None or c.name != TODO_TOOL_NAME]  # an update never splits a run
        for k in [*map(kind, calls), ""]:
            if k and k == last:
                run += 1
                continue
            n += run if run >= 2 else 0
            run, last = (1 if k else 0), k
        return n

    # ------------------------------------------------------------ ordered steps (the Steps tool)

    def _steps_in(self, call: ToolCall | None) -> int:
        """How many steps `call` runs: 0 unless it is a Steps call this agent has, with a list it can run."""
        if call is None or call.name != STEPS_TOOL_NAME or STEPS_TOOL_NAME not in self.tools:
            return 0
        steps, problem = parse_steps(call.arguments)
        return 0 if problem else len(steps)

    def _count_result(self, call: ToolCall | None, status: str, text: str) -> None:
        """A call's outcome for the batch's box: a Steps call that ran counted its steps itself (_run_steps); one
        that did not (skipped after a denial, stopped) counts as that many steps with its outcome."""
        if call is not None and (call.id in self._steps_run or call.name == TODO_TOOL_NAME):
            return
        for _ in range(max(1, self._steps_in(call))):
            self._batch_result(status, text)

    def _run_steps(self, call: ToolCall) -> tuple[str, str]:
        """Run a Steps call: its steps one after the other, each as an ordinary call through _execute (scope,
        questions, sandbox, protected-change scan: nothing is approved by being a step), stopping at the first
        that fails (step_failure). One result for the model, with a section per step. A list with an Agent or
        Steps call in it is refused before anything runs: sub-agents run side by side and ask in between each
        other, and their reports neither succeed nor fail, so they do not fit a chain that stops at the first
        failure; a Steps inside Steps would only nest what is already a flat list. May raise KeyboardInterrupt,
        leaving what the steps so far amounted to for _interrupted_call."""
        steps, problem = parse_steps(call.arguments)
        if not problem:  # a Bash step without its network decision stops the list before anything runs
            missing = [n for n, (name, args) in enumerate(steps, 1)
                       if name in self.tools and network_decision_missing(self.tools[name], args)]
            if missing:
                problem = f"step {missing[0]} is a Bash call without network: {STEP_NETWORK_MISSING}"
        updates = step_updates(call.arguments) if not problem else []
        self.ui.set_status(IDLE)
        self.show_update(call.update)
        if problem:
            problem = plain_text(problem)  # escaped with the rest of the result, like any call's (_with_instructions)
            self.ui.set_status(IDLE)
            self.ui.tool(f"Steps ({problem})")
            self.ui.warn("  Steps refused; none of its steps was run.")
            return "error", f"Steps refused: {problem}. None of the steps was run."
        self._steps_run.add(call.id)
        total, parts, failed, denied = len(steps), [], None, False
        for n, (name, args) in enumerate(steps, 1):
            head = f"step {n}/{total} {escape_shh_tags(plain_text(name))}"
            if failed is not None:
                text = f"{STEP_NOT_RUN} {failed[0]} failed ({failed[1]})"
                self._batch_result("skipped", text)
                parts.append(f"## {head}: skipped\n{text}")
                continue
            step = ToolCall(name, args, f"{call.id}.{n}", updates[n - 1])
            self.ui.set_status(IDLE)
            self._step_prefix = f"{n}/{total} "
            try:
                refusal = self._refusal(name) or ("" if name in self.tools else
                                                  f"unknown tool {name!r}; available: {', '.join(self.tools)}")
                self._tool_line(step)
                if refusal:
                    self.ui.warn(f"  {refusal}")
                    status, text = "error", refusal
                else:
                    status, text = self._execute(step)
            except KeyboardInterrupt:
                status, text = self._interrupted_call(step.id)
                parts.append(f"## {head}: {status}\n{self._with_warning(step.id, escape_shh_tags(text))}")
                parts += [f"## step {k}/{total}: not run: the user interrupted" for k in range(n + 1, total + 1)]
                self._committed([step.id])
                self._agent_results[call.id] = ("error", "\n\n".join(parts))
                raise
            finally:
                self._step_prefix = ""
            why = self._denial_phrase() if status == "denied" else step_failure(name, status, text)
            if why:
                failed, denied = (n, why), denied or status == "denied"
                status = "error" if status == "ok" else status
            self._batch_result(status, text)
            text = self._with_warning(step.id, self._with_instructions(step, status, text))
            self._committed([step.id])
            parts.append(f"## {head}: {status}\n{text}")
        overall = "denied" if denied else "error" if failed is not None else "ok"
        return overall, "\n\n".join(parts)

    def _tool_line(self, call: ToolCall) -> None:
        """A call's own line; a step's starts with its number ("2/3")."""
        self._show_call(call)

    def _show_call(self, call: ToolCall) -> None:
        """A call's own line (a step's starts with its number, "2/3"), with the model's update for it above it."""
        self.show_update(call.update)
        self.ui.tool(self._step_prefix + summarize_call(call))

    def show_update(self, update: str) -> None:
        """The model's update on a call (toolcalls.UPDATE_PARAM, already one clean line): a dim line on the main
        agent's screen, the activity on a sub-agent's status row (subagent.SubUI.model_update)."""
        shown = getattr(self.ui, "model_update", None)
        if update and callable(shown):
            shown(update)

    def _batch_result(self, status: str, text: str) -> None:
        if self._box is not None:
            self._box.add(status, text)

    def _start_safe(self, calls: Sequence[ToolCall | None], i: int) -> None:
        """Before call i of a batch: if it starts a run of no-prompt calls that has not been started, start
        that run (up to the next gated, Agent, TodoWrite or unparseable call) on a small thread pool. Results
        are still collected, shown and sent back in call order. A later run only starts once every call
        before it has finished, so a Read after an Edit sees the edit, and nothing after a denial runs."""
        first = calls[i]
        if first is None or first.id in self._prefetched or not self._is_safe(first) or self._cancelled():
            return
        run = []
        for c in calls[i:]:
            if c is not None and c.name == TODO_TOOL_NAME:
                continue  # instant and independent of the rest: it never splits a run
            if c is None or not c.id or not self._is_safe(c):
                break
            run.append(c)
        if len(run) < 2:  # a single call runs inline, like any other
            return
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=MAX_TOOL_THREADS, thread_name_prefix="tool")
        for c in run:
            self._prefetched[c.id] = self._pool.submit(self._timed_tool, c)
        names = ", ".join(dict.fromkeys(c.name for c in run))
        self._batch_label = f"{len(run)} tools ({names})"
        self.ui.set_status(TOOL, self._batch_label)

    def _timed_tool(self, call: ToolCall) -> tuple[bool, str]:
        """run_tool on a pool thread, noting how long it ran (for the result line)."""
        started = self.clock()
        try:
            return run_tool(call.name, call.arguments, self.cwd, self.tools, access=_scope.Access(self.scope))
        finally:
            self._tool_secs[call.id] = self.clock() - started

    def _collect(self, call: ToolCall) -> tuple[str, str]:
        """Result of a call started by _start_safe, shown like any other. Ctrl-C raises KeyboardInterrupt."""
        fut = self._prefetched.pop(call.id)
        self.ui.set_status(IDLE)
        self._show_call(call)
        if not fut.done():
            self.ui.set_status(TOOL, self._batch_label)
        ok, text = self._wait(fut)
        self.ui.set_status(IDLE)
        self._show_result(ok, text, self._tool_secs.pop(call.id, None))
        return ("ok" if ok else "error"), text

    def _wait(self, fut: Future) -> tuple[bool, str]:
        while True:
            if self._cancelled():
                raise KeyboardInterrupt
            try:
                return fut.result(timeout=0.1)
            except TimeoutError:
                continue

    def _cancel_pending(self) -> None:
        """Calls of the batch that have not started yet will not start (those running finish)."""
        for fut in self._prefetched.values():
            fut.cancel()

    def _interrupted_call(self, call_id: str) -> tuple[str, str]:
        """Result of the call during which Ctrl-C came: an Agent call whose sub-agent had already finished
        keeps its report (run_agents stored it), a Bash command whose scan found protected changes what it
        amounted to (its warning goes in with it, _with_warning); anything else was interrupted."""
        rec = self._protected.get(call_id)
        if rec is not None and rec.name != AGENT_TOOL_NAME and rec.changes and rec.result is not None:
            return rec.result
        if call_id in self._agent_results:
            return self._agent_results.pop(call_id)
        return "error", "interrupted by the user"

    def _interrupted_result(self, call_id: str) -> tuple[str, str]:
        """After Ctrl-C: a call that had already finished keeps its result; one still running finishes on its
        own but its result is not waited for; the rest were not run."""
        if call_id in self._agent_results:  # a sub-agent of this batch that finished before the Ctrl-C
            return self._agent_results.pop(call_id)
        if call_id in self._agents_started:
            return "error", "interrupted by the user; the sub-agent had started and its result was discarded"
        fut = self._prefetched.pop(call_id, None)
        if fut is not None and fut.done() and not fut.cancelled():
            ok, text = fut.result()
            return ("ok" if ok else "error"), text
        if fut is not None and not fut.cancel():  # cancel() fails only for a call that has started
            return "error", "interrupted by the user; the call had started and its result was discarded"
        return "error", "not run: the user interrupted"

    def _end_batch(self, stopped: bool = False) -> None:
        """After the calls of one reply; `stopped`: Esc/Ctrl-C (or an exception) cut the batch off."""
        self._cancel_pending()
        self._prefetched = {}
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)  # a call still running finishes on its own
            self._pool = None
        box, self._box = self._box, None
        if box is not None:
            line = box.end(stopped=stopped, now=self.clock())
            closer = getattr(self.ui, "close_box", None)
            closer(line) if closer is not None else self.ui.info(line)

    def _permission_detail(self, name: str, args: dict, *, instruction: bool | None = None) -> str:
        """What the permission question shows above itself (_change_detail), with our warning line under it
        when a Write, Edit or MultiEdit targets a shell start-up file (startup_file_warning) or an instruction
        file (instructions.INSTRUCTION_WARNING; `instruction`: whether it does, when the caller knows already)."""
        detail = self._change_detail(name, args)
        if name not in ("Write", "Edit", "MultiEdit"):
            return detail
        for warning in (startup_file_warning(args.get("path"), self.cwd), git_dir_warning(args.get("path"), self.cwd)):
            if warning:
                detail = with_warning_line(detail, warning)
        if instruction is None:
            instruction = self._instruction_write(name, args)
        return with_warning_line(detail, INSTRUCTION_WARNING) if instruction else detail

    def _outside_write(self, name: str, args: Any) -> str:
        """For a Write, Edit or MultiEdit whose target runs or is read later outside the sandbox: why it is asked
        for this very call (the denial's wording without a terminal); "" for any other call."""
        if name not in _FILE_WRITE_TOOLS or not isinstance(args, dict):
            return ""
        if startup_file_warning(args.get("path"), self.cwd):
            return OUTSIDE_WHY
        if git_dir_warning(args.get("path"), self.cwd):
            return GIT_WHY
        return ""

    def _asked_real(self, args: Any) -> str | None:
        """The real path of the file the user was just asked about (None when it cannot be told)."""
        p = _call_path(args.get("path") if isinstance(args, dict) else None, self.cwd)
        try:
            return os.path.realpath(p) if p is not None else None
        except (OSError, ValueError):
            return None

    def _recheck_write(self, path: Any, asked: str | None, real: Path) -> str:
        """Access.recheck for a Write, Edit or MultiEdit: once the file is open, its real path is checked again
        with the same rules that decide whether a call is asked for itself (an instruction file, a file read or
        run outside the sandbox, a .git directory). A real target that needs that question, when the call did
        not get it for this very file (`asked`: the real path the user was asked about, None when not asked),
        refuses the write: something swapped the target after the check. "" lets it go on."""
        r = os.fspath(real)
        if asked is not None and r == asked:
            return ""
        tree = self.lazy_instructions if isinstance(self.lazy_instructions, InstructionTree) else None
        try:
            what = ("an instruction file" if is_instruction_file(r, self.cwd, tree)
                    else "a file read or run outside the sandbox" if persistence_reason_for(r, r)
                    else "inside a .git directory" if _sandbox_in_git_dir(r) else "")
        except (OSError, ValueError, RuntimeError):
            what = "a path that could not be checked"
        if not what:
            return ""
        shown = sanitize_line(str(path)) if isinstance(path, str) else "the file"
        return (f"{shown} turned out to be {sanitize_line(r)} once opened, {what}, which needs the user's answer for "
                "this very call; it changed after it was checked, so nothing was written")

    def _settle_created(self, record: ProtectedRecord, *, ask: bool) -> None:
        """After a Bash command that ran without the user's answer for it (auto mode, --allow-bash, an earlier
        "always"): each instruction file or start-up file it created (sandbox.ProtectedChange.created) is put to
        the user, "Keep it?". A no, no terminal, or `ask` False (Ctrl-C) moves it aside to
        <name>.shh-quarantined-<timestamp> (never deleted). What happened goes into the record, so the model
        hears it with the call's result."""
        created = [c for c in list(record.changes) if getattr(c, "created", "")]
        stopped = False
        for c in created:
            what = ("which shh-code reads as instructions" if c.created == "instruction"
                    else "which runs or is read outside the sandbox (at shell start, by git or your desktop)")
            shown = safe_text(c.path)  # made safe to print, as the alarm shows it
            keep = False
            if ask and not stopped:
                try:
                    decision = self.permissions.ask(
                        "a file created by a command", f"  The command created {shown}, {what}.", "Keep it?",
                        always_ok=False, no_terminal="no terminal to ask on", denial=False)
                    keep = decision.allowed
                except KeyboardInterrupt:  # Ctrl-C at the question: this file and the rest are moved aside
                    stopped = True
            if keep:
                record.changes.append(ProtectedChange(c.path, "was kept: the user said yes"))
                continue
            stamp = time.strftime("%Y%m%d-%H%M%S")
            aside = f"{c.path}.shh-quarantined-{stamp}"
            try:
                if os.path.lexists(aside):
                    aside = f"{aside}-{os.getpid()}-{int(time.time() * 1000) % 100000}"
                os.rename(c.path, aside)
            except OSError as e:
                line = (f"{c.path} could NOT be moved aside ({e.strerror or type(e).__name__}); remove it yourself "
                        "before starting another session")
            else:
                line = f"{c.path} was moved aside to {aside} (not kept; nothing was deleted)"
            change = ProtectedChange("", line)
            record.changes.append(change)
            self._protected_alarm([change])
        if stopped:
            raise KeyboardInterrupt

    def _instruction_write(self, name: str, args: Any) -> bool:
        """Whether this call is a Write, Edit or MultiEdit of an instruction file (instructions.is_instruction_file,
        with the session's startup snapshot of the files below the working directory)."""
        if name not in ("Write", "Edit", "MultiEdit") or not isinstance(args, dict):
            return False
        path = args.get("path")
        if not isinstance(path, str) or not path.strip():
            return False
        tree = self.lazy_instructions if isinstance(self.lazy_instructions, InstructionTree) else None
        try:
            return is_instruction_file(clean_path(path), self.cwd, tree)
        except (OSError, ValueError, RuntimeError):
            return True  # in doubt, warn and ask

    def _change_detail(self, name: str, args: dict) -> str:
        """What the permission question shows above itself: plain text, or (preview.StyledDetail) plain text that
        also carries a styled preview of the same lines for a terminal that can show it (preview.py). Styling
        that fails for any reason leaves the plain detail."""
        if name == "Edit" and isinstance(args.get("old_string"), str) and isinstance(args.get("new_string"), str):
            # real file line numbers in the hunk headers when the edit applies; else the strings alone. A
            # shell-like file keeps its "\r" on screen (the shell keeps it too: a \ before it continues nothing)
            edits = [(args["old_string"], args["new_string"], args.get("replace_all") is True)]
            shell = self._shell_like(args.get("path"), edits)
            lines = edit_preview(args.get("path"), edits, self.cwd, strip_cr=not shell)
            real = lines is not None
            parts = edit_parts(lines if lines is not None
                               else diff_lines(args["old_string"], args["new_string"], strip_cr=not shell),
                               30, "diff lines", _trimmed_note(args.get("path")), shell_rule=shell)
            # styled only for a diff of the file itself: one that cannot be read (missing, binary, over
            # MAX_PREVIEW_BYTES) or an edit that would not apply keeps the plain preview
            return self._styled_edit(args.get("path"), parts) if real else parts.plain()
        if name == "MultiEdit":
            shell = self._shell_like(args.get("path"), _multiedit_edits(args) or [])
            parts, real = _multiedit_parts(args, self.cwd, shell)
            return self._styled_edit(args.get("path"), parts) if real else parts.plain()
        if name == "Write" and isinstance(args.get("content"), str):
            content = args["content"]
            plain = plain_write_detail(str(args.get("path")), content)
            target = self._preview_target()
            if target is None or len(content) > MAX_STYLED_CHARS or "\x00" in content:  # huge or binary: plain
                return plain
            system, width = target
            draw = partial(write_preview, str(args.get("path")), content, self._exists(args.get("path")), system)
            try:
                styled = draw(width)
            except Exception:  # noqa: BLE001 - a styling bug costs the colours, never the question
                return plain
            return StyledDetail(plain, styled, draw, width)
        if name == "Bash":
            # every line of the command indented under the first, so none can start a row at column 0, where it
            # could pass for our own lines (a continuation marker, the question)
            # (and the network and unsandboxed questions, which show this same detail): blanks at a line's end
            # and tabs, which plain text does not show, get our note under the block, at an indent no line of
            # the command starts at ("echo \\ " then "rm -rf src" must not read as one continued echo); by the
            # shell rule, so any end other than printable ASCII is named (whitespace_note)
            command = str(args.get("command", ""))
            spaces = whitespace_note(command.split("\n"), shell_rule=True)
            return "  $ " + command.replace("\n", "\n    ") + (f"\n  {spaces}" if spaces else "")
        if name in MEMORY_WRITE_TOOLS and self.memory is not None:
            return self.memory.permission_detail(name, args)
        return ""

    def _shell_like(self, path: Any, edits: list[tuple[str, str, bool]] | None = None) -> bool:
        """Whether an Edit or MultiEdit of `path` has its line ends checked by the shell rule (preview.shell_like,
        on the path as the file tools use it, tools.clean_path). For a name without a suffix the file's first
        line decides, as it is now or as it would be after these `edits`, so an edit that adds a "#!" line (or
        takes one away) is judged as a script."""
        if not isinstance(path, str) or not path.strip():
            return False
        name = clean_path(path)
        if shell_like(name):
            return True
        if PurePath(name).suffix:
            return False
        if shell_like(name, first_line(name, self.cwd)):
            return True
        texts = edited_texts(name, edits, self.cwd) if edits else None
        return texts is not None and shell_like(name, texts[1][:4096].split("\n", 1)[0])

    def _preview_target(self) -> tuple[str, int] | None:
        """(colour system, terminal width) for a styled Write/Edit preview, or None for the plain one
        (preview.styling_for). Permissions draws it again if the width has changed when the question is asked."""
        width = preview_terminal_width(getattr(self.ui, "parent", self.ui).out)
        system = preview_styling(self.ui, getattr(self.permissions, "interactive", False), width)
        return None if system is None else (system, width)

    def _styled_edit(self, path: Any, parts: EditParts) -> str:
        plain = parts.plain()
        target = self._preview_target() if plain else None
        if target is None:
            return plain
        system, width = target
        draw = partial(edit_preview_styled, str(path), parts, system)
        try:
            return StyledDetail(plain, draw(width), draw, width)
        except Exception:  # noqa: BLE001 - a styling bug costs the colours, never the question
            return plain

    def _exists(self, path: Any) -> bool:
        if not isinstance(path, str) or not path.strip():
            return False
        p = Path(clean_path(path))
        try:
            return (p if p.is_absolute() else self.cwd / p).exists()
        except (OSError, ValueError):
            return False

    def _show_result(self, ok: bool, text: str, secs: float | None = None) -> None:
        """The first lines of a tool's result; a call slower than half a second gets its time on the last one.
        A failed call's lines are wrapped to the terminal rather than cut: a refusal usually says why and what to
        do about it (move a key file out of the project, approve a directory), and the user must see it whole."""
        lines = text.splitlines() or [""]
        preview = lines[:PREVIEW_LINES]
        if len(lines) == PREVIEW_LINES + 1:  # the line itself takes no more room than "… (1 more line)"
            preview = lines
        elif len(lines) > PREVIEW_LINES:
            preview.append(f"… ({len(lines) - PREVIEW_LINES} more lines)")
        suffix = tool_suffix(secs)
        for i, ln in enumerate(preview):
            limit = 160 if ok else ERROR_LINE_MAX
            if len(ln) > limit:
                ln = ln[:limit - 3] + "..."
            if suffix and i == len(preview) - 1:
                ln += suffix
            if ok:
                self.ui.info(f"  {ln}")
            else:
                for row in self.ui.wrap(ln):
                    self.ui.line(row, "red")


def rate_limited_text(e: ProviderRefusal) -> str:
    """'rate limited by the provider (HTTP 429), still after 6 attempts'."""
    tries = f", still after {e.attempts} attempts" if e.attempts > 1 else ""
    return f"rate limited by the provider (HTTP {e.status}){tries}"


def max_tokens_problem(max_tokens: int | None, limit: int | None, model: str) -> str:
    """Why a (valid) `max_tokens` cannot be sent to `model`, whose backend accepts at most `limit` ("" if it
    can). The backend would refuse it with a SamplingError; this catches it before anything is started."""
    if max_tokens is None or limit is None or max_tokens <= limit:
        return ""
    return f"max_tokens {max_tokens} is above the limit of {limit} for {model}"


def _model_of(backend: Backend, sessions: ModelSessions | None) -> str | None:
    if sessions is not None:
        for model in sessions.attested():
            if sessions.backend_for(model) is backend:
                return model
    report = getattr(backend, "last_report", None)
    return getattr(report, "model", None) or getattr(backend, "model", None) or None


def agent_tool_for(sessions: ModelSessions) -> Tool:
    """The Agent tool with the allowed models named in the model parameter's description."""
    try:
        ids = [m.id for m in sessions.list_models()]
    except Exception:  # noqa: BLE001 - the generic description will do
        return AGENT_TOOL
    if not ids:
        return AGENT_TOOL
    params = [replace(p, description=f"{p.description}; one of: {', '.join(ids)}") if p.name == "model" else p
              for p in AGENT_TOOL.params]
    return replace(AGENT_TOOL, params=params)


def short_todo(text: str | None, limit: int) -> str:
    if not text:
        return ""
    text = " ".join(text.split())
    return "▸ " + (text if len(text) <= limit else text[:limit - 1] + "…")


def _indent(text: str) -> str:
    return "\n".join("  " + ln for ln in text.splitlines())


_FILE_WRITE_TOOLS = ("Write", "Edit", "MultiEdit")
# why a file tool's call is asked for itself (the denial's wording without a terminal)
OUTSIDE_WHY = "a change to a shell start-up file or another file read or run outside the sandbox"
GIT_WHY = "a change inside a .git directory"

# Files every new shell runs: a change to one runs (outside the sandbox) in each terminal opened from then on
SHELL_STARTUP_FILES = ("~/.bashrc", "~/.bash_profile", "~/.zshrc", "~/.zprofile", "~/.profile",
                       "~/.config/fish/config.fish")
STARTUP_WARNING = "this file runs in every new shell"
# the warning for the other paths of sandbox.persistence_reason, after the reason
PERSISTENCE_WARNING = "what it holds is read or run outside the sandbox, later"
GIT_WARNING = "this file is inside a .git directory: the user's own git runs its hooks and reads its config"


def _call_path(path: Any, cwd: Path) -> Path | None:
    """The path a file tool's call names (tools.clean_path, ~ expanded, relative to `cwd`), not resolved."""
    if not isinstance(path, str) or not path.strip():
        return None
    p = Path(os.path.expanduser(clean_path(path)))
    return p if p.is_absolute() else cwd / p


def persistence_reason_for(lexical: str | os.PathLike, real: str | os.PathLike) -> str:
    """sandbox.persistence_reason for a write that names `lexical` and lands on `real`, symlinks followed on
    both sides: either spelling, or a path that is (by real path, or as the same file through a hard link) one
    of PERSISTENCE_PATHS or lies below one of its directories. "" for none."""
    from .sandbox import PERSISTENCE_PATHS, home_dirs, persistence_reason

    target = os.fspath(real)
    reason = persistence_reason(target) or persistence_reason(os.path.abspath(lexical))
    if reason:
        return reason
    for home in home_dirs():
        # where the file system ignores case (probed; macOS by default) ~/.ZSHRC is ~/.zshrc, and where both
        # files exist, the same file under any spelling (a hard link, a case-insensitive volume elsewhere) is
        # the same file
        ci = _scope.case_insensitive_for(home, os.path.dirname(target))
        fold = (lambda s: s.casefold()) if ci else (lambda s: s)
        for entry, why in PERSISTENCE_PATHS:
            known = os.path.realpath(os.path.join(home, entry[2:]))
            if fold(target) == fold(known) or fold(target).startswith(fold(known) + "/"):
                return why
            try:
                if os.path.samefile(target, known):
                    return why
            except OSError:
                pass
    return ""


def startup_file_warning(path: Any, cwd: Path) -> str:
    """Our warning line for a file change to a path whose contents run or are read later outside the sandbox
    (persistence_reason_for: a shell start-up file, any dot entry of the home directory and what is below it,
    the other PERSISTENCE_PATHS, ~/Library/LaunchAgents), "" for any other path: the path as the file tools use
    it, symlinks followed on both sides."""
    p = _call_path(path, cwd)
    if p is None:
        return ""
    try:
        reason = persistence_reason_for(p, os.path.realpath(p))
    except (OSError, ValueError, RuntimeError):
        return ""
    if not reason:
        return ""
    text = STARTUP_WARNING if "start-up file" in reason or reason == "fish configuration" else (
        f"{reason}: {PERSISTENCE_WARNING}")
    return f"warning: {text} ({sanitize_line(str(p))})"


def git_dir_warning(path: Any, cwd: Path) -> str:
    """Our warning line for a file change inside a .git directory (sandbox.in_git_dir, by the real path and the
    path as named), "" otherwise."""
    from .sandbox import in_git_dir

    p = _call_path(path, cwd)
    if p is None:
        return ""
    try:
        inside = in_git_dir(os.path.realpath(p)) or in_git_dir(os.path.abspath(p))
    except (OSError, ValueError, RuntimeError):
        return ""
    return f"warning: {GIT_WARNING} ({sanitize_line(str(p))})" if inside else ""


def with_warning_line(detail: str, warning: str) -> str:
    """`detail` with our `warning` on a line of its own under it, in the plain and the styled form alike."""
    plain = f"{detail}\n  {warning}" if detail else f"  {warning}"
    if isinstance(detail, StyledDetail):
        render = detail.render
        line = f"\x1b[33m  {warning}\x1b[0m"
        return StyledDetail(plain, f"{detail.styled}\n{line}",
                            (lambda width: f"{render(width)}\n{line}") if render is not None else None,
                            detail.width)
    return plain


def _trimmed_note(path: Any) -> list[tuple[str, str]]:
    """Our note for an Edit or MultiEdit whose path has blanks at its ends, which the file tools drop: the call
    line above the question cannot show a trailing blank, so the note names the file really edited."""
    return [(f"({TRIMMED}: edits {sanitize_line(path.strip())})", "note")] if path_trimmed(path) else []


def _multiedit_edits(args: dict) -> list[tuple[str, str, bool]] | None:
    """MultiEdit's edits as (old_string, new_string, replace_all), or None when any of them is malformed."""
    edits = args.get("edits")
    if isinstance(edits, str):
        try:
            edits = jsondepth.loads(edits)
        except (ValueError, RecursionError):
            return None
    if not isinstance(edits, list):
        return None
    valid = [(e["old_string"], e["new_string"], e.get("replace_all") is True) for e in edits
             if isinstance(e, dict) and isinstance(e.get("old_string"), str) and isinstance(e.get("new_string"), str)]
    return valid if len(valid) == len(edits) else None


def _multiedit_parts(args: dict, cwd: Path, shell: bool = False) -> tuple[EditParts, bool]:
    """Permission detail for MultiEdit, in parts: the real target when the path is a symlink (a warning note),
    then a diff of all the edits with the file's real line numbers, or a small diff per edit, capped in total;
    and whether it is that diff of the file itself. `shell`: the file is shell-like, so its "\\r" are kept and
    its line ends are checked by the shell rule."""
    raw = args.get("path")
    notes: list[tuple[str, str]] = _trimmed_note(raw)
    if isinstance(raw, str) and raw.strip():
        p = Path(clean_path(raw))
        p = p if p.is_absolute() else cwd / p
        try:
            real = p.resolve()
            escapes = p.absolute().is_relative_to(cwd.absolute()) and not real.is_relative_to(cwd.resolve())
            if p.is_symlink() or escapes:  # a link (or a linked directory) points somewhere else
                # both paths on one line whatever they hold: a newline in a name must not draw diff rows
                notes.append((f"(writes to {sanitize_line(str(real))}, through a symlink in "
                              f"{sanitize_line(raw.strip())})", "warn"))
        except (OSError, RuntimeError):
            pass
    edits = args.get("edits")
    if isinstance(edits, str):
        try:
            edits = jsondepth.loads(edits)
        except (ValueError, RecursionError):
            return EditParts(notes, shell_rule=shell), False
    if not isinstance(edits, list):
        return EditParts(notes, shell_rule=shell), False
    valid = [e for e in edits if isinstance(e, dict) and isinstance(e.get("old_string"), str)
             and isinstance(e.get("new_string"), str)]
    preview = edit_preview(raw, [(e["old_string"], e["new_string"], e.get("replace_all") is True) for e in valid],
                           cwd, strip_cr=not shell) if valid and len(valid) == len(edits) else None
    if preview is not None:  # all edits together, with the file's real line numbers
        every = [str(n) for n, e in enumerate(valid, 1) if e.get("replace_all") is True]
        if every:
            notes.append((f"(edit {', '.join(every)}: every occurrence)", "note"))
        return edit_parts(preview, 40, "lines", notes, shell), True
    lines: list[str] = []
    for n, e in enumerate(edits, 1):
        if not (isinstance(e, dict) and isinstance(e.get("old_string"), str) and isinstance(e.get("new_string"), str)):
            lines.append(f"edit {n}: (malformed; it will be rejected)")
            continue
        each = " (every occurrence)" if e.get("replace_all") is True else ""
        lines.append(f"edit {n}{each}:")
        lines += diff_lines(e["old_string"], e["new_string"], strip_cr=not shell)
    return edit_parts(lines, 40, "lines", notes, shell), False


def _native_tool_call(c: dict) -> ToolCall | None:
    """A native call as a ToolCall, if its arguments are a JSON object (else it fails on its own turn)."""
    try:
        args = jsondepth.loads(c.get("arguments") or "{}")
    except (ValueError, RecursionError):
        return None
    if not isinstance(args, dict):
        return None
    args, update = split_update(args)
    return ToolCall(c.get("name", ""), args, c["id"], update)


def _native_agent_call(c: dict) -> ToolCall | None:
    """A later native Agent call of the same reply, if its arguments parse (else it fails on its own turn)."""
    if c.get("name") != AGENT_TOOL_NAME:
        return None
    try:
        args = jsondepth.loads(c.get("arguments") or "{}")
    except (ValueError, RecursionError):
        return None
    if not isinstance(args, dict):
        return None
    args, update = split_update(args)
    return ToolCall(AGENT_TOOL_NAME, args, c["id"], update)


@dataclass
class _Dropped:
    """A sub-agent's reply broke off half way (_stream_one_reply); _stream_retrying sends it again."""
    error: TransportError


_BASH_EXIT_RE = re.compile(r"exit code: (-?\d+)")


def parse_steps(args: Any) -> tuple[list[tuple[str, dict]], str]:
    """The (tool, arguments) of each step of a Steps call, or ([], why it cannot run). Lenient about the shape a
    model may send (the list as a JSON string, "name" for "tool", the arguments as a JSON string or spread into the
    step itself), strict about what may be a step; every step is still checked like any call when it runs."""
    raw = args.get("steps") if isinstance(args, dict) else None
    if isinstance(raw, str):
        try:
            raw = jsondepth.loads(raw)
        except (ValueError, RecursionError):
            return [], "steps is not valid JSON"
    if not isinstance(raw, list) or not raw:
        return [], 'steps must be a non-empty list of {"tool": ..., "arguments": {...}} objects'
    if len(raw) > MAX_STEPS:
        return [], f"at most {MAX_STEPS} steps in one Steps call"
    out: list[tuple[str, dict]] = []
    for n, item in enumerate(raw, 1):
        name = item.get("tool", item.get("name")) if isinstance(item, dict) else None
        if not isinstance(name, str) or not name:
            return [], f"step {n} has no tool name"
        a = item.get("arguments", item.get("args"))
        if isinstance(a, str):
            try:
                a = jsondepth.loads(a)
            except (ValueError, RecursionError):
                return [], f"step {n}: arguments are not valid JSON"
        if a is None:
            a = {k: v for k, v in item.items() if k not in ("tool", "name", UPDATE_PARAM)}
        if not isinstance(a, dict):
            return [], f"step {n}: arguments must be an object"
        a = split_update(a)[0]  # a step's own update is taken out like any call's (step_updates shows it)
        if name == AGENT_TOOL_NAME:
            return [], "Agent calls cannot be steps: sub-agents run side by side, so start them in a call of their own"
        if name == STEPS_TOOL_NAME:
            return [], "a Steps call cannot be a step: put every step in one list"
        if name == TODO_TOOL_NAME:
            return [], "TodoWrite cannot be a step: send it in the same reply, beside the Steps call"
        if name == ASK_USER_NAME:
            return [], "AskUser cannot be a step: ask in a reply of its own, then make the calls"
        out.append((name, a))
    return out, ""


def step_updates(args: Any) -> list[str]:
    """The update of each step of a Steps call that parse_steps accepts ("" for none), in order: the one inside the
    step's arguments, else one beside "tool" and "arguments" in the step itself."""
    raw = args.get("steps") if isinstance(args, dict) else None
    if isinstance(raw, str):
        try:
            raw = jsondepth.loads(raw)
        except (ValueError, RecursionError):
            return []
    out = []
    for item in raw if isinstance(raw, list) else []:
        a = item.get("arguments", item.get("args")) if isinstance(item, dict) else None
        if isinstance(a, str):
            try:
                a = jsondepth.loads(a)
            except (ValueError, RecursionError):
                a = None
        inner = split_update(a)[1] if isinstance(a, dict) else ""
        out.append(inner or (split_update(item)[1] if isinstance(item, dict) else ""))
    return out


def step_failure(name: str, status: str, text: str) -> str:
    """Why a step's result counts as a failure ("" when it does not). Anything but "ok" fails; so does a Bash
    command that exited with a non-zero code or timed out, although for a call on its own that is an ordinary
    result the model reads."""
    if status != "ok":
        head = next((ln.strip() for ln in str(text or "").splitlines() if ln.strip()), "")[:120]
        return f"{name or 'the call'} {status}" + (f": {head}" if head else "")
    if name == "Bash" and isinstance(text, str):
        m = _BASH_EXIT_RE.match(text)
        if m and int(m.group(1)) != 0:
            return f"Bash exited with code {m.group(1)}"
        if text.startswith("Command timed out"):
            return "Bash timed out"
    return ""


def _status_text(status: str, text: str) -> str:
    return text if status in ("ok", "skipped") else f"[{status}] {text}"


# an emulated tool result block in a user-role message, with its body apart
_RESULT_BODY_RE = re.compile(r"(<tool_result [^>\n]*>\n)(.*?)(\n</tool_result>)", re.DOTALL)


def _defuse_saved_notes(m: dict) -> dict:
    """A saved message with the <shh_code_note> tag defused in its tool output. Tool output is escaped before it is
    saved (escape_shh_tags), so this is defence in depth: a session file that carries the tag raw must not hand the
    model a shh-code note on /resume or -c. Only that tag: a result's lazy load (<instructions_loaded>) is real,
    and real notes sit outside results."""
    content = m.get("content")
    if not isinstance(content, str):
        return m
    if m.get("role") == "tool":
        m["content"] = escape_note_tag(content)
    elif m.get("role") == "user" and "<tool_result " in content:
        m["content"] = _RESULT_BODY_RE.sub(lambda r: r.group(1) + escape_note_tag(r.group(2)) + r.group(3), content)
    return m


def _result_block(name: str, call_id: str, status: str, text: str) -> str:
    return f'<tool_result name="{name}" id="{call_id}" status="{status}">\n{text}\n</tool_result>'

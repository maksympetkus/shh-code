"""Sub-agents that were stopped mid-task, kept so their work is not lost and they can be resumed.

A sub-agent is kept when it stops through no choice of the user's:
  * a reply in the batch failed verification (subagent.run_agents ends the parent's turn): the sub-agent whose reply
    failed and every sibling that was still running when the batch was stopped;
  * a request of its own failed for a reason other than a refusal by the provider (a BackendError, ChecksUnavailable
    included: a service the checks need was down), which fails that sub-agent alone.
What is kept is its conversation as it stood (every message in it came from a reply that had passed verification,
or from a local tool; the failed reply itself never entered it), trimmed to a valid sequence when it stopped between
a reply's tool calls and their results; its todo list, the tools it used and the files it read and changed; and what
it was started with: kind, label, model and settings, the original prompt and the id of the parent's Agent call.

They are kept on the Agent (Agent.kept) and, unless the run is incognito or sealed, in the session record as
"kept_agent" records (sessions.py), so `-c` or `/resume` after a restart still has them. At most MAX_KEPT are kept.

At the user's next message the parent's backend is attested again first, exactly as a request would be (nothing is
sent before that passes); then the user is asked whether to resume them. Yes runs them as one batch, each from its
kept conversation; their reports go to the parent in a note shh-code writes (tools.note_block) after the user's
message, never as the user's words. No drops them and gives the parent their partial work in the same kind of note.
No answer (Esc, an empty line) keeps them for later: /agents lists, resumes or drops them at any time. Without a
terminal (-p) nothing is resumed; they stay in the session record for a later interactive run.
"""
from __future__ import annotations

import copy
import secrets
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .agent import TurnResult

# Why 8: a batch runs at most MAX_PARALLEL (4) sub-agents at once, so 8 holds one full batch that stopped plus the
# same batch stopped again on resume, or two batches; and every kept conversation can be close to a context window,
# which a "yes" sends again in full at the uncached rate, so more would mostly mean a larger bill and session file
# for work the user is unlikely to want back. The oldest goes first, with a line saying so.
MAX_KEPT = 8
RECORD = "kept_agent"

# appended (as a user message, or to the one there) to a kept conversation where it would not go on by itself
RESUME_NOTE = ("[shh-code: you were paused part way through this task and are now resumed with your conversation as "
               "it stood. {why}Carry on from where you left off; don't redo steps whose results you already have.]")
TRIMMED = ("Your last tool calls ({names}) were cut off when you were paused and their results were lost: check "
           "what they did before running them again. ")
SIBLING = "Calls of yours marked as interrupted were stopped by shh-code, not by the user. "
INTERRUPT_MARKS = ("interrupted by the user", "not run: the user interrupted", "cancelled: the user interrupted")
_INTERRUPTED = "[interrupted by user]"  # agent.INTERRUPTED, the note a cancelled run ends with


@dataclass
class KeptAgent:
    id: str
    label: str
    kind: str
    model: str
    prompt: str
    description: str = ""
    settings: dict = field(default_factory=dict)
    call_id: str = ""  # the parent's Agent call that started it
    messages: list[dict] = field(default_factory=list)  # its conversation after the system prompt
    todos: list = field(default_factory=list)
    todos_now: str = ""
    tools_used: list[str] = field(default_factory=list)  # tool names, one per call (partial_work counts them)
    files_read: list[str] = field(default_factory=list)
    files_changed: list[str] = field(default_factory=list)
    reason: str = ""  # why it stopped, in words for the model and the user
    secs: float = 0.0  # how long it ran in all, earlier resumes included
    stopped_at: str = ""
    resend_tokens: int = 0  # estimate of the first request on resume: the whole conversation, prompt and tools
    tokens_in: int = 0
    tokens_out: int = 0
    note: str = ""  # RESUME_NOTE's "why" part when it cannot go on by itself, else ""
    partial: str = ""  # partial_work, for the parent if the user drops it

    def record(self) -> dict:
        return {"type": RECORD, "action": "keep", "agent": {k: copy.deepcopy(v) for k, v in self.__dict__.items()}}

    @classmethod
    def from_dict(cls, d: Any) -> KeptAgent | None:
        """From a record's "agent" (None when it does not hold one: a record from a later version, say)."""
        if not isinstance(d, dict):
            return None
        need = {"id": str, "label": str, "kind": str, "model": str, "prompt": str, "messages": list}
        if not all(isinstance(d.get(k), t) for k, t in need.items()):
            return None
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        try:
            k = cls(**known)
        except TypeError:
            return None
        if not all(isinstance(m, dict) and m.get("role") in ("user", "assistant", "tool") for m in k.messages):
            return None
        return k

    @property
    def needs_note(self) -> bool:
        return bool(self.note) or not self.messages or self.messages[-1].get("role") == "assistant"

    def resume_note(self) -> str | None:
        """The note appended so it goes on (None when its conversation goes on by itself: the next request is the
        one that failed)."""
        if not self.needs_note:
            return None
        return RESUME_NOTE.format(why=self.note)


class KeptAgents:
    """The kept sub-agents of the conversation, oldest first; changes are recorded through `recorder` (or not at
    all, incognito)."""

    def __init__(self, owner: Any = None) -> None:
        self.items: list[KeptAgent] = []
        self.owner = owner  # the Agent: its recorder (replaced by /clear and /resume) writes the records
        self.told_no_terminal = False  # -p: said once per run that they are not resumed here

    def __len__(self) -> int:
        return len(self.items)

    def __bool__(self) -> bool:
        return bool(self.items)

    def clear(self) -> None:
        """Another conversation (/clear, /resume): its kept sub-agents stay in its own session record."""
        self.items = []

    def load(self, agents: list[dict] | None) -> None:
        self.items = [k for k in (KeptAgent.from_dict(d) for d in agents or []) if k is not None][-MAX_KEPT:]

    def keep(self, k: KeptAgent) -> list[KeptAgent]:
        """Keep `k` (replacing the entry with its id: a resumed one stopped again); returns those the cap pushed out."""
        self.items = [i for i in self.items if i.id != k.id] + [k]
        self._write(k.record())
        out = self.items[:-MAX_KEPT] if len(self.items) > MAX_KEPT else []
        for old in out:
            self.drop(old.id, "cap")
        return out

    def drop(self, kid: str, why: str) -> None:
        if any(i.id == kid for i in self.items):
            self.items = [i for i in self.items if i.id != kid]
            self._write({"type": RECORD, "action": "drop", "id": kid, "why": why})

    def get(self, kid: str) -> KeptAgent | None:
        return next((i for i in self.items if i.id == kid), None)

    def _write(self, record: dict) -> None:
        recorder = getattr(self.owner, "recorder", None)
        if recorder is not None:
            recorder.kept_change(record)


def new_id() -> str:
    return secrets.token_hex(4)


def now_iso() -> str:
    from .recorder import now_iso as _now

    return _now()


def settle(messages: list[dict], native: bool) -> tuple[list[dict], list[str]]:
    """`messages` (a copy) as a sequence a request can carry, and the names of the tool calls cut off when it ended
    between a reply's calls and their results (that reply is then dropped with whatever results it had)."""
    msgs = [dict(m) for m in messages]
    while msgs and msgs[-1].get("role") == "assistant" and not msgs[-1].get("tool_calls"):
        content = str(msgs[-1].get("content") or "")
        if content.strip() == _INTERRUPTED:
            msgs.pop()
        elif content.endswith(_INTERRUPTED):
            msgs[-1]["content"] = content[:-len(_INTERRUPTED)].rstrip()
        else:
            break
    if native:
        for i in range(len(msgs) - 1, -1, -1):
            m = msgs[i]
            if m.get("role") != "assistant":
                continue
            calls = m.get("tool_calls") or []
            answered = {r.get("tool_call_id") for r in msgs[i + 1:] if r.get("role") == "tool"}
            if calls and not all(c.get("id") in answered for c in calls):
                names = [str((c.get("function") or {}).get("name") or "?") for c in calls]
                return msgs[:i], names
            break
        return msgs, []
    if msgs and msgs[-1].get("role") == "assistant":
        from .agent import BASE_TOOLS
        from .toolcalls import parse_tool_calls

        parsed = parse_tool_calls(str(msgs[-1].get("content") or ""), list(BASE_TOOLS))
        if parsed.calls:
            msgs.pop()
            return msgs, [c.name for c in parsed.calls]
    return msgs, []


def snapshot(job, reason: str, *, sibling: bool, previous: KeptAgent | None = None) -> KeptAgent | None:
    """A KeptAgent from a stopped sub-agent's job (subagent.Job), or None when it never got going (no reply of
    its own in its conversation)."""
    from .subagent import partial_work
    from .usage import estimate_tokens, message_chars

    sub = job.sub
    if sub is None:
        return None
    messages, cut = settle(copy.deepcopy(list(sub.history[1:])), sub.native)
    if not any(m.get("role") == "assistant" for m in messages):
        return None  # no verified reply yet: nothing done that a fresh start would not do the same way
    note = (TRIMMED.format(names=", ".join(cut)) if cut else "") + (SIBLING if sibling else "")
    try:
        schema = sub.schema_tokens()
    except Exception:  # noqa: BLE001 - an estimate only
        schema = 0
    system = str(sub.history[0].get("content") or "") if sub.history else ""
    used = sub.usage.session(job.label)
    try:
        partial = partial_work(sub)
    except Exception:  # noqa: BLE001 - only what the parent is told if the user drops it
        partial = ""
    secs = previous.secs if previous is not None else 0.0
    if job.started:
        secs += max(0.0, time.monotonic() - job.started)
    return KeptAgent(
        id=previous.id if previous is not None else new_id(), label=job.label, kind=job.kind, model=job.model,
        prompt=job.prompt, description=job.description, settings=dict(job.settings),
        call_id=previous.call_id if previous is not None else job.call.id, messages=messages,
        todos=sub.todos.items(), todos_now=getattr(sub.todos, "now", "") or "",
        tools_used=[n for n, _a in sub.calls_made], files_read=list(dict.fromkeys(sub.files_read)),
        files_changed=list(dict.fromkeys(sub.files_changed)), reason=reason, secs=secs, stopped_at=now_iso(),
        resend_tokens=estimate_tokens(message_chars(messages) + len(system)) + schema,
        tokens_in=used.prompt, tokens_out=used.completion, note=note, partial=partial)


def restore_into(sub, k: KeptAgent) -> None:
    """Put a kept conversation and its bookkeeping into a freshly made SubAgent (its own system prompt stays)."""
    sub.history = [sub.history[0]] + copy.deepcopy(k.messages)
    if k.todos:
        try:
            sub.todos.replace(k.todos, k.todos_now or None)
        except Exception:  # noqa: BLE001 - a todo list that no longer validates is not restored
            pass
    sub.calls_made = [(n, {}) for n in k.tools_used]
    sub.files_read = list(k.files_read)
    sub.files_changed = list(k.files_changed)
    highest = 0
    for m in k.messages:
        for i in [c.get("id") for c in m.get("tool_calls") or []] + [m.get("tool_call_id")]:
            if isinstance(i, str) and i.startswith("call_") and i[5:].isdigit():
                highest = max(highest, int(i[5:]))
    sub._call_counter = max(sub._call_counter, highest)


# ---------------------------------------------------------------- the question and what the parent gets

def cost_text(k: KeptAgent) -> str:
    from .pricing import cost, fmt_usd, price_for

    price = price_for(k.model)
    if price is None:
        return "cost unknown"
    return f"about {fmt_usd(cost(price, k.resend_tokens, 0))}"


def summary(k: KeptAgent, utf8: bool = True) -> str:
    """'general#3 (fix the parser, ran 1h 52m, ~180K tokens to resend, about $0.32)'."""
    from .timing import fmt_secs
    from .toolcalls import one_line
    from .usage import fmt

    what = one_line(k.description or k.prompt, 60)
    return (f"{k.label} ({what}, ran {fmt_secs(k.secs)}, ~{fmt(k.resend_tokens)} tokens to resend, "
            f"{cost_text(k)})")


def question_detail(items: list[KeptAgent]) -> str:
    n = len(items)
    head = f"{n} sub-agent{'s were' if n != 1 else ' was'} stopped mid-task:"
    lines = [head] + [f"  {summary(k)}" for k in items]
    lines.append("Resuming sends each conversation again in full; the enclave's cache is cold, so every token of it "
                 "is billed at the uncached rate.")
    return "\n".join(lines)


def no_terminal_text(items: list[KeptAgent], incognito: bool) -> str:
    n = len(items)
    who = f"{n} sub-agent{'s' if n != 1 else ''} stopped mid-task"
    if incognito:
        return (f"{who} {'are' if n != 1 else 'is'} kept in memory only (incognito) and not resumed without a "
                f"terminal; {'they end' if n != 1 else 'it ends'} with this run.")
    return (f"{who} {'are' if n != 1 else 'is'} kept with the session but not resumed without a terminal; "
            "continue the session at a terminal (shh-code -c, or -r <id>) to resume or drop "
            f"{'them' if n != 1 else 'it'}.")


RESUMED_HEAD = ("Sub-agents of yours that were stopped mid-task in an earlier turn (a reply failed verification, or a "
                "request failed) were kept by shh-code. The user chose to resume them; each went on from its kept "
                "conversation. These are their results, not the user's words:")
DROPPED_HEAD = ("Sub-agents of yours that were stopped mid-task in an earlier turn were kept by shh-code. The user "
                "chose not to resume them, so they were dropped. This is the work each had done, not the user's "
                "words:")


def block(head: str, parts: list[tuple[KeptAgent, str, str]]) -> str:
    """The note's text: `head`, then each sub-agent's label, task, outcome and text (already capped and escaped)."""
    from .toolcalls import one_line

    out = [head]
    for k, outcome, text in parts:
        out.append(f"\n[{k.label} (Agent call {k.call_id or '?'}): {one_line(k.description or k.prompt, 80)}; "
                   f"{outcome}]\n{text.strip() or '(nothing)'}")
    return "\n".join(out)


def attest_first(agent) -> TurnResult | None:
    """Attest the parent's model again now if its session was dropped (a verification failure) or has expired,
    exactly as the next request would, so the question comes only after a fresh attestation passed every check.
    Returns the TurnResult that ends the turn when it did not pass (nothing was sent), else None."""
    from .agent import TurnResult
    from .backends.base import (
        IDLE,
        BackendError,
        ChecksUnavailable,
        EnclaveUnreachable,
        ProviderRefusal,
        VerificationError,
    )

    try:
        agent.backend.ensure_session()
    except VerificationError as e:
        agent.ui.set_status(IDLE)
        agent.ui.ensure_newline()
        return agent._verification_failed(None if getattr(e, "shown", False) else str(e), cause=str(e))
    except ProviderRefusal as e:
        agent.ui.set_status(IDLE)
        agent.refusal = e
        return TurnResult("provider_refused")
    except BackendError as e:
        agent.ui.set_status(IDLE)
        agent.ui.ensure_newline()
        agent.ui.error(f"error: {e}" if isinstance(e, ChecksUnavailable) else f"Backend error: {e}", wrap=True)
        return TurnResult("backend_error", unreachable=isinstance(e, EnclaveUnreachable))
    agent.ui.set_status(IDLE)
    return None


def ask(agent, items: list[KeptAgent]) -> bool | None:
    question = "Resume them?" if len(items) != 1 else "Resume it?"
    with agent.ui.status.paused():
        agent.ui.ensure_newline()
        return agent.permissions.ask_yes_no(question_detail(items), question)


def offer(agent, only: list[str] | None = None) -> TurnResult | None:
    """At the start of the parent's turn (Agent.run_turn): what to do with the kept sub-agents. `only`: the ids
    /agents resume picked (no question then). Returns a TurnResult that ends the turn here, or None to go on.
    The note for the parent goes after the user's message (tools.note_block: shh-code's words, not the user's)."""
    from .agent import TurnResult
    from .backends.base import ProviderRefusal, VerificationError
    from .subagent import resume_kept
    from .tools import note_block

    items = list(agent.kept.items) if only is None else [k for k in agent.kept.items if k.id in only]
    if not items:
        return None
    if only is None and not agent.permissions.interactive:
        if not agent.kept.told_no_terminal:
            agent.kept.told_no_terminal = True
            recorder = getattr(agent, "recorder", None)
            agent.ui.warn(no_terminal_text(items, incognito=recorder is None or bool(recorder.incognito)))
        return None
    stop = attest_first(agent)  # nothing is asked, and nothing sent, before this has passed
    if stop is not None:
        return stop
    if only is None:
        answer = ask(agent, items)
        if answer is None:
            agent.ui.info("  Kept for now: /agents lists them and resumes or drops them; you'll be asked again "
                          "with your next message.")
            return None
        if not answer:
            for k in items:
                agent.kept.drop(k.id, "declined")
            parts = [(k, "dropped", k.partial.strip() or "(it had not got anything done yet)") for k in items]
            agent._add_user(note_block(block(DROPPED_HEAD, parts)))
            agent.ui.info(f"  Dropped {len(items)} kept sub-agent{'s' if len(items) != 1 else ''}; their partial "
                          "work goes to the model with your message.")
            return None
    try:
        parts = resume_kept(agent, items)
    except (VerificationError, ProviderRefusal):
        if agent.resumed_parts:  # what finished before the stop still reaches the parent
            agent._add_user(note_block(block(RESUMED_HEAD, agent.resumed_parts)))
        raise
    if parts:
        agent._add_user(note_block(block(RESUMED_HEAD, parts)))
    if agent._denial is not None:
        return TurnResult("denied")
    return None

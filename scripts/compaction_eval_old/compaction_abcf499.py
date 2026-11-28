"""Compaction: replace older history with a summary written by the current model inside its enclave.

/compact and auto-compaction (Agent._auto_compact, before a request once the context passes the threshold)
both end up in compact(). The summary is an ordinary chat request through the agent's backend, so its reply
is verified exactly like any other (strict per-response checks); a failed check is a hard stop and leaves
the history as it was, as do Ctrl-C and a backend error.

Which messages are kept (choose_cut): the last KEEP_TURNS user turns with all their tool exchanges, else
the last one, else (one long turn) everything from the second-to-last or the last assistant message of the
current turn on. A cut is only ever made right before a user message that starts a turn or right before an
assistant message, so a tool call is never separated from its result. The first candidate whose kept part
is small enough wins; with fewer than two messages to summarise there is nothing to do ("skipped").

The new history is [system prompt, summary message, *kept]. The summary message is a user message that
starts with the same <context> block as a first user message (date, project instructions, the index of saved
memories as it is now), then the labelled summary and the open todo list. The project instructions are read again
from disk for it (Agent.reload_instructions, the startup loader and rules), so edits to AGENTS.md, SHH.md and
SHH.local.md made during the session apply from the compaction on; they go in verbatim, ahead of the summary and
once only: the summary request leaves out the old <context> block (strip_context), so the model neither sees the
old copy nor restates it. The system prompt holds no instructions and stays byte-identical; the prompt cache
starts again at the summary message anyway, so the reload costs nothing extra. When the cut is at a turn's user message,
that message's text is carried over verbatim at the end of the summary message, so user and assistant messages keep
alternating.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from .backends.base import IDLE, BackendError, ProviderRefusal, VerificationError
from .backends.sampling import SamplingError
from .prompt import first_turn_context, strip_context
from .status import COMPACT
from .tools import escape_shh_tags
from .usage import ESTIMATED, estimate_tokens, fmt, message_chars

KEEP_TURNS = 2
MIN_REPLACED = 2  # fewer messages than this before the cut: nothing worth summarising
TOO_SHORT = "the conversation is too short to compact"  # a skip that a longer conversation fixes
SUMMARY_FLOOR = 1_000  # tokens counted for the summary when deciding whether auto-compaction can help
SUMMARY_RESERVE = 32_000  # tokens left free for the summary itself when fitting the request into the window
TOOL_RESULT_PREFIX = "<tool_result"
REPAIR_PREFIX = "Your last reply contained a tool call I could not use"  # agent._repair_message
OMITTED = "[tool result omitted to fit the summary request: {n} characters]"
SHORTENED = "\n[... shortened to fit the summary request: {n} more characters]"
MAX_SHORT = 2_000

INSTRUCTION = """\
Summarise the conversation above for yourself: the summary will replace those messages, and you will carry \
on from it alone. Be dense and specific rather than polished. Cover:
- the user's goals and requests, in their own terms where it matters;
- decisions made, and why;
- files read, created or changed, with paths and their current state (what is done, what is not);
- commands run and results that still matter;
- open problems, errors and the next steps;
- the user's preferences and instructions about how to work.
Leave out the project instructions (AGENTS.md, SHH.md, SHH.local.md and the files they import) and the list \
of saved memories: shh-code puts their current text back in by itself.
Do not call any tools. Reply with the summary only, in plain text or short Markdown."""


@dataclass
class CompactResult:
    status: str  # done | skipped | cancelled | verification_failed | backend_error | provider_refused
    tokens_before: int
    tokens_after: int | None = None
    note: str = ""
    error: Exception | None = None  # provider_refused: the ProviderRefusal; verification_failed: the bare problem

    @property
    def ok(self) -> bool:
        return self.status == "done"


def estimate(messages: list[dict]) -> int:
    return estimate_tokens(message_chars(messages))


def is_turn_start(history: list[dict], i: int) -> bool:
    """True if history[i] is a user message that starts a turn (not tool results or a format repair)."""
    m = history[i]
    if m.get("role") != "user":
        return False
    content = m.get("content")
    text = content if isinstance(content, str) else ""
    if text.lstrip().startswith((TOOL_RESULT_PREFIX, REPAIR_PREFIX)):
        return False
    prev = history[i - 1] if i > 0 else None
    return prev is None or prev.get("role") != "assistant" or not prev.get("tool_calls")


def choose_cut(history: list[dict], budget: int | None = None) -> tuple[int, bool] | None:
    """(index of the first kept message, whether that message is a turn's user message to carry over into the
    summary message), or None if there is too little to summarise. `budget`: kept tokens to aim for."""
    n = len(history)
    starts = [i for i in range(1, n) if is_turn_start(history, i)]
    last_start = starts[-1] if starts else 1
    replies = [i for i in range(last_start + 1, n) if history[i].get("role") == "assistant"]
    candidates = [(starts[-k], True) for k in range(KEEP_TURNS, 0, -1) if len(starts) >= k]
    candidates += [(replies[-k], False) for k in (2, 1) if len(replies) >= k]
    seen, valid = set(), []
    for cut, absorb in candidates:
        if cut - 1 >= MIN_REPLACED and cut not in seen:
            seen.add(cut)
            valid.append((cut, absorb))
    if not valid:
        return None
    if budget is not None:
        for cut, absorb in valid:
            if estimate(history[cut:]) <= budget:
                return cut, absorb
        return min(valid, key=lambda c: estimate(history[c[0]:]))
    return valid[0]


def _flatten(messages: list[dict]) -> list[list]:
    """[role, text, is_tool_result] entries in plain text: native tool calls and results written out, so the
    summary request needs no tool schemas."""
    out: list[list] = []
    for m in messages:
        role, text = m.get("role"), m.get("content")
        text = text if isinstance(text, str) else (json.dumps(text) if text else "")
        if role == "tool":
            out.append(["user", f"[tool result {m.get('tool_call_id', '')}]\n{text}", True])
            continue
        if role == "assistant" and m.get("tool_calls"):
            calls = "\n".join(f"[tool call {c.get('id', '')}] {c.get('function', {}).get('name', '')}"
                              f"({c.get('function', {}).get('arguments', '')})" for c in m["tool_calls"])
            text = f"{text}\n{calls}".strip()
        out.append([role if role in ("user", "assistant") else "user", text,
                    role == "user" and text.lstrip().startswith(TOOL_RESULT_PREFIX)])
    return out


def build_request(history: list[dict], cut: int, instructions: str | None, window: int | None) -> list[dict]:
    """The summary request: system prompt, the messages to be replaced (plain text), the instruction. If it
    would not fit the window, the oldest tool results are dropped first, then the oldest long messages are
    shortened."""
    # the old <context> block (date, instructions, memory index) is not summarised: the summary message gets a
    # fresh one, so a copy in the summary would be stale or doubled
    entries = _flatten([{**m, "content": strip_context(m["content"])}
                        if m.get("role") == "user" and isinstance(m.get("content"), str) else m
                        for m in history[1:cut]])
    ask = INSTRUCTION + (f"\n\nThe user's instructions for this summary:\n{instructions.strip()}"
                         if instructions and instructions.strip() else "")
    entries.append(["user", ask, False])
    if window:
        limit = max(window - min(SUMMARY_RESERVE, window // 4), 1)
        system = estimate([history[0]])

        def size() -> int:
            return system + sum(estimate_tokens(len(e[1])) for e in entries)

        for e in entries[:-1]:
            if size() <= limit:
                break
            if e[2]:
                e[1] = OMITTED.format(n=len(e[1]))
        for e in entries[:-1]:
            if size() <= limit:
                break
            if len(e[1]) > MAX_SHORT:
                e[1] = e[1][:MAX_SHORT] + SHORTENED.format(n=len(e[1]) - MAX_SHORT)
    messages = [dict(history[0])]
    for role, text, _ in entries:  # merge neighbours with the same role so roles alternate
        if messages[-1]["role"] == role and role != "system":
            messages[-1]["content"] += "\n\n" + text
        else:
            messages.append({"role": role, "content": text})
    return messages


def summary_message(agent, summary: str, trigger: str, carried: str | None) -> dict:
    by = "/compact" if trigger == "manual" else "auto-compaction"
    head = first_turn_context(agent.today, agent.project_instructions, agent.memory_index())
    if agent.todos.items():  # right after the instructions, as it stands (the model wrote it: tags defused)
        head += f"Todo list (still current):\n{escape_shh_tags(agent.todos.render())}\n\n"
    parts = [head + f"[Summary of the earlier conversation, made by {by}]\n\n{summary.strip()}"]
    parts.append("[End of summary. The conversation continues from here.]")
    if carried:
        parts.append(carried)
    return {"role": "user", "content": "\n\n".join(parts)}


def compact(agent, instructions: str | None = None, *, trigger: str = "manual") -> CompactResult:
    """Summarise agent.history in place (see the module docstring). The agent's history only changes when the
    status is "done"."""
    history = agent.history
    before = agent.context_tokens()
    window = agent.context_window()
    budget = int(window * agent.compact_threshold / 2) if window else None
    plan = choose_cut(history, budget)
    if plan is None:
        return CompactResult("skipped", before, None, TOO_SHORT)
    cut, absorb = plan
    if trigger == "auto" and window:
        # what the context would at least hold afterwards: system prompt, kept messages, native tool schemas
        # and a modest summary
        floor = estimate([history[0], *history[cut:]]) + agent.schema_tokens() + min(SUMMARY_FLOOR, window // 20)
        limit = int(agent.compact_threshold * window)
        if floor > limit:
            return CompactResult("skipped", before, None, f"what it would keep already comes to about "
                                 f"{fmt(floor)} tokens, above the threshold of {fmt(limit)}")
    request = build_request(history, cut, instructions, window)
    ui, backend = agent.ui, agent.backend
    kwargs = {k: v for k, v in (("effort", agent.effort), ("temperature", agent.temperature),
                                ("top_p", agent.top_p)) if v is not None}
    content: list[str] = []
    stream = None
    received = False
    ui.set_status(COMPACT)
    try:
        if agent._cancelled():
            raise KeyboardInterrupt
        stream = backend.chat_stream(request, max_tokens=agent.max_tokens, **kwargs)
        for event in stream:
            received = True
            if agent._cancelled():
                raise KeyboardInterrupt
            if event.kind == "content" and event.text:
                content.append(event.text)
    except KeyboardInterrupt:
        ui.set_status(IDLE)
        _close(stream)
        if received:
            usage = getattr(backend, "last_usage", None)
            provenance = getattr(backend, "usage_provenance", "unverified") if usage else ESTIMATED
            agent.usage.record_response(agent.label, usage, provenance,
                                        messages=request, reply_chars=sum(map(len, content)), cancelled=True,
                                        model=agent.model)
        return CompactResult("cancelled", before, None, "compaction cancelled; the history is unchanged")
    except VerificationError as e:
        ui.set_status(IDLE)
        return _verification_failed(agent, before, str(e))
    except ProviderRefusal as e:  # out of credit, key rejected, rate limited: the turn ends (Agent._auto_compact)
        ui.set_status(IDLE)
        if agent._cancelled():
            return CompactResult("cancelled", before, None, "compaction cancelled; the history is unchanged")
        return CompactResult("provider_refused", before, None, "the history is unchanged", error=e)
    except (BackendError, SamplingError) as e:  # SamplingError: the backend refused a parameter before sending
        ui.set_status(IDLE)
        if agent._cancelled():
            return CompactResult("cancelled", before, None, "compaction cancelled; the history is unchanged")
        return CompactResult("backend_error", before, None, f"compaction failed: {e}")
    ui.set_status(IDLE)
    problem = agent._verification_problem(backend.last_verification())
    if problem:
        return _verification_failed(agent, before, problem)
    agent.usage.record_response(agent.label, getattr(backend, "last_usage", None),
                                getattr(backend, "usage_provenance", "unverified"), messages=request,
                                reply_chars=sum(map(len, content)), model=agent.model)
    summary = "".join(content).strip()
    if not summary:
        return CompactResult("backend_error", before, None, "compaction failed: the model sent an empty summary")
    verification = backend.last_verification()
    from .agent import strict_reply  # not at the top: agent.py and this module use each other
    entry = {"agent": agent.label, "model": agent.model, "byte_binding": verification.byte_binding_ok,
             "strict": strict_reply(verification), "line": agent.verification_line(verification),
             "grace": getattr(verification, "release_grace", ""),
             "withdrawn": getattr(verification, "release_withdrawn", "")}
    if trigger == "auto":  # part of the turn: the turn's ✓ line counts it
        agent.verification_log.append(entry)
    reload = getattr(agent, "reload_instructions", None)
    reloaded = reload() if reload is not None else None  # before the summary message, which carries them
    carried = history[cut].get("content") if absorb else None
    kept = history[cut + 1:] if absorb else history[cut:]
    replaced = cut - 1 + (1 if absorb else 0)
    agent.history[:] = [history[0], summary_message(agent, summary, trigger, carried), *kept]
    sync = getattr(agent, "sync_lazy_instructions", None)
    if sync is not None:  # instruction files loaded on the way and summarised away are loaded again when needed
        sync()
    # what the next request carries: the history and the native tool schemas (as `before` counted them)
    after = estimate(agent.history) + agent.schema_tokens()
    agent.usage.set_context_estimate(agent.label, after)
    note = f"Compacted {replaced} messages ({fmt(before)} → {fmt(after)} tokens)"
    if agent.depth == 0:
        if trigger != "auto":  # /compact is no turn, so no turn's ✓ line counts its reply: it gets its own
            show = getattr(agent, "show_verified_log", None)
            if show is not None:
                show([entry])
        ui.info(note)
    else:
        ui.note(note)
    if reloaded and reloaded.get("line"):
        (ui.info if agent.depth == 0 else ui.note)(reloaded["line"])
    if agent.depth == 0 and agent.on_compaction is not None:
        agent.on_compaction({"replaced": replaced, "model": agent.model, "trigger": trigger,
                             "tokens_before": before, "tokens_after": after,
                             "verified": {"strict": True,  # an unbound summary was rejected above
                                          "byte_binding": verification.byte_binding_ok},
                             **({"instructions": {k: reloaded[k] for k in ("files", "changes")}}
                                if reloaded else {})})
    return CompactResult("done", before, after, note)


def _verification_failed(agent, before: int, problem: str) -> CompactResult:
    """The summary failed verification. The main agent says so here; a sub-agent does not, since it raises the
    bare `problem` (the result's error) and its parent's turn says it once (Agent._auto_compact)."""
    agent.backend.drop_session()  # the backend already does this; repeated to fail closed
    if not getattr(agent, "raise_verification", False):
        from .agent import verification_failed_text  # not at the top: agent.py and this module use each other

        agent.ui.error(verification_failed_text(problem, utf8=getattr(agent.ui, "utf8", True),
                                                what="the conversation summary",
                                                outcome="it was discarded and the conversation is unchanged"))
    return CompactResult("verification_failed", before, None,
                         f"the summary failed verification ({problem}); the history is unchanged",
                         error=VerificationError(problem))


def _close(stream) -> None:
    try:
        if hasattr(stream, "close"):
            stream.close()
    except Exception:  # noqa: BLE001 - the reply is being thrown away anyway
        pass

"""Saves the conversation to an encrypted session file (sessions.py) as each turn ends.

What goes in, per turn:
  * every message the agent will re-send on the next request (user, assistant, tool results), exactly as it
    sits in the history; the system prompt is not stored, it is rebuilt on resume;
  * for each sub-agent, the report the main agent received (not the sub-agent's own transcript, except for one
    stopped mid-task and kept for resuming: see kept_change);
  * the turn's token usage;
  * an audit record: which backend, model and attested enclave answered, the code release or signing
    address, platform, GPU count, whether strict per-response verification held, and when; plus the turn's
    web calls (tool, backend, query or URL, approved or denied, fallback, sources), the websearch enclave's
    summary, and "web_tainted" once web content is in the conversation.

Besides turns, it records compactions (record_compaction: the summary and the kept messages, so a resumed
session continues from exactly the compacted history), /model switches (model_switch: which model and
enclave took over) and changes to the saved memories (memory_change: id, scope, action and who made it, not
the text), all also listed in /audit; and sub-agents stopped mid-task that were kept for resuming, with their
conversations (kept_change: kept.py), and when they are dropped or resumed.

Nothing is created until a turn ends with a reply from the model, so starting shh-code and quitting, or
a first request that fails (a bad API key, say), leaves no file; the audit records of turns that ended
before that are written when the file is created. A turn cancelled with Ctrl-C is saved as the agent
leaves it: the prompt, any tool calls closed with "cancelled" results and the "[interrupted by user]"
reply, so a resumed session has no unanswered prompt. In incognito mode the recorder keeps the audit
records in memory for /audit and writes nothing at all.
If a write fails, saving stops for the rest of the run with a warning that says why and what the file still
holds; it never stops the conversation.
"""
from __future__ import annotations

import contextlib
import datetime as _dt
import os
import signal
import threading
from typing import Any

from .sessions import CHAT_PROJECT, SessionError, SessionStore, display_time

TITLE_CHARS = 80
INTERRUPTED = "[interrupted by user]"  # the reply the agent records for a turn stopped with Ctrl-C


def now_iso(ts: float | None = None) -> str:
    t = _dt.datetime.fromtimestamp(ts, _dt.UTC) if ts is not None else _dt.datetime.now(_dt.UTC)
    return t.isoformat(timespec="seconds").replace("+00:00", "Z")


def make_title(text: str) -> str:
    t = " ".join(str(text).split())
    return t if len(t) <= TITLE_CHARS else t[:TITLE_CHARS - 1] + "…"


def attestation_facts(report) -> dict:
    """What an attestation report says about the enclave, as stored in audit and model_switch records."""
    facts: dict[str, Any] = dict(getattr(report, "audit", None) or {})
    attested = facts.pop("attested_at", None)
    return {
        "backend": getattr(report, "backend", "") or None,
        "model": getattr(report, "model", "") or None,
        "provider": getattr(report, "provider", "") or None,
        "enclave_host": facts.get("enclave_host"),
        "release": facts.get("release"),
        "signing_address": facts.get("signing_address") or getattr(report, "signing_address", "") or None,
        "platform": facts.get("platform"),
        "gpus": facts.get("gpus"),
        "attested_at": now_iso(attested) if isinstance(attested, (int, float)) else None,
        "attestation_ok": bool(report is not None and report.ok),
        **({"release_grace": facts["release_grace"]} if facts.get("release_grace") else {}),
        **({"withdrawn": facts["withdrawn"]} if facts.get("withdrawn") else {}),
    }


def build_audit(agent, report, status: str) -> dict:
    """The audit record for the turn that just ended, from the backend's latest attestation report and the
    replies verified during the turn (sub-agents' included)."""
    backend = agent.backend
    report = getattr(backend, "last_report", None) or report
    facts: dict[str, Any] = dict(getattr(report, "audit", None) or {})
    attested = facts.pop("attested_at", None)
    log = list(agent.verification_log)
    if status == "verification_failed":
        result = "failed"
    elif not log:
        result = "no verified replies"
    else:
        result = "pass" if all(e.get("byte_binding") is True for e in log) else "failed"
    rec = {
        "type": "audit",
        "turn": agent.usage.turn,
        "timestamp": now_iso(),
        "backend": getattr(report, "backend", "") or backend.name,
        "model": getattr(report, "model", ""),
        "provider": getattr(report, "provider", ""),
        "enclave_host": facts.get("enclave_host"),
        "release": facts.get("release"),
        "signing_address": facts.get("signing_address") or getattr(report, "signing_address", "") or None,
        "platform": facts.get("platform"),
        "gpus": facts.get("gpus"),
        "attested_at": now_iso(attested) if isinstance(attested, (int, float)) else None,
        "attestation_ok": bool(report is not None and report.ok),
        **({"release_grace": facts["release_grace"]} if facts.get("release_grace") else {}),
        **({"withdrawn": facts["withdrawn"]} if facts.get("withdrawn") else {}),
        "strict": True,  # always since the backend without strict verification was removed; older records may say false
        "strict_result": result,
        "replies_verified": len(log),
        "turn_status": status,
    }
    extra = list(getattr(agent, "attested_log", None) or [])
    if extra:  # other models' enclaves first attested in this turn, for sub-agents
        rec["also_attested"] = extra
    models = list(dict.fromkeys(e["model"] for e in log if e.get("model")))
    if len(models) > 1:
        rec["models"] = models
    web_calls = [dict(e) for e in getattr(agent, "web_log", None) or []]
    if web_calls:  # WebSearch and WebFetch calls of the turn, sub-agents' included (web/webtools.py)
        rec["web"] = web_calls
        enclave = getattr(getattr(agent, "web", None), "enclave", None)
        if enclave is not None and any(e.get("backend") in ("tinfoil", "tinfoil-then-local") for e in web_calls):
            from .web.webtools import enclave_facts

            rec["web_enclave"] = enclave_facts(enclave)
    loads = [dict(e) for e in getattr(agent, "instructions_log", None) or []]
    if loads:  # instruction files loaded on the way (instructions.load_lazy), sub-agents' included
        rec["instructions"] = loads
    if getattr(agent, "web_tainted", False):
        rec["web_tainted"] = True  # web content is in the conversation: a resumed session keeps the memory rule
    return rec


def _enclave_parts(a: dict) -> list[str]:
    parts = [str(a[key]) for key in ("enclave_host", "release", "signing_address", "platform") if a.get(key)]
    if a.get("gpus") is not None:
        parts.append(f"{a['gpus']} GPU{'' if a['gpus'] == 1 else 's'}")
    if a.get("release_grace"):  # accepted on a release other than the newest listed one
        parts.append(f"previous release: {a['release_grace']}")
    if a.get("withdrawn"):  # a withdrawn release the user chose to continue with
        parts.append(f"withdrawn release, continued at the user's answer: {a['withdrawn']}")
    return parts


def format_audit(a: dict) -> str:
    """One line per audit record (a turn, a compaction, a model switch or a memory change), for /audit and
    `shh-code sessions show`. Times are local, with the UTC offset."""
    kind = a.get("type") or "audit"
    if kind == "memory":
        action = a.get("action")
        verb = {"add": "saved", "update": "updated", "delete": "deleted"}.get(action, action) if isinstance(
            action, str) else action
        return " · ".join(["memory", display_time(a.get("time")), f"{verb} {a.get('id') or '?'}",
                           f"{a.get('scope') or '?'} scope", f"by the {a.get('source') or '?'}"])
    if kind == "model_switch":
        att = a.get("attestation") or {}
        where = f" ({a['backend']})" if a.get("backend") else ""
        parts = ["model switch", display_time(a.get("time")), f"{a.get('from') or '?'} → {a.get('to') or '?'}{where}"]
        parts += _enclave_parts(att)
        parts.append("attestation " + ("ok" if att.get("attestation_ok") else "NOT verified"))
        if att.get("attested_at"):
            parts.append(f"attested {display_time(att['attested_at'])}")
        return " · ".join(parts)
    if kind == "compaction":
        parts = ["compaction", display_time(a.get("time")), str(a.get("model") or "?"),
                 f"{a.get('replaced', '?')} earlier messages summarized, {a.get('kept', '?')} kept"]
        v = a.get("verified") or {}
        if v:
            how = "strict on" if v.get("strict") else "strict off"
            bound = v.get("byte_binding")
            parts.append(f"summary verified ({how}, byte binding "
                         + ("held" if bound is True else "did not hold" if bound is False else "unknown") + ")")
        else:
            parts.append("summary verification not recorded")
        return " · ".join(parts)
    parts = [f"turn {a.get('turn', '?')}", display_time(a.get("timestamp")),
             f"{a.get('backend') or '?'} / {a.get('model') or '?'}"]
    parts += _enclave_parts(a)
    parts.append(f"strict {'on' if a.get('strict') else 'off'}: {a.get('strict_result', '?')}")
    parts.append(f"{a.get('replies_verified', 0)} verified repl{'y' if a.get('replies_verified') == 1 else 'ies'}")
    if a.get("attested_at"):
        parts.append(f"attested {display_time(a['attested_at'])}")
    if a.get("models"):
        parts.append(f"replies from {', '.join(map(str, a['models']))}")
    for x in a.get("also_attested") or []:
        if isinstance(x, dict):
            parts.append(" ".join([f"attested {x.get('model') or '?'} for {x.get('for') or '?'}:",
                                   ", ".join(_enclave_parts(x)) or "?",
                                   "(ok)" if x.get("attestation_ok") else "(NOT verified)"]))
    if a.get("turn_status") and a["turn_status"] != "done":
        parts.append(f"turn ended: {a['turn_status']}")
    line = " · ".join(parts)
    if a.get("web") or a.get("web_enclave"):
        from .web.webtools import enclave_line, format_web

        extra = [format_web(e) for e in a.get("web") or [] if isinstance(e, dict)]
        if isinstance(a.get("web_enclave"), dict):
            extra.append(enclave_line(a["web_enclave"]))
        line += "".join(f"\n    {x}" for x in extra)
    for x in a.get("instructions") or []:
        if isinstance(x, dict) and isinstance(x.get("files"), list):
            line += f"\n    instructions loaded by {x.get('agent') or '?'} ({x.get('tool') or '?'}): " \
                    f"{', '.join(map(str, x['files']))}"
    return line


@contextlib.contextmanager
def _defer_sigint():
    """Hold Ctrl-C off while a turn's records are written, so the file and the saved position stay in step;
    a Ctrl-C that arrives meanwhile is raised as KeyboardInterrupt once the writes are done. Only the main
    thread can install signal handlers, so elsewhere this does nothing."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    try:
        previous = signal.getsignal(signal.SIGINT)
    except (ValueError, OSError):
        yield
        return
    caught: list[int] = []
    try:
        signal.signal(signal.SIGINT, lambda signum, frame: caught.append(signum))
    except (ValueError, OSError, TypeError):
        yield
        return
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous if previous is not None else signal.SIG_DFL)
    if caught:
        raise KeyboardInterrupt


class SessionRecorder:
    """Appends each finished turn to one session. `store` None means incognito."""

    def __init__(self, store: SessionStore | None, project: str, meta: dict, ui, *, report=None,
                 writer=None, loaded=None, session_id: str | None = None) -> None:
        self.store = store
        self.project = project
        self.meta = dict(meta)
        self.ui = ui
        self.report = report  # the startup attestation, used when the backend keeps no last_report
        self.writer = writer
        self.session_id: str | None = writer.session_id if writer is not None else None
        self.requested_id = session_id
        self.title = loaded.title if loaded is not None else ""
        self.pending_title: str | None = None
        self.audits: list[dict] = list(loaded.audits) if loaded is not None else []
        messages = loaded.messages if loaded is not None else []
        self._saved = 1 + len(messages)  # history index of the first message not saved yet (0 is the system prompt)
        self._last_content = messages[-1].get("content") if messages else None
        self._todos = _todo_state(loaded) if loaded is not None else None
        self.failed = False
        # records to write once the file exists: audits of turns that ended without a reply, model switches,
        # and ("compaction", info) for a compaction, whose record is built from the history at that point
        self._unsaved: list = []

    @property
    def incognito(self) -> bool:
        return self.store is None

    # ------------------------------------------------------------ writing

    def _append(self, record: dict) -> None:
        self.writer.append(record)

    def _ensure_writer(self, user_text: str) -> None:
        if self.writer is not None:
            return
        if self.store is None:  # incognito; callers return before this
            raise SessionError("incognito: there is no session store to write to")
        self.title = self.pending_title or make_title(user_text)
        meta = {**self.meta, "title": self.title, "created": now_iso()}
        self.writer = self.store.new_session(meta, self.project, session_id=self.requested_id)
        self.requested_id = None
        self.pending_title = None
        self.session_id = self.writer.session_id
        how = "shh-code chat -r" if self.project == CHAT_PROJECT else "-r"
        self.ui.info(f"session {self.session_id} (saved encrypted; resume with {how} {self.session_id[:8]})")

    def end_turn(self, agent, user_text: str, status: str) -> None:
        with _defer_sigint():
            self._end_turn(agent, user_text, status)

    def _end_turn(self, agent, user_text: str, status: str) -> None:
        audit = build_audit(agent, self.report, status)
        # numbered across the whole session, resumed runs included
        audit["turn"] = sum(1 for a in self.audits if a.get("type", "audit") == "audit") + 1
        self.audits.append(audit)
        if self.incognito or self.failed:
            return
        history = agent.history
        if self.writer is None and not _has_reply(history[self._saved:]):
            # no reply yet (the request failed, or Ctrl-C came first): no file; the prompt stays in the
            # history and is saved with the first turn that gets an answer
            self._unsaved.append(audit)
            return
        try:
            self._ensure_writer(user_text)
            self._flush_unsaved(agent)
            if 1 < self._saved <= len(history):
                prev = history[self._saved - 1]
                old, new = self._last_content, prev.get("content")
                # the agent merged this prompt into an unanswered user message that was already saved
                if isinstance(old, str) and isinstance(new, str) and new != old and new.startswith(old):
                    self._append({"type": "message", "role": prev["role"], "content": new[len(old):],
                                  "continues": True})
                    self._last_content = new
            # the position advances after every record that made it to disk, so a Ctrl-C part way through
            # leaves nothing that the next turn would write a second time
            for index in range(self._saved, len(history)):
                m = history[index]
                self._append({"type": "message", **{k: v for k, v in m.items() if k != "type"}})
                self._saved = index + 1
                self._last_content = m.get("content")
            for r in agent.subagent_reports:
                self._append({"type": "subagent_summary", **r})
            self._append({**self._usage_record(agent), "turn": audit["turn"]})
            self._append(audit)
            items, now = agent.todos.items(), getattr(agent.todos, "now", "")  # the list and its "now" note
            if (items, now) != self._todos:
                self._append({"type": "todos", "todos": items, **({"now": now} if now else {})})
                self._todos = (items, now)
        except (SessionError, OSError) as e:
            self.failed = True
            self.ui.warn(self._saving_off(e))

    def _flush_unsaved(self, agent) -> None:
        while self._unsaved:
            item = self._unsaved[0]
            if isinstance(item, tuple):
                self._write_compaction(agent, item[1])
            else:
                self._append(item)
            self._unsaved.pop(0)

    def _write_compaction(self, agent, info: dict) -> None:
        history = agent.history
        kept = [dict(m) for m in history[2:]]
        replaced = info.get("replaced")
        saved_before = self._saved - 1 if self.writer is not None else 0
        if isinstance(replaced, int) and not isinstance(replaced, bool) and replaced >= 0:
            kept_saved = max(0, min(len(kept), saved_before - replaced))
        else:
            kept_saved = 0
        rec = {k: v for k, v in info.items() if k not in ("type", "summary_message", "kept", "kept_saved")}
        rec.update({"type": "compaction", "summary_message": dict(history[1]), "kept": kept,
                    "kept_saved": kept_saved})
        self._append(rec)
        self._saved = len(history)
        self._last_content = history[-1].get("content")

    def record_compaction(self, agent, info: dict) -> None:
        """Call right after the agent compacted its history to [system prompt, summary message, *kept], at
        any point (mid-turn or from /compact). `info`: "replaced" (int, how many messages after the system
        prompt the summary stands for; needed so `sessions show` does not repeat the kept ones), "model",
        "verified" (how the summary reply was verified: {"strict", "byte_binding", ...}; keys it lacks are
        filled in from the backend), plus anything else worth keeping (e.g. "trigger", "tokens_before"). Written
        at once when the session file exists, otherwise with the first saved turn."""
        if len(agent.history) < 2:
            return
        entry = {"type": "compaction", "time": now_iso(), **{k: v for k, v in info.items() if k != "type"}}
        entry.setdefault("model", getattr(getattr(agent.backend, "last_report", None), "model", None)
                         or self.meta.get("model"))
        # the backend's current attestation facts, with what the caller knows about the summary reply on top
        entry["verified"] = {**_verified_now(agent), **(entry.get("verified") or {})}
        self.audits.append({**{k: v for k, v in entry.items() if k not in ("summary_message", "kept")},
                            "kept": len(agent.history) - 2})
        if self.incognito or self.failed:
            return
        # only the latest compaction before the file exists matters: its record holds the whole history
        self._unsaved = [u for u in self._unsaved if not isinstance(u, tuple)] + [("compaction", entry)]
        if self.writer is not None:
            self._write_now(agent)

    def model_switch(self, from_model: str | None, to_model: str, attestation, *, backend: str | None = None
                     ) -> None:
        """Call after /model attested `to_model` and the agent switched to it. `attestation`: the new
        model's AttestationReport, or an already built dict like attestation_facts() returns. Later turns,
        /clear and a resumed session use the new model."""
        att = attestation if isinstance(attestation, dict) else attestation_facts(attestation)
        rec = {"type": "model_switch", "from": from_model, "to": to_model, "backend": backend or None,
               "attestation": dict(att), "time": now_iso()}
        self.audits.append(rec)
        self.meta["model"] = to_model
        if backend:
            self.meta["backend"] = backend
        if self.incognito or self.failed:
            return
        self._unsaved.append(rec)
        if self.writer is not None:
            self._write_now(None)

    def memory_change(self, change: dict) -> None:
        """Call after a saved memory was added, updated or deleted: {"action", "id", "scope", "source"}. Only
        those facts are recorded, never the memory's text. Written at once when the session file exists,
        otherwise with the first saved turn."""
        rec = {"type": "memory", **{k: change.get(k) for k in ("action", "id", "scope", "source")}, "time": now_iso()}
        self.audits.append(rec)
        if self.incognito or self.failed:
            return
        self._unsaved.append(rec)
        if self.writer is not None:
            self._write_now(None)

    def kept_change(self, record: dict) -> None:
        """Call when a sub-agent stopped mid-task was kept, or a kept one dropped (kept.py): the "kept_agent"
        record, written at once when the session file exists, otherwise with the first saved turn; nothing in
        incognito or sealed runs, where they live in memory only."""
        if self.incognito or self.failed:
            return
        self._unsaved.append(dict(record))
        if self.writer is not None:
            self._write_now(None)

    def _write_now(self, agent) -> None:
        try:
            with _defer_sigint():
                self._flush_unsaved(agent)
        except (SessionError, OSError) as e:
            self.failed = True
            self.ui.warn(self._saving_off(e))

    def _saving_off(self, e: Exception) -> str:
        why = e.strerror if isinstance(e, OSError) and e.strerror else str(e)
        msg = f"Could not save this turn to the session ({why}); saving is off for the rest of this run."
        if self.writer is None:
            return msg + " Nothing of this conversation was saved."
        sid = self.session_id or "?"  # set together with the writer
        if getattr(self.writer, "broken", False):
            kept = (f" Session {sid} keeps everything written before the error, but the failed write could not be "
                    f"cut back off the file; resuming it (-r {sid[:8]}) drops that incomplete record with a warning.")
        else:
            kept = (f" Session {sid} keeps everything written before the error, including any part of this turn "
                    f"that made it to disk, and nothing partial; resume it with -r {sid[:8]}.")
        return msg + kept

    @staticmethod
    def _usage_record(agent) -> dict:
        u = agent.usage
        turn = u.turn_totals()
        rec = {"type": "usage", "turn": u.turn, "tokens_in": turn.prompt, "tokens_out": turn.completion,
               "cached": turn.cached, "requests": turn.requests, "provenance": turn.provenance, "agents": {}}
        for label in u.agents():
            t = u.turn_totals(label)
            if t.requests:
                rec["agents"][label] = {"tokens_in": t.prompt, "tokens_out": t.completion, "cached": t.cached,
                                        "requests": t.requests}
        # the whole session's totals so far, earlier runs included: what a resumed session starts from
        rec["session_total"] = u.snapshot()
        return rec

    # ------------------------------------------------------------ commands

    def rename(self, title: str) -> str:
        title = make_title(title)
        if not title:
            return "usage: /rename <title>"
        if self.incognito:
            return "Incognito: nothing is saved, so there is nothing to rename."
        if self.writer is None:
            self.pending_title = title
            return f"The session will be called {title!r} once the first turn is saved."
        # Ctrl-C is held off until the record is written whole (then raised); a write error goes to the caller
        with _defer_sigint():
            self._append({"type": "rename", "title": title})
            self.title = title
        return f"Renamed session {self.session_id} to {title!r}."

    def close(self) -> None:
        if self.writer is not None:
            try:
                self.writer.close()
            except OSError:
                pass

    def describe(self) -> str:
        if self.incognito:
            return "incognito: this conversation is not saved"
        if self.session_id:
            return f"session {self.session_id}" + (f": {self.title}" if self.title else "")
        return "new session (saved encrypted after the first turn)"


def _has_reply(messages: list[dict]) -> bool:
    """Whether the model answered: an assistant message with text or tool calls, other than the marker the
    agent adds for a turn stopped with Ctrl-C."""
    for m in messages:
        if m.get("role") != "assistant":
            continue
        c = m.get("content")
        if m.get("tool_calls") or (isinstance(c, str) and c.strip() and c.strip() != INTERRUPTED):
            return True
    return False


def _verified_now(agent) -> dict:
    """How the latest reply (a compaction summary, when called right after one) was verified."""
    backend = agent.backend
    log = list(getattr(agent, "verification_log", None) or [])
    out = {"strict": True,
           "byte_binding": log[-1].get("byte_binding") if log else None}
    report = getattr(backend, "last_report", None)
    if report is not None:
        f = attestation_facts(report)
        out.update({k: f[k] for k in ("enclave_host", "release", "signing_address", "attestation_ok")})
    return out


def project_root() -> str:
    return os.path.realpath(os.getcwd())


def _todo_state(loaded) -> tuple | None:
    """The saved todo list as (items, now), cleaned as TodoList keeps it (what the next save compares with)."""
    from .safetools import TodoList

    todos = TodoList()
    try:
        todos.replace(loaded.todos or [], getattr(loaded, "todos_now", None))
    except Exception:  # noqa: BLE001 - a list that no longer validates is written again on the next change
        return None
    return todos.items(), todos.now

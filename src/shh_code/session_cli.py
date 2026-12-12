"""The command-line side of saved sessions: opening the store, picking a session, reporting load errors,
printing a session, and the `shh-code sessions ...` subcommand."""
from __future__ import annotations

import argparse
import getpass
import json
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass

from .batchbox import BatchBox, bar, start_line
from .lineinput import prompt_input
from .prompt import strip_context
from .recorder import INTERRUPTED, format_audit
from .sessions import (
    CHAT_PROJECT,
    MIN_PASSPHRASE,
    PASSPHRASE_ENV,
    AmbiguousSession,
    LoadedSession,
    PassphraseRequired,
    SessionBusy,
    SessionCorrupt,
    SessionError,
    SessionInfo,
    SessionNotFound,
    SessionStore,
    WrongKey,
    WrongPassphrase,
    display_time,
)
from .toolcalls import UPDATE_MAX, one_line, parse_tool_calls, split_update
from .tools import split_notes

EXIT_OK, EXIT_USAGE = 0, 2
SHOW_TOOL_LINES = 12


def warn_env_ignored(store: SessionStore, ui) -> None:
    """One line on stderr when the passphrase variable was set but passphrase mode is not set up."""
    if getattr(store, "env_passphrase_ignored", False):
        text = (f"warning: {PASSPHRASE_ENV} is set but no session passphrase is set up, so it is ignored; "
                "`shh-code sessions --set-passphrase` sets one")
        startup = getattr(ui, "startup", None)  # the interactive banner's notices block (cli.py)
        if startup is not None:
            startup.notice(text)
        else:
            ui.note(text)


def ask_passphrase(prompt: str = "Session passphrase: ") -> str:
    return getpass.getpass(prompt)


NO_PASSPHRASE = "no passphrase given"


def read_passphrase(getpass_fn: Callable[[str], str], prompt: str) -> str:
    """The passphrase typed at `prompt`. Ctrl-D (end of input) raises PassphraseRequired, which every caller
    reports as a usage error (exit code 2), as it does a missing passphrase without a terminal; Ctrl-C stays a
    KeyboardInterrupt (exit code 130)."""
    try:
        return getpass_fn(prompt)
    except EOFError:
        raise PassphraseRequired(NO_PASSPHRASE) from None


def open_store(interactive: bool, *, getpass_fn: Callable[[str], str] | None = None) -> SessionStore:
    """The session store, unlocked when passphrase mode is on (the environment variable, or a prompt on a
    terminal). Raises SessionError (PassphraseRequired, WrongPassphrase, ...) with a message for the user."""
    store = SessionStore()
    if store.passphrase_enabled() and not store.unlocked():
        if not interactive:
            raise PassphraseRequired(f"saved sessions are protected by a passphrase: set {PASSPHRASE_ENV} "
                                     "or use --incognito")
        store.set_passphrase(read_passphrase(getpass_fn or ask_passphrase, "Session passphrase: "))
    return store


# ---------------------------------------------------------------- listing and picking

def _when(info: SessionInfo) -> str:
    """When the session was last used: what the list is ordered by (and what -c picks), so the times shown go
    down the list (`sessions show` has the creation time)."""
    return display_time(info.mtime)


def session_row(info: SessionInfo) -> str:
    if info.error:
        return f"{info.id}  unreadable: {info.error}"
    turns = f"{info.turns} turn{'' if info.turns == 1 else 's'}"
    row = f"{info.id}  {_when(info)}  {turns:>9}  {info.model or '?'}  {info.title or '(untitled)'}"
    if info.dropped_bytes:
        row += f"  [warning: ends in an incomplete record; {info.dropped_bytes} bytes are dropped when loading]"
    return row


def where(project: str) -> str:
    """'in this project', or 'in chat mode' for the chat bucket."""
    return "in chat mode" if project == CHAT_PROJECT else "in this project"


def list_lines(store: SessionStore, project: str) -> list[str]:
    sessions = store.list_sessions(project)
    if not sessions:
        return [f"No saved sessions {where(project)}."]
    head = f"Sessions {where(project)}, last used first ({len(sessions)}):"
    return [head] + ["  " + session_row(i) for i in sessions]


def pick(store: SessionStore, project: str, ui, input_fn: Callable[[str], str],
         exclude: str | None = None) -> str | None:
    """Interactive picker: the session id chosen, or None if there is nothing to pick or the user cancelled
    (both said on screen). `exclude` (the current session) is not offered; with one session left the question is
    a plain yes or no."""
    every = store.list_sessions(project)
    sessions = [i for i in every if i.id != exclude]
    if not sessions:
        ui.warn(f"No {'other ' if len(every) > len(sessions) else ''}saved sessions {where(project)} to resume.")
        return None
    if len(sessions) == 1:
        ui.line(f"The only other saved session {where(project)}:" if exclude else
                f"The only saved session {where(project)}:")
        ui.line(f"  {session_row(sessions[0])}")
        try:
            answer = input_fn("Resume it? [y/N] ").strip().lower()
        except EOFError:
            answer = ""
        if answer in ("y", "yes", "1"):
            return sessions[0].id
        ui.info("No session picked.")
        return None
    ui.line(f"Saved sessions {where(project)}, last used first:")
    for n, info in enumerate(sessions, 1):
        ui.line(f"  {n:>2}. {session_row(info)}")
    while True:
        try:
            answer = input_fn(f"Resume which session? (1-{len(sessions)}, Enter to cancel) ").strip()
        except EOFError:
            answer = ""
        if not answer:
            ui.info("No session picked.")
            return None
        if answer.isdigit() and 1 <= int(answer) <= len(sessions):
            return sessions[int(answer) - 1].id
        matches = [i for i in sessions if i.id.startswith(answer.lower())]
        if len(matches) == 1:
            return matches[0].id
        ui.warn(f"Type a number from 1 to {len(sessions)}, or press Enter to cancel.")


# ---------------------------------------------------------------- names in the /resume suggestion menu

MENU_SESSIONS = 50  # sessions whose names the /resume menu shows (the most recent); older ones show their id only
CANT_READ = "(can't read)"
IN_USE = "(open in another shh-code)"


@dataclass(frozen=True)
class MenuSession:
    """One /resume suggestion: the id, when it was last written, and its title and turn count once decrypted.
    `title` None means no name is shown (passphrase mode still locked, or past MENU_SESSIONS); `note` says why
    a session has no name although one was looked for."""
    id: str
    mtime: float
    title: str | None = None
    turns: int | None = None
    note: str | None = None


class SessionNames:
    """The /resume suggestions with each session's name, decrypted locally from its own records (the title
    the first prompt gave it, or the last /rename) with the key already in hand: the install key file, or the
    passphrase key once unlocked. Nothing ever asks for a passphrase here; while passphrase mode is locked
    the menu shows ids only.

    Nothing is decrypted until the menu first asks (typing "/resume "), and only the MENU_SESSIONS most recent
    sessions are. The names live in memory for the life of the process and are never written anywhere; an
    entry is read again only when its file changed (size or modification time). The session this process is
    writing is left out, as the /resume picker leaves it out."""

    def __init__(self, store: SessionStore, project: str, current: Callable[[], str | None] = lambda: None,
                 limit: int = MENU_SESSIONS) -> None:
        self.store, self.project, self.current, self.limit = store, project, current, limit
        self._cache: dict[str, tuple[tuple[int, int], MenuSession]] = {}

    def __call__(self) -> list[MenuSession]:
        locked = self.store.passphrase_enabled() and not self.store.unlocked()
        current = self.current()
        out: list[MenuSession] = []
        for sid, st in self.store.session_stats(self.project):
            if sid == current:
                continue
            if locked or len(out) >= self.limit:
                out.append(MenuSession(sid, st.st_mtime))
                continue
            stamp = (st.st_mtime_ns, st.st_size)
            hit = self._cache.get(sid)
            if hit is not None and hit[0] == stamp:
                out.append(hit[1])
                continue
            entry, keep = self._read(sid, st.st_mtime)
            if keep:
                self._cache[sid] = (stamp, entry)
            out.append(entry)
        return out

    def _read(self, sid: str, mtime: float) -> tuple[MenuSession, bool]:
        """(the entry, whether to keep it): a lock or a busy file can change without the file changing."""
        try:
            s = self.store.peek(sid, self.project)
        except PassphraseRequired:
            return MenuSession(sid, mtime), False
        except SessionBusy:
            return MenuSession(sid, mtime, note=IN_USE), False
        except Exception:  # noqa: BLE001 - damaged, a wrong key, gone: the menu must never break the prompt
            return MenuSession(sid, mtime, note=CANT_READ), True
        return MenuSession(sid, mtime, title=s.title or "(untitled)", turns=s.turns), True


def age_text(mtime: float, now: float | None = None) -> str:
    """How long ago, short: "just now", "5m ago", "2h ago", "3d ago", or the date past 60 days."""
    secs = max(0, (time.time() if now is None else now) - mtime)
    if secs < 60:
        return "just now"
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60)):
        if secs >= size:
            if unit == "d" and secs >= 60 * 86400:
                return time.strftime("%Y-%m-%d", time.localtime(mtime))
            return f"{int(secs // size)}{unit} ago"
    return "just now"  # pragma: no cover


def _cells(text: str) -> int:
    from rich.cells import cell_len

    return cell_len(text)


def clip_cells(text: str, width: int, utf8: bool = True) -> str:
    """`text` cut to at most `width` terminal cells, ending in an ellipsis when cut ("..." without UTF-8)."""
    if _cells(text) <= width:
        return text
    mark = "…" if utf8 else "..."
    room = width - _cells(mark)
    if room <= 0:
        return mark[:max(0, width)]
    from rich.cells import get_character_cell_size as cell

    out, used = "", 0
    for ch in text:
        if used + cell(ch) > room:
            break
        out += ch
        used += cell(ch)
    return out + mark


def menu_id(entry: MenuSession, utf8: bool = True) -> str:
    """The id as the menu shows it: its first 8 hex digits (it still inserts the whole id)."""
    return entry.id[:8] + ("…" if utf8 else "~")


def menu_label(entry: MenuSession, width: int, now: float | None = None, utf8: bool = True) -> str:
    """The text beside the id in the /resume menu, at most `width` cells: the session's name, sanitised to one
    line with every control character shown as a visible escape (so nothing in a title can reach the terminal
    as an escape sequence), cut with an ellipsis to fit, then the age and the turn count, which are kept whole
    as long as there is any room for the name."""
    from .ui import sanitize_line

    dot = " · " if utf8 else " - "
    tail = dot + age_text(entry.mtime, now)
    if entry.turns is not None:
        tail += f"{dot}{entry.turns} turn{'' if entry.turns == 1 else 's'}"
    name = entry.title if entry.title is not None else (entry.note or "")
    name = sanitize_line(name)
    if not name:
        return clip_cells(tail.lstrip(" ·-"), width, utf8)
    if _cells(name) + _cells(tail) <= width:
        return name + tail
    if width - _cells(tail) >= 8:
        return clip_cells(name, width - _cells(tail), utf8) + tail
    return clip_cells(name, width, utf8)


# ---------------------------------------------------------------- load errors

def describe_load_error(e: SessionError, what: str = "the session") -> str:
    if isinstance(e, SessionCorrupt):
        where = f" (record {e.index})" if e.index is not None else ""
        return (f"cannot resume {what}: the file is damaged or was tampered with{where}. {e}. "
                f"Nothing was dropped and the file was left as it is"
                + (f": {e.path}" if e.path else "") + ".")
    if isinstance(e, WrongPassphrase):
        return f"cannot resume {what}: wrong passphrase. {e}."
    if isinstance(e, WrongKey):
        return f"cannot resume {what}: it was encrypted with a different key. {e}."
    if isinstance(e, PassphraseRequired):
        return f"cannot resume {what}: {e}."
    return f"cannot resume {what}: {e}"


def offer_fresh(e: SessionError, ui, interactive: bool, input_fn: Callable[[str], str]) -> bool:
    """Report a session that cannot be loaded. True if the user chose to start a fresh session instead."""
    ui.error(f"error: {describe_load_error(e)}")
    if interactive:
        try:
            answer = input_fn("Start a fresh session instead? [y/N] ").strip().lower()
        except EOFError:
            answer = ""
        return answer in ("y", "yes")
    ui.error("hint: run without -c/-r to start a fresh session; `shh-code sessions list` shows the saved "
             "ones and `shh-code sessions delete ID` removes one")
    return False


# ---------------------------------------------------------------- showing a session

def _clip(text: str, lines: int = SHOW_TOOL_LINES) -> str:
    rows = text.splitlines() or [""]
    if len(rows) > lines + 1:  # one more row takes no more room than "… (1 more line)" would
        rows = rows[:lines] + [f"… ({len(rows) - lines} more lines)"]
    return "\n".join(rows)


_RESULT_RE = re.compile(r'<tool_result name="([^"]*)" id="[^"]*" status="([^"]*)">\n?(.*?)\n?</tool_result>', re.DOTALL)


def _args_text(args) -> str:
    return _clip(args if isinstance(args, str) else json.dumps(args, ensure_ascii=False), 3)


UPDATE_LEAD = "  ↳ "  # the model's update on a call, on the line above the call's own (as on screen, UI.model_update)


def _call_lines(name: str, args, update: str = "") -> list[str]:
    """A saved call as `sessions show` prints it: its update (toolcalls.UPDATE_PARAM) on a line of its own above
    it, then the call with its arguments, the update left out of them as the live view leaves it out."""
    if isinstance(args, str):  # a native call keeps its arguments as the JSON text the model sent
        try:
            loaded = json.loads(args)
        except ValueError:
            loaded = None
        if isinstance(loaded, dict):
            args, update = split_update(loaded)
    elif isinstance(args, dict) and not update:
        args, update = split_update(args)
    head = [f"{UPDATE_LEAD}{one_line(update, UPDATE_MAX)}"] if update else []
    return head + [f"  → {name}({_args_text(args)})"]


def _message_lines(msg: dict, names: dict, first_prompt: bool) -> list[str]:
    role, content = msg.get("role"), msg.get("content")
    text = content if isinstance(content, str) else json.dumps(content)
    if role == "user" and text.lstrip().startswith("<tool_result "):
        out = []
        for name, status, body in _RESULT_RE.findall(text):
            out += [f"[tool result: {name}" + (f", {status}" if status and status != "ok" else "") + "]",
                    _clip(body)]
        _rest, notes = split_notes(_RESULT_RE.sub("", text))  # a note after the results, not one inside them
        return (out or ["[tool results]", _clip(text)]) + _note_lines(notes) + [""]
    if role == "user":
        # a note shh-code added (tools.note_block) is shown as its own, not as words the user typed
        own, notes = split_notes(text)
        you = ["[you]", strip_context(own) if first_prompt else own] if own.strip() or not notes else []
        return you + _note_lines(notes) + [""]
    if role == "assistant":
        if text.strip() == INTERRUPTED and not msg.get("tool_calls"):
            return ["[assistant] (interrupted by the user; no reply)", ""]
        calls = []
        if not msg.get("tool_calls") and "<" in text:
            parsed = parse_tool_calls(text)
            if parsed.calls and not parsed.errors:
                text = parsed.text
                calls = [ln for c in parsed.calls for ln in _call_lines(c.name, c.arguments, c.update)]
        out = ["[assistant]", text] if text.strip() else ["[assistant]"]
        for c in msg.get("tool_calls") or []:
            fn = c.get("function") or {}
            calls += _call_lines(str(fn.get("name", "?")), fn.get("arguments", ""))
        return out + calls + [""]
    if role == "tool":
        name = names.get(msg.get("tool_call_id"), "?")
        return [f"[tool result: {name}]", _clip(text), ""]
    return [f"[{role}]", _clip(text), ""]


def _note_lines(notes: list[str]) -> list[str]:
    return [ln for note in notes for ln in ("[shh-code note]", _clip(note))]


def _barred(lines: list[str], utf8: bool = False) -> list[str]:
    """Lines of a batch, each (and each line inside one) behind the bar; a blank one becomes the bare bar."""
    return [(bar(utf8) + row).rstrip() for ln in lines for row in ln.split("\n")]


class _ShownBatch:
    """A batch of two or more calls as `sessions show` draws it, like the live view (batchbox.py): the start line
    above the calls, their results behind the bar, the end line with the counts once every call has its result
    (or when the transcript moves on without them: those calls count as stopped)."""

    def __init__(self, calls: int, ids: set | None, utf8: bool = False) -> None:
        self.box = BatchBox(calls, utf8=utf8)
        self.ids = ids  # native: the call ids still without a result; None: emulated, one user message holds all

    def end(self) -> list[str]:
        counts = self.box.counts
        stopped = bool(counts.get("stopped")) or sum(counts.values()) < self.box.total
        return [self.box.end(stopped=stopped), ""]


def show_lines(s: LoadedSession, utf8: bool = False) -> list[str]:
    """The session as `sessions show` prints it; `utf8`: draw batches with box-drawing characters (batchbox.py)."""
    m = s.meta
    model = str(m.get("model", "?"))
    if m.get("started_model") and m["started_model"] != m.get("model"):
        model += f" (started on {m['started_model']})"
    out = [f"session {s.id}: {s.title or '(untitled)'}",
           f"  created {display_time(m.get('created'))} · {m.get('backend', '?')} / {model} · "
           f"{s.turns} turn{'' if s.turns == 1 else 's'} · encrypted with the "
           f"{'passphrase' if s.mode == 'passphrase' else 'install key file'}",
           "  chat mode" if m.get("mode") == "chat" else f"  project {m.get('cwd', '?')}", ""]
    names: dict = {}  # tool call id -> tool name, from the assistant messages that made the calls
    first_prompt = True
    batch: _ShownBatch | None = None
    for msg in s.transcript or s.messages:
        kind = msg.get("type")
        if batch is not None and not _continues(batch, msg):
            out += batch.end()
            batch = None
        if kind == "model_switch":
            out += [f"--- switched model: {msg.get('from') or '?'} → {msg.get('to') or '?'} "
                    f"({display_time(msg.get('time'))}) ---", ""]
            continue
        if kind == "compaction":
            summary = msg.get("summary_message") or {}
            text = summary.get("content")
            out += [f"--- compacted ({display_time(msg.get('time'))}): {msg.get('replaced', '?')} earlier "
                    f"messages replaced by this summary, {msg.get('kept', '?')} recent ones kept ---",
                    _clip(text if isinstance(text, str) else json.dumps(text), 20), ""]
            continue
        for c in msg.get("tool_calls") or []:
            names[c.get("id")] = (c.get("function") or {}).get("name", "?")
        is_prompt = msg.get("role") == "user" and not str(msg.get("content", "")).lstrip().startswith("<tool_result ")
        lines = _message_lines(msg, names, first_prompt and is_prompt)
        if is_prompt:
            first_prompt = False
        if batch is not None:  # a result of the open batch (see _continues)
            out += _barred(lines[:-1], utf8)
            content = msg.get("content")
            text = content if isinstance(content, str) else ""
            if batch.ids is None:
                for _name, status, body in _RESULT_RE.findall(text):
                    batch.box.add(status, body)
                batch.ids = set()
            else:
                batch.box.add("native", text)
                batch.ids.discard(msg.get("tool_call_id"))
            if not batch.ids:
                out += batch.end()
                batch = None
            continue
        calls = [ln for ln in lines if ln.startswith("  → ")]
        if msg.get("role") == "assistant" and len(calls) >= 2:
            first = lines.index(calls[0])
            if first >= 3 and lines[first - 1].startswith(UPDATE_LEAD):  # the first call's update opens the box
                first -= 1
            out += lines[:first] + [start_line(len(calls), utf8=utf8)] + _barred(lines[first:-1], utf8)
            native = [c.get("id") for c in msg.get("tool_calls") or []]
            batch = _ShownBatch(len(calls), set(native) if native else None, utf8)
            continue
        out += lines
    if batch is not None:
        out += batch.end()
    if s.subagent_summaries:
        out.append("Sub-agent reports:")
        for r in s.subagent_summaries:
            out.append(f"  [{r.get('label', '?')}] {r.get('status', '?')}: {r.get('description', '')}")
            out.append(_clip(str(r.get("report", "")), 6))
        out.append("")
    kept = getattr(s, "kept", None) or []
    if kept:
        out.append("Sub-agents stopped mid-task and kept for resuming (the next interactive run offers them):")
        for k in kept:
            msgs = k.get("messages") or []
            last = next((str(m.get("content") or "").strip() for m in reversed(msgs)
                         if m.get("role") == "assistant" and str(m.get("content") or "").strip()), "")
            tools = k.get("tools_used") or []
            out.append(f"  [{k.get('label', '?')}] {k.get('description') or ''} ({len(msgs)} messages, "
                       f"{len(tools)} tool calls; stopped: {k.get('reason', '?')})")
            if k.get("files_changed"):
                out.append(_clip("  files changed: " + ", ".join(map(str, k["files_changed"])), 2))
            if last:
                out.append(_clip(last, 6))
        out.append("")
    out.append("Verification audit:" if s.audits else "Verification audit: (no records)")
    out += ["  " + format_audit(a) for a in s.audits]
    return out


def _continues(batch: _ShownBatch, msg: dict) -> bool:
    """Whether `msg` is a result of the open batch: a native tool message for one of its calls, or (emulated)
    the user message with the tool results."""
    if batch.ids is None:
        return msg.get("role") == "user" and str(msg.get("content", "")).lstrip().startswith("<tool_result ")
    return msg.get("role") == "tool" and msg.get("tool_call_id") in batch.ids


# ---------------------------------------------------------------- the subcommand

def build_parser() -> argparse.ArgumentParser:
    chat = argparse.ArgumentParser(add_help=False)
    chat.add_argument("--chat", action="store_true", default=argparse.SUPPRESS,
                      help="the chat-mode sessions (shh-code chat) instead of this project's")
    p = argparse.ArgumentParser(prog="shh-code sessions", parents=[chat],
                                description="List, show or delete the saved sessions of this project (or, with "
                                            "--chat, the chat-mode ones), or set a passphrase for new ones.")
    p.add_argument("--set-passphrase", action="store_true",
                   help="protect new sessions with a passphrase (asked twice, never echoed); it cannot be changed "
                        "later")
    sub = p.add_subparsers(dest="action", metavar="{list,show,delete}")
    sub.add_parser("list", parents=[chat], help="the sessions of this project (or --chat), last used first")
    show = sub.add_parser("show", parents=[chat], help="print a session's messages and its verification audit")
    show.add_argument("id", help="session id or a unique prefix")
    delete = sub.add_parser("delete", parents=[chat], help="delete a session file of this project (or --chat)")
    delete.add_argument("id", help="session id or a unique prefix")
    delete.add_argument("--any-project", action="store_true",
                        help="also look for the id among the sessions of other projects")
    delete.add_argument("-y", "--yes", action="store_true", help="do not ask for confirmation")
    return p


def sessions_main(argv: list[str], ui, *, interactive: bool, project: str,
                  input_fn: Callable[[str], str] | None = None,
                  getpass_fn: Callable[[str], str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if getattr(args, "chat", False):
        project = CHAT_PROJECT
    input_fn = input_fn or prompt_input
    getpass_fn = getpass_fn or ask_passphrase
    if args.set_passphrase:
        if args.action:
            ui.error("error: --set-passphrase is used on its own")
            return EXIT_USAGE
        return _set_passphrase(ui, interactive, getpass_fn)
    action = args.action or "list"
    try:
        store = SessionStore()
        warn_env_ignored(store, ui)
        if action == "list":
            for line in list_lines(store, project):
                ui.line(line)
            return EXIT_OK
        if store.passphrase_enabled() and not store.unlocked() and interactive:
            try:
                store.load(args.id, project, any_project=True)
            except PassphraseRequired:
                store.set_passphrase(read_passphrase(getpass_fn, "Session passphrase: "))
            except SessionError:
                pass
        if action == "show":
            loaded = store.load(args.id, project, any_project=True)
            if loaded.warning:
                ui.warn(f"warning: {loaded.warning}")
            for line in show_lines(loaded, utf8=ui.utf8 is True):
                ui.line(line)
            return EXIT_OK
        path = store.resolve(args.id, project, any_project=args.any_project)
        if not args.yes:
            if not interactive:
                ui.error("error: deleting without a terminal needs -y")
                return EXIT_USAGE
            try:
                answer = input_fn(f"Delete session {path.stem}? This cannot be undone. [y/N] ").strip().lower()
            except EOFError:
                answer = ""
            if answer not in ("y", "yes"):
                ui.info("Nothing deleted.")
                return EXIT_OK
        try:
            store.delete(path.stem, project, any_project=args.any_project)
        except SessionBusy as e:
            ui.error(f"error: cannot delete it: {e}. Nothing was deleted.")
            return EXIT_USAGE
        ui.info(f"Deleted session {path.stem}.")
        return EXIT_OK
    except (SessionNotFound, AmbiguousSession) as e:
        ui.error(f"error: {e}")
        return EXIT_USAGE
    except SessionError as e:
        ui.error(f"error: {describe_load_error(e).replace('cannot resume', 'cannot read')}")
        return EXIT_USAGE
    except BrokenPipeError:  # the reader went away (`... | head -1`): cli.main ends quietly
        raise
    except OSError as e:
        ui.error(f"error: {e.strerror or e}")
        return EXIT_USAGE


def _set_passphrase(ui, interactive: bool, getpass_fn: Callable[[str], str]) -> int:
    store = _bare_store()
    if store.passphrase_enabled():
        ui.error("error: a session passphrase is already set; changing it is not supported")
        return EXIT_USAGE
    if not interactive:
        ui.error("error: --set-passphrase needs a terminal to ask for the passphrase")
        return EXIT_USAGE
    try:
        first = read_passphrase(getpass_fn, "New session passphrase: ")
        if len(first) < MIN_PASSPHRASE:
            ui.error(f"error: the passphrase must be at least {MIN_PASSPHRASE} characters long")
            return EXIT_USAGE
        again = read_passphrase(getpass_fn, "Repeat the passphrase: ")
    except PassphraseRequired as e:
        ui.error(f"error: {e}; nothing was changed")
        return EXIT_USAGE
    if again != first:
        ui.error("error: the two passphrases differ; nothing was changed")
        return EXIT_USAGE
    try:
        store.set_passphrase(first)
    except SessionError as e:
        ui.error(f"error: {e}")
        return EXIT_USAGE
    ui.info("Passphrase set. New sessions are encrypted under it; shh-code asks for it at startup (or reads "
            f"{PASSPHRASE_ENV}). Sessions saved before stay readable with the install key file.")
    return EXIT_OK


def _bare_store() -> SessionStore:
    """A store that ignores the passphrase environment variable (setting one must come from the prompt)."""
    return SessionStore(use_env=False)


def stdin_is_terminal() -> bool:
    try:
        return sys.stdin.isatty()
    except (AttributeError, ValueError):
        return False

"""The user's side of saved memories: '#' quick notes and /memory in the REPL, and `shh-code memory ...`.

Nothing here asks the model anything. Text is shown through the UI, which makes control characters visible.
/memory edit reads the new text at the prompt; no plaintext ever goes to a temporary file.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Callable

from .lineinput import prompt_input
from .memory import (
    MAX_TITLE,
    CommittedInterrupt,
    Memory,
    MemoryNotFound,
    MemoryRefused,
    MemoryStore,
    entry_row,
    newest_first,
    show_entry,
)
from .sessions import SessionError
from .ui import sanitize

EXIT_OK, EXIT_USAGE = 0, 2
END_OF_BODY = "."
USAGE = ("usage: /memory | /memory show ID | /memory add [--user] TEXT | /memory delete ID | /memory edit ID; "
         "a line starting with # saves the rest as a memory")


def _off(ui, why: str | None) -> None:
    ui.warn(f"Memory is off in this run: {why or 'it was not opened'}.")


def split_note(text: str) -> tuple[str, str]:
    """(title, body) for a typed note: the note itself as the title when it fits, else a shortened title and
    the whole note as the body."""
    note = " ".join(text.split())
    if len(note) <= MAX_TITLE:
        return note, ""
    return note[:MAX_TITLE - 1].rstrip() + "…", text.strip()


def list_lines(store: MemoryStore) -> list[str]:
    entries = store.all()
    if not entries:
        return ["No saved user memories." if store.user_only else "No saved memories (user or this project)."]
    return [f"Saved memories ({len(entries)}; user first, newest first):"] + ["  " + entry_row(e) for e in entries]


def _save(memory: Memory, ui, scope: str, text: str) -> None:
    title, body = split_note(text)
    try:
        e = memory.add(scope, title, body, "user")
    except CommittedInterrupt as c:  # Ctrl-C while it was written: it is saved, so say so, then stop here
        ui.success(f"Saved memory {c.result.id} ({c.result.scope}): {c.result.title}")
        return
    except MemoryRefused as err:
        ui.warn(f"{err} Nothing was saved.")
        return
    except (SessionError, OSError) as err:
        ui.error(f"Could not save the memory: {err}")
        return
    ui.success(f"Saved memory {e.id} ({e.scope}): {e.title}")


def _ask(input_fn, question: str) -> str | None:
    try:
        return input_fn(question)
    except EOFError:
        return None


def quick_add(text: str, memory: Memory | None, ui, interactive: bool, input_fn: Callable[[str], str], *,
              off: str | None = None) -> None:
    """A REPL line starting with '#': save the rest as a user-sourced memory, after asking for the scope on a
    terminal (project unless the answer is u). `off` says why memory is off when `memory` is None."""
    note = text[1:].strip()
    if memory is None:
        _off(ui, off)
        return
    if not memory.writable:
        ui.warn(f"Not saved: {memory.read_only_reason}.")
        return
    if not note:
        ui.warn("Type the note after the #, e.g. # tests run with pytest -q")
        return
    scope = "project"
    if memory.user_only:  # chat mode: user memories only, so there is nothing to ask
        scope = "user"
    elif interactive:
        try:
            answer = _ask(input_fn, "Save to [p]roject or [u]ser memory? [P/u] ")
        except KeyboardInterrupt:
            ui.line()
            ui.info("Not saved.")
            return
        answer = (answer or "").strip().lower()
        if answer in ("u", "user"):
            scope = "user"
        elif answer not in ("", "p", "project"):
            ui.info("Not saved.")
            return
    _save(memory, ui, scope, note)


def _read_body(input_fn) -> str | None:
    """Lines up to one holding only '.'; None when the first line is that '.' (keep the body) or input ends."""
    lines: list[str] = []
    while True:
        line = _ask(input_fn, "")
        if line is None:
            return None
        if line.strip() == END_OF_BODY:
            return "\n".join(lines) if lines else None
        lines.append(line)


def memory_command(rest: str, memory: Memory | None, ui, interactive: bool, input_fn: Callable[[str], str], *,
                   off: str | None = None) -> None:
    """/memory [show ID | add [--user] TEXT | delete ID | edit ID]. Ctrl-C at one of its questions cancels the
    command; one that comes while a change is written lets the change finish and reports it."""
    if memory is None:
        _off(ui, off)
        return
    words = rest.split(None, 1)
    sub = words[0] if words else ""
    arg = words[1].strip() if len(words) > 1 else ""
    try:
        if sub in ("", "list"):
            for line in list_lines(memory.store):
                ui.line(line)
            if not memory.writable:
                ui.info(f"({memory.read_only_reason})")
            return
        if sub == "show" and arg:
            ui.line(show_entry(memory.store.get(arg)))
            return
        if sub not in ("add", "delete", "edit") or not arg:
            ui.warn(USAGE)
            return
        if not memory.writable:
            ui.warn(f"Not changed: {memory.read_only_reason}.")
            return
        if sub == "add":
            first, _, after = arg.partition(" ")
            user = first == "--user"
            text = after.strip() if user else arg
            if not text:
                ui.warn(USAGE)
                return
            _save(memory, ui, "user" if user else "project", text)
            return
        e = memory.store.get(arg)
        if sub == "delete":
            if interactive:
                answer = (_ask(input_fn, f"Delete memory {e.id} ({e.scope}): {sanitize(e.title)}? [y/N] ")
                          or "").strip().lower()
                if answer not in ("y", "yes"):
                    ui.info("Nothing deleted.")
                    return
            memory.delete(e.id, "user")
            ui.success(f"Deleted memory {e.id} ({e.scope}).")
            return
        # edit: the new text is typed at the prompt
        ui.line(show_entry(e))
        title = (_ask(input_fn, "New title (Enter keeps it): ") or "").strip() or None
        ui.info(f"New body: type it and end with a line holding only {END_OF_BODY!r}; a lone {END_OF_BODY!r} "
                "keeps the current body.")
        body = _read_body(input_fn)
        if title is None and body is None:
            ui.info("Nothing changed.")
            return
        old, new = memory.update(e.id, title, body, "user")
        ui.success(f"Updated memory {new.id} ({new.scope}): {new.title}")
    except CommittedInterrupt as c:
        r = c.result[1] if isinstance(c.result, tuple) else c.result
        ui.success(f"Done: memory {r.id} ({r.scope}) was changed before the interrupt.")
    except KeyboardInterrupt:
        ui.line()
        ui.info("Cancelled; nothing changed.")
    except MemoryNotFound as e:
        ui.warn(f"{e}; /memory lists them")
    except MemoryRefused as e:
        ui.warn(f"{e} Nothing was changed.")
    except (SessionError, OSError) as e:
        ui.error(f"Memory error: {e}")


# ---------------------------------------------------------------- shh-code memory ...

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="shh-code memory",
                                description="List, show, delete or export the saved memories (the user's and this "
                                            "project's).")
    sub = p.add_subparsers(dest="action", metavar="{list,show,delete,export}")
    sub.add_parser("list", help="every memory: id, scope, who saved it, when, title")
    show = sub.add_parser("show", help="one memory in full")
    show.add_argument("id")
    delete = sub.add_parser("delete", help="delete one memory")
    delete.add_argument("id")
    delete.add_argument("-y", "--yes", action="store_true", help="do not ask for confirmation")
    sub.add_parser("export", help="print every memory, decrypted, as JSON on stdout (there is no file option)")
    return p


def memory_main(argv: list[str], ui, *, interactive: bool, project: str,
                input_fn: Callable[[str], str] | None = None,
                getpass_fn: Callable[[str], str] | None = None) -> int:
    from .session_cli import describe_load_error, open_store

    args = build_parser().parse_args(argv)
    input_fn = input_fn or prompt_input
    action = args.action or "list"
    try:
        store = MemoryStore(open_store(interactive, getpass_fn=getpass_fn), project)
        if action == "list":
            for line in list_lines(store):
                ui.line(line)
            return EXIT_OK
        if action == "export":
            out = {scope: [e.public() for e in newest_first(store.load(scope))] for scope in ("user", "project")}
            ui.line(json.dumps(out, indent=2, ensure_ascii=True))
            return EXIT_OK
        e = store.get(args.id)
        if action == "show":
            ui.line(show_entry(e))
            return EXIT_OK
        if not args.yes:
            if not interactive:
                ui.error("error: deleting without a terminal needs -y")
                return EXIT_USAGE
            try:
                answer = input_fn(f"Delete memory {e.id} ({e.scope}): {sanitize(e.title)}? [y/N] ").strip().lower()
            except EOFError:
                answer = ""
            if answer not in ("y", "yes"):
                ui.info("Nothing deleted.")
                return EXIT_OK
        store.delete(e.id)
        ui.info(f"Deleted memory {e.id} ({e.scope}).")
        return EXIT_OK
    except MemoryNotFound as e:
        ui.error(f"error: {e}")
        return EXIT_USAGE
    except SessionError as e:
        ui.error(f"error: {describe_load_error(e, 'the memory').replace('cannot resume', 'cannot read')}")
        return EXIT_USAGE
    except BrokenPipeError:  # the reader went away (`... | head -1`): cli.main ends quietly
        raise
    except OSError as e:
        ui.error(f"error: {e.strerror or e}")
        return EXIT_USAGE

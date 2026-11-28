"""The main REPL prompt on prompt_toolkit: "/" command suggestions as you type, multi-line editing, pastes.

The suggestion menu opens in rows above the prompt line (MenuAbove), and no rows are kept free under it.

Used only for the main prompt of an interactive REPL whose stdin and stdout are terminals (and TERM is not
"dumb"), and only when prompt_toolkit imports; otherwise the REPL keeps lineinput.read_message on readline.
Every other question (permissions, pickers, y/n) still goes through lineinput.prompt_input or its own reader.

Keys at the prompt:
- Enter sends the message. With the suggestion menu open and an item chosen (arrow keys or Tab), Enter puts
  that item on the line instead; a command typed out in full is sent by Enter as usual.
- Enter with a backslash just before the cursor drops that backslash and breaks the line there, wherever the
  cursor is: at the end (a line that ends in a backslash continues), mid-line (the rest of the line moves to
  the new one) or on an earlier line of a multi-line message. Of two backslashes only the one before the
  cursor goes. Alt-Enter (the terminal sends Esc and Enter together) inserts a newline anywhere. Ctrl-J is
  Enter, as in readline: an Enter typed just as a turn ends reaches the prompt as a newline character (the
  terminal's ICRNL is still on), and must still send. Continuation lines start with "… ".
- a paste is one message: the terminal's bracketed paste puts it in the buffer, newlines included. A terminal
  without bracketed paste delivers the lines as typed keys in one burst, so an Enter with more keys already
  queued behind it inserts a newline rather than sending.
- Ctrl-C discards what is being written (KeyboardInterrupt, as with readline); Ctrl-D on an empty prompt ends
  the REPL (EOFError) and on a multi-line message with the cursor at its end sends it; Ctrl-Z suspends.
- a lone Esc closes the suggestion menu and otherwise does nothing (it is only an interrupt key while a turn
  runs, escwatch.py), except that it stops a reply being spoken (below).
- while voice speaks a reply and the line is empty, Space, Left, Right, + and - and Esc are playback keys
  (speechkeys.py); a dim row under the input shows the speech status and goes away when speech ends. Once
  anything is on the line, they edit as usual.
- escape sequences, and Esc used as Meta (Alt-Enter, Alt-b ...), are told apart from a lone Esc after
  ESC_TIMEOUT, as escwatch does, so Esc never holds up or swallows the key typed after it.

History is prompt_toolkit's InMemoryHistory: Up/Down recall this run's messages, nothing is read from or
written to disk, and lineinput.clear_history() empties it on /clear and when the REPL ends.

Text typed while a turn ran (escwatch.py) is handed over through lineinput.take_prefill() and becomes the
editable default text of the next prompt; when it starts with "/", the prompt opens with the menu, as if it
had been typed there.

By default the submitted text stays on screen as typed (prompt, continuation lines and all), as readline
leaves it. The `erase_when_done` argument of PromptReader removes it instead, for a caller that redraws the
message itself: the REPL does (cli._make_reader), showing a message as ui.user_message's block and a command
as a short dim echo.

prompt_toolkit itself makes no network connections: its only socket code is in prompt_toolkit.contrib.telnet
and .contrib.ssh (servers for remote prompts), which nothing here imports.
"""
from __future__ import annotations

import os
import shutil
import sys
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from . import lineinput
from .commands import COMMANDS

ESC_TIMEOUT = 0.05  # same as escwatch.ESC_TIMEOUT: a lone Esc is an Esc after this long

# argument values the commands' handlers accept (cli.py, memory_cli.py, voice_cli.py, web/webtools.py)
SESSION_ONLY = "--session-only"


def usable(stdin=None, stdout=None) -> bool:
    """Whether the main prompt can run on prompt_toolkit: both ends are terminals, TERM is not dumb, and the
    package imports."""
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    try:
        if not (stdin.isatty() and stdout.isatty()):
            return False
    except (AttributeError, ValueError, OSError):
        return False
    if os.environ.get("TERM", "") == "dumb":
        return False
    try:
        import prompt_toolkit  # noqa: F401
    except ImportError:
        return False
    return True


# ---------------------------------------------------------------------------------- what can be completed

ArgSource = Callable[[], Iterable[str]]


class SlashCommands:
    """Completion candidates for a message that starts with "/": command names with their descriptions, and
    the arguments of the commands that take a fixed set (or a cheap, local list) of values. Pure: both the
    prompt_toolkit completer and the readline fallback ask this."""

    def __init__(self, commands: Sequence[tuple[str, str]] = COMMANDS, *, models: ArgSource | None = None,
                 sessions: Callable[[], Iterable[Any]] | None = None, columns: Callable[[], int] | None = None,
                 utf8: bool = True) -> None:
        self.commands = list(commands)
        self.models = models or (lambda: ())
        # /resume: session ids, or session_cli.MenuSession entries that carry a name to show beside the id
        self.sessions = sessions or (lambda: ())
        self.columns = columns or (lambda: shutil.get_terminal_size().columns)
        self.utf8 = utf8
        self._shown: dict[str, str] = {}  # value -> what the menu shows for it, where that is not the value

    def _args(self, command: str, done: list[str]) -> list[tuple[str, str]]:
        """(value, description) for the next word of `command`, given the words already typed after it."""
        from .backends.sampling import EFFORTS
        from .web.webtools import FETCH_CHOICES, LOCAL_SEARCH_CHOICES, SEARCH_CHOICES

        n = len(done)
        if command == "/model":
            if n == 0:
                return [(m, "model") for m in _safe(self.models)] + [(SESSION_ONLY, "do not save as default")]
            if n == 1 and done[0] != SESSION_ONLY:
                return [(SESSION_ONLY, "do not save as default")]
        elif command == "/effort":
            if n == 0:
                return [(e, "effort") for e in EFFORTS] + [("default", "the model's default"),
                                                           (SESSION_ONLY, "do not save as default")]
            if n == 1 and done[0] != SESSION_ONLY:
                return [(SESSION_ONLY, "do not save as default")]
        elif command == "/mode" and n == 0:
            return [("chat", "general assistant, no files or shell"), ("code", "coding agent")]
        elif command == "/voice" and n == 0:
            return [("on", "push-to-talk voice on"), ("off", "voice off"),
                    ("mute", "print replies without speaking them"), ("unmute", "speak replies again")]
        elif command == "/web":
            if n == 0:
                return [("search", "where web searches go"), ("fetch", "where page fetches go"),
                        ("searxng", "the SearXNG instance local search uses"),
                        ("scrub", "how personal details are taken out of search queries")]
            if n == 1 and done[0] == "scrub":
                return [("rules", "local rules only"), ("model", "rules, then an attested model rewrite")]
            if n == 1 and done[0] == "searxng":
                return [("auto", "a random public instance"), ("next", "pick another public instance"),
                        ("retry", "test the last instance again (after allowing it)"),
                        ("keep", "save this instance in settings"), ("forget", "remove the saved instance")]
            if n == 1:
                choices = {"search": SEARCH_CHOICES, "fetch": FETCH_CHOICES}.get(done[0], ())
                return [(c, f"web {done[0]}") for c in choices]
            if n == 2 and done[:2] == ["search", "local"]:
                return [(c, "local search provider") for c in LOCAL_SEARCH_CHOICES]
        elif command == "/memory":
            if n == 0:
                return [("list", "list saved memories"), ("show", "show one memory: show ID"),
                        ("add", "save a memory: add [--user] TEXT"), ("edit", "edit one memory: edit ID"),
                        ("delete", "delete one memory: delete ID")]
            if n == 1 and done[0] == "add":
                return [("--user", "save it for every project")]
        elif command == "/resume" and n == 0:
            return self._session_args()
        elif command == "/auto" and n == 0:
            return [("on", "approve edits, memory writes and sandboxed Bash"), ("off", "ask as usual")]
        elif command == "/attest" and n == 0:
            return [("status", "show each attestation of this run")]
        return []

    def _session_args(self) -> list[tuple[str, str]]:
        """/resume's arguments: each session id, with the session's name, age and turns beside it when the
        source gives them (clipped to the terminal width: id column, padding and scroll bar taken off)."""
        from .session_cli import MenuSession, menu_id, menu_label

        try:
            entries = list(self.sessions())
        except Exception:  # noqa: BLE001 - a completion list must never break the prompt
            return []
        out: list[tuple[str, str]] = []
        for e in entries:
            if isinstance(e, MenuSession):
                shown = menu_id(e, self.utf8)
                self._shown[e.id] = shown
                out.append((e.id, menu_label(e, max(10, self.columns() - _cells(shown) - 7), utf8=self.utf8)))
            else:
                out.append((str(e), "saved session"))
        return out

    def display(self, value: str) -> str:
        """What the menu shows for a candidate (a session's short id); the value itself goes on the line."""
        return self._shown.get(value, value)

    def candidates(self, text: str) -> tuple[int, list[tuple[str, str]]]:
        """For the text before the cursor: (length of the word being completed, [(replacement, meta)]).
        Nothing unless the message is a single line starting with "/"."""
        if not text.startswith("/") or "\n" in text:
            return 0, []
        if " " not in text:
            return len(text), [(name, desc) for name, desc in self.commands if name.startswith(text)]
        command, _, rest = text.partition(" ")
        words = rest.split(" ")
        word, done = words[-1], [w for w in words[:-1] if w]
        if command not in {name for name, _ in self.commands}:
            return 0, []
        return len(word), [(v, d) for v, d in self._args(command, done) if v.startswith(word) and v != word]

    def replacement(self, value: str, command_word: bool) -> str:
        """What a candidate puts on the line: a command that takes arguments gets its space, so the argument
        menu follows at once."""
        return value + " " if command_word and self.takes_args(value) else value

    def takes_args(self, command: str) -> bool:
        # the fixed set first: asking /resume's source would read sessions while only "/" is typed
        return command in ("/rename", "/compact", "/resume") or bool(self._args(command, []))


def _cells(text: str) -> int:
    from rich.cells import cell_len

    return cell_len(text)


def _safe(source: ArgSource) -> list[str]:
    try:
        return [str(x) for x in source()]
    except Exception:  # noqa: BLE001 - a completion list must never break the prompt
        return []


def make_completer(slash: SlashCommands):
    from prompt_toolkit.completion import Completer, Completion

    class _SlashCompleter(Completer):
        def get_completions(self, document, complete_event):
            size, found = slash.candidates(document.text_before_cursor)
            command_word = " " not in document.text_before_cursor
            for value, meta in found:
                yield Completion(slash.replacement(value, command_word), start_position=-size,
                                 display=slash.display(value), display_meta=meta)

    return _SlashCompleter()


# ---------------------------------------------------------------------------------- the menu, above the prompt

MENU_ROWS = 8  # the most rows the suggestion menu takes; it scrolls (with a scroll bar) past that


class MenuAbove:
    """Puts the suggestion menu in rows of its own above the prompt line, in place of prompt_toolkit's menu,
    which floats below the cursor in rows reserved under the prompt (reserve_space_for_menu) whether a menu
    is open or not.

    prompt_toolkit draws a prompt that is not full screen from the row the cursor was on downwards, and it
    cannot draw over the rows above that (they hold the conversation). So the menu is a row band at the top
    of the prompt's own layout, before the input: opening it moves the input line down by the menu's height
    or, with the prompt at the bottom of the terminal, scrolls the conversation up by that much (as printing
    those lines would). Either way there are always rows above, so the menu never has to fall back to
    opening below.

    The band only grows while one message is written: when the menu shrinks as typing narrows it, or closes,
    the rows it gave up stay blank above it instead of the input line jumping up and down with every key.
    When the line no longer starts with "/" (no menu can come back) the band goes away if the prompt never
    went past the rows that were free under it; if opening the menu scrolled the conversation, the band
    stays, since prompt_toolkit never shrinks a prompt's region while it runs and the input line would
    move up with blank rows under it. Sending the message removes the band (the message is drawn right
    after the conversation), and each new prompt starts without one. The band is never higher than the
    terminal has rows for beside the input line."""

    def __init__(self, session) -> None:
        from prompt_toolkit.filters import Condition
        from prompt_toolkit.layout import ConditionalContainer, Dimension, HSplit, VSplit, Window
        from prompt_toolkit.layout.menus import CompletionsMenu

        self.session = session
        self.rows = 0  # the band's height now: the most rows the menu has wanted for this message
        self.prompt_width = 0  # cells taken by the prompt on the input line, so the menu lines up with it
        self.widget = CompletionsMenu(max_height=MENU_ROWS, scroll_offset=1)
        self.container = ConditionalContainer(
            HSplit([
                Window(height=lambda: Dimension.exact(self.rows - self.shown())),  # rows given up: blank
                VSplit([Window(width=lambda: Dimension.exact(self.indent())), self.widget, Window()],
                       height=lambda: Dimension.exact(self.shown())),
            ], height=lambda: Dimension.exact(self.update())),
            filter=Condition(lambda: self.update() > 0))
        self._install()

    def _install(self) -> None:
        """Drop prompt_toolkit's own menus (floats over the input) and put the band first in the layout."""
        from prompt_toolkit.layout import FloatContainer, HSplit
        from prompt_toolkit.layout.menus import CompletionsMenu, MultiColumnCompletionsMenu

        root = self.session.layout.container
        if not isinstance(root, HSplit):  # not the layout this was written against: keep its floating menu,
            self.session.reserve_space_for_menu = MENU_ROWS  # with the rows under the prompt it opens in
            return
        for c in self.session.layout.walk():
            if isinstance(c, FloatContainer):
                c.floats[:] = [f for f in c.floats
                               if not isinstance(f.content, (CompletionsMenu, MultiColumnCompletionsMenu))]
        root.children.insert(0, self.container)

    def start(self, prompt: str) -> None:
        """A new prompt: no band yet, and the width of the prompt's last line (SGR codes and all)."""
        from prompt_toolkit.formatted_text import ANSI, fragment_list_width, to_formatted_text
        from prompt_toolkit.formatted_text.utils import split_lines

        self.rows = 0
        lines = list(split_lines(to_formatted_text(ANSI(prompt))))
        self.prompt_width = fragment_list_width(lines[-1]) if lines else 0

    def _limit(self) -> int:
        """Rows the terminal leaves for the menu beside the input line (wrapped as it is)."""
        from prompt_toolkit.application.current import get_app
        from prompt_toolkit.utils import get_cwidth

        size = get_app().output.get_size()
        text = self.session.default_buffer.text
        input_rows = 1 + (self.prompt_width + get_cwidth(text)) // max(1, size.columns)
        return max(0, min(MENU_ROWS, size.rows - input_rows))

    def shown(self) -> int:
        """Rows the menu itself takes now: one per suggestion, within the band."""
        from prompt_toolkit.application.current import get_app

        state = self.session.default_buffer.complete_state
        if get_app().is_done or state is None or not state.completions:
            return 0
        return min(len(state.completions), self.rows)

    def update(self) -> int:
        """The band's height for this render (the input line goes that far down); the same however often
        a render asks."""
        from prompt_toolkit.application.current import get_app

        app = get_app()
        buffer = self.session.default_buffer
        text = buffer.text
        if app.is_done:
            self.rows = 0
        elif text.startswith("/") and "\n" not in text:
            state = buffer.complete_state
            wanted = len(state.completions) if state is not None else 0
            self.rows = min(max(self.rows, wanted), self._limit())
        elif self._fitted_below(app):
            self.rows = 0  # no menu can come back, and the rows freed under the input were free anyway
        else:
            self.rows = min(self.rows, self._limit())
        return self.rows

    @staticmethod
    def _fitted_below(app) -> bool:
        """Whether the prompt has stayed within the rows that were free under the cursor when it started, as
        the terminal's cursor position report told prompt_toolkit (no report: not known, so no)."""
        renderer = app.renderer
        free = getattr(renderer, "_min_available_height", 0)
        last = renderer.last_rendered_screen
        return free > 0 and (last is None or last.height <= free)

    def indent(self) -> int:
        """Columns before the menu: it starts under the word being completed, as far as it fits."""
        from prompt_toolkit.application.current import get_app

        state = self.session.default_buffer.complete_state
        if state is None or not state.completions:
            return 0
        # the items start with a space of padding, so the menu goes one column left of the word to line up
        col = self.prompt_width + state.original_document.cursor_position_col + state.completions[0].start_position - 1
        columns = get_app().output.get_size().columns
        menu = self.widget.content.preferred_width(columns).preferred
        return max(0, min(col, columns - menu))


# ---------------------------------------------------------------------------------- the prompt

class PromptReader:
    """Reads one message from the terminal with prompt_toolkit. Call it like lineinput.read_message:
    reader(prompt, continuation) -> str, raising EOFError (Ctrl-D on an empty prompt) and KeyboardInterrupt
    (Ctrl-C). Prompts may carry SGR colour codes (ui.style), which are kept."""

    def __init__(self, slash: SlashCommands | None = None, *, input=None, output=None,
                 erase_when_done: bool = False) -> None:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.history import InMemoryHistory

        self.slash = slash or SlashCommands()
        self.erases = erase_when_done  # the REPL shows the message again itself (ui.user_message)
        # the prompt shown instead while the line starts with "!" (a shell command, usershell.py); None: no switch
        self.shell_prompt: str | None = None
        self.history = InMemoryHistory()
        self.session: PromptSession[str] = PromptSession(
            history=self.history,
            completer=make_completer(self.slash),
            complete_while_typing=True,
            multiline=True,
            key_bindings=_key_bindings(self.slash),
            enable_history_search=False,
            enable_open_in_editor=False,
            enable_system_prompt=False,
            enable_suspend=True,
            mouse_support=False,
            erase_when_done=erase_when_done,
            reserve_space_for_menu=0,  # no blank rows under the prompt: the menu opens above it (MenuAbove)
            input=input,
            output=output,
        )
        self.menu = MenuAbove(self.session)
        self._speech_row()
        app = self.session.app
        # an escape sequence is complete, or an Esc is a lone Esc, after ESC_TIMEOUT; the Esc-as-Meta prefix
        # waits no longer than that either, so a key typed after Esc is never swallowed as Meta-<key>
        app.ttimeoutlen = ESC_TIMEOUT
        app.timeoutlen = ESC_TIMEOUT
        # a terminal that does not answer cursor position requests only costs the menu some layout; no
        # "WARNING: your terminal doesn't support cursor position requests" line over the conversation
        app.renderer.cpr_not_supported_callback = None
        lineinput.register_history_clearer(self.clear_history)

    def _speech_row(self) -> None:
        """A dim row under the input while a reply is spoken ("🔊 sentence 3/7 · Space pauses"); it goes away
        when speech ends. Redrawn whenever the speech state changes (speechkeys.notify, from any thread)."""
        from prompt_toolkit.filters import Condition
        from prompt_toolkit.formatted_text import ANSI
        from prompt_toolkit.layout import ConditionalContainer, HSplit, Window
        from prompt_toolkit.layout.controls import FormattedTextControl

        from . import speechkeys

        root = self.session.layout.container
        if not isinstance(root, HSplit):
            return
        from .status import _utf8

        utf8 = _utf8(sys.stdout)

        def text():
            line = speechkeys.status_text(utf8)
            from .activity import dim

            return ANSI(f"{dim()}{line}\x1b[0m" if line else "")

        row = ConditionalContainer(Window(FormattedTextControl(text), height=1, dont_extend_height=True),
                                   filter=Condition(lambda: bool(speechkeys.status_text(utf8))))
        root.children.append(row)
        speechkeys.add_listener(self.invalidate)

    def invalidate(self) -> None:
        """Redraw the prompt (from any thread); nothing when no prompt is running."""
        app = self.session.app
        loop = app.loop
        if not app.is_running or loop is None or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(app.invalidate)
        except RuntimeError:  # the loop closed meanwhile
            pass

    def clear_history(self) -> None:
        h = self.history
        for name in ("_loaded_strings", "_storage"):
            store = getattr(h, name, None)
            if isinstance(store, list):
                store.clear()

    def run_above(self, fn) -> None:
        """Run `fn` (which writes to the terminal) above the prompt while it is being edited, from any thread:
        prompt_toolkit erases the prompt, `fn` runs on the prompt's own event loop, and the prompt is drawn
        again under its output. Does nothing when no prompt is running (ui.UI.foreign_writes then writes the
        queued text once the prompt has returned)."""
        app = self.session.app
        loop = app.loop
        if not app.is_running or loop is None or loop.is_closed():
            return

        def in_loop() -> None:
            from prompt_toolkit.application import run_in_terminal
            from prompt_toolkit.application.current import set_app

            if app.is_running:
                with set_app(app):
                    run_in_terminal(fn)

        loop.call_soon_threadsafe(in_loop)

    def __call__(self, prompt: str = "", continuation: str = lineinput.CONTINUATION) -> str:
        from prompt_toolkit.formatted_text import ANSI

        cont = ANSI(continuation)

        def continuation_fn(width: int, line_number: int, wrap_count: int):
            return cont if wrap_count == 0 else ""

        default = lineinput.take_prefill()
        buffer = self.session.default_buffer
        self.menu.start(prompt)

        def open_menu() -> None:
            # default text is set without the insert event that complete_while_typing listens to, so a "/"
            # typed during the turn would otherwise come back without its menu
            buffer.start_completion(select_first=False)

        shell = ANSI(self.shell_prompt) if self.shell_prompt is not None else None
        plain = ANSI(prompt)

        def message():
            return shell if shell is not None and buffer.text.startswith("!") else plain

        text = self.session.prompt(message, prompt_continuation=continuation_fn, default=default,
                                   pre_run=open_menu if default.startswith("/") else None)
        return text.replace("\r\n", "\n").replace("\r", "\n")


def _key_bindings(slash: SlashCommands):
    from prompt_toolkit.filters import Condition, has_completions
    from prompt_toolkit.key_binding import KeyBindings

    kb = KeyBindings()

    def chosen(buffer):
        state = buffer.complete_state
        return state.current_completion if state is not None else None

    @kb.add("enter")
    def _enter(event):
        b = event.current_buffer
        completion = chosen(b)
        if completion is not None:
            # an item chosen in the menu goes on the line (and the menu closes); if that changes nothing, as
            # for a command without arguments already shown in full, this Enter sends it
            before = b.text
            b.apply_completion(completion)
            if b.text != before or b.text.endswith(" "):
                return
        b.cancel_completion()
        if event.app.key_processor.input_queue:
            b.newline(copy_margin=False)  # more keys already queued: a paste without bracketed paste
            return
        doc = b.document
        if doc.char_before_cursor == "\\":
            # a backslash just before the cursor, anywhere in the text: it goes, and the line breaks there (the
            # text after the cursor moves to the new line); of two backslashes only the last goes, as at the end
            b.delete_before_cursor(1)
            b.newline(copy_margin=False)
            return
        b.validate_and_handle()

    @kb.add("escape", "enter")
    def _newline(event):
        event.current_buffer.cancel_completion()
        event.current_buffer.newline(copy_margin=False)

    @kb.add("tab", filter=has_completions)
    def _tab(event):
        b = event.current_buffer
        completion = chosen(b) or (b.complete_state.completions[0] if b.complete_state.completions else None)
        if completion is not None:
            b.apply_completion(completion)

    @kb.add("tab", filter=~has_completions)
    def _tab_start(event):
        # Tab before the menu has come up (typed fast, or the menu was closed): the first candidate, worked out
        # here and now, since a completion started while the background one runs would lose select_first
        b = event.current_buffer
        before = b.document.text_before_cursor
        size, found = slash.candidates(before)
        if found:
            b.delete_before_cursor(size)
            b.insert_text(slash.replacement(found[0][0], " " not in before))

    @kb.add("c-d", filter=Condition(lambda: _multi_line_at_end()))
    def _send(event):
        event.current_buffer.validate_and_handle()

    @kb.add("escape", eager=False)
    def _esc(event):
        b = event.current_buffer
        if b.complete_state is not None:
            b.cancel_completion()  # Esc closes the menu; otherwise it does nothing at the prompt

    _speech_bindings(kb)
    return kb


def _speech_bindings(kb) -> None:
    """While a reply is spoken and the line is empty: Space, the arrows, + and -, and Esc control the speech
    (speechkeys.py). With anything on the line these bindings are off and the keys edit as usual. Added after
    the others, so on an empty line they win over them (prompt_toolkit uses the last matching binding)."""
    from prompt_toolkit.application.current import get_app
    from prompt_toolkit.filters import Condition

    from . import speechkeys

    def empty_and_speaking() -> bool:
        return get_app().current_buffer.text == "" and speechkeys.active()

    when = Condition(empty_and_speaking)
    for keys, name in (((" ",), speechkeys.PAUSE), (("right",), speechkeys.NEXT), (("left",), speechkeys.REPEAT),
                       (("+",), speechkeys.FASTER), (("-",), speechkeys.SLOWER),
                       (("escape",), speechkeys.STOP)):
        def handler(event, name=name):
            speechkeys.press(name)

        kb.add(*keys, filter=when, eager=False)(handler)


def _multi_line_at_end() -> bool:
    from prompt_toolkit.application.current import get_app

    doc = get_app().current_buffer.document
    return "\n" in doc.text and doc.is_cursor_at_the_end


# ---------------------------------------------------------------------------------- readline fallback

def readline_completer(slash: SlashCommands, line_buffer: Callable[[], str]):
    """A readline completer function for the fallback prompt: Tab completes "/" command names and their
    arguments (only when the line starts with "/")."""
    cache: list[str] = []

    def complete(text: str, state: int):
        if state == 0:
            line = line_buffer()
            cache.clear()
            if line.startswith("/") and "\n" not in line:
                _, found = slash.candidates(line)
                command_word = " " not in line
                cache.extend(slash.replacement(v, command_word) for v, _ in found)
                if command_word:
                    cache[:] = [c for c in cache if c.startswith(text)]
        return cache[state] if state < len(cache) else None

    return complete

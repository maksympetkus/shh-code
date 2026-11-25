"""The prompt_toolkit main prompt (ptkinput.py): "/" suggestions, keys, prefill, in-memory history, fallback.

The keys are driven through prompt_toolkit's pipe input with a dummy output; keys that depend on the menu
being open are sent a moment apart, since completions are computed in the background as they are typed."""
import os
import sys
import threading
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("prompt_toolkit")

from prompt_toolkit.history import FileHistory, InMemoryHistory
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from shh_code import cli, lineinput, ptkinput
from shh_code.backends.sampling import EFFORTS
from shh_code.commands import COMMANDS
from shh_code.ptkinput import PromptReader, SlashCommands
from shh_code.web.webtools import FETCH_CHOICES, SEARCH_CHOICES

MODELS = ["deepseek-v4-1-flash", "gemma4-31b"]
SIDS = ["0123456789abcdef", "fedcba9876543210"]


@pytest.fixture(autouse=True)
def _detach():
    yield
    lineinput.detach_external()


def slash():
    return SlashCommands(models=lambda: MODELS, sessions=lambda: SIDS)


def values(text):
    return [v for v, _ in slash().candidates(text)[1]]


# ---------------------------------------------------------------- the completer

def test_slash_lists_every_command_with_its_description():
    size, found = slash().candidates("/")
    assert size == 1 and found == list(COMMANDS)
    assert all(desc for _, desc in found)


def test_typing_filters_the_commands():
    assert values("/mo") == ["/model", "/mode"]
    assert values("/mod") == ["/model", "/mode"]
    assert values("/mode") == ["/model", "/mode"]
    assert values("/he") == ["/help"]
    assert values("/zz") == []


def test_no_completion_outside_a_leading_slash():
    assert values("hello /mo") == []
    assert values("") == []
    assert values("explain /model\n/mo") == []
    assert values("/model x\n/") == []
    assert values("/nosuch ") == []


@pytest.mark.parametrize("text, expected", [
    ("/model ", MODELS + ["--session-only"]),
    ("/model gem", ["gemma4-31b"]),
    ("/model gemma4-31b ", ["--session-only"]),
    ("/effort ", list(EFFORTS) + ["default", "--session-only"]),
    ("/effort h", ["high"]),
    ("/mode ", ["chat", "code"]),
    ("/voice ", ["on", "off", "mute", "unmute"]),
    ("/web ", ["search", "fetch", "searxng", "scrub"]),
    ("/web scrub ", ["rules", "model"]),
    ("/web searxng ", ["auto", "next", "retry", "keep", "forget"]),
    ("/web searxng n", ["next"]),
    ("/web searxng auto ", []),
    ("/web search ", list(SEARCH_CHOICES)),
    ("/web fetch tinfoil", ["tinfoil-then-local"]),
    ("/web search local ", ["auto", "duckduckgo", "brave", "searxng"]),
    ("/web search local d", ["duckduckgo"]),
    ("/web fetch local ", []),
    ("/memory ", ["list", "show", "add", "edit", "delete"]),
    ("/memory add ", ["--user"]),
    ("/resume ", SIDS),
    ("/resume fed", ["fedcba9876543210"]),
    ("/attest ", ["status"]),
    ("/help ", []),
])
def test_argument_completion(text, expected):
    assert values(text) == expected


def test_web_fetch_values_match_the_handler():
    assert values("/web fetch ") == list(FETCH_CHOICES)


def test_a_failing_source_completes_nothing():
    def boom():
        raise OSError("gone")

    assert SlashCommands(models=boom, sessions=boom).candidates("/model ")[1] == [
        ("--session-only", "do not save as default")]
    assert SlashCommands(sessions=boom).candidates("/resume ")[1] == []


def test_prompt_toolkit_completions_carry_descriptions_and_a_space_for_arguments():
    from prompt_toolkit.document import Document

    comp = ptkinput.make_completer(slash())
    got = list(comp.get_completions(Document("/mo"), None))
    assert [c.text for c in got] == ["/model ", "/mode "]
    assert [c.display_meta_text for c in got] == [dict(COMMANDS)["/model"], dict(COMMANDS)["/mode"]]
    assert [c.text for c in comp.get_completions(Document("/he"), None)] == ["/help"]
    assert [c.text for c in comp.get_completions(Document("/model gem"), None)] == ["gemma4-31b"]
    assert all(c.start_position == -3 for c in comp.get_completions(Document("/model gem"), None))


def test_cli_completion_sources_are_local(tmp_path):

    cli._remember_models(["a-model", "b-model"])
    store = SimpleNamespace(session_ids=lambda project: ["s1", "s2"] if project == "p" else [])
    s = cli._slash_commands(SimpleNamespace(model="b-model"), SimpleNamespace(store=store, project="p"))
    assert [v for v, _ in s.candidates("/model ")[1]][:2] == ["b-model", "a-model"]
    assert [v for v, _ in s.candidates("/resume ")[1]] == ["s1", "s2"]
    incognito = cli._slash_commands(SimpleNamespace(model=None), SimpleNamespace(store=None, project="p"))
    assert incognito.candidates("/resume ")[1] == []


def test_session_ids_read_file_names_only(tmp_path, monkeypatch):
    from shh_code import sessions as sessions_mod
    from shh_code.sessions import SessionStore

    store = SessionStore.__new__(SessionStore)
    d = tmp_path / "proj"
    d.mkdir()
    monkeypatch.setattr(SessionStore, "project_dir", lambda self, project=None: d)
    old, new = "a" * 16, "b" * 16
    for i, sid in enumerate((old, new)):
        f = d / f"{sid}{sessions_mod.SUFFIX}"
        f.write_bytes(b"not even a session")  # never opened, so never decrypted
        os.utime(f, (1000 + i, 1000 + i))
    (d / "notes.txt").write_text("x")
    monkeypatch.setattr(SessionStore, "_load_path", lambda *a, **k: pytest.fail("decrypted"))
    assert store.session_ids("p") == [new, old]


# ---------------------------------------------------------------- the prompt, driven by keys

def read(*chunks, prefill=None, reader=None, gap=0.15):
    """Run one prompt; chunks are sent `gap` apart (the first after `gap` too). The result, or the name of
    the exception it raised. `reader`: (PromptReader, its pipe input), for several prompts in a row."""
    with create_pipe_input() as own:
        r, inp = reader or (PromptReader(slash(), input=own, output=DummyOutput()), own)
        if prefill is not None:
            lineinput.use_external_prefill(True)
            assert lineinput.set_prefill(prefill)

        def feed():
            for c in chunks:
                time.sleep(gap)
                inp.send_text(c)

        t = threading.Thread(target=feed, daemon=True)
        t.start()
        try:
            result = r("› ", "… ")
        except (EOFError, KeyboardInterrupt) as e:
            result = type(e).__name__
        t.join()
        return result


def test_enter_sends_one_line():
    assert read("hello there\r") == "hello there"


def test_a_bracketed_paste_of_three_lines_is_one_message():
    assert read("\x1b[200~first\r\nsecond\nthird\x1b[201~", "\r") == "first\nsecond\nthird"


def test_a_paste_without_bracketed_paste_is_one_message():
    assert read("one\rtwo\rthree", "\r") == "one\ntwo\nthree"


def test_trailing_backslash_continues_without_the_backslash():
    assert read("first row\\", "\r", "second row", "\r") == "first row\nsecond row"


LEFT, UP = "\x1b[D", "\x1b[A"


def test_backslash_mid_line_breaks_the_line_at_the_cursor():
    # the cursor goes back to just after the backslash; the text after it moves to the new line
    assert read("abc\\def", LEFT * 3, "\r", "\r") == "abc\ndef"


def test_backslash_on_the_first_line_of_two():
    # Up keeps the column (3), which is just after the backslash on the first line
    assert read("ab\\cd", "\x1b\r", "efg", UP, "\r", "\r") == "ab\ncd\nefg"


def test_enter_without_a_backslash_before_the_cursor_sends():
    assert read("abc def", LEFT * 3, "\r") == "abc def"
    assert read("a\\bc", LEFT, "\r") == "a\\bc"  # a backslash elsewhere on the line changes nothing


def test_of_two_backslashes_only_the_one_before_the_cursor_goes():
    assert read("a\\\\b", LEFT, "\r", "\r") == "a\\\nb"
    assert read("a\\\\", "\r", "b", "\r") == "a\\\nb"  # the same at the end of the text


def test_alt_enter_inserts_a_newline():
    assert read("a", "\x1b\r", "b", "\r") == "a\nb"
    assert read("one\n") == "one"  # Ctrl-J (an Enter the terminal turned into \n) sends


def test_prefill_starts_the_prompt_and_is_used_once():
    assert read(" more\r", prefill="typed during the turn") == "typed during the turn more"
    assert lineinput.take_prefill() == ""


def test_a_slash_typed_during_the_turn_opens_the_menu_like_one_typed_at_the_prompt():
    # Down chooses /model only if the menu is open; without it Down is history and Enter sends "/mo"
    assert read("\x1b[B", "\r", "\r", prefill="/mo") == "/model "
    assert read("\r", prefill="hello /mo") == "hello /mo"


def test_ctrl_c_discards_and_ctrl_d_exits():
    assert read("half a message", "\x03") == "KeyboardInterrupt"
    assert read("\x04") == "EOFError"


def test_ctrl_d_on_a_multi_line_message_sends_it():
    assert read("a\\", "\r", "b", "\x04") == "a\nb"


def test_tab_completes_a_command():
    assert read("/mo", "\t", "\r") == "/model "


def test_enter_on_a_chosen_item_completes_rather_than_sends():
    # Down chooses /model in the menu; Enter puts it on the line; the next Enter sends
    assert read("/mo", "\x1b[B", "\r", "\r") == "/model "
    assert read("/model ", "\x1b[B", "\r", "\r") == f"/model {MODELS[0]}"


def test_enter_on_a_fully_typed_command_sends_it():
    assert read("/help", "\r") == "/help"
    assert read("/model gemma4-31b", "\r") == "/model gemma4-31b"


def test_history_is_in_memory_and_clear_history_empties_it():
    with create_pipe_input() as inp:
        r = PromptReader(slash(), input=inp, output=DummyOutput())
        assert isinstance(r.session.history, InMemoryHistory)
        assert not isinstance(r.session.history, FileHistory)
        assert read("first\r", reader=(r, inp)) == "first"
        assert read("\x1b[A", "\r", reader=(r, inp)) == "first"  # Up recalls it
        lineinput.clear_history()
        assert list(r.history.load_history_strings()) == []
        assert read("\x1b[A", "x\r", reader=(r, inp)) == "x"


def test_no_history_file_is_written(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    for var in ("XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME"):
        monkeypatch.setenv(var, str(home / var.lower()))
    with create_pipe_input() as inp:
        r = PromptReader(slash(), input=inp, output=DummyOutput())
        for text in ("a secret prompt\r", "/model\r"):
            read(text, reader=(r, inp))
    lineinput.clear_history()
    assert [p for p in home.rglob("*")] == []


def test_ptkinput_source_never_uses_a_file_history():
    src = open(ptkinput.__file__, encoding="utf-8").read()
    assert "FileHistory" not in src and "InMemoryHistory" in src


def test_esc_alone_does_nothing_and_does_not_eat_the_next_key():
    assert ptkinput.ESC_TIMEOUT <= 0.1
    assert read("ab", "\x1b", "c\r") == "abc"  # 150 ms apart: not Meta-c


def test_continuation_prompt_only_on_new_lines_not_wraps():
    with create_pipe_input() as inp:
        r = PromptReader(slash(), input=inp, output=DummyOutput())
        seen = {}

        def capture(*a, **k):
            seen.update(k)
            return "x"

        r.session.prompt = capture
        r("› ", "… ")
    fn = seen["prompt_continuation"]
    assert fn(2, 1, 0) and fn(2, 1, 1) == ""


# ---------------------------------------------------------------- choosing the prompt

def test_usable_needs_terminals_a_real_term_and_the_package(monkeypatch):
    tty = SimpleNamespace(isatty=lambda: True)
    pipe = SimpleNamespace(isatty=lambda: False)
    monkeypatch.setenv("TERM", "xterm-256color")
    assert ptkinput.usable(tty, tty)
    assert not ptkinput.usable(pipe, tty) and not ptkinput.usable(tty, pipe)
    monkeypatch.setenv("TERM", "dumb")
    assert not ptkinput.usable(tty, tty)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setitem(sys.modules, "prompt_toolkit", None)  # import fails
    assert not ptkinput.usable(tty, tty)


def test_repl_falls_back_to_readline_when_prompt_toolkit_is_missing(monkeypatch):
    calls = {}
    monkeypatch.setattr(ptkinput, "usable", lambda *a: False)
    monkeypatch.setattr(cli, "setup_readline", lambda completer=None: calls.setdefault("completer", completer))
    monkeypatch.setattr(cli, "esc_interrupt_setting", lambda: False)
    monkeypatch.setattr(cli, "read_message", lambda input_fn, *a, **k: (_ for _ in ()).throw(EOFError()))
    ui = SimpleNamespace(info=lambda *a: None, ensure_newline=lambda: None, style=lambda t, *s: t, gap=lambda: None,
                         status=SimpleNamespace(paused=__import__("contextlib").nullcontext))
    agent = SimpleNamespace(model=None)
    assert cli.repl(agent, ui, interactive=True) == 0
    assert callable(calls["completer"])  # readline gets Tab completion of the commands
    assert not lineinput._external_prefill


def test_repl_uses_prompt_toolkit_on_a_terminal(monkeypatch):
    got = {}

    class Reader:
        def __init__(self, s, erase_when_done=False):
            got["slash"] = s
            got["erase"] = erase_when_done

        def __call__(self, prompt, continuation):
            got["prompt"] = (prompt, continuation)
            raise EOFError

    monkeypatch.setattr(ptkinput, "usable", lambda *a: True)
    monkeypatch.setattr(ptkinput, "PromptReader", Reader)
    monkeypatch.setattr(cli, "setup_readline", lambda completer=None: got.setdefault("completer", completer))
    monkeypatch.setattr(cli, "esc_interrupt_setting", lambda: False)
    ui = SimpleNamespace(info=lambda *a: None, ensure_newline=lambda: None, style=lambda t, *s: t, gap=lambda: None,
                         status=SimpleNamespace(paused=__import__("contextlib").nullcontext))
    assert cli.repl(SimpleNamespace(model=None), ui, interactive=True) == 0
    assert got["prompt"] == ("› ", "… ") and got["completer"] is None
    assert got["erase"] is True  # the REPL shows the message again as a block (ui.user_message)
    assert not lineinput._external_prefill  # handed back when the REPL ends


def test_typeahead_goes_to_the_main_prompt_not_to_a_question(monkeypatch):
    lineinput.use_external_prefill(True)
    assert lineinput.set_prefill("next message")
    fake = SimpleNamespace(set_pre_input_hook=lambda fn: pytest.fail("given to readline"), insert_text=None)
    monkeypatch.setitem(sys.modules, "readline", fake)
    lineinput._arm_prefill()  # what prompt_input() does before a permission question
    assert lineinput.take_prefill() == "next message"


def test_readline_fallback_completer():
    line = {"text": ""}
    complete = ptkinput.readline_completer(slash(), lambda: line["text"])

    def all_of(text):
        out, i = [], 0
        while (c := complete(text, i)) is not None:
            out.append(c)
            i += 1
        return out

    line["text"] = "/mo"
    assert all_of("/mo") == ["/model ", "/mode "]
    line["text"] = "/he"
    assert all_of("/he") == ["/help"]
    line["text"] = "/effort h"
    assert all_of("h") == ["high"]
    line["text"] = "say /mo"
    assert all_of("/mo") == []


def test_tab_typed_before_the_menu_came_takes_the_first_item():
    assert read("/mo\t", "\r") == "/model "
    assert read("/model gem\t", "\r") == "/model gemma4-31b"
    assert read("hello\t", "\r") == "hello"  # nothing to complete: Tab does nothing


# ---------------------------------------------------------------- the menu above the prompt

def menu_reader(rows=40, columns=80, free=0):
    """A PromptReader on a dummy output of the given size, its prompt started; `free` plays the rows the
    terminal's cursor position report said were free under the cursor (0: no report)."""
    from prompt_toolkit.data_structures import Size

    r = PromptReader(slash(), input=None, output=DummyOutput())
    r.session.app.output.get_size = lambda: Size(rows=rows, columns=columns)
    r.session.app.renderer._min_available_height = free
    r.menu.start("\x1b[1m›\x1b[0m ")
    return r


def in_app(r, fn):
    """fn() with r's application current and an event loop running (a text change starts tasks on it)."""
    import asyncio

    from prompt_toolkit.application.current import set_app

    async def run():
        with set_app(r.session.app):
            return fn()

    return asyncio.run(run())


def offer(r, text, n):
    """Put `text` on the line with `n` suggestions for its last word showing."""
    from prompt_toolkit.buffer import CompletionState
    from prompt_toolkit.completion import Completion
    from prompt_toolkit.document import Document

    b = r.session.default_buffer
    in_app(r, lambda: b.set_document(Document(text), bypass_readonly=True))
    word = len(text.rsplit(" ", 1)[-1])
    b.complete_state = (CompletionState(b.document, [Completion(f"x{i}", -word) for i in range(n)])
                        if n else None)


def band(r):
    return in_app(r, lambda: (r.menu.update(), r.menu.shown(), r.menu.indent()))


def test_no_rows_are_reserved_and_the_menu_is_a_band_before_the_input():
    from prompt_toolkit.layout import FloatContainer
    from prompt_toolkit.layout.menus import CompletionsMenu, MultiColumnCompletionsMenu

    r = menu_reader()
    assert r.session.reserve_space_for_menu == 0
    root = r.session.layout.container
    assert root.children[0] is r.menu.container  # first, so above the input
    floats = [f.content for c in r.session.layout.walk() if isinstance(c, FloatContainer) for f in c.floats]
    assert not any(isinstance(f, (CompletionsMenu, MultiColumnCompletionsMenu)) for f in floats)
    assert r.menu.prompt_width == 2  # SGR codes take no cells
    assert band(r) == (0, 0, 0)  # empty line: no band at all


def test_an_unknown_layout_keeps_its_floating_menu_with_rows_to_open_in():
    from types import SimpleNamespace

    from prompt_toolkit.layout import VSplit, Window

    session = SimpleNamespace(layout=SimpleNamespace(container=VSplit([Window()])), reserve_space_for_menu=0)
    ptkinput.MenuAbove(session)
    assert session.reserve_space_for_menu == ptkinput.MENU_ROWS


def test_the_private_renderer_attribute_the_menu_reads_is_still_there():
    """MenuAbove._fitted_below reads prompt_toolkit's Renderer._min_available_height; pyproject caps
    prompt_toolkit at the minor this was tested on, and this fails if the attribute goes away."""
    import prompt_toolkit

    r = PromptReader(slash(), input=None, output=DummyOutput())
    assert isinstance(r.session.app.renderer._min_available_height, int)
    assert prompt_toolkit.__version__.startswith("3.0.")


def test_the_band_holds_the_menu_and_never_shrinks_under_the_typing():
    r = menu_reader()
    offer(r, "/", 20)
    assert band(r) == (ptkinput.MENU_ROWS, ptkinput.MENU_ROWS, 1)  # under the "/", less its padding column
    offer(r, "/cl", 1)
    assert band(r)[:2] == (ptkinput.MENU_ROWS, 1)  # the rows given up stay, so the input line stays put
    offer(r, "/model ", 3)
    assert band(r) == (ptkinput.MENU_ROWS, 3, 2 + 7 - 1)  # under the argument
    offer(r, "/model zz", 0)
    assert band(r) == (ptkinput.MENU_ROWS, 0, 0)  # closed: still blank rows above, none below


def test_the_band_goes_when_no_menu_can_come_back_unless_it_scrolled():
    r = menu_reader(free=30)  # the prompt started with 30 free rows under it: the menu fitted there
    offer(r, "/", 20)
    assert band(r)[0] == ptkinput.MENU_ROWS
    offer(r, "hello", 0)
    assert band(r)[0] == 0
    offer(r, "/", 20)
    band(r)
    offer(r, "/x\nmore", 0)  # a second line: no menu either
    assert band(r)[0] == 0

    r = menu_reader(free=1)  # at the bottom: opening it scrolled, so the band stays rather than leave
    offer(r, "/", 20)       # blank rows under the input
    band(r)
    r.session.app.renderer._last_screen = SimpleNamespace(height=ptkinput.MENU_ROWS + 1)  # what was drawn
    offer(r, "hello", 0)
    assert band(r)[0] == ptkinput.MENU_ROWS
    r.menu.start("› ")  # the next prompt starts without one
    assert r.menu.rows == 0


def test_the_band_fits_the_terminal():
    r = menu_reader(rows=5, columns=40)
    offer(r, "/", 20)
    assert band(r)[:2] == (4, 4)  # one row for the input line
    offer(r, "/" + "x" * 50, 20)  # a line that wraps onto a second row
    assert band(r)[:2] == (3, 3)
    r = menu_reader(rows=1)
    offer(r, "/", 20)
    assert band(r)[:2] == (0, 0)  # no room: no menu (Tab still completes)


def test_the_menu_shows_above_a_prompt_drawn_for_real():
    """Render the prompt layout to a screen: the menu rows come before the input row."""
    from prompt_toolkit.layout.mouse_handlers import MouseHandlers
    from prompt_toolkit.layout.screen import Screen, WritePosition

    r = menu_reader()
    offer(r, "/", 3)
    r.session.message = "› "
    screen = Screen()

    def draw():
        r.session.layout.container.write_to_screen(screen, MouseHandlers(), WritePosition(0, 0, 80, 12),
                                                   parent_style="", erase_bg=False, z_index=None)
        screen.draw_all_floats()

    in_app(r, draw)
    rows = ["".join(screen.data_buffer[y][x].char for x in range(80)).rstrip() for y in range(12)]
    assert [row.strip() for row in rows[:3]] == ["x0", "x1", "x2"]
    assert rows[3] == "› /"

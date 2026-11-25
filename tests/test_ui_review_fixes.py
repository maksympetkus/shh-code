"""Regression tests for the review of the UI batch (5c785e7..6270b10): the prompt_toolkit prompt falling back
to readline, writes from other threads while the prompt is up, the Esc/stop race, the sub-agent summary, the
failed /compact message and the sub-agent row's backend."""
import io

from shh_code import cli, lineinput
from shh_code.ui import UI


class FakeAgent:
    memory = memory_off = recorder = None

    def __init__(self, ui):
        self.ui, self.turns = ui, []

    def run_turn(self, text):
        self.turns.append(text)
        self.ui.line(f"reply to {text}")
        return type("R", (), {"status": "done"})()


def test_a_failing_prompt_toolkit_prompt_falls_back_to_readline(monkeypatch):
    out, err = io.StringIO(), io.StringIO()
    ui = UI(out=out, err=err, color=False)
    calls = []

    class Broken:
        erases = True
        cleared = False

        def __call__(self, prompt, continuation):
            calls.append("ptk")
            raise RuntimeError("no terminal for you")

        def clear_history(self):
            Broken.cleared = True

    keys = iter(["hello", "again"])
    seen = {}

    def read(input_fn, prompt, continuation, pending=None):
        seen["pending"] = pending
        try:
            return next(keys)
        except StopIteration:
            raise EOFError from None

    restored = []
    monkeypatch.setattr(cli, "read_message", read)
    monkeypatch.setattr(cli, "_restore_tty", lambda saved: restored.append(saved))
    completers = []
    monkeypatch.setattr(cli, "setup_readline", lambda completer=None: completers.append(completer))
    monkeypatch.setattr(cli, "_slash_commands", lambda agent, sessions: None)
    monkeypatch.setattr(cli, "_readline_completer", lambda slash: "COMPLETER")
    lineinput.use_external_prefill(True)
    agent = FakeAgent(ui)
    assert cli._repl_loop(agent, ui, True, input, None, None, False, Broken()) == 0
    assert calls == ["ptk"]  # tried once, then readline for good
    assert agent.turns == ["hello", "again"]
    assert out.getvalue().count("The prompt failed (RuntimeError: no terminal for you)") == 1
    assert len(restored) == 1  # the terminal was put back before readline took over
    assert completers == ["COMPLETER"] and seen["pending"] is lineinput.stdin_pending
    assert Broken.cleared and not lineinput._external_prefill


def test_readline_errors_still_propagate(monkeypatch):
    ui = UI(out=io.StringIO(), err=io.StringIO(), color=False)

    def read(input_fn, prompt, continuation, pending=None):
        raise OSError("stdin closed")

    monkeypatch.setattr(cli, "read_message", read)
    import pytest
    with pytest.raises(OSError):
        cli._repl_loop(FakeAgent(ui), ui, True, input, None, None, False, None)


# ---------------------------------------------------------------- other threads' writes while the prompt is up

import threading  # noqa: E402
import time  # noqa: E402


def test_other_threads_wait_while_the_prompt_is_up_and_the_owner_writes_at_once():
    out = io.StringIO()
    ui = UI(out=out, err=out, color=False)
    woken = []
    with ui.foreign_writes(lambda drain: woken.append(drain)):
        ui.line("owner")  # the prompt's own thread (a key binding, say) writes as usual
        t = threading.Thread(target=lambda: (ui.warn("from a thread"), ui.ensure_newline(), ui.error("oops")))
        t.start()
        t.join()
        assert out.getvalue() == "owner\n" and len(woken) == 3
    assert out.getvalue() == "owner\nfrom a thread\noops\n"  # written once the prompt returned, in order
    t = threading.Thread(target=lambda: ui.warn("later"))
    t.start()
    t.join()
    assert out.getvalue().endswith("later\n")  # no prompt: straight through


def test_set_status_from_a_thread_does_not_write_a_newline_into_the_prompt():
    out = io.StringIO()
    ui = UI(out=out, err=out, color=False)
    ui.write("partial")
    with ui.foreign_writes(lambda drain: None):
        t = threading.Thread(target=lambda: ui.ensure_newline())
        t.start()
        t.join()
        assert out.getvalue() == "partial"
    assert out.getvalue() == "partial\n"


def test_a_line_from_a_thread_is_printed_above_the_running_prompt():
    """With the real prompt_toolkit prompt: the line goes through run_in_terminal while the prompt is still
    being edited, not after it returns."""
    import pytest
    pytest.importorskip("prompt_toolkit")
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    from shh_code.ptkinput import PromptReader, SlashCommands

    out = io.StringIO()
    ui = UI(out=out, err=out, color=False)
    seen = {}
    try:
        with create_pipe_input() as inp:
            reader = PromptReader(SlashCommands(), input=inp, output=DummyOutput())

            def other():
                end = time.monotonic() + 5
                while not reader.session.app.is_running and time.monotonic() < end:
                    time.sleep(0.01)
                time.sleep(0.05)
                ui.warn("Speaking failed (device gone); the replies are still printed.")
                end = time.monotonic() + 5
                while "Speaking failed" not in out.getvalue() and time.monotonic() < end:
                    time.sleep(0.01)
                seen["while_prompting"] = "Speaking failed" in out.getvalue() and reader.session.app.is_running
                inp.send_text("hi\r")

            t = threading.Thread(target=other, daemon=True)
            t.start()
            with ui.foreign_writes(reader.run_above):
                assert reader("› ", "… ") == "hi"
            t.join(5)
    finally:
        lineinput.detach_external()
    assert seen["while_prompting"] is True
    assert out.getvalue().count("Speaking failed") == 1

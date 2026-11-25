"""Sub-agent denial follow-ups: the wait for approved commands is bounded and Ctrl-C during it kills them, and a
denying sub-agent always gets its own answer back (never the cancellation it just caused)."""
import threading
import time

from shh_code import subagent
from shh_code.subagent import MainThread
from test_subagents import make, tc


def denial_with_running_sibling(tmp_path, **kw):
    started = tmp_path / "started"

    def deny_once_sibling_runs():
        deadline = time.monotonic() + 5
        while not started.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        return ("", [tc("Write", "w1", path="f", content="x")])

    return make(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="one", prompt="job one"),
                     tc("Agent", "a2", description="two", prompt="job two")])],
        "job one": [deny_once_sibling_runs],
        "job two": [("", [tc("Bash", "b1", command="touch started; sleep 30; touch finished")]), ("never", [])],
    }, answers=lambda q: "n" if "Write" in q else "y", **kw)


def test_the_wait_for_approved_commands_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(subagent, "MAX_BASH_TIMEOUT", 0.3)
    monkeypatch.setattr(subagent, "CANCEL_GRACE", 0.3)
    agent, b, out, prompts = denial_with_running_sibling(tmp_path)
    t0 = time.monotonic()
    r = agent.run_turn("go")
    assert r.status == "denied" and time.monotonic() - t0 < 10
    assert "Waiting for approved commands to finish; Ctrl-C kills them." in out.getvalue()
    assert not (tmp_path / "finished").exists()


def test_ctrl_c_while_waiting_kills_the_commands(tmp_path):
    agent, b, out, prompts = denial_with_running_sibling(tmp_path)
    info = agent.ui.info

    def interrupting_info(text, *a, **k):
        info(text, *a, **k)
        if "Waiting for approved commands" in text:
            raise KeyboardInterrupt

    agent.ui.info = interrupting_info
    t0 = time.monotonic()
    r = agent.run_turn("go")
    assert r.status == "cancelled" and time.monotonic() - t0 < 10
    time.sleep(0.2)
    assert not (tmp_path / "finished").exists()


def test_call_returns_the_answer_of_a_function_that_cancelled_the_batch():
    cancel = threading.Event()
    main = MainThread(cancel)

    def deny():
        cancel.set()  # as LabelledPermissions does on a denial
        time.sleep(0.15)  # longer than the caller's first wait
        return "denied"

    got = []
    t = threading.Thread(target=lambda: got.append(main.call(deny, "default")))
    t.start()
    while t.is_alive():
        main.serve()
    assert got == ["denied"]

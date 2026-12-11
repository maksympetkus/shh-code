"""Review fixes for a denial inside a sub-agent: the batch stops the moment the call is denied (no sibling's
gated call is asked or run after it), and siblings' already-approved commands are not killed."""
import io
import threading
import time

import pytest

from shh_code.permissions import Permissions
from shh_code.subagent import Batch, LabelledPermissions, MainThread
from shh_code.ui import UI
from test_subagents import make, requests_of, tc


def test_a_denial_cancels_the_batch_before_the_next_question():
    batch = Batch()
    main = MainThread(batch.cancel)
    perms = Permissions(interactive=True, input_fn=lambda q: "s")
    perms.always.add("Bash")  # the sibling's Bash would not even be asked
    ui = UI(out=io.StringIO(), err=io.StringIO(), color=False)
    denier = LabelledPermissions(perms, "general#1", ui, main, batch)
    sibling = LabelledPermissions(perms, "general#2", ui, main, batch)

    decision = denier.check("Write", "Write(f)")  # on the main thread: asked at once
    assert not decision.allowed
    assert batch.cancel.is_set() and batch.denied == ("general#1", ("Write", "Write(f)", True))

    outcome = []

    def ask_bash():
        try:
            outcome.append(sibling.check("Bash", "Bash(touch x)"))
        except KeyboardInterrupt:
            outcome.append("refused")

    t = threading.Thread(target=ask_bash)
    t.start()
    while t.is_alive():
        main.serve()
    assert outcome == ["refused"]


def test_sibling_gated_call_after_a_denial_is_not_run(tmp_path):
    denied = threading.Event()

    def answer(q):
        if "Write" in q:
            denied.set()
            return "s"
        return "y"

    def sibling_after_denial():
        assert denied.wait(5)
        time.sleep(0.2)
        return ("", [tc("Bash", "b1", network=False, command="touch sibling.txt")])

    agent, b, out, prompts = make(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="one", prompt="job one"),
                     tc("Agent", "a2", description="two", prompt="job two")])],
        "job one": [("", [tc("Write", "w1", path="f", content="x")])],
        "job two": [sibling_after_denial, ("never", [])],
    }, answers=answer)
    agent.permissions.always.add("Bash")
    r = agent.run_turn("go")
    assert r.status == "denied" and r.tool == "Write"
    assert not (tmp_path / "sibling.txt").exists() and len(prompts) == 1
    assert len(requests_of(b, "job two")) == 1


def test_sibling_approved_command_runs_to_the_end_after_a_denial(tmp_path):
    started = tmp_path / "started"

    def deny_once_sibling_runs():
        deadline = time.monotonic() + 5
        while not started.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        return ("", [tc("Write", "w1", path="f", content="x")])

    agent, b, out, prompts = make(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="one", prompt="job one"),
                     tc("Agent", "a2", description="two", prompt="job two")])],
        "job one": [deny_once_sibling_runs],
        "job two": [("", [tc("Bash", "b1", network=False, command="touch started; sleep 1; touch finished")]), ("never", [])],
    }, answers=lambda q: "s" if "Write" in q else "y")
    r = agent.run_turn("go")
    assert r.status == "denied" and r.tool == "Write"
    assert (tmp_path / "finished").exists()  # waited for, not killed
    assert len(requests_of(b, "job two")) == 1  # its result never went back to the model
    results = [m["content"] for m in agent.history if m["role"] == "tool"]
    assert results[1].startswith("[error] stopped: the user denied Write in general#1")


@pytest.mark.parametrize("native", [True, False])
def test_main_agent_denial_path_is_unchanged(tmp_path, native):
    agent, b, out, prompts = make(tmp_path, {
        "go": [("", [tc("Bash", "b1", network=False, command="touch x")])] if native else
              ['<tool_call>{"name": "Bash", "arguments": {"network": false, "command": "touch x"}}</tool_call>'],
    }, native=native, answers=lambda q: "s")
    assert agent.run_turn("go").status == "denied" and not (tmp_path / "x").exists()

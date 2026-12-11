"""No-prompt tool calls of one reply run concurrently; gated ones are still asked one at a time, in order."""
import json
import threading

import pytest

from shh_code import agent as agent_mod
from shh_code.agent import BASE_TOOLS
from shh_code.backends.base import TOOL
from shh_code.tools import Param, Tool
from test_p11_compact_fakes import make, tc


def probe_tool(behaviour):
    """A no-prompt tool whose call runs behaviour(tag) and returns its text."""
    return Tool("Probe", "test probe", [Param("tag", "string", "tag")], lambda args, cwd: behaviour(args["tag"]),
                summary_keys=("tag",))


def emu(name, **args):
    return f'<tool_call>{json.dumps({"name": name, "arguments": args})}</tool_call>'


def batch_agent(tmp_path, behaviour, batch, *, native, answers=None):
    """An agent whose first reply makes the `batch` calls [(name, args)] and whose second reply ends the turn."""
    def respond(messages, kw, backend):
        last = messages[-1]
        if last["role"] == "tool" or "<tool_result" in (last.get("content") or ""):
            return ("done", []) if native else "done"
        if native:
            return ("", [tc(name, f"c{i}", **args) for i, (name, args) in enumerate(batch, 1)])
        return "".join(emu(name, **args) for name, args in batch)

    tools = {"Probe": probe_tool(behaviour), "Write": BASE_TOOLS["Write"], "Read": BASE_TOOLS["Read"]}
    return make(tmp_path, respond, native=native, tools=tools, answers=answers)


def results(agent, native):
    """(status, text) per call of the batch, in the order sent back to the model."""
    if native:
        return [m["content"] for m in agent.history if m["role"] == "tool"]
    block = next(m["content"] for m in agent.history if m["role"] == "user" and "<tool_result" in m["content"])
    return [part.split(">", 1)[1].rsplit("\n</tool_result", 1)[0].strip()
            for part in block.split("<tool_result")[1:]]


@pytest.mark.parametrize("native", [True, False])
def test_safe_calls_run_concurrently_and_keep_their_order(tmp_path, native):
    together = threading.Barrier(3, timeout=5)  # only passes if all three run at once
    third_done = threading.Event()

    def behaviour(tag):
        together.wait()
        if tag == "1":
            assert third_done.wait(5)  # the first call finishes last
        if tag == "3":
            third_done.set()
        return f"result {tag}"

    agent, b, out = batch_agent(tmp_path, behaviour, [("Probe", {"tag": t}) for t in "123"], native=native)
    assert agent.run_turn("go").ok
    assert results(agent, native) == ["result 1", "result 2", "result 3"]
    assert (TOOL, "3 tools (Probe)") in list(agent.ui.status.history)
    shown = out.getvalue()
    assert shown.index("result 1") < shown.index("result 2") < shown.index("result 3")


@pytest.mark.parametrize("native", [True, False])
def test_gated_calls_are_prompted_one_at_a_time_in_order(tmp_path, native, capsys):
    prompts = []

    def answer(q):
        prompts.append(q)
        return "y"

    batch = [("Write", {"path": "a", "content": "1"}), ("Probe", {"tag": "x"}),
             ("Write", {"path": "b", "content": "2"}), ("Probe", {"tag": "y"})]
    agent, b, out = batch_agent(tmp_path, lambda tag: f"probe {tag}", batch, native=native, answers=answer)
    assert agent.run_turn("go").ok
    written = capsys.readouterr().out  # the summary is written above each question, the question names the tool
    assert len(prompts) == 2 and all(p == "Allow Write? [y]es / [n]o, another way / [s]top / [a]lways for Write: " for p in prompts)
    assert 0 <= written.index("call: Write(a)\n") < written.index("call: Write(b)\n")
    r = results(agent, native)
    assert r[1] == "probe x" and r[3] == "probe y" and (tmp_path / "a").exists() and (tmp_path / "b").exists()


@pytest.mark.parametrize("native", [True, False])
def test_denial_skips_every_later_call(tmp_path, native):
    ran = []

    batch = [("Write", {"path": "f", "content": "x"}), ("Probe", {"tag": "a"}), ("Probe", {"tag": "b"})]
    agent, b, out = batch_agent(tmp_path, lambda tag: ran.append(tag) or f"probe {tag}", batch, native=native,
                                answers=lambda q: "s")
    r = agent.run_turn("go")
    assert r.status == "denied" and len(b.requests) == 1
    res = results(agent, native)
    assert "denied" in res[0]
    assert res[1:] == ["skipped: the user denied Write earlier in this turn"] * 2
    assert ran == []  # no-prompt calls after a gated call do not start before it is decided


@pytest.mark.parametrize("native", [True, False])
def test_ctrl_c_cancels_the_batch(tmp_path, native, monkeypatch):
    monkeypatch.setattr(agent_mod, "MAX_TOOL_THREADS", 1)
    release = threading.Event()
    ran = []

    def behaviour(tag):
        ran.append(tag)
        release.wait(5)
        return f"probe {tag}"

    def answer(q):
        raise KeyboardInterrupt

    batch = [("Write", {"path": "f", "content": "x"}), ("Probe", {"tag": "a"}), ("Probe", {"tag": "b"})]
    agent, b, out = batch_agent(tmp_path, behaviour, batch, native=native, answers=answer)
    try:
        r = agent.run_turn("go")
    finally:
        release.set()
    assert r.status == "cancelled" and len(b.requests) == 1
    res = results(agent, native)
    assert "interrupted by the user" in res[0]
    assert res[1:] == ["[error] not run: the user interrupted"] * 2 if native else \
        res[1:] == ["not run: the user interrupted"] * 2
    assert agent.history[-1] == {"role": "assistant", "content": "[interrupted by user]"}
    assert "b" not in ran and not (tmp_path / "f").exists()


def test_a_single_safe_call_runs_inline(tmp_path):
    seen = []
    agent, b, _ = batch_agent(tmp_path, lambda tag: seen.append(threading.current_thread().name) or "ok",
                              [("Probe", {"tag": "1"})], native=True)
    assert agent.run_turn("go").ok
    assert seen == [threading.main_thread().name]

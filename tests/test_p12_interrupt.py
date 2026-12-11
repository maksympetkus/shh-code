"""Ctrl-C during a batch of sub-agents: one that had finished keeps its report even when it was the call
being handled, and one still queued is reported as not run."""
import threading
import time

from test_subagents import make, requests_of, tc


def tool_results(agent, native):
    if native:
        return [m["content"] for m in agent.history if m["role"] == "tool"]
    block = next(m["content"] for m in agent.history if m["role"] == "user" and "<tool_result" in m["content"])
    return [p.split(">", 1)[1].rsplit("\n</tool_result", 1)[0].strip() for p in block.split("<tool_result")[1:]]


# ------------------------------------------------------------------ 2 and 6. Ctrl-C during a batch of sub-agents

def wait_for_thread_end(name, timeout=5.0):
    deadline = time.monotonic() + timeout
    while any(t.name == name for t in threading.enumerate()) and time.monotonic() < deadline:
        time.sleep(0.01)


def test_a_finished_first_sub_agent_keeps_its_report_after_ctrl_c(tmp_path):
    def answer(q):
        wait_for_thread_end("subagent-general#1")  # the first sub-agent has finished before the Ctrl-C
        raise KeyboardInterrupt

    agent, b, out, prompts = make(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="one", prompt="job one"),
                     tc("Agent", "a2", description="two", prompt="job two")])],
        "job one": [("report one", [])],
        "job two": [("", [tc("Bash", "b1", network=False, command="touch x")])],
    }, answers=answer)
    assert agent.run_turn("go").status == "cancelled"
    res = tool_results(agent, True)
    assert res[0] == "report one"
    assert res[1] == "[error] interrupted by the user; the sub-agent had started and its result was discarded"
    assert agent.agent_reports.get("general#1") == "report one"


def test_a_queued_sub_agent_that_never_started_is_not_reported_as_started(tmp_path):
    def answer(q):
        raise KeyboardInterrupt

    agent, b, out, prompts = make(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="one", prompt="job one"),
                     tc("Agent", "a2", description="two", prompt="job two")])],
        "job one": [("", [tc("Bash", "b1", network=False, command="touch x")])],
        "job two": [("report two", [])],
    }, answers=answer)
    b.reattest_every_request = True  # one sub-agent at a time: the second waits in the queue
    assert agent.run_turn("go").status == "cancelled"
    assert requests_of(b, "job two") == []
    res = tool_results(agent, True)
    assert "interrupted by the user" in res[0]
    assert res[1] == "[error] not run: the user interrupted"

"""Ctrl-C in a batch with Agent calls: a sub-agent that already finished keeps its report, one that was started
and stopped says so, and one after the interrupted call was never run."""
import pytest

from test_subagents import emu, make, tc


@pytest.mark.parametrize("native", [True, False])
def test_finished_sub_agent_keeps_its_report_after_ctrl_c_at_a_later_prompt(tmp_path, native):
    def answer(q):
        raise KeyboardInterrupt

    first = ("", [tc("Agent", "a1", description="one", prompt="job one"), tc("Bash", "b1", network=False, command="touch x"),
                  tc("Agent", "a2", description="two", prompt="job two")]) if native else \
        emu("Agent", description="one", prompt="job one") + emu("Bash", network=False, command="touch x") + \
        emu("Agent", description="two", prompt="job two")
    agent, b, out, prompts = make(tmp_path, {
        "go": [first],
        "job one": [("report one", []) if native else "report one"],
        "job two": [("report two", []) if native else "report two"],
    }, native=native, answers=answer)
    assert agent.run_turn("go").status == "cancelled"
    if native:
        res = [m["content"] for m in agent.history if m["role"] == "tool"]
    else:
        block = next(m["content"] for m in agent.history if m["role"] == "user" and "<tool_result" in m["content"])
        res = [p.split(">", 1)[1].rsplit("\n</tool_result", 1)[0].strip() for p in block.split("<tool_result")[1:]]
    # a2 comes after the Bash call, so it would only have started once that was done: it never ran
    assert res[0] == "report one" and "interrupted by the user" in res[1] and "not run: the user interrupted" in res[2]
    assert not (tmp_path / "x").exists() and not [r for r in b.requests if r[0] == "job two"]


def test_started_sub_agent_cut_off_by_ctrl_c_says_its_result_was_discarded(tmp_path):
    def answer(q):
        raise KeyboardInterrupt

    agent, b, out, prompts = make(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="one", prompt="job one"),
                     tc("Agent", "a2", description="two", prompt="job two")])],
        "job one": [("", [tc("Bash", "b1", network=False, command="touch x")])],
        # still waiting for its own prompt at the Ctrl-C (a sub-agent that had finished would keep its report)
        "job two": [("", [tc("Bash", "b2", network=False, command="touch y")])],
    }, answers=answer)
    assert agent.run_turn("go").status == "cancelled"
    res = [m["content"] for m in agent.history if m["role"] == "tool"]
    assert "interrupted by the user" in res[0] and not (tmp_path / "y").exists()
    assert res[1] == "[error] interrupted by the user; the sub-agent had started and its result was discarded"

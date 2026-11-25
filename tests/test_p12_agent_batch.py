"""An Agent call batches only with the Agent calls right after it: one placed after a gated call runs
only once that call is done, so it never runs after a denial and sees the edits made before it."""
import pytest

from test_subagents import emu, make, requests_of, tc


def tool_results(agent, native):
    if native:
        return [m["content"] for m in agent.history if m["role"] == "tool"]
    block = next(m["content"] for m in agent.history if m["role"] == "user" and "<tool_result" in m["content"])
    return [p.split(">", 1)[1].rsplit("\n</tool_result", 1)[0].strip() for p in block.split("<tool_result")[1:]]


# ------------------------------------------------------------------ 1. Agent batches stop at the next non-Agent call

def agent_write_agent(native):
    if native:
        return ("", [tc("Agent", "a1", description="one", prompt="job one"),
                     tc("Write", "w1", path="f.txt", content="new\n"),
                     tc("Agent", "a2", description="two", prompt="job two", subagent_type="explore")])
    return (emu("Agent", description="one", prompt="job one") + emu("Write", path="f.txt", content="new\n")
            + emu("Agent", description="two", prompt="job two", subagent_type="explore"))


@pytest.mark.parametrize("native", [True, False])
def test_agent_after_a_denied_write_is_not_run(tmp_path, native):
    def answer(q):
        return "n" if "Write" in q else "y"

    agent, b, out, prompts = make(tmp_path, {
        "go": [agent_write_agent(native)],
        "job one": [("report one", []) if native else "report one"],
        "job two": [("report two", []) if native else "report two"],
    }, native=native, answers=answer)
    assert agent.run_turn("go").status == "denied"
    assert requests_of(b, "job two") == []
    res = tool_results(agent, native)
    assert res[0] == "report one" and "denied" in res[1] and "report two" not in res[2] and "skipped" in res[2]


@pytest.mark.parametrize("native", [True, False])
def test_agent_after_an_edit_runs_after_it(tmp_path, native):
    (tmp_path / "f.txt").write_text("old\n")
    seen = []

    def second():
        seen.append((tmp_path / "f.txt").read_text())
        return ("report two", []) if native else "report two"

    agent, b, out, prompts = make(tmp_path, {
        "go": [agent_write_agent(native), ("done", []) if native else "done"],
        "job one": [("report one", []) if native else "report one"],
        "job two": [second],
    }, native=native)
    assert agent.run_turn("go").ok
    assert seen == ["new\n"]  # the explore sub-agent started only once the Write had run

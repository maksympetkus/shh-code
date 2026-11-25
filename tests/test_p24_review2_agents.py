"""Phase 24, second review (fix batch F3): sub-agents. --max-tokens caps a sub-agent's replies too (P2), and a
sub-agent stopped along with its batch adds no notice of its own to the parent's (P15). Offline."""
import threading

import pytest

from test_subagents import Script, make, tc

# ------------------------------------------------------------------------------------------- P2

class Recording(Script):
    """A Script backend that notes the max_tokens of each conversation's requests."""

    def chat_stream(self, messages, *, max_tokens=None, temperature=None, tools=None):
        first = next(m["content"] for m in messages if m["role"] == "user")
        self.max_tokens_of = getattr(self, "max_tokens_of", [])
        self.max_tokens_of.append(("xyzw12" in first, max_tokens))
        yield from super().chat_stream(messages, max_tokens=max_tokens, temperature=temperature, tools=tools)


@pytest.mark.parametrize("asked, sent", [(50_000, 2048), (1000, 1000)])
def test_max_tokens_caps_sub_agents(tmp_path, monkeypatch, asked, sent):
    import test_subagents

    monkeypatch.setattr(test_subagents, "Script", Recording)
    script = {"go": [("", [tc("Agent", "a1", description="look", prompt="find xyzw12", subagent_type="explore",
                               max_tokens=asked)]), ("done", [])],
              "find xyzw12": [("found", [])]}
    agent, backend, _out, _ = make(tmp_path, script, max_tokens=2048)
    assert agent.run_turn("go").status == "done"
    assert (True, sent) in backend.max_tokens_of and (False, 2048) in backend.max_tokens_of
    result = [m["content"] for m in agent.history if m["role"] == "tool"][0]
    assert ("lowered to 2048" in result) == (asked > 2048)


# ------------------------------------------------------------------------------------------- P15

def test_a_sub_agent_says_nothing_while_its_batch_stops():
    from shh_code.subagent import MainThread, SubUI

    notes = []
    parent = type("P", (), {"status": None, "note": lambda self, t: notes.append(t)})()
    cancel = threading.Event()
    ui = SubUI(parent, board=None, main=MainThread(cancel), label="explore#1", verbose=True)
    ui.warn("first")
    cancel.set()
    ui.warn("⏹ interrupted (Esc); the tool calls were stopped.")
    assert len(notes) == 1 and "first" in notes[0]

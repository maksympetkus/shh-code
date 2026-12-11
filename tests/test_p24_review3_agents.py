"""Phase 24, third review (fix batch F4): sub-agents. A sub-agent's protected-change warning always reaches the
user, without --verbose and after a denial stopped its batch (Q1), and an Agent call's max_tokens is capped to
--max-tokens before it is held against the model's limit (Q4). Offline."""
import threading
import time

from shh_code import agent as agent_mod
from shh_code.sandbox import ProtectedChange
from shh_code.subagent import MainThread, SubUI
from shh_code.tools import PROTECTED_CHANGE_WARNING
from test_subagents import Script, make, tc

# ------------------------------------------------------------------------------------------- Q1

HOOK_CHANGE = ProtectedChange("/p/.git/hooks/post-checkout", "was created (a start-up file)")
PLAIN_RESULT = "exit code: 0 · sandboxed · no network\n(no output)"


def report_hook(access, result=PLAIN_RESULT):
    """What bash_tool does for a command that made a git hook: the scan's changes go to the agent as data."""
    access.bash.on_protected([HOOK_CHANGE], result, True)
    return True, result


def fake_bash(monkeypatch, tmp_path, *, wait_for_denial=False):
    """Bash calls "run" without a sandbox and report a new git hook; with wait_for_denial, only after a while,
    so a sibling's denial stops the batch while the command is still running."""
    real = agent_mod.run_tool

    def run_tool(name, args, cwd, *a, **k):
        if name != "Bash":
            return real(name, args, cwd, *a, **k)
        (tmp_path / "started").touch()
        if wait_for_denial:
            time.sleep(0.6)
        return report_hook(k["access"])

    monkeypatch.setattr(agent_mod, "run_tool", run_tool)


def test_a_sibling_hook_warning_survives_a_denial(tmp_path, monkeypatch):
    fake_bash(monkeypatch, tmp_path, wait_for_denial=True)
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
        "job two": [("", [tc("Bash", "b1", network=False, command="make-a-hook")]), ("never", [])],
    }, answers=lambda q: "s" if "Write" in q else "y")
    assert agent.run_turn("go").status == "denied"
    shown = out.getvalue()
    assert PROTECTED_CHANGE_WARNING in shown and "post-checkout was created" in shown
    assert f"] {PROTECTED_CHANGE_WARNING}" in shown  # tagged with the sub-agent that ran it


def test_a_sub_agent_hook_warning_is_shown_without_verbose(tmp_path, monkeypatch):
    fake_bash(monkeypatch, tmp_path)
    agent, b, out, _ = make(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="one", prompt="job one")]), ("done", [])],
        "job one": [("", [tc("Bash", "b1", network=False, command="make-a-hook")]), ("ran it", [])],
    })
    assert agent.run_turn("go").status == "done"
    assert PROTECTED_CHANGE_WARNING in out.getvalue() and "post-checkout was created" in out.getvalue()


def test_alarm_passes_both_gates():
    warned, notes = [], []
    parent = type("P", (), {"status": None, "warn": lambda self, t: warned.append(t),
                            "note": lambda self, t: notes.append(t)})()
    cancel = threading.Event()
    ui = SubUI(parent, board=None, main=MainThread(cancel), label="general#1", verbose=False)
    cancel.set()
    ui.warn("ordinary")
    ui.alarm(f"  {PROTECTED_CHANGE_WARNING}")
    assert notes == [] and warned == [f"  [general#1] {PROTECTED_CHANGE_WARNING}"]


# ------------------------------------------------------------------------------------------- Q4

class Limited(Script):
    model = "m"  # what the agent takes for its model (agent._model_of), so the limit is checked

    def max_tokens_limit(self, model):
        return 4096

    def chat_stream(self, messages, *, max_tokens=None, temperature=None, tools=None):
        first = next(m["content"] for m in messages if m["role"] == "user")
        self.sent = getattr(self, "sent", [])
        self.sent.append(("xyzw12" in first, max_tokens))
        yield from super().chat_stream(messages, max_tokens=max_tokens, temperature=temperature, tools=tools)


def test_agent_max_tokens_above_the_model_limit_is_capped_not_refused(tmp_path, monkeypatch):
    import test_subagents

    monkeypatch.setattr(test_subagents, "Script", Limited)
    script = {"go": [("", [tc("Agent", "a1", description="look", prompt="find xyzw12", subagent_type="explore",
                               max_tokens=50_000)]), ("done", [])],
              "find xyzw12": [("found", [])]}
    agent, backend, _out, _ = make(tmp_path, script, max_tokens=2048)
    assert agent.run_turn("go").status == "done"
    assert (True, 2048) in backend.sent
    result = [m["content"] for m in agent.history if m["role"] == "tool"][0]
    assert "lowered to 2048" in result and "found" in result


def test_agent_max_tokens_above_the_limit_without_a_cap_is_still_refused(tmp_path, monkeypatch):
    import test_subagents

    monkeypatch.setattr(test_subagents, "Script", Limited)
    script = {"go": [("", [tc("Agent", "a1", description="look", prompt="find xyzw12", subagent_type="explore",
                               max_tokens=50_000)]), ("done", [])]}
    agent, backend, _out, _ = make(tmp_path, script)
    assert agent.run_turn("go").status == "done"
    result = [m["content"] for m in agent.history if m["role"] == "tool"][0]
    assert "50000" in result.replace(",", "") and "inherited" not in result

"""The Bash `network` parameter is a required decision wherever the sandbox keeps the network off ("sandbox" and
"network" modes): a call without it gets an error the model can fix, nothing runs, nobody is asked and no denial
is counted; true and false still go through the same questions as before. A sandboxed command without the network
that fails with signs of looking for it gets a one-line hint. Offline."""
import io

import pytest

from prompt_echo import echoed
from shh_code import tools
from shh_code.agent import Agent
from shh_code.permissions import Permissions
from shh_code.sandbox import BashSandbox
from shh_code.tools import (
    NETWORK_DECISION_MISSING,
    NETWORK_HINT,
    STEPS_TOOL_NAME,
    BashRun,
    bash_params,
    bash_tool_for,
    network_hint,
)
from shh_code.ui import UI
from test_subagents import Script, tc


class Box(BashSandbox):
    def __init__(self, ok=True, **kw):
        super().__init__(**kw)
        self._fixed = (ok, "fixed for the test")

    def available(self):
        return self._fixed


def make(cwd, script, *, answers="y", box=None, interactive=True, steps=False, **perm):
    backend = Script(script)
    prompts = []
    seq = list(answers) if isinstance(answers, (list, tuple)) else None

    def ask(question):
        prompts.append(question)
        return seq.pop(0) if seq is not None else answers

    out = io.StringIO()
    permissions = echoed(Permissions(interactive=interactive, input_fn=ask, bash_sandbox=box or Box(), **perm))
    agent = Agent(backend, permissions, UI(out=out, err=out, color=False), cwd=cwd, steps=steps)
    return agent, backend, out, prompts


def tool_results(agent):
    return [m["content"] for m in agent.history if m["role"] == "tool"]


@pytest.fixture
def ran(monkeypatch):
    """The commands that actually got to the shell, with the BashRun each ran under; each prints 'ok'."""
    seen = []

    def fake(argv, cwd, env, timeout, label):
        seen.append(tools.scope.current().bash)
        return "exit code: 0 · sandboxed\nstdout:\nok"

    monkeypatch.setattr(tools, "_run_bash", fake)
    monkeypatch.setattr(tools, "_bash_argv", lambda command, cwd, env, run: (["true"], env, None, "sandboxed", None))
    return seen


# ------------------------------------------------------------------ schema

@pytest.mark.parametrize("mode, required", [("sandbox", True), ("network", True), ("off", False),
                                            ("unavailable", False)])
def test_network_is_required_only_where_the_sandbox_keeps_it_off(mode, required):
    net = {p.name: p for p in bash_params(mode)}["network"]
    assert net.required is required
    if required:
        assert net.description.startswith("Required: true if the command needs the network")
    else:
        assert net.description.startswith("ignored")
    assert "network" not in {p.name for p in bash_params("sealed")}


def test_the_schema_lists_network_as_required(tmp_path):
    agent, *_ = make(tmp_path, {})
    schema = next(t for t in agent.tool_schemas() if t["function"]["name"] == "Bash")
    assert schema["function"]["parameters"]["required"] == ["command", "network"]
    off = bash_tool_for(Box(enabled=False))
    assert [p.name for p in off.params if p.required] == ["command"]
    off.precheck({"command": "ls"})  # no sandbox: network is ignored there, so not asked for


# ------------------------------------------------------------------ a call without it

@pytest.mark.parametrize("box", [None, Box(network_default=True)])
def test_missing_network_is_an_error_nothing_runs_and_nobody_is_asked(tmp_path, ran, box):
    script = {"go": [("", [tc("Bash", "b1", command="touch x"), tc("Bash", "b2", command="ls", network=None)]),
                     ("decided", [])]}
    agent, b, out, prompts = make(tmp_path, script, box=box)
    r = agent.run_turn("go")
    assert r.status == "done" and r.text == "decided"
    assert tool_results(agent) == ["[error] " + NETWORK_DECISION_MISSING] * 2
    assert ran == [] and prompts == []
    assert agent._refusals == 0 and agent._denial is None


def test_missing_network_does_not_count_toward_the_denial_cap(tmp_path, ran):
    from shh_code.agent import DENIAL_CAP

    replies = [("", [tc("Bash", f"b{i}", command=f"echo {i}")]) for i in range(DENIAL_CAP + 1)]
    agent, b, out, prompts = make(tmp_path, {"go": [*replies, ("went on", [])]})
    r = agent.run_turn("go")
    assert r.status == "done" and r.text == "went on" and not agent._denial_capped
    assert tool_results(agent) == ["[error] " + NETWORK_DECISION_MISSING] * (DENIAL_CAP + 1)


def test_the_error_names_the_decision():
    assert "network" in NETWORK_DECISION_MISSING and "true" in NETWORK_DECISION_MISSING
    assert "false" in NETWORK_DECISION_MISSING and NETWORK_DECISION_MISSING.startswith("not run")


# ------------------------------------------------------------------ true and false, as before

def test_false_runs_after_the_usual_question_only(tmp_path, ran):
    agent, b, out, prompts = make(tmp_path, {"go": [("", [tc("Bash", "b1", command="ls", network=False)]),
                                                    ("done", [])]})
    assert agent.run_turn("go").status == "done"
    assert len(prompts) == 1 and "network access" not in prompts[0]
    assert len(ran) == 1 and ran[0].network is False and ran[0].sandboxed


def test_string_false_counts_as_a_decision(tmp_path, ran):
    agent, b, out, prompts = make(tmp_path, {"go": [("", [tc("Bash", "b1", command="ls", network="false")]),
                                                    ("done", [])]})
    assert agent.run_turn("go").status == "done" and len(ran) == 1 and ran[0].network is False


def test_true_still_asks_its_own_question(tmp_path, ran):
    agent, b, out, prompts = make(tmp_path, {"go": [("", [tc("Bash", "b1", command="curl -sI x", network=True)]),
                                                    ("done", [])]}, answers=["y", "y"])
    assert agent.run_turn("go").status == "done"
    assert len(prompts) == 2 and "network access" in prompts[1]
    assert len(ran) == 1 and ran[0].network is True


def test_true_is_still_not_covered_by_allow_bash_without_a_terminal(tmp_path, ran):
    script = {"go": [("", [tc("Bash", "b1", command="curl -sI x", network=True)]), ("done", [])]}
    agent, b, out, prompts = make(tmp_path, script, interactive=False, allow_bash=True, auto_yes=True)
    agent.run_turn("go")
    assert prompts == [] and ran == []


def test_true_no_is_a_denial_as_before(tmp_path, ran):
    script = {"go": [("", [tc("Bash", "b1", command="curl -sI x", network=True)]), ("ok", [])]}
    agent, b, out, prompts = make(tmp_path, script, answers=["y", "n"])
    agent.run_turn("go")
    assert ran == [] and agent._refusals == 1


# ------------------------------------------------------------------ Steps

def test_a_bash_step_without_network_refuses_the_whole_list(tmp_path, ran):
    steps = {"steps": [{"tool": "Write", "arguments": {"path": "f", "content": "x"}},
                       {"tool": "Bash", "arguments": {"command": "ls"}}]}
    agent, b, out, prompts = make(tmp_path, {"go": [("", [tc(STEPS_TOOL_NAME, "s1", **steps)]), ("ok", [])]},
                                  steps=True)
    agent.run_turn("go")
    (res,) = tool_results(agent)
    assert res.startswith("[error] Steps refused: step 2 is a Bash call without network: set it to true")
    assert "None of the steps was run." in res
    assert not (tmp_path / "f").exists() and ran == [] and prompts == [] and agent._refusals == 0


def test_a_bash_step_with_network_false_runs(tmp_path, ran):
    steps = {"steps": [{"tool": "Bash", "arguments": {"command": "ls", "network": False}}]}
    agent, b, out, prompts = make(tmp_path, {"go": [("", [tc(STEPS_TOOL_NAME, "s1", **steps)]), ("ok", [])]},
                                  steps=True)
    agent.run_turn("go")
    assert len(ran) == 1 and "1/1 Bash: ok" in tool_results(agent)[0]


# ------------------------------------------------------------------ the hint after a failure without network

SANDBOXED = BashRun(sandboxed=True, network=False)


@pytest.mark.parametrize("stderr", [
    "curl: (6) Could not resolve host: pypi.org",
    "fatal: unable to access 'https://github.com/a/b/': Could not resolve host: github.com",
    "ssh: Could not resolve hostname github.com: Temporary failure in name resolution",
    "WARNING: Retrying ... NewConnectionError('<pip._vendor.urllib3.connection.HTTPSConnection>: Failed to "
    "establish a new connection: [Errno -3] Temporary failure in name resolution')",
    "npm error code ENOTFOUND\nnpm error network request to https://registry.npmjs.org/x failed",
    "npm error code EAI_AGAIN",
    "socket.gaierror: [Errno 11001] getaddrinfo failed",
    "connect: Network is unreachable",
    "warning: spurious network error (3 tries remaining): [6] Couldn't resolve host name",
    "go: example.com/m@v1: Get \"https://proxy.golang.org/x\": dial tcp: lookup proxy.golang.org: no such host",
])
def test_hint_on_typical_no_network_failures(stderr):
    result = f"exit code: 1 · sandboxed · no network\nstderr:\n{stderr}"
    assert network_hint(result, SANDBOXED) == f"{result}\n{NETWORK_HINT}"


@pytest.mark.parametrize("result", [
    "exit code: 0 · sandboxed · no network\nstdout:\nCould not resolve host in the docs",  # it succeeded
    "exit code: 1 · sandboxed · no network\nstderr:\nAssertionError: 2 != 3",  # an ordinary failure
    "exit code: 1 · sandboxed · no network\nstderr:\nConnection refused",  # too broad to count
    "Command timed out after 5s (sandboxed).",
])
def test_no_hint_without_the_signs_or_a_failure(result):
    assert network_hint(result, SANDBOXED) == result


def test_no_hint_when_the_command_had_the_network_or_no_sandbox_or_is_sealed():
    result = "exit code: 6 · sandboxed · network on\nstderr:\ncurl: (6) Could not resolve host: x"
    assert network_hint(result, BashRun(sandboxed=True, network=True)) == result
    assert network_hint(result, BashRun(sandboxed=False, network=True)) == result
    assert network_hint(result, BashRun(sandboxed=True, network=False, session=Box(sealed=True))) == result


def _dns_failure(monkeypatch):
    monkeypatch.setattr(tools, "_run_bash", lambda argv, cwd, env, timeout, label:
                        "exit code: 6 · sandboxed\nstderr:\ncurl: (6) Could not resolve host: pypi.org")
    monkeypatch.setattr(tools, "_bash_argv", lambda command, cwd, env, run: (["true"], env, None, "sandboxed", None))


@pytest.mark.parametrize("network, hinted", [(False, True), (True, False)])
def test_the_hint_reaches_the_model_only_without_network(tmp_path, monkeypatch, network, hinted):
    _dns_failure(monkeypatch)
    script = {"go": [("", [tc("Bash", "b1", command="curl -sI https://pypi.org", network=network)]), ("ok", [])]}
    agent, b, out, prompts = make(tmp_path, script, answers="y")
    agent.run_turn("go")
    (res,) = tool_results(agent)
    assert res.startswith("exit code: 6")
    assert (NETWORK_HINT in res) is hinted

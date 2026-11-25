"""Review fix: a max_tokens above the model's limit is refused up front (startup, /model, the Agent tool) and a
SamplingError from the backend ends a request as a backend error instead of escaping the agent loop."""
from types import SimpleNamespace

from shh_code import cli
from shh_code.backends.pool import ModelSessions
from shh_code.backends.sampling import SamplingError
from shh_code.backends.tinfoil import CONTEXT_HINTS, TinfoilBackend
from test_p11_cli_main import PoolBackend, env  # noqa: F401  (env is a fixture)
from test_p11_compact_fakes import Fake, is_summary_request, make, tc

LIMITS = {"m-one": 5000, "m-two": 1000, "m1": 5000, "m2": 1000}


def check(max_tokens, model):
    if max_tokens is not None and max_tokens > LIMITS[model]:  # what TinfoilBackend.chat_stream does
        raise SamplingError(f"max_tokens must be at most {LIMITS[model]}, the model's limit (got {max_tokens})")


class LimitedPool(PoolBackend):
    def max_tokens_limit(self, model):
        return LIMITS[model]

    def clone(self):
        twin = LimitedPool(self.replies, models=self.models, events=self.events)
        twin.on_status = self.on_status
        return twin


class LimitedFake(Fake):
    def max_tokens_limit(self, model):
        return LIMITS[model]

    def clone(self):
        return LimitedFake(self.respond, native=self.native_tools, models=self.models, shared=self.shared)

    def chat_stream(self, messages, *, max_tokens=None, **kw):
        check(max_tokens, self.model)
        yield from super().chat_stream(messages, max_tokens=max_tokens, **kw)


def test_tinfoil_limit_is_the_attested_length_else_the_table():
    stub = SimpleNamespace(attested_context_length=lambda m: None)
    assert TinfoilBackend.max_tokens_limit(stub, "glm-5-3") == CONTEXT_HINTS["glm-5-3"]
    stub = SimpleNamespace(attested_context_length=lambda m: 4096)
    assert TinfoilBackend.max_tokens_limit(stub, "glm-5-3") == 4096


def test_startup_refuses_max_tokens_above_the_limit(env, capsys):
    b = env.use(LimitedPool(["never"]))
    assert env.run("--max-tokens", "2000000", "-p", "hi") == cli.EXIT_USAGE
    err = capsys.readouterr().err
    assert "--max-tokens: max_tokens 2000000 is above the limit of 5000 for m-one" in err
    assert b.sent == []


def test_startup_accepts_max_tokens_within_the_limit(env, capsys):
    env.use(LimitedPool(["fine"]))
    assert env.run("--max-tokens", "5000", "-p", "hi") == cli.EXIT_OK


def test_model_switch_refuses_a_model_whose_limit_is_lower(env, capsys):
    env.use(LimitedPool(["ok"]))
    assert env.run("--max-tokens", "2000", lines=["/model m-two", "/model", "/exit"]) == 0
    out, err = capsys.readouterr()
    assert "max_tokens 2000 is above the limit of 1000 for m-two" in out + err and "staying on m-one" in out + err
    assert "* m-one" in out and "Switched to" not in out


def test_backend_value_error_is_a_backend_error_not_a_crash(tmp_path):
    def respond(messages, kw, backend):
        raise SamplingError("max_tokens must be at most 1000, the model's limit (got 2000)")

    agent, b, out = make(tmp_path, respond)
    r = agent.run_turn("hi")
    assert r.status == "backend_error" and "Backend error: max_tokens must be at most 1000" in out.getvalue()


def test_backend_value_error_in_oneshot_is_not_a_verification_exit(env, capsys):
    env.use(PoolBackend([SamplingError("max_tokens must be at most 1000")]))
    assert env.run("-p", "hi") == cli.EXIT_INCOMPLETE


def test_compaction_value_error_is_a_backend_error(tmp_path):
    def respond(messages, kw, backend):
        if is_summary_request(messages):
            raise SamplingError("max_tokens must be at most 1000")
        return "answer " * 50

    agent, b, out = make(tmp_path, respond)
    for q in ("one", "two", "three"):
        agent.run_turn(q)
    before = list(agent.history)
    r = agent.compact()
    assert r.status == "backend_error" and "max_tokens" in r.note and agent.history == before


def _agent_with_pool(tmp_path, respond, **kw):
    main = LimitedFake(respond, native=True, models=("m1", "m2"))
    main.attest("m1")
    sessions = ModelSessions(main, "m1", main.last_report)
    agent, b, out = make(tmp_path, respond, backend=main, sessions=sessions, **kw)
    return agent, main


def _parent(calls):
    def respond(messages, kw, backend):
        if "Your role: general sub-agent" in messages[0]["content"]:
            return ("sub report", [])
        return ("done", []) if messages[-1]["role"] == "tool" else ("", calls)
    return respond


def test_agent_tool_refuses_max_tokens_above_the_target_models_limit(tmp_path):
    agent, b = _agent_with_pool(tmp_path, _parent([tc("Agent", "a1", prompt="job", model="m2", max_tokens=2000)]))
    assert agent.run_turn("go").ok
    result = next(m["content"] for m in agent.history if m["role"] == "tool")
    assert result.startswith("[error] max_tokens 2000 is above the limit of 1000 for m2")
    assert not [m for m, _ in b.requests if "Your role" in m[0]["content"]]
    assert "m2" not in b.shared["attests"]  # refused before the enclave was attested


def test_agent_tool_refuses_an_inherited_max_tokens_too(tmp_path):
    agent, b = _agent_with_pool(tmp_path, _parent([tc("Agent", "a1", prompt="job", model="m2")]), max_tokens=3000)
    assert agent.run_turn("go").ok
    result = next(m["content"] for m in agent.history if m["role"] == "tool")
    assert "max_tokens 3000 is above the limit of 1000 for m2 (the main agent's, inherited)" in result


def test_agent_tool_within_the_limit_runs(tmp_path):
    agent, b = _agent_with_pool(tmp_path, _parent([tc("Agent", "a1", prompt="job", model="m2", max_tokens=900)]),
                                max_tokens=3000)
    assert agent.run_turn("go").ok
    assert next(m["content"] for m in agent.history if m["role"] == "tool") == "sub report"

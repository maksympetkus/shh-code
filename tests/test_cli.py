import io

import pytest

from shh_code import cli
from shh_code.backends.base import (
    AttestationReport,
    Backend,
    Check,
    ModelInfo,
    ResponseVerification,
    StreamEvent,
    VerificationError,
)

ADDR = "0x1111111111111111111111111111111111111111"


class StubBackend(Backend):
    name = "stub"

    def __init__(self, replies=(), *, strict=False, reattest_every_request=False, attest_error=None,
                 report_ok=True):
        super().__init__(reattest_every_request=reattest_every_request)
        self.replies = list(replies)
        self.attest_error = attest_error
        self.report_ok = report_ok
        self.closed = False
        self.attested = None

    def list_models(self):
        return [ModelInfo("m-one", "NEAR", 32000, "e2ee"), ModelInfo("m-two", "NEAR")]

    def attest(self, model):
        if self.attest_error:
            raise self.attest_error
        self.attested = model
        return AttestationReport("stub", model, "NEAR", ADDR,
                                 [Check("tdx quote", True, "UpToDate"), Check("gpu", self.report_ok, "nras")],
                                 ["does not prove the weights"])

    def chat_stream(self, messages, *, max_tokens=None, temperature=None):
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        yield StreamEvent("content", reply)

    def last_verification(self):
        return ResponseVerification(True, True)

    def close(self):
        self.closed = True


@pytest.fixture
def install(monkeypatch):
    made = {}

    def _install(backend=None, error=None):
        def factory(args):
            made["args"] = args
            if error:
                raise error
            b = backend or StubBackend()
            b.reattest_every_request = args.reattest_every_request
            made["backend"] = b
            return b
        # the stub stands in for the only backend (Tinfoil)
        monkeypatch.setitem(cli.BACKENDS, cli.DEFAULT_BACKEND, factory)
        return made
    return _install


def test_parser_flags():
    a = cli.build_parser().parse_args(["-p", "hi", "--model", "m", "--reattest-every-request", "--yes",
                                       "--allow-bash", "--show-thinking", "--max-tokens", "100", "--backend", "tinfoil"])
    assert (a.prompt, a.model, a.reattest_every_request, a.yes, a.allow_bash, a.show_reasoning, a.max_tokens,
            a.backend) == ("hi", "m", True, True, True, True, 100, "tinfoil")
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["--backend", "openai"])


def test_a_removed_backend_is_refused_with_a_usage_error(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["--backend", "retired", "-p", "x"])
    assert e.value.code == cli.EXIT_USAGE
    err = capsys.readouterr().err
    assert "unknown backend 'retired' (the only backend is tinfoil)" in err
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["--backend", "openai"])
    assert "the only backend is tinfoil" in capsys.readouterr().err


def test_there_is_no_strict_flag(capsys):
    """Every reply is strictly verified, so there is nothing for a --strict flag to switch."""
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["--strict"])
    assert "--strict" not in cli.build_parser().format_help()


def _call(name, **args):
    import json
    return f'<tool_call>{json.dumps({"name": name, "arguments": args})}</tool_call>'


def test_turn_limit_flags_default_to_unlimited():
    a = cli.build_parser().parse_args([])
    assert a.max_turns is None and a.subagent_max_turns is None
    a = cli.build_parser().parse_args(["--max-turns", "3", "--subagent-max-turns", "7"])
    assert (a.max_turns, a.subagent_max_turns) == (3, 7)


@pytest.mark.parametrize("flag", ["--max-turns", "--subagent-max-turns"])
def test_turn_limit_flags_must_be_positive(flag, capsys):
    assert cli.main([flag, "0", "-p", "x"]) == cli.EXIT_USAGE
    assert f"{flag} must be positive" in capsys.readouterr().err


def test_prompt_mode_runs_many_tool_rounds_by_default(install, tmp_path, monkeypatch):
    # in an empty directory: 40 listings of the repo (newest files first) can fill the stub's 32K window and
    # start an auto-compaction, depending on which files were touched last
    monkeypatch.chdir(tmp_path)
    backend = StubBackend([_call("Glob", pattern="*")] * 40 + ["finished"])
    install(backend)
    assert cli.main(["-p", "long task"]) == cli.EXIT_OK
    assert backend.replies == []


def test_max_turns_stops_main_agent(install, capsys):
    backend = StubBackend([_call("Glob", pattern="*")] * 10)
    install(backend)
    assert cli.main(["-p", "loop", "--max-turns", "3"]) == cli.EXIT_INCOMPLETE
    assert len(backend.replies) == 7  # three replies used, then stopped
    captured = capsys.readouterr()
    assert "Stopped after 3 rounds of tool calls" in captured.out + captured.err


def test_subagent_max_turns_stops_sub_agent(install):
    # main: one Agent call; sub-agent: two Glob rounds, then stopped and asked for its report; main: final answer
    backend = StubBackend([_call("Agent", description="look", prompt="look around"),
                           _call("Glob", pattern="*"), _call("Glob", pattern="*"), "nothing found yet", "main done"])
    install(backend)
    assert cli.main(["-p", "go", "--subagent-max-turns", "2", "--yes"]) == cli.EXIT_OK
    assert backend.replies == []


def test_registry_has_only_tinfoil_and_help_works(capsys):
    assert list(cli.BACKENDS) == ["tinfoil"]
    assert cli.DEFAULT_BACKEND == "tinfoil" and cli.build_parser().parse_args([]).backend == "tinfoil"
    with pytest.raises(SystemExit) as e:
        cli.main(["--help"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    assert "--reattest-every-request" in out and "--max-turns" in out and "--subagent-max-turns" in out


def test_list_models(install, capsys):
    made = install()
    assert cli.main(["--list-models"]) == 0
    out = capsys.readouterr().out
    assert "m-one  [NEAR]  context 32000  (e2ee)" in out and "m-two" in out
    assert made["backend"].attested is None and made["backend"].closed


def test_rejects_unknown_model(install, capsys):
    install()
    assert cli.main(["--model", "gpt-x", "-p", "hi"]) == cli.EXIT_USAGE
    assert "not allowed" in capsys.readouterr().err


def test_one_shot_prints_banner_and_reply(install, capsys):
    made = install(StubBackend(["All good."]))
    assert cli.main(["-p", "hello", "--model", "m-two"]) == 0
    out, err = capsys.readouterr()
    assert made["backend"].attested == "m-two"
    assert out == "All good.\n"  # -p: only the answer on stdout, everything else on stderr
    for s in ("backend: stub", "model: m-two", "provider: NEAR", "✓ tdx quote: UpToDate",
              "does not prove the weights", "strict mode: on", "signature ok (0x1111…1111)"):
        assert s in err


def test_default_model_is_first(install, capsys):
    made = install(StubBackend(["ok"]))
    assert cli.main(["-p", "x"]) == 0
    assert made["backend"].attested == "m-one"


def test_attestation_failure_exits_nonzero(install, capsys):
    install(StubBackend(attest_error=VerificationError("quote signature invalid")))
    assert cli.main(["-p", "x"]) == cli.EXIT_VERIFY
    assert "ATTESTATION FAILED: quote signature invalid" in capsys.readouterr().err


def test_failed_check_in_report_refuses(install, capsys):
    install(StubBackend(report_ok=False))
    assert cli.main(["-p", "x"]) == cli.EXIT_VERIFY
    io_ = capsys.readouterr()
    assert "✗ gpu" in io_.err and "refusing" in io_.err and io_.out == ""


def test_missing_key_is_config_error(install, capsys):
    install(error=RuntimeError("no Tinfoil API key found"))
    assert cli.main(["-p", "x"]) == cli.EXIT_USAGE
    assert "no Tinfoil API key found" in capsys.readouterr().err


def test_response_verification_failure_in_one_shot(install, capsys):
    install(StubBackend([VerificationError("bad signature")]))
    assert cli.main(["-p", "x"]) == cli.EXIT_VERIFY
    assert "verified enclave (bad signature)" in capsys.readouterr().err


def test_flags_reach_backend(install, capsys):
    made = install(StubBackend(["ok"]))
    cli.main(["-p", "x", "--reattest-every-request"])
    assert made["args"].reattest_every_request
    assert "re-attest every request: on" in capsys.readouterr().err


def test_repl_commands(install, capsys, tmp_path):
    from shh_code.agent import Agent
    from shh_code.permissions import Permissions
    from shh_code.ui import UI

    backend = StubBackend(["first answer", "second answer"])
    out = io.StringIO()
    agent = Agent(backend, Permissions(interactive=False), UI(out=out, err=out, color=False), cwd=tmp_path)
    lines = iter(["/help", "hello", "/clear", "/bogus", "again", "/exit", "never"])
    assert cli.repl(agent, agent.ui, False, input_fn=lambda p: next(lines)) == 0
    text = out.getvalue()
    assert "/clear" in text and "first answer" in text and "Conversation cleared." in text
    assert "Unknown command /bogus" in text and "second answer" in text
    assert len(agent.history) == 3  # cleared before "again"


def test_repl_eof_exits(tmp_path):
    from shh_code.agent import Agent
    from shh_code.permissions import Permissions
    from shh_code.ui import UI

    def eof(prompt):
        raise EOFError
    out = io.StringIO()
    agent = Agent(StubBackend(), Permissions(interactive=False), UI(out=out, color=False), cwd=tmp_path)
    assert cli.repl(agent, agent.ui, False, input_fn=eof) == 0


def test_no_stream_is_passed_to_the_tinfoil_backend(monkeypatch):
    import shh_code.backends.tinfoil as tinfoil
    import shh_code.cachesalt as cachesalt
    import shh_code.keyfile as keyfile

    made = []
    monkeypatch.setattr(tinfoil, "TinfoilBackend", lambda key, **kw: made.append(kw) or kw)
    monkeypatch.setattr(keyfile, "load_api_key", lambda name=None: "test-key")
    monkeypatch.setattr(cachesalt, "cache_salt", lambda incognito=False: None)
    parser = cli.build_parser()
    cli._make_tinfoil(parser.parse_args(["-p", "hi"]))
    cli._make_tinfoil(parser.parse_args(["-p", "hi", "--no-stream"]))
    assert [kw["stream"] for kw in made] == [True, False]
    assert "--no-stream" in parser.format_help()


def test_yes_help_excludes_bash_and_allow_bash_excludes_network_and_unsandboxed():
    text = " ".join(cli.build_parser().format_help().split())
    assert "never approves Bash (see --allow-bash)" in text
    assert "--allow-bash allow every sandboxed Bash command" in text
    assert "never approves a command's network access or a run outside the sandbox" in text
    assert "--no-sandbox run Bash without the OS sandbox" in text

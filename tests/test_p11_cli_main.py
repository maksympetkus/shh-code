"""Phase 11 CLI wiring: -p stdout/stderr split, --output-format json, exit codes, piped stdin, the model pool
and API key check, settings.json and its precedence, AGENTS.md instructions, and incognito writing nothing.
Offline; every test runs under the per-test XDG directories from conftest.py."""
import io
import json
import os
import stat
from pathlib import Path

import pytest

from shh_code import cachesalt, cli, instructions, keyfile, pricing, settings
from shh_code.backends.base import (
    AttestationReport,
    Backend,
    BackendError,
    Check,
    ModelInfo,
    ResponseVerification,
    StreamEvent,
    VerificationError,
)
from shh_code.sessions import default_data_dir

FAKE_KEY = "tf-FAKEKEY-p11-0123456789abcdef"


class PoolBackend(Backend):
    """A backend that can be cloned (for ModelSessions), with scripted replies."""
    name = "stub"
    native_tools = False

    def __init__(self, replies=(), *, models=("m-one", "m-two"), events=None, attest_error=None,
                 key_error=None, fail_models=()):
        super().__init__()
        self.replies = replies if isinstance(replies, list) else list(replies)
        self.models = models
        self.events = events if events is not None else []
        self.attest_error = attest_error
        self.key_error = key_error
        self.fail_models = fail_models
        self.attested: list[str] = []
        self.sent: list[list[dict]] = []
        self.last_report = None
        self.closed = False

    def list_models(self):
        return [ModelInfo(m, "Tinfoil", 32000, platform="TDX") for m in self.models]

    def attest(self, model, phase=None):
        if self.attest_error is not None:
            raise self.attest_error
        if model in self.fail_models:
            raise VerificationError(f"quote for {model} is forged")
        self.attested.append(model)
        self.events.append(("attest", model))
        self.last_report = AttestationReport(
            "stub", model, "Tinfoil", "", [Check("cpu", True, "ok")], [],
            summary=[f"enclave: {model}.example"],
            audit={"enclave_host": f"{model}.example", "release": "org/repo@v1", "platform": "TDX", "gpus": 8})
        return self.last_report

    def check_api_key(self):
        self.events.append(("check_api_key",))
        if self.key_error is not None:
            raise self.key_error

    def clone(self):
        twin = PoolBackend(self.replies, models=self.models, events=self.events, fail_models=self.fail_models)
        twin.on_status = self.on_status
        return twin

    def chat_stream(self, messages, *, max_tokens=None, temperature=None, **kw):
        self.sent.append([dict(m) for m in messages])
        reply = self.replies.pop(0) if self.replies else "ok"
        if isinstance(reply, BaseException):
            raise reply
        yield StreamEvent("content", reply)

    def last_verification(self):
        return ResponseVerification(True, True)

    def close(self):
        self.closed = True
        self.events.append(("close", self.attested[:1]))


def call(name, **args):
    return f'<tool_call>{json.dumps({"name": name, "arguments": args})}</tool_call>'


@pytest.fixture
def env(monkeypatch, tmp_path):
    proj = tmp_path / "proj"
    proj.mkdir()
    monkeypatch.chdir(proj)
    monkeypatch.setenv("TINFOIL_API_KEY", FAKE_KEY)
    for var in (settings.MODEL_ENV, settings.EFFORT_ENV):
        monkeypatch.delenv(var, raising=False)
    made = []
    queue: list = []

    def factory(args):
        keyfile.load_api_key("TINFOIL_API_KEY")
        b = queue.pop(0) if queue else PoolBackend()
        b.args = args
        made.append(b)
        return b

    monkeypatch.setitem(cli.BACKENDS, cli.DEFAULT_BACKEND, factory)
    monkeypatch.setattr(cli, "_stdin_interactive", lambda: False)
    real_read = cli.read_piped_stdin
    monkeypatch.setattr(cli, "read_piped_stdin", lambda: ("", 0))

    class Env:
        backends = made
        project = proj

        def use(self, backend):
            queue.append(backend)
            return backend

        def run(self, *argv, lines=None, interactive=False, stdin=None):
            if lines is not None:
                it = iter(lines)
                monkeypatch.setattr("builtins.input", lambda prompt="": next(it))
            if stdin is not None:
                monkeypatch.setattr(cli, "read_piped_stdin", lambda: real_read(io.StringIO(stdin)))
            monkeypatch.setattr(cli, "_stdin_interactive", lambda: interactive)
            return cli.main(list(argv))

    return Env()


def files_under(root: Path) -> list[Path]:
    return [p for p in root.rglob("*") if p.is_file()] if root.exists() else []


# ---------------------------------------------------------------- -p output and exit codes

def test_oneshot_stdout_has_only_the_answer(env, capsys):
    env.use(PoolBackend(["Here is the answer."]))
    assert env.run("-p", "hi") == cli.EXIT_OK
    out, err = capsys.readouterr()
    assert out == "Here is the answer.\n"
    assert "backend: stub" in err and "✓ cpu: ok" in err and "✓ verified 1 response" in err


def test_oneshot_tool_lines_and_intermediate_text_stay_off_stdout(env, capsys, tmp_path):
    (env.project / "a.txt").write_text("x")
    env.use(PoolBackend(["Looking first. " + call("Glob", pattern="*.txt"), "Found a.txt."]))
    assert env.run("-p", "list") == cli.EXIT_OK
    out, err = capsys.readouterr()
    assert out == "Found a.txt.\n"
    assert "Glob" in err and "Looking first" not in out


def test_json_output(env, capsys):
    env.use(PoolBackend(["Done it."]))
    assert env.run("-p", "go", "--output-format", "json") == cli.EXIT_OK
    out, err = capsys.readouterr()
    assert out.count("\n") == 1 and "●" not in out and "›" not in out and "\x1b" not in out  # no turn layout
    data = json.loads(out)
    assert data["result"] == "Done it." and data["status"] == "done" and data["exit_code"] == 0
    assert data["model"] == "m-one"
    assert set(data["usage"]) >= {"input_tokens", "output_tokens", "cached_tokens"}
    v = data["verification"]
    assert v["backend"] == "stub" and v["attestation_ok"] is True and v["responses_verified"] == 1
    assert v["enclave"] == "m-one.example" and v["release"] == "org/repo@v1" and v["strict"] is True
    assert "backend: stub" in err and "Done it." not in err


def test_json_output_on_startup_failure(env, capsys):
    env.use(PoolBackend(attest_error=VerificationError("forged quote")))
    assert env.run("-p", "go", "--output-format", "json") == cli.EXIT_VERIFY
    data = json.loads(capsys.readouterr().out)
    assert data["status"] == "verification_failed" and data["exit_code"] == 1 and data["result"] == ""


def test_output_format_needs_prompt(env, capsys):
    assert env.run("--output-format", "json") == cli.EXIT_USAGE
    assert "only applies to -p" in capsys.readouterr().err


def test_denied_tool_in_oneshot_exits_4(env, capsys):
    from shh_code.agent import PERMISSION_EXIT

    env.use(PoolBackend([call("Write", file_path="new.txt", content="x"), "never sent"]))
    assert env.run("-p", "write it") == cli.EXIT_DENIED == PERMISSION_EXIT == 4
    out, err = capsys.readouterr()
    assert out == "" and not (env.project / "new.txt").exists()


def test_denied_tool_json_status(env, capsys):
    env.use(PoolBackend([call("Bash", network=False, command="ls")]))
    assert env.run("-p", "run", "--output-format", "json") == 4
    data = json.loads(capsys.readouterr().out)
    assert data["status"] == "denied" and data["exit_code"] == 4


def test_yes_does_not_approve_bash_in_oneshot(env, capsys):
    env.use(PoolBackend([call("Bash", network=False, command="touch ran.txt"), "never sent"]))
    assert env.run("-p", "run it", "--yes") == cli.EXIT_DENIED == 4
    assert not (env.project / "ran.txt").exists()
    assert "--allow-bash" in capsys.readouterr().err


def test_allow_bash_approves_bash_in_oneshot(env, capsys):
    env.use(PoolBackend([call("Bash", network=False, command="touch ran.txt"), "done"]))
    assert env.run("-p", "run it", "--allow-bash") == cli.EXIT_OK
    assert (env.project / "ran.txt").exists() and capsys.readouterr().out.strip() == "done"


def test_allow_bash_does_not_approve_writes(env, capsys):
    env.use(PoolBackend([call("Write", file_path="new.txt", content="x"), "never sent"]))
    assert env.run("-p", "write it", "--allow-bash") == cli.EXIT_DENIED
    assert not (env.project / "new.txt").exists()


def test_yes_still_approves_writes_in_oneshot(env, capsys):
    env.use(PoolBackend([call("Write", path="new.txt", content="x"), "done"]))
    assert env.run("-p", "write it", "--yes") == cli.EXIT_OK
    assert (env.project / "new.txt").read_text() == "x"


def test_ctrl_c_during_startup_attestation_exits_130(env, capsys):
    env.use(PoolBackend(attest_error=KeyboardInterrupt()))
    assert env.run("-p", "x") == cli.EXIT_INTERRUPTED == 130
    assert "Interrupted" in capsys.readouterr().err


def test_ctrl_c_during_oneshot_turn_exits_130(env, capsys):
    env.use(PoolBackend([KeyboardInterrupt()]))
    assert env.run("-p", "x") == 130


def test_ctrl_c_during_oneshot_turn_keeps_the_usage_in_json(env, capsys, monkeypatch):
    from shh_code.agent import Agent

    record = Agent._record_usage

    def then_ctrl_c(self, *a, **k):  # Ctrl-C right after the reply was counted: run_turn shows the line, re-raises
        record(self, *a, **k)
        raise KeyboardInterrupt

    monkeypatch.setattr(Agent, "_record_usage", then_ctrl_c)
    monkeypatch.setattr(pricing, "price_for", lambda model, prices=None: pricing.Price(1.0, 2.0))
    env.use(PoolBackend(["never finished"]))
    assert env.run("-p", "x", "--output-format", "json") == cli.EXIT_INTERRUPTED
    out, err = capsys.readouterr()
    assert "turn in " in err and "Interrupted" in err
    data = json.loads(out)
    assert data["status"] == "interrupted" and data["usage"]["requests"] >= 1
    turn = data["usage"]["turn_cost"]  # what the turn line showed before the interruption: the whole session
    assert set(turn) == {"usd", "complete", "estimated", "sub_agents_usd", "web_usd"}
    assert data["usage"]["estimated_cost_usd"] > 0
    assert turn["usd"] == pytest.approx(data["usage"]["estimated_cost_usd"], abs=1e-6)


def test_ctrl_c_turn_still_interrupts_when_the_usage_line_fails(env, monkeypatch):
    from shh_code.agent import Agent

    def broken(self):
        raise RuntimeError("usage line broke")

    def ctrl_c(self, *a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(Agent, "_show_turn_usage", broken)
    monkeypatch.setattr(Agent, "_record_usage", ctrl_c)
    env.use(PoolBackend(["never finished"]))
    assert env.run("-p", "x") == cli.EXIT_INTERRUPTED  # the CLI path: exit 130, not a traceback


def test_exit_codes_documented():
    doc = cli.__doc__
    for code in ("0 ", "1 ", "2 ", "3 ", "4 ", "130"):
        assert f"\n  {code}" in doc
    usage = (Path(__file__).parent.parent / "docs" / "usage.md").read_text()
    assert "130" in usage and "| 4 |" in usage


# ---------------------------------------------------------------- piped stdin

def test_stdin_is_appended_to_the_prompt(env):
    b = env.use(PoolBackend(["ok"]))
    assert env.run("-p", "summarise this", stdin="line one\nline two\n") == 0
    user = b.sent[0][-1]["content"]
    assert "summarise this\n\n<stdin>\nline one\nline two\n\n</stdin>" in user


def test_empty_stdin_adds_nothing(env):
    b = env.use(PoolBackend(["ok"]))
    assert env.run("-p", "just this", stdin="  \n") == 0
    assert "<stdin>" not in b.sent[0][-1]["content"]


def test_stdin_truncation_note():
    data, total = cli.read_piped_stdin(io.StringIO("a" * 150), cap=100)
    assert (len(data), total) == (100, 150)
    text = cli.prompt_with_stdin("p", data, total)
    assert text.endswith("[stdin truncated: showed 100 of 150 chars]")


def test_stdin_bytes_are_decoded_leniently():
    class Bin(io.StringIO):
        buffer = io.BytesIO(b"caf\xc3\xa9 \xff end")
    data, total = cli.read_piped_stdin(Bin())
    assert data == "café � end" and total == len(data)


def test_terminal_stdin_is_not_read():
    class Tty(io.StringIO):
        def isatty(self):
            return True
    assert cli.read_piped_stdin(Tty("secret")) == ("", 0)


def test_stdin_is_only_read_with_p(env, monkeypatch):
    reads = []
    env.use(PoolBackend())
    monkeypatch.setattr(cli, "read_piped_stdin", lambda: reads.append(1) or ("", 0))
    assert env.run(lines=["/exit"]) == 0
    assert reads == []


# ---------------------------------------------------------------- backend wiring

def test_key_check_after_attestation_and_pool_closed_before_backend(env, monkeypatch):
    from shh_code import agent as agent_mod

    seen = {}
    real = agent_mod.Agent.__init__

    def spy(self, *a, **k):
        seen.update(k)
        real(self, *a, **k)

    monkeypatch.setattr(agent_mod.Agent, "__init__", spy)
    events = []
    b = env.use(PoolBackend(["ok"], events=events))
    assert env.run("-p", "x") == 0
    assert events[:2] == [("attest", "m-one"), ("check_api_key",)]
    assert seen["sessions"].main is b and seen["effort"] is None and callable(seen["on_compaction"])
    assert b.closed


def test_rejected_api_key_exits_2_without_a_session_file(env, capsys):
    env.use(PoolBackend(key_error=BackendError("API key rejected (HTTP 401) by the attested m-one enclave")))
    assert env.run("-p", "x") == cli.EXIT_USAGE
    assert "API key rejected" in capsys.readouterr().err
    assert files_under(default_data_dir()) == []


def test_tinfoil_factory_passes_incognito(monkeypatch):
    from shh_code.backends import tinfoil

    got = {}

    class Fake:
        def __init__(self, key, **kw):
            got.update(kw)

    monkeypatch.setenv("TINFOIL_API_KEY", FAKE_KEY)
    monkeypatch.setattr(tinfoil, "TinfoilBackend", Fake)
    args = cli.build_parser().parse_args(["--incognito"])
    cli._make_tinfoil(args)
    assert got["incognito"] is True and len(got["cache_salt"]) == 64
    assert not cachesalt.secret_path().exists()  # in-memory salt only
    got.clear()
    cli._make_tinfoil(cli.build_parser().parse_args([]))
    assert got["incognito"] is False and cachesalt.secret_path().exists()


def test_incognito_and_cache_salt_rotate_conflict(env, capsys):
    assert env.run("--incognito", "--cache-salt-rotate", "-p", "x") == cli.EXIT_USAGE
    assert not cachesalt.secret_path().exists()


def test_incognito_writes_no_file_at_all(env, capsys):
    env.use(PoolBackend(["ok", "ok"]))
    assert env.run("--incognito", lines=["/model m-two", "/effort high", "hello", "/exit"]) == 0
    out = capsys.readouterr().out
    assert "Switched to m-two." in out and "Effort set to high." in out
    assert out.count("incognito writes nothing") == 2
    xdg = Path(os.environ["XDG_CONFIG_HOME"]).parent
    assert files_under(xdg) == []
    assert files_under(env.project) == []


# ---------------------------------------------------------------- settings

def test_settings_precedence(tmp_path, monkeypatch):
    root = tmp_path / "p"
    root.mkdir()
    settings.save_user({"model": "user-model", "effort": "low"})
    assert settings.resolve(None, None, root, env={}) == settings.Resolved(
        "user-model", str(settings.user_path()), "low", str(settings.user_path()))
    pp = settings.project_path(root)
    pp.parent.mkdir()
    pp.write_text(json.dumps({"model": "proj-model"}))
    r = settings.resolve(None, None, root, env={})
    assert (r.model, r.model_source, r.effort) == ("proj-model", str(pp), "low")
    r = settings.resolve(None, None, root, env={"SHH_CODE_MODEL": "env-model", "SHH_CODE_EFFORT": "HIGH"})
    assert (r.model, r.model_source, r.effort, r.effort_source) == ("env-model", "SHH_CODE_MODEL", "high",
                                                                    "SHH_CODE_EFFORT")
    r = settings.resolve("flag-model", "off", root, env={"SHH_CODE_MODEL": "env-model"})
    assert (r.model, r.effort) == ("flag-model", "off")


def test_builtin_default_is_the_backends_own(tmp_path):
    r = settings.resolve(None, None, tmp_path, env={})
    assert r.model is None and r.effort is None and r.model_source == settings.BUILTIN
    from shh_code.backends import tinfoil
    assert tinfoil.DEFAULT_MODEL == "glm-5-3"


@pytest.mark.parametrize("content,needle", [
    ("{not json", "not valid JSON"),
    ("[1]", "JSON object"),
    ('{"model": 5}', "model must be"),
    ('{"effort": "max"}', "effort must be one of"),
])
def test_invalid_settings_file_exits_2(env, capsys, content, needle):
    p = settings.user_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    assert env.run("-p", "x") == cli.EXIT_USAGE
    err = capsys.readouterr().err
    assert needle in err and str(p) in err
    assert env.backends == []  # stopped before any backend was made


def test_invalid_env_effort_exits_2(env, capsys, monkeypatch):
    monkeypatch.setenv("SHH_CODE_EFFORT", "turbo")
    assert env.run("-p", "x") == cli.EXIT_USAGE
    assert "SHH_CODE_EFFORT" in capsys.readouterr().err


def test_settings_model_not_allowed_names_its_source(env, capsys):
    settings.save_user({"model": "gpt-x"})
    assert env.run("-p", "x") == cli.EXIT_USAGE
    err = capsys.readouterr().err
    assert "'gpt-x'" in err and "settings.json" in err and "not allowed" in err


def test_settings_model_and_effort_are_used(env, capsys, monkeypatch):
    settings.save_user({"model": "m-two", "effort": "medium"})
    b = env.use(PoolBackend(["ok"]))
    assert env.run("-p", "x") == 0
    assert b.attested == ["m-two"]
    assert "effort: medium" in capsys.readouterr().err


def test_flags_beat_settings(env):
    settings.save_user({"model": "m-two"})
    b = env.use(PoolBackend(["ok"]))
    assert env.run("-p", "x", "--model", "m-one", "--effort", "LOW") == 0
    assert b.attested == ["m-one"] and b.args.effort == "low"


def test_resumed_session_keeps_its_model_over_settings(env):
    env.use(PoolBackend(["ok"]))
    assert env.run("-p", "first", "--model", "m-two") == 0
    settings.save_user({"model": "m-one"})
    b = env.use(PoolBackend(["ok"]))
    assert env.run("-c", "-p", "again") == 0
    assert b.attested == ["m-two"]
    b = env.use(PoolBackend(["ok"]))
    assert env.run("-c", "-p", "again", "--model", "m-one") == 0
    assert b.attested == ["m-one"]


def test_save_user_is_atomic_and_private(tmp_path):
    path = settings.save_user({"model": "glm-5-3"})
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    settings.save_user({"effort": "high"})
    assert json.loads(path.read_text()) == {"effort": "high", "model": "glm-5-3"}
    settings.save_user({"effort": None})
    assert json.loads(path.read_text()) == {"model": "glm-5-3"}
    assert [p.name for p in path.parent.iterdir() if p.name.endswith(".tmp")] == []


def test_save_user_leaves_a_damaged_file_alone():
    p = settings.user_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("{oops")
    with pytest.raises(settings.SettingsError):
        settings.save_user({"model": "glm-5-3"})
    assert p.read_text() == "{oops"


def test_save_user_replaces_a_symlink_instead_of_writing_through_it(tmp_path):
    target = tmp_path / "elsewhere.json"
    target.write_text("{}")
    p = settings.user_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.symlink_to(target)
    settings.save_user({"model": "glm-5-3"})
    assert target.read_text() == "{}" and not p.is_symlink()


# ---------------------------------------------------------------- AGENTS.md

def _git(d: Path) -> Path:
    (d / ".git").mkdir(parents=True)
    return d


def test_instructions_order_and_headers(tmp_path, monkeypatch):
    repo = _git(tmp_path / "repo")
    sub = repo / "pkg" / "inner"
    sub.mkdir(parents=True)
    (repo / "AGENTS.md").write_text("outer rules")
    (sub / "AGENTS.md").write_text("inner rules")
    (tmp_path / "AGENTS.md").write_text("above the repo: ignored")
    user = cachesalt.config_dir() / "AGENTS.md"
    user.parent.mkdir(parents=True, exist_ok=True)
    user.write_text("user rules")
    got = instructions.load(sub)
    text = got.text
    assert text.index("user rules") < text.index("outer rules") < text.index("inner rules")
    assert "ignored" not in text
    assert f"# Instructions from {sub / 'AGENTS.md'}" in text
    assert got.loaded == [settings.display_path(user), "../../AGENTS.md", "AGENTS.md"]  # relative to the cwd
    assert instructions.find_project_root(sub) == repo.resolve()


def test_instructions_outside_git_only_cwd(tmp_path):
    d = tmp_path / "a" / "b"
    d.mkdir(parents=True)
    (tmp_path / "a" / "AGENTS.md").write_text("parent")
    (d / "AGENTS.md").write_text("here")
    got = instructions.load(d)
    assert "here" in got.text and "parent" not in got.text


def test_instructions_cap(tmp_path):
    (tmp_path / "AGENTS.md").write_text("x" * 500)
    got = instructions.load(tmp_path, max_chars=100)
    assert len(got.text) < 200 and "[instructions truncated: showed 100 of" in got.text
    assert got.warnings


def test_instructions_refuse_key_files_and_skip_unreadable(tmp_path, monkeypatch):
    key = tmp_path / "TINFOIL_API_KEY"
    key.write_text("tf-secret-in-file")
    d = tmp_path / "w"
    d.mkdir()
    (d / "AGENTS.md").symlink_to(key)
    got = instructions.load(d)
    assert got.text is None and "refused" in got.warnings[0]
    (d / "AGENTS.md").unlink()
    (d / "AGENTS.md").write_text("fine")
    os.chmod(d / "AGENTS.md", 0)
    try:
        if os.access(d / "AGENTS.md", os.R_OK):
            pytest.skip("running as root")
        got = instructions.load(d)
        assert got.text is None and got.warnings and "skipping" in got.warnings[0]
    finally:
        os.chmod(d / "AGENTS.md", 0o644)


def test_instructions_redact_loaded_keys(tmp_path, monkeypatch):
    monkeypatch.setenv("TINFOIL_API_KEY", FAKE_KEY)
    keyfile.load_api_key("TINFOIL_API_KEY")
    (tmp_path / "AGENTS.md").write_text(f"key is {FAKE_KEY}")
    assert FAKE_KEY not in instructions.load(tmp_path).text


def test_banner_names_instruction_files_and_agent_gets_them(env, capsys, monkeypatch):
    from shh_code import agent as agent_mod

    (env.project / "AGENTS.md").write_text("Always run make test.")
    seen = {}
    real = agent_mod.Agent.__init__

    def spy(self, *a, **k):
        seen.update(k)
        real(self, *a, **k)

    monkeypatch.setattr(agent_mod.Agent, "__init__", spy)
    env.use(PoolBackend(["ok"]))
    assert env.run("-p", "x") == 0
    assert "instructions: AGENTS.md" in capsys.readouterr().err
    assert "Always run make test." in seen["project_instructions"]

"""Phase 11 REPL commands: /model, /effort, /compact, /init and /help. Offline, through cli.main with the
scripted, cloneable backend from test_p11_cli_main."""
import json

from shh_code import settings
from shh_code.compaction import CompactResult
from test_p11_cli_main import PoolBackend, call, env  # noqa: F401  (env is a fixture)


def run_repl(env, *lines, backend=None, interactive=False, extra=()):
    b = env.use(backend or PoolBackend())
    code = env.run(*extra, lines=[*lines, "/exit"], interactive=interactive)
    return code, b


def test_help_lists_new_commands(env, capsys):
    run_repl(env, "/help")
    out = capsys.readouterr().out
    for cmd in ("/model", "/effort", "/compact", "/init"):
        assert cmd in out


def test_model_lists_models(env, capsys):
    run_repl(env, "/model")
    out = capsys.readouterr().out
    assert "* m-one  TDX  context 32K  attested" in out
    assert "  m-two  TDX  context 32K  not attested yet" in out


def test_model_switch_attests_records_and_saves(env, capsys):
    events = []
    code, b = run_repl(env, "/model m-two", "hello", backend=PoolBackend(["after switch"], events=events))
    assert code == 0
    out = capsys.readouterr().out
    assert ("attest", "m-two") in events
    assert "enclave: m-two.example" in out and "✓ cpu: ok" in out and "Switched to m-two." in out
    path = settings.user_path()
    assert f"Saved as your default in {settings.display_path(path)}." in out
    assert json.loads(path.read_text()) == {"model": "m-two"}
    # the session records the switch and continues on the new model
    from shh_code.sessions import SessionStore
    store = SessionStore(fsync=False)
    loaded = store.load(store.latest(str(env.project.resolve())).id, str(env.project.resolve()))
    assert loaded.meta.get("model") in ("m-one", "m-two")
    assert any(a.get("type") == "model_switch" and a.get("to") == "m-two" for a in loaded.audits)


def test_model_switch_session_only_does_not_save(env, capsys):
    run_repl(env, "/model m-two --session-only")
    out = capsys.readouterr().out
    assert "Switched to m-two." in out and "Not saved as your default (--session-only)." in out
    assert not settings.user_path().exists()


def test_model_switch_failure_stays(env, capsys):
    run_repl(env, "/model m-two", "/model", backend=PoolBackend(fail_models=("m-two",)))
    out, err = capsys.readouterr()
    assert "ATTESTATION FAILED" in err and "staying on m-one" in err
    assert "* m-one" in out and not settings.user_path().exists()


def test_model_unknown_and_same(env, capsys):
    run_repl(env, "/model gpt-x", "/model m-one", "/model a b")
    out = capsys.readouterr().out
    assert "not allowed" in out and "Already on m-one." in out and "usage: /model" in out


def test_model_save_notes_project_override(env, capsys):
    p = settings.project_path(env.project)
    p.parent.mkdir()
    p.write_text('{"model": "m-one"}')
    run_repl(env, "/model m-two")
    assert "sets model too and wins here" in capsys.readouterr().out


def test_effort_show_set_and_save(env, capsys):
    run_repl(env, "/effort", "/effort high", "/effort", "/effort turbo", "/effort default --session-only")
    out = capsys.readouterr().out
    assert "effort: the model's default" in out
    assert "Effort set to high." in out and "effort: high" in out
    assert "effort must be one of" in out
    assert "Effort back to the model's default." in out and "Not saved as your default" in out
    assert json.loads(settings.user_path().read_text()) == {"effort": "high"}


def test_effort_note_for_glm_off(env, capsys):
    run_repl(env, "/effort off --session-only", backend=PoolBackend(models=("glm-5-3",)))
    out = capsys.readouterr().out
    assert "can't turn reasoning off" in out


def test_effort_flag_reaches_agent(env, capsys):
    run_repl(env, "/effort", extra=("--effort", "medium"), backend=PoolBackend(models=("glm-5-3",)))
    out = capsys.readouterr().out
    assert "effort: medium (sent to glm-5-3 as reasoning_effort=high)" in out


def test_compact_prints_the_note(env, capsys, monkeypatch):
    from shh_code.agent import Agent

    got = []

    def fake(self, instructions=None, *, trigger="manual"):
        got.append(instructions)
        return CompactResult("done", 12000, 3000, "")

    monkeypatch.setattr(Agent, "compact", fake)
    run_repl(env, "/compact keep the API notes", "/compact")
    out = capsys.readouterr().out
    assert got == ["keep the API notes", None]
    assert "Compacted the conversation: 12K → 3K tokens of context." in out


def test_compact_skipped_note(env, capsys, monkeypatch):
    from shh_code.agent import Agent

    monkeypatch.setattr(Agent, "compact",
                        lambda self, instructions=None, **k: CompactResult("skipped", 10, None, "too short"))
    run_repl(env, "/compact")
    assert "Too short" in capsys.readouterr().out


def test_compactions_reach_the_recorder(env, monkeypatch):
    from shh_code import recorder

    seen = []
    monkeypatch.setattr(recorder.SessionRecorder, "record_compaction",
                        lambda self, agent, info: seen.append(info))
    from shh_code.agent import Agent

    def fake(self, instructions=None, *, trigger="manual"):
        self.on_compaction({"replaced": 2, "trigger": trigger})
        return CompactResult("done", 10, 5, "compacted")

    monkeypatch.setattr(Agent, "compact", fake)
    run_repl(env, "/compact")
    assert seen == [{"replaced": 2, "trigger": "manual"}]


def test_init_runs_a_turn_with_the_fixed_prompt(env, capsys):
    code, b = run_repl(env, "/init", backend=PoolBackend(["I would write it, but cannot here."]))
    prompt = b.sent[0][-1]["content"]
    assert "AGENTS.md" in prompt and str(env.project.resolve() / "AGENTS.md") in prompt
    assert "Write tool" in prompt and "build" in prompt


def test_init_asks_when_agents_md_exists(env, capsys):
    (env.project / "AGENTS.md").write_text("old")
    code, b = run_repl(env, "/init", "n", interactive=True)
    assert b.sent == [] and "Left AGENTS.md as it is." in capsys.readouterr().out
    code, b = run_repl(env, "/init", "y", interactive=True, backend=PoolBackend(["improved"]))
    assert "already an AGENTS.md" in b.sent[0][-1]["content"]


def test_init_write_is_permission_gated(env, capsys):
    target = str(env.project.resolve() / "AGENTS.md")
    b = PoolBackend([call("Write", file_path=target, content="# rules"), "ok"])
    run_repl(env, "/init", backend=b)
    assert not (env.project / "AGENTS.md").exists()  # no terminal and no --yes: denied

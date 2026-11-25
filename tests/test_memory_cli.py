"""Memory from the command line: the banner, '#' quick notes, /memory, --no-memory and the settings key, -p with
and without --yes, incognito (read-only, creates nothing), the system prompt staying the same with and without
memories, and `shh-code memory list|show|delete|export`. Offline, through cli.main."""
import json
import re

import pytest

from shh_code import cli, settings
from shh_code.cachesalt import config_dir
from shh_code.memory import MemoryStore
from shh_code.sessions import SessionStore, default_data_dir
from test_p11_cli_main import PoolBackend, call, env, files_under  # noqa: F401  (env is a fixture)


@pytest.fixture(autouse=True)
def _exit_at_the_end(env, monkeypatch):
    """REPL runs end with /exit after the given lines."""
    run = env.run

    def run_with_exit(*argv, lines=None, **kw):
        return run(*argv, lines=None if lines is None else [*lines, "/exit"], **kw)

    monkeypatch.setattr(env, "run", run_with_exit)


def store_for(env):
    return MemoryStore(SessionStore(fsync=False), str(env.project.resolve()), fsync=False)


def write_call(scope="project", title="Build with make", body="make all"):
    return call("MemoryWrite", scope=scope, title=title, body=body)


def test_banner_counts_memories(env, capsys):
    s = store_for(env)
    s.add("user", "u1", "", "user")
    s.add("project", "p1", "", "user")
    s.add("project", "p2", "", "user")
    env.use(PoolBackend(["hi"]))
    assert env.run("-p", "hello") == cli.EXIT_OK
    assert "memory: 1 user, 2 project" in capsys.readouterr().err


def test_system_prompt_is_the_same_with_and_without_memories(env):
    a = env.use(PoolBackend(["one"]))
    env.run("-p", "hello")
    e = store_for(env).add("project", "Release on Fridays", "", "user")
    b = env.use(PoolBackend(["two"]))
    env.run("-p", "hello")
    assert a.sent[0][0] == b.sent[0][0]
    assert "MemoryWrite" in a.sent[0][0]["content"]  # the tools are part of the prompt in this mode
    assert f"[{e.id}] Release on Fridays" in b.sent[0][1]["content"]
    assert "Release on Fridays" not in a.sent[0][1]["content"]


def test_oneshot_memory_write_is_denied_without_yes(env, capsys):
    env.use(PoolBackend([write_call(), "unused"]))
    assert env.run("-p", "remember the build") == cli.EXIT_DENIED
    assert store_for(env).all() == []
    assert "no terminal to ask the user on" in capsys.readouterr().err


def test_oneshot_memory_write_is_allowed_with_yes(env):
    env.use(PoolBackend([write_call(), "saved"]))
    assert env.run("-p", "remember the build", "--yes") == cli.EXIT_OK
    [e] = store_for(env).all()
    assert (e.title, e.body, e.scope, e.source) == ("Build with make", "make all", "project", "model")


def test_no_memory_flag_and_setting(env, capsys):
    store_for(env).add("user", "hidden", "", "user")
    b = env.use(PoolBackend(["x"]))
    env.run("--no-memory", lines=["# a note", "/memory", "hello"])
    out = capsys.readouterr().out
    assert re.search(r"memory +off \(--no-memory\)", out) and out.count("Memory is off in this run") == 2
    assert "Memory" not in b.sent[0][0]["content"] and "hidden" not in b.sent[0][1]["content"]
    settings.save_user({})
    settings.user_path().write_text(json.dumps({"memory": False}))
    env.use(PoolBackend(["y"]))
    env.run(lines=["hello"])
    assert re.search(r"memory +off \(settings.json\)", capsys.readouterr().out)
    assert [e.title for e in store_for(env).all()] == ["hidden"]


def test_bad_memory_setting_is_reported(env, capsys):
    settings.user_path().parent.mkdir(parents=True, exist_ok=True)
    settings.user_path().write_text(json.dumps({"memory": "yes"}))
    env.use(PoolBackend(["x"]))
    env.run("-p", "hi")
    assert "memory must be true or false" in capsys.readouterr().err


def test_quick_add_defaults_to_project_and_asks_on_a_terminal(env, capsys):
    env.use(PoolBackend())
    env.run(lines=["# tests run with pytest -q"])
    env.use(PoolBackend())
    env.run(lines=["# I prefer short answers", "u"], interactive=True)
    env.use(PoolBackend())
    env.run(lines=["# never mind", "x"], interactive=True)
    got = {e.title: e.scope for e in store_for(env).all()}
    assert got == {"tests run with pytest -q": "project", "I prefer short answers": "user"}
    assert all(e.source == "user" for e in store_for(env).all())
    out = capsys.readouterr().out
    assert "Saved memory" in out and "Not saved." in out


def test_quick_add_refuses_a_secret_without_echo(env, capsys):
    env.use(PoolBackend())
    env.run(lines=["# my key is sk-abcdefghijklmnopqrstuvwxyz123456"])
    out = capsys.readouterr().out
    assert "refused" in out and "sk-abcdefghijklmnopqrstuvwxyz123456" not in out.split("refused")[1]
    assert store_for(env).all() == []


def test_memory_commands(env, capsys):
    env.use(PoolBackend(["first reply"]))
    lines = ["hello", "/memory add --user Uses fish shell", "/memory add Deploys with make ship", "/memory"]
    env.run(lines=lines)
    s = store_for(env)
    by_title = {e.title: e for e in s.all()}
    user, proj = by_title["Uses fish shell"], by_title["Deploys with make ship"]
    assert user.scope == "user" and proj.scope == "project"
    out = capsys.readouterr().out
    assert "Saved memories (2;" in out and user.id in out and proj.id in out
    env.use(PoolBackend())
    env.run(lines=[f"/memory show {proj.id}", f"/memory edit {proj.id}", "Deploys with make release",
                   "line one", "line two", ".", f"/memory delete {user.id}", "/memory show nothere", "/audit"])
    out = capsys.readouterr().out
    assert "Deploys with make ship" in out and "Updated memory" in out and "Deleted memory" in out
    assert "no memory with id 'nothere'" in out
    edited = store_for(env).get(proj.id)
    assert (edited.title, edited.body, edited.rev) == ("Deploys with make release", "line one\nline two", 2)
    assert [e.id for e in store_for(env).all()] == [proj.id]
    # the session log of the first run recorded both adds
    keys = SessionStore(fsync=False)
    project = str(env.project.resolve())
    sessions = keys.list_sessions(project)
    audits = [a for info in sessions for a in keys.load(info.id, project).audits if a.get("type") == "memory"]
    assert {(a["action"], a["id"]) for a in audits} >= {("add", user.id), ("add", proj.id)}


def test_edit_keeps_what_is_not_retyped(env):
    e = store_for(env).add("project", "Title stays", "body stays", "user")
    env.use(PoolBackend())
    env.run(lines=[f"/memory edit {e.id}", "", "."])
    got = store_for(env).get(e.id)
    assert (got.title, got.body, got.rev) == ("Title stays", "body stays", 1)


def test_incognito_reads_memory_and_refuses_changes(env, capsys):
    e = store_for(env).add("user", "Visible in incognito", "", "user")
    b = env.use(PoolBackend([write_call(), "fine"]))
    env.run("--incognito", lines=["# a note", "/memory add x", f"/memory delete {e.id}", f"/memory edit {e.id}",
                                  "/memory", "please save"])
    out = capsys.readouterr().out
    assert re.search(r"memory +1 user · 0 project \(read-only\)", out)
    assert out.count("memory is read-only in an incognito run") >= 4
    assert "Not saved: memory is read-only" in out and "incognito: memory" not in out  # one colon, not two
    assert "Visible in incognito" in b.sent[0][1]["content"]
    assert "MemoryRead" in b.sent[0][0]["content"] and "MemoryWrite" not in b.sent[0][0]["content"]
    assert [x.title for x in store_for(env).all()] == ["Visible in incognito"]


def test_incognito_creates_nothing(env):
    env.use(PoolBackend(["hi", "ok"]))
    env.run("--incognito", lines=["# note", "/memory add x", "/memory", "hello"])
    assert files_under(default_data_dir().parent) == []
    assert files_under(config_dir()) == []


# ---------------------------------------------------------------- shh-code memory ...

def test_memory_subcommands(env, capsys):
    s = store_for(env)
    a = s.add("user", "Prefers tea", "green, no sugar", "user")
    b = s.add("project", "Uses ruff", "ruff check .", "model")
    assert env.run("memory", "list") == 0
    out = capsys.readouterr().out
    assert a.id in out and b.id in out and "Prefers tea" in out
    assert env.run("memory", "show", b.id) == 0
    assert "ruff check ." in capsys.readouterr().out
    assert env.run("memory", "export") == 0
    data = json.loads(capsys.readouterr().out)
    assert data["user"][0]["body"] == "green, no sugar" and data["project"][0]["id"] == b.id
    assert env.run("memory", "delete", a.id) == cli.EXIT_USAGE  # no terminal, no -y
    assert "needs -y" in capsys.readouterr().err
    assert env.run("memory", "delete", a.id, "-y") == 0
    assert [e.id for e in store_for(env).all()] == [b.id]
    assert env.run("memory", "show", "deadbeef") == cli.EXIT_USAGE


def test_memory_export_has_no_file_option(env):
    with pytest.raises(SystemExit):
        env.run("memory", "export", "--output", "x.json")


def test_help_mentions_memory(env, capsys):
    env.use(PoolBackend())
    env.run(lines=["/help"])
    out = capsys.readouterr().out
    assert "/memory" in out and "# TEXT" in out


# ---------------------------------------------------------------- review follow-ups

def run_recording(env, monkeypatch, lines, *argv, interactive=True):
    """A REPL run whose input() prompts are kept."""
    prompts = []
    it = iter([*lines, "/exit"])

    def fake_input(prompt=""):
        prompts.append(prompt)
        return next(it)

    monkeypatch.setattr("builtins.input", fake_input)
    env.run(*argv, interactive=interactive)
    return prompts


def test_stored_control_characters_never_reach_the_terminal(env, capsys, monkeypatch):
    from shh_code.memory import MemoryEntry
    s = store_for(env)
    # written past the guard, as an older or tampered-with-but-validly-encrypted store might hold it
    s.modify("project", lambda es: es.append(MemoryEntry("0badc0de", "project", "evil \x1b[2J\u202etitle",
                                                         "body \x1b]0;x\x07", "2026-10-07T00:00:00Z",
                                                         "2026-10-07T00:00:00Z", "user")))
    env.use(PoolBackend())
    prompts = run_recording(env, monkeypatch, ["/memory", "/memory show 0badc0de", "/memory delete 0badc0de", "n"])
    out = capsys.readouterr().out
    assert "\x1b[2J" not in out and "\u202e" not in out and "\x07" not in out
    delete_prompt = next(p for p in prompts if p.startswith("Delete memory"))
    assert "\x1b" not in delete_prompt and "\u202e" not in delete_prompt and "\\x1b" in delete_prompt
    capsys.readouterr()
    monkeypatch.setattr("builtins.input", lambda prompt="": prompts.append(prompt) or "n")
    env.run("memory", "delete", "0badc0de", interactive=True)
    assert "\x1b" not in prompts[-1] and "\\x1b" in prompts[-1]
    assert "\x1b[2J" not in capsys.readouterr().out


def test_memory_edit_refuses_a_secret(env, capsys):
    e = store_for(env).add("project", "Title", "body", "user")
    env.use(PoolBackend())
    env.run(lines=[f"/memory edit {e.id}", "", "token sk-abcdefghijklmnopqrstuvwxyz123456", "."])
    out = capsys.readouterr().out
    assert "refused" in out and "sk-abcdefghijklmnopqrstuvwxyz123456" not in out.split("refused")[1]
    assert store_for(env).get(e.id).rev == 1


@pytest.mark.parametrize("tool", ["MemoryUpdate", "MemoryDelete"])
def test_oneshot_update_and_delete_are_denied_without_yes(env, tool):
    e = store_for(env).add("project", "Keep me", "as is", "user")
    args = {"id": e.id, "body": "changed"} if tool == "MemoryUpdate" else {"id": e.id}
    env.use(PoolBackend([call(tool, **args), "unused"]))
    assert env.run("-p", "change it") == cli.EXIT_DENIED
    got = store_for(env).get(e.id)
    assert (got.body, got.rev) == ("as is", 1)


def test_incognito_with_an_existing_store_adds_no_lock_file(env):
    s = store_for(env)
    s.add("user", "u", "", "user")
    s.add("project", "p", "", "user")
    for lock in s.base_dir.glob(".*.lock"):
        lock.unlink()
    before = sorted(p.name for p in s.base_dir.iterdir())
    env.use(PoolBackend(["hi"]))
    env.run("--incognito", lines=["# note", "/memory", "hello"])
    assert sorted(p.name for p in s.base_dir.iterdir()) == before


def test_off_message_gives_the_real_reason(env, capsys, monkeypatch):
    from shh_code.memory import MemoryStore as MS
    env.use(PoolBackend())
    env.run("--no-memory", lines=["# x"])
    assert "Memory is off in this run: --no-memory was given." in capsys.readouterr().out
    monkeypatch.setattr(MS, "counts", lambda self: (_ for _ in ()).throw(OSError("disk on fire")))
    env.use(PoolBackend())
    env.run(lines=["/memory"])
    out = capsys.readouterr().out
    assert "the saved memories could not be read" in out


def test_file_tools_refuse_the_memory_directory(env):
    from shh_code.keyfile import is_key_file
    s = store_for(env)
    s.add("user", "u", "", "user")
    assert is_key_file(s.path("user")) and is_key_file(s.base_dir / "anything")
    assert not is_key_file(env.project / "notes.vcm")


def test_ctrl_c_at_the_scope_question_saves_nothing(env, capsys, monkeypatch):
    answers = iter(["# a note", KeyboardInterrupt, "/exit"])

    def fake_input(prompt=""):
        a = next(answers)
        if a is KeyboardInterrupt:
            raise KeyboardInterrupt
        return a

    env.use(PoolBackend())
    monkeypatch.setattr("builtins.input", fake_input)
    assert env.run(interactive=True) == cli.EXIT_OK
    assert "Not saved." in capsys.readouterr().out and store_for(env).all() == []

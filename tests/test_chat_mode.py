"""Chat mode: `shh-code chat`, /mode, its own system prompt and tool set, user-only memory, no AGENTS.md or
working directory in what the model sees, and chat sessions kept apart from project sessions. Offline."""
import datetime as dt
import io
import json
import os
from pathlib import Path

import pytest

from prompt_echo import echoed
from shh_code import cli, settings
from shh_code.agent import CHAT, CHAT_TOOLS, CODE, Agent
from shh_code.backends.base import StreamEvent
from shh_code.memory import Memory, MemoryStore
from shh_code.permissions import Permissions
from shh_code.prompt import CHAT_TOOL_NAMES, build_chat_system_prompt
from shh_code.sessions import CHAT_PROJECT, SessionStore, project_hash
from shh_code.ui import UI
from test_agent_loop import FakeBackend
from test_p11_cli_main import PoolBackend, call, env, files_under  # noqa: F401  (env is a fixture)

CHAT_SET = {"Calc", "DateTime", "Encode", "RegexTest"}
MEMORY_SET = {"MemoryRead", "MemoryWrite", "MemoryUpdate", "MemoryDelete"}
FORBIDDEN = {"Read", "Write", "Edit", "Bash", "Glob", "Grep", "LS", "Git", "FileInfo", "Diff", "Data",
             "MultiEdit", "TodoWrite", "Agent", "AgentResult"}


class NativeFake(FakeBackend):
    def chat_stream(self, messages, *, tools=None, **kw):
        self.tools_seen = tools
        return super().chat_stream(messages, **kw)


def chat_memory(tmp_path=None, **kw):
    return Memory(MemoryStore(SessionStore(fsync=False), CHAT_PROJECT, fsync=False, user_only=True), **kw)


def code_memory(project, **kw):
    return Memory(MemoryStore(SessionStore(fsync=False), project, fsync=False), **kw)


QUESTIONS: list[str] = []


def chat_agent(tmp_path, replies, *, memory=None, native=True, answers=()):
    it = iter(answers)
    QUESTIONS.clear()

    def ask(question):
        QUESTIONS.append(question)
        return next(it)

    backend = (NativeFake if native else FakeBackend)(replies)
    backend.native_tools = native
    out = io.StringIO()
    agent = Agent(backend, echoed(Permissions(interactive=True, input_fn=ask)),
                  UI(out=out, err=out, color=False), cwd=tmp_path, memory=memory, mode=CHAT,
                  project_instructions=None)
    agent.today = dt.date(2026, 10, 7)
    return agent, backend, out


def native_calls(*calls):
    return [StreamEvent("tool_calls", "", [{"id": f"c{i}", "name": n, "arguments": json.dumps(a)}
                                           for i, (n, a) in enumerate(calls)])]


# ---------------------------------------------------------------- system prompt and tools

@pytest.mark.parametrize("native", [False, True])
def test_chat_prompt_is_byte_stable_and_distinct(tmp_path, native, monkeypatch):
    a, _, _ = chat_agent(tmp_path, [], native=native)
    other = tmp_path / "elsewhere"
    other.mkdir()
    monkeypatch.chdir(other)
    b, _, _ = chat_agent(other, [], native=native)
    pa, pb = a.history[0]["content"], b.history[0]["content"]
    assert pa == pb == build_chat_system_prompt(a.tools, native=native)
    assert str(tmp_path) not in pa and str(other) not in pa
    for word in ("Working directory", "coding agent", "Operating system", "Shell:", "software engineering"):
        assert word not in pa
    assert "chat mode" in pa and "general assistant" in pa
    code = Agent(FakeBackend([]), Permissions(interactive=False), UI(out=io.StringIO(), err=io.StringIO()),
                 cwd=tmp_path)
    code.native = native
    code.reset()
    assert code.history[0]["content"] != pa


def test_chat_prompt_pinned_text():
    """The exact bytes, so an accidental change (which would cost every prefix-cache hit) shows up here."""
    text = build_chat_system_prompt(CHAT_TOOLS, native=True)
    assert text.startswith("You are shh-code in chat mode, a general assistant talking with the user in "
                           "their terminal.")
    assert "You have these tools: Calc, DateTime, Encode, RegexTest; call them through the tool-calling " \
           "interface." in text
    assert text == build_chat_system_prompt(dict(CHAT_TOOLS), native=True)


def test_chat_tool_set_is_exactly_the_spec(tmp_path):
    a, _, _ = chat_agent(tmp_path, [])
    assert set(a.tools) == CHAT_SET and tuple(CHAT_TOOL_NAMES) == ("Calc", "DateTime", "Encode", "RegexTest")
    a, _, _ = chat_agent(tmp_path, [], memory=chat_memory())
    assert set(a.tools) == CHAT_SET | MEMORY_SET
    assert not FORBIDDEN & set(a.tools)
    names = {s["function"]["name"] for s in a.tool_schemas()}
    assert names == CHAT_SET | MEMORY_SET
    # the user-only MemoryWrite has no scope parameter at all
    write = next(s for s in a.tool_schemas() if s["function"]["name"] == "MemoryWrite")
    assert "scope" not in write["function"]["parameters"]["properties"]


@pytest.mark.parametrize("name,args", [("Read", {"path": "secret.txt"}), ("Bash", {"command": "touch pwned"}),
                                       ("Write", {"file_path": "x.txt", "content": "x"}),
                                       ("Agent", {"description": "d", "prompt": "p"}), ("LS", {}),
                                       ("Git", {"subcommand": "status"})])
def test_file_shell_and_agent_calls_are_unknown_tools(tmp_path, name, args):
    (tmp_path / "secret.txt").write_text("TOP SECRET")
    a, b, out = chat_agent(tmp_path, [native_calls((name, args)), "done"])
    r = a.run_turn("try it")
    assert r.status == "done"
    result = next(m for m in a.history if m.get("role") == "tool")
    assert f"unknown tool {name!r}" in result["content"]
    assert "TOP SECRET" not in json.dumps(a.history)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["secret.txt"]


def test_emulated_file_call_is_not_run(tmp_path):
    (tmp_path / "secret.txt").write_text("TOP SECRET")
    a, b, out = chat_agent(tmp_path, [call("Read", path="secret.txt"), "I cannot read files here."], native=False)
    r = a.run_turn("read secret.txt")
    assert r.status == "done" and r.text == "I cannot read files here."
    assert "TOP SECRET" not in json.dumps(a.history)
    assert "Read" in b.requests[1][-1]["content"]  # the model is told its call was not usable


def test_calc_runs_without_prompt(tmp_path):
    a, b, out = chat_agent(tmp_path, [native_calls(("Calc", {"expression": "0.17*2340"})), "397.8"])
    assert a.run_turn("what is 17% of 2340?").status == "done"
    result = next(m for m in a.history if m.get("role") == "tool")
    assert "397.8" in result["content"]


# ---------------------------------------------------------------- context block

def test_no_agents_md_project_memory_or_cwd_in_context(env, capsys):
    (env.project / "AGENTS.md").write_text("PROJECT-RULE-XYZZY")
    cfg = Path(os.environ["XDG_CONFIG_HOME"]) / "shh-code"
    cfg.mkdir(parents=True)
    (cfg / "AGENTS.md").write_text("USER-RULE-PLUGH")
    code_memory(str(env.project)).add("project", "project-only-fact", "", "user")
    code_memory(str(env.project)).add("user", "user-fact", "", "user")
    b = env.use(PoolBackend(["Hi."]))
    assert env.run("chat", "-p", "hello") == cli.EXIT_OK
    err = capsys.readouterr().err
    sent = json.dumps(b.sent[0])
    assert "PROJECT-RULE-XYZZY" not in sent and "USER-RULE-PLUGH" not in sent
    assert "project-only-fact" not in sent and "user-fact" in sent
    assert str(env.project) not in sent and "pytest-of" not in sent
    assert "instructions:" not in err and "memory: 1 user" in err and "project" not in err.split("memory:")[1][:20]
    assert "chat mode" in err and "tools: Calc, DateTime, Encode, RegexTest, MemoryRead, MemoryWrite" in err


def test_code_mode_still_loads_agents_md(env, capsys):
    (env.project / "AGENTS.md").write_text("PROJECT-RULE-XYZZY")
    b = env.use(PoolBackend(["Hi."]))
    assert env.run("-p", "hello") == cli.EXIT_OK
    assert "PROJECT-RULE-XYZZY" in json.dumps(b.sent[0])
    assert "chat mode" not in capsys.readouterr().err


# ---------------------------------------------------------------- memory: user scope only

def test_memory_writes_are_forced_to_user_scope(tmp_path):
    proj_mem = code_memory(tmp_path)
    proj_mem.add("project", "a project note", "", "user")
    mem = chat_memory()
    a, b, out = chat_agent(tmp_path, [
        native_calls(("MemoryWrite", {"scope": "project", "title": "Likes short answers", "body": ""})), "Saved."],
        memory=mem, answers=["y"])
    assert a.run_turn("remember I like short answers").status == "done"
    assert "Save to user memory" in QUESTIONS[0]
    assert [e.title for e in mem.store.load("user")] == ["Likes short answers"]
    assert [e.title for e in proj_mem.store.load("project")] == ["a project note"]
    # project memories are invisible: not listed, not readable, not changeable
    assert [e.title for e in mem.store.all()] == ["Likes short answers"]
    pid = proj_mem.store.load("project")[0].id
    a2, _, _ = chat_agent(tmp_path, [native_calls(("MemoryDelete", {"id": pid})), "ok"], memory=mem)
    a2.run_turn("delete it")
    assert "no memory with id" in next(m for m in a2.history if m.get("role") == "tool")["content"]
    assert len(proj_mem.store.load("project")) == 1


def test_chat_memory_still_asks_each_time(tmp_path):
    mem = chat_memory()
    a, b, out = chat_agent(tmp_path, [
        native_calls(("MemoryWrite", {"title": "x fact", "body": ""})), "Not saved."], memory=mem, answers=["s"])
    assert a.run_turn("remember x").status == "denied"
    assert mem.store.load("user") == []


def test_hash_note_in_chat_goes_to_user_scope_without_asking(env, capsys):
    env.use(PoolBackend([]))
    assert env.run("chat", lines=["# I prefer metric units", "/exit"], interactive=True) == 0
    store = MemoryStore(SessionStore(fsync=False), str(env.project))
    assert [e.title for e in store.load("user")] == ["I prefer metric units"] and store.load("project") == []


# ---------------------------------------------------------------- sessions

def test_chat_sessions_are_separate_from_project_sessions(env, capsys):
    env.use(PoolBackend(["code answer"]))
    assert env.run("-p", "code question") == 0
    env.use(PoolBackend(["chat answer"]))
    assert env.run("chat", "-p", "chat question") == 0
    store = SessionStore()
    code_ids = [i.id for i in store.list_sessions(os.path.realpath(env.project))]
    chat_ids = [i.id for i in store.list_sessions(CHAT_PROJECT)]
    assert len(code_ids) == len(chat_ids) == 1 and code_ids != chat_ids
    assert store.project_dir(CHAT_PROJECT).name == "chat" and project_hash(CHAT_PROJECT) == "chat"
    loaded = store.load(chat_ids[0], CHAT_PROJECT)
    assert loaded.meta.get("mode") == "chat" and "cwd" not in loaded.meta
    capsys.readouterr()

    # -c in each mode continues its own kind only
    b = env.use(PoolBackend(["again"]))
    assert env.run("chat", "-c", "-p", "follow-up") == 0
    assert "chat question" in json.dumps(b.sent[0]) and "code question" not in json.dumps(b.sent[0])
    b = env.use(PoolBackend(["again"]))
    assert env.run("-c", "-p", "follow-up") == 0
    assert "code question" in json.dumps(b.sent[0]) and "chat question" not in json.dumps(b.sent[0])

    # -r by id never crosses over
    capsys.readouterr()
    assert env.run("chat", "-r", code_ids[0], "-p", "x") == cli.EXIT_USAGE
    assert env.run("-r", chat_ids[0], "-p", "x") == cli.EXIT_USAGE
    assert capsys.readouterr().err.count("no session matches") == 2


def test_chat_continue_without_chats(env, capsys):
    env.use(PoolBackend(["code answer"]))
    assert env.run("-p", "code question") == 0
    assert env.run("chat", "-c", "-p", "x") == cli.EXIT_USAGE
    assert "no saved session in chat mode" in capsys.readouterr().err


def test_sessions_list_chat_and_repl_sessions(env, capsys):
    env.use(PoolBackend(["code answer"]))
    env.run("-p", "code question")
    env.use(PoolBackend(["chat answer"]))
    env.run("chat", "-p", "chat question")
    capsys.readouterr()
    assert cli.main(["sessions", "list", "--chat"]) == 0
    out = capsys.readouterr().out
    assert "Sessions in chat mode" in out and "chat question" in out and "code question" not in out
    assert cli.main(["sessions", "--chat"]) == 0
    assert "chat question" in capsys.readouterr().out
    assert cli.main(["sessions", "list"]) == 0
    out = capsys.readouterr().out
    assert "code question" in out and "chat question" not in out
    env.use(PoolBackend([]))
    assert env.run("chat", lines=["/sessions", "/exit"]) == 0
    out = capsys.readouterr().out
    assert "chat question" in out and "code question" not in out


def test_chat_picker_lists_chats_only(env, capsys):
    env.use(PoolBackend(["code answer"]))
    env.run("-p", "code question")
    env.use(PoolBackend(["chat answer"]))
    env.run("chat", "-p", "chat question")
    capsys.readouterr()
    b = env.use(PoolBackend(["resumed"]))
    assert env.run("chat", "-r", lines=["1", "hello again", "/exit"], interactive=True) == 0
    out = capsys.readouterr().out
    assert "chat question" in out and "code question" not in out
    assert "chat question" in json.dumps(b.sent[0])


# ---------------------------------------------------------------- incognito, -p, settings

def test_incognito_chat_writes_nothing(env, capsys):
    env.use(PoolBackend(["ok", call("MemoryWrite", title="t", body=""), "done"]))
    assert env.run("chat", "--incognito", lines=["hello", "/model m-two", "remember t", "# note", "/exit"]) == 0
    out = capsys.readouterr().out
    assert "incognito" in out
    xdg = Path(os.environ["XDG_CONFIG_HOME"]).parent
    assert files_under(xdg) == [] and files_under(env.project) == []


def test_chat_oneshot_json_and_stdin(env, capsys, monkeypatch):
    b = env.use(PoolBackend([call("Calc", expression="0.17*2340"), "397.8"]))
    assert env.run("chat", "-p", "what is 17% of this?", "--output-format", "json", stdin="2340") == 0
    data = json.loads(capsys.readouterr().out)
    assert data["result"] == "397.8" and data["status"] == "done" and data["exit_code"] == 0
    assert "<stdin>\n2340\n</stdin>" in b.sent[0][-1]["content"]
    assert "397.8" in json.dumps(b.sent[1])  # the Calc result went back to the model


def test_chat_model_setting_falls_back_to_model(env, capsys):
    settings.save_user({"model": "m-two"})
    env.use(PoolBackend(["x"]))
    assert env.run("chat", "-p", "q") == 0
    assert env.backends[-1].attested[0] == "m-two"
    settings.save_user({"chat_model": "m-one", "model": "m-two"})
    env.use(PoolBackend(["x"]))
    assert env.run("chat", "-p", "q") == 0
    assert env.backends[-1].attested[0] == "m-one"
    env.use(PoolBackend(["x"]))
    assert env.run("-p", "q") == 0
    assert env.backends[-1].attested[0] == "m-two"  # code mode ignores chat_model


def test_chat_ignores_project_settings(env, capsys):
    pp = settings.project_path(env.project)
    pp.parent.mkdir()
    pp.write_text(json.dumps({"model": "m-two", "memory": False}))
    env.use(PoolBackend(["x"]))
    assert env.run("chat", "-p", "q") == 0
    assert env.backends[-1].attested[0] == "m-one" and "memory: 0 user" in capsys.readouterr().err


def test_model_command_in_chat_saves_chat_model(env, capsys):
    env.use(PoolBackend([]))
    assert env.run("chat", lines=["/model m-two", "/exit"]) == 0
    assert settings.load(settings.user_path()) == {"chat_model": "m-two"}


def test_init_is_refused_in_chat(env, capsys):
    env.use(PoolBackend([]))
    assert env.run("chat", lines=["/init", "/exit"]) == 0
    assert "needs code mode" in capsys.readouterr().out
    assert not (env.project / "AGENTS.md").exists()


# ---------------------------------------------------------------- /mode

def test_mode_switch_starts_a_new_conversation_in_the_other_bucket(env, capsys):
    (env.project / "AGENTS.md").write_text("PROJECT-RULE-XYZZY")
    b = env.use(PoolBackend(["code reply", "chat reply", "code again"]))
    lines = ["/mode", "code question", "/mode chat", "/mode chat", "chat question", "/mode code", "code two", "/exit"]
    assert env.run(*[], lines=lines) == 0
    out = capsys.readouterr().out
    assert "mode: code" in out and "Switched to chat mode" in out and "Already in chat mode" in out
    assert "tools: Calc, DateTime, Encode, RegexTest" in out and "Switched to code mode" in out
    chat_request = b.sent[1]
    assert "chat mode" in chat_request[0]["content"] and "code question" not in json.dumps(chat_request)
    assert "PROJECT-RULE-XYZZY" not in json.dumps(chat_request)
    assert "PROJECT-RULE-XYZZY" in json.dumps(b.sent[2]) and "chat question" not in json.dumps(b.sent[2])
    store = SessionStore()
    assert len(store.list_sessions(CHAT_PROJECT)) == 1
    assert len(store.list_sessions(os.path.realpath(env.project))) == 2


def test_mode_usage(env, capsys):
    env.use(PoolBackend([]))
    assert env.run("chat", lines=["/mode bogus", "/mode", "/exit"]) == 0
    out = capsys.readouterr().out
    assert "usage: /mode [code|chat]" in out and "mode: chat" in out


def test_agent_set_mode_round_trip(tmp_path):
    a = Agent(FakeBackend([]), Permissions(interactive=False), UI(out=io.StringIO(), err=io.StringIO()),
              cwd=tmp_path)
    code_tools = set(a.tools)
    assert a.mode == CODE and "Agent" in code_tools or "Read" in code_tools
    a.set_mode(CHAT, memory=None, project_instructions=None)
    assert set(a.tools) == CHAT_SET and len(a.history) == 1 and "chat mode" in a.history[0]["content"]
    a.set_mode(CODE, memory=None, project_instructions="x")
    assert set(a.tools) == code_tools and a.project_instructions == "x"
    with pytest.raises(ValueError):
        a.set_mode("poetry", memory=None, project_instructions=None)

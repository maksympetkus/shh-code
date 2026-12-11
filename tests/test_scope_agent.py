"""The outside-path question in the agent loop: [y]es once / [n]o, another way / [s]top / [a]lways for the directory, the exact real
path in the question, no answer from --yes or --allow-bash, denial without a terminal (-p), refusal of sensitive
paths without a question, one question per path in a batch, and sub-agents sharing the same scope and prompt."""
import os
from pathlib import Path

import pytest

from prompt_echo import echoed
from shh_code.permissions import Permissions
from shh_code.scope import Scope
from test_agent_loop import call, make_agent
from test_p11_cli_main import PoolBackend, env  # noqa: F401 - env is a fixture
from test_subagents import emu, make, tc


@pytest.fixture
def dirs(tmp_path):
    proj, out = tmp_path / "proj", tmp_path / "out"
    proj.mkdir()
    (out / "deeper").mkdir(parents=True)
    (proj / "in.txt").write_text("inside\n")
    (out / "a.txt").write_text("OUT-A\n")
    (out / "b.txt").write_text("OUT-B\n")
    (out / "deeper" / "c.txt").write_text("OUT-C\n")
    return proj, out


def asking(answers):
    """input_fn answering from a list, recording each question."""
    asked = []
    it = iter(answers)

    def fn(q):
        asked.append(q)
        return next(it)
    return fn, asked


def agent_with(proj, replies, answers=(), **perm):
    fn, asked = asking(answers)
    agent, backend, out, err = make_agent(proj, replies)
    agent.permissions.input_fn = fn
    echoed(agent.permissions)  # the detail written before each question is part of what the test reads
    for k, v in perm.items():
        setattr(agent.permissions, k, v)
    return agent, backend, out, err, asked


def results(backend, n):
    return backend.requests[n][-1]["content"]


def test_yes_once_shows_the_real_path_and_covers_only_that_call(dirs):
    proj, out = dirs
    (proj / "link.txt").symlink_to(out / "a.txt")
    replies = [call("Read", path="link.txt"), call("Read", path="link.txt"), "done"]
    agent, backend, _out, _err, asked = agent_with(proj, replies, ["y", "n"])
    agent.run_turn("read it")
    assert len(asked) == 2  # asked again for the second call: "yes" was for one call only
    q = asked[0]
    assert str((out / "a.txt").resolve()) in q and "outside the directories" in q
    assert q.endswith(f"\n  {out.resolve()}\nAllow? [y]es once / [n]o, another way / [s]top / [a]lways for this directory this session: ")
    assert "OUT-A" in results(backend, 1)
    assert not agent.scope.contains(str(out.resolve()))


def test_always_adds_the_directory_for_the_session(dirs):
    proj, out = dirs
    replies = [call("Read", path="../out/a.txt"), call("Read", path="../out/deeper/c.txt") + call("Glob", pattern="*",
                                                                                                 path="../out"),
               "done"]
    agent, backend, _o, _e, asked = agent_with(proj, replies, ["a"])
    r = agent.run_turn("read them")
    assert r.status == "done" and len(asked) == 1
    assert agent.scope.allows(str(out.resolve())) and not agent.scope.contains(str(out.resolve()))
    assert not agent.scope.allows(str(out.resolve()), write=True)  # a read "always" is for reading
    second = results(backend, 2)
    assert "OUT-C" in second and "b.txt" in second


def test_always_for_a_file_adds_its_directory_and_for_a_directory_the_directory(dirs):
    proj, out = dirs
    agent, backend, _o, _e, asked = agent_with(proj, [call("LS", path="../out/deeper"), "done"], ["a"])
    agent.run_turn("list")
    assert asked[0].endswith(f"\n  {(out / 'deeper').resolve()}\nAllow? [y]es once / [n]o, another way / [s]top / [a]lways for this "
                             "directory this session: ")
    assert agent.scope.allows(str(out / "deeper" / "c.txt")) and not agent.scope.allows(str(out / "a.txt"))


def test_no_denies_and_ends_the_turn(dirs):
    proj, out = dirs
    replies = [call("Read", path="../out/a.txt") + call("Read", path="in.txt"), "never"]
    agent, backend, outio, errio, asked = agent_with(proj, replies, ["s"])
    agent.run_turn("read it")
    assert len(asked) == 1 and len(backend.requests) == 1  # the turn ended after the denial
    assert "permission denied by the user" in (outio.getvalue() + errio.getvalue())


@pytest.mark.parametrize("flags", [{}, {"auto_yes": True}, {"allow_bash": True}, {"auto_yes": True, "allow_bash": True}])
def test_without_a_terminal_it_is_denied_whatever_the_flags(dirs, flags):
    proj, out = dirs
    replies = [call("Write", path="../out/new.txt", content="x"), "never"]
    agent, backend, outio, errio, asked = agent_with(proj, replies, [], interactive=False, **flags)
    agent.run_turn("write it")
    assert asked == [] and not (out / "new.txt").exists()
    assert "no terminal to ask the user on" in (outio.getvalue() + errio.getvalue()) and "--add-dir" in (outio.getvalue() + errio.getvalue())


def test_yes_flag_does_not_answer_the_path_question_at_a_terminal(dirs):
    proj, out = dirs
    replies = [call("Write", path="../out/new.txt", content="hello"), "done"]
    agent, backend, _o, _e, asked = agent_with(proj, replies, ["y"], auto_yes=True)
    agent.run_turn("write it")
    assert len(asked) == 1 and "wants to write" in asked[0]  # the Write itself was covered by --yes
    assert (out / "new.txt").read_text() == "hello"


def test_always_refused_is_not_asked_and_says_so(dirs):
    proj, _ = dirs
    home = Path(os.environ["HOME"])
    (home / ".ssh").mkdir()
    (home / ".ssh" / "id_ed25519").write_text("PRIVATE\n")
    replies = [call("Read", path=str(home / ".ssh" / "id_ed25519")) + call("Read", path="in.txt"), "done"]
    agent, backend, outio, errio, asked = agent_with(proj, replies, [])
    r = agent.run_turn("read the key")
    assert asked == [] and r.status == "done"
    res = results(backend, 1)
    assert "always-refused sensitive path" in res and "PRIVATE" not in res and "inside" in res
    assert "is an always-refused sensitive path (SSH keys and config); it cannot be approved" in (outio.getvalue() + errio.getvalue())


def test_refused_even_after_always_for_its_parent(dirs):
    proj, _ = dirs
    home = Path(os.environ["HOME"])
    (home / ".ssh").mkdir()
    (home / ".ssh" / "config").write_text("Host x\n")
    (home / "notes.txt").write_text("NOTES\n")
    replies = [call("Read", path=str(home / "notes.txt")), call("Read", path=str(home / ".ssh" / "config")), "done"]
    agent, backend, _o, _e, asked = agent_with(proj, replies, ["a"])
    agent.run_turn("go")
    assert len(asked) == 1 and agent.scope.allows(str(home))
    assert "always-refused" in results(backend, 2) and "Host x" not in results(backend, 2)


def test_each_path_of_a_batch_is_checked(dirs):
    """Read-only calls of one reply run together, but one naming a path outside waits for its own question."""
    proj, out = dirs
    replies = [call("Read", path="in.txt") + call("Read", path="../out/a.txt") + call("Read", path="../out/b.txt")
               + call("Diff", path="in.txt", other_path="../out/deeper/c.txt"), "done"]
    agent, backend, _o, _e, asked = agent_with(proj, replies, ["y", "y", "y"])
    agent.run_turn("go")
    assert len(asked) == 3
    assert [str(p.resolve()) in q for p, q in zip([out / "a.txt", out / "b.txt", out / "deeper" / "c.txt"], asked, strict=True)] \
        == [True, True, True]
    res = results(backend, 1)
    assert "inside" in res and "OUT-A" in res and "OUT-B" in res and "OUT-C" in res


def test_scope_is_shared_through_permissions(dirs):
    proj, out = dirs
    sc = Scope([proj, out])
    perms = Permissions(interactive=False, scope=sc)
    from shh_code.agent import Agent
    from test_agent_loop import FakeBackend

    agent = Agent(FakeBackend([call("Read", path="../out/a.txt"), "done"]), perms, cwd=proj)
    assert agent.scope is sc
    agent.run_turn("go")
    assert "OUT-A" in agent.backend.requests[1][-1]["content"]


# ------------------------------------------------------------------ sub-agents


@pytest.mark.parametrize("native", [True, False])
def test_explore_sub_agent_goes_through_the_same_question_and_scope(dirs, native):
    proj, out = dirs
    target = str(Path("..") / "out" / "a.txt")
    if native:
        script = {"go": [("", [tc("Agent", "a1", description="look", prompt="look outside", subagent_type="explore")]),
                         ("ok", [])],
                  "look outside": [("", [tc("Read", "r1", path=target)]), ("", [tc("Read", "r2", path="../out/b.txt")]),
                                   ("found it", [])]}
    else:
        script = {"go": [emu("Agent", description="look", prompt="look outside", subagent_type="explore"), "ok"],
                  "look outside": [emu("Read", path=target), emu("Read", path="../out/b.txt"), "found it"]}
    agent, backend, out_io, prompts = make(proj, script, native=native, answers=lambda q: "a")
    agent.run_turn("go")
    path_questions = [q for q in prompts if "outside the directories" in q]
    assert len(path_questions) == 1 and "[explore#1] Read" in path_questions[0]
    assert agent.scope.allows(str(out.resolve()))  # the sub-agent's "always" is the session's


def test_sub_agent_inherits_roots_added_before(dirs):
    proj, out = dirs
    script = {"go": [("", [tc("Agent", "a1", description="look", prompt="look", subagent_type="explore")]), ("ok", [])],
              "look": [("", [tc("Read", "r1", path="../out/a.txt")]), ("saw OUT", [])]}
    agent, backend, _o, prompts = make(proj, script, answers=lambda q: "n")
    agent.scope.add_root(out)
    agent.run_turn("go")
    assert not [q for q in prompts if "outside" in q]
    sub_req = [r for r in backend.requests if r[0] == "look"][-1]
    assert "OUT-A" in str(sub_req[1][-1]["content"])


def test_sub_agent_denial_without_terminal(dirs):
    proj, out = dirs
    script = {"go": [("", [tc("Agent", "a1", description="look", prompt="look", subagent_type="explore")]), ("ok", [])],
              "look": [("", [tc("Read", "r1", path="../out/a.txt")]), ("x", [])]}
    agent, backend, _o, prompts = make(proj, script)
    agent.permissions.interactive = False
    agent.run_turn("go")
    assert prompts == []
    assert all("OUT-A" not in str(r[1]) for r in backend.requests)


# ------------------------------------------------------------------ -p through the CLI


def test_oneshot_outside_read_is_denied_and_add_dir_allows_it(env, tmp_path, capsys):
    from shh_code import cli

    out = tmp_path / "out"
    out.mkdir()
    (out / "a.txt").write_text("OUT-A\n")
    env.use(PoolBackend([call("Read", path="../out/a.txt"), "never sent"]))
    assert env.run("-p", "read it", "--yes", "--allow-bash") == cli.EXIT_DENIED
    o, e = capsys.readouterr()
    assert "OUT-A" not in o + e and "no terminal" in e and "--add-dir" in e
    backend = env.use(PoolBackend([call("Read", path="../out/a.txt"), "done"]))
    assert env.run("-p", "read it", "--add-dir", str(out)) == cli.EXIT_OK
    assert capsys.readouterr().out.strip() == "done"
    assert "OUT-A" in backend.sent[-1][-1]["content"]

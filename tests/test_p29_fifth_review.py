"""Phase 29, fifth review: a Bash question shows its command once (no summary line under the `$` block), the line
that names the call has a lead of our own (`call: `) that no detail row can start with, a sub-agent's denial keeps
the cut summary, and the outside-path question names the sub-agent that asks."""
from pathlib import Path

from shh_code import preview
from shh_code.permissions import Permissions
from shh_code.subagent import Batch, LabelledPermissions
from shh_code.tools import cut_summary
from test_agent_loop import call, make_agent
from test_p29_second_review import plain_perms

HEREDOC = "cat > notes.txt <<'EOF'\n" + "".join(f"line {i}\n" for i in range(150)) + "EOF"


def test_a_multi_line_bash_command_appears_once_before_its_question(tmp_path, capsys):
    asked = []
    agent, backend, out, err = make_agent(tmp_path, [call("Bash", network=False, command=HEREDOC), "ok"])
    agent.permissions.input_fn = lambda q: asked.append(q) or "n"
    agent.run_turn("go")
    written = capsys.readouterr().out
    assert asked == ["Allow Bash? [y]es / [n]o, another way / [s]top / [a]lways for Bash: "]
    assert written.count("line 149") == 1 and written.count("cat > notes.txt") == 1
    assert "Bash(" not in written and preview.ABOUT_LEAD not in written
    assert "  $ cat > notes.txt <<'EOF'\n    line 0\n" in written


def test_a_bash_command_with_network_shows_once_above_each_question(tmp_path, capsys, monkeypatch):
    asked = []
    agent, backend, out, err = make_agent(tmp_path, [call("Bash", command="curl x\necho done", network=True), "ok"])
    monkeypatch.setattr(type(agent.permissions.bash_sandbox), "available", lambda self: (True, "test"))
    agent.permissions.input_fn = lambda q: asked.append(q) or ("y" if len(asked) == 1 else "n")
    agent.run_turn("go")
    written = capsys.readouterr().out
    assert len(asked) == 2 and asked[0].startswith("Allow Bash?")  # the Bash question, then the network one
    # once above each question, never twice in a row, and no escaped copy under it
    assert written.count("  $ curl x\n    echo done\n") == 2 and "Bash(" not in written


def test_the_call_line_has_a_lead_no_detail_row_can_start_with():
    perms, asked = plain_perms(80)
    # a plain diff whose context line reads like the old summary line, and one that copies the new lead
    perms.check("Edit", "Edit(README.md)", "@@ -1,2 +1,2 @@\n Edit(README.md)\ncall: Edit(README.md)\n-a\n+b")
    rows = perms.out.getvalue().split("\n")[:-1]
    assert rows[-1] == "call: Edit(README.md)"
    assert [r for r in rows if r.startswith(preview.ABOUT_LEAD)] == [rows[-1]]
    assert " Edit(README.md)" in rows and "  call: Edit(README.md)" in rows


def test_a_plain_write_question(tmp_path, capsys):
    asked = []
    agent, backend, out, err = make_agent(tmp_path, [call("Write", path="a.py", content="x = 1\n"), "ok"])
    agent.permissions.input_fn = lambda q: asked.append(q) or "n"
    agent.run_turn("go")
    written = capsys.readouterr().out
    assert "  (1 line to a.py)\n  : x = 1\ncall: Write(a.py)\n" in written
    assert asked == ["Allow Write? [y]es / [n]o, another way / [s]top / [a]lways for Write: "]


class _Main:
    def call(self, fn, default):
        return fn()


class _Status:
    def paused(self):
        import contextlib

        return contextlib.nullcontext()


class _UI:
    status = _Status()

    def ensure_newline(self):
        pass


def _sub(perms: Permissions) -> tuple[LabelledPermissions, Batch]:
    batch = Batch()
    return LabelledPermissions(perms, "general#1", _UI(), _Main(), batch), batch


def test_a_sub_agent_denial_keeps_the_cut_summary():
    perms, _ = plain_perms(80)
    perms.input_fn = lambda q: "s"  # "stop": the batch records the denial
    sub, batch = _sub(perms)
    path = "a\x1b[2J\n" + "d/" * 80 + "f.txt"
    assert not sub.check("Write", f"Write({path})", "").allowed
    label, (tool, summary, by_user) = batch.denied
    assert (label, tool, by_user) == ("general#1", "Write", True)
    assert summary == cut_summary(f"Write({path})") and "\n" not in summary and summary.endswith("...)")


def test_the_outside_path_question_names_the_sub_agent(tmp_path):
    perms, asked = plain_perms(200)
    perms.input_fn = lambda q: asked.append(q) or "s"
    sub, batch = _sub(perms)
    real = Path("/srv/x\ny.txt")
    assert not sub.ask_path("Write", "write", real, real.parent).allowed
    assert asked == ["Allow [general#1]? [y]es once / [n]o, another way / [s]top / [a]lways for this directory this session: "]
    assert perms.out.getvalue().startswith("[general#1] Write wants to write")
    assert batch.denied[1][1] == "/srv/x ⏎ y.txt"
    # the main agent's question is unchanged
    perms2, asked2 = plain_perms(200)
    perms2.ask_path("Write", "write", real, real.parent, asker="not a label]")
    assert asked2 == ["Allow? [y]es once / [n]o, another way / [s]top / [a]lways for this directory this session: "]

"""Phase 29, sixth review: blanks at the end of a line and tabs, which plain text cannot show, get a note of our
own under a Bash command (the Bash question, the network and unsandboxed questions, a sub-agent's) and under the
plain Write and Edit/MultiEdit previews."""
from shh_code import preview
from shh_code.preview import EditParts, plain_write_detail, whitespace_note
from shh_code.tools import diff_lines
from test_agent_loop import call, make_agent
from test_p29_fifth_review import _sub
from test_p29_second_review import plain_perms

TRICK = "echo \\ \nrm -rf src"  # runs `echo ' '` and then `rm -rf src`, not one continued echo


def test_a_bash_command_line_ending_in_a_space_gets_our_note(tmp_path, capsys):
    agent, backend, out, err = make_agent(tmp_path, [call("Bash", network=False, command=TRICK), "ok"])
    agent.permissions.input_fn = lambda q: "n"
    agent.run_turn("go")
    written = capsys.readouterr().out
    assert "  $ echo \\ \n    rm -rf src\n  (line 1 ends in a space after a \\, which does not continue the line)\n" in written


def test_the_unsandboxed_question_carries_the_note(tmp_path, capsys, monkeypatch):
    asked = []
    agent, backend, out, err = make_agent(tmp_path, [call("Bash", network=False, command="ls\t-l\nx", sandbox=False), "ok"])
    monkeypatch.setattr(type(agent.permissions.bash_sandbox), "available", lambda self: (True, "test"))
    agent.permissions.input_fn = lambda q: asked.append(q) or "n"
    agent.run_turn("go")
    written = capsys.readouterr().out
    assert asked == ["Run it unsandboxed? [y]es / [n]o, another way / [s]top: "]
    assert "  $ ls\t-l\n    x\n  (line 1 has a tab)\n" in written


def test_the_network_question_carries_the_note(tmp_path, capsys, monkeypatch):
    asked = []
    agent, backend, out, err = make_agent(tmp_path, [call("Bash", command="curl x \u00a0", network=True), "ok"])
    monkeypatch.setattr(type(agent.permissions.bash_sandbox), "available", lambda self: (True, "test"))
    agent.permissions.input_fn = lambda q: asked.append(q) or ("y" if len(asked) == 1 else "n")
    agent.run_turn("go")
    written = capsys.readouterr().out
    assert len(asked) == 2
    assert written.count("  $ curl x \u00a0\n  (line 1 ends in a space and a no-break space (U+00A0))\n") == 2


def test_a_sub_agent_bash_question_carries_the_note(tmp_path):
    agent, *_ = make_agent(tmp_path, ["ok"])
    detail = agent._permission_detail("Bash", {"network": False, "command": TRICK})
    perms, asked = plain_perms(80)
    sub, _ = _sub(perms)
    sub.check("Bash", "Bash(...)", detail)
    assert "    rm -rf src\n  (line 1 ends in a space after a \\, which does not continue the line)\n" in perms.out.getvalue()


def test_no_note_without_blanks_at_a_line_end_or_tabs(tmp_path):
    agent, *_ = make_agent(tmp_path, ["ok"])
    assert agent._permission_detail("Bash", {"network": False, "command": "echo a\n\necho b\n"}) == "  $ echo a\n    \n    echo b\n    "
    assert "(" not in plain_write_detail("a.py", "x = 1\n\ny = 2\n").split("\n", 1)[1]


def test_the_note_names_each_kind_and_stays_compact():
    assert whitespace_note(["a\tb ", "c\u3000\u3000", "d\u2800", "e\r", "f"]) == (
        "(line 1 ends in a space, has a tab; line 2 ends in 2 ideographic spaces (U+3000); "
        "line 3 ends in a braille pattern blank (U+2800))")  # \r is shown as an escape already
    assert whitespace_note(["x\u3000"]) == "(line 1 ends in an ideographic space (U+3000))"
    note = whitespace_note(["x "] * 14)
    assert note == "(lines 1-14 end in a space)"  # every line named, runs as ranges (seventh review)


def test_the_plain_write_preview_names_the_file_lines():
    text = plain_write_detail("a.py", "x = 1 \n\tif y:\nok\n")
    assert text.endswith("  : ok\n  (line 1 ends in a space; line 2 has a tab)")


def test_the_plain_edit_preview_names_the_diff_rows():
    plain = EditParts([], diff_lines("a\nb\n", "a \nb\t\n")).plain()
    assert plain.endswith("+a \n+b\t\n(added line 1 ends in a space; added line 2 ends in a tab)")
    # the row's own prefix is not content: a blank context or added line needs no note
    assert "(" not in EditParts([], ["@@ -1,2 +1,2 @@", " ", "+"]).plain()


def test_the_plain_multiedit_preview_names_the_diff_rows(tmp_path):
    agent, *_ = make_agent(tmp_path, ["ok"])
    detail = agent._permission_detail("MultiEdit", {"path": "missing.py", "edits": [
        {"old_string": "a", "new_string": "a "}]})
    assert detail.split("\n")[-1] == "(added line 1 of edit 1 ends in a space)"
    assert not detail.split("\n")[-1].startswith(preview.OUR_STARTS)

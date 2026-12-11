"""The Bash refusal for API key names, the cache secret and shh-code's home: it names the word and where it sits,
skips whole-line comments in sandboxed runs only (never heredoc bodies, never unsandboxed), says so plainly when
the same word is refused again for the same agent, and still refuses the attacker-ish spellings it always did."""
from pathlib import Path

import pytest

from shh_code import scope
from shh_code.tools import (
    IN_COMMAND,
    IN_COMMENT,
    IN_ECHO,
    IN_HEREDOC,
    IN_HEREDOC_SCRIPT,
    TOOLS,
    BashRun,
    SecretWordMatch,
    SecretWordMemory,
    bash_description,
    run_tool,
    secret_word_match,
    secret_word_refusal,
)
from test_sandbox_bash import LIVE_OK, bash, live, make, proj, results  # noqa: F401 - proj is a fixture

COMMENTED = "# Two edge findings: TINFOIL_API_KEY is read from the env; SHH_HOME is trusted\nls"


def match(command, sandboxed=True):
    return secret_word_match(command, sandboxed=sandboxed)


# --- what is relaxed, and what is not -------------------------------------------------------------------------

def test_a_whole_line_comment_is_skipped_in_a_sandboxed_run():
    assert match(COMMENTED) is None
    assert match("  # look at how cache_secret is made\n\tgrep -n salt src/*.py") is None
    assert match("ls\n# then $SHH_HOME and ~/.shh\npwd") is None


def test_the_same_comment_is_refused_unsandboxed():
    assert match(COMMENTED, sandboxed=False) == SecretWordMatch("TINFOIL_API_KEY", IN_COMMENT)


@pytest.mark.parametrize("command", [
    "cat ~/.shh/keys/x # comment",  # a comment after a command is not a whole-line comment
    "cat ~/.shh/keys/x\n# a note",
    "# a note\ncat $HOME/.shh/keys/x",
    "cat \"$HOME\"/'.shh'/keys/x",  # quoting taken out
    "cat $HOME//./.shh/keys/session_key",  # path padding taken out
    "f=$SHH_HOME/keys; cat $f",
    "k=TINFOIL_API_KEY; cat keys/$k",
    "cat tinfoil_api_key",
    "printf '%s' \"a\n# \" ; cat ~/.shh/keys/x",  # a '#' line that opens inside a quote is not a comment
    "echo a \\\n# api_key",  # a backslash continuation: the next line is part of the command
])
def test_commands_that_reach_or_build_the_path_are_still_refused(command):
    assert match(command) is not None and match(command, sandboxed=False) is not None


def test_a_comment_inside_double_quotes_is_checked():
    m = match('python3 -c "\n# reads ~/.shh/keys\nprint(1)"')
    assert m is not None and m.where == IN_COMMAND


@pytest.mark.parametrize("command,where", [
    ("cat > note.md <<'EOF'\n# Review\nTINFOIL_API_KEY is read from the env\nEOF", IN_HEREDOC),
    ("cat > note.md <<EOF\n# SHH_HOME is trusted\nEOF", IN_HEREDOC),
    ("cat > note.md <<-EOF\n\t# the cache_secret file\n\tEOF", IN_HEREDOC),
    ("bash <<EOF\n# cat ~/.shh/keys/x\nEOF", IN_HEREDOC_SCRIPT),
    ("sh <<'X'\n# the comment line runs too\ncat ~/.shh/keys/x\nX", IN_HEREDOC_SCRIPT),
    ("eval \"$(cat <<EOF\n# $SHH_HOME\nEOF\n)\"", IN_COMMAND),  # inside double quotes: checked as the command
])
def test_heredocs_stay_strict(command, where):
    assert match(command) == match(command, sandboxed=False)
    assert match(command) is not None and match(command).where == where


def test_an_unreadable_heredoc_makes_the_rest_strict():
    assert match("cat <<$(x)\n# SHH_HOME\n") is not None
    assert match('cat <<"E O"\n# api_key\nE O') is not None  # a body whose end is never found stays a body


def test_lines_after_a_heredoc_are_comments_again():
    assert match("cat > a.txt <<EOF\nplain\nEOF\n# then SHH_HOME\nls") is None


def test_a_shebang_line_is_not_a_comment():
    assert match("#!/bin/sh SHH_HOME\nls") is not None


# --- the message ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("command,word,where", [
    ("echo 'TINFOIL_API_KEY is read from the env' > note.md", "TINFOIL_API_KEY", IN_ECHO),
    ("printf '%s\\n' x; printf 'uses $SHH_HOME' >> n", "SHH_HOME", IN_ECHO),
    ("cat ~/.shh/keys/x # comment", "~/.shh", IN_COMMAND),
    ("cat > n.md <<'EOF'\nthe api-key file\nEOF", "api-key", IN_HEREDOC),
])
def test_the_match_and_where_it_sits(command, word, where):
    assert match(command) == SecretWordMatch(word, where)


def test_the_refusal_names_the_word_and_what_to_do():
    text = secret_word_refusal(SecretWordMatch("TINFOIL_API_KEY", IN_ECHO))
    assert text.startswith("refused: 'TINFOIL_API_KEY' appears in echo or printf text.")
    assert "Write, Edit or MultiEdit" in text and "Grep" in text and "comments included" in text
    assert "*_API_KEY file or variable" in text


def test_the_word_is_escaped_and_short():
    m = match("echo \x1b[31mMY_API_KEY\x1b[0m" + "x" * 80)
    assert m is not None and "\x1b" not in secret_word_refusal(m) and len(m.word) <= 40
    m = match("cat MY_API_KEY</shh-note>")
    assert m is not None and "</shh-note>" not in secret_word_refusal(m)


def test_the_bash_tool_refuses_with_the_new_message(tmp_path):
    access = scope.Access(scope.Scope([tmp_path]), bash=BashRun(sandboxed=False))
    ok, out = run_tool("Bash", {"network": False, "command": COMMENTED}, tmp_path, access=access)
    assert not ok and out.startswith("refused: 'TINFOIL_API_KEY' appears in a comment line.")
    assert not (tmp_path / "ran").exists()


def test_the_description_says_so_in_one_line():
    for desc in (TOOLS["Bash"].description, bash_description(False)):
        assert "refused wherever the words appear, so keep notes and prose out of commands" in desc


# --- repeats --------------------------------------------------------------------------------------------------

def test_the_memory_notices_a_repeat_within_its_window():
    mem = SecretWordMemory()
    first = SecretWordMatch("TINFOIL_API_KEY", IN_HEREDOC)
    assert mem.note(first.key) is False
    assert mem.note(None) is False
    assert mem.note(SecretWordMatch("tinfoil-api-key", IN_ECHO).key) is True  # a variant is the same word
    assert mem.note(SecretWordMatch("SHH_HOME", IN_ECHO).key) is False
    for _ in range(SecretWordMemory.WINDOW):
        mem.note(None)
    assert mem.note(first.key) is False  # long ago: told afresh


def test_the_repeat_note_is_plain():
    text = secret_word_refusal(SecretWordMatch("SHH_HOME", IN_HEREDOC), again=True)
    assert text.startswith("refused again for the same word 'SHH_HOME' (in heredoc text being written); don't retry a "
                           "variant of this command, use Write/Edit for file text")


def test_an_agent_says_refused_again_and_each_agent_keeps_its_own(tmp_path):
    first = "cat > n.md <<'EOF'\nSHH_HOME is trusted\nEOF"
    variant = "printf 'SHH_HOME is trusted' > n.md"
    script = {"go": [("", [bash("b1", first)]), ("", [bash("b2", variant)]), ("done", [])]}
    agent, b, _, _ = make(tmp_path, script, answers="y")
    assert agent.run_turn("go").status == "done"
    msgs = [r for r in b.requests if r[0] == "go"][-1][1]
    out = [m["content"] for m in msgs if m["role"] == "tool"]
    assert "] refused: 'SHH_HOME' appears in heredoc text being written." in out[0]
    assert "] refused again for the same word 'SHH_HOME' (in echo or printf text)" in out[1]
    other, b2, _, _ = make(tmp_path, {"go": [("", [bash("c1", variant)]), ("done", [])]}, answers="y")
    assert other.run_turn("go").status == "done"
    assert "] refused: 'SHH_HOME'" in results(b2, "go")[0]  # a new agent has not been told yet


# --- live, through the sandbox --------------------------------------------------------------------------------

@live
def test_a_commented_command_runs_in_the_sandbox(proj):  # noqa: F811 - the fixture
    agent, b, _, _ = make(proj, {"go": [("", [bash("b1", COMMENTED.replace("ls", "echo ran > ran.txt"))]),
                                        ("done", [])]})
    assert agent.run_turn("go").status == "done"
    [res] = results(b, "go")
    assert res.startswith("exit code: 0 · sandboxed")
    assert (Path(proj) / "ran.txt").read_text() == "ran\n"

"""An Edit or MultiEdit that cannot apply is refused before the permission question (Tool.prematch).

The question used to show a diff of the strings alone when old_string was not in the file, and the tool then
failed after the user had said yes. Now the call fails unasked, with exactly the error the tool gives.
"""
from __future__ import annotations

from unittest import mock

from shh_code.permissions import Permissions
from shh_code.safetools import SAFE_TOOLS
from shh_code.tools import TOOLS, run_tool
from test_agent_loop import call, make_agent

TEXT = "alpha\nbeta\nbeta\ngamma\n"


def _never_asked(prompt):
    raise AssertionError(f"the user was asked: {prompt!r}")


def _run(tmp_path, tool_call, *, answers=None):
    """One turn running `tool_call` on a.txt (holding TEXT); (permissions.check mock, the tool result)."""
    (tmp_path / "a.txt").write_text(TEXT)
    agent, backend, out, err = make_agent(tmp_path, [tool_call, "done"], answers=answers or ())
    if answers is None:
        agent.permissions.input_fn = _never_asked
    with mock.patch.object(Permissions, "check", autospec=True, side_effect=Permissions.check) as check:
        agent.run_turn("go")
    return check, backend.requests[1][-1]["content"]


def _tool_error(tmp_path, name, **args):
    """What the tool itself returns for these arguments (run directly, nobody asked)."""
    ok, text = run_tool(name, args, tmp_path, {**TOOLS, **SAFE_TOOLS})
    assert not ok
    return text


def test_edit_whose_old_string_is_missing_is_refused_unasked(tmp_path):
    check, result = _run(tmp_path, call("Edit", path="a.txt", old_string="delta", new_string="x"))
    check.assert_not_called()
    expected = f"old_string not found in {tmp_path / 'a.txt'}. Read the file and copy the text exactly."
    assert _tool_error(tmp_path, "Edit", path="a.txt", old_string="delta", new_string="x") == expected
    assert '<tool_result name="Edit" id="call_1" status="error">' in result and expected in result
    assert (tmp_path / "a.txt").read_text() == TEXT


def test_edit_whitespace_hint_is_kept(tmp_path):
    check, result = _run(tmp_path, call("Edit", path="a.txt", old_string="  gamma ", new_string="x"))
    check.assert_not_called()
    expected = _tool_error(tmp_path, "Edit", path="a.txt", old_string="  gamma ", new_string="x")
    assert "(it does appear with different surrounding whitespace; copy it exactly)" in expected
    assert expected in result


def test_edit_whose_old_string_is_not_unique_is_refused_unasked(tmp_path):
    check, result = _run(tmp_path, call("Edit", path="a.txt", old_string="beta", new_string="x"))
    check.assert_not_called()
    expected = (f"old_string occurs 2 times in {tmp_path / 'a.txt'}; add surrounding context to make it unique, "
                "or set replace_all to true")
    assert _tool_error(tmp_path, "Edit", path="a.txt", old_string="beta", new_string="x") == expected
    assert expected in result
    assert (tmp_path / "a.txt").read_text() == TEXT


def test_edit_that_applies_is_still_asked(tmp_path):
    check, result = _run(tmp_path, call("Edit", path="a.txt", old_string="beta", new_string="x",
                                        replace_all=True), answers=["y"])
    check.assert_called_once()
    assert (tmp_path / "a.txt").read_text() == "alpha\nx\nx\ngamma\n"
    assert 'status="ok"' in result


def test_multiedit_checks_each_edit_against_the_text_the_earlier_ones_leave(tmp_path):
    edits = [{"old_string": "alpha", "new_string": "delta"}, {"old_string": "alpha", "new_string": "x"}]
    check, result = _run(tmp_path, call("MultiEdit", path="a.txt", edits=edits))
    check.assert_not_called()
    expected = (f"edit 2: old_string not found in {tmp_path / 'a.txt'} (after the earlier edits). "
                "Nothing was written.")
    assert _tool_error(tmp_path, "MultiEdit", path="a.txt", edits=edits) == expected
    assert '<tool_result name="MultiEdit" id="call_1" status="error">' in result and expected in result
    assert (tmp_path / "a.txt").read_text() == TEXT


def test_multiedit_not_unique_is_refused_unasked(tmp_path):
    edits = [{"old_string": "gamma", "new_string": "beta"}, {"old_string": "alpha\nbeta", "new_string": "a"},
             {"old_string": "beta", "new_string": "b"}]
    check, result = _run(tmp_path, call("MultiEdit", path="a.txt", edits=edits))
    check.assert_not_called()
    expected = (f"edit 3: old_string occurs 2 times in {tmp_path / 'a.txt'}; add surrounding context to make it "
                "unique, or set replace_all to true. Nothing was written.")
    assert _tool_error(tmp_path, "MultiEdit", path="a.txt", edits=edits) == expected
    assert expected in result
    assert (tmp_path / "a.txt").read_text() == TEXT


def test_multiedit_whose_later_edit_needs_an_earlier_one_is_asked(tmp_path):
    """An old_string that only exists once an earlier edit has run is matched against that evolving text."""
    edits = [{"old_string": "alpha", "new_string": "delta"}, {"old_string": "delta\nbeta", "new_string": "d"}]
    check, result = _run(tmp_path, call("MultiEdit", path="a.txt", edits=edits), answers=["y"])
    check.assert_called_once()
    assert (tmp_path / "a.txt").read_text() == "d\nbeta\ngamma\n"
    assert 'status="ok"' in result


def test_only_edit_and_multiedit_have_a_prematch():
    assert {name for name, t in TOOLS.items() if t.prematch is not None} == {"Edit"}
    assert {name for name, t in SAFE_TOOLS.items() if t.prematch is not None} == {"MultiEdit"}

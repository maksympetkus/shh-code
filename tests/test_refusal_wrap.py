"""A refusal that says why and what to do is shown whole (SBX01, 2026-11-12).

The case-insensitive refusal of a key file in a writable project read on screen as "… is refused, and th..."
because a failed call's result line was cut at 160 characters, and a web failure (the outbound scrub model's
stale release) was cut to the terminal width. Both are now wrapped to the terminal instead; a successful
call's preview is still cut.
"""
from __future__ import annotations

import os
import re
import sys
import types

import pytest

from shh_code import sandbox, ui as ui_mod
from shh_code.web import webtools
from test_case_probe import fold_under
from web_fakes import make

WIDTH = 60


@pytest.fixture
def terminal(monkeypatch):
    """stdout is a terminal WIDTH columns wide."""
    monkeypatch.setattr(ui_mod, "_isatty", lambda stream: True)
    monkeypatch.setattr(ui_mod.shutil, "get_terminal_size", lambda fallback=None: os.terminal_size((WIDTH, 24)))


def plain(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def rows(out) -> list[str]:
    return [r for r in plain(out.getvalue()).splitlines() if r.strip()]


def joined(lines: list[str]) -> str:
    """The text of wrapped rows without any whitespace (a path wider than a row is split inside it)."""
    return "".join("".join(lines).split())


def sbx01_refusal(tmp_path, monkeypatch) -> str:
    """The SandboxError text itself, from case_shadows, as the Bash tool wraps it."""
    proj = tmp_path / "projects" / "projk"
    proj.mkdir(parents=True)
    key = proj / "DEMO_API_KEY"
    key.write_text("not a key")
    fold_under(monkeypatch, proj)
    with pytest.raises(sandbox.SandboxError) as e:
        sandbox.case_shadows(sandbox.resolve_masks([key]), [os.path.realpath(proj)])
    return f"the OS sandbox could not be set up, so the command was not run: {e.value}"


def test_sbx01_refusal_is_shown_whole_and_wrapped(tmp_path, monkeypatch, terminal):
    text = sbx01_refusal(tmp_path, monkeypatch)
    assert len(text) > 300 and "Move it out of" in text
    agent, _, _, _, out = make(tmp_path, {})
    agent._show_result(False, text)
    shown = rows(out)
    assert len(shown) > 3 and all(len(r) <= WIDTH - 1 for r in shown)
    assert joined(shown) == "".join(text.split())  # every character, in order, nothing cut
    assert "..." not in plain(out.getvalue()) and "…" not in plain(out.getvalue())
    assert shown[0].startswith("  the OS sandbox") and all(r.startswith("    ") for r in shown[1:])


def test_a_failed_calls_time_goes_on_the_last_row(tmp_path, terminal):
    agent, _, _, _, out = make(tmp_path, {})
    agent._show_result(False, "refused: " + "word " * 40, secs=2.0)
    shown = rows(out)
    assert len(shown) > 1 and "2.0s" in shown[-1] and "2.0s" not in shown[0]


def test_a_successful_calls_preview_is_still_cut(tmp_path, terminal):
    agent, _, _, _, out = make(tmp_path, {})
    agent._show_result(True, "x" * 400)
    (row,) = rows(out)
    assert row.endswith("...") and len(row) == 2 + 160


def test_without_a_terminal_a_refusal_is_one_whole_line(tmp_path, monkeypatch):
    text = sbx01_refusal(tmp_path, monkeypatch)
    agent, _, _, _, out = make(tmp_path, {})
    agent._show_result(False, text)
    assert rows(out) == [f"  {text}"]


def test_ui_wrap_keeps_long_paths_whole_where_they_fit(terminal):
    ui = ui_mod.UI(out=sys.stdout, color=False)
    lines = ui.wrap("refused: /a/very-long-name/with-hyphens is writable; move it out")
    assert all(len(r) <= WIDTH - 1 for r in lines)
    assert "/a/very-long-name/with-hyphens" in " ".join(lines)  # not split at a hyphen


def test_web_failure_line_is_wrapped_not_fitted(tmp_path, terminal):
    agent, _, _, _, out = make(tmp_path, {})
    detail = ("WebSearch failed: the outbound scrub model gemma4-31b failed (attestation failed: attestation check "
              "'latest release' failed for gemma4-31b-inf16-0.tinfoil.containers.tinfoil.dev: enclave runs v0.0.30, "
              "but v0.0.31 has been the latest release for >24h; rejected); the search was not sent")
    webtools._tell(agent, detail, wrap=True)
    shown = rows(out)
    assert all(len(r) <= WIDTH - 1 for r in shown) and joined(shown) == "".join(detail.split())
    webtools._tell(agent, "a dim note " * 20)  # a plain note is still fitted to one row
    assert rows(out)[-1].endswith("…")


def test_web_failure_from_a_sub_agent_is_wrapped_on_the_main_screen(tmp_path, terminal):
    agent, _, _, _, out = make(tmp_path, {})
    posted = []
    sub = types.SimpleNamespace(ui=types.SimpleNamespace(main=types.SimpleNamespace(post=posted.append),
                                                          parent=agent.ui, label="explore#1"))
    webtools._tell(sub, "WebFetch failed: " + "because " * 30, wrap=True)
    posted[0]()
    shown = rows(out)
    assert shown[0].startswith("  [explore#1] WebFetch failed:") and len(shown) > 2
    assert all(len(r) <= WIDTH - 1 for r in shown)

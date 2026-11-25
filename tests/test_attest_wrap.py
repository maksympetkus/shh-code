"""/attest, the --verbose banner's check list and a failed attestation are wrapped to the terminal (2026-11-19).

The demo recording showed /attest's long lines broken mid-word by the terminal. They are now wrapped at word
boundaries like other shh text (UI.wrap): a check's later rows sit under its text, a "Not covered" item's under
its text after the dash, a summary line's and an error's two columns in. Checked at 80 and 140 columns.
"""
from __future__ import annotations

import io
import os

import pytest

from banner_fakes import tinfoil_report
from shh_code import attest_cli, cli, ui as ui_mod
from shh_code.backends.base import VerificationError


def terminal(monkeypatch, width: int) -> None:
    monkeypatch.setattr(ui_mod, "_isatty", lambda stream: True)
    monkeypatch.setattr(ui_mod.shutil, "get_terminal_size", lambda fallback=None: os.terminal_size((width, 24)))


def make_ui() -> tuple[ui_mod.UI, io.StringIO, io.StringIO]:
    out, err = io.StringIO(), io.StringIO()
    return ui_mod.UI(out=out, err=err, color=False), out, err


def unwrap(rows: list[str]) -> str:
    """The words of wrapped rows, joined back into one line of single spaces."""
    return " ".join(" ".join(r.split()) for r in rows)


def assert_fits(text: str, width: int) -> None:
    for row in text.splitlines():
        assert len(row) < width, row


@pytest.mark.parametrize("width", [80, 140])
def test_attest_report_wraps_at_word_boundaries_with_hanging_indents(monkeypatch, width):
    terminal(monkeypatch, width)
    ui, out, _ = make_ui()
    report = tinfoil_report(kind="grace")
    cli.print_attestation(ui, report)
    text = out.getvalue()
    assert_fits(text, width)
    rows = text.splitlines()
    # every check and every "Not covered" item reads whole once its rows are joined with spaces (so no word
    # was cut in two), and its later rows are indented under its text, never at the left edge
    for c in report.checks:
        start = next(i for i, r in enumerate(rows) if r.startswith(f"  ✓ {c.name}"))
        end = start + 1
        while end < len(rows) and rows[end].startswith("    ") and not rows[end].startswith("    -"):
            end += 1
        assert unwrap(rows[start:end]) == f"✓ {c.name}: {c.detail}"
    head = rows.index("Not covered")
    items = rows[head + 1:rows.index("Full technical detail: SECURITY.md")]
    joined, current = [], None
    for r in items:
        if r.startswith("  - "):
            current = [r[4:]]
            joined.append(current)
        else:
            assert r.startswith("    ") and current is not None, r
            current.append(r)
    assert [unwrap(j) for j in joined] == list(report.limits)
    if width == 140:  # a line that fits stays one row
        assert "  ✓ latest release: v0.0.6 is an older release, still listed; the latest is v0.0.7" in rows
    else:
        assert "  ✓ latest release: v0.0.6 is an older release, still listed; the latest is v0.0.7" not in rows


@pytest.mark.parametrize("width", [80, 140])
def test_reattest_failure_and_summary_lines_wrap(monkeypatch, width):
    terminal(monkeypatch, width)
    ui, out, err = make_ui()

    class Backend:
        name = "tinfoil"

        def attest(self, model):
            raise VerificationError("the SEV-SNP launch measurement differs from the signed release of "
                                    "tinfoilsh/confidential-glm-5-3 that the enclave claims to run")

        def drop_session(self):
            pass

    agent = type("A", (), {"model": "glm-5-3", "backend": Backend(), "recorder": None})()
    attest_cli.reattest(agent, ui, None)
    msg = err.getvalue()
    assert_fits(msg, width)
    rows = msg.splitlines()
    assert rows[0].startswith("ATTESTATION FAILED: ")
    assert all(r.startswith("  ") for r in rows[1:])
    assert len(rows) == (4 if width == 80 else 2)
    assert unwrap(rows).endswith("your next message tries again from scratch.")


def test_not_a_terminal_keeps_one_line_each(monkeypatch):
    monkeypatch.setattr(ui_mod, "_isatty", lambda stream: False)
    ui, out, _ = make_ui()
    report = tinfoil_report()
    cli.print_attestation(ui, report)
    rows = out.getvalue().splitlines()
    assert f"  - {report.limits[1]}" in rows
    assert report.summary[0] in rows

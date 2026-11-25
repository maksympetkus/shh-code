"""scripts/update_builtin_floors.py: the floor is what live enclaves run, never lowered, and kept when the
attestation fails. The attestation itself is the real verify_document, tested elsewhere; here only the decision."""
import importlib.util
import sys
from pathlib import Path

import pytest

from conftest import floors
from shh_code.attestation import builtin_floors

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "update_builtin_floors.py"


@pytest.fixture
def script():
    spec = importlib.util.spec_from_file_location("update_builtin_floors", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # its dataclass looks itself up there
    try:
        spec.loader.exec_module(mod)
        yield mod
    finally:
        sys.modules.pop(spec.name, None)


def seen(script, **kw):
    return script.Seen(**kw)


def test_the_floor_is_the_lowest_release_live_enclaves_run(script, monkeypatch):
    monkeypatch.setattr(builtin_floors, "FLOORS", floors({"o/a": {"": "v0.0.29"}}))
    table, notes, missing = script.decide({("o/a", ""): seen(script, passed={"h1": "v0.0.31", "h2": "v0.0.30"})})
    assert table["o/a"][""] == "v0.0.30" and not missing
    assert notes == ["o/a (plain): v0.0.29 -> v0.0.30 (enclaves run v0.0.30, v0.0.31)"]


def test_a_floor_is_never_lowered(script, monkeypatch):
    monkeypatch.setattr(builtin_floors, "FLOORS", floors({"o/a": {"": "v0.0.31"}}))
    table, notes, _ = script.decide({("o/a", ""): seen(script, passed={"h1": "v0.0.31", "h2": "v0.0.30"})})
    assert table["o/a"][""] == "v0.0.31"
    assert notes[0].startswith("kept o/a (plain) at v0.0.31: live enclaves run v0.0.30, v0.0.31")


def test_a_failed_attestation_keeps_the_old_value_and_says_so(script, monkeypatch):
    monkeypatch.setattr(builtin_floors, "FLOORS", floors({"o/a": {"b200": "v0.0.10+b200"}}))
    table, notes, missing = script.decide({("o/a", "b200"): seen(script, failed={"h1": "TLS pin mismatch"})})
    assert table["o/a"]["b200"] == "v0.0.10+b200" and not missing
    assert notes == ["kept o/a +b200 at v0.0.10+b200: attestation failed (h1: TLS pin mismatch)"]


def test_an_unlisted_release_never_sets_a_floor(script, monkeypatch):
    monkeypatch.setattr(builtin_floors, "FLOORS", floors({"o/a": {"": "v0.0.5"}}))
    table, notes, _ = script.decide({("o/a", ""): seen(script, unlisted={"h1": "v0.0.9"})})
    assert table["o/a"][""] == "v0.0.5" and "only unlisted releases (v0.0.9)" in notes[0]


def test_a_line_with_no_floor_and_nothing_attested_is_an_error(script, monkeypatch):
    monkeypatch.setattr(builtin_floors, "FLOORS", {})
    table, notes, missing = script.decide({("o/a", ""): seen(script, failed={"(all hosts)": "none answered"})})
    assert missing and "o/a" not in table and notes[0].startswith("ERROR o/a (plain): no floor")


def test_the_attestation_table_admits_every_shipped_line_and_the_platform(script, monkeypatch):
    from conftest import REAL_BUILTIN_FLOORS
    from shh_code.attestation import builtin_floors, releasefloor, tinfoil as tfa

    monkeypatch.setattr(builtin_floors, "FLOORS", REAL_BUILTIN_FLOORS)
    low = script.lowest_floors()
    for repo, lines in REAL_BUILTIN_FLOORS.items():
        if repo == tfa.PLATFORM_REPO:
            continue
        for line in lines:
            assert releasefloor.version(low[repo][line]) == (0, 0, 0) and releasefloor.line(low[repo][line]) == line
    assert low[tfa.PLATFORM_REPO] == {"": "platform-v0.0.0"}

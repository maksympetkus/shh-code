"""The darwin side of SBX01 (2026-11-12): a key file in a project on a file system that ignores case.

On Linux bubblewrap can hide a file only under its exact name, so such a key in a writable project makes the
sandbox refuse the command (sandbox.case_shadows; tests/test_refusal_wrap.py shows that refusal whole). On macOS
Seatbelt matches the path a call names and the profile denies the key by a regex in any spelling, so the command
must be planned, not refused. sandbox-exec is never run here.
"""
from __future__ import annotations

import os
import re
import sys

import pytest

from shh_code import sandbox, scope, tools
from test_case_probe import fold_under


def test_darwin_wrap_command_denies_a_key_in_a_case_insensitive_project_in_any_case(tmp_path, monkeypatch):
    """End to end through the Bash tool's deny list and sandbox.wrap_command, as on a Mac (sys.platform patched,
    the Seatbelt profile built, sandbox-exec never run). Linux refuses this setup (test_refusal_wrap.py); Seatbelt
    matches by path, so the key is denied by a regex in any spelling and the command is not refused."""
    home, proj = tmp_path / "home", tmp_path / "work" / "proj"
    home.mkdir()
    proj.mkdir(parents=True)
    key = proj / "TINFOIL_API_KEY"
    key.write_text("not a key")
    fold_under(monkeypatch, proj)
    built = []
    real_profile = sandbox.seatbelt_profile

    def profile_builder(**kw):
        built.append(kw)
        return real_profile(**kw)
    monkeypatch.setattr(sandbox, "seatbelt_profile", profile_builder)
    monkeypatch.setattr(sandbox, "trusted_executable",
                        lambda *a, **kw: pytest.fail("the darwin plan must not look for bubblewrap"))
    with pytest.MonkeyPatch.context() as mp:  # sys.platform is darwin only for the planning itself
        mp.setattr(sys, "platform", "darwin")
        sc = scope.Scope([proj], home=home)
        deny = tools.sandbox_deny_paths(sc)
        plan = sandbox.wrap_command(["/bin/bash", "-c", "cat TINFOIL_API_KEY tinfoil_api_key"], cwd=proj,
                                    rw_roots=[proj], deny_paths=deny, network=False, home=home, env={})
    try:
        assert plan.argv[0] == sandbox.SANDBOX_EXEC  # planned, not refused
        key_real = os.path.realpath(key)
        assert len(built) == 1 and key_real in built[0]["any_case"]
        profile = plan.argv[plan.argv.index("-p") + 1]
        denied = profile.split(";; refused paths")[1]
        exact, below = sandbox.any_case_regexes(key_real)
        for rx in (exact, below):
            assert f"(regex #{sandbox.sbpl_string(rx)})" in denied
        for spelling in (key_real, key_real.lower(), key_real.upper()):
            assert re.search(exact, spelling) and re.search(below, spelling + "/x")
        params = dict(plan.argv[i + 1].split("=", 1) for i, a in enumerate(plan.argv) if a == "-D")
        assert key_real in params.values()  # and the exact path is denied as well
    finally:
        plan.cleanup()

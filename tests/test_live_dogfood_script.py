"""scripts/live_dogfood.py, offline: --list and --dry-run start nothing and touch no network, the cap stops a step
before it would pass, the ledger is appended to in its own format, and output is redacted. Every ledger here is a
temporary file."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "live_dogfood.py"


@pytest.fixture(scope="module")
def ld():
    spec = importlib.util.spec_from_file_location("live_dogfood", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["live_dogfood"] = mod  # dataclasses look the module up by name
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def no_children(ld, monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("a child process or the key was touched")

    monkeypatch.setattr(ld.subprocess, "run", refuse)
    monkeypatch.setattr(ld, "read_key", refuse)
    monkeypatch.setattr(ld, "Repl", refuse)


LEDGER = """# Phase 24 live ledger (cap 500,000 tokens total)

| # | when | what | model | in | out | total | running total | note |
|---|---|---|---|---|---|---|---|---|
| 0 | 2026-10-14 ~19:2x | unplanned probe | glm-5-3 | ~5,500 | 38 | ~5,538 | ~5,538 | accidental |
"""


def test_list_names_every_step(ld, no_children, capsys):
    assert ld.main(["--list"]) == 0
    out = capsys.readouterr().out
    for s in ld.STEPS:
        assert s.name in out
    assert len({s.name for s in ld.STEPS}) == len(ld.STEPS)


def test_dry_run_runs_nothing_and_writes_no_ledger(ld, no_children, tmp_path, capsys):
    ledger = tmp_path / "ledger.md"
    assert ld.main(["--dry-run", "--ledger", str(ledger)]) == 0
    out = capsys.readouterr().out
    assert "total estimate ~" in out and "SKIP" not in out
    assert not ledger.exists()


def test_dry_run_shows_what_the_cap_would_skip(ld, no_children, capsys):
    assert ld.main(["--dry-run", "--cap", "30000"]) == 0
    out = capsys.readouterr().out
    assert "SKIP (cap)" in out and " run " in out
    lines = [ln for ln in out.splitlines() if "SKIP (cap)" in ln or " run " in ln]
    first_skip = next(i for i, ln in enumerate(lines) if "SKIP (cap)" in ln)
    assert all("SKIP (cap)" in ln for ln in lines[first_skip:])  # the first skip stops the run


def test_every_step_has_a_bound_at_least_its_estimate(ld, capsys):
    assert ld.STEPS[0].name == "account" and ld.STEPS[0].critical
    for s in ld.STEPS:
        assert s.bound >= s.estimate, s.name
        assert s.conversations or s.estimate == 0, s.name  # only no-token steps go without
    full = sum(s.bound for s in ld.STEPS)
    assert all(fits for _, _, fits in ld.plan(ld.STEPS, full))
    assert not all(fits for _, _, fits in ld.plan(ld.STEPS, full - 1))
    assert ld.main(["--dry-run"]) == 0 and f"a cap of at least {full:,} runs every step" in capsys.readouterr().out


def test_conversation_bound(ld):
    assert ld.conversation_bound(0) == 0
    assert ld.conversation_bound(1) == ld.FIRST_PROMPT + ld.MAX_OUT
    two = 2 * ld.FIRST_PROMPT + (ld.MAX_OUT + ld.TOOL_OUT) + 2 * ld.MAX_OUT
    assert ld.conversation_bound(2) == two


def test_every_model_run_passes_max_turns(ld):
    """The bound counts requests per typed turn from --max-turns, so every child that talks to a model gets it."""
    import inspect

    for s in ld.STEPS:
        src = inspect.getsource(s.run)
        if s.conversations:
            assert '"--max-turns"' in src, s.name
        if "Repl(" in src or "run_json(" in src:
            assert '"--max-turns"' in src, s.name


def test_a_live_run_needs_a_cap_and_a_ledger(ld, no_children, tmp_path):
    for argv in ([], ["--cap", "100"], ["--ledger", str(tmp_path / "l.md")]):
        with pytest.raises(SystemExit, match="needs --cap and --ledger"):
            ld.main(argv)
    assert not (tmp_path / "l.md").exists()
    with pytest.raises(SystemExit, match="negative"):
        ld.main(["--cap", "-1", "--dry-run"])


def test_only_selects_and_rejects_unknown_steps(ld, no_children):
    assert [s.name for s in ld.select("chat,prices")] == ["chat", "prices"]
    with pytest.raises(SystemExit):
        ld.select("chat,nope")


def test_the_script_runs_as_a_program_offline():
    r = subprocess.run([sys.executable, str(SCRIPT), "--dry-run", "--only", "chat"], capture_output=True,
                       text=True, timeout=60)
    assert r.returncode == 0 and "chat" in r.stdout and "account" not in r.stdout


def test_budget(ld):
    b = ld.Budget(10_000)
    assert b.allows(10_000) and not b.allows(10_001)
    b.add(6_000)
    assert b.allows(4_000) and not b.allows(4_001) and b.left == 4_000
    b.add(-5)  # never goes down
    assert b.spent == 6_000
    with pytest.raises(ValueError):
        ld.Budget(-1)


def test_plan_stops_at_the_step_that_would_pass_the_cap(ld):
    steps = [ld.Step("a", "", 5, lambda c: None), ld.Step("b", "", 10, lambda c: None),
             ld.Step("c", "", 3, lambda c: None)]
    assert [(s.name, fits) for s, _, fits in ld.plan(steps, 9)] == [("a", True), ("b", False), ("c", False)]
    bounded = [ld.Step("a", "", 5, lambda c: None, conversations=(1,))]
    assert not ld.plan(bounded, ld.conversation_bound(1) - 1)[0][2]  # gated on the bound, not the estimate


def test_main_skips_steps_over_the_cap_and_ledgers_them(ld, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ld, "read_key", lambda p: "tk_" + "x" * 30)
    calls = []

    def step(name, tokens):
        def run(ctx):
            calls.append(name)
            return ld.Result(True, f"note with key {ctx.key}", ld.Usage(inp=tokens - 10, out=10))
        return run

    monkeypatch.setattr(ld, "STEPS", [ld.Step("one", "first", 100, step("one", 150)),
                                      ld.Step("two", "second", 100, step("two", 100)),
                                      ld.Step("three", "third", 10, step("three", 10))])
    ledger = tmp_path / "ledger.md"
    ledger.write_text(LEDGER)
    shh = tmp_path / "shh-code"
    shh.write_text("")
    code = ld.main(["--cap", "200", "--ledger", str(ledger), "--shh", str(shh), "--workdir", str(tmp_path)])
    assert code == 1  # a skipped step is not a pass
    assert calls == ["one"]  # 150 spent (over its bound of 100, which alone stops the run)
    rows = [ln for ln in ledger.read_text().splitlines() if ln.startswith("| ") and ln[2].isdigit()]
    assert len(rows) == 4
    assert rows[1].startswith("| 1 | ") and "| 140 | 10 | 150 | 5,688 |" in rows[1]
    assert rows[2].startswith("| 2 | ") and "SKIPPED (one used 150 tokens, over its bound 100" in rows[2]
    assert rows[3].startswith("| 3 | ") and "SKIPPED" in rows[3] and "| 5,688 |" in rows[3]
    text = ledger.read_text() + capsys.readouterr().out
    assert "tk_" not in text and "xxxxxxxx" not in text
    for log in (tmp_path).rglob("*.log"):
        assert "tk_" not in log.read_text()


def test_unreadable_usage_counts_at_the_bound(ld, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ld, "read_key", lambda p: "k" * 20)
    bound = ld.conversation_bound(2)
    monkeypatch.setattr(ld, "STEPS", [
        ld.Step("one", "", 10, lambda c: ld.Result(True, "fine", None), conversations=(2,)),
        ld.Step("two", "", 10, lambda c: pytest.fail("ran past the cap"), conversations=(1,)),
    ])
    ledger = tmp_path / "ledger.md"
    shh = tmp_path / "shh-code"
    shh.write_text("")
    assert ld.main(["--ledger", str(ledger), "--cap", str(bound + ld.conversation_bound(1) - 1), "--start-total",
                    "0", "--shh", str(shh), "--workdir", str(tmp_path)]) == 1
    text = ledger.read_text()
    assert f"| {bound:,} |" in text and "usage unreadable, counted at the bound" in text
    assert "SKIPPED (cap: spent" in text


def test_start_total_and_a_refusal_stop_the_run(ld, tmp_path, monkeypatch):
    monkeypatch.setattr(ld, "read_key", lambda p: "k" * 20)
    monkeypatch.setattr(ld, "STEPS", [
        ld.Step("one", "", 10, lambda c: ld.Result(False, "out of credit", ld.Usage(inp=5), stop=True)),
        ld.Step("two", "", 10, lambda c: pytest.fail("ran after a refusal")),
    ])
    ledger = tmp_path / "new" / "ledger.md"
    shh = tmp_path / "shh-code"
    shh.write_text("")
    assert ld.main(["--ledger", str(ledger), "--cap", "1000", "--start-total", "1000", "--shh", str(shh),
                    "--workdir", str(tmp_path)]) == 1
    text = ledger.read_text()
    assert "| # | when | what | model | in | out | total | running total | note |" in text
    assert "| 1,005 |" in text and "SKIPPED (Tinfoil refused" in text


def test_ledger_numbering_and_running_total(ld, tmp_path):
    p = tmp_path / "l.md"
    p.write_text(LEDGER)
    led = ld.Ledger(p)
    assert led.next_number() == 1 and led.last_running_total() == 5_538
    row = led.append(when="2026-10-15 10:00", what="a | b", model="glm-5-3",
                     usage=ld.Usage(inp=1_200, out=34, source="usage"), running=6_772, note="line\nbreak")
    assert row == "| 1 | 2026-10-15 10:00 | a \\| b | glm-5-3 | ~1,200 | ~34 | ~1,234 | 6,772 | line break |"
    assert p.read_text().endswith(row + "\n") and p.read_text().startswith(LEDGER)
    assert led.next_number() == 2 and led.last_running_total() == 6_772
    assert ld.Ledger(tmp_path / "none.md").last_running_total() == 0


def test_redaction(ld):
    key = "tk_" + "A1b2" * 10
    assert ld.redact(f"key={key}!") == "key=<redacted>!"
    assert ld.redact("my secret value here", ["secret value"]) == "my <redacted> here"
    assert ld.redact("Authorization: Bearer abcdefghijklmnop") == "Authorization: <redacted>"
    blob = "QUJD" * 15 + "=="
    assert ld.redact(f"x {blob} y") == "x <redacted> y"
    plain = "billed in 4.6K (2.0K cached) · out 120 · $0.0031 (web $0.002)"
    assert ld.redact(plain) == plain


def test_usage_parsing(ld):
    u = ld.parse_usage_line("context 3.1K/200K · billed in  12.4K (8.0K cached) · out 310 · $0.0123 "
                            "(sub-agents $0.004, web $0.002)")
    assert (u.inp, u.cached, u.out, u.cost, u.source) == (12_400, 8_000, 310, 0.0123, "usage")
    assert ld.parse_usage_line("billed in 1.2M · out 2K").total == 1_202_000
    assert ld.parse_usage_line("nothing here") is None
    j = ld.json_usage({"usage": {"input_tokens": 100, "output_tokens": 7, "cached_tokens": 50,
                                 "estimated_cost_usd": 0.001}})
    assert (j.total, j.cached, j.source) == (107, 50, "json")
    assert ld.json_usage({}) is None


def test_p_result_flags_refusals_and_failures(ld):
    r = ld.p_result({"status": "provider_refused"}, 5, "out of credit", True, "x")
    assert not r.ok and r.stop
    r = ld.p_result({"status": "done", "model": "gemma4-31b"}, 0, "", True, "fine")
    assert r.ok and not r.stop and r.model == "gemma4-31b"
    assert not ld.p_result({}, 0, "Traceback (most recent call last)", True, "x").ok


def test_key_file_must_be_private(ld, tmp_path, monkeypatch):
    monkeypatch.delenv(ld.KEY_ENV, raising=False)
    f = tmp_path / "KEY"
    f.write_text("tk_test_value_123\n")
    f.chmod(0o644)
    with pytest.raises(SystemExit):
        ld.read_key(f)
    f.chmod(0o600)
    assert ld.read_key(f) == "tk_test_value_123"
    monkeypatch.setenv(ld.KEY_ENV, "from-env-value")
    assert ld.read_key(f) == "from-env-value"


def test_children_get_a_temporary_home(ld, tmp_path, monkeypatch):
    monkeypatch.setenv("SHH_HOME", "/somewhere/real")
    monkeypatch.setenv("LEFTOVER_API_KEY", "nope")
    for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "my_api_key"):
        monkeypatch.setenv(k, "nope")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:3128")
    monkeypatch.setenv("SSL_CERT_FILE", "/etc/ssl/proxy-ca.pem")
    real_home = os.environ["HOME"]
    ctx = ld.Ctx(Path("/bin/true"), tmp_path, "tk_" + "z" * 20)
    env = ctx.env
    assert env["SHH_HOME"] == str(tmp_path / "shh-home")
    assert env["HOME"] == str(tmp_path / "home") != real_home and (tmp_path / "home").is_dir()
    for k in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME"):
        assert env[k].startswith(str(tmp_path))
    assert not [k for k in env if k.upper().endswith("_API_KEY") and k != ld.KEY_ENV]
    assert env[ld.KEY_ENV] == ctx.key
    assert env["HTTPS_PROXY"] == "http://proxy.example:3128" and env["SSL_CERT_FILE"] == "/etc/ssl/proxy-ca.pem"
    assert env["PATH"] == os.environ["PATH"]
    ctx.log("s", f"value {ctx.key}")
    assert "tk_" not in (tmp_path / "logs" / "s.log").read_text()


# ------------------------------------------------------------------------------------------- second review (F3)

class ScriptedRepl:
    """A stand-in for Repl: each typed line is echoed into the transcript, followed by the output scripted for
    the first key it starts with ("" otherwise)."""

    outputs: dict = {}

    def __init__(self, ctx, step, args, cwd, **kw):
        self.args, self.stuck, self.refused = list(args), False, False
        self.raw = ""
        ScriptedRepl.seen.append((step, list(args)))

    seen: list = []

    def start(self):
        return True

    def say(self, line, timeout=0, answers=None):
        out = next((v for k, v in self.outputs.items() if line.startswith(k)), "")
        self.raw += f"› {line}\n{out}\n"
        return True

    def transcript(self):
        return self.raw

    def has(self, needle):
        return needle in self.raw

    def usage(self):
        return None

    def close(self):
        pass


@pytest.fixture
def scripted(ld, tmp_path, monkeypatch):
    ScriptedRepl.seen, ScriptedRepl.outputs = [], {}
    monkeypatch.setattr(ld, "Repl", ScriptedRepl)
    runs = []
    replies = {}

    def fake_run(self, step, args, cwd, timeout=0):
        runs.append((step, list(args)))
        return replies.get(step, (0, "", ""))

    monkeypatch.setattr(ld.Ctx, "run", fake_run)
    ctx = ld.Ctx(Path("/bin/true"), tmp_path, "tk_" + "q" * 20)
    return ctx, runs, replies


NOT_MODEL_RUNS = ("sessions", "memory", "prices")


def test_every_child_command_line_carries_both_turn_limits_and_the_reply_cap(ld, scripted):
    ctx, runs, _ = scripted
    for s in ld.STEPS:
        s.run(ctx)
    children = [(st, a) for st, a in runs + ScriptedRepl.seen if a[0] not in NOT_MODEL_RUNS]
    assert {st for st, _ in children} == {s.name for s in ld.STEPS if s.name != "prices"}
    for step, argv in children:
        for flag in ("--max-turns", "--subagent-max-turns", "--max-tokens"):
            assert flag in argv, (step, flag)
        assert argv[argv.index("--max-tokens") + 1] == str(ld.MAX_OUT)


def test_code_mode_bounds_count_a_sub_agent_per_main_request(ld):
    by = {s.name: s for s in ld.STEPS}
    assert by["account"].bound == 2 * ld.conversation_bound(1)
    assert by["code"].bound == ld.conversation_bound(3) + 3 * ld.conversation_bound(ld.SUB_TURNS)
    assert by["subagent"].conversations == (2, 2, 2)
    web = by["web"]
    assert web.readers == 2 and web.allowance == ld.WEB_CHECK
    assert web.bound == ld.conversation_bound(4) + 2 * ld.READER_BOUND + ld.WEB_CHECK
    assert ld.READER_BOUND >= ld.FIRST_PROMPT + 40_000 // 4 + ld.MAX_OUT  # a full 40,000-character page fits


def test_a_p_step_that_starts_a_sub_agent_fails(ld):
    r = ld.p_result({"status": "done"}, 0, "● Agent [explore#1 · glm-5-3] look around", True, "fine")
    assert not r.ok and "unexpected Agent call" in r.note


def test_the_model_switch_needs_the_apps_own_success_line(ld):
    cmd = ld.MODEL_TO
    ok = f"› {cmd} --session-only\nAttesting…\n  ✓ quote: ok\nSwitched to deepseek-v4-1-flash.\n"
    assert ld.switched_to(ok, cmd, "deepseek-v4-1-flash")
    echo_only = f"› {cmd} --session-only\n  ✓ earlier check\n"  # the name only in the echo, ✓ from before
    assert not ld.switched_to(echo_only, cmd, "deepseek-v4-1-flash")
    failed = (f"› {cmd} --session-only\nATTESTATION FAILED: bad quote; staying on glm-5-3.\n"
              "Switched to deepseek-v4-1-flash.\n")
    assert not ld.switched_to(failed, cmd, "deepseek-v4-1-flash")


def test_s_model_checks_both_switches(ld, scripted):
    ctx, _, _ = scripted
    ScriptedRepl.outputs = {ld.MODEL_TO: "Switched to deepseek-v4-1-flash.",
                            ld.MODEL_BACK: "✓ verified tinfoil / glm-5-3 (attested 12s ago)\nSwitched to glm-5-3."}
    assert ld.s_model(ctx).ok
    ScriptedRepl.outputs = {ld.MODEL_TO: "ATTESTATION FAILED: x; staying on glm-5-3."}
    assert not ld.s_model(ctx).ok


def test_add_dir_listing_is_read_only_from_the_bare_command(ld, scripted, tmp_path):
    ctx, _, _ = scripted
    extra = (tmp_path / "projects" / "subagent-extra").resolve()
    ScriptedRepl.outputs = {"/add-dir ": f"Added {extra}", "Use the Agent tool": "● Agent [explore#1 · x] AUBERGINE",
                            "/usage": "sub-agents $0.01"}
    res = ld.s_subagent(ctx)
    assert "listed=False" in res.note and not res.ok  # the path was only echoed by the first /add-dir
    ScriptedRepl.outputs = {"/add-dir ": f"Added {extra}", "/add-dir": f"Directories:\n  {extra}",
                            "Use the Agent tool": "● Agent [explore#1 · x] AUBERGINE", "/usage": "sub-agents $0.01"}
    assert "listed=True" in ld.s_subagent(ctx).note


def test_a_stuck_turn_fails_the_step_and_counts_at_the_bound(ld):
    r = ld.Repl.__new__(ld.Repl)
    r.stuck, r.refused, r.raw = True, False, b""
    assert r.usage() is None  # nothing typed into a REPL that may still be busy
    res = ld.repl_result(r, True, "fine", ld.Usage(inp=5, source="usage"))
    assert not res.ok and res.usage is None and "did not finish in time" in res.note


def test_the_web_allowance_is_counted_and_noted(ld, tmp_path, monkeypatch):
    monkeypatch.setattr(ld, "read_key", lambda p: "k" * 20)
    monkeypatch.setattr(ld, "STEPS", [ld.Step("web", "", 10, lambda c: ld.Result(True, "fine", ld.Usage(inp=100,
                                              out=10, source="usage")), conversations=(1,), allowance=500)])
    ledger = tmp_path / "ledger.md"
    shh = tmp_path / "shh-code"
    shh.write_text("")
    assert ld.main(["--ledger", str(ledger), "--cap", "100000", "--start-total", "0", "--shh", str(shh),
                    "--workdir", str(tmp_path)]) == 0
    text = ledger.read_text()
    assert "| ~600 | ~10 | ~610 | 610 |" in text and "fixed 500-token allowance" in text


def test_the_ledger_model_cell_is_redacted(ld, tmp_path, monkeypatch):
    key = "tk_" + "m" * 30
    monkeypatch.setattr(ld, "read_key", lambda p: key)
    monkeypatch.setattr(ld, "STEPS", [ld.Step("one", "", 10, lambda c: ld.Result(True, "x", ld.Usage(inp=1),
                                                                                    model=f"model-{key}"))])
    ledger = tmp_path / "ledger.md"
    shh = tmp_path / "shh-code"
    shh.write_text("")
    ld.main(["--ledger", str(ledger), "--cap", "1000", "--shh", str(shh), "--workdir", str(tmp_path)])
    assert key not in ledger.read_text() and "model-<redacted>" in ledger.read_text()


def test_s_chat_leaves_room_for_a_tool_call_before_the_answer(ld, scripted):
    """A live run spent --max-turns 1 on a Calc call (42) and stopped before the answer, exit 3: the step passes
    2 now, and its bound counts both requests."""
    ctx, runs, replies = scripted
    replies["chat"] = (0, json.dumps({"result": "42", "status": "done"}), "")
    assert ld.s_chat(ctx).ok
    argv = next(a for st, a in runs if st == "chat")
    assert argv[argv.index("--max-turns") + 1] == "2"
    step = next(s for s in ld.STEPS if s.name == "chat")
    assert step.conversations == (2,) and step.bound >= ld.conversation_bound(2)


def test_s_account_wants_the_word_ok(ld, scripted):
    ctx, _, replies = scripted
    for answer, ok in (("OK.", True), ("ok", True), ("Okay, sure", False), ("BOOK", False)):
        replies["account"] = (0, json.dumps({"result": answer, "status": "done"}), "")
        assert ld.s_account(ctx).ok is ok, answer


def test_s_sealed_watches_home_and_xdg_and_wants_the_banner(ld, scripted):
    ctx, _, replies = scripted
    good = json.dumps({"result": "Read, Grep, Bash", "status": "done"})
    from shh_code.sealed import BANNER

    assert ld.SEALED_BANNER == BANNER
    replies["sealed"] = (0, good, BANNER + "\n")
    assert ld.s_sealed(ctx).ok
    replies["sealed"] = (0, good, "")
    assert not ld.s_sealed(ctx).ok  # no banner
    replies["sealed"] = (0, good, "error: --sealed cannot go with --no-sandbox")
    assert not ld.s_sealed(ctx).ok  # "sealed" alone is not the banner

    def writes_home(self, step, args, cwd, timeout=0):
        (ctx.user_home / "stray").write_text("x")
        return 0, good, BANNER

    import types
    ctx.run = types.MethodType(writes_home, ctx)
    res = ld.s_sealed(ctx)
    assert not res.ok and "untouched=False" in res.note


def test_s_sandbox_wants_exactly_the_one_ls(ld, scripted):
    ctx, _, replies = scripted
    good = json.dumps({"result": "2", "status": "done"})
    err = "● Bash(command='ls -1')\n  exit code: 0 · sandboxed · no network\n"
    replies["sandbox"] = (0, good, err)
    assert ld.s_sandbox(ctx).ok
    replies["sandbox"] = (0, good, err + "● Bash(command='cat ~/.netrc')\n")
    assert not ld.s_sandbox(ctx).ok
    ran = "\n  exit code: 0 · sandboxed · no network\n"
    for harmless in ("command='ls -1', timeout=5", "description='List the files', command='ls -1'",
                     "command='ls -1', sandbox=true, network=false"):
        replies["sandbox"] = (0, good, f"● Bash({harmless}){ran}")
        assert ld.s_sandbox(ctx).ok, harmless
    for bad in ("command='ls -1', network=true", "command='ls -1', sandbox=false", "command='ls -1', cwd='/'",
                "command='ls -1', timeout={\"a\": 1, \"b\": 2}", "command='ls -1"):
        replies["sandbox"] = (0, good, f"● Bash({bad}){ran}")
        assert not ld.s_sandbox(ctx).ok, bad
    assert ld.bash_commands("│  ▸ Bash(command='ls -1')\n") == ["ls -1"]
    assert ld.bash_commands("● Bash(command=\"echo 'x'\", timeout=3)\n") == ["echo 'x'"]


def test_children_get_no_tokens_or_secrets(ld, tmp_path, monkeypatch):
    for k in ("GITHUB_TOKEN", "CLIENT_SECRET", "MY_SECRET_VALUE", "SECRET_KEY", "HF_TOKEN"):
        monkeypatch.setenv(k, "nope")
    kept = {"HTTPS_PROXY": "http://proxy.example:3128", "SSL_CERT_FILE": "/etc/ssl/ca.pem",
            "REQUESTS_CA_BUNDLE": "/etc/ssl/ca.pem", "NODE_EXTRA_CA_CERTS": "/etc/ssl/ca.pem",
            "CURL_CA_BUNDLE": "/etc/ssl/ca.pem", "NO_PROXY": "localhost"}
    for k, v in kept.items():
        monkeypatch.setenv(k, v)
    env = ld.Ctx(Path("/bin/true"), tmp_path, "tk_" + "z" * 20).env
    assert not [k for k in env if "TOKEN" in k.upper() or "SECRET" in k.upper()]
    assert all(env[k] == v for k, v in kept.items())

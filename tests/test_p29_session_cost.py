"""A session's cost is the saved conversation's, not this run's: -c, -r and /resume start from what the
session's saved usage records say it cost before, /clear and /mode start a new session at zero, and a turn's
cost stays that turn's own."""
import json
import re

import pytest

from shh_code import cli, pricing
from shh_code.usage import ESTIMATED, MAIN, VERIFIED, UsageTracker
from test_session_cli import _store, env  # noqa: F401  (env is a fixture)

# how costs are worked out and shown, not Tinfoil's current list (conftest.fixed_price_table)
pytestmark = pytest.mark.usefixtures("fixed_price_table")

ONE, TWO = pricing.Price(1.0, 2.0), pricing.Price(10.0, 20.0)  # dollars per million tokens in / out


@pytest.fixture(autouse=True)
def priced(monkeypatch):
    monkeypatch.setitem(pricing.PRICES, "m-one", ONE)
    monkeypatch.setitem(pricing.PRICES, "m-two", TWO)


def run_json(env, capsys, *argv) -> dict:
    assert env.run(*argv, "--output-format", "json") == 0
    return json.loads(capsys.readouterr().out)["usage"]


def turn_lines(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if ln.startswith("turn in ")]


def dollars(text: str, label: str) -> float:
    """The amount after `label` ('session ', '· ≈') in a turn line."""
    m = re.search(re.escape(label) + r"\$([0-9.]+)", text)
    assert m, (label, text)
    return float(m.group(1))


def saved_usd(sid: str) -> float:
    return _store().load(sid).usage[-1]["session_total"]["usd"]


# ------------------------------------------------------------------ -c / -r


def test_continue_adds_the_earlier_runs_to_the_session_total_but_not_to_this_runs(env, capsys):
    env.replies("first answer " * 50)
    first = run_json(env, capsys, "-p", "hello there")
    assert first["session_cost_usd"] == first["estimated_cost_usd"] > 0
    env.replies("second answer")
    second = run_json(env, capsys, "-c", "-p", "and more")
    turn = second["turn_cost"]["usd"]
    assert second["estimated_cost_usd"] == pytest.approx(turn)  # this run is this one turn
    assert second["session_cost_usd"] == pytest.approx(first["session_cost_usd"] + turn)
    assert second["input_tokens"] < 2 * first["input_tokens"]  # this run's tokens only
    (f,) = env.files()
    totals = [u["session_total"] for u in _store().load(f.stem).usage]
    assert [t["usd"] for t in totals] == pytest.approx([first["session_cost_usd"], second["session_cost_usd"]])
    assert totals[-1]["requests"] == 2


def test_resume_by_id_turn_line_shows_the_whole_session_and_the_turn_alone(env, capsys):
    env.replies("first answer " * 50)
    env.run("-p", "hello there")
    (f,) = env.files()
    before = saved_usd(f.stem)
    capsys.readouterr()
    env.replies("second answer", "third answer")
    assert env.run("-r", f.stem[:8], lines=["more please", "and again", "/usage", "/exit"], interactive=True) == 0
    out = capsys.readouterr().out
    first, second = turn_lines(out)
    t1, t2 = dollars(first, "≈"), dollars(second, "≈")
    # the first turn after the resume: that turn only, not the earlier sum (which would be about twice `before`;
    # the REPL's system prompt is a little longer than -p's, since it mentions "! <command>")
    assert t1 < 1.5 * before
    assert dollars(first, "session (incl. resumed) ") == pytest.approx(before + t1, abs=1e-3)
    assert dollars(second, "session (incl. resumed) ") == pytest.approx(before + t1 + t2, abs=1e-3)
    table = out[out.index("last turn"):]
    assert re.search(r"^ earlier runs\s+4\.5K\s+163", table, re.M)  # the earlier tokens, without a last turn (the system prompt sets the 4.5K)
    assert "this session in all (earlier runs $" in table and ", this run $" in table
    assert "comes from the session's saved usage records" in table
    assert saved_usd(f.stem) == pytest.approx(before + t1 + t2, abs=1e-3)


def test_usage_right_after_a_resume_shows_the_earlier_runs(env, capsys):
    env.replies("first answer " * 50)
    env.run("-p", "hello there")
    capsys.readouterr()
    assert env.run("-c", lines=["/usage", "/exit"], interactive=True) == 0
    out = capsys.readouterr().out
    assert "No requests yet." not in out
    assert "(earlier runs $0.0049, this run nothing yet)" in out  # estimated from the prompt length


# ------------------------------------------------------------------ /resume, /clear, /mode


def test_repl_resume_replaces_the_previous_sessions_earlier_cost(env, capsys):
    env.replies("short")
    env.run("-p", "session a")
    env.replies("longer")
    env.run("-p", "session b " + "padding " * 8000)
    by_title = {_store().load(p.stem).title[:9]: p.stem for p in env.files()}
    a, b = by_title["session a"], by_title["session b"]
    a_usd, b_usd = saved_usd(a), saved_usd(b)
    assert b_usd > 2 * a_usd
    capsys.readouterr()
    env.replies("in a", "in b")
    assert env.run("-r", a[:8], lines=["go on in a", f"/resume {b[:8]}", "go on in b", "/exit"],
                   interactive=True) == 0
    first, second = turn_lines(capsys.readouterr().out)
    assert dollars(first, "session (incl. resumed) ") == pytest.approx(a_usd + dollars(first, "≈"), abs=1e-3)
    t = dollars(second, "≈")
    assert t < 1.5 * b_usd  # the turn after /resume is its own (b's cost on top would make it about twice b_usd)
    assert dollars(second, "session (incl. resumed) ") == pytest.approx(b_usd + t, abs=1e-3)  # b's earlier cost, not a's on top
    assert saved_usd(b) == pytest.approx(b_usd + t, abs=1e-3)


def test_clear_starts_the_new_session_at_zero(env, capsys):
    env.replies("first answer " * 50)
    env.run("-p", "hello there")
    capsys.readouterr()
    env.replies("one", "two")
    assert env.run("-c", lines=["more", "/clear", "/usage", "fresh start", "/exit"], interactive=True) == 0
    out = capsys.readouterr().out
    first, second = turn_lines(out)
    assert dollars(first, "session (incl. resumed) ") > dollars(first, "≈")
    assert dollars(second, "session ") == dollars(second, "≈")  # the new session is this one turn
    assert "No requests yet." in out[out.index("Conversation cleared."):]  # /usage right after /clear
    new = next(p.stem for p in env.files() if _store().load(p.stem).title == "fresh start")
    assert saved_usd(new) == pytest.approx(dollars(second, "≈"), abs=1e-3)


def test_mode_switch_starts_the_new_session_at_zero(env, capsys):
    env.replies("first answer " * 50)
    env.run("-p", "hello there")
    capsys.readouterr()
    assert env.run("-c", lines=["/mode chat", "/usage", "/exit"], interactive=True) == 0
    out = capsys.readouterr().out
    assert "No requests yet." in out[out.index("Switched to chat mode"):]


# ------------------------------------------------------------------ the tracker and the records


def tracker(prices=None) -> UsageTracker:
    t = UsageTracker(32_000)
    t.prices = {"m-one": ONE, "m-two": TWO} if prices is None else prices
    return t


def test_a_restored_total_matches_live_accounting_across_models_sub_agents_and_web(tmp_path):
    live = tracker()
    live.begin_turn()
    live.record(MAIN, 100_000, 10_000, 40_000, model="m-one")
    live.record("explore#1", 50_000, 5_000, model="m-two")
    live.record_search(MAIN)
    live.record("web-reader#1", 20_000, 1_000, model="m-one")
    live.begin_turn()
    live.record(MAIN, 200_000, 3_000, model="m-two", provenance=ESTIMATED)  # after a /model switch
    live.record("explore#2", 1_000, 100, model="unpriced-model")
    snap = live.snapshot()
    resumed = tracker()
    resumed.new_session(resumed.earlier_from([{"type": "meta", "model": "m-one"},
                                              {"type": "usage", "turn": 2, "session_total": snap}]))
    assert resumed.cost_breakdown() == pytest.approx(live.cost_breakdown())
    assert resumed.cost_text() == live.cost_text() and resumed.cost_text().endswith("web $0.077)")
    assert "+" in resumed.cost_text()  # the unpriced sub-agent's part carries over
    assert resumed.session_text() == live.session_text()  # tokens, est. mark included
    assert resumed.turn_cost_text(resumed.begin_turn()) == ""  # nothing of it in the next turn
    resumed.record(MAIN, 1_000, 100, model="m-one")
    assert resumed.turn_cost_text((0, 0, 0)) == "$0.0012"
    assert resumed.cost()[0] == pytest.approx(live.cost()[0] + 0.0012)
    assert resumed.cost(earlier=False)[0] == pytest.approx(0.0012)


def test_old_records_without_a_session_total_are_priced_again_per_model():
    records = [
        {"type": "meta", "model": "m-one"},
        {"type": "subagent_summary", "label": "explore#1", "model": "m-two"},
        {"type": "usage", "turn": 1, "tokens_in": 3_000_000, "tokens_out": 0, "cached": 0, "requests": 3,
         "provenance": VERIFIED, "agents": {MAIN: {"tokens_in": 1_000_000, "tokens_out": 0, "cached": 0},
                                            "explore#1": {"tokens_in": 1_000_000, "tokens_out": 0, "cached": 0},
                                            "web-reader#1": {"tokens_in": 1_000_000, "tokens_out": 0, "cached": 0}}},
        {"type": "audit", "turn": 1},
        {"type": "model_switch", "from": "m-one", "to": "m-two"},
        {"type": "usage", "turn": 2, "tokens_in": 1_000_000, "tokens_out": 0, "cached": 0, "requests": 1,
         "provenance": VERIFIED, "agents": {MAIN: {"tokens_in": 1_000_000, "tokens_out": 0, "cached": 0}}},
    ]
    t = tracker()
    e = t.earlier_from(records)
    assert e is not None and e.repriced and e.complete
    assert (e.usd, e.sub, e.web) == pytest.approx((1 + 10 + 1 + 10, 10, 1))  # explore#1 at its own model
    assert e.tokens.requests == 4 and e.tokens.prompt == 4_000_000
    t.new_session(e)
    assert t.cost_text() == "$22.00 (sub-agents $10.00, web $1.00)"
    assert "priced again from their token counts" in t.cost_note()


def test_old_records_missing_fields_mark_the_total_incomplete_instead_of_failing():
    meta = {"type": "meta", "model": "m-one"}
    t = tracker()
    assert t.earlier_from([meta]) is None  # no usage records: nothing earlier
    assert t.earlier_from([]) is None
    e = t.earlier_from([meta, {"type": "usage", "turn": 1}])  # no counts at all
    assert e is not None and not e.complete and e.usd is None
    e = t.earlier_from([meta, {"type": "usage", "turn": 1, "tokens_in": 1_000_000, "tokens_out": 0}])
    assert e.usd == pytest.approx(1.0) and e.complete  # no agents breakdown: priced as the main agent
    assert e.tokens.provenance == ESTIMATED  # no provenance saved: the weakest
    e = t.earlier_from([meta, {"type": "usage", "turn": 1, "tokens_in": 10, "tokens_out": 0,
                               "agents": {MAIN: "junk"}}])
    assert not e.complete
    web = [meta, {"type": "usage", "turn": 1, "tokens_in": 1_000_000, "tokens_out": 0},
           {"type": "audit", "turn": 1, "web": [{"tool": "WebSearch", "backend": "tinfoil"}]}]
    e = t.earlier_from(web)  # its web calls were not counted in the record: a floor, so "+"
    assert e.usd == pytest.approx(1.0) and not e.complete
    t.new_session(e)
    assert t.cost_text() == "$1.00+"
    e = t.earlier_from([{"type": "meta"}, {"type": "usage", "turn": 1, "tokens_in": 5, "tokens_out": 5}])
    assert e.usd is None and not e.complete  # no model known: unpriced
    e = t.earlier_from([meta, {"type": "usage", "session_total": {"usd": "x", "tokens_in": -1}}])
    assert e.usd is None and not e.complete and e.tokens.prompt == 0  # a damaged total


def test_a_session_total_then_newer_old_style_records_are_added_up():
    t = tracker()
    e = t.earlier_from([{"type": "meta", "model": "m-one"},
                        {"type": "usage", "session_total": {"usd": 0.5, "complete": True, "requests": 2,
                                                            "tokens_in": 10, "tokens_out": 1}},
                        {"type": "usage", "tokens_in": 1_000_000, "tokens_out": 0, "requests": 1}])
    assert e.usd == pytest.approx(1.5) and e.complete and e.tokens.requests == 3


def test_new_session_drops_the_old_sessions_requests_and_earlier_part():
    t = tracker()
    t.begin_turn()
    t.record(MAIN, 1_000_000, 0, model="m-one")
    t.record_fetch(MAIN)
    t.new_session(t.earlier_from([{"type": "meta", "model": "m-one"},
                                  {"type": "usage", "session_total": {"usd": 2.0, "complete": True, "requests": 1,
                                                                      "tokens_in": 5, "tokens_out": 5}}]))
    assert t.cost()[0] == pytest.approx(2.0) and t.agents() == [] and t.context() is None
    t.new_session()
    assert t.cost() == (None, True) and t.session().requests == 0 and t.table() == "No requests yet."
    assert t.cost_text() == "" and t.cost_note() == ""
    assert t.turn_cost_text(t.begin_turn()) == ""  # the first turn of the new session starts at zero


def test_sealed_resume_is_still_refused(env, capsys):
    env.run("-p", "hello there")
    assert env.run("--sealed", "-c", "-p", "x") == cli.EXIT_USAGE
    assert "cannot resume a saved session" in capsys.readouterr().err


# ------------------------------------------------------------------ review fixes: damaged records never stop a resume

META = {"type": "meta", "model": "m-one"}


@pytest.mark.parametrize("bad", [
    {"type": "usage", "turn": 1, "tokens_in": 10, "tokens_out": 1, "provenance": ["verified"]},  # unhashable
    {"type": "usage", "turn": [1], "tokens_in": 10, "tokens_out": 1},  # unhashable turn
    {"type": "usage", "turn": 1, "tokens_in": 10**400, "tokens_out": 1},  # no float holds it
    {"type": "usage", "session_total": {"tokens_in": 10**400, "usd": 10**400, "provenance": ["x"], "requests": 1}},
    {"type": "usage", "session_total": {"usd": 1e300, "requests": 1}},
    {"type": "usage", "turn": 1, "tokens_in": 10, "tokens_out": 1, "agents": {"main": {"tokens_in": 10**400}}},
])
def test_damaged_usage_records_give_an_incomplete_total_not_an_error(bad):
    t = UsageTracker()
    t.prices = {"m-one": ONE}
    e = t.earlier_from([META, {"type": "audit", "turn": 1, "web": [{"backend": "tinfoil"}]}, bad])
    assert e is not None and e.complete is False
    assert e.tokens.prompt <= 10**15 and (e.usd is None or e.usd <= 10**15)


@pytest.mark.parametrize("audit", [
    {"type": "audit", "turn": [1], "web": [{"backend": "tinfoil"}]},  # unhashable turn
    {"type": "audit", "turn": 1, "web": 5},  # truthy, not iterable
    {"type": "audit", "turn": 1, "web": "web"},  # a string, not a list of calls
])
def test_damaged_audit_records_do_not_stop_a_resume(audit):
    t = UsageTracker()
    t.prices = {"m-one": ONE}
    e = t.earlier_from([META, audit, {"type": "usage", "turn": 1, "tokens_in": 1_000_000, "tokens_out": 0}])
    assert e is not None and e.usd == pytest.approx(1.0)


def test_any_error_while_reading_earlier_records_gives_an_incomplete_total(monkeypatch):
    t = UsageTracker()

    def boom(*a, **k):
        raise RuntimeError("bug")

    monkeypatch.setattr(t, "_earlier_from", boom)
    e = t.earlier_from([META])
    assert e is not None and e.complete is False and e.usd is None


def test_old_records_without_requests_do_not_mark_tokens_estimated():
    t = UsageTracker()
    t.prices = {"m-one": ONE}
    e = t.earlier_from([META, {"type": "usage", "turn": 1, "tokens_in": 0, "tokens_out": 0, "requests": 0,
                               "provenance": None},
                        {"type": "usage", "turn": 2, "tokens_in": 100, "tokens_out": 5, "requests": 1,
                         "provenance": VERIFIED}])
    assert e.tokens.provenance == VERIFIED and e.tokens.requests == 1
    e = t.earlier_from([META, {"type": "usage", "turn": 1, "requests": 0, "provenance": None}])
    assert e.tokens.provenance is None and e.complete is True
    total = t.earlier_from([META, {"type": "usage", "session_total": {"requests": 0, "provenance": "estimated",
                                                                       "usd": 0.0, "complete": True}}])
    assert total.tokens.provenance is None


def test_an_earlier_cost_without_requests_still_has_its_row():
    t = UsageTracker()
    t.new_session(t.earlier_from([META, {"type": "usage", "session_total": {"usd": 0.25, "complete": True}}]))
    table = t.table()
    assert "earlier runs" in table and "$0.25" in table


@pytest.mark.parametrize("bad", [{"usd": "0.5"}, {"usd": 1e300}, {"usd": -1.0}, {"usd": None},
                                 {"usd": 0.5, "sub_agents_usd": "0.1"}, {"usd": 0.5, "web_usd": -2},
                                 {"usd": 0.5, "sub_agents_usd": 1e300}])
def test_a_damaged_saved_cost_marks_the_total_as_partly_priced(bad):
    t = tracker()
    total = {"complete": True, "requests": 2, "tokens_in": 10, "tokens_out": 1, **bad}
    e = t.earlier_from([{"type": "meta", "model": "m-one"}, {"type": "usage", "session_total": total}])
    assert not e.complete, bad
    t.new_session(e)
    assert t.cost_text() == ("$0.50+" if e.usd is not None else ""), t.cost_text()  # a known part: "+"

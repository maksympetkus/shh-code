"""Per-turn cost at the agent level: each turn's cost starts where the previous turn's line left off, so the
turn lines add up to the session total even when a turn is cut off by Ctrl-C, a /compact runs between turns
or a sub-agent's request lands after its turn ended."""
import threading

import pytest

from shh_code import cli, pricing
from test_agent_loop import call, make_agent
from test_p11_compact_fakes import is_summary_request, make as make_compacting

# how costs are worked out and shown, not Tinfoil's current list (conftest.fixed_price_table)
pytestmark = pytest.mark.usefixtures("fixed_price_table")


@pytest.fixture(autouse=True)
def priced(monkeypatch):
    # the scripted models have no price: every model costs $1 in / $2 out per million tokens
    monkeypatch.setattr(pricing, "price_for", lambda model, prices=None: pricing.Price(1.0, 2.0))


def turn_lines(text):
    return [ln for ln in text.splitlines() if ln.startswith("turn in ")]


def turn_usd(agent):
    """The cost the last turn's line showed, as -p json reports it."""
    return cli.usage_summary(agent)["turn_cost"]["usd"]


def session_usd(agent):
    return agent.usage.cost()[0]


def ctrl_c_after_the_reply_is_recorded(agent, monkeypatch):
    """Ctrl-C right after the reply was verified and counted, outside the places that turn it into a
    "cancelled" result: run_turn re-raises it."""
    record = agent._record_usage

    def then_ctrl_c(*a, **k):
        record(*a, **k)
        raise KeyboardInterrupt

    monkeypatch.setattr(agent, "_record_usage", then_ctrl_c)


def test_a_turn_cut_off_by_ctrl_c_still_shows_its_cost_and_the_sums_hold(tmp_path, monkeypatch):
    agent, _, out, _ = make_agent(tmp_path, [call("Write", path=str(tmp_path / "f"), content="x"), "fine"])
    ctrl_c_after_the_reply_is_recorded(agent, monkeypatch)
    with pytest.raises(KeyboardInterrupt):
        agent.run_turn("write it")
    lines = turn_lines(out.getvalue())
    assert len(lines) == 1  # printed once, before the interruption went up to the caller
    first = turn_usd(agent)
    assert first and first == pytest.approx(session_usd(agent))
    monkeypatch.undo()
    monkeypatch.setattr(pricing, "price_for", lambda model, prices=None: pricing.Price(1.0, 2.0))
    assert agent.run_turn("and now?").ok
    assert len(turn_lines(out.getvalue())) == 2
    assert first + turn_usd(agent) == pytest.approx(session_usd(agent))


def test_ctrl_c_before_the_line_folds_the_cost_into_the_next_turn(tmp_path, monkeypatch):
    agent, _, out, _ = make_agent(tmp_path, [call("Write", path=str(tmp_path / "f"), content="x"), "fine"])
    ctrl_c_after_the_reply_is_recorded(agent, monkeypatch)
    monkeypatch.setattr(agent, "_show_turn_usage", lambda: None)  # a second Ctrl-C: the line never made it out
    with pytest.raises(KeyboardInterrupt):
        agent.run_turn("write it")
    lost = session_usd(agent)
    monkeypatch.undo()
    monkeypatch.setattr(pricing, "price_for", lambda model, prices=None: pricing.Price(1.0, 2.0))
    assert agent.run_turn("and now?").ok
    assert lost and turn_usd(agent) == pytest.approx(session_usd(agent)) and turn_usd(agent) > lost


def test_compact_between_turns_counts_towards_the_next_turn(tmp_path):
    def respond(messages, kw, backend):
        if is_summary_request(messages):
            return "SUMMARY"
        return "answer " + "words " * 200

    agent, b, out = make_compacting(tmp_path, respond)
    costs = []
    for q in ("one", "two", "three"):
        assert agent.run_turn(q).ok
        costs.append(turn_usd(agent))
    before = session_usd(agent)
    assert agent.compact().ok
    compact_cost = session_usd(agent) - before
    assert compact_cost > 0
    assert agent.run_turn("four").ok
    costs.append(turn_usd(agent))
    assert sum(costs) == pytest.approx(session_usd(agent))
    assert costs[-1] > compact_cost  # the summary's cost is in the fourth turn's line
    assert len(turn_lines(out.getvalue())) == 4


def test_sub_agent_cost_landing_after_its_turn_goes_on_the_next_line(tmp_path):
    agent, _, out, _ = make_agent(tmp_path, ["first", "second"])
    assert agent.run_turn("hi").ok
    first = turn_usd(agent)
    # a sub-agent that went on after its turn ended records its last request from its own thread
    late = threading.Thread(target=agent.usage.record, args=("explore#1", 10_000, 500), kwargs={"model": "m"})
    late.start()
    late.join()
    assert agent.run_turn("again").ok
    second = turn_usd(agent)
    assert first + second == pytest.approx(session_usd(agent))
    assert second == pytest.approx(cli.usage_summary(agent)["turn_cost"]["usd"])
    assert cli.usage_summary(agent)["turn_cost"]["sub_agents_usd"] == pytest.approx(0.011)
    last = turn_lines(out.getvalue())[-1]
    assert "(sub-agents $0.011)" in last and "session $" in last


def test_turn_line_labels_the_session_total_and_drops_its_breakdown(tmp_path):
    agent, _, out, _ = make_agent(tmp_path, ["first"])
    agent.usage.record("explore#1", 10_000, 500, model="m")  # before the turn: folded into it
    assert agent.run_turn("hi").ok
    last = turn_lines(out.getvalue())[-1]
    turn_part, _, session_part = last.partition(" · context ")
    assert "(sub-agents $0.011)" in turn_part
    assert session_part.endswith(f"session {pricing.fmt_usd(session_usd(agent))}")
    assert last.count("$") == 3 and "sub-agents" not in session_part


def test_turn_line_fits_80_columns_on_a_terminal(tmp_path, monkeypatch):
    import os
    import shutil

    agent, _, out, _ = make_agent(tmp_path, ["first"])
    monkeypatch.setattr("shh_code.ui._isatty", lambda stream: True)
    monkeypatch.setattr(shutil, "get_terminal_size", lambda fallback=None: os.terminal_size((80, 24)))
    agent.usage.record("explore#1", 10_000, 500, model="m")
    agent.usage.record_search("main")
    assert agent.run_turn("hi").ok
    last = turn_lines(out.getvalue())[-1]
    assert len(last) < 80 and last.startswith("turn in ") and "(sub-agents $0.011, web $0.055)" in last


def test_a_failing_usage_line_does_not_replace_the_ctrl_c(tmp_path, monkeypatch):
    agent, _, _, _ = make_agent(tmp_path, ["never finished"])
    ctrl_c_after_the_reply_is_recorded(agent, monkeypatch)

    def broken():
        raise RuntimeError("usage line broke")

    monkeypatch.setattr(agent, "_show_turn_usage", broken)
    with pytest.raises(KeyboardInterrupt):
        agent.run_turn("hi")


def test_ctrl_c_right_after_the_line_waits_until_the_span_is_settled(tmp_path, monkeypatch):
    import signal

    agent, _, out, _ = make_agent(tmp_path, ["first", "second"])
    parts = agent.ui.parts
    hits = []

    def then_sigint(items, *a, **k):
        parts(items, *a, **k)
        if items and items[0][0].startswith("turn in ") and not hits:
            hits.append(1)
            signal.raise_signal(signal.SIGINT)  # a real Ctrl-C between the line and the settling

    monkeypatch.setattr(agent.ui, "parts", then_sigint)
    with pytest.raises(KeyboardInterrupt):
        agent.run_turn("hi")
    first = turn_usd(agent)
    assert hits and len(turn_lines(out.getvalue())) == 1 and first == pytest.approx(session_usd(agent))
    assert agent.run_turn("again").ok
    assert first + turn_usd(agent) == pytest.approx(session_usd(agent))  # not counted on both lines


def test_ctrl_c_while_the_line_is_written_folds_the_cost_into_the_next_turn(tmp_path, monkeypatch):
    agent, _, out, _ = make_agent(tmp_path, ["first", "second"])
    parts = agent.ui.parts
    hits = []

    def interrupted_once(items, *a, **k):
        if items and items[0][0].startswith("turn in ") and not hits:
            hits.append(1)
            raise KeyboardInterrupt  # Ctrl-C after the cost was worked out, before the line was out
        return parts(items, *a, **k)

    monkeypatch.setattr(agent.ui, "parts", interrupted_once)
    with pytest.raises(KeyboardInterrupt):
        agent.run_turn("hi")
    assert hits and not turn_lines(out.getvalue())
    lost = session_usd(agent)
    assert agent.run_turn("again").ok
    assert len(turn_lines(out.getvalue())) == 1
    assert lost and turn_usd(agent) == pytest.approx(session_usd(agent)) and turn_usd(agent) > lost


def test_turn_tokens_cover_the_same_span_as_the_turn_cost(tmp_path):
    from shh_code.usage import fmt

    agent, _, out, _ = make_agent(tmp_path, ["first", "second"])
    assert agent.run_turn("hi").ok
    agent.usage.record("explore#1", 10_000, 500, model="m")  # lands after the line: on the next one, both
    assert agent.run_turn("again").ok
    span = agent.usage.span_totals(agent.turn_cost_mark, agent.turn_cost_end)
    assert span.requests == 2 and span.prompt > 10_000 and span.completion > 500
    assert agent.usage.turn_totals().requests == 1  # by turn number the late request belongs to the first
    last = turn_lines(out.getvalue())[-1]
    assert last.startswith(f"turn in {fmt(span.prompt)} / out {fmt(span.completion)}")
    assert "(sub-agents $0.011)" in last


def test_turn_line_is_ascii_without_utf8(tmp_path):
    agent, _, out, _ = make_agent(tmp_path, ["first"])
    agent.ui.utf8 = False
    agent.usage.record("explore#1", 10_000, 500, model="m")
    agent.usage.record_search("main")
    assert agent.run_turn("hi").ok
    last = turn_lines(out.getvalue())[-1]
    assert "(sub-agents $0.011, web $0.055)" in last and " - session $" in last
    assert last.isascii()  # the turn line only: the ✓ and timing lines are not folded (yet)


def test_usage_last_turn_agrees_with_the_turn_line_after_a_compact(tmp_path):
    """/usage's "last turn" counts what the latest turn line counted: a /compact between turns is in both."""
    def respond(messages, kw, backend):
        if is_summary_request(messages):
            return "SUMMARY"
        return "answer " + "words " * 200

    agent, b, out = make_compacting(tmp_path, respond)
    for q in ("one", "two", "three"):
        assert agent.run_turn(q).ok
    third = agent.usage.last_turn_totals()
    assert turn_lines(out.getvalue())[-1].startswith(third.summary("turn", note=False))
    assert agent.compact().ok
    # before the next turn, "last turn" is still what the third turn's line showed
    assert agent.usage.last_turn_totals() == third
    assert agent.run_turn("four").ok
    last = agent.usage.last_turn_totals()
    assert last.requests == agent.usage.turn_totals().requests + 1  # the summary request too
    assert turn_lines(out.getvalue())[-1].startswith(last.summary("turn", note=False))
    table = agent.usage.table()
    row = next(ln for ln in table.splitlines() if ln.startswith(" main"))
    assert row.split()[1:3] == [pricing_free_fmt(last.prompt), pricing_free_fmt(last.completion)]


def pricing_free_fmt(n):
    from shh_code.usage import fmt
    return fmt(n)

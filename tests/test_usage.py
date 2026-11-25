"""Token and context accounting: the tracker, its provenance marks, and where the numbers are shown."""
import io
import threading

import pytest

from shh_code import cli, ehbp, pricing
from shh_code.agent import Agent
from shh_code.backends.base import WAIT, ModelInfo
from shh_code.permissions import Permissions
from shh_code.status import StatusLine
from shh_code.ui import UI
from shh_code.usage import ESTIMATED, UNVERIFIED, VERIFIED, UsageTracker, context_window, fmt, level, weakest
from test_status import FakeTTY
from test_subagents import Script, make, tc, without_context
from test_tinfoil_backend import Enclave, chunk, make_backend, sse

# how costs are worked out and shown, not Tinfoil's current list (conftest.fixed_price_table)
pytestmark = pytest.mark.usefixtures("fixed_price_table")


def usage(prompt, completion, cached=None):
    u = {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}
    if cached is not None:
        u["prompt_tokens_details"] = {"cached_tokens": cached}
    return u


# ------------------------------------------------------------------ the tracker

def test_formatting():
    assert [fmt(n) for n in (0, 950, 1000, 12_340, 99_960, 128_000, 262_144, 1_000_000, 1_540_000)] == \
        ["0", "950", "1K", "12.3K", "100K", "128K", "262K", "1M", "1.5M"]


def test_aggregation_per_agent_turn_and_session():
    t = UsageTracker(100_000, window_assumed=False)
    t.begin_turn()
    t.record("main", 1000, 100, 0)
    t.record("explore#1", 500, 50, 200)
    t.begin_turn()
    t.record("main", 3000, 300, 1000)
    t.record("general#2", 700, 70, 0)
    assert t.agents() == ["main", "explore#1", "general#2"]
    s = t.session()
    assert (s.prompt, s.completion, s.cached, s.requests) == (5200, 520, 1200, 4)
    turn = t.turn_totals()
    assert (turn.prompt, turn.completion, turn.cached) == (3700, 370, 1000)
    assert t.turn_totals("main").prompt == 3000 and t.turn_totals("explore#1").requests == 0
    assert t.turn_totals(turn=1).prompt == 1500
    assert t.session("main").completion == 400
    # context use is the last request's prompt, per agent
    assert t.context() == (3000, 3.0, VERIFIED) and t.context("explore#1")[0] == 500
    assert t.context_text() == ("context 3K of 100K (3%)", None)
    assert t.session_text() == "billed in 5.2K (1.2K cached) · out 520"


def test_concurrent_recording_is_exact():
    t = UsageTracker()
    t.begin_turn()
    start = threading.Barrier(16)

    def work(i):
        start.wait()
        for _ in range(500):
            t.record(f"general#{i}", 3, 2, 1)
    threads = [threading.Thread(target=work, args=(i,)) for i in range(16)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    s = t.session()
    assert (s.prompt, s.completion, s.cached, s.requests) == (16 * 1500, 16 * 1000, 16 * 500, 8000)
    assert all(t.session(f"general#{i}").requests == 500 for i in range(16))


def test_provenance_weakest_wins():
    assert weakest(VERIFIED, UNVERIFIED) == UNVERIFIED
    assert weakest(UNVERIFIED, ESTIMATED, VERIFIED) == ESTIMATED
    assert weakest(None, VERIFIED) == VERIFIED and weakest() is None
    t = UsageTracker(1000, window_assumed=False)
    t.record("main", 10, 1, provenance=VERIFIED)
    assert t.session_text() == "billed in 10 · out 1"
    t.record("explore#1", 10, 1, provenance=UNVERIFIED)
    assert t.session_text().endswith(" unverified")
    assert t.context_text()[0] == "context 10 of 1K (1%)"  # main's own last request was verified
    t.record("main", 20, 1, provenance=ESTIMATED)
    assert t.session_text().endswith(" est.") and t.context_text()[0].endswith(" est.")
    with pytest.raises(ValueError):
        t.record("main", 1, 1, provenance="trusted")


def test_estimate_when_the_server_sends_no_usage():
    t = UsageTracker()
    msgs = [{"role": "system", "content": "x" * 40}, {"role": "user", "content": "y" * 41}]
    r = t.record_response("main", None, VERIFIED, messages=msgs, reply_chars=9)
    assert (r.prompt, r.completion, r.cached, r.provenance) == (21, 3, 0, ESTIMATED)
    # a usage dict without both counts (total_tokens only) is estimated too
    assert t.record_response("main", {"total_tokens": 5}, UNVERIFIED, messages=msgs, reply_chars=0).provenance \
        == ESTIMATED
    r = t.record_response("main", usage(100, 7, 60), UNVERIFIED, messages=msgs, reply_chars=0)
    assert (r.prompt, r.completion, r.cached, r.provenance) == (100, 7, 60, UNVERIFIED)


def test_context_window_from_model_list_or_fallback():
    assert context_window(ModelInfo("e2ee-x", "NEAR", 262_144)) == (262_144, False)
    assert context_window(ModelInfo("glm-5-3", "Tinfoil")) == (1_048_576, True)
    assert context_window("unknown-model") == (128_000, True)
    t = UsageTracker()
    t.set_model(ModelInfo("glm-5-3", "Tinfoil"))
    t.record("main", 12_300, 10)
    assert t.context_text()[0] == "context 12.3K of 1M? (1%)"


@pytest.mark.parametrize("prompt,colour", [(800, None), (801, "yellow"), (950, "yellow"), (951, "red")])
def test_context_colour_thresholds(prompt, colour):
    t = UsageTracker(1000, window_assumed=False)
    t.record("main", prompt, 1)
    assert t.context_text()[1] == colour
    assert level(None) is None


# ------------------------------------------------------------------ status line

def drawn(t, color):
    err = FakeTTY()
    st = StatusLine(err, enabled=True, color=color, animate=False)
    st.set_segment("usage", t.status_variants)
    st.set(WAIT)
    return err.getvalue()


def test_status_line_shows_usage_and_colours_context(monkeypatch):
    import shutil
    monkeypatch.setattr(shutil, "get_terminal_size", lambda fallback: type("S", (), {"columns": 200})())
    t = UsageTracker(1000, window_assumed=False)
    t.record("main", 960, 40, 500)
    out = drawn(t, color=False)
    assert "Waiting for response… 0s · context 960 of 1K (96%) · billed in 960 (500 cached) · out 40" in out
    assert "\033[31m" not in out and "\033[2m" not in out  # NO_COLOR / colour off: no attributes at all
    assert "\033[31mcontext 960 of 1K (96%)\033[0m" in drawn(t, color=True)
    t.record("main", 850, 1)
    assert "\033[33mcontext 850 of 1K (85%)\033[0m" in drawn(t, color=True)


def test_status_line_drops_segments_when_narrow(monkeypatch):
    import shutil
    t = UsageTracker(1000, window_assumed=False)
    t.record("main", 10, 1)
    monkeypatch.setattr(shutil, "get_terminal_size", lambda fallback: type("S", (), {"columns": 60})())
    out = drawn(t, color=False)
    assert "context 10 of 1K (1%) · in 10" in out and "billed" not in out and "out 1" not in out
    monkeypatch.setattr(shutil, "get_terminal_size", lambda fallback: type("S", (), {"columns": 30})())
    out = drawn(t, color=False)
    assert "context" not in out and "Waiting for response" in out


# ------------------------------------------------------------------ status-line wording and cost breakdown

def breakdown_tracker() -> UsageTracker:
    """189K billed in (138K cached), 5.1K out, 20.2K context of 1M; a sub-agent and one search plus one fetch."""
    t = UsageTracker(1_048_576, window_assumed=False)
    t.begin_turn()
    t.record("main", 150_000, 4_000, 130_000, model="glm-5-3")
    t.record("explore#1", 18_800, 600, 0, model="deepseek-v4-1-flash")
    t.record("main", 20_200, 500, 8_000, model="glm-5-3")
    t.record_search("main")
    t.record_fetch("explore#1")  # a sub-agent's web call counts under web, not under sub-agents
    return t


FULL = ("context 20.2K of 1M (2%) · billed in 189K (138K cached) · out 5.1K · "
        "$0.264 (sub-agents $0.013, web $0.105)")


def test_status_wording_and_breakdown():
    t = breakdown_tracker()
    usd, complete, sub, web = t.cost_breakdown()
    assert complete and web == pytest.approx(0.105)
    assert sub == pytest.approx((18_800 * 0.65 + 600 * 1.45) / 1e6)
    assert usd == pytest.approx(t.cost("main")[0] + sub + 0.05)  # the parts are inside the total, not added to it
    assert " · ".join(p for p, _ in t.segments()) == FULL


@pytest.mark.parametrize("calls,expected", [
    ((), "$0.014"),  # neither part: no parentheses at all
    (("sub",), "$0.016 (sub-agents $0.0014)"),
    (("search",), "$0.069 (web $0.055)"),
    (("sub", "fetch"), "$0.066 (sub-agents $0.0014, web $0.05)"),
])
def test_breakdown_parts_only_when_nonzero(calls, expected):
    t = UsageTracker(1000, window_assumed=False)
    t.begin_turn()
    t.record("main", 8_000, 0, model="glm-5-3")  # 8K x 1.80 per million
    if "sub" in calls:
        t.record("explore#1", 2_000, 100, model="deepseek-v4-1-flash")
    if "search" in calls:
        t.record_search("main")
    if "fetch" in calls:
        t.record_fetch("main")
    assert t.cost_text() == expected
    assert t.segments()[-1][0] == expected


def test_local_fetches_and_unpriced_models_add_no_web_or_sub_agent_cost():
    t = UsageTracker(1000, window_assumed=False)
    t.begin_turn()
    t.record("main", 8_000, 0, model="glm-5-3")
    t.record("explore#1", 2_000, 100, model="no-price")  # tokens only: the total gets a "+", no sub-agent share
    assert t.cost_text() == "$0.014+"
    assert pricing.fmt_usd(0.142) == "$0.142" and pricing.fmt_usd(0.1) == "$0.10" and pricing.fmt_usd(2.4) == "$2.40"
    assert pricing.fmt_usd(0.00004) == "<$0.0001"


def drawn_at(t, columns, monkeypatch, color=False):
    import shutil
    monkeypatch.setattr(shutil, "get_terminal_size", lambda fallback: type("S", (), {"columns": columns})())
    out = drawn(t, color)
    return out[out.rindex("\r") + 1:].removesuffix("\033[K")


LABEL = "⠋ Waiting for response… 0s · "


@pytest.mark.parametrize("columns,shown", [
    (200, FULL),
    (137, FULL),  # exactly fits
    (136, "context 20.2K of 1M (2%) · billed in 189K (138K cached) · out 5.1K · $0.264"),  # breakdown first
    (100, "context 20.2K of 1M (2%) · billed in 189K (138K cached) · $0.264"),  # then "out"
    (90, "context 20.2K of 1M (2%) · in 189K (138K cached) · $0.264"),  # then "billed in" becomes "in"
    (80, "context 20.2K of 1M (2%) · in 189K (138K cached)"),  # then the cost, as before
    (60, "context 20.2K of 1M (2%)"),  # then the tokens
    (40, ""),  # and the context last
])
def test_status_line_degrades_in_order(columns, shown, monkeypatch):
    line = drawn_at(breakdown_tracker(), columns, monkeypatch)
    assert line == (LABEL + shown if shown else LABEL.removesuffix(" · "))
    assert len(line) <= columns - 1


def test_status_line_no_color_has_no_escapes(monkeypatch):
    plain = drawn_at(breakdown_tracker(), 200, monkeypatch, color=False)
    assert "\033[" not in plain and plain == LABEL + FULL
    coloured = drawn_at(breakdown_tracker(), 200, monkeypatch, color=True)
    assert "\033[2m" in coloured and "sub-agents $0.013" in coloured


def test_usage_command_explains_the_numbers(tmp_path, monkeypatch):
    t = breakdown_tracker()
    table = t.table()
    assert f"\n {FULL}\n" in table
    assert (" context is what the model sees on the next request, against its window (/compact shrinks it); "
            "billed in is the input tokens summed over every request this session, sub-agents included, because "
            "each request sends the conversation again; cached is the part of that served from the prefix cache, billed "
            "at the cached rate where the model has one.") \
        in table.splitlines()
    assert "cost: $0.264 this session in all, of which sub-agents $0.013 and web calls $0.105." in table
    agent, b, out, _ = sub_agent_run(tmp_path, monkeypatch)
    lines = iter(["go", "/usage", "/exit"])
    assert cli.repl(agent, agent.ui, False, input_fn=lambda p: next(lines)) == 0
    text = out.getvalue()
    assert "\n context 500 of 128K? (0%) unverified · billed in 1.5K (100 cached) · out 50 unverified\n" in text
    assert "\n context is what the model sees on the next request" in text


def test_segments_are_composable():
    err = FakeTTY()
    st = StatusLine(err, enabled=True, color=False, animate=False)
    st.set_segment("a", lambda: "AAA")
    st.set_segment("todo", lambda: ("doing X", None), first=True)
    st.set_segment("empty", lambda: "")
    st.set_segment("broken", lambda: 1 / 0)
    st.set(WAIT)
    assert err.getvalue().endswith("0s · doing X · AAA\033[K")  # drawn in place, then the rest erased
    st.set_segment("todo", None)
    assert list(st.segments) == ["a", "empty", "broken"]


# ------------------------------------------------------------------ backends: provenance

def test_tinfoil_usage_is_verified(monkeypatch):
    server = ehbp.ServerForTests()
    reply = sse(chunk({"content": "Hi"}), chunk(finish="stop"),
                {"model": "glm-5-3", "choices": [], "usage": usage(1234, 5, 1000)})
    b = make_backend(Enclave(server, reply), monkeypatch)
    out = io.StringIO()
    agent = Agent(b, Permissions(interactive=False), UI(out=out, err=out, color=False))
    agent.usage.set_model(b.list_models()[0])
    assert agent.run_turn("hi").ok
    r = agent.usage.last()
    assert (r.prompt, r.completion, r.cached, r.provenance) == (1234, 5, 1000, VERIFIED)
    last = out.getvalue().splitlines()[-1]
    # glm-5-3 has a pinned price: 234 x 1.80 + 1000 x 0.45 + 5 x 5.75 per million = $0.0009
    assert last == ("turn in 1.2K (1K cached) / out 5 · $0.0009 · context 1.2K of 1M? (0%) · billed in 1.2K (1K cached)"
                    " · out 5 · session $0.0009")


# ------------------------------------------------------------------ sub-agents and /usage

class UsageScript(Script):
    """Script backend that reports usage: prompt = 100 per message sent, out = 10, 50 cached for the parent."""

    def chat_stream(self, messages, **kw):
        yield from super().chat_stream(messages, **kw)
        key = without_context(next(m["content"] for m in messages if m["role"] == "user")).split("\n\n")[0]
        self.last_usage = usage(100 * len(messages), 10, 50 if key == "go" else 0)


def sub_agent_run(tmp_path, monkeypatch):
    import test_subagents
    monkeypatch.setattr(test_subagents, "Script", UsageScript)
    return make(tmp_path, {
        "go": [("", [tc("Agent", "a1", description="look", prompt="find x", subagent_type="explore"),
                     tc("Agent", "a2", description="look2", prompt="find y", subagent_type="explore")]),
               ("done", [])],
        "find x": [("x is in a.py", [])],
        "find y": [("", [tc("Glob", "g1", pattern="*.nothing")]), ("no y", [])],
    })


def test_sub_agent_tokens_count_towards_turn_and_session(tmp_path, monkeypatch):
    agent, b, out, _ = sub_agent_run(tmp_path, monkeypatch)
    assert agent.run_turn("go").ok
    t = agent.usage
    assert t.agents() == ["main", "explore#1", "explore#2"]
    assert t.session("explore#1").prompt == 200 and t.session("explore#2").requests == 2
    assert t.session().requests == 5 and t.turn_totals().requests == 5
    text = out.getvalue()
    assert "[explore#1] finished" in text
    assert "1 reply, each verified ✓ (strict) · in 200 / out 10 unverified" in text
    assert "[explore#2] finished" in text and "in 600 / out 20 unverified" in text
    assert text.splitlines()[-1] == ("turn in 1.5K (100 cached) / out 50 unverified · – · "
                                     "context 500 of 128K? (0%) unverified · billed in 1.5K (100 cached) · "
                                     "out 50 unverified")


def test_usage_command(tmp_path, monkeypatch):
    agent, b, out, _ = sub_agent_run(tmp_path, monkeypatch)
    lines = iter(["/usage", "go", "/usage", "/help", "/exit"])
    assert cli.repl(agent, agent.ui, False, input_fn=lambda p: next(lines)) == 0
    text = out.getvalue()
    assert "No requests yet." in text and "/usage" in cli.HELP_TEXT
    table = text[text.index("last turn"):].splitlines()
    assert table[1].split() == ["agent", "in", "out", "cached", "in", "out", "cached", "context", "(last", "request)"]
    assert table[2].split() == ["main", "700", "20", "100", "700", "20", "100", "500/128K?", "(0%)", "unverified"]
    assert table[3].split()[:7] == ["explore#1", "200", "10", "0", "200", "10", "0"]
    assert table[5].split() == ["total", "1.5K", "50", "100", "1.5K", "50", "100", "unverified"]
    # the columns line up
    assert len({len(line) - len(line.lstrip()) for line in table[1:6]}) == 1


def test_reply_that_fails_verification_records_no_usage(monkeypatch):
    server = ehbp.ServerForTests()
    reply = sse(chunk({"content": "Hi"}), {"model": "glm-5-3", "choices": [], "usage": usage(1234, 5, 1000)},
                done=False)  # no finish_reason and no [DONE]: the stream is not accepted
    b = make_backend(Enclave(server, reply), monkeypatch)
    out = io.StringIO()
    agent = Agent(b, Permissions(interactive=False), UI(out=out, err=out, color=False))
    agent.usage.set_model(b.list_models()[0])
    assert not agent.run_turn("hi").ok
    assert agent.usage.last() is None
    assert agent.usage.session().prompt == 0 and agent.usage.session().completion == 0


# ------------------------------------------------------------------ per-turn cost

def test_turn_costs_sum_to_the_session_total():
    t = UsageTracker(1_048_576, window_assumed=False)
    marks, turn_costs = [], []

    def turn(*steps):
        mark = t.begin_turn()
        for step in steps:
            step()
        end = t.settle_turn_cost()
        marks.append(mark)
        turn_costs.append(t.turn_cost(mark, end))
        return t.turn_cost_text(mark, end)

    assert turn(lambda: t.record("main", 8_000, 0, model="glm-5-3")) == "$0.014"
    assert turn(lambda: t.record("main", 8_000, 0, model="glm-5-3"),
                lambda: t.record("explore#1", 2_000, 100, model="deepseek-v4-1-flash"),
                lambda: t.record_fetch("explore#1")) == "$0.066 (sub-agents $0.0014, web $0.05)"
    assert turn(lambda: t.record("main", 8_000, 0, model="glm-5-3"), lambda: t.record_search("main"),
                lambda: t.record("web-reader#1", 1_000, 100, model="deepseek-v4-1-flash")) == "$0.07 (web $0.056)"
    total = sum(c["usd"] for c in turn_costs)
    assert total == pytest.approx(t.cost()[0])
    usd, _, sub, web = t.cost_breakdown()
    assert sum(c["sub_agents_usd"] for c in turn_costs) == pytest.approx(sub)
    assert sum(c["web_usd"] for c in turn_costs) == pytest.approx(web)
    assert turn_costs[1] == {"usd": 0.065845, "complete": True, "estimated": False,
                             "sub_agents_usd": 0.001445, "web_usd": 0.05}
    # nothing recorded since the mark: nothing to say
    assert t.turn_cost_text(t.cost_mark()) == "" and t.turn_cost(t.cost_mark()) is None


def test_turn_cost_unknown_price_estimated_and_partly_priced():
    t = UsageTracker(1000, window_assumed=False)
    mark = t.begin_turn()
    t.record("main", 8_000, 0, model="no-price")
    assert t.turn_cost_text(mark) == "–" and t.turn_cost_text(mark, utf8=False) == "-"  # no fake $0
    assert t.turn_cost(mark)["usd"] is None
    t.record("explore#1", 8_000, 0, model="glm-5-3")
    assert t.turn_cost_text(mark) == "$0.014+ (sub-agents $0.014)"  # partly priced: the status line's "+"
    t.settle_turn_cost()
    mark = t.begin_turn()
    t.record_response("main", None, VERIFIED, messages=[{"role": "user", "content": "x" * 32_000}],
                      reply_chars=0, model="glm-5-3")  # no usage from the server: 8K estimated tokens
    assert t.turn_cost_text(mark) == "≈$0.014" and t.turn_cost_text(mark, utf8=False) == "~$0.014"
    assert t.turn_cost(mark)["estimated"] is True


def test_estimated_counts_of_an_unpriced_request_do_not_mark_the_amount():
    """'≈' says the amount rests on guessed token counts; an unpriced request is not in the amount ('+')."""
    t = UsageTracker(1000, window_assumed=False)
    mark = t.begin_turn()
    t.record("main", 8_000, 0, model="glm-5-3")
    t.record_response("explore#1", None, VERIFIED, messages=[{"role": "user", "content": "x" * 400}],
                      reply_chars=0, model="no-price")  # estimated counts, but no price
    assert t.turn_cost_text(mark) == "$0.014+"
    assert t.turn_cost(mark)["estimated"] is False and t.turn_cost(mark)["complete"] is False


def test_turn_line_shows_the_turn_cost_and_json_carries_it(tmp_path, monkeypatch):
    import socket

    import httpx

    def no_network(*a, **k):
        raise AssertionError("the turn cost must not go to the network (--sealed makes no price calls)")

    monkeypatch.setattr(httpx, "get", no_network)
    monkeypatch.setattr(httpx.Client, "send", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    agent, b, out, _ = sub_agent_run(tmp_path, monkeypatch)
    # the scripted models have no price: give every model $1 in / $2 out per million
    monkeypatch.setattr(pricing, "price_for", lambda model, prices=None: pricing.Price(1.0, 2.0))
    assert agent.run_turn("go").ok
    # 1.5K in, 50 out at $1/$2 per million; the sub-agents' 800 in, 30 out
    last = out.getvalue().splitlines()[-1]
    assert last.startswith("turn in 1.5K (100 cached) / out 50 unverified · $0.0016 (sub-agents $0.0009) · context")
    assert last.endswith("· session $0.0016")  # one turn: the session's total is the turn's, no breakdown
    tc_ = cli.usage_summary(agent)["turn_cost"]
    assert tc_ == {"usd": 0.0016, "complete": True, "estimated": False, "sub_agents_usd": 0.00086, "web_usd": 0.0}

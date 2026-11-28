"""Durations (per reply, per turn, per tool call, -p json), the secure-activity animation on the status line and
the estimated-cost meter. Offline: fake clocks, fake backends and a fake terminal."""
import argparse
import io
import json

import pytest

from shh_code import activity, cli, pricing, settings, usage
from shh_code.activity import (
    LOCAL,
    SEALED,
    WEB,
    Activity,
    activity_for,
    cells,
    cipher_strip,
    model_activity,
    render,
    web_activity,
)
from shh_code.agent import Agent
from shh_code.backends.base import IDLE, SEND, THINK, TOOL, WAIT, WRITE, AttestationReport, Check
from shh_code.permissions import Permissions
from shh_code.status import STILL, StatusLine
from shh_code.timing import ReplyTiming, TurnTiming, fmt_elapsed, fmt_secs, ms, tool_suffix
from shh_code.ui import UI
from shh_code.usage import UsageTracker
from test_agent_native import NativeBackend, tc
from test_p11_cli_main import PoolBackend, env  # noqa: F401 (env is a fixture)


class FakeTTY(io.StringIO):
    def isatty(self):
        return True


class Clock:
    """A clock the test moves by hand; `step` is added on every reading when set."""

    def __init__(self, t=100.0, step=0.0):
        self.t, self.step = t, step

    def __call__(self):
        self.t += self.step
        return self.t


# ---------------------------------------------------------------- timing arithmetic

def test_fmt_secs_and_elapsed():
    assert fmt_secs(0.04) == "0.0s" and fmt_secs(3.25) == "3.2s" and fmt_secs(59.94) == "59.9s"
    assert fmt_secs(125) == "2m 05s" and fmt_secs(3725) == "1h 02m" and fmt_secs(None) == "-"
    assert fmt_secs(-1) == "0.0s"
    assert fmt_elapsed(7.9) == "8s" and fmt_elapsed(7.4) == "7s" and fmt_elapsed(61) == "1m 01s"
    assert fmt_elapsed(0.2) == "0s" and fmt_elapsed(59.6) == "1m 00s"  # rounded, never a second behind
    assert ms(1.2345) == 1234 or ms(1.2345) == 1235
    assert ms(None) is None


def test_reply_timing_total_ttft_rate():
    r = ReplyTiming(10.0)
    r.token(10.8)
    r.token(11.5)  # only the first token counts
    r.finish(13.2, 120)
    assert r.total == pytest.approx(3.2) and r.ttft == pytest.approx(0.8)
    assert r.rate == pytest.approx(120 / 2.4)
    assert r.describe() == "3.2s · first token 0.8s · 50 tok/s"


def test_reply_timing_unknowns_are_left_out():
    r = ReplyTiming(0.0)
    r.finish(2.0, None)  # no token ever arrived and no usage
    assert r.ttft is None and r.rate is None and r.describe() == "2.0s"
    r = ReplyTiming(0.0)
    r.token(1.0)
    r.finish(1.01, 50)  # too short a stream to measure a rate
    assert r.rate is None
    r = ReplyTiming(0.0)
    r.token(1.0)
    r.finish(3.0, True)  # a bool is not a token count
    assert r.tokens is None
    r = ReplyTiming(0.0)
    r.token(0.5)
    r.finish(2.5, 9)
    assert r.describe().endswith("4.5 tok/s")


def test_turn_timing_line():
    t = TurnTiming(0.0)
    assert t.line() == "" and t.ttft is None
    a = ReplyTiming(0.0)
    a.token(0.5)
    a.finish(2.0, 30)
    b = ReplyTiming(5.0)
    b.token(5.4)
    b.finish(7.4, 100)
    t.replies += [a, b]
    t.ended = 9.0
    assert t.total == 9.0 and t.ttft == 0.5 and t.model_secs == pytest.approx(4.4)
    assert t.line() == "reply 2.4s · first token 0.4s · 50 tok/s · turn 9.0s (2 replies, 4.4s in the model)"


def test_tool_suffix_threshold():
    assert tool_suffix(None) == "" and tool_suffix(0.5) == "" and tool_suffix(0.51) == " · 0.5s"
    assert tool_suffix(2.0) == " · 2.0s"


# ---------------------------------------------------------------- durations in the agent loop

class TimedBackend(NativeBackend):
    """NativeBackend whose stream moves a fake clock: 0.7 s to the first token, then 2 s to the end."""

    def __init__(self, replies, clock, usage=None):
        super().__init__(replies)
        self.clock = clock
        self.usage_tokens = usage

    def chat_stream(self, messages, **kw):
        self.clock.t += 0.7
        for ev in super().chat_stream(messages, **kw):
            yield ev
            self.clock.t += 2.0

    @property
    def last_usage(self):
        return {"prompt_tokens": 100, "completion_tokens": self.usage_tokens} if self.usage_tokens else None


def test_durations_line_after_a_reply(tmp_path):
    clock = Clock()
    out = io.StringIO()
    b = TimedBackend([("Hello.", [], None)], clock, usage=40)
    agent = Agent(b, Permissions(interactive=False), UI(out=out, err=out, color=False), cwd=tmp_path)
    agent.clock = clock
    assert agent.run_turn("hi").ok
    lines = out.getvalue().splitlines()
    i = next(n for n, ln in enumerate(lines) if ln.startswith("✓ verified 1 response"))
    assert lines[i + 1] == "  reply 2.7s · first token 0.7s · 20 tok/s · turn 2.7s"
    assert lines[i + 2].startswith("turn in 100 / out 40")
    assert agent.turn_timing.ttft == pytest.approx(0.7) and agent.turn_timing.total == pytest.approx(2.7)
    assert cli.timing_summary(agent) == (2700, 700)


def test_turn_time_includes_tools_and_slow_tools_show_their_time(tmp_path, monkeypatch):
    clock = Clock()
    out = io.StringIO()
    b = TimedBackend([("", [tc("Glob", "c1", pattern="*")], None), ("done", [], None)], clock, usage=10)
    agent = Agent(b, Permissions(interactive=False), UI(out=out, err=out, color=False), cwd=tmp_path)
    agent.clock = clock
    import shh_code.agent as agent_mod
    real = agent_mod.run_tool

    def slow_tool(*a, **kw):
        clock.t += 1.5
        return real(*a, **kw)

    monkeypatch.setattr(agent_mod, "run_tool", slow_tool)
    assert agent.run_turn("go").ok
    text = out.getvalue()
    assert "· 1.5s" in text  # on the Glob result line
    timing_line = next(ln for ln in text.splitlines() if ln.startswith("  reply "))
    # two replies: 0.7 + 2.0 (tool calls) and 0.7 + 2.0; plus 1.5 s in the tool
    assert timing_line.endswith("turn 6.9s (2 replies, 5.4s in the model)")


def test_fast_tools_show_no_time(tmp_path):
    out = io.StringIO()
    b = NativeBackend([("", [tc("Glob", "c1", pattern="*")], None), ("done", [], None)])
    agent = Agent(b, Permissions(interactive=False), UI(out=out, err=out, color=False), cwd=tmp_path)
    agent.clock = Clock()  # never moves: every call takes 0 s
    assert agent.run_turn("go").ok
    glob_lines = [ln for ln in out.getvalue().splitlines() if ln.startswith("  ") and "reply" not in ln]
    assert glob_lines and not any(ln.rstrip().endswith("s") and " · " in ln for ln in glob_lines[:2])


def test_verbose_per_reply_line_has_the_durations(tmp_path):
    clock = Clock()
    out = io.StringIO()
    b = TimedBackend([("Hi.", [], None)], clock, usage=40)
    agent = Agent(b, Permissions(interactive=False), UI(out=out, err=out, color=False), cwd=tmp_path,
                  verbose=True)
    agent.clock = clock
    agent.run_turn("hi")
    assert "✓ native · strict ✓ · 2.7s · first token 0.7s · 20 tok/s · 40 tokens" in out.getvalue()


def test_no_durations_line_after_a_failed_reply(tmp_path):
    from shh_code.backends.base import VerificationError
    out = io.StringIO()
    b = NativeBackend([("x", [], VerificationError("tampered"))])
    agent = Agent(b, Permissions(interactive=False), UI(out=out, err=out, color=False), cwd=tmp_path)
    agent.run_turn("hi")
    assert "  reply " not in out.getvalue()


def test_json_has_duration_and_ttft(env, capsys):
    env.use(PoolBackend(["Done it."]))
    assert env.run("-p", "go", "--output-format", "json") == cli.EXIT_OK
    data = json.loads(capsys.readouterr().out)
    assert isinstance(data["duration_ms"], int) and data["duration_ms"] >= 0
    assert isinstance(data["ttft_ms"], int) and 0 <= data["ttft_ms"] <= data["duration_ms"]
    # PoolBackend replies carry no model id, so nothing has a price: tokens only
    assert data["usage"]["estimated_cost_usd"] is None


def test_json_fields_are_null_when_nothing_ran():
    o = cli.OneShot()
    d = o.to_json(cli.EXIT_VERIFY)
    assert d["duration_ms"] is None and d["ttft_ms"] is None


# ---------------------------------------------------------------- what the animation may claim

class Backendish:
    def __init__(self, *, name="tinfoil", ok=True, active=True, platform="SEV-SNP", gpus=8, model="glm-5-3"):
        self.name, self.session_active = name, active
        checks = [Check("cpu", ok)]
        self.last_report = AttestationReport(name, model, "x", "", checks, [],
                                             audit={"platform": platform, "gpus": gpus})


def test_sealed_only_with_a_verified_live_session():
    a = model_activity(Backendish(), THINK)
    assert a == Activity(SEALED, "thinking", "sealed to SEV-SNP enclave (glm-5-3, 8 GPUs)")
    assert model_activity(Backendish(gpus=1, platform="TDX"), WAIT).text == "sealed to TDX enclave (glm-5-3, 1 GPU)"
    assert model_activity(Backendish(gpus=0), WAIT).text == "sealed to SEV-SNP enclave (glm-5-3)"
    assert model_activity(Backendish(ok=False), THINK) is None  # a failed check claims nothing
    assert model_activity(Backendish(active=False), THINK) is None  # dropped session: re-attest first
    b = Backendish()
    b.last_report = None
    assert model_activity(b, THINK) is None  # before the first attestation
    assert model_activity(Backendish(), TOOL) is None and model_activity(Backendish(), IDLE) is None


def test_thinking_count_in_the_verb():
    assert model_activity(Backendish(), THINK, 1500).verb == "thinking (~375 tokens)"
    assert model_activity(Backendish(), THINK, 12).verb == "thinking (~3 tokens)"


def test_web_labels():
    s = web_activity("search:tinfoil")
    assert s.kind == SEALED and s.text == "via attested websearch enclave · query redacted"
    assert web_activity("fetch:tinfoil").text == "via attested websearch enclave · URL not shown"
    assert web_activity("search:tinfoil:attesting") is None  # not verified yet: plain spinner
    assert web_activity("fetch:tinfoil:attesting") is None
    local = web_activity("fetch:local")
    assert local.kind == LOCAL and local.verb == "fetching locally" and local.text == "the site sees your IP"
    assert web_activity("search:local:SearXNG").text == "SearXNG sees your query and IP"
    assert web_activity("nonsense") is None
    assert activity_for(None, WEB, "fetch:local").kind == LOCAL


# ---------------------------------------------------------------- frames

SEALED_ACT = Activity(SEALED, "thinking", "sealed to SEV-SNP enclave (glm-5-3, 8 GPUs)")
LOCAL_ACT = Activity(LOCAL, "fetching locally", "the site sees your IP")


def test_utf8_frames_shimmer_and_have_the_lock():
    frames = [render(SEALED_ACT, f, 120, elapsed="4s", color=False)[0] for f in range(12)]
    assert all(fr.startswith("🔒 ") and "thinking 4s · sealed to SEV-SNP enclave (glm-5-3, 8 GPUs)" in fr
               for fr in frames)
    assert len(set(frames)) > 3  # the strip changes
    strip = frames[0].split(" ")[1]
    assert len(strip) == activity.STRIP_CELLS and set(strip) <= set(activity.HEX + activity.BLOCKS)
    assert render(SEALED_ACT, 5, 120, color=False) == render(SEALED_ACT, 5, 120, color=False)  # deterministic


def strip_groups(strip, utf8):
    """The strip split at its shade marks: the groups of hex digits between them."""
    marks = activity.BLOCKS if utf8 else activity.ASCII_MARKS
    for m in marks:
        strip = strip.replace(m, " ")
    return strip.split(" ")


@pytest.mark.parametrize("utf8", [True, False])
def test_the_strip_is_whole_pairs_of_hex_digits(utf8):
    """Every group is exactly two hex digits, so the strip never ends on a lone digit ('37.33-f5:0')."""
    assert activity.STRIP_CELLS == 11
    for frame in range(40):
        strip = cipher_strip(frame, utf8=utf8)
        assert len(strip) == activity.STRIP_CELLS
        groups = strip_groups(strip, utf8)
        assert len(groups) == activity.STRIP_PAIRS
        assert all(len(g) == 2 and set(g) <= set(activity.HEX) for g in groups), strip
        line = render(SEALED_ACT, frame, 120, utf8=utf8, color=False)[0]
        assert line.split(" ")[1] == strip  # render draws the same strip


@pytest.mark.parametrize("n, length", [(1, 2), (2, 2), (4, 2), (5, 5), (8, 8), (10, 8), (11, 11), (13, 11), (14, 14)])
def test_any_strip_length_rounds_down_to_complete_pairs(n, length):
    for utf8 in (True, False):
        strip = cipher_strip(3, n, utf8=utf8)
        assert len(strip) == length == activity.strip_cells(n)
        assert all(len(g) == 2 for g in strip_groups(strip, utf8))


def test_ascii_fallback_frames():
    for f in range(6):
        line, n = render(SEALED_ACT, f, 120, elapsed="4s", utf8=False, color=False)
        assert line.isascii() and line.startswith("[#] ") and " - sealed to SEV-SNP" in line
        assert n == len(line)
    assert cipher_strip(3, utf8=False).isascii()
    local, _ = render(LOCAL_ACT, 2, 120, elapsed="1s", utf8=False, color=False)
    assert local.isascii() and local.startswith("-> ") and "[#]" not in local


def test_local_fetch_never_looks_sealed():
    for f in range(8):
        line, _ = render(LOCAL_ACT, f, 120, elapsed="1s", color=True)
        assert "🔒" not in line and "sealed" not in line and "attested" not in line
        assert not any(ch in line for ch in activity.BLOCKS)  # no ciphertext strip
        assert "\033[32m" not in line  # not in the sealed colour
    assert render(LOCAL_ACT, 0, 120, color=False)[0].startswith("↗ •···· fetching locally")


def test_no_color_has_no_escapes():
    for act in (SEALED_ACT, LOCAL_ACT):
        line, n = render(act, 3, 120, elapsed="2s", color=False)
        assert "\033" not in line and n == cells(line)
    coloured, n = render(SEALED_ACT, 3, 120, elapsed="2s", color=True)
    assert "\033[" in coloured and n == cells(coloured)  # escapes take no cells


@pytest.mark.parametrize("width", [1, 3, 5, 8, 12, 20, 30, 45, 60, 79, 200])
@pytest.mark.parametrize("utf8", [True, False])
def test_never_wider_than_the_terminal(width, utf8):
    for act in (SEALED_ACT, LOCAL_ACT):
        for color in (True, False):
            line, n = render(act, 7, width, elapsed="12s", utf8=utf8, color=color)
            assert n == cells(line) <= max(width, 1)


def test_narrow_terminal_drops_the_strip_before_the_words():
    line, _ = render(SEALED_ACT, 0, 30, elapsed="4s", color=False)
    assert line.startswith("🔒 thinking 4s") and not any(ch in line for ch in activity.BLOCKS)
    assert line.endswith("…")


def test_cells_counts_wide_characters_and_skips_escapes():
    assert cells("🔒") == 2 and cells("abc") == 3 and cells("\033[2mab\033[0m") == 2 and cells("…") == 1


# ---------------------------------------------------------------- the status line

def tty_status(**kw):
    err = FakeTTY()
    st = StatusLine(err, enabled=True, color=False, animate=False, **kw)
    return st, err


def test_status_draws_the_activity_when_animations_are_on():
    st, err = tty_status(animations=True)
    st.activity = lambda p, d, c: activity_for(Backendish(), p, d, c)
    st.set(THINK)
    assert "🔒 " in err.getvalue() and "thinking 0s · sealed to SEV-SNP enclave (glm-5-3, 8 GPUs)" in err.getvalue()
    st.set(IDLE)
    assert not st.visible


def test_status_plain_without_animations_and_still_when_turned_off():
    st, err = tty_status()  # None: the plain spinner (as in -p)
    st.activity = lambda p, d, c: activity_for(Backendish(), p, d, c)
    st.set(WAIT)
    assert "Waiting for response… 0s" in err.getvalue() and "🔒" not in err.getvalue()
    st, err = tty_status(animations=False)  # off: no lock, and the spinner does not move
    st.activity = lambda p, d, c: activity_for(Backendish(), p, d, c)
    st.set(WAIT)
    first = err.getvalue()
    assert f"{STILL} Waiting for response… 0s" in first and "🔒" not in first
    st._frame += 5
    st._draw()
    assert err.getvalue() == first  # an identical frame is not written again


def test_status_ascii_fallback_for_spinner_and_activity():
    st, err = tty_status(animations=True, utf8=False)
    st.set(WAIT)
    assert err.getvalue().split("\r")[-1].replace("\033[K", "").isascii()
    st.activity = lambda p, d, c: activity_for(Backendish(), p, d, c)
    st.set(THINK)
    last = err.getvalue().split("\r")[-1].replace("\033[K", "")
    assert last.isascii() and last.startswith("[#] ")


def test_status_counts_from_the_reply_start():
    clock = Clock()
    st = StatusLine(FakeTTY(), enabled=True, color=False, animate=False, clock=clock, animations=True)
    st.set_anchor(clock.t)
    clock.t += 3
    st.set(SEND)
    clock.t += 4
    st.set(THINK)  # a new phase, but the counter keeps going from the anchor
    assert st.stream.getvalue().endswith("Thinking… 7s\033[K")
    st.set_anchor(None)
    st.set(TOOL, "Bash")
    assert st.stream.getvalue().endswith("Running Bash… 0s\033[K")


def test_writing_shows_between_markdown_blocks_only():
    st, err = tty_status(animations=True)
    st.set(WRITE)
    assert not st.visible  # raw mode: the text itself shows progress
    st.show_writing = True
    st.set(WAIT)
    st.set(WRITE)
    assert st.visible and "Writing… 0s" in err.getvalue()


def test_disabled_without_a_terminal_whatever_the_setting():
    err = io.StringIO()
    st = StatusLine(err, animations=True)
    st.activity = lambda p, d, c: activity_for(Backendish(), p, d, c)
    for p in (SEND, WAIT, THINK, WRITE, IDLE):
        st.set(p)
    assert err.getvalue() == ""


def test_animations_setting_flag_and_oneshot(monkeypatch):
    ns = argparse.Namespace
    assert cli.animations_setting(ns(no_animations=False, prompt=None)) is True
    assert cli.animations_setting(ns(no_animations=True, prompt=None)) is False
    assert cli.animations_setting(ns(no_animations=False, prompt="hi")) is None  # -p: never the animation
    path = settings.user_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"ui": {"animations": False}}))
    assert cli.animations_setting(ns(no_animations=False, prompt=None)) is False
    path.write_text(json.dumps({"ui": {"animations": "yes"}}))
    with pytest.raises(settings.SettingsError, match="ui.animations must be true or false"):
        settings.animations_enabled()
    path.write_text(json.dumps({"ui": 3}))
    with pytest.raises(settings.SettingsError, match="ui must be an object"):
        settings.load(path)


def test_no_animations_flag_parses():
    args = cli.build_parser(cli.CODE, False).parse_args(["--no-animations"])
    assert args.no_animations is True


def test_main_agent_wires_the_activity_but_not_in_oneshot(tmp_path):
    st, _ = tty_status(animations=True)
    agent = Agent(NativeBackend([]), Permissions(interactive=False), UI(out=io.StringIO(), err=st.stream,
                                                                        color=False, status=st), cwd=tmp_path)
    assert st.activity is not None and st.activity(WAIT, "", None) is None  # NativeBackend has no report
    st2, _ = tty_status(animations=True)
    Agent(NativeBackend([]), Permissions(interactive=False),
          UI(out=io.StringIO(), err=st2.stream, color=False, status=st2, oneshot=True), cwd=tmp_path)
    assert st2.activity is None
    assert agent is not None


def test_ctrl_c_clears_the_line_at_once(tmp_path):
    st, err = tty_status(animations=True)
    st.activity = lambda p, d, c: activity_for(Backendish(), p, d, c)

    class Interrupting(NativeBackend):
        def chat_stream(self, messages, **kw):
            self.on_status(THINK, "", 10)
            assert st.visible
            raise KeyboardInterrupt
            yield  # pragma: no cover

    b = Interrupting([])
    agent = Agent(b, Permissions(interactive=False), UI(out=io.StringIO(), err=err, color=False, status=st),
                  cwd=tmp_path)
    agent.run_turn("hi")
    assert not st.visible and err.getvalue().endswith("\033[?25h")


# ---------------------------------------------------------------- web steps reach the status line

def _web_steps(tmp_path, call, **kw):
    from shh_code.toolcalls import ToolCall
    from web_fakes import make
    agent, _, fake, _, _ = make(tmp_path, {}, **kw)
    seen = []
    real = agent.ui.set_status
    agent.ui.set_status = lambda p, d="", c=None: (seen.append((p, d)), real(p, d, c))[1]
    status, _ = agent._web_call(ToolCall(*call, "c1"))
    return agent, status, [d for p, d in seen if p == WEB]


def test_web_steps_say_sealed_only_after_the_enclave_verified(tmp_path):
    agent, status, steps = _web_steps(tmp_path, ("WebSearch", {"query": "rust hash maps"}))
    assert status == "ok" and steps == ["search:tinfoil:attesting", "search:tinfoil"]
    assert agent.usage._searches == [("main", agent.usage.turn)]  # counted for a per-search price


def test_tinfoil_fetch_is_counted_for_its_per_call_price(tmp_path):
    agent, status, steps = _web_steps(tmp_path, ("WebFetch", {"url": "https://example.org/"}))
    assert status == "ok" and steps[-1] == "fetch:tinfoil"
    assert agent.usage._fetches == [("main", agent.usage.turn)] and agent.usage._searches == []


def test_web_steps_local_fetch_and_failed_attestation(tmp_path):
    from shh_code.web.types import EnclaveUnverified
    from shh_code.web.webtools import Routing
    from web_fakes import FakeWeb
    _, status, steps = _web_steps(tmp_path, ("WebFetch", {"url": "https://example.org/"}),
                                  routing=Routing(fetch="local"))
    assert status == "ok" and steps == ["fetch:local"]
    _, status, steps = _web_steps(tmp_path, ("WebFetch", {"url": "https://example.org/"}),
                                  fake=FakeWeb(verify_error=EnclaveUnverified("bad quote")))
    # the enclave failed: never "fetch:tinfoil"; the user agreed to the local fallback, shown as local
    assert "fetch:tinfoil" not in steps and steps[-1] == "fetch:local"


# ---------------------------------------------------------------- cost

PRICES = {"m-a": pricing.Price(1.0, 4.0, 0.25), "m-b": pricing.Price(2.0, 8.0), "m-free": None}


def test_cost_math():
    p = pricing.Price(1.0, 4.0, 0.25)
    # 1M uncached in at $1, 0 cached, 0.5M out at $4
    assert pricing.cost(p, 1_000_000, 500_000) == pytest.approx(3.0)
    # 400K prompt of which 300K cached: 100K x 1 + 300K x 0.25 = 0.175; 10K out x 4 = 0.04
    assert pricing.cost(p, 400_000, 10_000, 300_000) == pytest.approx(0.215)
    # no cached price: cached tokens at the input price
    assert pricing.cost(pricing.Price(2.0, 8.0), 1000, 0, 1000) == pytest.approx(0.002)
    assert pricing.cost(p, 100, 0, 500) == pytest.approx(100 * 0.25 / 1e6)  # cached never exceeds the prompt


def test_tracker_cost_per_agent_and_fallback():
    u = UsageTracker()
    u.prices = PRICES
    u.begin_turn()
    u.record("main", 1_000_000, 100_000, model="m-a")  # 1 + 0.4
    u.record("explore#1", 500_000, 0, model="m-b")  # 1.0
    assert u.cost() == (pytest.approx(2.4), True)
    assert u.cost("explore#1") == (pytest.approx(1.0), True)
    assert u.cost_text() == "$2.40 (sub-agents $1.00)"
    u.record("main", 10, 10, model="m-free")  # a model without a price: tokens only, the total gets a +
    assert u.cost()[1] is False and u.cost_text() == "$2.40+ (sub-agents $1.00)"
    u.record("main", 10, 10)  # no model at all
    assert u.cost()[1] is False
    table = u.table()
    assert "est. cost" in table and "$1.00\n" in table and "an estimate" in table


def test_web_readers_count_under_web_and_the_column_says_what_it_holds():
    """A main-agent-only WebFetch: its reader's tokens are part of the web share, not a "sub-agents" one, and
    /usage's column (each agent's own tokens and web calls) is explained so it and the breakdown add up."""
    u = UsageTracker()
    u.prices = PRICES
    u.begin_turn()
    u.fetch_price = 0.05
    u.record("main", 1_000_000, 0, model="m-a")  # 1.0
    u.record_fetch("main")  # 0.05
    u.record("web-reader#1", 100_000, 0, model="m-a")  # 0.1
    assert u.cost_breakdown()[2:] == (0.0, pytest.approx(0.15))
    assert u.cost_text() == "$1.15 (web $0.15)"
    table = u.table()
    assert "sub-agents" not in u.cost_note() and "web calls $0.15" in u.cost_note()
    assert usage.COST_COLUMN in table
    assert "$1.05\n" in table and "$0.10\n" in table  # main: tokens + its fetch; the reader: its tokens
    assert "~$" not in table  # one money format in the column and the footer
    u.record("explore#1", 100_000, 0, model="m-a")
    assert u.cost_text() == "$1.25 (sub-agents $0.10, web $0.15)"


def test_no_prices_means_tokens_only():
    u = UsageTracker()
    u.prices = {"glm-5-3": None}  # an injected table without a price for the model
    u.begin_turn()
    u.record("main", 1000, 100, model="glm-5-3")
    assert u.cost() == (None, False) and u.cost_text() == ""
    assert [t for t, _ in u.segments() if "$" in t] == []
    assert "est. cost" not in u.table() and "not estimated, tokens only" in u.table()
    assert UsageTracker().cost_note() == ""


def test_pinned_table_names_its_source():
    assert set(pricing.PRICES) >= {"glm-5-3", "deepseek-v4-1-flash", "gemma4-31b"}
    assert pricing.PRICES_SOURCE.startswith("https://") and pricing.PRICES_CHECKED == "2026-11-13"
    assert pricing.PRICES["glm-5-3"] == pricing.Price(1.80, 5.75, 0.45)
    assert pricing.PRICES["deepseek-v4-1-flash"] == pricing.Price(0.60, 1.45, 0.01)
    assert pricing.PRICES["gemma4-31b"] == pricing.Price(0.40, 1.00, None)
    assert (pricing.WEBSEARCH_PER_CALL, pricing.WEBFETCH_PER_CALL, pricing.PII_FILTER_PER_CALL) == (0.05, 0.05, 0.0002)
    assert pricing.price_for(None) is None and pricing.price_for("nope") is None


def test_web_search_price():
    u = UsageTracker()
    u.prices = PRICES
    u.begin_turn()
    u.search_price = u.pii_price = u.fetch_price = None
    u.record_search("main")
    assert u.cost() == (None, False)  # searches without a price
    u.search_price = 0.01
    assert u.cost() == (pytest.approx(0.01), False)  # the PII filter part still unpriced
    u.pii_price = 0.001
    u.record_search("explore#1")
    assert u.cost() == (pytest.approx(0.022), True) and u.cost("explore#1") == (pytest.approx(0.011), True)
    u.record_fetch("main")
    assert u.cost() == (pytest.approx(0.022), False)  # a fetch without a price
    u.fetch_price = 0.05
    assert u.cost() == (pytest.approx(0.072), True) and u.cost("main") == (pytest.approx(0.061), True)
    assert "injection check's tokens not included" in u.cost_note()


def test_pinned_prices_give_a_dollar_estimate():
    u = UsageTracker()  # the real pinned table
    u.begin_turn()
    u.record("main", 1_000_000, 100_000, 400_000, model="glm-5-3")  # 0.6M x 1.80 + 0.4M x 0.45 + 0.1M x 5.75
    u.record_search("main")  # 0.05 + 0.0002
    u.record_fetch("main")  # 0.05
    assert u.cost() == (pytest.approx(1.08 + 0.18 + 0.575 + 0.1002), True)
    assert "est. cost" in u.table() and "$1.94" in u.table() and "pinned 2026-11-13" in u.table()
    assert u.cost_text() == "$1.94 (web $0.10)"


def test_prices_check_reports_differences(capsys):
    from shh_code import cli
    listed = [{"modelName": m, "pricing": {"inputTokenPricePer1M": p.input_per_m, "outputTokenPricePer1M": p.output_per_m,
                                           **({} if p.cached_per_m is None else {"cachedInputTokenPricePer1M": p.cached_per_m}),
                                           "requestPrice": 0}}
              for m, p in pricing.PRICES.items()]
    listed += [{"modelName": "websearch", "pricing": {"requestPrice": 0.05}},
               {"modelName": "pii-filter", "pricing": {"requestPrice": 0.0002}}]
    assert pricing.check(listed) == []
    ui = UI(out=io.StringIO(), err=io.StringIO(), color=False)
    assert cli.prices_main(["--check"], ui, fetch=lambda: listed) == 0
    assert "matches the pinned table" in capsys.readouterr().out
    listed[0]["pricing"]["outputTokenPricePer1M"] = 9.99
    listed[-1]["pricing"]["requestPrice"] = 0.01
    diffs = pricing.check(listed)
    assert len(diffs) == 2 and "listed 9.99" in diffs[0] and diffs[1].startswith("pii-filter per request")
    assert cli.prices_main(["--check"], ui, fetch=lambda: listed) == 1
    assert cli.prices_main(["--check"], ui, fetch=lambda: (_ for _ in ()).throw(OSError("offline"))) == 1
    assert cli.prices_main(["--bogus"], ui) == cli.EXIT_USAGE
    assert cli.prices_main([], ui, fetch=lambda: 1 / 0) == 0  # no --check: no fetch
    assert pricing.check({"x": 1}) == ["the price list is not a JSON list"]


def test_agent_records_the_model_for_the_cost(tmp_path):
    out = io.StringIO()

    class Priced(NativeBackend):
        @property
        def last_usage(self):
            return {"prompt_tokens": 1_000_000, "completion_tokens": 0}

    b = Priced([("hi", [], None)])
    agent = Agent(b, Permissions(interactive=False), UI(out=out, err=out, color=False), cwd=tmp_path)
    agent._model = "m-a"
    agent.usage.prices = PRICES
    agent.run_turn("hi")
    assert agent.usage.cost() == (pytest.approx(1.0), True)
    last = out.getvalue().rstrip().splitlines()[-1]
    assert last.startswith("turn in 1M / out 0 unverified · $1.00 · ") and last.endswith(" · session $1.00")

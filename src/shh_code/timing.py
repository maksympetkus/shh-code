"""How long things took: each reply (total, time to first token, output speed), each turn, tool calls.

The agent stamps a ReplyTiming as a reply streams (started, first token, end) and sums a turn's replies up in
a TurnTiming. Everything takes the clock readings as arguments, so the arithmetic is tested with fake clocks.

  reply      from sending the request to the end of the verified reply
  first token  from sending the request to the first streamed token of any kind (reasoning, text or a tool
             call): the wait the user sits through before anything happens
  tok/s      output tokens (as the server counted them, reasoning included) over the time from the first token
             to the end; not shown when the server sent no counts or the stream was too short to measure
  turn       wall time of the whole turn: every reply, tool call, permission prompt and sub-agent in it
"""
from __future__ import annotations

from dataclasses import dataclass, field

TOOL_SHOW_SECS = 0.5  # tool calls that took longer than this get their time on the result line
MIN_RATE_SECS = 0.05  # streams shorter than this from first token to end give no meaningful tok/s


def fmt_secs(secs: float | None) -> str:
    """'0.4s', '12.3s', '2m 05s', '1h 02m'."""
    if secs is None:
        return "-"
    secs = max(0.0, secs)
    if secs < 60:
        return f"{secs:.1f}s"
    if secs < 3600:
        m, s = divmod(int(secs), 60)
        return f"{m}m {s:02d}s"
    h, rest = divmod(int(secs), 3600)
    return f"{h}h {rest // 60:02d}m"


def fmt_elapsed(secs: float) -> str:
    """The live counter on the status line: whole seconds ('7s'), then '2m 05s'. Rounded to the nearest second,
    not cut down, so it is never a whole second behind the clock (and the '7.9s' the turn ends with)."""
    secs = max(0.0, secs) + 0.5
    return f"{int(secs)}s" if secs < 60 else fmt_secs(secs)


def ms(secs: float | None) -> int | None:
    return None if secs is None else int(round(secs * 1000))


@dataclass
class ReplyTiming:
    started: float
    first_token: float | None = None
    ended: float | None = None
    tokens: int | None = None  # output tokens as the server reported them

    def token(self, now: float) -> None:
        """A token arrived; only the first one counts."""
        if self.first_token is None:
            self.first_token = now

    def finish(self, now: float, tokens: int | None) -> None:
        self.ended = now
        self.tokens = tokens if isinstance(tokens, int) and not isinstance(tokens, bool) and tokens >= 0 else None

    @property
    def total(self) -> float | None:
        return None if self.ended is None else self.ended - self.started

    @property
    def ttft(self) -> float | None:
        return None if self.first_token is None else self.first_token - self.started

    @property
    def rate(self) -> float | None:
        """Output tokens per second after the first token."""
        if self.tokens is None or self.first_token is None or self.ended is None:
            return None
        span = self.ended - self.first_token
        return self.tokens / span if span >= MIN_RATE_SECS else None

    def describe(self) -> str:
        """'3.2s · first token 0.8s · 52 tok/s', leaving out what is unknown."""
        parts = [fmt_secs(self.total)]
        if self.ttft is not None:
            parts.append(f"first token {fmt_secs(self.ttft)}")
        if self.rate is not None:
            parts.append(f"{self.rate:.0f} tok/s" if self.rate >= 10 else f"{self.rate:.1f} tok/s")
        return " · ".join(parts)


@dataclass
class TurnTiming:
    started: float
    ended: float | None = None
    replies: list[ReplyTiming] = field(default_factory=list)  # the main agent's verified replies, in order

    @property
    def total(self) -> float | None:
        return None if self.ended is None else self.ended - self.started

    @property
    def ttft(self) -> float | None:
        """Time to the first token of the turn's first reply (what -p --output-format json reports)."""
        return self.replies[0].ttft if self.replies else None

    @property
    def model_secs(self) -> float:
        return sum(r.total or 0.0 for r in self.replies)

    def line(self) -> str:
        """'reply 3.2s · first token 0.8s · 52 tok/s · turn 14.1s (3 replies, 7.4s in the model)': the last
        reply, then the whole turn. Empty before the first reply."""
        if not self.replies:
            return ""
        text = f"reply {self.replies[-1].describe()}"
        if self.total is not None:
            text += f" · turn {fmt_secs(self.total)}"
            n = len(self.replies)
            if n > 1:
                text += f" ({n} replies, {fmt_secs(self.model_secs)} in the model)"
        return text


def tool_suffix(secs: float | None) -> str:
    """' · 1.3s' for a tool call slower than TOOL_SHOW_SECS, else ''."""
    return f" · {fmt_secs(secs)}" if secs is not None and secs > TOOL_SHOW_SECS else ""

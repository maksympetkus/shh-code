"""Counts the user reads about model context or output size are in tokens, estimated from characters the
same way the context meter estimates them ("~N tokens") when nothing better is known. Limits the model
reads (AgentResult offsets, the stdin and instruction notes in the prompt) stay exact, in characters."""
import io
from types import SimpleNamespace

from shh_code import cli, status
from shh_code.backends.base import THINK
from shh_code.timing import ReplyTiming
from shh_code.usage import approx_tokens, estimate_tokens


def test_the_estimate_is_the_context_meters():
    assert estimate_tokens(4000) == 1000
    assert approx_tokens(4000) == "~1K tokens"
    assert approx_tokens(6000) == "~1.5K tokens"
    assert approx_tokens(10) == "~3 tokens"


def test_the_thinking_status_counts_tokens():
    assert status.label(THINK, count=6000) == f"{status.LABELS[THINK]}… ~1.5K tokens"
    assert "chars" not in status.label(THINK, count=12)


def test_the_verbose_reply_line_estimates_tokens_without_usage():
    from shh_code.agent import Agent
    timing = ReplyTiming(started=0.0, ended=1.0)
    fake = SimpleNamespace(backend=SimpleNamespace(last_usage=None))
    line = Agent._reply_stats(fake, timing, ["x" * 400])
    assert line.endswith(" · ~100 tokens") and "chars" not in line
    fake.backend.last_usage = {"completion_tokens": 41}
    assert Agent._reply_stats(fake, timing, ["x" * 400]).endswith(" · 41 tokens")


def test_truncated_stdin_tells_the_model_in_exact_characters():
    data, total = cli.read_piped_stdin(io.StringIO("a" * 150), cap=100)
    assert cli.prompt_with_stdin("p", data, total).endswith("[stdin truncated: showed 100 of 150 chars]")

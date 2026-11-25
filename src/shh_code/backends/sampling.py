"""Sampling parameters for chat requests: range checks and the per-model reasoning-effort mapping.

check_sampling() validates temperature, top_p, max_tokens and effort in one place and raises SamplingError
with a message fit to show the user. reasoning_params() is the only place that knows how a model is told
how much to think; backends merge what it returns into the request body. On Tinfoil that body is sealed
with EHBP, so these fields never appear in a header or URL.
"""
from __future__ import annotations

EFFORTS = ("low", "medium", "high", "off")


class SamplingError(ValueError):
    """A temperature, top_p, max_tokens or effort the model cannot take; raised before anything is sent."""

# How each model takes "effort": our level -> the value sent as the top-level "reasoning_effort" field.
# Source: docs.tinfoil.sh/guides/reasoning.md, the enclaves' tinfoil-config.yml and vLLM 0.29. Only
# reasoning_effort is sent, never chat_template_kwargs: GLM ignores enable_thinking, and enable_thinking false
# trips a vLLM bug that leaks reasoning into the content. GLM's template knows only low/high (anything else
# means max, its default) and cannot turn reasoning off; DeepSeek turns "medium" silently into low, so it is
# never sent. Reasoning tokens count toward max_tokens.
EFFORT_TABLE: dict[str, dict[str, str]] = {
    "glm-5-3": {"off": "low", "low": "low", "medium": "high", "high": "max"},
    "deepseek-v4-1-flash": {"off": "none", "low": "low", "medium": "high", "high": "max"},
    # Gemma 4's template only switches thinking on or off: live on 2026-10-07 (v0.0.25, temperature 0) "low",
    # "medium", "high" and "max" were all accepted and gave the very same reply and reasoning, "none" and no
    # field at all gave none. So medium and high go out as "low" and say so.
    "gemma4-31b": {"off": "none", "low": "low", "medium": "low", "high": "low"},
}
EFFORT_NOTES: dict[tuple[str, str], str] = {
    ("glm-5-3", "off"): "glm-5-3 can't turn reasoning off; using low",
    ("gemma4-31b", "medium"): "gemma4-31b only turns reasoning on or off; using low",
    ("gemma4-31b", "high"): "gemma4-31b only turns reasoning on or off; using low",
}


def check_effort(effort: str | None) -> str | None:
    if effort is None:
        return None
    if not isinstance(effort, str) or effort.lower() not in EFFORTS:
        raise SamplingError(f"effort must be one of {', '.join(EFFORTS)} (got {effort!r})")
    return effort.lower()


def check_sampling(*, temperature: float | None = None, top_p: float | None = None, max_tokens: int | None = None,
                   effort: str | None = None, max_tokens_limit: int | None = None) -> None:
    """Raise SamplingError if any given value is out of range. None means "the model's default" and is fine."""
    def number(v) -> bool:
        return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v  # noqa: PLR0124 - rejects NaN (math.isnan overflows on huge ints)

    if temperature is not None and not (number(temperature) and 0 <= temperature <= 2):
        raise SamplingError(f"temperature must be between 0 and 2 (got {temperature!r})")
    if top_p is not None and not (number(top_p) and 0 < top_p <= 1):
        raise SamplingError(f"top_p must be greater than 0 and at most 1 (got {top_p!r})")
    if max_tokens is not None:
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
            raise SamplingError(f"max_tokens must be a whole number of at least 1 (got {max_tokens!r})")
        if max_tokens_limit is not None and max_tokens > max_tokens_limit:
            raise SamplingError(f"max_tokens must be at most {max_tokens_limit}, the model's limit (got {max_tokens})")
    check_effort(effort)


def reasoning_params(model: str, effort: str | None) -> tuple[dict, str | None]:
    """(fields to merge into the request body, note for the user or None).

    effort None sends nothing (the model's default). Models not in EFFORT_TABLE get {} and a note."""
    effort = check_effort(effort)
    if effort is None:
        return {}, None
    table = EFFORT_TABLE.get(model)
    if table is None:
        return {}, f"{model} ignores effort"
    return {"reasoning_effort": table[effort]}, EFFORT_NOTES.get((model, effort))

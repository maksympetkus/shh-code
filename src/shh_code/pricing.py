"""Tinfoil's list prices, pinned here, for the estimated-cost meter (status line, turn summary, /usage).

The meter multiplies the token counts usage.py records by these prices. It is an estimate: the bill comes from
Tinfoil's own metering, and the account balance is only available through Tinfoil's Admin API, which this
program does not use. A model whose price is None is counted in tokens only, and the meter says so.

Where the prices come from: https://api.tinfoil.sh/api/config/models?paid=true, the JSON that tinfoil.sh/pricing
renders (fields inputTokenPricePer1M, cachedInputTokenPricePer1M, outputTokenPricePer1M, requestPrice), read on
2026-11-13 (the 2026-10-09 table had deepseek-v4-1-flash at 0.65 input and 0.13 cached input, and the PII
filter at 0.005 a request; Tinfoil lowered all three). `shh-code prices --check` fetches it again and prints
any difference from this table; nothing is updated automatically, so a change means editing this file and
PRICES_CHECKED by hand. Once PRICES_CHECKED is more than STALE_AFTER_DAYS old, `shh-code prices` and /usage
say so (stale_note) and point at the check; no request is made for that.

Web calls through the Tinfoil websearch enclave. Its "websearch" entry has requestPrice 0.05. The enclave's
source (tinfoilsh/confidential-websearch, internal/server/mcp_server.go and internal/usage/reporter.go) reports
one billable websearch event for every search *and* every fetch tools/call made directly, with a fresh ID each
time, so a WebFetch through the enclave is priced like a WebSearch. We always ask for the PII check, which runs
the "pii-filter" model on the query of each search (requestPrice 0.0002; the enclave counts one billable filter
request per search, fetches have no PII check). We also always ask for the prompt-injection check, which runs
a Tinfoil model over search results and fetched pages: decision-large (0.40 per million input tokens, no output
charge) from websearch v0.6.0, gpt-oss-safeguard-120b (0.15 in / 0.60 out) before it; prices read on
2026-12-11. The enclave does not tell us how many tokens that used, so that part is left out and the web
figures are a floor.
Only calls that came back are counted; a call that failed inside the enclave may still be billed.
"""
from __future__ import annotations

import datetime
from dataclasses import dataclass

PRICES_URL = "https://api.tinfoil.sh/api/config/models?paid=true"
PRICES_SOURCE = f"{PRICES_URL} (behind https://tinfoil.sh/pricing)"
PRICES_CHECKED = "2026-11-13"
PRICES_STATUS = "pinned from api.tinfoil.sh on 2026-11-13"
STALE_AFTER_DAYS = 30


@dataclass(frozen=True)
class Price:
    input_per_m: float  # US dollars per million prompt tokens not served from the prefix cache
    output_per_m: float  # per million output tokens (reasoning included)
    cached_per_m: float | None = None  # per million cached prompt tokens; None: same as input_per_m


PRICES: dict[str, Price | None] = {
    "glm-5-3": Price(1.80, 5.75, 0.45),
    "deepseek-v4-1-flash": Price(0.60, 1.45, 0.01),
    "gemma4-31b": Price(0.40, 1.00),  # no cached-input price listed: cached tokens at the input price
}
# US dollars per call through the Tinfoil websearch enclave ("websearch" requestPrice; fetches are billed the same)
WEBSEARCH_PER_CALL: float | None = 0.05
WEBFETCH_PER_CALL: float | None = 0.05
PII_FILTER_PER_CALL: float | None = 0.0002  # "pii-filter" requestPrice, once per Tinfoil search (we force the check)
# the injection check's model, for the record only: its token counts are not reported, so it is not in the estimate
SAFEGUARD_MODEL = "decision-large"  # websearch v0.6.0 and later
SAFEGUARD_MODEL_BEFORE = "gpt-oss-safeguard-120b"  # websearch releases before v0.6.0


def stale_note(today: datetime.date | None = None) -> str:
    """'' while the pinned table is recent, else a note that it is old and how to compare it (no network)."""
    age = ((today or datetime.date.today()) - datetime.date.fromisoformat(PRICES_CHECKED)).days
    if age <= STALE_AFTER_DAYS:
        return ""
    return (f"the pinned prices are {age} days old and Tinfoil may have changed them; `shh-code prices --check` "
            "compares them with its current list")


def price_for(model: str | None, prices: dict[str, Price | None] | None = None) -> Price | None:
    if not model:
        return None
    return (PRICES if prices is None else prices).get(model)


def cost(price: Price, prompt: int, completion: int, cached: int = 0) -> float:
    """US dollars for one request: uncached prompt tokens at the input price, cached ones at the cached price
    (the input price when there is none), output tokens at the output price."""
    cached = max(0, min(cached, prompt))
    cached_rate = price.input_per_m if price.cached_per_m is None else price.cached_per_m
    return ((prompt - cached) * price.input_per_m + cached * cached_rate + completion * price.output_per_m) / 1e6


def fmt_usd(usd: float) -> str:
    """'$0.142', '$0.10', '$0.0009', '$2.40': the status line's shorter form (three decimals below a dollar, two
    when the third is a zero, four below a cent so small amounts still show)."""
    if usd >= 1:
        return f"${usd:.2f}"
    if usd >= 0.01:
        s = f"{usd:.3f}"
        return "$" + (s[:-1] if s.endswith("0") else s)
    return f"${usd:.4f}" if usd >= 0.00005 or usd == 0 else "<$0.0001"


def check(data) -> list[str]:
    """Differences between the pinned table and the parsed models JSON (a list of entries with modelName and
    pricing), one line each; [] when they agree. Used by `shh-code prices --check`."""
    if not isinstance(data, list):
        return ["the price list is not a JSON list"]
    rows = {m.get("modelName"): m.get("pricing") for m in data if isinstance(m, dict)}
    diffs = []

    def num(v):
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None

    def same(a, b):
        return (a is None and b is None) or (a is not None and b is not None and abs(a - b) < 1e-9)

    for model, price in PRICES.items():
        p = rows.get(model)
        if not isinstance(p, dict):
            diffs.append(f"{model}: not in the list")
            continue
        listed = (num(p.get("inputTokenPricePer1M")), num(p.get("outputTokenPricePer1M")),
                  num(p.get("cachedInputTokenPricePer1M")))
        pinned = (None, None, None) if price is None else (price.input_per_m, price.output_per_m, price.cached_per_m)
        for name, a, b in zip(("input", "output", "cached input"), pinned, listed, strict=True):
            if not same(a, b):
                diffs.append(f"{model} {name} per 1M: pinned {a}, listed {b}")
        if num(p.get("requestPrice")):
            diffs.append(f"{model}: listed with a per-request price of {p.get('requestPrice')}, not counted here")
    for model, per_call in (("websearch", WEBSEARCH_PER_CALL), ("pii-filter", PII_FILTER_PER_CALL)):
        p = rows.get(model)
        listed_call = num(p.get("requestPrice")) if isinstance(p, dict) else None
        if not same(per_call, listed_call):
            diffs.append(f"{model} per request: pinned {per_call}, listed {listed_call}")
    return diffs

"""Token and context accounting for the main agent and its sub-agents.

Every verified reply is recorded once, with the server's token counts and how far we can trust them:

  verified    the counts arrived inside the authenticated response (Tinfoil: within the EHBP stream)
  unverified  the counts arrived in plaintext next to the encrypted reply (the default for a backend that
              does not say otherwise; Tinfoil's are verified)
  est.        the server sent none, so they are estimated as characters / 4

Sub-agents record from their own threads into the main agent's tracker, so every method takes the
tracker's lock. Totals are kept per agent label ("main", "explore#1", ...), per main turn (sub-agent
requests count towards the turn that started them) and for the session. Context use is the prompt size
of an agent's last request compared with the model's context window.

A session is the saved conversation, not this run: after -c, -r or /resume the tracker starts from what the
session's saved usage records say it cost before (Earlier, UsageTracker.earlier_from), and /clear, /mode and
/resume start a new one (UsageTracker.new_session). Turn costs never include that earlier part.

Requests cut off by Ctrl-C or by a stopped sub-agent batch still cost tokens: they are recorded as
cancelled (with the server's counts if any arrived, usually an estimate), count towards the totals and
are pointed out next to them ("incl. 1.2K from cancelled requests"). They are not used for context use.
"""
from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass

from . import pricing
from .backends.base import ModelInfo

VERIFIED, UNVERIFIED, ESTIMATED = "verified", "unverified", "est."
_RANK = {ESTIMATED: 0, UNVERIFIED: 1, VERIFIED: 2}
MAIN = "main"
CostMark = tuple[int, int, int]  # (requests, searches, fetches) recorded so far: UsageTracker.cost_mark
EARLIER = "earlier runs"  # the /usage row of a resumed session's runs before this one
WEB_READER = "web-reader#"  # the agent name prefix of the tool-less readers of web content (web/webtools.py)
OUTBOUND_SCRUB = "outbound-scrub#"  # the "model" pass of the outbound scrub of local search queries (webtools.py)


def web_agent(label: str) -> bool:
    """Whether an agent label's tokens count under web calls: the web readers and the outbound scrub."""
    return label.startswith((WEB_READER, OUTBOUND_SCRUB))
WARN_PCT, ALERT_PCT = 80, 95
SEP = " · "
# /usage's key to the status line's numbers
EXPLAIN = ("context is what the model sees on the next request, against its window (/compact shrinks it); "
           "billed in is the input tokens summed over every request this session, sub-agents included, because "
           "each request sends the conversation again; cached is the part of that served from the prefix cache, "
           "billed at the cached rate where the model has one.")
# the /usage footer line under the est. cost column, so the column and the breakdown add up the same way
COST_COLUMN = ("est. cost is each agent's own tokens and the web calls it made; in the breakdown a web reader's "
               "tokens count under web calls, not sub-agents.")

# Context windows assumed when the backend's model list does not say (and the attested enclave did not
# report its own): the Tinfoil enclaves' vLLM max-model-len. Shown with a "?" either way.
FALLBACK_WINDOWS = {
    "glm-5-3": 1_048_576,
    "deepseek-v4-1-flash": 1_048_576,
    "gemma4-31b": 262_144,
}
DEFAULT_WINDOW = 128_000


def context_window(model: ModelInfo | str) -> tuple[int, bool]:
    """(window, assumed): the model list's figure if it has one, else the fallback table."""
    if isinstance(model, ModelInfo):
        n = model.context_length
        if isinstance(n, int) and not isinstance(n, bool) and n > 0:
            return n, False
        model = model.id
    return FALLBACK_WINDOWS.get(model, DEFAULT_WINDOW), True


def weakest(*provenances: str | None) -> str | None:
    known = [p for p in provenances if p is not None]
    return min(known, key=_RANK.__getitem__) if known else None


def mark(provenance: str | None) -> str:
    """' unverified' / ' est.' after a number; nothing for verified counts."""
    return "" if provenance in (None, VERIFIED) else f" {provenance}"


def fmt(n: int | None) -> str:
    """Compact token count: 950, 12.3K, 128K, 1.5M."""
    if n is None:
        return "-"
    for size, suffix in ((1_000_000, "M"), (1_000, "K")):
        if n >= size:
            v = n / size
            s = f"{v:.1f}" if v < 100 else f"{v:.0f}"
            return s.removesuffix(".0") + suffix
    return str(n)


def level(pct: float | None) -> str | None:
    """Colour for a context percentage: yellow above 80 %, red above 95 %."""
    if pct is None or pct <= WARN_PCT:
        return None
    return "red" if pct > ALERT_PCT else "yellow"


def estimate_tokens(chars: int) -> int:
    return math.ceil(chars / 4)


def approx_tokens(chars: int) -> str:
    """A length in characters as the user sees it: '~1.2K tokens', by the same estimate the context meter
    uses when a server sends no usage."""
    return f"~{fmt(estimate_tokens(chars))} tokens"


def message_chars(messages: list[dict]) -> int:
    """Characters of a request's messages (text and native tool calls), for the estimate."""
    total = 0
    for m in messages:
        c = m.get("content")
        total += len(c) if isinstance(c, str) else len(json.dumps(c)) if c else 0
        if m.get("tool_calls"):
            total += len(json.dumps(m["tool_calls"]))
    return total


@dataclass(frozen=True)
class Request:
    agent: str
    turn: int
    prompt: int
    completion: int
    cached: int
    provenance: str
    cancelled: bool = False
    model: str | None = None  # for the cost estimate (sub-agents may run on another model)


@dataclass
class Totals:
    prompt: int = 0
    completion: int = 0
    cached: int = 0
    requests: int = 0
    provenance: str | None = None  # weakest of the parts; None while empty
    cancelled: int = 0  # tokens (in + out) of the requests among these that were cut off

    def add(self, r: Request) -> None:
        self.prompt += r.prompt
        self.completion += r.completion
        self.cached += r.cached
        self.requests += 1
        self.provenance = weakest(self.provenance, r.provenance)
        if r.cancelled:
            self.cancelled += r.prompt + r.completion

    def summary(self, label: str, *, note: bool = True) -> str:
        """'<label> in 45.1K (30.2K cached) / out 3.2K' plus a provenance mark and (note=True) the cancelled
        note."""
        return (f"{label} {self.in_text()} / out {fmt(self.completion)}{mark(self.provenance)}"
                + (self.cancelled_note() if note else ""))

    def in_text(self, word: str = "in") -> str:
        """'in 45.1K (30.2K cached)'; the cached part only when there is one."""
        cached = f" ({fmt(self.cached)} cached)" if self.cached else ""
        return f"{word} {fmt(self.prompt)}{cached}"

    def cancelled_note(self) -> str:
        return f" (incl. {fmt(self.cancelled)} from cancelled requests)" if self.cancelled else ""


_MAX_COUNT = 10**15  # a saved count or dollar amount above this is not believed (and could not become a float)


def _int(v) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= _MAX_COUNT else None


def _usd(v) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (isinstance(v, int) and not 0 <= v <= _MAX_COUNT):
        return None
    return float(v) if math.isfinite(v) and 0 <= v <= _MAX_COUNT else None


def _prov(v) -> str | None:
    return v if isinstance(v, str) and v in _RANK else None


@dataclass
class Earlier:
    """What a resumed session used and cost before this run, from its saved usage records. usd is None when
    none of it has a price; complete is False when part of it has none (or could not be worked out from an old
    record); repriced says some of it was priced again from saved token counts, because the records were saved
    before they carried the session's cost."""
    tokens: Totals
    usd: float | None = None
    complete: bool = True
    sub: float = 0.0
    web: float = 0.0
    repriced: bool = False

    def add_usd(self, usd: float | None, *, complete: bool = True, sub: float = 0.0, web: float = 0.0) -> None:
        if usd is not None:
            self.usd = (self.usd or 0.0) + usd
            self.sub, self.web = self.sub + sub, self.web + web
        self.complete = self.complete and complete


class UsageTracker:
    def __init__(self, window: int | None = None, *, window_assumed: bool = True) -> None:
        self.lock = threading.Lock()
        self.window = window if window is not None else DEFAULT_WINDOW
        self.window_assumed = window_assumed if window is not None else True
        self.turn = 0
        self._requests: list[Request] = []
        # agent -> estimated context size after a compaction, until that agent's next request is recorded
        self._ctx_estimates: dict[str, int] = {}
        # agent -> what /usage shows after its label, e.g. "deepseek-v4-1-flash · low" for a sub-agent
        self._details: dict[str, str] = {}
        self._searches: list[tuple[str, int]] = []  # (agent, turn) of each Tinfoil WebSearch
        self._fetches: list[tuple[str, int]] = []  # (agent, turn) of each WebFetch through the Tinfoil enclave
        self._settled: CostMark = (0, 0, 0)  # how far turn costs have been shown (settle_turn_cost)
        # the span the latest turn line covered (settle_turn_cost), for /usage's "last turn" to show the same
        self._shown: tuple[CostMark, CostMark] | None = None
        self._base: CostMark = (0, 0, 0)  # where the current session starts in this run (new_session)
        self.earlier: Earlier | None = None  # what the session cost before this run (a resumed one)
        # model id -> Price or None (pricing.PRICES unless a test passes its own table)
        self.prices: dict[str, pricing.Price | None] = pricing.PRICES
        self.search_price: float | None = pricing.WEBSEARCH_PER_CALL
        self.fetch_price: float | None = pricing.WEBFETCH_PER_CALL
        self.pii_price: float | None = pricing.PII_FILTER_PER_CALL  # added to every search (the check is forced on)

    def set_model(self, model: ModelInfo | str) -> None:
        with self.lock:
            self.window, self.window_assumed = context_window(model)

    def new_session(self, earlier: Earlier | None = None) -> None:
        """A new session starts (/clear, /mode) or another one is resumed (-c, -r, /resume, with what it cost
        before as `earlier`): from now on the session's totals are `earlier` plus what is recorded from here,
        replacing whatever the previous session had. Turn costs start here too, so the first turn's cost is that
        turn's alone; anything recorded before (a /compact before /clear) stays with the old session."""
        with self.lock:
            self._base = self._settled = self._mark()
            self._shown = None
            self.earlier = earlier
            self._ctx_estimates.clear()

    def snapshot(self) -> dict:
        """The session's totals so far (its earlier runs included), for the turn's saved usage record
        ("session_total"), so a resumed session starts from what its last saved turn said it had cost."""
        t = self.session()
        usd, complete, sub, web = self.cost_breakdown()
        return {"tokens_in": t.prompt, "tokens_out": t.completion, "cached": t.cached, "requests": t.requests,
                "provenance": t.provenance, "cancelled": t.cancelled,
                "usd": None if usd is None else round(usd, 6), "complete": complete,
                "sub_agents_usd": round(sub, 6), "web_usd": round(web, 6)}

    def earlier_from(self, records: list[dict]) -> Earlier | None:
        """What a saved session used and cost before this run, from its records (LoadedSession.records, meta
        first): the last usage record's "session_total" where there is one, and for usage records without it
        (a record written without it) their token counts priced again from
        the pinned table, at the model in use at that point (main agent and web readers) or the model the
        sub-agent's report names. Such a record cannot say what its web calls cost: when its turn's audit lists
        web calls through the Tinfoil enclave, or the record is malformed, the total is marked incomplete.
        None when the session has no usage records. Records it cannot make sense of never stop a resume: any
        error gives an empty total marked incomplete."""
        try:
            return self._earlier_from(records)
        except Exception:  # noqa: BLE001 - a damaged record costs the earlier figures, never the session
            return Earlier(Totals(), complete=False)

    def _earlier_from(self, records: list[dict]) -> Earlier | None:
        if not records or not isinstance(records[0], dict):
            return None
        model = records[0].get("model") if isinstance(records[0].get("model"), str) else None
        web_turns = {r.get("turn") for r in records
                     if isinstance(r, dict) and r.get("type") == "audit" and isinstance(r.get("turn"), int)
                     and isinstance(r.get("web"), list)
                     and any(isinstance(w, dict) and str(w.get("backend") or "").startswith("tinfoil")
                             for w in r["web"])}
        out: Earlier | None = None
        sub_models: dict[str, str] = {}
        for r in records[1:]:
            if not isinstance(r, dict):
                continue
            t = r.get("type")
            if t == "model_switch" and isinstance(r.get("to"), str):
                model = r["to"]
            elif t == "subagent_summary" and isinstance(r.get("label"), str) and isinstance(r.get("model"), str):
                sub_models[r["label"]] = r["model"]
            elif t == "usage":
                total = r.get("session_total")
                if isinstance(total, dict):
                    out = self._earlier_total(total)
                else:
                    out = out or Earlier(Totals())
                    turn = r.get("turn")
                    # a turn that made web calls, or one that cannot be told (a malformed turn number)
                    unsure = turn in web_turns if isinstance(turn, int) else turn is not None
                    self._reprice(out, r, model, sub_models, incomplete=unsure)
                sub_models = {}
        return out

    @staticmethod
    def _earlier_total(d: dict) -> Earlier:
        requests = _int(d.get("requests")) or 0
        tokens = Totals(_int(d.get("tokens_in")) or 0, _int(d.get("tokens_out")) or 0, _int(d.get("cached")) or 0,
                        requests, _prov(d.get("provenance")) if requests else None, _int(d.get("cancelled")) or 0)
        usd, complete = _usd(d.get("usd")), d.get("complete")
        e = Earlier(tokens)
        e.add_usd(usd, complete=complete is True, sub=_usd(d.get("sub_agents_usd")) or 0.0,
                  web=_usd(d.get("web_usd")) or 0.0)
        # a cost that was saved but cannot be read (a string, a negative or absurd number) is a cost this total
        # leaves out, as is a missing one for a session that made requests: either way it is only partly priced
        rejected = any(d.get(k) is not None and _usd(d[k]) is None for k in ("usd", "sub_agents_usd", "web_usd"))
        if rejected or (usd is None and tokens.requests):
            e.complete = False
        return e

    def _reprice(self, e: Earlier, r: dict, model: str | None, sub_models: dict[str, str], *,
                 incomplete: bool) -> None:
        """Add one old usage record (a turn's tokens per agent, no cost) to `e`, priced again."""
        tin, tout, cached, n = (_int(r.get(k)) for k in ("tokens_in", "tokens_out", "cached", "requests"))
        if n == 0:  # a turn without requests (an old record of one): nothing to price, no provenance to rank
            return
        e.repriced = True
        prov = _prov(r.get("provenance"))
        if tin is None or tout is None:
            e.complete = False
            return
        e.tokens.prompt += tin
        e.tokens.completion += tout
        e.tokens.cached += cached or 0
        e.tokens.requests += n if n is not None else 1
        e.tokens.provenance = weakest(e.tokens.provenance, prov or ESTIMATED)
        agents = r.get("agents")
        parts = [(a, d) for a, d in agents.items() if isinstance(d, dict)] if isinstance(agents, dict) else []
        complete = not incomplete and not (isinstance(agents, dict) and len(parts) < len(agents))
        if not parts:  # no breakdown: all of it as the main agent's
            parts = [(MAIN, {"tokens_in": tin, "tokens_out": tout, "cached": cached or 0})]
        usd = sub = web = 0.0
        priced = False
        for label, d in parts:
            a_in, a_out, a_cached = (_int(d.get(k)) for k in ("tokens_in", "tokens_out", "cached"))
            m = model if label == MAIN or label.startswith(WEB_READER) else sub_models.get(label, model)
            price = pricing.price_for(m, self.prices)
            if price is None or a_in is None or a_out is None:
                complete = False
                continue
            c = pricing.cost(price, a_in, a_out, a_cached or 0)
            usd, priced = usd + c, True
            if web_agent(label):
                web += c
            elif label != MAIN:
                sub += c
        e.add_usd(usd if priced else None, complete=complete, sub=sub, web=web)

    def begin_turn(self) -> CostMark:
        """A new main turn starts; requests recorded from now on (sub-agents' too) belong to it. Returns where
        its cost starts: where the previous turn's cost was settled (settle_turn_cost), so whatever was recorded
        since then (a /compact, a sub-agent that went on after its turn, a turn cut off by Ctrl-C before its
        line) counts towards this turn's, and the turn costs add up to the session's."""
        with self.lock:
            self.turn += 1
            return self._settled

    def settle_turn_cost(self, end: CostMark | None = None) -> CostMark:
        """The turn's cost has been shown, up to `end` (a cost_mark taken before the line went out; now when
        None): everything recorded before it is in that line (or in an earlier turn's), and the next begin_turn
        starts from there. Returns the mark, the end of what this turn's cost covers."""
        with self.lock:
            end = self._mark() if end is None else end
            self._shown = (self._settled, end)
            self._settled = end
            return self._settled

    # ---------------------------------------------------------------- recording

    def record(self, agent: str, prompt: int, completion: int, cached: int = 0,
               provenance: str = VERIFIED, *, cancelled: bool = False, model: str | None = None) -> Request:
        if provenance not in _RANK:
            raise ValueError(f"unknown provenance {provenance!r}")
        with self.lock:
            r = Request(agent, self.turn, prompt, completion, cached, provenance, cancelled, model)
            self._requests.append(r)
            if not cancelled:
                self._ctx_estimates.pop(agent, None)
            return r

    def set_context_estimate(self, agent: str, tokens: int) -> None:
        """After a compaction the last request's prompt size is stale: show this estimate until the next one."""
        with self.lock:
            self._ctx_estimates[agent] = tokens

    def set_detail(self, agent: str, detail: str) -> None:
        with self.lock:
            self._details[agent] = detail

    def display_name(self, agent: str) -> str:
        with self.lock:
            detail = self._details.get(agent)
        return f"{agent} · {detail}" if detail else agent

    def record_response(self, agent: str, usage: dict | None, provenance: str, *, messages: list[dict],
                        reply_chars: int, cancelled: bool = False, model: str | None = None) -> Request:
        """Record one verified reply (or, cancelled=True, one cut off) from the server's usage dict, or
        estimate it if there is none."""
        u = usage if isinstance(usage, dict) else {}
        prompt, completion = _int(u.get("prompt_tokens")), _int(u.get("completion_tokens"))
        if prompt is None or completion is None:
            est = estimate_tokens(message_chars(messages))
            est_cached = min(est, int(est * self.cached_share(agent)))
            return self.record(agent, est, estimate_tokens(reply_chars), est_cached, ESTIMATED, cancelled=cancelled,
                               model=model)
        details = u.get("prompt_tokens_details")
        cached = _int(details.get("cached_tokens")) if isinstance(details, dict) else None
        return self.record(agent, prompt, completion, min(cached or 0, prompt), provenance, cancelled=cancelled,
                           model=model)

    def cached_share(self, agent: str) -> float:
        """The share of the prompt served from the prefix cache in the agent's last request the server counted
        (0.0 if there is none), for an estimated request: the conversation it resends is the same prefix, so
        leaving the cache out would price all of it at the full input rate."""
        with self.lock:
            r = next((r for r in reversed(self._live()) if r.agent == agent and r.provenance != ESTIMATED
                      and r.prompt > 0), None)
        return 0.0 if r is None else max(0.0, min(1.0, r.cached / r.prompt))

    def record_search(self, agent: str) -> None:
        """One WebSearch through the Tinfoil websearch enclave (its per-call price plus one PII filter call)."""
        with self.lock:
            self._searches.append((agent, self.turn))

    def record_fetch(self, agent: str) -> None:
        """One WebFetch through the Tinfoil websearch enclave (billed per call like a search)."""
        with self.lock:
            self._fetches.append((agent, self.turn))

    # ---------------------------------------------------------------- reading

    def _live(self) -> list[Request]:
        return self._requests[self._base[0]:]  # the caller holds the lock

    def _total(self, agent: str | None, turn: int | None) -> Totals:
        t = Totals()
        with self.lock:
            for r in self._live():
                if (agent is None or r.agent == agent) and (turn is None or r.turn == turn):
                    t.add(r)
        return t

    def span_totals(self, since: CostMark, until: CostMark | None = None) -> Totals:
        """Requests recorded after `since` and up to `until` (cost marks; now when None), whoever made them and
        whichever turn they were counted in: the tokens behind turn_cost over the same span."""
        t = Totals()
        with self.lock:
            end = self._mark() if until is None else until
            for r in self._requests[since[0]:end[0]]:
                t.add(r)
        return t

    def session(self, agent: str | None = None) -> Totals:
        """The session's requests, of one agent in this run, or (None) of all of them including the earlier
        runs of a resumed session."""
        t = self._total(agent, None)
        e = self.earlier
        if agent is None and e is not None and e.tokens.requests:
            t.prompt, t.completion, t.cached = (t.prompt + e.tokens.prompt, t.completion + e.tokens.completion,
                                                t.cached + e.tokens.cached)
            t.requests += e.tokens.requests
            t.cancelled += e.tokens.cancelled
            t.provenance = weakest(t.provenance, e.tokens.provenance)
        return t

    def run(self, agent: str | None = None) -> Totals:
        """The session's requests made in this run (its earlier runs left out)."""
        return self._total(agent, None)

    def turn_totals(self, agent: str | None = None, turn: int | None = None) -> Totals:
        """Requests of the latest main turn (or `turn`), sub-agents included unless `agent` is given."""
        return self._total(agent, self.turn if turn is None else turn)

    def last_turn_totals(self, agent: str | None = None) -> Totals:
        """/usage's "last turn": the requests the latest turn line counted (from where the line before it left
        off, so a /compact in between is in it), of one agent or all; before any turn line, the current turn's."""
        with self.lock:
            shown = self._shown
        if shown is None:
            return self.turn_totals(agent)
        t = Totals()
        with self.lock:
            for r in self._requests[shown[0][0]:shown[1][0]]:
                if agent is None or r.agent == agent:
                    t.add(r)
        return t

    def agents(self) -> list[str]:
        """Labels that recorded anything, main first, then in order of appearance."""
        with self.lock:
            seen = dict.fromkeys(r.agent for r in self._live())
        return sorted(seen, key=lambda a: a != MAIN)

    def last(self, agent: str = MAIN) -> Request | None:
        with self.lock:
            return next((r for r in reversed(self._live()) if r.agent == agent and not r.cancelled), None)

    def context(self, agent: str = MAIN) -> tuple[int, float, str] | None:
        """(prompt tokens of the agent's last request, percent of the window, provenance), or None."""
        with self.lock:
            estimate = self._ctx_estimates.get(agent)
        if estimate is not None:
            return estimate, 100.0 * estimate / self.window if self.window else 0.0, ESTIMATED
        r = self.last(agent)
        if r is None:
            return None
        return r.prompt, 100.0 * r.prompt / self.window if self.window else 0.0, r.provenance

    def cost(self, agent: str | None = None, turn: int | None = None, *, earlier: bool = True
             ) -> tuple[float | None, bool]:
        """(estimated US dollars, complete) for the requests of one agent or all (None), of one turn or the
        whole session (with earlier=True and a resumed session, its earlier runs included; earlier=False: this
        run only). The amount is None when nothing in scope has a price; complete is False when some of it (a
        model without a pinned price, or web calls without one) could not be priced. The prompt-injection
        check the enclave runs on web content is never included (its token counts are not reported)."""
        total, priced, complete = 0.0, False, True
        with self.lock:
            requests = [r for r in self._live()
                        if (agent is None or r.agent == agent) and (turn is None or r.turn == turn)]
            searches, fetches = (sum(1 for a, t in calls[base:]
                                     if (agent is None or a == agent) and (turn is None or t == turn))
                                 for calls, base in ((self._searches, self._base[1]), (self._fetches, self._base[2])))
            e = self.earlier if earlier and agent is None and turn is None else None
        if e is not None:
            if e.usd is not None:
                total, priced = total + e.usd, True
            complete = e.complete
        for r in requests:
            price = pricing.price_for(r.model, self.prices)
            if price is None:
                complete = False
                continue
            total += pricing.cost(price, r.prompt, r.completion, r.cached)
            priced = True
        for n, per_call in ((searches, self.search_price), (searches, self.pii_price), (fetches, self.fetch_price)):
            if n:
                if per_call is None:
                    complete = False
                else:
                    total += n * per_call
                    priced = True
        return (total if priced else None), complete

    def _mark(self) -> CostMark:
        return len(self._requests), len(self._searches), len(self._fetches)  # the caller holds the lock

    def cost_mark(self) -> CostMark:
        """Where the session's cost stands now, for turn_cost to price only what is recorded after it."""
        with self.lock:
            return self._mark()

    def cost_breakdown(self, since: CostMark | None = None,
                       until: CostMark | None = None) -> tuple[float | None, bool, float, float]:
        """(session total, complete, sub-agents' share, web calls' share) in US dollars, of what was recorded
        after `since` and up to `until` (cost_mark; now when None), by default (since None) the whole session,
        its earlier runs included when it was resumed. The shares are
        parts of the total, not additions to it: sub-agents are the priced requests of every agent but main and
        the web readers; web is every priced call through the Tinfoil websearch enclave whoever made it
        (searches, their PII check and fetches) plus the web readers' tokens, since a reader only ever runs for
        a web call. Local fetches cost nothing and are not recorded."""
        return self._breakdown(since, until)[:4]

    def _breakdown(self, since: CostMark | None,
                   until: CostMark | None = None) -> tuple[float | None, bool, float, float, bool]:
        """cost_breakdown plus whether any priced request in scope has estimated (not server-reported) token
        counts. An unpriced request says nothing about that: it is not in the amount (it makes it incomplete).
        The earlier runs' part (since None) says nothing about it either: the session total carries no mark."""
        total, sub, web, priced, complete, estimated = 0.0, 0.0, 0.0, False, True, False
        with self.lock:
            e = self.earlier if since is None else None
            since = self._base if since is None else since
            end = self._mark() if until is None else until
            requests = self._requests[since[0]:end[0]]
            searches, fetches = end[1] - since[1], end[2] - since[2]
        for r in requests:  # tokens only: a sub-agent's web calls count under web, so nothing counts twice
            price = pricing.price_for(r.model, self.prices)
            if price is None:
                complete = False
                continue
            estimated = estimated or r.provenance == ESTIMATED
            usd_r = pricing.cost(price, r.prompt, r.completion, r.cached)
            total, priced = total + usd_r, True
            if web_agent(r.agent):
                web += usd_r
            elif r.agent != MAIN:
                sub += usd_r
        for n, per_call in ((searches, self.search_price), (searches, self.pii_price), (fetches, self.fetch_price)):
            if n:
                if per_call is None:
                    complete = False
                else:
                    total, web, priced = total + n * per_call, web + n * per_call, True
        if e is not None:
            complete = complete and e.complete
            if e.usd is not None:
                total, sub, web, priced = total + e.usd, sub + e.sub, web + e.web, True
        return (total if priced else None), complete, sub, web, estimated

    def _empty(self, since: CostMark, until: CostMark | None) -> bool:
        return tuple(since) == (self.cost_mark() if until is None else tuple(until))

    def turn_cost(self, since: CostMark, until: CostMark | None = None) -> dict | None:
        """What was recorded after `since` (the turn's start) and up to `until` (its settled end; now when None)
        cost, for -p --output-format json: usd (None when nothing in it has a price), complete, estimated (some
        priced token counts guessed from characters) and the sub-agents' and web calls' shares of it; None when
        nothing was recorded."""
        if self._empty(since, until):
            return None
        usd, complete, sub, web, estimated = self._breakdown(since, until)
        return {"usd": None if usd is None else round(usd, 6), "complete": complete, "estimated": estimated,
                "sub_agents_usd": round(sub, 6), "web_usd": round(web, 6)}

    def turn_cost_text(self, since: CostMark, until: CostMark | None = None, *, utf8: bool = True) -> str:
        """'$0.0123 (sub-agents $0.004, web $0.05)' for what was recorded after `since` and up to `until`, in the
        status line's form ('+' when part of it has no price, the parts only when nonzero), with '≈' in front
        when some of the priced token counts are estimated; '–' when nothing in it has a price, '' when nothing
        was recorded. Without UTF-8 output '~' and '-' stand in for '≈' and '–'."""
        if self._empty(since, until):
            return ""
        usd, complete, sub, web, estimated = self._breakdown(since, until)
        if usd is None:
            return "–" if utf8 else "-"
        text = (("≈" if utf8 else "~") if estimated else "") + pricing.fmt_usd(usd) + ("" if complete else "+")
        parts = [f"{name} {pricing.fmt_usd(v)}" for name, v in (("sub-agents", sub), ("web", web)) if v > 0]
        return f"{text} ({', '.join(parts)})" if parts else text

    def cost_text(self, *, breakdown: bool = True) -> str:
        """'$0.142 (sub-agents $0.031, web $0.10)': the session's estimated total, with '+' when part of it has
        no price, then which parts of it went on sub-agents and web calls, each only when nonzero; '' when
        nothing is priced."""
        usd, complete, sub, web = self.cost_breakdown()
        if usd is None:
            return ""
        text = pricing.fmt_usd(usd) + ("" if complete else "+")
        parts = [f"{name} {pricing.fmt_usd(v)}" for name, v in (("sub-agents", sub), ("web", web)) if v > 0]
        return f"{text} ({', '.join(parts)})" if breakdown and parts else text

    def cost_note(self) -> str:
        """The /usage footer: what the estimate is, or why there is none."""
        usd, complete = self.cost()
        if usd is None:
            if not self.session().requests:
                return ""
            return (f"cost: not estimated, tokens only (no pinned Tinfoil price for these models; the table was "
                    f"{pricing.PRICES_STATUS})")
        part = "" if complete else " (+ unpriced requests not included)"
        _, _, sub, web_usd = self.cost_breakdown()
        shares = [f"{name} {pricing.fmt_usd(v)}"
                  for name, v in (("sub-agents", sub), ("web calls", web_usd)) if v > 0]
        of_which = f", of which {' and '.join(shares)}" if shares else ""
        web = ""
        with self.lock:
            e = self.earlier
            if self._searches[self._base[1]:] or self._fetches[self._base[2]:] or (e is not None and e.web):
                each = (f" ({pricing.fmt_usd(pricing.WEBSEARCH_PER_CALL)} each)"
                        if pricing.WEBSEARCH_PER_CALL is not None else "")
                web = (f"; web calls at Tinfoil's per-request prices{each} plus their readers' tokens, the injection "
                       "check's tokens not included")
        runs, saved = "", ""
        if e is not None and (e.tokens.requests or e.usd):
            now = self.cost(earlier=False)
            this = ("nothing yet" if self._empty(self._base, None) else "-" if now[0] is None
                    else pricing.fmt_usd(now[0]) + ("" if now[1] else "+"))
            before = "-" if e.usd is None else pricing.fmt_usd(e.usd) + ("" if e.complete else "+")
            runs = f" (earlier runs {before}, this run {this})"
            saved = ("; the earlier runs' part comes from the session's saved usage records"
                     + (", some of it priced again from their token counts at today's pinned prices" if e.repriced
                        else ""))
        return (f"cost: {pricing.fmt_usd(usd)} this session in all{part}{runs}{of_which}. It is an estimate from "
                f"token counts x Tinfoil list prices pinned {pricing.PRICES_CHECKED}{web}{saved}; your bill comes "
                f"from Tinfoil's metering" + (f" ({stale})" if (stale := pricing.stale_note()) else ""))

    # ---------------------------------------------------------------- formatting

    def context_text(self, agent: str = MAIN) -> tuple[str, str | None]:
        """('context 12.3K of 128K (10%)', colour or None); ('', None) before the first request."""
        c = self.context(agent)
        if c is None:
            return "", None
        used, pct, prov = c
        return f"context {self._ctx(used, pct, ' of ')}{mark(prov)}", level(pct)

    def _ctx(self, used: int, pct: float, sep: str = "/") -> str:
        return f"{fmt(used)}{sep}{fmt(self.window)}{'?' if self.window_assumed else ''} ({pct:.0f}%)"

    def session_text(self) -> str:
        """'billed in 45.1K (30.2K cached) · out 3.2K', a provenance mark and the cancelled note; '' if empty."""
        t = self.session()
        if not t.requests:
            return ""
        return f"{t.in_text('billed in')}{SEP}out {fmt(t.completion)}{mark(t.provenance)}{t.cancelled_note()}"

    def status_variants(self, *, session_label: bool = False) -> list[list[tuple[str, str | None]]]:
        """The usage part of the status line, widest first, for the status line to take the first that fits:

          context 20.2K of 1M (2%) · billed in 189K (138K cached) · out 5.1K · $0.142 (sub-agents $0.031, web $0.10)

        As the terminal narrows, the cost breakdown goes first, then "out", then "billed in" becomes "in",
        then the cost, then the tokens, leaving the context alone. [] before the first request. With
        session_label (the turn's usage line, where the turn's own cost comes first) the cost reads
        "session $0.142" ("session (incl. resumed) $0.142" when it counts earlier runs of a resumed session),
        never with the breakdown: the status line has that."""
        ctx = self.context_text()
        t = self.session()
        full_cost, total = self.cost_text(), self.cost_text(breakdown=False)
        if session_label:
            with self.lock:
                e = self.earlier
            resumed = e is not None and bool(e.tokens.requests or e.usd)
            word = "session (incl. resumed)" if resumed else "session"
            full_cost = total = f"{word} {total}" if total else ""
        if not t.requests:
            return [[ctx]] if ctx[0] else []
        m, note = mark(t.provenance), t.cancelled_note()
        billed, short, out = t.in_text("billed in"), t.in_text("in"), f"out {fmt(t.completion)}{m}{note}"
        head = [ctx] if ctx[0] else []

        def cost(text: str) -> list[tuple[str, str | None]]:
            return [(text, None)] if text else []

        variants = [
            head + [(billed, None), (out, None)] + cost(full_cost),
            head + [(billed, None), (out, None)] + cost(total),
            head + [(billed + m, None)] + cost(total),
            head + [(short + m, None)] + cost(total),
            head + [(short + m, None)],
            head,
        ]
        unique = []
        for v in variants:
            if v and v not in unique:
                unique.append(v)
        return unique

    def segments(self) -> list[tuple[str, str | None]]:
        """The full usage parts (the turn's usage line): context, billed in, out and cost, empty ones left out."""
        variants = self.status_variants()
        return variants[0] if variants else []

    def table(self) -> str:
        """The /usage table: last turn and session per agent, with context use."""
        agents = self.agents()
        e = self.earlier if self.earlier is not None and (self.earlier.tokens.requests or self.earlier.usd) else None
        if not agents and e is None:
            return "No requests yet."
        rows = [["agent", "in", "out", "cached", "in", "out", "cached", "context (last request)", ""]]

        def row(name: str, turn: Totals, sess: Totals, ctx: str) -> list[str]:
            prov = mark(weakest(turn.provenance, sess.provenance)).strip()
            return [name, *(fmt(n) for n in (turn.prompt, turn.completion, turn.cached,
                                             sess.prompt, sess.completion, sess.cached)), ctx, prov]

        for a in agents:
            c = self.context(a)
            rows.append(row(self.display_name(a), self.last_turn_totals(a), self.session(a),
                            self._ctx(c[0], c[1]) if c else ""))
        labels = list(agents)
        if e is not None:  # the session's earlier runs, as one row: their agents are not told apart
            rows.append([EARLIER, "", "", "", *row(EARLIER, Totals(), e.tokens, "")[4:]])
            labels.append(EARLIER)
        if len(labels) > 1:
            rows.append(row("total", self.last_turn_totals(), self.session(), ""))
            labels.append("total")
        w = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]

        def cols(cells: list[str], lo: int, hi: int) -> str:
            return "  ".join(cells[i].rjust(w[i]) for i in range(lo, hi))

        turn_w = len(cols(rows[0], 1, 4))
        lines = [" " * (w[0] + 3) + "last turn".ljust(turn_w + 4) + "session"]
        for r in rows:
            lines.append(f" {r[0].ljust(w[0])}  {cols(r, 1, 4)}    {cols(r, 4, 7)}   {r[7].ljust(w[7])}  {r[8]}")
        if self.cost()[0] is not None:  # an estimated-cost column for each agent's session, when priced
            costs = [self._cost_cell(None if a == "total" else a) for a in labels]
            cw = max(len("est. cost"), *map(len, costs))
            body = [ln.rstrip() for ln in lines[1:]]
            w_body = max(map(len, body))
            lines = [lines[0], *(ln.ljust(w_body) + "  " + c.rjust(cw)
                                 for ln, c in zip(body, ["est. cost", *costs], strict=False))]
        note = self.session().cancelled_note()
        if note:
            lines.append(f" session totals{note}")
        lines.append(" " + SEP.join(t for t, _ in self.segments()))
        lines.append(f" {EXPLAIN}")
        if self.cost()[0] is not None:
            lines.append(f" {COST_COLUMN}")
        cost_note = self.cost_note()
        if cost_note:
            lines.append(f" {cost_note}")
        return "\n".join(line.rstrip() for line in lines)

    def _cost_cell(self, agent: str | None) -> str:
        if agent == EARLIER and self.earlier is not None:
            usd, complete = self.earlier.usd, self.earlier.complete
        else:
            usd, complete = self.cost(agent)
        return "-" if usd is None else pricing.fmt_usd(usd) + ("" if complete else "+")

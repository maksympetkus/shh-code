"""Offline count of "avoidable" model requests in saved agent transcripts. No model calls, no network.

Run: .venv/bin/python scripts/avoidable_requests.py PATH... [--json] [--sample-seed N]

PATH is a transcript.json written by scripts/prompt_eval.py (a list of agents, each with "label", "depth",
"model" and "history" in the OpenAI chat format) or a directory searched for them. The recorded usage is read
from the child.json next to each transcript when it is there.

The question is how many requests a harness that lets the model pre-commit later tool calls (guarded steps,
as in the Steps tool) could have skipped. Request k+1 of an agent counts when its tool calls were already
determined before request k's tool results came back. Two measures:

strict  no argument token of request k+1 is new in request k's results (a token that occurs there and nowhere
        in the context before them: system prompt, user prompt, earlier messages and results, request k's own
        calls), every one of request k's results is a success, and request k+1 makes tool calls. Tokens the model
        writes itself, such as new code in an edit or a commit message, are allowed: they did not come from the
        results. A "run these if the previous calls worked" chain made at request k could have carried them.
loose   the same without the success condition: request k's results may include failures, so request k+1 may
        depend on whether request k's calls worked, but not on anything they returned. This is the upper bound
        for a guard that branches on success or failure.

The only difference between the two is that condition on request k's outcome. A third count, verbatim, is the
strict requests whose argument tokens all occur in the context before request k's results (nothing written
anew either): re-issued commands and paths.

A request without tool calls is a final answer and never counts; the first request of an agent has no request
before it. Prose that comes with tool calls is narration and does not block either measure.

Tokens (tokens()): maximal runs of letters, digits and _ . / ~ - (leading "./" and "-", trailing punctuation
stripped), every "/"-separated component of such a run and every suffix path of it (so "tests/test_a.py"
matches the absolute path a tool printed), identifier-like words and numbers, and each pair of adjacent words on
one line ("return Hello", "Hello name"). The pairs are what catch an edit whose old text was copied from a file
read in request k even when each of its words, taken alone, was already in the prompt. Single letters are
dropped; digits are kept. Matching is case-sensitive. Punctuation-only differences are invisible to it.

A tool result is a failure when it starts with "[error]" (errors, denials, interruptions) or reports a
non-zero "exit code:".

Savings: skipping request k+1 means its calls are emitted by request k and its results come back with
request k's. The tokens that were new in request k+1 (request k's reply and results) are then sent new in
request k+2 instead, so the uncached input stays about the same; what goes away is the re-read of request
k+1's whole prompt. Each skipped request therefore saves its input tokens at the cached-input price (the
estimate assumes the prefix was cached, as it mostly is). Per-request input is not recorded, so it is
estimated as a per-run fixed part (system prompt and tool schemas, fitted so the run's sum matches its
recorded input) plus a quarter of the characters of the messages before it.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FAILURE_EXIT = re.compile(r"^exit code: (-?\d+)")
RUN = re.compile(r"[A-Za-z0-9_./~-]+")
WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?")
SYNTHETIC_REPLY = "[interrupted by user]"  # written by the agent loop after an interruption, not a model reply


def _keep(tok: str) -> bool:
    return len(tok) > 1 or tok.isdigit()


def tokens(text: str) -> set[str]:
    """The token set used for both the context and the arguments (see the module docstring)."""
    out: set[str] = set()
    for m in RUN.finditer(text):
        run = m.group(0)
        while run.startswith("./"):
            run = run[2:]
        run = run.lstrip("-").rstrip(".,-/:")
        if not run:
            continue
        if _keep(run):
            out.add(run)
        if "/" in run:
            parts = [p for p in run.split("/") if p]
            for i in range(len(parts)):
                suffix = "/".join(parts[i:])
                if _keep(suffix):
                    out.add(suffix)
        out.update(w for w in WORD.findall(run) if _keep(w))
    for line in text.splitlines():
        words = [w for w in WORD.findall(line) if _keep(w)]
        out.update(f"{a} {b}" for a, b in zip(words, words[1:], strict=False))
    return out


def _strings(value: Any) -> Iterable[str]:
    """The string and number leaves of a decoded argument object (keys are parameter names, not content)."""
    if isinstance(value, dict):
        for v in value.values():
            yield from _strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)
    elif isinstance(value, bool) or value is None:
        return
    else:
        yield str(value)


def decode_args(raw: Any) -> Any:
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except ValueError:
            return raw
    return raw


def is_failure(result: str) -> bool:
    text = result.lstrip()
    if text.startswith("[error]"):
        return True
    m = FAILURE_EXIT.match(text)
    return bool(m and int(m.group(1)) != 0)


@dataclass
class Call:
    name: str
    args: Any
    result: str | None = None

    def canonical(self) -> str:
        return self.name + json.dumps(self.args, sort_keys=True, ensure_ascii=False)

    def arg_tokens(self) -> set[str]:
        out: set[str] = set()
        for s in _strings(self.args):
            out |= tokens(s)
        return out


@dataclass
class Request:
    index: int  # 0-based among this agent's real requests
    prose: str
    calls: list[Call]
    chars_before: int  # characters of the messages this request was sent with, system prompt excluded
    context_text: str  # everything before this request's results: earlier messages, its prose and its calls
    results_text: str = ""


@dataclass
class Verdict:
    index: int
    strict: bool
    loose: bool
    repeat_any: bool  # at least one call repeats an earlier call exactly
    repeat_all: bool  # every call repeats an earlier call exactly
    bash_rerun: bool  # a Bash command identical to an earlier one
    prev_failed: bool
    verbatim: bool = False  # strict, and every argument token was already in the context before k's results
    new_from_results: list[str] = field(default_factory=list)  # argument tokens first seen in k's results
    unseen: list[str] = field(default_factory=list)  # argument tokens in no earlier context (model-written)


def _message_text(m: dict) -> str:
    parts = [str(m.get("content") or "")]
    for tc in m.get("tool_calls") or []:
        fn = tc.get("function") or {}
        parts.append(str(fn.get("name") or ""))
        parts.extend(_strings(decode_args(fn.get("arguments"))))
    return "\n".join(parts)


def parse_history(history: list[dict]) -> list[Request]:
    """The agent's real model requests in order, each with its calls, their results and its context."""
    requests: list[Request] = []
    context: list[str] = []
    chars = 0
    by_id: dict[str, Call] = {}
    current: Request | None = None
    for m in history:
        role = m.get("role")
        if role == "assistant":
            content = str(m.get("content") or "")
            calls_raw = m.get("tool_calls") or []
            if not calls_raw and content.strip() == SYNTHETIC_REPLY:
                current = None
                continue
            calls = []
            for tc in calls_raw:
                fn = tc.get("function") or {}
                call = Call(str(fn.get("name") or ""), decode_args(fn.get("arguments")))
                by_id[str(tc.get("id"))] = call
                calls.append(call)
            text = _message_text(m)
            context.append(text)
            current = Request(len(requests), content, calls, chars, "\n".join(context))
            requests.append(current)
            chars += len(text)
        elif role == "tool":
            result = str(m.get("content") or "")
            answered = by_id.get(str(m.get("tool_call_id")))
            if answered is not None:
                answered.result = result
            if current is not None:
                current.results_text += "\n" + result
            context.append(result)
            chars += len(result)
        else:
            if role != "system":  # the system prompt is in the fitted fixed part, not chars_before
                chars += len(str(m.get("content") or ""))
            context.append(str(m.get("content") or ""))
    return requests


def classify(requests: list[Request]) -> list[Verdict]:
    """A verdict for every request after the first."""
    verdicts = []
    seen_calls: set[str] = set()
    seen_bash: set[str] = set()
    for i, req in enumerate(requests):
        if i > 0:
            prev = requests[i - 1]
            before = tokens(prev.context_text)
            new_in_results = tokens(prev.results_text) - before
            args: set[str] = set()
            for c in req.calls:
                args |= c.arg_tokens()
            from_results = sorted(args & new_in_results)
            unseen = sorted(args - before - new_in_results)
            prev_failed = any(c.result is None or is_failure(c.result) for c in prev.calls)
            has_calls = bool(req.calls) and bool(prev.calls)
            loose = has_calls and not from_results
            strict = loose and not prev_failed
            reps = [c.canonical() in seen_calls for c in req.calls]
            bash = any(c.name == "Bash" and isinstance(c.args, dict) and str(c.args.get("command")) in seen_bash
                       for c in req.calls)
            verdicts.append(Verdict(i, strict, loose, any(reps), bool(reps) and all(reps), bash, prev_failed,
                                    strict and args <= before, from_results, unseen))
        for c in req.calls:
            seen_calls.add(c.canonical())
            if c.name == "Bash" and isinstance(c.args, dict):
                seen_bash.add(str(c.args.get("command")))
    return verdicts


def request_inputs(requests: list[Request], recorded_input: int | None) -> list[float]:
    """Estimated input tokens of each request: a fixed part fitted to the recorded total plus chars/4."""
    var = [r.chars_before / 4 for r in requests]
    if not requests:
        return []
    fixed = max(0.0, ((recorded_input or 0) - sum(var)) / len(requests)) if recorded_input else 0.0
    return [fixed + v for v in var]


def find_transcripts(paths: list[Path]) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        out.extend(sorted(p.rglob("transcript.json")) if p.is_dir() else [p])
    return out


def run_name(path: Path) -> str:
    return path.parent.name


def analyse(path: Path) -> list[dict]:
    """One row per agent in the transcript."""
    agents = json.loads(path.read_text(encoding="utf-8"))
    usage: dict = {}
    child = path.with_name("child.json")
    if child.exists():
        usage = json.loads(child.read_text(encoding="utf-8")).get("usage") or {}
    rows = []
    for a in agents:
        reqs = parse_history(a.get("history") or [])
        verdicts = classify(reqs)
        main = a.get("depth") in (0, None)
        inputs = request_inputs(reqs, usage.get("input_tokens") if main and len(agents) == 1 else None)
        rows.append({"run": run_name(path), "path": str(path), "agent": a.get("label"), "model": a.get("model"),
                     "requests": len(reqs), "recorded_requests": usage.get("requests") if main else None,
                     "recorded_input": usage.get("input_tokens") if main else None,
                     "recorded_cached": usage.get("cached_tokens") if main else None,
                     "inputs": inputs, "verdicts": verdicts, "reqs": reqs})
    return rows


def steps_overhead_tokens() -> int:
    """Tokens the Steps tool adds to every request: its schema and its system-prompt section (chars/4)."""
    from shh_code import prompt
    from shh_code.tools import STEPS_TOOL
    props = {p.name: {"type": p.type, "description": p.description, **({"items": p.items} if p.items else {})}
             for p in STEPS_TOOL.params}
    schema = {"type": "function", "function": {"name": STEPS_TOOL.name, "description": STEPS_TOOL.description,
                                               "parameters": {"type": "object", "properties": props}}}
    text = json.dumps(schema, ensure_ascii=False) + prompt._STEPS_SECTION
    return -(-len(text) // 4)


def summarise(rows: list[dict], model_prices: dict) -> dict:
    per_run = []
    overhead = steps_overhead_tokens()
    for r in rows:
        price = model_prices.get(r["model"])
        cached_rate = (price.cached_per_m if price and price.cached_per_m is not None else
                       (price.input_per_m if price else 0.0)) / 1e6
        input_rate = (price.input_per_m if price else 0.0) / 1e6
        strict = [v for v in r["verdicts"] if v.strict]
        loose = [v for v in r["verdicts"] if v.loose]
        saved_strict = sum(r["inputs"][v.index] for v in strict)
        saved_loose = sum(r["inputs"][v.index] for v in loose)
        n = r["requests"]
        over_tok = overhead * n
        over_usd = overhead * input_rate + overhead * max(0, n - 1) * cached_rate if n else 0.0
        per_run.append({
            "run": r["run"], "agent": r["agent"], "model": r["model"], "requests": n,
            "recorded_requests": r["recorded_requests"], "strict": len(strict), "loose": len(loose),
            "loose_after_failure": sum(1 for v in loose if v.prev_failed),
            "verbatim": sum(v.verbatim for v in r["verdicts"]),
            "repeat_any": sum(v.repeat_any for v in r["verdicts"]),
            "repeat_all": sum(v.repeat_all for v in r["verdicts"]),
            "bash_rerun": sum(v.bash_rerun for v in r["verdicts"]),
            "recorded_input": r["recorded_input"],
            "saved_tokens_strict": round(saved_strict), "saved_tokens_loose": round(saved_loose),
            "saved_usd_strict": saved_strict * cached_rate, "saved_usd_loose": saved_loose * cached_rate,
            "steps_overhead_tokens": over_tok, "steps_overhead_usd": over_usd,
        })
    return {"steps_overhead_tokens_per_request": overhead, "runs": per_run}


def sample(rows: list[dict], seed: int, n_pos: int, n_neg: int) -> dict:
    """Random strict-positive and negative requests for a hand check, as (run, request number) pairs."""
    pos: list[tuple[str, str, int]] = []
    neg: list[tuple[str, str, int]] = []
    for r in rows:
        for v in r["verdicts"]:
            (pos if v.strict else neg).append((r["run"], r["agent"], v.index + 1))
    rnd = random.Random(seed)  # noqa: S311 - picks a sample, not a secret
    return {"strict_positive": rnd.sample(pos, min(n_pos, len(pos))),
            "negative": rnd.sample(neg, min(n_neg, len(neg)))}


def markdown(summary: dict) -> str:
    head = ("| run | model | requests | strict (verbatim) | loose (after failure) | repeats any/all | Bash re-runs | "
            "saved tok strict | saved $ strict | Steps overhead tok | Steps overhead $ |")
    lines = [head, "|" + "---|" * 11]
    for x in summary["runs"]:
        lines.append(f"| {x['run']} | {x['model']} | {x['requests']} | {x['strict']} ({x['verbatim']}) | {x['loose']} "
                     f"({x['loose_after_failure']}) | {x['repeat_any']}/{x['repeat_all']} | {x['bash_rerun']} | "
                     f"{x['saved_tokens_strict']} | {x['saved_usd_strict']:.5f} | {x['steps_overhead_tokens']} | "
                     f"{x['steps_overhead_usd']:.5f} |")
    return "\n".join(lines)


def totals(summary: dict) -> dict:
    runs = summary["runs"]
    n = len(runs) or 1
    keys = ("requests", "strict", "loose", "loose_after_failure", "verbatim", "repeat_any", "repeat_all", "bash_rerun",
            "saved_tokens_strict", "saved_tokens_loose", "saved_usd_strict", "saved_usd_loose",
            "steps_overhead_tokens", "steps_overhead_usd")
    out: dict[str, Any] = {"runs": len(runs)}
    for k in keys:
        s = sum(x[k] for x in runs)
        out[k] = s
        out[k + "_mean"] = s / n
    reqs = out["requests"] or 1
    candidates = sum(max(0, x["requests"] - 1) for x in runs) or 1
    out["strict_share_of_requests"] = out["strict"] / reqs
    out["loose_share_of_requests"] = out["loose"] / reqs
    out["strict_share_of_candidates"] = out["strict"] / candidates
    rec = sum(x["recorded_input"] or 0 for x in runs) or 1
    out["recorded_input"] = rec
    out["strict_saved_share_of_input"] = out["saved_tokens_strict"] / rec
    out["steps_overhead_share_of_input"] = out["steps_overhead_tokens"] / rec
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("paths", nargs="+", type=Path, help="transcript.json files or directories holding them")
    ap.add_argument("--json", action="store_true", help="print the summary as JSON")
    ap.add_argument("--sample-seed", type=int, help="also print a random hand-check sample with this seed")
    ap.add_argument("--sample-pos", type=int, default=15)
    ap.add_argument("--sample-neg", type=int, default=10)
    ap.add_argument("--explain", action="store_true",
                    help="list each request's verdict with the argument tokens that decided it (prints tokens "
                         "from the transcripts: keep the output private)")
    args = ap.parse_args(argv)
    from shh_code.pricing import PRICES

    files = find_transcripts(args.paths)
    if not files:
        print("no transcript.json found", file=sys.stderr)
        return 1
    rows = [row for f in files for row in analyse(f)]
    summary = summarise(rows, PRICES)
    by_model: dict[str, list[dict]] = {}
    for x in summary["runs"]:
        by_model.setdefault(str(x["model"]), []).append(x)
    result = {"per_run": summary["runs"], "steps_overhead_tokens_per_request":
              summary["steps_overhead_tokens_per_request"],
              "by_model": {m: totals({"runs": xs}) for m, xs in by_model.items()}}
    if args.sample_seed is not None:
        result["sample"] = sample(rows, args.sample_seed, args.sample_pos, args.sample_neg)
    if args.json:
        print(json.dumps(result, indent=1))
    else:
        print(markdown(summary))
        for m, t in result["by_model"].items():
            print(f"\n{m}: {t['runs']} runs, {t['requests']} requests; strict {t['strict']} "
                  f"({t['strict_mean']:.2f}/run), loose {t['loose']} ({t['loose_mean']:.2f}/run)")
        print(f"Steps overhead: {summary['steps_overhead_tokens_per_request']} tokens per request")
        if "sample" in result:
            print(json.dumps(result["sample"]))
    if args.explain:
        for r in rows:
            for v in r["verdicts"]:
                print(f"{r['run']} #{v.index + 1}: strict={v.strict} loose={v.loose} prev_failed={v.prev_failed} "
                      f"from_results={v.new_from_results[:8]} unseen={v.unseen[:8]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

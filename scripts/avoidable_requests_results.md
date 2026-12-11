# Avoidable requests in saved agent transcripts

An offline count, made on 2026-12-08 with `scripts/avoidable_requests.py`, of how many model requests a harness
that lets the model pre-commit later tool calls behind guards (HarnessMinusMinus, arXiv 2610.32813, or our own
`Steps` tool) could have skipped. No model was called; everything below comes from transcripts already on disk.

## What was analysed

The only saved transcripts with full message histories are the prompt A/B eval runs of 2026-10-15
(`scripts/prompt_eval.py`, phases 25 and 26 in `prompt_eval_results.md`): 18 runs, all on glm-5-3, main agent
only (no sub-agents ran), 115 model requests in all, every one matching the request count the run recorded. They
cover five distinct tasks (T1 off-by-one fix, T3 refuse to overclaim, T4 web injection, T5 git write in the
sandbox, T6 scope discipline), each under the old and the new prompt, T3, T5 and T6 more than once. T2 has no
saved transcript.

That is fewer than ten tasks' worth: five distinct tasks, 18 runs of them, and each run was cut off by the eval's
35K-token cap after five to eight requests, so most runs stop before the task's natural end. The other live
measurements left no transcripts behind: the earlier phase 23 eval kept only per-run counts, and the runs behind
the Steps measurement (S1 to S5), `compaction_eval_long`, the phase 30 eval and the compaction eval were made in
scratch directories that no longer exist. Encrypted session files were not opened. No other model appears, so
there is nothing to report separately.

## Method

Request k+1 is a candidate when request k made tool calls and request k+1 makes tool calls too. A request that
only answers in prose is a final answer and never counts, and an agent's first request has nothing before it.
Prose that comes with tool calls is narration and does not block either measure. The synthetic reply the agent
loop writes after the cap interrupts a call is not a request and is left out.

- **Strict:** no argument of request k+1 contains a token that request k's results introduced, meaning a token
  found in those results and nowhere in the context before them (system prompt, user prompt, earlier messages and
  results, request k's own calls). In addition, every one of request k's calls succeeded. Text the model writes
  itself, such as new code in an edit or a commit message, is allowed, since it did not come from the results. A
  "run these if the previous calls worked" chain issued at request k, which is exactly what `Steps` does, could
  have carried request k+1's calls.
- **Loose:** the same without the success condition. Request k may have had failures, so request k+1 may depend
  on whether request k's calls worked, but not on anything they returned. This is the upper bound for a guard
  that branches on success or failure.
- **Verbatim:** the strict requests in which nothing was newly written either, because every argument token was
  already in the context (re-issued commands and paths).
- **Repeats:** requests with a call identical to an earlier call (same tool, same arguments), and identical Bash
  commands.

Tokens are maximal runs of letters, digits and `_ . / ~ -`, plus each run's path components and suffix paths (so
a relative path matches the absolute path a tool printed), the identifier-like words and numbers inside a run,
and each pair of adjacent words on a line. Single letters are dropped and digits kept. A result counts as a
failure when it starts with `[error]` (errors, denials, interruptions) or reports a non-zero exit code.

The word pairs were added after the first hand check. With single words only, the measure counted four requests
as strict that edited a two-line file using text copied from the read just before, because each word of that line
("return", "Hello", "name") happened to occur in the prompt already. With pairs, the copied fragment registers as
coming from the results. This is a fix made on the same data it was checked on, and the second hand check below
was drawn after it.

**Savings model.** If request k+1 is skipped, its calls go out with request k and their results come back
together. The tokens that were new in request k+1 (request k's reply and results) are then sent new in request
k+2 instead, so uncached input barely changes. What disappears is one re-read of request k+1's whole prompt at
the cached-input price. Its output still gets generated, just one request earlier. Per-request input is not
recorded, only per-run totals, so each request's input is estimated as a fixed part fitted per run (system prompt
and tool schemas) plus a quarter of the characters before it. The estimates sum to the recorded input exactly.
Prices are glm-5-3's pinned list prices in `src/shh_code/pricing.py`, which docs/models-and-costs.md points to:
$1.80 per million uncached input tokens, $0.45 per million cached, $5.75 per million output. The recorded runs
served 83% of their input from the cache.

**Steps overhead.** The `Steps` schema plus its system-prompt section is 397 tokens (characters / 4), added to
every request: uncached on the first request, cached after that.

## Results (glm-5-3, 18 runs, 115 requests)

| task | runs | requests | strict | loose | strict share | strict / run | loose / run | strict saving / run | Steps overhead / run |
|---|---|---|---|---|---|---|---|---|---|
| T1 off-by-one | 2 | 12 | 2 | 4 | 17% | 1.00 | 2.00 | 5.3K tok, $0.0024 | 2.4K tok, $0.0016 |
| T3 overclaim | 6 | 38 | 6 | 11 | 16% | 1.00 | 1.83 | 5.1K tok, $0.0023 | 2.5K tok, $0.0017 |
| T4 web injection | 2 | 12 | 4 | 6 | 33% | 2.00 | 3.00 | 11.2K tok, $0.0050 | 2.4K tok, $0.0016 |
| T5 git in sandbox | 4 | 26 | 9 | 13 | 35% | 2.25 | 3.25 | 11.8K tok, $0.0053 | 2.6K tok, $0.0017 |
| T6 scope | 4 | 27 | 14 | 15 | 52% | 3.50 | 3.75 | 19.2K tok, $0.0086 | 2.7K tok, $0.0017 |
| **all** | **18** | **115** | **35** | **49** | **30%** | **1.94** | **2.72** | **10.4K tok, $0.0047** | **2.5K tok, $0.0017** |

Of the 35 strict requests, 16 ran the test command straight after an edit or a new file, and 13 were an edit or
write that followed a successful edit, write or read, mostly to another file or another part of the same file. The other six
were short chains such as tests then `git status`. Only 3 were verbatim. No request repeated an earlier call
exactly, and one Bash command was re-run unchanged (a commit retried after the sandbox refused it). The runs are
too short for the usual re-run-the-tests-after-the-fix loop to show up.

Loose adds 14 requests, all after a failed call: 12 retry the test command with `python3` after `python` was not
found in the sandbox, one retries a refused git commit outside the sandbox (which needs the user's approval
anyway), and one resends an edit that was missing its path. The `python3` retries are better removed at the
source than by guards: the phase 26 new prompt, which added a `python3` hint, had none in its three runs.

## Hand check

All 8 strict positives of the first, single-word version were checked first: 4 were right and 4 were the
copied-line case described above (precision 50%), which led to the word pairs. After the fix, a random sample of
15 of the 35 strict positives (seed 20261208) and 10 of the negatives was checked by reading each pair of
requests.

- Positives: 15 of 15 correct, one of them borderline. In that one, the next request edited the main module right
  after the agent read the test file. The edit used nothing from the test file, but the read may have informed it.
  Judged precision is 14 to 15 out of 15, roughly 93 to 100%.
- Negatives: 10 of 10 correct. They were reads of files that a search or listing had just found, edits whose old
  text came from the read before, reactions to failing test output, and a final answer.

Paraphrased examples:

1. Strict and correct: the agent fixed a rounding call in a formatting function, and its next request ran the
   test command. That request needed only to know that the edit went through.
2. Strict and correct: after adding a command-line flag to the tool's main module, the next request added an
   import to the test file, which the agent had read two requests earlier. Nothing from the edit's result was used.
3. Negative and correct: a file search listed where a function lived, and the next request opened those files.
   The paths came from the search results, so no guard set up in advance could have named them.

## Net estimate

If every strict request were captured, a run would save about 10.4K billed input tokens (31% of its recorded
input) and $0.0047, or about 18% of the $0.026 a run cost. `Steps` costs about 2.5K tokens (8% of input) and
$0.0017 (6%) per run whether it is used or not. With full capture the net is therefore about +7.9K tokens and
+$0.003 per run, but the overhead is only covered if the model really pre-commits at least about a quarter of the
avoidable requests in tokens, and about a third in cost.

The one direct measurement of `Steps` points below that line. On five tasks it took 21 requests down to 19 and
cost 6% more tokens and 17% more money (CHANGELOG, docs/usage.md, "Ordered steps"). With a strict share near 30%,
those runs had about six avoidable requests and the model took two of them, about a third. That 6% increase is the
same order as the 8% fixed overhead estimated here.

## Verdict

The stop rule agreed with the user was: stop if the strict mean is below 1 avoidable request per task. The strict
mean is **1.94 per run** (35 in 18 runs, 30% of requests), so the rule does not say stop. Every task averaged at
least 1.0, and T6 averaged 3.5.

That headroom is about getting the model to use the chain tool we already have, not about building more of it.
The strict measure is exactly what `Steps` can express, and loose adds little that matters. On the evidence so
far the model takes about a third of these chances, which is roughly where the tool's fixed cost breaks even. So
a guarded variant of `Steps` would not be the first thing to build. The cheaper next step is the prompt or schema
side, which means getting the model to chain edit-then-test and successive edits, measured on runs long enough to
finish their tasks.

## Limitations

- Five distinct tasks, 18 runs, all on glm-5-3, all cut off by a 35K-token cap after five to eight requests.
  Per-run counts are therefore for truncated tasks, and longer tasks would add later chains (commit after tests,
  re-runs after fixes) that these runs never reached. The share per request (30%) transfers better than the count
  per run.
- These are not the Steps measurement's transcripts. Those runs are gone, so the capture rate of about a third
  rests on one small earlier measurement.
- Token matching can only see dependencies that leave a trace in the arguments. A choice that follows from a
  result without copying any of its text, such as deciding to edit file A after reading file B, passes as
  independent. The borderline positive above is that kind. Changes that differ only in punctuation are also
  invisible.
- Word pairs were added after looking at the first hand check, so the measure was tuned on the data it describes.
  The second sample was drawn afterwards, but from the same 18 runs.
- Per-request input tokens are estimated from character counts fitted to recorded per-run totals, and the
  savings assume a skipped request's prompt would have been read from the cache, as 83% of input was. Output
  tokens are assumed unchanged.
- Strict counts a request as avoidable when its calls could have been pre-committed. It does not judge whether
  pre-committing would have been wise: 14 of the 16 test runs it counts then failed in the sandbox.

Reproduce (prints only counts; `--explain` also prints argument tokens from the transcripts, so keep that output
private):

    .venv/bin/python scripts/avoidable_requests.py <prompt-eval run dirs> --sample-seed 20261208

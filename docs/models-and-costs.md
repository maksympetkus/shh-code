# Models and costs

The models shh-code allows, how reasoning effort is sent to each, and how the cost and token figures are worked out.

## The models

Only chat models, each tied to the GitHub repository whose signed releases its enclave must run. The GPU column is what each was last seen on, for display only:

| model | repository | GPUs (last seen) | context | last seen on (2026-10-07; glm-5-3 2026-10-13) |
|---|---|---|---|---|
| `glm-5-3` (default) | `tinfoilsh/confidential-glm5-3-nvfp4` | 4 | 1M | SEV-SNP (AMD Turin), Blackwell (B300) |
| `deepseek-v4-1-flash` | `tinfoilsh/confidential-deepseek-v4-1-flash` | 4 | 1M | TDX, Blackwell (B200 or B300; 2026-11-19) |
| `gemma4-31b` | `tinfoilsh/confidential-gemma4-31b` | 1 | 256K | SEV-SNP (AMD Genoa) or TDX, one H100-class Hopper GPU |

Any other model id is refused before a network call. How a model's enclave is found and checked is in [Attestation and verification](attestation.md).

## Reasoning effort

`--effort`, `/effort` and the sub-agents' `effort` parameter take `low`, `medium`, `high` or `off`. Each model understands its own values, so the level is translated and sent as `reasoning_effort` inside the encrypted request body:

| level | glm-5-3 | deepseek-v4-1-flash | gemma4-31b |
|---|---|---|---|
| off | low (GLM cannot turn reasoning off; a note says so) | none | none |
| low | low | low | low |
| medium | high | high | low (a note says so) |
| high | max | max | low (a note says so) |

Gemma 4 only switches thinking on or off. Tried live on 2026-10-07, its enclave accepted `low`, `medium`, `high` and `max` and gave the same reply with the same reasoning for all four, so `medium` and `high` are sent as `low` with a note rather than pretending to think harder. Left at its default, gemma4-31b does not reason at all.

Without a level nothing is sent and the model uses its own default. Reasoning tokens count against `--max-tokens`.

## Cost

The status line also ends with the estimated cost of the whole session, as in `$0.142 (sub-agents $0.031, web $0.10)`. The first figure is the grand total. The ones in brackets say how much of it went on sub-agents (their tokens) and on web calls (the calls through the Tinfoil enclave plus the tokens of the readers that read what came back); they are already inside the total, not on top of it, and each one only appears once it is above zero, so a session without sub-agents or priced web calls shows just the total. Local fetches cost nothing and are not counted.

A session here is the saved conversation, not the run of the program: after `-c`, `-r` or `/resume` the total, and the `billed in` and `out` token counts beside it, include what the session's earlier runs used, `/resume` into another session swaps in that session's earlier figures, and `/clear` and `/mode` start a new session at zero.

The earlier part comes from the session's saved turns: each turn's usage record keeps the session's totals so far, cost included, and the last of them is where a resumed session starts. A session whose records lack those totals has its turns priced again from the token counts each turn saved, at the pinned prices, with each turn's main agent and web readers on the model in use at that point and each sub-agent on the model its report names. Such records do not say what web calls cost, so a turn that made web calls through the Tinfoil enclave, or a record with counts missing or damaged, adds a `+`. Anything spent after the last turn of a run, such as a `/compact` just before you quit, `/clear` or `/resume`, is not in a saved record and is left out of the total after a resume.

`/usage` adds an `est. cost` column per agent and a footer that spells the split out (`$0.142 this session in all, of which sub-agents $0.031 and web calls $0.10`) and says how it was worked out. In a resumed session the agent rows are this run's, an `earlier runs` row holds the earlier runs' tokens and cost (their agents are not told apart), the `total` row adds them up, and the footer gives both parts (`$0.142 this session in all (earlier runs $0.097, this run $0.045), ...`). The column holds each agent's own tokens and the web calls it made, so a reader's tokens sit in its own `web-reader#N` row there and count under web calls in the split.

The estimate is the recorded token counts times Tinfoil's list prices: prompt tokens served from the prefix cache at the cached-input price where the model has one (gemma4-31b has none, so its cached tokens count at the input price), the rest at the input price, output tokens at the output price. Reasoning tokens are part of the output count the server reports and are not added on top.

Only requests that reached the server are counted. A request that fails before it is sent (a network error, Ctrl-C or a stopped batch before anything came back) costs nothing, as Tinfoil bills no request that fails before the model starts responding. A reply cut off part way, by Ctrl-C, a stopped batch or a dropped connection, is counted from the server's figures when they arrived, and otherwise estimated from the characters sent and received. Such an estimate assumes the same share of the prompt came from the cache as in that agent's last request the server counted (none if there was none), and is marked ` est.` in `/usage`.

Web calls through the Tinfoil enclave add $0.05 each, searches and fetches alike (the enclave's source bills every direct search or fetch call as one request), plus $0.0002 per search for the PII filter, which this program always switches on. The prompt-injection check also always runs, on Tinfoil's decision-large model from websearch v0.6.0 (gpt-oss-safeguard-120b on earlier releases), but the enclave does not report how many tokens it used, so it is not in the estimate and the web part is a floor. A total that includes requests without a price ends in `+`.

### The turn's cost

The turn's usage line says what that turn alone cost, right after its own tokens, and ends with the session's total, labelled and without the breakdown (the status line has that): `turn in 1.2K / out 310 · $0.0123 (sub-agents $0.004, web $0.055) · context 20.2K of 1M (2%) · billed in 189K (138K cached) · out 5.1K · session $0.142`. After `-c`, `-r` or `/resume` into a session that already had runs, that label reads `session (incl. resumed) $0.142`, since the total then includes what the earlier runs cost.

A turn's cost covers everything recorded since the previous turn's line, so the turn figures add up to the session's: a `/compact` between turns, a sub-agent that was still finishing after its turn ended, or a turn cut off by Ctrl-C before its line could be shown all count towards the next line. The first turn after `-c`, `-r`, `/resume` or `/clear` starts afresh: its cost is that turn's alone, and the earlier runs show only in the session total. It is split the same way as the session total (sub-agent and web parts only when above zero, `+` when part of it has no price).

It starts with `≈` when some of the priced token counts had to be estimated because the server sent none, and reads `–` when nothing in the turn has a known price; without UTF-8 output these are `~` and `-`. On a narrow terminal the session part shrinks the way the status line does, and goes altogether before the line would wrap. The session total itself carries no `≈`; the ` est.` mark on its token counts says when some were estimated.

### The prices

The prices are pinned in `src/shh_code/pricing.py` with their source (`https://api.tinfoil.sh/api/config/models?paid=true`, the list behind tinfoil.sh/pricing) and the date they were read, 2026-11-13; they are not fetched at run time. Once that date is more than 30 days old, `shh-code prices` and `/usage` add a note saying so and pointing at `--check`; working that out needs no network. `shh-code prices` prints the pinned table, and `shh-code prices --check` downloads Tinfoil's list again and prints any differences; it never updates the file, so the estimates keep the pinned prices until a release updates them.

`prices --check` exits 0 when the lists agree, 1 when they differ or the list cannot be read, and 2 for any other argument; `prices --help` prints its help and exits 0. The download is read like the other small JSON replies: raw, at most 2 MB once unpacked, and within 30 seconds. Either way the meter is only an estimate: the bill comes from Tinfoil's own metering, and your balance is only available through Tinfoil's Admin API, which this program does not use.

## Tokens and context

Token use is tracked too. Once a request has been made, the status line ends with something like `context 20.2K of 1M (2%) · billed in 189K (138K cached) · out 5.1K · $0.142 (sub-agents $0.031, web $0.10)`, and each turn ends with a line giving the same plus that turn's own tokens in and out, sub-agents included.

The two token figures measure different things, which is why the second is usually far larger. `context` is what the model will see on the next request, compared with its context window; `/compact` shrinks it. `billed in` is the input tokens added up over every request of the session, sub-agents included: each request sends the whole conversation again, so the same text is paid for many times, and `cached` is the part of that served from the prefix cache, billed at the cheaper cached-input rate where the model has one (gemma4-31b has none). `/usage` prints the same line under its table with a one-line reminder of what each number means.

On a narrow terminal the line gives up the cost breakdown first, then `out`, then shortens `billed in` to `in`, then drops the cost, then the tokens, and keeps the context to the last.

Context use is the size of the last request's prompt against the model's context window; it turns yellow above 80 % and red above 95 % (no colour with `NO_COLOR`). After attestation the CLI asks the enclave's own `/v1/models` (vLLM's `max_model_len`) over the connection pinned to the attested key; `glm-5-3` reported 1M tokens on 2026-10-07. If that fails, the figure comes from a built-in table and is shown with a question mark (`128K?`).

How far the numbers can be trusted depends on where they came from. Tinfoil reports usage inside the authenticated EHBP stream, so its counts are as verified as the reply. When a server sends no usage at all, the counts are estimated at four characters per token and marked `est.`. A total that mixes sources carries the weakest mark.

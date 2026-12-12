# Using shh-code

The full reference for working with shh-code day to day: the commands, what the screen shows, the REPL, scripting with `-p`, the tools and sub-agents, chat mode, project instructions and compaction. Flags and settings are in [Configuration](configuration.md); sessions and memory in [Sessions and memory](sessions-and-memory.md).

## Commands at a glance

```
shh-code                       # interactive REPL in the current directory
shh-code -p "explain main.py"  # one prompt, print the answer, exit
git diff | shh-code -p "review this change"   # piped input goes along with the prompt
shh-code -p "list the TODOs" --output-format json
shh-code --list-models         # the allowed models (shh-code's own fixed allowlist)
shh-code --auto                # auto mode: edits and sandboxed Bash without asking, risky calls still asked
shh-code -c                    # pick up the most recent saved session of this project
shh-code -c -p "what did I ask before?"
shh-code sessions list         # saved sessions of this project
shh-code memory list           # saved memories, yours and this project's
shh-code chat                  # a general assistant instead of the coding agent (see Chat mode)
shh-code prices                # the pinned Tinfoil prices; --check compares them with Tinfoil's list
```

## Starting up

On start the CLI lists models, attests the chosen one and prints a short banner. If any check fails it exits before sending anything. On Tinfoil, an interactive start looks like this under the logo:

```
  shh-code 0.5.0 · glm-5-3 · code mode · incognito

  ✓ verified  glm-5-3 · AMD Turin + 4× NVIDIA GB110 · v0.0.7 (latest)
              14/14 checks in 4.2s · /attest for details
  Not covered: what the code does inside, GPU-to-GPU links, proof to others, which enclave you get; see /attest

  project   ~/proj (git)
  sandbox   bwrap · writes in project only · network asks · unsandboxed asks
  memory    0 user · 0 project (read-only)
  web       search: tinfoil · fetch: tinfoil, then local · asks each time
  rules     SHH.md, sub/SHH.md
  saving    off (incognito)

  /help commands · Esc stops a reply · Ctrl-D exits
```

The header names the version, the model, the mode and `incognito` or `sealed`. The verdict line gives the attested CPU (the AMD product from the VCEK, or Intel TDX), the GPU count and model as NVIDIA's tokens name it, and the code release the enclave runs, with how many checks passed and how long the attestation took on the line under it. The verdict word, the hardware and the release tag are bold. On an older release that the provider still lists, the verdict stays green (every check passed), the summary line says `older release` and a dim notice under it gives the detail; startup first looks for a host on the latest release (docs/attestation.md). Only a withdrawn release you chose to continue with makes the verdict yellow, `✓ verified (withdrawn release)`, with a yellow notice. The per-check list is left to `/attest`, which prints it in full, and to `--verbose`, which adds it under the verdict. Under the verdict, one line names what the attestation does not cover (`Not covered: what the code does inside, GPU-to-GPU links, proof to others, which enclave you get; see /attest`); `/attest` lists each item in a sentence or two, and SECURITY.md has the technical detail.

Warnings and notes from startup (a sandbox that is off or unavailable, an `SHH.local.md` that git does not ignore, the move into `~/.shh`, an older or withdrawn release) come next, one item each, wrapped at the terminal width. Then the settings: the project directory and any `--add-dir` directories, the Bash sandbox (`refused` instead of `asks` for unsandboxed runs under `--sealed`), the memory counts, where web search and fetch go (or `off` and why), the instruction files read at startup (`none` when there are none), and whether the session is saved. The effort shows up as a row too when one is set, and chat mode lists its tools in place of the project, sandbox and rules rows. Below 70 columns the summary moves under the verdict and long values are cut with `…`; `NO_COLOR` prints it without colour, and without UTF-8 the glyphs are ASCII (`ok verified`, `-` between parts, `*` before a notice).

When the attestation fails, nothing is shortened: the banner prints every check, the failed one marked `✗`, and the list of what is not covered, then the error, and no settings follow. With `-p` none of this layout is used; the banner goes to stderr in its plain form, with every check and the one-line summary of what is not covered:

```
shh-code 0.5.0
backend: tinfoil   model: glm-5-3   provider: Tinfoil
enclave: glm-5-3-inf17-1.tinfoil.containers.tinfoil.dev (direct; the Tinfoil router is not used for inference)
code: tinfoilsh/confidential-glm5-3-nvfp4@v0.0.7 (latest release per api.github.com, Sigstore-verified)
platform: SEV-SNP, 4 NVIDIA GPU(s) attested via NRAS
keys: TLS SPKI f3541021b4da3f8e…, HPKE cd4a017fb24847d7…
strict: response AEAD-bound to attested key ✓
  ✓ document format and nonce: v3 document, challenge carries our fresh 32-byte nonce
  ✓ REPORT_DATA binding: ...
  ✓ code provenance (Sigstore): ...
  ...
  ✓ NVIDIA GPU attestation (NRAS): 4 GPU(s) GB110: signed by NVIDIA, nonce fresh, ...
Not covered: what the code does inside, GPU-to-GPU links, proof to others, which enclave you get; see /attest
strict mode: on
```

When an `--effort` is set the banner has an `effort:` line saying what is sent, and when instruction files (AGENTS.md, SHH.md, SHH.local.md and their imports) were found at startup an `instructions:` line names them; files below the current directory get a `loaded instructions:` line later, when the agent first reaches them.

Startup talks to several services before the first prompt (AMD, Intel, NVIDIA, GitHub, Sigstore and the enclave itself; see [Network access](network.md#domains-to-allow)). A request that gets no answer at all, or a 429 or 5xx, is tried up to three times, after 0.5 and 1.5 seconds; anything else, and every failed check, stops at once. When AMD, Intel, NVIDIA or GitHub still gives no answer, or one of those, after the third try, the enclave host it was checking is skipped (never used, nothing sent) and the next one tried; when no host can be checked, shh says which service is down instead of reporting a failed attestation (see [When a service the checks need is down](attestation.md#when-a-service-the-checks-need-is-down)). Enclave hosts are the exception: there are several of them, so one that hangs is left after its first timeout and the next host is tried (see [Tinfoil backend](attestation.md#finding-an-enclave-host)).

### The logo

Above the banner, an interactive start shows a logo: a block of hex rain, one digit on every other column, with the word SHH hidden in it. There are no letters to spot; the word is a dot-matrix of cells showing the same random hex as everything around them. While the startup attestation runs, the rain falls and each check that passes lights a few more of those cells in bold green, picked at random across all three letters, so the word assembles as you watch. Under the word, "🔒 Sovereign Human Headspace" drops in the same way: with each passing check a few of its characters are let go, one after another, and each falls from the top of the block down its own column, through the rain and the word, in the same bold green, until it lands on the row below the word. The rain falls through that row as well.

When everything passes, any characters still in the air finish their fall (this adds a fraction of a second at most) and the logo settles into the still version, with `🔒 Sovereign Human Headspace` under the word, the same sparse grey hex on either side of it as in the rows above, and the `shh-code` wordmark below. Every cell of the word turns a brighter bold green, darker on a light background the terminal reports, against a sparse, dim grey rest. Nothing is drawn on a background colour, so the logo sits on your terminal's own background whatever it is. Other styles, such as a halo of grey dots around the word, are kept in the code (`HALO_STYLE` in `logo.py`); `scripts/logo_preview.py` plays the real animation against an offline fake attestation, once per style and once failing, so they can be compared by eye.

When attestation fails the lit cells turn red and scatter across the block, the word dissolves, and the usual error follows. The animation only runs while attestation is in progress. After a pass it waits at most 0.45 seconds for the last characters to land; after a failure or Ctrl-C it stops at once. It is plain ASCII and leaves the cursor and colours as it found them, Ctrl-C included. `--no-animations` or `"ui": {"animations": false}` in your own settings.json shows the still logo instead, and `NO_COLOR` shows it without any colour, where the word's cells are uppercase hex letters inside a ring of dots and the even sparser rest lowercase. A terminal narrower than 62 columns gets a one-line wordmark, and `-p`, `--list-models` and output that is not a terminal get no logo at all.

## The status line

While it works, a single status line on stderr says what is happening, with a spinner and a running seconds counter: fetching the model list, attesting the enclave (with the step it is on, such as verifying the CPU, the GPUs via NVIDIA or the Sigstore release), sending the encrypted request, waiting for the first byte, thinking (with a running count of the reasoning so far, estimated as `~N tokens` at about four characters a token, the estimate the context meter uses), running a tool, and verifying the response.

The counter for the model's work (sending, waiting, thinking, writing, verifying) runs from the moment the request goes out, so it keeps climbing through the phases of one reply; other steps count from their own start.

With Markdown rendering the line also stays up while the reply is being written, between the blocks that appear as they complete; with raw output it disappears while reply text streams. It is gone before any prompt or tool output, and is only drawn when stderr is a terminal, so piped output never contains it. `NO_COLOR` turns off its dimming.

Each turn ends with a single line such as `✓ verified 5 responses · tinfoil · glm-5-3-inf17-1… · strict ✓`, which counts every reply verified in the turn, sub-agents' included, and describes the last one; `--verbose` prints the full line for each reply instead. The words `✓ verified` are in green, and they always mean strict verification: a reply whose bytes are not bound to the attested key is rejected rather than shown as a weaker pass. The rest of the line is dimmed, and so is the durations line under it.

A reply that fails verification gets no summary line: it is reported in red on its own. A reply cut off by the network (the connection to the enclave dropped mid-reply) is discarded the same way, with nothing it asked for run, but it is a network problem, not a doubt about the enclave: it is worded as one, and with `-p` the run ends with exit code 3, not 1. The next request attests the enclave again first, and says so once in a dim line: `re-attesting glm-5-3 after the connection dropped mid-reply`. Before anything of a reply arrives, network trouble is retried quietly (see [Retries](#retries)). Without colour (`NO_COLOR`, or output that is not a terminal) the same words are printed with no escape codes.

### Following a long turn: the todo list

For a task of more than a few steps, the model keeps a todo list with the TodoWrite tool: short steps in order, each pending, in progress, completed or dropped, and sometimes a one-line note on what it is doing now. The main agent's system prompt asks it to set the list up first, keep it current as steps finish or the approach changes, and skip it for small tasks. An update needs no permission and returns a one-line acknowledgement, and the model is told to send it in the same reply as the calls that do the work, so keeping the list costs no extra requests.

While the turn runs, the status line shows the step in hand, what comes next, how long the turn has run and how many tool calls it has made:

```
⠋ Waiting for response… 3s · ▸ 3/6 Fix the parser edge cases · next: Run the test suite · 4m 12s · 23 calls
```

On a narrower terminal the next step goes first, then the step's text is shortened, down to `▸ 3/6`. What you type or queue meanwhile has rows of its own below the status line (see [Typing while the agent works](#typing-while-the-agent-works)), so it takes no room from the step. Steps marked dropped are not counted.

In the scrollback, a dim checklist appears only when the list changes, never on every call. The whole list (`✓` done, `▸` in progress, `·` pending, `×` dropped; ASCII `x > . -`) is printed when it is first set, when steps are added, removed, reworded or reordered, and once more when every step is finished:

```
todos · 1/4
  ▸ Read the parser
  · Fix the parser edge cases
  · Add tests
  · Run the test suite
```

When only statuses move on, one line says what finished and what started, such as `✓ Read the parser · ▸ 2/4 Fix the parser edge cases`, and a new note prints as `now: …`. The update itself has no tool line and does not count as a call in a batch box. The text comes from the model, so escape sequences and control characters are removed and it is cut to one line of at most 120 characters; a list keeps its first 20 steps.

Without a list, a turn that has run for 60 seconds or made 8 tool calls shows the time, the count and what the last call did instead, such as `1m 05s · 9 calls · editing parser.py`. That is worked out locally from the call; no request is made to summarise anything.

`/todos` (or `/plan`) prints the whole list at any time, with the lists of the last few sub-agents. The list is saved with the session and comes back with `-c` and `/resume`, and a compaction puts it, as it stands, right after the reloaded instruction files. A sub-agent has a list of its own, shown as `▸ 2/4 …` on its row of the status block. With `-p` nothing is drawn live, and the checklist goes to stderr only with `--verbose`. In chat mode there is no todo list.

Times shown anywhere (session lists, `/audit`, `sessions show`) are local time with the UTC offset, such as `2026-10-07 14:03 +02:00`.

A full verification line, as `--verbose` prints it for each reply, looks like this:

```
✓ verified 1 response · tinfoil · glm-5-3-inf17-1.tinfoil.containers.tinfoil.dev · tinfoilsh/confidential-glm5-3-nvfp4@v0.0.7 · SEV-SNP · 4 GPUs · strict: response AEAD-bound to attested key ✓
```

On a terminal, the status line also shows how the work in progress is protected. While the model is working, and there is an attested session whose checks all passed, the spinner gives way to a lock and a short strip of shimmering "ciphertext", followed by the step, the counter and what it is sealed to:

```
🔒 9f▒c4░e1▓0b thinking 4s · sealed to SEV-SNP enclave (glm-5-3, 4 GPUs)
🔒 a3▓77░c2▒5d searching 2s · via attested websearch enclave · query redacted
↗ ··•·· fetching locally 1s · the site sees your IP
```

The words follow the live state, not a setting. Before an enclave has been attested, after a session was dropped, while the websearch enclave is still being attested, and for anything else, the plain spinner and label are shown. A search or fetch that goes out from this machine (local search, a local fetch, the local fallback of a Tinfoil fetch) never shows the lock or the ciphertext strip: it gets a neutral dot moving to the right and says who sees what.

The line is drawn about ten times a second, each frame overwriting the last in place under the same lock as all other output, so it does not flicker or mix with the reply; it is never drawn while a prompt, a question or the voice level meter has the terminal, and Ctrl-C clears it at once. It is cut to the terminal width (the strip goes first, then the end of the text). Without a UTF-8 terminal it falls back to ASCII (`[#] 9f:c4.e1-0b thinking 4s - sealed to ...`, and `|/-\` for the spinner), and with `NO_COLOR` the shimmer and colours go and only the characters change. It is never shown with `-p` (which keeps the plain spinner when stderr is a terminal) or without a terminal. `--no-animations` or `"ui": {"animations": false}` in your own settings.json turns it off and also stops the spinner from turning.

The line also shows the session's cost and token use (labelled `session (incl. resumed)` when it counts earlier runs of a resumed session); see [Cost](models-and-costs.md#cost) and [Tokens and context](models-and-costs.md#tokens-and-context).

### Durations

After the ✓ line comes a line with how long things took, for example `reply 3.2s · first token 0.8s · 52 tok/s · turn 14.1s (3 replies, 7.4s in the model)`. The first part is about the turn's last reply: the time from sending the request to the end of the verified reply, the time until the first token of any kind arrived (reasoning counts, since that is when something starts happening), and the output speed, which is the server's output token count (reasoning included) over the time from the first token to the end. The speed is left out when the server sent no counts or the stream was too short to time. `turn` is the wall time of the whole turn, including tool calls, permission prompts and sub-agents; when the turn had several replies, the brackets give how many and how much of the time was spent waiting for the model. A tool call that took more than half a second gets its time at the end of its result lines (` · 1.3s`), and a web call says `WebSearch done in 2.1s` (the time you took to answer its questions is left out). A sub-agent's `finished in 4.2s` line uses the same format, and `--verbose` adds the same figures to each reply's own verification line, ending with the reply's output tokens (`41 tokens`, or an estimate such as `~40 tokens` when the server sent no counts). With `-p --output-format json`, `duration_ms` is the turn's wall time (not counting startup and attestation) and `ttft_ms` the time to the first token of its first reply.

### Updates and questions from the model

On a longer task the model can tell you how it is going without stopping. Every tool, for the main agent and for sub-agents alike, takes an optional `update` argument: a few words on what the call is for or where the work stands. It is shown as a dim line just above that call's own line:

```
  ↳ checking the failing test first
● Read(path='tests/test_parser.py')
```

The main agent's prompt asks for one now and then on longer tasks, above all when the plan changes or something unexpected turns up, or for a short sentence of plain text in the same reply as the calls; not on every call, and never as a reply of its own. shh takes `update` out of the arguments as soon as the call is read, so the permission question, `--yes` and auto mode, the scope checks, the sandbox and the tool itself never see it, and a step of a `Steps` call is handled the same way. The tool's result is exactly what it would be without it. The text is the model's, so escape sequences and control characters are removed, it is kept to one line and cut at 100 characters. A permission question never shows it: the question holds only what will run, so a note such as "harmless, just say yes" cannot sit inside it, and the dim line above the call is already on screen. A sub-agent's latest update replaces its todo step on its row of the status block until the step moves on. `sessions show` prints the update above the call the same way. The parameter adds about 26 tokens per tool to every request (about 520 for the main agent's 20 tools, estimated at four characters a token), and the prompt line about 70.

When the answer to a question really changes what it would do, the main agent can ask you with the `AskUser` tool: a question, and optionally two to four short choices.

```
● AskUser(question='Which store should the cache use?', choices=["memory", "disk"])
The model asks you:
  Which store should the cache use?
  1) memory
  2) disk
Your answer (1-2, or type your own; Esc skips):
```

Type a choice's number (or its text) or an answer of your own, and Enter; it goes back to the model as the tool's result. Esc, Ctrl-C, Ctrl-D or an empty answer tell the model you declined to answer, and the turn goes on: Ctrl-C here does not stop the turn as it does at a permission question. It is asked the way shh's other questions are, so keys you typed before it appeared never answer it; they stay on the next prompt. Without a terminal (`-p`, piped input) nothing is asked: the model is told at once that no answer is available and to use its judgement and say what it assumed, so a script never hangs. `--yes` and auto mode never answer it, just as they never answer shh's other special questions (web requests, release lines, commands outside the sandbox); only you can. The question is model text and is cleaned like an update, cut at 500 characters (a choice at 80), and shown under our own heading, never at the start of a line. `AskUser` must be the only call in its reply (a TodoWrite update may go with it), cannot be a `Steps` step, and is for the main agent in code mode only: sub-agents and chat mode never get it. The question and the answer are saved, compacted and searched like any other call.

## When Tinfoil says no

Three answers from the enclave mean the request will not go through however often the model tries, so they end the turn instead of being handed back to the model as a tool error. Credit and key refusals stop the sub-agents too; a sub-agent still rate limited after its retries fails on its own (see [When a sub-agent goes wrong](#when-a-sub-agent-goes-wrong)). You get one message for the turn, however many sub-agents ran into it:

- out of credit (HTTP 402, or an `insufficient_quota` error code): top up on the Billing page of the Tinfoil dashboard;
- API key rejected (401 or 403): the key is invalid or revoked, and the message says where it was read from (the `TINFOIL_API_KEY` environment variable or the key file; see [API keys](files-and-keys.md#api-keys)). A 401 or 403 later in a session that arrives without EHBP sealing may instead mean the enclave changed its keys, so that message says the key may be invalid or revoked or the enclave's keys may have changed, and the next request attests the enclave again;
- rate limited (429): the request is sent again as described under [Retries](#retries), and only if the last try is refused too does the turn stop, asking you to wait a minute.

A 402 or 429 that arrives without EHBP sealing (from a front end before the enclave) is taken as the same refusal, with its body left unread; unlike a 401 or 403 it does not drop the attested session.

### Retries

A request that fails for a reason another try may fix is sent again up to five times, after about 1, 2, 4, 8 and 16 seconds (each wait varies by a fifth, so sub-agents that hit the same busy server do not all come back at once), or after the wait a `Retry-After` header asks for when that is longer, at most 60 seconds (a `Retry-After` of 0 or a date already past keeps the usual wait). That covers a 429, a 502, 503 or 504 from Tinfoil's front end without EHBP sealing (the status line says, for example, `the enclave's front end answered HTTP 503 (busy); retrying in 2s`), a 5xx the enclave itself sent, a connection that could not be made, no reply headers within 120 seconds, and a connection that broke before anything of the reply arrived. A sub-agent's reply that broke off half way is sent again too, out of the same budget: a reply, its continuations included, can fail six sends in all before it is given up, and "gave up after N attempts" counts every one of them. Nothing of a failed attempt is used. A TLS certificate that does not verify on a chat request is treated like one during attestation: a hard stop, never retried. A verification failure is never retried, and neither is a reply that has EHBP framing but does not decrypt or authenticate: those stop the turn as described above.

An idle connection to the enclave is closed after 55 seconds rather than kept, because proxies and NAT gateways drop idle connections, some without a word to either end. If one still turns out to be dead when the next request goes out on it, and the enclave cannot have the request (it could not be written out in full, or the connection failed within a second of the send, on a connection that was already open), shh opens a new connection to the same attested enclave and sends the request again at once. A failure later than that may come while the enclave is already working through a long prompt, so it is an ordinary retry; so is a TLS error other than the server closing the connection, and a TLS record that fails its integrity check (a bad record MAC) is a hard stop. The new connection has to present the attested TLS key in its own handshake like any other, and a different key is still a hard stop. This resend is silent, does not count as one of the retries above and does not attest again; there is at most one per connection the session has opened. The enclave is attested again, with a dim line saying why, in three cases only: the attestation is 30 minutes old (`re-attesting glm-5-3 because its attestation is 30 minutes old`), a reply broke off after it had started (`... after the connection dropped mid-reply`), or the new connection itself failed (`... after the connection to it could not be reopened`). The status line shows `Re-attesting enclave` while it runs, nothing is sent until it has passed, and a `✓ glm-5-3 re-attested: 11/11 checks · 5.8s` line follows (see [Re-attestation during a session](attestation.md#re-attestation-during-a-session)).

Credit and key refusals are never retried. A second line says what happened to the conversation, and it is written only after the turn has been saved: the session is saved and `shh-code -r <id>` picks it up (or you just carry on in the REPL once the problem is fixed); nothing was saved yet, because no reply had come back; or, with `--incognito`, nothing is saved at all. The REPL stays open, so you can fix the problem and send the message again, `/resume` another session or exit. The raw detail (the HTTP status, the error body and whether the reply was EHBP-authenticated, which tells you the refusal really came from the attested enclave) is printed only with `--verbose`. With `-p` the run ends with exit code 5.

## REPL commands

REPL commands:

- `/help`, and `/exit` or `/quit` (Ctrl-D also works).
- `/clear` forgets the conversation and the todo lists, empties the line editor's Up-arrow history and starts a new session. That history only ever lives in memory: no history file is read or written, it is emptied again when the REPL exits, and Python's own `~/.python_history` hook is switched off so that even `python -i` cannot save your prompts; `/resume [ID]`, `/sessions`, `/rename <title>` and `/audit` are described under [Sessions](sessions-and-memory.md#sessions).
- `/usage` shows tokens in, out and cached for the main agent and each sub-agent, for the last turn (what the last turn's usage line counted, so a `/compact` before it is included) and the whole session, with each one's context use and, once prices are pinned, an estimated cost; `/todos` (or `/plan`) shows the main agent's todo list and those of the last few sub-agents that kept one; see [Following a long turn](#following-a-long-turn-the-todo-list).
- `/model` lists the allowed models with their platform, context window, whether this run has attested them, and a `*` at the current one. `/model NAME` attests that model's enclave first, printing the same check lines as at startup, and only then moves the conversation over to it (a model this run attested earlier whose session is still live is not attested again: the reply says `verified … (attested 2m 05s ago)` and switches at once); if anything fails you stay where you were. The switch is recorded in the session, and the model is saved as your default in settings.json (the reply says where) unless you add `--session-only` or run incognito.
- `/effort` shows the current reasoning effort and what it is sent as; `/effort low|medium|high|off` changes it, `/effort default` goes back to the model's own, and the choice is saved like `/model`'s (again, not with `--session-only` or incognito).
- `/compact [instructions]` replaces the conversation so far with a summary; see [Compaction](#compaction).
- `/attest` drops every attested session in the run and attests the current model's enclave again on the spot, with a fresh nonce, printing the full report: every check, then a "Not covered" list of what the attestation does not prove, a sentence or two each, ending with a pointer to SECURITY.md for the technical detail. Any other model in use is attested again before its next request. `/attest status` lists each attested model with the age of its attestation, the signed release it runs, the platform (SEV-SNP or TDX) and the GPU count. An attestation is used for at most 30 minutes (see [What is verified](attestation.md#what-is-verified)).
- `/init` asks the model to look around the repository and write an AGENTS.md at the project root (build and test commands, layout, conventions). Its Write goes through the usual permission prompt. If the file already exists, it asks first whether the model should review and improve it instead.
- `/mode [chat|code]` shows the mode or switches to the other one, starting a new conversation; see [Chat mode](#chat-mode).
- `/auto` shows whether auto mode is on and what it covers here; `/auto on` and `/auto off` switch it for the rest of the session, sub-agents included. Turning it on prints one line saying what still asks. While it is on, the status line shows `auto`. See [Auto mode](sandbox.md#auto-mode).
- `/add-dir` lists the directories the file tools may use, and `/add-dir PATH` adds one for the rest of the session, as `--add-dir` would; see [Permissions](sandbox.md#permissions).
- `/agents` lists the sub-agents that were stopped mid-task and kept; `/agents resume N` (or `all`) runs them now and `/agents drop N` (or `all`) forgets them. See [Kept sub-agents](#kept-sub-agents-and-resuming-them).
- `! COMMAND` runs a shell command yourself; see [Running a command yourself](#running-a-command-yourself).
- `/memory`, `/voice`, `/replay` and `/web` are described under [Memory](sessions-and-memory.md#memory), [Voice](voice.md) and [Web access](web.md).

Ctrl-C cancels the reply in progress and discards it. Anything else starting with `/` and containing no space is reported as an unknown command.

### Running a command yourself

In code mode, a line that starts with `!` runs the rest of it as a shell command of your own: `! git status`, `! gh auth login`, `! sudo apt install ripgrep`. It is your action, not the model's, so shh-code asks nothing and puts nothing around it: the command runs in your shell (`$SHELL`, or `/bin/sh`) with `-c`, in the project directory, with your permissions and your environment, and **outside the Bash sandbox**. Each line is a shell of its own, so `! cd somewhere` does not carry over to the next one. Only shh-code's own secrets are taken out of its environment (its API keys and the `SHH_CODE_*` variables, such as the session passphrase); your other variables stay, so a command that needs your credentials works.

At a terminal the command gets a terminal of its own, so logins, password and `sudo` prompts, editors and anything else interactive work as usual: what you type goes to it, and Ctrl-C stops it the way it would in your shell. There is no time limit, since you are watching it. Without a terminal (piped input) it runs with no input and its output on a pipe, and Ctrl-C still stops it. While the line you are typing starts with `!`, the prompt's `›` turns into a yellow `!`.

On screen you see a dim `$ command` line, then the output exactly as the command printed it, then `exit N` when it did not exit with 0 (or `stopped` after Ctrl-C). The command line, how it ended and the output (escape sequences dropped, cut to 30,000 characters like a Bash result) then go into the conversation as one block that the model is told you ran yourself. Running it does not ask the model anything: the block is sent in front of your next message, so you can run a few commands and then say what you want. `/clear` drops a block that has not been sent yet. The block is saved with the session like the rest of your message, and the line goes into the prompt's in-memory Up-arrow history like any other.

Before the block goes anywhere, shh-code scrubs it. Every key it has loaded, the contents of every file in its keys directory (`~/.shh/keys`, or `SHH_HOME/keys`: API keys, the cache secret, the session key) and of the other places it looks for `*_API_KEY` files, in plain text, hex or base64, and the values of environment variables that look secret are replaced with `<redacted secret>`, in the output and in the command line. A command that names shh-code's home directory or an API key file (anything with `api_key` in it) gets its whole output withheld from the model. When anything was held back, a yellow line under the output says what. Your own screen still shows the output as it came: you ran the command and could just as well have run it in another window, and a program that draws on the terminal cannot be filtered without breaking it.

`!` is only there at the interactive code-mode prompt (and with piped input to the REPL). With `-p` a leading `!` is just part of the prompt, chat mode says it is for code mode and runs nothing, `--sealed` refuses it (your own command is not sandboxed, so it could reach the network or write to disk), and the model and its sub-agents cannot use it. A bare `!` prints a short usage line. Multi-line messages never count as a command, as with `/` and `#`.

The model knows about `!` from its system prompt in exactly the cases where you can use it, and is told to suggest it only when a command is not its own to run: something interactive, something the sandbox or its permissions stopped where running it is your decision, something that needs credentials or network access it should not have, or a step only your machine can take, such as letting a domain through a firewall. It should then give the exact line, for example ``type `! gh auth login` ``, and never suggest it to get round a denial, a refusal or a safety check.

### Esc and typing ahead

Esc does the same as Ctrl-C while a turn is running, as in Claude Code: whether the model is thinking or writing, a tool or web call is running, sub-agents are at work, the conversation is being compacted or a reply is being spoken. It goes down exactly the same path (a SIGINT to the main thread), so the stream is cut at the socket, sub-agents and Bash commands are stopped, speech stops, finished sub-agent reports are kept and the session and memory writes that hold Ctrl-C off until they are complete hold Esc off too. The turn ends with `⏹ interrupted (Esc)`; a second Esc while that happens does nothing more. The status line says `esc to interrupt` while it applies. To tell a lone Esc from the escape sequences that arrow keys, function keys, Alt combinations and bracketed paste send, an Esc only counts once nothing else has followed it for 50 ms; sequences are ignored.

For this a small watcher puts the terminal in cbreak mode (no echo, keys read one at a time; Ctrl-C, Ctrl-Z and Ctrl-\ still work as signals) for the length of the turn and reads stdin. It never runs while a prompt has the terminal: before every question it stops reading and puts back the settings the terminal had when the turn started, and it does the same when the turn ends in any way, at exit, and before the process stops on Ctrl-Z (after `fg` it switches cbreak on again). At a permission question (including the memory and web questions) Esc does not stop the turn: it answers no, at once. That question is read key by key for this reason, so it has no line editing beyond Backspace and Ctrl-U; Ctrl-C there still cancels the whole turn, and Ctrl-D still means no. Esc at the `›` prompt interrupts nothing: it closes the command menu if one is open, and an Esc followed by another key within 50 ms is read as Alt plus that key.

Keys typed while a turn runs are not echoed over the reply and not lost. They show on an input row under the status line (see the next section). Backspace, Ctrl-U and Ctrl-W edit the line, Tab becomes a space, other control keys and escape sequences are dropped, and whatever is left unsent when the turn ends is put on the next `›` prompt, ready to edit or send. The prompt_toolkit prompt takes it as its starting text; on the readline fallback this uses readline's pre-input hook, which GNU readline has and most libedit builds have too (untested here). Where the hook is missing, or there is no readline at all, the typed text is dropped and a note says so.

### Typing while the agent works

You don't have to wait for a turn to finish before saying more. While a turn runs, the bottom row of the screen is an input row that looks like the `›` prompt, empty until you type. Press Enter and the line is queued: it moves up into a dim row of its own, and the input row is empty again. Queued messages stack in the order you typed them, between the status line and the input row:

```
• Waiting for response… 12s · ▸ 2/4 Fix the parser · esc to interrupt
  queued › fix the failing test too
  queued › and update the docs ⏎ both files
› also che
```

Each row is cut with `…` to the terminal's width, and a message with line breaks stays on one row with `⏎` where the breaks are. The input row keeps the end of a long draft in view, since that is where you are typing. At most five rows of queue show; with more, the top one says how many older ones are left out (`queued · +3 more`).

Up-arrow on an empty input row takes the last queued entry back to edit (Enter queues it again), Ctrl-U on an empty input row removes the last queued entry (on a draft it clears the draft), and Ctrl-X clears the whole queue. The rows change as soon as you press the key. A paste stays one entry, line breaks included.

What happens next depends on what you queued:

- **Messages** go to the model at the next safe point: once the tool calls it is running have finished and their results are in, before it is asked to go on. It sees them at once, without the turn starting over. Everything queued by then goes as one message, in the order you typed it and numbered when there are several, under the line `[Sent while you were working]`. At that moment the queued rows leave the live area and the messages appear once in the scrollback, the way any message of yours does: as you typed them, with a blank line between them and without the header or numbers the model gets. The model is told to take such a message as an addition or a correction to the task in hand, and to change course when it asks for something different. If the turn ends before another round, the messages go the same way as your next turn.
- **Commands** (`/…`, `! …`, `# …`) never interrupt the turn. They run after it ends, in the order typed, before any messages still queued, so a `!` command's output goes along with them. A queued `/exit` ends the session after the turn and lists anything queued after it as not sent.
- **After Ctrl-C, Esc, a denied tool call, a failed verification or any other stop** nothing queued is sent or run. It all goes back on the `›` prompt, in order, with a note saying so: one entry per line on the prompt_toolkit prompt, joined by spaces on readline.

Typed text never answers a question. While a question is on screen the status line, the queued rows and the input row are all taken away, so it is plain that what you type goes to the question; they come back, with your draft as you left it, once it is answered. Questions (approvals, the web, memory and release questions, the blocked-fetch choice, the session and memory pickers) never read the queue, and keys typed before a question appears are taken off the terminal first: during a turn they stay in your typed line, where an Enter among them is just a space and sends nothing; outside a turn they are thrown away. A question also ignores keys that arrive within 0.2 seconds of it appearing, as nobody can have read it by then; those join your typed line too. So a `y` and Enter pressed just as an approval pops up neither approves it nor reaches the model.

The queue needs the watcher, so it is there whenever Esc interrupts a turn: on the prompt_toolkit prompt and on the readline fallback alike, and under `--sealed`. It is not there with `-p`, with piped input, without a terminal or with `"ui": {"esc_interrupt": false}`, and sub-agents never see it. Without the watcher, keys typed during a turn wait in the terminal as before, and the next question discards them rather than reading them as its answer. Saved sessions keep a delivered message as an ordinary user message, where it went into the conversation.

The rows are drawn together with the status line, in the same write, so they behave the way it does. They follow the terminal's width and height on every frame (on a short terminal the oldest queued rows give way first, the input row last; next to sub-agent rows, the sub-agent block gives up rows before the input row does), and they step aside whenever shh prints something, coming back under it. While a reply streams in raw mode (`--no-markdown`, or no colour) the status line is off, and so are the rows; they return with the next phase, and what you type meanwhile is kept. On the readline fallback the rows look the same, since the status line draws them, not the line editor; the only difference is that after a stop the queue comes back on the prompt joined by spaces. Where there is no status line at all (stderr is not a terminal) nothing is drawn, but Enter still queues. A terminal without UTF-8 shows `>` for `›` and ` | ` for `⏎`.

There is no watcher with `-p`, with piped stdin or without a terminal; nothing changes there. `"ui": {"esc_interrupt": false}` in your own settings.json turns it off, and Esc is then left to the terminal as before.

### The prompt

The `›` prompt runs on [prompt_toolkit](https://github.com/prompt-toolkit/python-prompt-toolkit) whenever stdin and stdout are a terminal and `TERM` is not `dumb`. Typing `/` at the start of the prompt opens a menu of the commands with a one-line description each, narrowed as you type; it opens above the prompt line, so the prompt keeps to the bottom of the terminal with no blank rows held under it; the arrow keys move through it, and Tab or Enter puts the chosen one on the line (Enter on a command you typed out in full just runs it).

Arguments complete the same way: the model ids for `/model` (as listed at startup or by the last `/model`, so no request is made), the effort levels, `chat`/`code`, `on`/`off`, the `/web` routes, the `/memory` sub-commands, `status` for `/attest` and this project's sessions for `/resume`, each with its title, age and turn count, decrypted locally and kept in memory only (see [Sessions](sessions-and-memory.md#sessions)). The Up-arrow history lives in memory only, as before. prompt_toolkit is pure Python and makes no network connections (its only socket code is the optional telnet and SSH servers in `prompt_toolkit.contrib`, which are never imported). Where it cannot run (piped input, `TERM=dumb`) the REPL uses readline as before, with Tab completing the same commands and arguments.

### Multi-line messages

Multi-line messages: end a line with `\` and the prompt carries on with `… ` on the next line (the backslash is dropped). This works wherever the cursor is: Enter with a `\` just before the cursor drops it and breaks the line there, so typing `\` in the middle of a line (or on an earlier line of a multi-line message) and pressing Enter moves the rest of that line to a new one. With `\\` before the cursor only one backslash goes, and Enter with no backslash before the cursor sends as usual.

Alt-Enter also starts a new line. A paste of several lines is one message, newlines and all, and goes when you press Enter; this uses the terminal's bracketed paste mode, which Terminal.app, iTerm2 and the usual Linux terminals support. Ctrl-C drops a message you are still writing; Ctrl-D sends a multi-line message when the cursor is at its end, and Ctrl-D on an empty `›` prompt exits as before. Commands and `#` only count when the message is a single line; anything longer always goes to the model.

On macOS, Alt-Enter needs the Option key set to act as Meta (Terminal: Settings, Profiles, Keyboard, "Use Option as Meta key"; iTerm2: Profiles, Keys, Left Option key "Esc+"); otherwise use the backslash.

On the readline fallback, only a backslash at the end of a line continues, since readline does not say where the cursor was when Enter was pressed; GNU readline (the usual one on Linux) handles pastes there with bracketed paste as well. Many macOS Pythons are built on libedit instead (`python3 -c 'import readline; print(readline.__doc__)'` tells you which). libedit has no bracketed paste, so there a paste is recognised by its lines arriving faster than anyone types; a two-line paste whose last line has no newline can still be split in two. Under libedit the fallback prompt is also shown without colour, because some libedit versions miscount the width of a coloured prompt. Piped input is read line by line as before.

## Scripting with -p

With `-p`, stdout carries the answer and nothing else, so `shh-code -p … > answer.md` gets just the reply. The banner, status line, tool lines, the ✓ line, notes and warnings all go to stderr. The answer is printed once the turn is over and every reply in it has passed verification; text the model wrote between tool calls is not printed. On a terminal the answer is rendered as Markdown like in the REPL, and piped it is raw.

`--output-format json` prints one JSON object on stdout instead, with these fields:

- `result`: the final answer.
- `status`: `done`, `denied`, `cancelled`, `verification_failed`, `backend_error`, `max_iterations`, `malformed`, or for a run that stopped before the turn, `verification_failed`, `usage_error`, `interrupted` or `error`.
- `exit_code` and `model`.
- `duration_ms` and `ttft_ms` (see [Durations](#durations)); `null` when no reply came back.
- `usage`: `input_tokens`, `output_tokens`, `cached_tokens`, `requests`, `provenance`, which says how far the counts can be trusted, as in the [token display](models-and-costs.md#tokens-and-context), and `estimated_cost_usd` with `estimated_cost_complete`. The amount is null when nothing in the run has a price, and complete is false when part of it has none. These tokens and this cost are this run's, so with `-c` or `-r` they leave out the session's earlier runs, and adding them up over a series of runs counts nothing twice. `session_cost_usd` and `session_cost_complete` are the same for the whole session, earlier runs included, the figure the turn line labels `session`. `turn_cost` is the same for this run's turn alone, `{"usd", "complete", "estimated", "sub_agents_usd", "web_usd"}`, where estimated means some of the priced token counts were guessed, or null when the turn recorded nothing; it covers what was recorded since the previous turn ended, as on the turn line.
- `verification`: backend, model, strict, whether the attestation passed, enclave host, code release, platform, GPU count, signing address, how many replies were verified and whether all of them were byte-bound to the request.

When stdin is not a terminal, `-p` reads it and appends it to the prompt, the way Claude Code does: the prompt, a blank line, then the input between `<stdin>` and `</stdin>`. Input is cut at 100,000 characters, with a note `[stdin truncated: showed N of M chars]` added for the model (exact, in characters) and a warning on stderr that gives the same sizes as estimated tokens. Empty input adds nothing. Since stdin is then not a terminal, nothing can be asked: tool calls that need permission are denied unless `--yes` is given, and the run exits 4.

### Exit codes

Exit codes:

| code | meaning |
|---|---|
| 0 | success (in `-p` mode also when the turn could not be saved: the warning says so; and a damaged memory file only turns memory off for the run, with a warning) |
| 1 | a verification failure: attestation, or a reply of the main agent or a sub-agent |
| 2 | usage or configuration error: a bad flag, subcommand, setting or environment variable, an unusable `SHH_HOME` or settings.json (not JSON, a wrong type, a directory, unreadable), a missing API key, an API key rejected at startup (without `-p`), a model the backend does not allow, a saved session that cannot be resumed (damaged, a wrong session key, no such id), a `--session-id` that is already taken, an empty `-p` prompt with nothing piped in, Ctrl-D (end of input) at a passphrase prompt |
| 3 | the request did not complete: backend or network error (no enclave host could be reached, the name did not resolve), unparseable tool calls, or the `--max-turns` limit; also an unexpected internal error, which is a bug in shh-code and is reported in one line (`--verbose` shows the traceback) |
| 4 | `-p` only: a tool call that needs permission was denied, at the prompt or because there was no terminal to ask on and no `--yes` (for Bash, no `--allow-bash`; a web call, a file tool reaching outside the session's directories, a Bash command's network access and an unsandboxed run are denied without a terminal whatever the flags) |
| 5 | `-p` only: Tinfoil refused a request of the turn, because the account is out of credit (HTTP 402), the API key was rejected (401 or 403) or requests were still rate limited (429) after the retries; see [When Tinfoil says no](#when-tinfoil-says-no). This includes a key rejected by the check right after startup attestation, which is exit code 2 without `-p` |
| 130 | Ctrl-C during startup (model list, attestation, passphrase prompt), during the `-p` turn, or in a subcommand such as `shh-code sessions` |
| 141 | the program reading stdout or stderr went away, as in `shh-code -p … \| head -1` or `shh-code sessions list \| head`: 128 + SIGPIPE, like other Unix tools; nothing more is printed |

## Helper tools

Besides the six core tools the agent has a set of narrower ones, so that common jobs do not need a shell command and a permission prompt. None of them touches the network, and every one that takes a path refuses API key files and the cache secret; LS may show such a file's name but never its size or content, and FileInfo refuses it. Git has its own limits, described below.

- **LS** lists a directory as a tree with sizes, to a chosen depth (two levels by default, at most eight). It honours `.gitignore` files, including those of the enclosing repository, skips `.git`, virtualenvs, `node_modules` and build directories, and stops after 400 entries with a note saying how many more there were.
- **FileInfo** gives a file's size, modification time, permissions, line count, whether it is text or binary, and its SHA-256.
- **Diff** shows a unified diff between two files, or between a file and some text the model supplies.
- **MultiEdit** applies several exact-string edits to one file in order, with the same rules and messages as Edit. If any edit fails (text not found, ambiguous without `replace_all`, or no change) nothing is written. Otherwise the new content goes to a temporary file in the same directory, is flushed to disk, and then replaces the original in one step, keeping its permissions and its line endings (CRLF and lone CR stay as they were). Edits to the same file from parallel sub-agents take turns, so none is lost. Because the file is replaced, MultiEdit keeps the file's group (refusing if it cannot) and refuses a file owned by another user (Edit, which writes in place, handles that). A file with other hard links is refused by both. It reads at most the same 20 MB as Edit. When the path is a symlink, the permission prompt names the file that will actually change. It is the only helper that asks first.
- **Data** parses JSON, TOML or CSV from a file or from text and picks out a part of it with a small jq-like path: `.a.b`, `.items[0]`, `.items[1:3]`, `.items[*].name` or `["key with spaces"]`. YAML is not supported: the standard library has no YAML parser, and a third-party one would bring its own risks (anchors and aliases can blow up in size). Files that look binary or contain NUL bytes are refused.
- **Git** runs one of eight read-only subcommands (status, log, diff, show, blame, branch, rev-parse, ls-files), described below.
- **Calc** is an exact calculator. It parses the expression into a syntax tree and evaluates only numbers, arithmetic, comparisons and a fixed list of math functions; it never calls `eval`. Integers and fractions stay exact (`2**64/3` comes back as a fraction with its decimal value, `0.1 + 0.2` as `0.3`), and functions such as `sqrt` or `sin` fall back to floating point, marked with `≈`. It reads hex, octal and binary literals, prints integers in any base from 2 to 36, and converts units of length, mass, time, data size (both KB and KiB) and temperature. Attribute access, names other than `pi`, `e` and `tau`, strings, lambdas and calls to anything off the list are rejected. So is any result above 100,000 bits; the size of a power is estimated before it is computed, so `9**9**9` fails at once. `factorial` and `perm` stop at 5,000, `comb` at 20,000, and an expression may have at most 1,000 characters, 300 syntax nodes and 60 levels of nesting, and may run for at most a second.
- **DateTime** gives the current time in any IANA time zone, converts between zones, adds or subtracts durations, and works out the time between two dates.
- **Encode** encodes and decodes base64, base64url, hex and URL escapes, and hashes text with SHA-256, SHA-1 or MD5. It works on the text it is given, never on files.
- **RegexTest** runs a Python regular expression over some text and lists the matches with their spans and groups. The matching happens in a separate Python process started in isolated mode with an almost empty environment (no API keys), which is killed after two seconds, so a pattern with catastrophic backtracking such as `(a+)+$` costs two seconds rather than hanging the agent. The worker's address space is limited to 1 GB where the platform allows it, each match and group is shown with at most 200 characters plus its full length, at most 20 groups per match are listed, and the parent reads at most 2 MB of the worker's output. The pattern may be up to 2,000 characters and the text up to 200,000.
- **TodoWrite** keeps the todo list for a task of several steps. The model sends the whole list each time, each item pending, in progress, completed or dropped, with at most one in progress, plus an optional `now` note; it gets a one-line acknowledgement back. The step in hand shows in the status line (for a sub-agent, on its row), a checklist is printed when the list changes, and `/todos` prints the lists (see [Following a long turn](#following-a-long-turn-the-todo-list)). Each agent has its own list behind the same tool definition, so sub-agents do not overwrite the main agent's plan and the cached prompt prefix stays the same.
- **AskUser** puts a question to you, with up to four choices, and returns your answer; the main agent only, and nothing is asked without a terminal (see [Updates and questions from the model](#updates-and-questions-from-the-model)).

Every tool also takes an optional `update`, a few words for you that are shown above the call and never reach the tool (same section).

The system prompt tells the model to prefer these tools to Bash.

### The Git tool

The Git tool is meant to be safe to run without asking, and is hardened accordingly. It is never run through a shell, and git itself is found on the absolute entries of `PATH` and called by its full path. Each subcommand has an allowlist of options, so anything not on it is refused, among them `--output`, `--ext-diff`, `--textconv`, `--no-index`, `-c`, `-C`, `--exec`, `--git-dir` and `--work-tree`, every option that would make `git branch` create, rename, delete or reconfigure a branch, and format strings that would make git run gpg. Pickaxe searches (`-S`, `-G`, `--pickaxe-*`) are refused outright: they report which files or commits contain a string without printing it, which turns any diff into a way of testing the content of files the tools never read, and the output filter cannot see that happening. Use Grep on the working copy, or `log -p`, instead. A bare `git branch name` is turned into `git branch --list name`, so it can only list. Arguments that name an API key file or the cache secret are refused, including `HEAD:OLD_API_KEY`.

Before each command the tool checks a few things with git itself, and refuses to run if any fails. The working directory must be inside a work tree, and every path argument, including everything after `--`, pathspec magic such as `:(top)` and the path in `rev:path`, must stay inside that work tree after `..` and symlinks are resolved. Otherwise git would quietly switch `diff` to `--no-index` mode and compare any two files on the machine.

Some repositories are refused outright: those whose config (with includes) sets a clean, smudge or process filter or a diff command or textconv, since `.git/info/attributes` could switch them on for any file; partial clones (`remote.*.promisor` or `extensions.partialClone`), which could fetch over the network; and repositories with submodules (a `.gitmodules` file or a gitlink in the index), because status and diff start a git inside each submodule that reads the submodule's own config and attributes. The error says which case applies; Bash remains available for a repository you trust.

Arguments may not contain newlines or other control characters. `show` and `diff` only accept commits and trees as revisions, and `show` takes no ref globs (`--all`, `--tags`, `--branches`, `--remotes`, `--glob`), so a blob hash or a tag pointing at a blob is refused; files are named as `rev:path`, which goes through the key-file check. `ls-files --format` may not use `%n`, `%x`, `%(objectname)` or `%(objectsize)`; `ls-files -s` shows object names, with the hashes on key-file lines hidden. `diff --check` is not offered, since it prints the offending lines of any file.

Git runs with an environment reduced to the essentials and with system and global config switched off, no terminal prompts, no pager, no optional locks and no lazy fetching. On the command line it gets `core.fsmonitor=false`, an empty hooks path, no external diff, `protocol.allow=never` and the same for each of ext, file, ssh, git, http and https, `log.showSignature=false`, short submodule diffs with submodules ignored, and `/dev/null` as the program for every signature format (OpenPGP, SSH, X.509), so a `pretty.<alias>` with `%G?` or `branch --sort=signature` cannot start a program. Status, diff, log and show get `--ignore-submodules=all`, diff, log and show get `--no-ext-diff` and `--no-textconv`, and blame gets `--no-textconv`.

Attributes are read from the empty tree instead of the working copy, which means a repository's `.gitattributes` is ignored altogether: in repositories that rely on Git LFS or on `eol`/`text` attributes, status and diff may show changes that are not really there. Output is read up to 2 MB, after which git is stopped.

In the output, diff bodies of key files are dropped and object hashes on lines that name one are hidden; `--abbrev` and `--short` below 7 are refused.

What remains: the config check and the command are two separate git runs, so a concurrent writer (an approved Bash command, say) could add a filter in between; a key file that was committed under another name can still be shown as `rev:thatname`; and `diff --stat` and `log --stat` still show how many lines of a committed key file changed. The redaction of loaded keys still applies to anything printed.

## Sub-agents

The main agent has one more tool, `Agent`, which hands a task to a sub-agent. A sub-agent starts with an empty conversation: it sees only the prompt the main agent wrote for it, works through it with its own tools, and its final reply comes back as the tool result (cut at 32,000 characters, with a note saying so; the main agent can read the rest with the read-only `AgentResult` tool, which takes the sub-agent's label and an offset). The idea is the same as in Claude Code. A broad search across a codebase can run without filling the main conversation with file contents, and independent pieces of work can run side by side: when one reply contains several `Agent` calls, they run at the same time, up to four at once (the number of connections the pinned client allows), with the rest waiting their turn.

There are two kinds. An `explore` sub-agent is read-only: it has Read, Glob and Grep, the read-only helpers LS, FileInfo, Diff, Data and Git, and the pure ones Calc, DateTime, Encode and RegexTest, but not MultiEdit or TodoWrite. A `general` one has every tool except `Agent`, so sub-agents cannot start sub-agents of their own; the agent loop refuses such a call with an error result even if the model tries it without having the tool. Sub-agents have no turn limit unless you set `--subagent-max-turns`; one that reaches it stops and reports that it hit the limit, along with its last message.

The main agent can tune each sub-agent through optional `Agent` parameters: `model` (any allowed model; the default is the main agent's), `effort` (as below), `temperature` (0 to 2), `top_p` (above 0, at most 1) and `max_tokens`, which `--max-tokens` caps when you gave it. Out-of-range values are refused as a tool error before anything is sent, among them a `max_tokens` (given, or inherited from the main agent) above the chosen model's limit.

A sub-agent on the main agent's model sends its requests through the session the main agent already attested, over the same TLS pin on Tinfoil, so there is no extra attestation. One on another model first gets that model's enclave attested (full chain, fresh nonce); the attested session is then kept for the rest of the run, for later sub-agents and for `/model`. That first attestation is shown as one line, such as `✓ attested deepseek-v4-1-flash (TDX, 4 GPUs, release …, host …) for explore#2` (every check with `--verbose`), and the turn's audit record lists it with its enclave host and release. When replies in a turn came from more than one model, the turn's ✓ line names them. Either way every one of their replies goes through exactly the same checks as the main agent's.

If any sub-agent's reply fails verification, the other sub-agents are stopped and the whole turn ends the way it does when the main agent's own reply fails: nothing from that reply is acted on, the session is dropped, and the next request attests again with a fresh nonce. Reports that other sub-agents had already finished are kept in the conversation. With `--reattest-every-request` the sub-agents take turns instead of running in parallel, since each request then replaces the session.

An attested session is used for 30 minutes. When a request finds it older than that, the enclave is attested again first and the new session takes every request from then on; replies other sub-agents are still receiving on the old session run to their end, and its connections close after the last one.

### When a sub-agent goes wrong

Apart from a verification failure, an out-of-credit or rejected-key refusal and a denied tool call, nothing that happens to one sub-agent stops the others or ends the main agent's turn. Each sub-agent ends in one of three ways, and the main agent sees which:

- **finished**: its report comes back as usual;
- **cut**: its report hit `max_tokens`, was asked twice to continue where it stopped, and still did not fit; the parts are joined and end with `[cut: the reply hit max_tokens]`;
- **failed**, with the reason: the network or Tinfoil's front end still failing after the [retries](#retries) (a reply that broke off half way is sent again the same way), still rate limited, the whole `max_tokens` spent on reasoning before any answer, or a reply cut inside a tool call (which is not run). A failed sub-agent's result also carries what it had done: its last text (the first 2,000 characters), the files it read and the tools it used, so the main agent can hand the rest to a new sub-agent.

After a 429, no new sub-agent starts until fewer than 2 are running; those already running carry on. The main agent's own final answer gets the same two continuations when it hits `max_tokens`; when its reply spends the whole cap on reasoning, or is cut inside a tool call, the turn stops with that reason. The `max_tokens` of an `Agent` call counts reasoning too, so the main agent is told to leave it unset unless it needs a cap. It is also told to give parallel sub-agents separate files or sections and to ask for short findings with `file:line` references, and sub-agents are told to Grep before reading and to read large files in ranges.

Sub-agent text is not printed. A sub-agent's start line names the model it runs on, whether the main agent chose it or it inherited the main agent's own, as in `● Agent [explore#1 · deepseek-v4-1-flash] Find the config loader` (the effort follows when the main agent set one).

While sub-agents run, the status line becomes a small block with one row per sub-agent, each with its model and its own timer, for example `⠋ [explore#1 · deepseek-v4-1-flash] Running Grep 3s` above `🔒 9f▒c4░e1▓0b [general#2 · glm-5-3] thinking 4s · sealed to SEV-SNP enclave (glm-5-3, 4 GPUs)`. On a narrow terminal the model is shortened, then left out, before anything else on the row is cut. A row gets the lock and the ciphertext strip only when that sub-agent's own session is strict and passed every check; a sub-agent on another model is judged by that model's enclave, never by the parent's, and anything short of strict (an enclave still being attested, say) shows the plain spinner. The block follows the same rules as the single line (ASCII without UTF-8, no colour with `NO_COLOR`, nothing moves with `--no-animations`, every row cut to the terminal width); it is redrawn in place, one write per frame, and taken off whole before anything else is printed.

When a sub-agent finishes, a line such as `[explore#1 · deepseek-v4-1-flash] finished in 4.2s · 3 replies, each verified ✓ (strict) · in 18.2K / out 950` is followed by the first lines of its report.

Write, Edit, MultiEdit and Bash calls from a `general` sub-agent go through the same permission prompts, labelled with the sub-agent (`call: [general#2] Write(a.py)` above the question `Allow [general#2] Write?`, and `Allow [general#2]?` for a path outside the session's directories), one at a time even when several sub-agents want to ask at once; an "always" answer applies to the main agent and every sub-agent for the rest of the session. The key-file protections apply to sub-agents unchanged.

Ctrl-C while sub-agents run, including at one of their permission prompts, cancels the whole batch and discards every result. A reply that is still arriving is cut off at the socket and a running Bash command is killed along with its process group. A sub-agent busy with something else stops at its next step; the main agent waits up to five seconds for that and then moves on without it. The same happens to the other sub-agents when one of them gets a reply that fails verification. A reply cut off this way counts as cancelled rather than as a verification failure, so the session is kept.


### Kept sub-agents and resuming them

A sub-agent that is stopped mid-task by something other than you is kept, so its work so far is not lost. That happens when one of its replies fails verification, or when its own request fails for good: the network or Tinfoil's front end still failing after the retries, or a check service the attestation needs not answering. After a verification failure the other sub-agents of the batch that were still running are kept as well, since they were stopped only because of it. What is kept is the sub-agent's conversation up to its last verified reply (the reply that failed is never part of it), its todo list, the tools it used and the files it read and changed, its type, label, model and settings, the prompt it was given and the main agent's `Agent` call it answers. A conversation that ends in the middle of a step, such as tool calls of which only some got a result, is cut back to the last complete step, and the sub-agent is told which calls it should check again. A sub-agent that had no verified reply of its own yet is not kept: starting it again would do exactly the same. Sub-agents waiting in the queue had not started and are not kept either.

The main agent's `Agent` call gets a result saying the sub-agent was stopped and kept, so the main agent does not start the same task again on its own. On your next message, the enclave is attested again from scratch first; nothing is asked and nothing is sent before that has passed. Then, before the main agent's turn starts, you are asked:

```
2 sub-agents were stopped mid-task:
  general#3 (refactor the parser, ran 1h 52m, ~180K tokens to resend, about $0.32)
  explore#4 (find the callers, ran 4m 10s, ~22K tokens to resend, about $0.04)
Resuming sends each conversation again in full; the enclave's cache is cold, so every token of it is billed at the uncached rate.
Resume them? [y]es / [n]o:
```

The size is an estimate of the conversation each one sends on its first request, and the cost is that at the model's uncached input price (left out when prices are not pinned). The question works like shh's other questions: keys you typed before it appeared do not answer it.

- **y** runs them again as one batch, from their kept conversations, each on its own model; one on a model other than the main agent's has that model's enclave attested first. A kept sub-agent carries on from its last verified step and does not redo earlier ones. Their reports are added after your message in a note that shh-code writes, labelled as such and as not being your words, naming each sub-agent and its `Agent` call. Then the main agent's turn runs as usual. A sub-agent stopped again in the same way is kept again.
- **n** drops them, and the same kind of note gives the main agent what each had done (its last text, the files it read, the tools it used), so it can decide what to do with the rest.
- **Enter** or **Esc** leaves them kept and asks again at your next message; `/agents` handles them any time.

`/agents resume` runs kept sub-agents straight away, without the question but after the same fresh attestation, and holds their reports for your next message. With `-p` nothing is asked and nothing is resumed: they are kept, and a line on stderr says so, so a later interactive `-c` can offer them. Kept sub-agents are saved with the session (see [What a session holds](sessions-and-memory.md#what-a-session-holds)), so `-c` and `/resume` offer them after a restart; with `--incognito` and `--sealed` they are kept in memory only, for the rest of the run.

At most 8 are kept, and when a ninth comes the oldest is dropped with a warning. Eight is two full batches of four parallel sub-agents; each kept one can mean a resend of a large conversation, and the whole of each is in the session file, so more would make both the question and the file heavy for little gain.

Ctrl-C, Esc or an `s` at a permission question stop sub-agents because you asked them to, and those are not kept.

## Tool calling

Tinfoil supports native tool calling, so the tool definitions go to the model through the API's `tools` parameter and results come back as `tool` messages. The agent can also emulate tools for a backend without native tool calling (no current backend needs this): the system prompt asks the model to write `<tool_call>{"name": ..., "arguments": {...}}</tool_call>` blocks, the agent parses them, runs them, and feeds `<tool_result>` blocks back. GLM models sometimes slip into their native `<tool_call>Name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>` template, and the parser accepts that too. Malformed calls are bounced back to the model up to twice; the markup is hidden from the streamed display.

### Ordered steps (off by default)

`"steps": true` in your own or the project's settings.json (the project file wins) gives the model one more tool, `Steps`. Its argument is a list of tool calls, and they run one at a time, in order, stopping at the first that fails: a call that returns an error, a denied call, or a Bash command that exits with a non-zero code or times out. Each step after the failed one comes back as `not run: step 2 failed (Bash exited with code 1)`, and the model gets every step's result in one reply. It is meant for chains where a later call only needs an earlier one to have worked, such as editing a file and then running its tests, so they no longer cost a turn each. Calls that do not depend on each other still go in one ordinary batch, and a call whose arguments depend on an earlier result still waits for it.

Being a step changes nothing about how a call is checked: each step gets its own scope check, its own permission question (or `--yes`/auto-mode decision) and the same sandbox as on its own, and a denial ends the turn as usual. `Agent` and `Steps` cannot be steps, and a list that contains one is refused before any step runs: sub-agents run side by side and ask in between each other, and their reports neither pass nor fail, so they do not fit a chain that stops at the first failure. A list with a Bash step that leaves out its `network` decision is refused the same way, before any step runs. Sub-agents get the tool when the main agent does; chat mode never does. On screen the steps form a box of their own, `╭─ steps · 3`, with each call numbered (`▸ 2/3 Bash(...)`).

It is off by default because a small measurement on glm-5-3 did not show a saving: across five multi-step tasks the model used it in two, saved a request in one, and the larger tool list made the whole set about 6% more tokens and 17% more cost, with the same tasks completed either way.

### Searching the earlier conversation (off by default)

`"history_search": true` in your own or the project's settings.json (the project file wins; chat mode reads your own file only) gives the model a `SearchHistory` tool. A compaction replaces older messages with a summary, and the summary can drop an exact detail: an error message, what a file held before it changed, the words you used for a decision. The agent keeps the messages each compaction replaced in memory, and a resumed session also reads the ones its session file holds from before the resumed history (the same load that resume does), so the tool can look through everything this conversation has seen. Its arguments are `query` (a case-insensitive phrase, or all the words in one message; `"quoted"` for an exact phrase), `regex` (a Python regular expression instead, up to 200 characters, refused when it nests repetition or uses a backreference), `role`, `tool` and `path` filters, and `limit` (default 5, at most 10). It returns short excerpts with their message number, turn, who wrote them (you, the model, the summary, or the tool and its argument) and whether they are still in view; everything together is capped at about 4K tokens.

It reads nothing but the conversation: no files, no network, nothing written, so it needs no permission. Excerpts go through the same steps as the text did the first time: loaded keys are redacted, shh-code's own tags and tool-call framing are defused, and an excerpt of web content goes back inside a `web_result` block marked untrusted. A sub-agent searches only its own conversation (its first message is the task it was given), never the main agent's, and the main agent sees a sub-agent's report, not its transcript. In chat mode it is offered too, since it only reads the same conversation. Under `--incognito` and `--sealed`, which keep no session file, it covers what the process holds in memory; with `-p` it covers the run. `/clear` starts a new conversation, so the old one is no longer searched. With the tool, the system prompt gets one line saying to look an exact detail up after a compaction instead of guessing or redoing the work, and the summary's file ledger ends with a note that the replaced messages can be searched.

It is off by default because a measurement on glm-5-3 did not show a gain: on two replayed histories of about 31K tokens, each needing one exact early detail, the new compaction summary had kept that detail, both arms finished both tasks correctly, and the tool cost 37% more tokens. The figures are in `scripts/compaction_eval_results.md`.

## Chat mode

`shh-code chat` starts a general assistant instead of a coding agent. It goes through the same attestation, strict per-response verification, status line, usage display, Markdown rendering, `/compact` and auto-compaction, `/model` and `/effort` as code mode; what changes is what the model is told and what it can touch.

```
shh-code chat                                   # interactive
shh-code chat -p "what is 17% of 2340?"         # one-shot; piped stdin and --output-format json work as usual
shh-code chat -c                                # continue the most recent chat
shh-code chat -r                                # pick a chat to resume
shh-code sessions list --chat                   # list the saved chats (show and delete take --chat too)
```

- **System prompt.** A separate one, written for a general assistant, with nothing about coding, the operating system or the working directory in it. It is the same bytes on every machine and in every directory, so the prefix cache keeps working.
- **Tools.** Calc, DateTime, Encode and RegexTest, plus MemoryRead and the memory write tools when memory is on, and WebSearch and WebFetch unless web access is off (see [Web access](web.md)). There is no Read, Write, Edit, Bash, Glob, Grep, LS, Git or other file tool, no TodoWrite and no Agent tool, so no sub-agents either. If the model calls one of those anyway, the call is answered with "unknown tool" and nothing runs. The banner prints the tool list.
- **Context.** No AGENTS.md, SHH.md or SHH.local.md is read, neither the project's nor your own, and the first message carries the date and the index of your user memories only. Project memories are not listed, cannot be read and cannot be changed from chat mode.
- **Memory.** Every write the model proposes still asks you first, and it always goes to user scope: the chat version of MemoryWrite has no scope parameter, and a scope the model sends anyway is ignored. A `#` note in the REPL is saved as a user memory without asking which scope.
- **Sessions.** Chats are saved, encrypted and locked exactly like project sessions, with the same per-turn audit records, but in a bucket of their own (`sessions/chat/` rather than a directory hash) that does not depend on where you start the program. `-c`, `-r`, `/sessions` and `/resume` in chat mode only ever see chats, and in code mode they never see them. `--incognito` works the same way and writes nothing.
- **Settings.** Chat mode is not tied to a directory, so it reads only your own settings.json and ignores a project's. There a `chat_model` key comes before `model`, so you can keep a different default for chatting: `--model`, then `SHH_CODE_MODEL`, then `chat_model`, then `model`, then the backend's default. `/model` in chat mode saves `chat_model`. `"memory": false` in your own file turns memory off here as well.

In the REPL, `/mode chat` and `/mode code` switch between the two, and `/mode` on its own says which one you are in. A switch starts a fresh conversation, and a new session, in the other mode rather than carrying the old conversation across. That is the simpler of the two options and the safer one: the modes have different system prompts, tools and context, and carrying a code conversation into chat would bring file contents and project paths into a mode that is meant to have none. The session you leave stays saved and can be resumed from its own mode. The model, effort and attested enclave stay as they were. `/init` is refused in chat mode.

## Project instructions (AGENTS.md, SHH.md, SHH.local.md)

In code mode shh-code looks for instruction files much as Claude Code looks for CLAUDE.md, and gives their text to the model. Three names are read, `AGENTS.md`, `SHH.md` and `SHH.local.md`, whichever of them exist; none is required. Wherever they are found, the order is:

- `AGENTS.md`, the name other coding agents share and the one `/init` writes;
- `SHH.md`, for instructions meant for shh-code only;
- `SHH.local.md`, for your own notes on a project, which you would not commit.

In a project directory each name may also sit in a `.shh/` subdirectory, which is read right after the plain one, so a directory can hold up to six files: `AGENTS.md`, `.shh/AGENTS.md`, `SHH.md`, `.shh/SHH.md`, `SHH.local.md`, `.shh/SHH.local.md`. The project root is the enclosing git work tree, or the current directory outside one.

| Location | When it is loaded | Order |
|---|---|---|
| `~/.shh/AGENTS.md`, `SHH.md`, `SHH.local.md` (or under `$SHH_HOME`) | always, at startup | first |
| project root: `SHH.md` and/or `.shh/SHH.md` (likewise AGENTS.md and SHH.local.md) | at startup | after the user level; `.shh/` copy after the plain one |
| each directory from the project root down to the current directory | at startup | outer first, so the closest wins |
| a subdirectory below the current directory | the first time a file tool reads, edits, writes, lists or searches something in it or below it; once per conversation | outer first, appended to that tool result |
| `@path` imports in any of these | together with the file that imports them | in place of the `@` line |

Later files override earlier ones where they disagree, so a directory's `SHH.local.md` beats its `SHH.md`, and anything in the current directory beats the project root and your user files. Each file is introduced by a line naming its path and saying exactly that, so the model knows the order too. The banner's `rules` row names every file read at startup, imported ones included. If a project's `SHH.local.md` is not ignored by git, shh-code mentions it once and suggests adding it to `.gitignore` (it asks git with `git check-ignore`, using a system git found by absolute path, and says nothing when git is missing or unsure); a lazily loaded one gets the same hint.

**Below the current directory.** Instructions in subdirectories are not read at startup. When a file tool (Read, Write, Edit, MultiEdit, LS, Glob, Grep, FileInfo, Diff, Data or Git) touches a path in such a directory and the call succeeds, shh-code appends the files of every directory between the current one and that path to the tool result, in an `<instructions_loaded>` block that says shh-code added it, and prints one line such as `loaded instructions: src/api/SHH.md`. The system prompt tells the model to follow such a block like the instructions in the first message; a block that turns up inside a file or command output is defused before the model sees it. Bash never triggers a load, because shh-code does not parse paths out of shell commands.

Each file is loaded once per conversation: a sub-agent loads what it reaches into its own context, and the main agent loads it again for itself when it gets there. Only files inside the session's directories are loaded, the sensitive-path table and key-file guard apply as at startup, and lazy loads share a 32,000-character budget per conversation. When the call that brings a file in is a Read that already shows the whole file, unchanged since the session started, the block keeps the file's header but points to the Read output instead of repeating the text; the file still counts against the budget at its full length, and a file bigger than what is left of the budget comes in full, cut to the budget, instead.

Only files that existed when the session started are trusted. At startup shh-code takes a snapshot of every candidate file below the current directory (path, real path, inode, size, mtime and ctime), skipping `.git`, `node_modules`, `.venv`, `venv` and a few cache directories and stopping after 100,000 directory entries or two seconds, whichever comes first (a warning says so when it stops early). A lazy load needs the file to be in the snapshot and unchanged, checked again on the open file, so a file the model writes or changes during the session, or one the walk did not reach, is skipped with a note such as `not loaded: src/api/SHH.md (changed during this session)`, or `(created during this session)` for a file that was not there at startup. An import of a lazily loaded file is skipped the same way when its file was created or changed after the session started. The snapshot is taken once per run, so `/mode code` after `/mode chat` does not trust files written in between.

Lazy loads are part of the conversation: the session file keeps them with the tool results, `/resume` and `-c` bring them back as they were (a file already in the conversation is not loaded a second time), and each turn's audit record lists which agent loaded which files. When compaction summarises a lazy load away, the file is loaded again the next time a tool reaches its directory.

A line that holds nothing but `@` and a path pulls in another file, in place: the line is replaced by that file's text, marked where it starts and ends. The path is relative to the file that holds the line, or starts with `~/` or `/`. To keep a mention such as `@alice` from counting, the path has to look like one (a slash or a dot in it), and nothing inside a fenced code block or in the middle of a sentence is an import, so e-mail addresses are safe. Imports nest up to three deep, and a file is never included twice, which also stops a cycle. A short example:

```markdown
# Notes for shh-code

Run `make test` before you call a change done, and keep commits small.
Prefer the standard library; ask before adding a dependency.

@docs/style.md
@~/notes/review-checklist.md
```

Imports follow the same rules as the file tools. A project file can import from the project, the git work tree it sits in and the directories added with `--add-dir` or `sandbox.additional_dirs`; your user-level files can also import from your config directory. Anything outside that, any always-refused sensitive path and any key file (an API key, the cache secret, the session key, the sessions directory) is not imported, even through a symlink, and neither is a top-level file that is one of those. A refused, missing or unreadable import leaves a one-line note in the text and a warning on the screen, and the rest still loads. In the example above, the `~/notes` import only works if you start shh-code with `--add-dir ~/notes`.

The startup text, imports included, is cut at 32,000 characters (about 8,000 tokens), with a note for the model at the cut and a warning that gives the sizes in estimated tokens; once that much has been read, further imports are skipped. Loaded API keys are redacted from the text. Apart from compaction (below), the startup files are read once per run: `/mode code` reuses what was read at startup (or, in a run that started in chat mode, at the first switch to code mode) rather than reading them again, since it starts a fresh conversation and nothing the model wrote in the meantime should slip in that way.

Edits to them, yours or the model's, including the one `/init` makes, take effect at the next compaction (`/compact` or an automatic one) or in the next run, whichever comes first. Because the model's edits do too, each Write, Edit or MultiEdit of one of these files (or of a file one imports) is asked every time with a warning line, whatever `--yes`, `--auto` or an earlier `[a]lways` said (see [Permissions](sandbox.md#permissions)). Sub-agents get the instructions the main agent holds when they start: the startup ones, or the ones the last compaction read. The web reader, which reads fetched pages without tools, gets none: it sees only its own fixed prompt and the page. Chat mode reads none of these files.

## Compaction

A long conversation eventually fills the model's context window. `/compact` asks the current model, inside its enclave, to summarise the conversation so far; the summary then stands in for the older messages, and the last two turns are kept as they were (or less of the current turn if it is very long), so a tool call is never separated from its result. Text after `/compact` tells the model what to keep, for example `/compact keep the API design notes`. The same happens on its own before a request once the context is more than 80 % full, unless the messages it would keep (with the system prompt) are already above that line, in which case it says so and leaves the conversation alone. After an automatic summary fails or is skipped, it is not tried again until the context has grown by another tenth of the window.

The summary is an ordinary request, verified like every other reply: if it fails verification, the backend fails or you press Ctrl-C, the conversation is left exactly as it was. A `/compact` that succeeds shows its own ✓ verification line for the summary (an automatic one is counted in its turn's line) and then `Compacted N messages (4.8K → 1.3K tokens)`; both figures, like the `context` figure after it, include the tool definitions sent with every request. Both kinds of compaction are written to the session, so a resumed session continues from the summary, and `sessions show` marks where it happened.

**What the summary keeps.** The model is asked to begin its summary with a fixed `## Working state` section: the goal in your words, the files and line ranges or functions in play, the last command with its exit code and the lines of output that matter copied exactly, what is done, what is not, and the next step. The free-form summary follows under `## Summary`. After it, shh adds a file ledger that it builds itself from the tool calls being replaced, so it does not depend on the model's memory: every file read, created, overwritten, edited or deleted, with the operations in order, the line range of the last single Edit, and `changed since last read` on a file whose content changed after the model last read it. Bash counts when the command plainly says what it touches (`>` and `>>`, `rm`, `mv`, `cp`, `touch`, `tee`, `sed -i`, `git rm`, `git mv`; a command with a `cd`, a variable or a wildcard in a path is left out rather than guessed), and so do the files a sub-agent changed, which its result lists. The ledger shows the 100 most recent files and counts the rest, and ends with one line telling the model to read a file again before editing it. The next compaction carries it forward and merges the newer calls on top, and a resumed session keeps it, since it lives in the saved summary message. The model's own text cannot open or close a ledger block, and paths have shh's tags defused like any tool output.

**Instructions are read again.** Every compaction, manual or automatic, in code mode, with `-p` and under `--sealed` alike, reads the instruction files again from disk, exactly as startup does: the same files in the same order, the same 32,000-character cap, imports under the same rules, and the same warnings for a file that is too big, unreadable or refused, or an import that cannot be used. The fresh text goes verbatim at the very start of the compacted conversation, in the summary message's context block ahead of the summary, and only there: the summary request leaves the old copy out and tells the model not to restate the instructions, so they are never paraphrased or doubled. A file that became unreadable is warned about and dropped, as it would be at startup; the old copy is never kept in its place. When something changed, one dim line says what, for example `instructions reloaded: AGENTS.md changed, SHH.local.md added`; when nothing did, it says nothing (`--verbose` shows `instructions reloaded (unchanged)`). Sub-agents started after the compaction get the new text, and a sub-agent's own compaction reads the files again for itself. The saved compaction holds the text it used, so `-c` and `/resume` continue with exactly that. The memory index in the same block is rebuilt as it is now, as before; the date is today's; the system prompt holds neither and does not change. None of this costs anything extra: the system prompt stays byte-identical for the prompt cache, and the cache starts again at the summary message after any compaction. Chat mode reads no instruction files, so its compaction has none to reload. Lazily loaded files below the current directory are not part of this: they keep the startup-snapshot rule above and come back the next time a tool reaches their directory.

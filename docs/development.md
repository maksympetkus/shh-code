# Development

How the code is laid out and how it is tested. To set up a checkout, see [From a checkout, for development](install.md#from-a-checkout-for-development); the release steps are in [RELEASING.md](../RELEASING.md).

## Architecture

```
src/shh_code/
  cli.py            argument parsing, banner, REPL and its commands, -p output, exit codes, BACKENDS registry
  agent.py          the loop: stream reply -> verify -> parse tool calls -> run -> repeat
  compaction.py     /compact and auto-compaction: the summary request and where to cut
  attest_cli.py     /attest (attest the current model again now) and /attest status
  commands.py       the REPL commands with one-line descriptions (COMMANDS)
  settings.py       settings.json (user and project), precedence, atomic writes
  instructions.py   AGENTS.md / SHH.md / SHH.local.md discovery, lazy loads below the cwd, @imports, caps
  subagent.py       the Agent tool: sub-agent threads, the shared status line, prompts on the main thread
  tools.py          Read, Write, Edit, Bash, Glob, Grep, and the Agent tool's definition
  safetools.py      LS, FileInfo, Diff, MultiEdit, Data, Git, Calc, DateTime, Encode, RegexTest, TodoWrite
  permissions.py    y/n/always prompts: gated tools, paths outside the session, web and network questions
  toolcalls.py      parsing of emulated <tool_call> blocks, display filter
  prompt.py         system prompts (code and chat mode) and tool specs
  usage.py          token and context accounting per agent, turn and session; /usage table; cost estimate
  pricing.py        Tinfoil list prices pinned with source and date, cost arithmetic, `prices --check`
  timing.py         reply, turn and tool durations (total, first token, tok/s)
  status.py         the one-line status display on stderr and its redraw thread
  ui.py             terminal output, escaping of untrusted text, colours
  markdown.py       block-by-block Markdown rendering with rich
  ptkinput.py       the prompt_toolkit prompt (command menu, completion, pastes)
  lineinput.py      the readline fallback prompt and multi-line input
  escwatch.py       Esc to interrupt a turn, and keys typed while it runs
  activity.py       the secure-activity animation: what may be called sealed, and the frames
  logo.py           the startup logo and its hex-rain animation during the startup attestation
  keyfile.py        API key lookup, key-file detection, the secret environment variables
  scope.py          the session's directories, the always-refused paths, checked opens for the file tools
  sandbox.py        the Bash sandbox: bubblewrap and Seatbelt plans, read-only .git, start-up and instruction files
  sandbox_check.py  `python -m shh_code.sandbox_check`: runs real commands through the sandbox on this machine
  paths.py          ~/.shh, SHH_HOME and the voice cache directory
  sessions.py       encrypted, append-only session files
  recorder.py       what each turn saves (messages, sub-agent reports, usage, audit record)
  session_cli.py    session picker, `shh-code sessions ...`, load-error handling
  memory.py         encrypted memory store, secret guard, index, the Memory tools
  memory_cli.py     `#` notes, /memory and `shh-code memory ...`
  voice_cli.py      `shh-code voice`, /voice, starting the engines, `--download`
  voice/            local speech: base.py (interfaces), models.py (pins, cache, download),
                    whisper_stt.py, kokoro_tts.py, piper_tts.py, say_tts.py (macOS say), audio_io.py (sounddevice), speechtext.py (Markdown to
                    sentences), speaker.py (playback thread and the verified-text gate), session.py
                    (push-to-talk), tinfoil.py (placeholder, not selectable)
  web/              web access: types.py (shared types), webtools.py (WebSearch and WebFetch, routing,
                    approval, the reader quarantine, the audit trail), tinfoil_ws.py and mcp.py (the attested
                    websearch enclave), localsearch.py (SearXNG, Brave, DuckDuckGo), searxpool.py (public SearXNG
                    instances from searx.space), localfetch.py, htmltext.py
  cachesalt.py      the per-install prompt-cache secret and salt
  ehbp.py           Tinfoil's encrypted HTTP body protocol (HPKE requests, framed AEAD responses)
  tlspin.py         httpx client that only completes TLS with the attested key
  attestation/      tdx.py (quote parsing), dcap.py, nras.py,
                    sevsnp.py (AMD reports, VCEK chain, policy), provenance.py (Sigstore, latest release),
                    configpolicy.py (the enclave config allowlist), releasefloor.py (rollback floors),
                    netretry.py (startup retries), tinfoil.py (v3 document verification)
  backends/base.py  the Backend interface
  backends/pool.py  one attested session per model for the whole run (/model, sub-agents on other models)
  backends/sampling.py  temperature/top_p/max_tokens checks and the effort table
  backends/tinfoil.py
```

`Backend` is a small abstract class: `list_models()`, `attest(model)`, `chat_stream(messages)`, `last_verification()`, plus `drop_session()` and `close()` with no-op defaults. A backend owns everything that touches the network and the trust chain; the agent loop only sees plaintext messages going in and verified plaintext `StreamEvent`s coming out, plus a `ResponseVerification` it re-checks itself: a reply whose `byte_binding_ok` is not `True` is rejected, whatever the backend.

Backends that set `native_tools = True` (Tinfoil) receive OpenAI-style tool schemas in `chat_stream(..., tools=...)` and return the model's calls as a final `tool_calls` event once the reply is verified; the agent then sends results back as `tool` messages. Other backends get the emulated text format. A backend can also supply its own per-reply status line through `describe_verification()` and extra banner lines through `AttestationReport.summary`.

Because sub-agents call `chat_stream()` from several threads at once, a backend has to tolerate concurrent requests on one attested session. The base class keeps `last_verification()`'s result, `last_usage` and the progress callback per thread; the Tinfoil backend sets up and drops the session under a lock, each request works on its own snapshot of it, and the pinned Tinfoil client allows a few connections at a time, each of which must pass the pin in its own handshake.

To add another backend (NEAR direct, say): implement the four abstract methods, raise `VerificationError` for anything that fails and forget the session when you do, fill `AttestationReport.checks` and `.limits` honestly, set `byte_binding_ok = True` only if replies really are bound to the request (anything else is refused), and register a factory in `BACKENDS` in `cli.py`.

## Tests

```
pytest              # offline tests, no network; the live tests are deselected by default
pytest -m live tests/test_live_tinfoil.py
pytest -m voice_live      # Piper speaks a sentence, whisper.cpp transcribes it, Kokoro synthesizes one (needs the pinned models)
pytest -m voice_pins      # fails until every speech model has its SHA-256 pin
```

What dcap-qvl 0.7.0 checks on its own (revocation of the PCK certificate, PCK CA and TCB signer, the QE identity applied to the QE report, the QE identity's issuer chain) is shown with a test PKI of our own in `tests/fake_intel.py`, since a revoked or mismatched quote can't be had from Intel.

After changing a dependency, run `uv lock` and `uv pip compile pyproject.toml --generate-hashes --python-version 3.11 --universal -o requirements.lock`, and commit both files.

`.venv/bin/python scripts/logo_smoke.py` checks the start-up logo animation and exits 0 on success.

The voice tests use fake engines and no audio device. They check that a per-chunk backend's reply is spoken while it streams, that an end-authenticated backend's reply is spoken only after it verified, that a failed check, Ctrl-C or a backend error stops playback and drops the queue, that permission prompts read the keyboard, that incognito creates no directory and downloads nothing, that a model with the wrong hash, the wrong size or no pin is refused, that Kokoro falls back to `say` on macOS and is an error elsewhere (but never falls back from a file that failed its pin), that `say` is started by absolute path without a shell and with the text on stdin, and is killed when speech is stopped, and that a session record holds the transcript and no audio.

The shared TDX, DCAP and NRAS code is tested against real evidence: a quote and NRAS tokens captured from a NEAR TD, and Intel's PCS answers for that platform captured on 2026-12-01 (`tests/fixtures/intel_pcs`, served by a mock that refuses every non-Intel host). A tampered quote, missing, edited, unsigned, expired or future-dated collateral, the other FMSPC's TCB info, the other PCK CA's CRL, an issuer chain that does not end at the pinned Intel root, a revoked PCK certificate, collateral without an integer TCB evaluation number, an unreachable PCS, HTTP errors, a TLS failure, a redirect, an oversize body, a missing dcap-qvl or one of another version, a forged or expired GPU token and a wrong nonce all have to be rejected, as do an unbound reply and tools pointed at a key file.

For Tinfoil the suite runs the verifier over real v3 documents captured from a SEV-SNP and a TDX enclave, with Sigstore, GitHub, Intel PCS and NRAS faked, and plays the enclave's side of EHBP to produce genuine replies. A wrong nonce, a REPORT_DATA mismatch, swapped keys, a debug guest, a VCEK from the wrong root or with a broken signature, code from another repository or signed by another workflow, a withdrawn release nobody accepted, a release below a floor, a measurement outside the release, a GPU with someone else's nonce or a missing GPU, a TLS key other than the attested one, a flipped ciphertext byte, a wrong response nonce, an unencrypted 401, a stream cut before `[DONE]`, and tool calls in an unverified reply all have to be rejected.

`tests/test_provider_changes.py` plays one Tinfoil-side change per test against the captured documents and the mocked enclaves (a config that opens egress, adds a secret, a sidecar, a logging flag or an LMCache connector; a changed measurement, platform publisher, TCB floor or GPU shape; another EHBP cipher suite, an HPKE key rotated mid-session, a new attestation format version, a changed Sigstore identity or repository ID, a release or platform rollback, a router-only model, a session older than 30 minutes) and requires every one to be refused, while the current releases pass the config policy and the captured ones are shown to be the Sigstore-signed predicates.

`tests/test_no_plaintext_egress.py` runs a whole session (prompt, file read, memory read, sub-agent, compaction) with every request recorded and the real network tripwired, and checks that unique markers from the prompt, the file, the memory and the sub-agent's report appear in no byte sent to any host, and that only the attested enclave received a body, EHBP-sealed. `scripts/capture_live.py` does the same against the live enclaves; `docs/PRIVACY-AUDIT.md` has the results.

The status-line tests time replies, turns and tool calls with fake clocks, check which labels may say sealed for each verification state (a failed check, a dropped session, an enclave still being attested, a local fetch), render the animation frames in UTF-8 and ASCII, with and without colour and at widths down to one cell, and run the real REPL under a pseudo-terminal (pexpect and pyte) to make sure the animation never draws over the prompt, typed input that wraps, or lines printed during a turn; a second pseudo-terminal run starts two sub-agents at once, one on a live attested session and one whose session is not live, and checks that only the first one's row claims sealed, that the rows animate, and that nothing of the block is left on screen afterwards.

The sub-agent tests drive both tool-calling styles through a scripted backend: an explore sub-agent cannot write, edit or run anything, a general one cannot start another, two sub-agents really are in a request at the same moment, their permission prompts never overlap, a forged reply in one of them ends the whole turn before its tool calls run, and Ctrl-C leaves no sub-agent thread behind.

The helper-tool tests try to break each tool: Calc is fed attribute access, `__import__`, `9**9**9` and deep nesting, RegexTest a catastrophic pattern, Git every forbidden option, paths outside the work tree, pickaxe searches, bare blob hashes, signature programs reached through a format alias, and repositories whose config and `.gitattributes` or `.git/info/attributes` try to run a filter, and every path-taking tool a key file, the cache secret (in another case, or hard-linked), symlinks to them, FIFOs and files under `/proc`.

The Esc tests feed the classifier lone Escs, arrow and function keys, Alt combinations and bracketed pastes split across reads with a fake clock, run the watcher on a pipe with a fake termios to check that the terminal is put back on every way out (exceptions and a Ctrl-C half way through included) and that no prompt ever sees cbreak mode, and check that Esc arrives as a SIGINT on the main thread, the path Ctrl-C takes.

A pseudo-terminal test runs the real REPL with a backend that streams slowly: Esc stops the reply within 0.4 s and the prompt works again, an arrow key mid-reply interrupts nothing, typed text is not echoed and comes back on the next prompt, and Esc at a permission question answers no without stopping the turn.

The prompt tests drive the prompt_toolkit prompt through its pipe input (the command menu and its filtering, argument completion for every command that has it, Tab and Enter on the menu, pastes, backslash continuation, prefill, Ctrl-C, Ctrl-D, Esc, and a check that no history file appears under HOME or the XDG directories) and again in a pseudo-terminal, where they also check that the terminal is back in canonical mode with echo on after exit.

The live test attests the default model, sends one short chat and checks the verification result; it also runs full online Sigstore verification of the captured bundles and checks that a wrong repository or tag fails. It costs a fraction of a cent and is skipped when the Tinfoil API key is not available.

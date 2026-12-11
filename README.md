# shh-code — private coding agent & chat

*Sovereign Human Headspace*

> Anyone who thinks for themselves needs a safe place to think out loud: to turn over a personal question, work an idea through before it's ready, or build something that is their own. Done in a chat with a model, that thinking leaves a record on someone else's servers, where the provider may use it or train on it, and where a breach could hand your history to people who would use it against you. shh, short for Sovereign Human Headspace, exists so that your thinking can happen without leaving that record in readable form on anyone's servers: your prompts go only to an enclave the provider can't read, and shh checks that before it sends anything.

![A recorded terminal session: shh-code verifies the model's enclave attestation, builds a small Game of Life in Python and asks before it runs the tests, plays the game, refuses to read an AWS credentials file while its sandbox hides an SSH key from a shell command, and ends on a Sovereign Human Headspace title card](docs/media/shh-demo.gif)

shh-code can do most of what other coding agents do, but privately. It works in your terminal, reads, writes and edits files, runs shell commands and searches the web, and asks you before it changes or runs anything; `shh-code chat` turns it into a general assistant. What sets it apart is where your prompts go. It only talks to models running in attested, end-to-end encrypted confidential-computing enclaves (TEEs) on [Tinfoil](https://tinfoil.sh), and it refuses to send anything when it can't verify the enclave. There is no fallback to a plaintext or unattested path.

> **Experimental software.** shh-code is provided AS IS, without warranty of any kind, and you use it at your own risk. It is not meant for production use, or for code and data you can't afford to expose. It has not had an independent security audit: the only reviews so far were done by a coding agent. See [LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE) for the terms, and [SECURITY.md](SECURITY.md) for what it protects and where it falls short. We recommend running it inside a sandbox of its own, such as a VM, a container or an agent sandbox tool; [docs/network.md](docs/network.md#running-shh-inside-a-sandbox-or-behind-a-filtering-proxy) lists the hosts it needs there.
>
> shh-code is an independent project and is not affiliated with Tinfoil.

## Why it's private

Where your prompts go, from least private to most private:

| Privacy | Where | What you rely on |
|---|---|---|
| Low | A model developer's API that retains your data | It keeps your prompts and may use them, under its terms. |
| Low–medium | The same kind of API with a no-retention policy | A promise: the provider can still read everything. |
| Medium | A provider hosting open-source models | It has less reason to use your data, but it can still read it. |
| High | **shh-code**: attested, end-to-end encrypted inference in a TEE | The provider can't read your prompts; you trust the hardware vendors, the attestation and the enclave's published code. |
| Highest | Local inference on your own hardware | Nothing leaves your machine, but it costs hardware up front and runs smaller models. |

- Every session starts with remote attestation of the model's enclave (AMD SEV-SNP or Intel TDX, with NVIDIA GPUs checked to run in NVIDIA's single- or multi-GPU confidential-computing mode (SPT/MPT); the protected-PCIe mode is refused) against a fresh nonce. The enclave must run a Sigstore-signed release of the model's own source repository that the provider still lists, and that isn't older than releases already seen. On Tinfoil's newer config-registry layout it must instead run a config endorsed by Tinfoil's pinned registry key and logged in Rekor, whose runtime and containers are Sigstore-signed builds from Tinfoil's GitHub, at a revision no older than one already seen ([details](docs/attestation.md#tinfoils-config-registry-layout)).
- Each request is encrypted to a key the attestation vouches for (EHBP, built on HPKE) and travels over a TLS connection pinned to the attested certificate. Nothing in between, Tinfoil's own servers included, can read it.
- Every byte of every reply must be authenticated under keys bound to that attestation. A reply that fails is discarded, and none of the tool calls in it run.
- shh-code connects straight to the enclave serving the model, never through Tinfoil's router.
- Web search goes through an attested search enclave by default. Every query and URL is shown to you before it leaves, and pages are read by a separate request with no tools, so the agent never sees them directly.
- Saved sessions and memories are encrypted on disk. `--incognito` writes nothing, and `--sealed` also takes away the web and the network.

## Features

- Sub-agents take on a search or a side task in their own context and report back ([sub-agents](docs/usage.md#sub-agents)).
- The model can ask for several independent tool calls in one reply, such as reads and searches, and the ones that need no permission run in parallel, up to 8 at a time, so a task takes fewer turns and costs less. MultiEdit likewise makes several edits to one file in a single call.
- On a longer task the model keeps a todo list: the status line shows the step in hand and what comes next, and a short checklist prints whenever the list changes (`/todos` or `/plan` shows it) ([the todo list](docs/usage.md#following-a-long-turn-the-todo-list)).
- During a long turn the model can add a few words on what a tool call is for, shown dim above the call, and when your answer would change what it does it can stop and ask you, with choices if it has them; without a terminal it is told to decide and say what it assumed ([updates and questions](docs/usage.md#updates-and-questions-from-the-model)).
- Project instructions come from `AGENTS.md`, `SHH.md` and `SHH.local.md`, whichever exist, read in that order: yours in `~/.shh` first, then each directory from the project root down to the current one, each file followed by its copy in `.shh/` if there is one. All of them apply, and where they conflict the later file wins ([project instructions](docs/usage.md#project-instructions-agentsmd-shhmd-shhlocalmd)).
- Memory keeps notes across sessions, for one project or for all of them ([memory](docs/sessions-and-memory.md#memory)).
- Sessions are saved encrypted, and `-c` or `-r` picks one up where you left it ([sessions](docs/sessions-and-memory.md#sessions)).
- Incognito mode saves nothing on disk, and sealed mode also cuts off the web and the network ([incognito](docs/sessions-and-memory.md#incognito), [sealed](docs/sessions-and-memory.md#sealed)).
- Bash commands run in an OS sandbox, bubblewrap on Linux and Seatbelt on macOS, which keeps your keys out of reach and git directories and instruction files read-only ([the Bash sandbox](docs/sandbox.md#the-bash-sandbox)).
- Edits, commands, memory writes and web calls ask you first, with a preview of exactly what will happen ([permissions](docs/sandbox.md#permissions)).
- Auto mode (`--auto`, or `/auto on` mid-session) lets file edits, memory writes and sandboxed Bash run without asking, while commands outside the sandbox or with network, files elsewhere, instruction and start-up files, `.git` and every web call are still put to you ([permissions](docs/sandbox.md#auto-mode)).
- You can keep typing while the agent works. Enter queues a message, and whatever is queued goes to the model as one message at the next pause between tool calls; keys typed ahead never answer an approval ([typing while the agent works](docs/usage.md#typing-while-the-agent-works)).
- Web search and fetch go through an attested enclave or from your own machine, and every query is shown to you first ([web access](docs/web.md)).
- `/model` lists the models and switches to another one after attesting it ([models](docs/models-and-costs.md#the-models)).
- The status line and `/usage` show tokens, context use and the estimated cost of the session ([cost](docs/models-and-costs.md#cost)). When a conversation grows long, it is compacted into a summary that keeps the work in progress: a working-state section, a list of the files touched that shh builds itself, and your instruction files read again from disk and kept word for word ([compaction](docs/usage.md#compaction)).
- `-p` runs a single prompt for scripts and pipes, with JSON output if you want it ([scripting](docs/usage.md#scripting-with--p)).
- Voice mode adds push-to-talk, with speech recognition and synthesis that stay on your machine (experimental, may be unstable) ([voice](docs/voice.md)).

## Install

1. You need Python 3.11 or newer on macOS 13+ or Linux, and a Tinfoil API key. On Linux, also install bubblewrap for the Bash sandbox (`sudo apt install bubblewrap` on Debian or Ubuntu).
2. Install shh-code from GitHub (it is not on PyPI yet):

   ```
   uv tool install git+https://github.com/maksympetkus/shh-code      # or: pipx install git+https://github.com/maksympetkus/shh-code
   ```

3. Save your key where shh-code looks for it:

   ```
   mkdir -p ~/.shh/keys && chmod 700 ~/.shh ~/.shh/keys
   cat > ~/.shh/keys/TINFOIL_API_KEY       # paste the key, press Enter, then Ctrl-D
   chmod 600 ~/.shh/keys/TINFOIL_API_KEY
   ```

   Setting the `TINFOIL_API_KEY` environment variable works too.
4. Start it in the project you want to work on: `cd ~/src/myproject && shh-code`

### Optional: voice mode (experimental)

Install with the voice extra instead: `uv tool install 'shh-code[voice] @ git+https://github.com/maksympetkus/shh-code'`, or `pipx install 'shh-code[voice] @ git+https://github.com/maksympetkus/shh-code'`. On a Mac it needs Apple Silicon, because its speech recogniser (pywhispercpp) has no Intel wheel. Then run `shh-code voice` ([docs/voice.md](docs/voice.md)).

### Optional: Intel Macs

No one has tried an Intel Mac yet, and cryptography 49 ships no Intel wheels, so add `--with 'cryptography<49'` to the install command there ([docs/install.md](docs/install.md#intel-macs)).

### Optional: a sandbox of its own

We recommend running shh-code inside a VM, a container or an agent sandbox tool. [Network access](#network-access) below lists the hosts to allow, and [docs/network.md](docs/network.md#running-shh-inside-a-sandbox-or-behind-a-filtering-proxy) has the details.

### Optional: a passphrase for saved sessions

Saved sessions and memories are encrypted under a key file in `~/.shh/keys`. `shh-code sessions --set-passphrase` puts new ones under a passphrase instead ([docs/sessions-and-memory.md](docs/sessions-and-memory.md)).

### Other ways to install

Installing from a local checkout or a wheel, updating, uninstalling, development installs and the macOS notes are in [docs/install.md](docs/install.md).

## Network access

shh-code talks to a short, fixed list of hosts. If you run it in a sandbox or behind a firewall that only lets allowed domains through, allow these. Anything blocked fails closed: shh stops before a prompt leaves your machine, or the one feature that needs the host is unavailable.

| purpose | hosts | needed | if blocked |
|---|---|---|---|
| inference | `*.tinfoil.containers.tinfoil.dev` (one set of hosts per model) | always | no enclave reachable: shh exits before sending anything |
| list of a model's enclave hosts | `router-0.tinfoil.sh`, `inference.tinfoil.sh` | recommended | only the few hosts built into shh are tried, and they go stale |
| attestation, CPU | `kdsintf.amd.com` (AMD SEV-SNP CRLs); `api.trustedservices.intel.com` and `certificates.trustedservices.intel.com` (Intel TDX collateral, straight from Intel); at most once a day per piece while the saved copy is inside its signed window | for models on that platform | nothing while saved or shipped copies are inside their windows; after that you are asked whether to use the expired copy for the session, and a no refuses the model; models on the other platform are unaffected |
| attestation, GPU | `nras.attestation.nvidia.com` | always | attestation fails |
| code provenance | `api.github.com` (or Tinfoil's fallback `github-proxy.tinfoil.sh`), `tuf-repo-cdn.sigstore.dev` | always | attestation fails |
| web search | `websearch.tinfoil.sh` | for web tools | search errors; a fetch offers the local fallback |
| local search and fetch | `html.duckduckgo.com`, `api.search.brave.com`, `searx.space` plus a SearXNG host, the sites you approve | only if you choose local | that search or fetch fails |
| voice models (first use) | `github.com`, `release-assets.githubusercontent.com` (Kokoro); `huggingface.co`, `*.hf.co` (whisper, Piper) | for voice | voice stays off, the session carries on as text |
| price check | `api.tinfoil.sh` | `shh-code prices --check` only | the check says it couldn't read the list |

Without a token, GitHub allows 60 requests an hour per network address, shared with everything else on it, sandboxes included. Setting `GITHUB_TOKEN` to a fine-grained token with no permissions raises that to 5,000 ([GitHub's rate limit](docs/attestation.md#githubs-rate-limit)).

Everything except voice, local web access and the price check, as one line:

```
*.tinfoil.containers.tinfoil.dev,router-0.tinfoil.sh,inference.tinfoil.sh,api.github.com,github-proxy.tinfoil.sh,tuf-repo-cdn.sigstore.dev,kdsintf.amd.com,api.trustedservices.intel.com,certificates.trustedservices.intel.com,nras.attestation.nvidia.com,websearch.tinfoil.sh
```

The enclave connections are pinned to the attested key, so a proxy that inspects TLS has to leave those hosts alone; a plain `CONNECT` proxy is fine. [docs/network.md](docs/network.md) has the details, including DNS inside sandboxes (`web.proxy_dns`).

## Quick start

The first start attests the enclave, which takes a few seconds, and prints a one-line verdict such as `✓ verified  glm-5-3 · AMD Turin + 4× NVIDIA GB110 · v0.0.7 (latest)` before the `›` prompt appears. If any check fails it stops there and sends nothing. Type what you want done; Esc stops a reply and Ctrl-D exits.

For one-off questions and scripts, `-p` runs a single prompt and prints the answer:

```
shh-code -p "explain main.py"
git diff | shh-code -p "review this change"
shh-code -p "list the TODOs" --output-format json
```

The install also provides `shh` as a shorter name for the same program.

## Everyday use

The REPL commands you'll use most:

| command | what it does |
|---|---|
| `/help` | list every command |
| `/model [NAME]` | list the models, or attest another one and switch to it |
| `/effort low\|medium\|high\|off` | how hard the model thinks |
| `/compact` | replace the conversation so far with a summary |
| `/todos`, `/plan` | show the todo lists of the agent and its sub-agents |
| `/resume`, `/clear` | pick up a saved session, or start a new one |
| `/usage` | tokens, context and estimated cost |
| `/attest` | attest the enclave again now and show every check |
| `/web` | show or change where searches and fetches go |
| `/auto on\|off` | approve edits, memory writes and sandboxed Bash, still asking the risky ones |
| `/memory` | list and manage saved notes; `# text` saves one |
| `! command` | run a command yourself, outside the sandbox; the model sees its output with your next message |
| `/mode chat\|code` | switch between the coding agent and a general assistant |

And the flags:

| flag | what it does |
|---|---|
| `-c`, `-r [ID]` | continue the latest session of this project, or resume one |
| `--model ID`, `--effort LEVEL` | choose the model and reasoning effort |
| `--yes` | allow file edits and memory writes without asking (never Bash or web) |
| `--allow-bash` | allow sandboxed Bash commands without asking |
| `--auto` | both of those at once; risky calls are still asked (`/auto on\|off` switches it) |
| `--add-dir PATH` | let the tools use another directory |
| `--incognito` | save nothing on disk |
| `--sealed` | incognito, plus no web and no network for commands |
| `--no-web`, `--web-search local` | no web tools, or search from this machine |
| `--verbose` | every check and every reply's verification in full |

`shh-code chat` starts a general assistant without file tools, and `shh-code voice` adds push-to-talk with speech that stays on your machine. The full reference is in [docs/usage.md](docs/usage.md) and [docs/configuration.md](docs/configuration.md).

## Models

| model | good for | runs on (last seen) |
|---|---|---|
| `glm-5-3` (default) | coding and agent work, 1M context | AMD SEV-SNP, 4 NVIDIA Blackwell GPUs |
| `deepseek-v4-1-flash` | the same 1M context at a third to a quarter of the price | Intel TDX, 4 NVIDIA Blackwell GPUs |
| `gemma4-31b` | lighter tasks at the lowest price, 256K context | SEV-SNP or TDX, 1 NVIDIA Hopper GPU |

Switch with `/model NAME` in the REPL, or start with `--model NAME`. These are the models this release knows how to verify, and `/model` lists them with the one in use. Tinfoil adds and retires models, so a retired one can no longer be attested and a new one needs a newer shh-code. Prices and reasoning effort are in [docs/models-and-costs.md](docs/models-and-costs.md).

## Web search

The agent can search the web and fetch pages, and you choose where that happens. By default searches go to Tinfoil's websearch enclave, which is attested like a model enclave before it gets anything and runs the search through Exa. Alternatively, searches can go out from your own machine to DuckDuckGo, a SearXNG instance or the Brave Search API, and pages can be fetched locally too (`--web-search local`, `--web-fetch local`, or `/web`).

Three things protect you on either route. Every query and every URL is shown to you and asked about before it leaves, unless you answered always for that backend this session. Personal details such as email addresses, your name, home paths and key-like strings are taken out of a query on your machine first. And pages are read by a separate request with no tools, so the agent gets only an answer marked as untrusted, never the page itself.

What the search provider sees depends on the route. Through Tinfoil, Exa receives the queries, but they arrive from the enclave mixed with every other user's, under the one API key that all of Tinfoil's users share, so Exa learns what people search for without learning which user searched for what. That is read from the enclave's published source, not proved by attestation, and the content or timing of queries could still link them. Searching or fetching from your machine shows the provider or the site your IP address with every request, so use a VPN for that. [docs/web.md](docs/web.md) has the details.

## No-trace sessions: nothing kept on your machine

`--incognito` keeps nothing from the run: no session file or key, no memory writes, no settings changes, no GitHub or SearXNG caches, no release-floor updates (the saved floors are still read, so a rollback is still refused), no prompt-cache secret (a random salt stands in) and no voice-model downloads. It still reads your saved memories. The temporary files it needs, Sigstore's trust root and the Bash sandbox's cache, live in the system temp directory and are deleted on exit, or by a later run if this one was killed.

`--sealed` is incognito with the doors shut as well: no memory reads, no web search or fetch, no network for Bash and no way out of its sandbox, and no voice. Use `--incognito` for work you'd rather not keep a record of, and `--sealed` when nothing should reach anything but the model and its attestation checks.

Neither flag covers the files you or the model write in the project, your terminal's scrollback, shell history or swap, or the remote side, which attestation covers. [docs/sessions-and-memory.md](docs/sessions-and-memory.md#incognito) has the details.

## What's covered and what isn't

- **Covered:** what you type and what the model reads go only to an enclave whose hardware, firmware and code release were verified, and every reply is checked against that enclave's keys.
- **Covered:** Bash commands run in an OS sandbox (bubblewrap or Seatbelt) that can write only in the project, sees no network unless you approve it, and can't read your SSH keys, API keys or shh-code's own data.
- **Covered:** edits, commands, memory writes and every outgoing web query ask you first, and the previews show exactly what will be written or run.
- **Not covered:** what the code inside the enclave does with your data. Attestation proves which release runs, not that the release is good.
- **Not covered:** prompt injection through files and command output. Web pages are quarantined, but file contents go straight to the model, so read what it proposes before you approve it.
- **Not covered:** the search provider still sees what is searched (after personal details are stripped), and a local search or fetch also shows it your IP address, unless you use a VPN. [Web search](#web-search) explains what each route reveals.
- **Not covered:** anyone with control of your own machine, and anything you approve with `--no-sandbox` or an unsandboxed run.

[SECURITY.md](SECURITY.md) has the threat model and the full list of known gaps.

## More documentation

- [docs/install.md](docs/install.md): installing, updating and uninstalling, development installs, and running on macOS.
- [docs/usage.md](docs/usage.md): the banner and status line, REPL commands, scripting with `-p` and exit codes, the helper tools, sub-agents, chat mode, project instructions (AGENTS.md, SHH.md, SHH.local.md) and compaction.
- [docs/configuration.md](docs/configuration.md): every flag, the settings.json keys and the environment variables.
- [docs/sessions-and-memory.md](docs/sessions-and-memory.md): saved sessions and their encryption, incognito and sealed modes, and memory.
- [docs/sandbox.md](docs/sandbox.md): permission prompts and the Bash sandbox, including how to check it on a Mac.
- [docs/web.md](docs/web.md): web search and fetch, Tinfoil and local search, SearXNG, the outbound and inbound quarantine.
- [docs/network.md](docs/network.md): every host shh-code contacts, and running it inside a sandbox or behind a filtering proxy.
- [docs/attestation.md](docs/attestation.md): what is verified, release rules and floors, GitHub's rate limit, and what strict mode proves.
- [docs/models-and-costs.md](docs/models-and-costs.md): the models, reasoning effort, the cost estimate and token figures.
- [docs/files-and-keys.md](docs/files-and-keys.md): where shh-code keeps its files and how it finds and guards API keys.
- [docs/voice.md](docs/voice.md): voice mode and its local speech models.
- [docs/development.md](docs/development.md): the code's layout and the test suite.
- [docs/PRIVACY-AUDIT.md](docs/PRIVACY-AUDIT.md): one walk through the whole data path: what is guaranteed and where the code enforces it, what each third party can see, which provider-side changes are refused and by which test, which flags change the privacy posture, and the evidence.
- [docs/mac-acceptance.md](docs/mac-acceptance.md): a manual checklist for a Mac install.
- [CHANGELOG.md](CHANGELOG.md): what changed in each version, and the known issues.

## Wishlist

These are things we would like shh-code to do, and contributions toward any of them are welcome:

- support for more than one provider, for choice and for resilience;
- models that run locally;
- a mobile version;
- managing the context size better, so the cost of each turn doesn't keep climbing as a conversation grows until compaction steps in;
- a way to review Tinfoil's new code releases before shh-code accepts them;
- locking saved sessions and memories behind something you have or know by default. They are already encrypted, but unless you set a passphrase (`shh-code sessions --set-passphrase`) the key sits in a file in your home folder. We'd like them unlocked by a password by default, a passkey, or hardware-backed storage such as the Secure Enclave or a TPM (through the OS keychain, say), so that a copy of your home folder isn't enough to read them.

## Contributing

Contributions are welcome: bug reports, ideas and pull requests all help, at [github.com/maksympetkus/shh-code](https://github.com/maksympetkus/shh-code) (issues at [github.com/maksympetkus/shh-code/issues](https://github.com/maksympetkus/shh-code/issues)). [docs/development.md](docs/development.md) explains how the code is laid out and how to run the tests. Please report security issues privately, as [SECURITY.md](SECURITY.md#reporting-a-vulnerability) describes, not in a public issue. Anything you contribute is accepted under the same dual MIT/Apache-2.0 licence as the rest of shh-code (see below).

## Support

If shh is useful to you and you'd like to help keep it going, you can support its development through [Buy Me a Coffee](https://buymeacoffee.com/maksympetkus). Thank you; it makes a real difference.
<!-- [GitHub Sponsors](https://github.com/sponsors/maksympetkus) or  -->

## Licence

shh-code is dual-licensed under the [MIT licence](LICENSE-MIT) or the [Apache License, Version 2.0](LICENSE-APACHE), at your option. Both files ship inside the wheel and the sdist.

Unless you explicitly state otherwise, any contribution you intentionally submit for inclusion in shh-code, as defined in the Apache-2.0 licence, is dual-licensed as above, without any additional terms or conditions.

The speech models that voice mode downloads are not part of shh-code and carry their own licences; see [docs/voice.md](docs/voice.md#licences-of-the-speech-models).

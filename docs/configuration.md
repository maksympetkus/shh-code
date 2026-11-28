# Configuration

Every command-line flag, the settings.json files and the environment variables shh-code reads.

## Command-line flags

- `-p, --prompt TEXT` run one prompt non-interactively and exit. See [Scripting with -p](usage.md#scripting-with--p).
- `--output-format text|json` what `-p` prints on stdout: the answer alone (the default) or one JSON object.
- `--backend tinfoil` the only backend, and the default. Any other name stops with a usage error (exit 2).
- `--model ID` model id. Without it the model comes from `SHH_CODE_MODEL` or settings.json (see [Settings](#settingsjson)), and otherwise it is the backend's default, `glm-5-3`. A resumed session keeps the model it last used unless you pass `--model`.
- `--effort low|medium|high|off` how hard the model should think; see [Reasoning effort](models-and-costs.md#reasoning-effort).
- `--list-models` print the allowed models, then exit: the fixed allowlist with the default first.
- `--reattest-every-request` run the full attestation again before every request.
- `--no-stream` ask the enclave for each reply as one sealed body instead of a stream of tokens. Someone watching the network then sees one response of one size at one moment, rather than a packet per token whose sizes and timing say something about the text. The cost is that nothing appears until the whole answer is ready, and the status line has no streamed text to count. The reply is authenticated exactly as a streamed one is.
- `--yes` allow Write, Edit, MultiEdit and memory writes without asking. Needed for them to run when there is no terminal. It never approves Bash, which has its own flag below, or a web search or fetch: every outgoing query and URL is put to you at the terminal (where `[a]lways` can cover the rest of the session), and without a terminal the call is denied. Nor does it cover a memory change once web content is in the conversation (see [Web access](web.md)), or a file tool reaching outside the session's directories (see [Permissions](sandbox.md#permissions)). It also leaves to you every change to an instruction file, a shell start-up file or any other dot-file of your home directory, `~/Library/LaunchAgents`, or a file inside a `.git` directory: those are asked each time, and without a terminal denied.
- `--allow-bash` allow every sandboxed Bash command without asking, which is what lets Bash run under `-p` without a terminal. Without it a Bash call in that situation is denied and the run exits with code 4, `--yes` or not. It never approves a command's network access or a run the model asks to take outside the sandbox; see [The Bash sandbox](sandbox.md#the-bash-sandbox). Under `--no-sandbox` there is no sandbox to stay in, so it approves every command, unsandboxed and with the network. Bash was split off from `--yes` because approving shell commands wholesale should be a separate, deliberate choice, even inside the sandbox.
- `--auto` auto mode: `--yes` and `--allow-bash` together, with one difference. Under `--no-sandbox` it does not approve Bash, so every command is still asked. And it asks a command's network access even when `sandbox.network_default` is on. `/auto on` and `/auto off` switch it during the session; after `/auto off`, `--yes` and `--allow-bash` given at the start still apply, and `/auto` says what they cover. What it still asks is listed under [Auto mode](sandbox.md#auto-mode).
- `--no-sandbox` run Bash without the OS sandbox, with your full permissions. A warning says so on stderr at every start and every Bash result line says `UNSANDBOXED: --no-sandbox`. `{"sandbox": {"enabled": false}}` in your own settings.json does the same. Commands then get the network too, and the ordinary Bash question is the only one, so `[a]lways` and `--allow-bash` approve unsandboxed, networked commands for the rest of the session. The file tools stay confined to the session's directories either way.
- `--add-dir PATH` let the file tools, and sandboxed Bash commands, use this directory as well as the project directory (repeatable; `sandbox.additional_dirs` in your own settings.json does the same for good). See [Permissions](sandbox.md#permissions).
- `--no-memory` neither load nor save memories in this run; see [Memory](sessions-and-memory.md#memory).
- `--web-search tinfoil|local|off` (or `local:duckduckgo`, `local:brave`, `local:searxng`, `local:auto` to pick the local search provider too), `--web-fetch tinfoil-then-local|tinfoil|local|off` where web searches and page fetches go for this run, and `--no-web` to give the model no web tools at all; see [Web access](web.md).
- `--show-thinking` print the model's reasoning, dimmed. Without it the reasoning is never printed; the status line just counts it.
- `--no-markdown` print the reply as raw Markdown. By default, when stdout is a terminal and `NO_COLOR` is not set, the reply is rendered with [rich](https://github.com/Textualize/rich): headings, bold and italics, lists, quotes, tables and highlighted code. Each block is printed once, when it is complete, so a paragraph appears at its blank line and a table or code block only when it closes (or the reply ends); nothing already on screen is redrawn.

  Piped output (`-p … | cat`) is always raw.

  The model's text is cleaned of control characters before rendering and the rendered output is cleaned again, since Markdown character references such as `&#x202e;` are decoded during rendering; control characters, bidi controls, zero-width characters and other invisible ones (every Unicode format character such as the soft hyphen, plus variation selectors, the combining grapheme joiner and the line and paragraph separators) are shown as escapes like `\u202e` (in raw mode too). One side effect: the variation selector in an emoji such as ❤️ shows up as `\ufe0f`. rich's own `[markup]` and `:emoji:` codes are not interpreted, raw HTML is not either (a `<div>` block or an `<!-- comment -->` is shown as the literal text it is, rather than disappearing from the screen while the model still sees it), and links are shown as `text (url)` rather than as clickable terminal hyperlinks.

  If a reply is cut short by a network or backend error, the part still held back is printed as plain, unrendered text before the error, just as raw mode would already have shown it. If a reply fails verification, the held part is dropped without being shown and a one-line note says roughly how many tokens of unverified text were discarded (`~40 tokens`, estimated from the characters). After Ctrl-C the held part is dropped as well.
- `--no-animations` no secure-activity animation on the status line, a spinner that stands still and a still startup logo; see [Status line](usage.md#the-status-line). `"ui": {"animations": false}` in your own settings.json does the same for good.
- `--verbose` when stderr is not a terminal, print one plain `[status] …` line there each time the phase changes. It also prints, on stderr, one short line per sub-agent tool call and per verified sub-agent reply, and the full verification line of every reply rather than only the one-line summary per turn. At an interactive start it adds the full per-check list under the verdict.
- `--max-tokens N` cap each response, a sub-agent's too: an `Agent` call asking for a larger `max_tokens` gets N, and the sub-agent's report notes it. A value above the model's limit (on Tinfoil, the context length the enclave reports, else the built-in table) is refused at startup with exit code 2, and `/model` will not switch to a model whose limit is lower.
- `--max-turns N` stop a turn once the main agent has made N rounds of tool calls. There is no limit by default: as in Claude Code, a turn runs until the model answers without calling a tool, you press Ctrl-C, or a reply fails verification. The flag is mostly useful with `-p` in scripts.
- `--subagent-max-turns N` the same limit for each sub-agent; also unlimited by default.
- `-c, --continue` resume the most recent saved session of this project; `-r, --resume [ID]` resume one by id or unique prefix, or pick from a list when no id is given. Both work with `-p`. See [Sessions](sessions-and-memory.md#sessions).
- `--incognito` leave nothing behind on disk: no session, settings or cache-secret writes, and only a temporary trust-root directory that is deleted at exit; see [Incognito](sessions-and-memory.md#incognito). `--session-id ID` choose the id (16 lowercase hex digits) of the new session.
- `--sealed` a stricter `--incognito`: no web tools, no network and no way out of the sandbox for Bash, no saved memories read, nothing written by shh-code, and nothing sent anywhere except to the attested enclave and the attestation lookups; see [Sealed](sessions-and-memory.md#sealed).
- `--cache-salt-rotate` replace this install's prompt-cache secret with a new random one, then carry on as usual. Refused with `--incognito`, since it writes a file.
- `--version`

## settings.json

Two optional JSON files can set the default `model` and `effort` (and `chat_model`, see [Chat mode](usage.md#chat-mode)), for example `{"model": "deepseek-v4-1-flash", "effort": "medium"}`:

- your own, `~/.shh/settings.json` (`$SHH_HOME/settings.json` when that is set);
- the project's, `.shh-code/settings.json` at the project root, which is the enclosing git work tree or, outside one, the current directory.

The first of these that gives a value wins: `--model`/`--effort`, then the `SHH_CODE_MODEL`/`SHH_CODE_EFFORT` environment variables, then the project file, then your own file, then the built-in default (the backend's default model, which is `glm-5-3` on Tinfoil, and the model's own effort). A resumed session keeps the model it last used unless `--model` is given. A value that is not usable, such as broken JSON, an effort that is not one of the four levels, or a model the backend does not allow, stops the program with exit code 2 and a message naming the file or variable it came from.

Your own file can also hold a `sandbox` object (`enabled`, `network_default`, `additional_dirs` and `refused_paths`; see [The Bash sandbox](sandbox.md#the-bash-sandbox)), of which a project's file can only add `refused_paths`; a `voice` object (see [Voice](voice.md)), a `web` object (see [Web access](web.md)) and a `ui` object with two keys, `animations` (`{"ui": {"animations": false}}`, see [Status line](usage.md#the-status-line)) and `esc_interrupt` (`{"ui": {"esc_interrupt": false}}` stops Esc from interrupting a turn); a project's file cannot set any of them.

Only `/model`, `/effort`, `/web searxng keep` and `/web searxng forget` write, and only your own file, never the project's. The file is replaced in one step (a new file with mode 0600 in the 0700 config directory, flushed, then renamed over the old one), a damaged file is left alone with an error rather than overwritten, two saves at the same moment (two windows) take turns under a lock and each re-reads the file first, so neither change is lost, and nothing is written in incognito mode or with `--session-only`. When the project file or an environment variable would override what you just saved, the reply says so.

### All the keys

| key | read from | what it sets | details |
|---|---|---|---|
| `model` | both files | the default model | [above](#settingsjson) |
| `chat_model` | your own file | the default model in chat mode | [Chat mode](usage.md#chat-mode) |
| `effort` | both files | `low`, `medium`, `high` or `off` | [Reasoning effort](models-and-costs.md#reasoning-effort) |
| `memory` | both files | `false` turns saved memories off; a project file cannot turn them back on | [Memory](sessions-and-memory.md#turning-it-off) |
| `sandbox` | your own file; a project's may only add `refused_paths` | `enabled`, `network_default`, `additional_dirs`, `refused_paths` | [The Bash sandbox](sandbox.md#the-bash-sandbox) |
| `web` | your own file | `search`, `fetch`, `local_search`, `searxng_url`, `searxng_public`, `searxng_rotate`, `raw`, `proxy_dns`, `outbound_scrub`, `outbound_model`; `false` turns web access off | [Settings and /web](web.md#settings-and-web) |
| `voice` | your own file | `stt_model`, `tts`, `tts_voice`, `speed`, `kokoro_model`, `device_in`, `device_out`, `confirm` | [Voice](voice.md#models-and-the-download) |
| `ui` | your own file | `animations`, `esc_interrupt` | [The status line](usage.md#the-status-line), [Esc](usage.md#esc-and-typing-ahead) |

Anything else in the files is ignored.

## Environment variables

| variable | what it does |
|---|---|
| `TINFOIL_API_KEY` | the Tinfoil API key, read before the key files ([API keys](files-and-keys.md#api-keys)) |
| `BRAVE_API_KEY` | a Brave Search API key for local search ([Local search providers](web.md#local-search-providers)) |
| `GITHUB_TOKEN` | raises GitHub's rate limit for release lookups ([GitHub's rate limit](attestation.md#githubs-rate-limit)) |
| `SHH_HOME` | another directory instead of `~/.shh` ([Where shh-code keeps its files](files-and-keys.md#where-shh-code-keeps-its-files)) |
| `SHH_CODE_MODEL`, `SHH_CODE_EFFORT` | the default model and effort, between the flags and the settings files ([settings.json](#settingsjson)) |
| `SHH_CODE_SUBAGENT_LOG` | a file that sub-agents append lifecycle events to, one JSON line each: start, every verified reply (its finish_reason and how many characters of text and of reasoning it had), an extra request for a missing report, and the end (status, report length, error class). Counts and labels only, never text or keys; the file is created 0600 |
| `SHH_CODE_SESSION_PASSPHRASE` | unlocks passphrase-protected sessions ([Session encryption](sessions-and-memory.md#session-encryption)) |
| `NO_COLOR` | no colour in the output; the animations keep moving but lose their shimmer |
| `HTTPS_PROXY` and friends | an HTTP(S) proxy that shh-code connects through ([Behind a proxy](web.md#behind-a-proxy), [Network access](network.md)) |
| `SSL_CERT_FILE`, `SSL_CERT_DIR` | the CA of a TLS-inspecting proxy, trusted for every host except the enclaves, whose connections are pinned ([Proxies that inspect TLS](network.md#proxies-that-inspect-tls)) |
| `XDG_CACHE_HOME` | where the voice models are cached ([Models and the download](voice.md#models-and-the-download)) |
| `COLORFGBG` | set by some terminals; shh-code reads it to tell a light background from a dark one |

# Changelog

All notable changes to shh-code. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/) in its pre-1.0 form, where a minor version may break things. Dates are UTC.

## [Unreleased]

### Changed

- **A short install path in the README**: requirements, one install command, saving the key and starting it, with voice mode, Intel Macs, a sandbox and a session passphrase as short optional parts and the rest in docs/install.md.
- **Install from GitHub.** shh-code lives at https://github.com/maksympetkus/shh-code, and the README now installs it from there: `uv tool install git+https://github.com/maksympetkus/shh-code` (or the `pipx` form, and `'shh-code[voice] @ git+…'` for voice). It is still not on PyPI. The README's Contributing section and the clone command in docs/install.md point at the repository, and `pyproject.toml` has project URLs (Homepage, Issues, Changelog).

### Removed

- **`~/.shh` is the only home.** Pre-release builds kept their files in XDG directories and moved them into `~/.shh` on the first run; that move, the code behind it and the lookups in the old places are gone. Saved sessions and memories now use key-derivation labels of shh-code's own and format version 2, so files written by those builds are refused with a plain message that they can't be opened, never a crash or a wrong-key error, and a passphrase setup from then says to move it aside. The prompt cache starts cold once.
- The hidden `--strict` flag (every reply has always been strictly verified) and the hidden spellings `--show-reasoning` and `--max-agent-turns`.

### Fixed

- **The missing-key error names one place.** With no key found, shh-code used to list every path it searched, including directories a new user never had. It now says `no Tinfoil API key found: set TINFOIL_API_KEY, or save the key in ~/.shh/keys/TINFOIL_API_KEY (chmod 600)`, with `$SHH_HOME/keys` when `SHH_HOME` is set. The lookup itself is unchanged apart from the old places above.
- **Inline code on light terminals.** rich drew inline `code` bold cyan on ANSI black, about 2:1 on a light theme. Where COLORFGBG reports a light background it is now dark grey on light grey (256-colour 236 on 254, about 10:1). Dark terminals, terminals that report nothing and NO_COLOR are unchanged.
- **The sdist's test suite runs.** MANIFEST.in's `global-exclude *.pem` also dropped AMD's two public certificate chains in `tests/fixtures/tinfoil/`, which the SEV-SNP tests read. Those two files are now included by name; any other `.pem` stays out.

## [0.5.0] - 2026-11-20 — first public release

shh-code is a terminal coding agent and chat assistant that only talks to models running in attested, end-to-end encrypted confidential-computing enclaves on Tinfoil, and refuses to send anything it cannot verify.

### Attestation

- Every session starts by attesting the model's enclave against a fresh nonce: AMD SEV-SNP (VCEK chain to a pinned ARK, CRL, TCB and firmware floors) or Intel TDX (quote and collateral), and NVIDIA GPUs through NRAS, each GPU required to run single- or multi-GPU passthrough confidential computing (SPT or MPT; protected PCIe is refused).
- The enclave must run a Sigstore-signed release of the model's own repository that Tinfoil still lists, with measurements and a deployment config that pass a strict policy. Per repository and release line, a floor that only ever rises refuses a rollback, starting from floors built into each release; a new release line is accepted on the same checks after one question per install.
- Requests are sealed with EHBP (HPKE) to the attested key over TLS pinned to the attested certificate, straight to the enclave and never through Tinfoil's router, and every reply byte must authenticate under keys bound to that attestation. A failure at any step stops the session; there is no fallback path.
- `/attest` and `--verbose` show every check; `--reattest-every-request` attests before each request. GitHub's release replies are cached for ten minutes, and `GITHUB_TOKEN` raises its rate limit.

### Privacy on the machine

- Bash runs in an OS sandbox (bubblewrap on Linux, Seatbelt on macOS) that writes only in the project, has no network unless you approve it, hides `~/.shh`, SSH and cloud credentials, browser profiles and every key file it can find, and keeps git directories, instruction and start-up files read-only.
- File tools refuse a fixed table of sensitive paths and every key file, secrets are scrubbed from tool output, and the secret-holding environment variables never reach a command.
- Saved sessions and memories are encrypted (AES-256-GCM, keys from a per-install key file or a passphrase), kept in `~/.shh` with 0700 directories and 0600 files. `--incognito` writes nothing; `--sealed` also cuts off memory reads, the web and the network.
- A per-install prompt-cache salt keeps other tenants from probing Tinfoil's shared prefix cache.

### The agent

- Read, write, edit and multi-edit files, Bash, grep and glob, git, a todo list and helper tools, with a permission prompt that previews exactly what will change or run. `--yes`, `--allow-bash` and auto mode (`--auto`, `/auto`) take routine questions away while instruction files, start-up files, `.git`, unsandboxed or networked commands and every web call are still asked.
- Sub-agents for searches and side tasks, parallel tool calls, project instructions from `AGENTS.md`, `SHH.md` and `SHH.local.md`, compaction, `-p` for scripts with JSON output, `shh-code chat` as a general assistant, `/model` across glm-5-3, deepseek-v4-1-flash and gemma4-31b, reasoning effort, and a cost estimate in the status line and `/usage`.

### Sessions and memory

- Sessions are saved per project and resumed with `-c`, `-r` or `/resume` (with titles in the menu); `shh-code sessions` lists, shows, renames, audits and deletes them. Memory keeps notes for one project or for all of them, written only with your approval.

### Web

- Search and fetch go through Tinfoil's attested websearch enclave by default, or from this machine through DuckDuckGo, a SearXNG instance or Brave. Every query and URL is shown and asked about first, personal details are stripped from queries locally, and pages are read by a separate request with no tools, so the agent only sees an answer marked untrusted.

### Voice (experimental)

- `shh-code voice` adds push-to-talk with speech recognition (whisper.cpp) and synthesis (Kokoro, Piper) that run on your machine, from models checked against pinned SHA-256 hashes.

### Known issues

[SECURITY.md](SECURITY.md) explains the security limits under "Not covered, and known gaps".

- **DuckDuckGo can change or block its results page without notice.** shh reads the page DuckDuckGo serves to browsers without JavaScript, so a change there breaks it until shh-code is updated; a public SearXNG instance or Brave is steadier.
- **An old release with a known flaw passes until the provider withdraws it.** There is no time limit, and Tinfoil publishes no advisories to go by.
- **Not yet run on a Mac.** shh-code is developed on Linux, and nobody has worked through [docs/mac-acceptance.md](docs/mac-acceptance.md) yet. The Seatbelt profile has only been checked against golden copies, so whether it loads at all is open, and so are its `file-link` and `file-clone` rules, the `process-info*` and `kern.procargs` sysctl rules, `job-creation`, `user-preference-write`, the socket rules for refused directories and the instruction file rules (no write or hard link of an existing one, no new file under one of their names in any case, a renamed parent directory reported). `python -m shh_code.sandbox_check` and the pause and resume of macOS `say` in voice mode have not run on a Mac either. Run `python -m shh_code.sandbox_check --network` there before relying on the sandbox; the checklist covers that and the rest of a Mac install.
- **File contents and command output are not quarantined.** What Read, Grep, Bash and the other tools return goes straight into the model's context, with only the system prompt's rule that it is data and the permission prompts between a planted instruction and its effect. Web pages go through a tool-less reader; files do not.
- **The model can be swayed.** Quarantine limits what a page can make happen, not what the model believes, and the agent can act on what it read up to the next question you answer.
- **Approval is the boundary.** An approved command or edit runs, and `[a]lways`, `--yes` and `--allow-bash` take the question away for the rest of the session.
- **`--no-sandbox` turns the sandbox off for every command.** With it, or `"sandbox": {"enabled": false}`, Bash runs with your full permissions and the network, and the per-call question for unsandboxed runs does not apply.
- Changes to instruction files by sandboxed Bash are detected rather than blocked in a few cases: on Linux a command can still create an instruction file that did not exist (bubblewrap can only make existing files read-only), on macOS a command can rename a parent directory to get round the path rules, and on both a symlinked `AGENTS.md` can be repointed. Each is reported after the command, but the file stays for the next session unless you remove or restore it.
- **Secrets are recognised as exact strings only.** A web query is refused when it holds a loaded key as it is or percent-encoded, and tool output is redacted for the key as it is. A key in base64 or hex, split into pieces, or a secret shh-code never loaded gets through both.
- **Key masking on Linux has limits.** A key file outside shh-code's own directories that is renamed or replaced while a command runs (an editor saving it, say) shows its new content until the command ends. A hard link to a key file made beforehand outside the project under a name that does not end in `_API_KEY`, and a key file deeper than one level beside the project's parents that shh-code does not load, stay readable.
- **Snapshots and backups are not hidden.** APFS, btrfs, ZFS and LVM snapshots, Time Machine and other backups of a key file are visible to sandboxed commands.
- **`ps` inside Seatbelt shows no command lines.** To keep shh-code's environment out of reach, `ps` there shows no command line or environment for any process, so `pgrep -f` matches nothing and tools that rely on it break.
- **The search provider sees the query.** Through Tinfoil, Exa still receives each search query after a model has stripped personal details from it, which can miss a name or an internal hostname, and Exa's promise to keep no data cannot be checked from outside.
- **Costs are estimates.** Prices come from the table pinned in `pricing.py` and drift when Tinfoil changes its prices, and a reply that fails verification is discarded without its token counts being recorded, although the provider may still bill for it.
- The box-drawing characters of the batch box are "ambiguous" width in Unicode's East Asian Width table, so on a terminal set to treat ambiguous characters as wide (common with CJK locales) the frames misalign.
- The "/" menu relies on a private prompt_toolkit attribute to open above the input line, and opening it moves the input line down. prompt_toolkit is capped below 3.1 for that reason, and a test fails if the attribute goes away.
- `--incognito` and `--sealed` put Sigstore's trust root in the system temp directory for the run, and sandboxed Bash commands' cache goes there in every mode. Both are deleted at exit; if the process is killed outright, they stay until a later run removes them an hour on (the trust root only an incognito or sealed run, when it next verifies an enclave).
- A sub-agent's command that outlives its batch and reports a protected change only after the next turn has started is shown on screen, but the model is not told about it.
- Cost recorded after a session's last turn, such as a `/compact` just before you quit, `/clear` or `/resume`, is not in any saved usage record, so the session's total after a resume leaves it out.
- The tests of Esc and Ctrl-C latency assert wall-clock bounds, so they can fail on a heavily loaded machine.
- The check for replaced `.git` and start-up files compares device and inode numbers (instruction files are compared by content as well). A command that deletes such a file and writes a new one in its place can get the same inode number back from the file system, and then the replacement goes unreported.
- If shh-code is made to exit (a `SystemExit` rather than Ctrl-C) while a sandboxed command runs, the check of `.git` and start-up files still runs, but its warning does not reach the model or the saved session, since the process is on its way out.
- Only the default speech models are pinned. whisper.cpp's `base` and `small` and the Piper voices `en_US-amy-medium` and `en_GB-alan-medium` have no SHA-256 pin, so voice refuses them with a message pointing at `scripts/pin_voice_models.py --write`, which has to run in a source checkout on a networked machine before installing from it again.
- The cap of `scripts/live_dogfood.py` is checked between steps, not during one, so a reply that starts several sub-agents or web calls at once can take a step past its bound before the run stops.

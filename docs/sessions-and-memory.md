# Sessions and memory

How conversations are saved and resumed, how they are encrypted, the incognito and sealed modes, and the notes shh-code can keep from one conversation to the next.

## Sessions

Conversations are saved per project, much as Claude Code does it. A project is the directory you start shh-code in (its real path, symlinks resolved). Each conversation is one encrypted file, created when the first turn ends, so starting the program and quitting straight away leaves nothing behind. Every later turn is appended to the same file.

```
shh-code -c                      # continue the most recent session of this project
shh-code -r                      # choose one from a list (title, date, turns, model)
shh-code -r 3f2a9c1e             # resume by id or unique prefix
shh-code -c -p "what did I ask before?"
shh-code --incognito             # save nothing
shh-code sessions list           # this project's sessions, last used first
shh-code sessions show 3f2a      # the conversation in readable form, plus its verification audit
shh-code sessions delete 3f2a    # asks first; -y skips the question, --any-project looks beyond this project
shh-code sessions --set-passphrase
```

`-r` without an id needs a terminal for the picker; in scripts, pass the id. `-c` continues the newest session it can read. A newer one that is open in another shh-code process or needs another key is skipped with a line naming it, and a newer one that is damaged or tampered with is skipped with a warning naming it, so it is never passed over silently. A session's title is the first prompt, cut to 80 characters, until you `/rename` it.

Resuming starts the program the normal way: the model list is fetched and the enclave is attested from scratch with a fresh nonce, exactly as on any other start. No earlier attestation is reused (only GitHub's answers about releases may come from its 10-minute cache; see [GitHub's rate limit](attestation.md#githubs-rate-limit)). Only then is the saved history sent, encrypted to the newly attested key like any other request. If the session was saved with a different backend or model than the flags would give, the saved ones are used unless you typed `--backend` or `--model` yourself; either way a one-line notice says which. A session recorded on a backend that has since been removed cannot be resumed: `-c`, `-r` and `/resume` stop with an error (exit 2 at startup) before anything is sent, though the session is still listed and `sessions show` prints it. The saved model is the one the session last used, so a `/model` switch carries over. The todo list is restored as well.

In the REPL, `/resume [ID]` switches to another saved session of this project (with the picker when no id is given). The conversation carries on with the current model, and the saved history is sent only to its attested enclave: the session already attested in this run is reused while it is under the 30-minute maximum age, as `/model` does, and the REPL says so with `✓ verified tinfoil / <model> (attested 4m 12s ago)`. If that session has expired, or was dropped after a failed check or by `/attest`, the enclave is attested again with a fresh nonce first. Reuse only skips the handshake; every reply is still verified strictly. `/attest` always attests again.

As you type `/resume `, the suggestion menu lists this project's sessions, newest first, each as its short id with its title, how long ago it was last used and its turn count beside it, for example `3f2a9c1e…  Fix the floor skip test · 2h ago · 12 turns`. Choosing one puts the whole id on the line. The titles are read from the encrypted sessions themselves, on this machine, with the key that is already in hand: the install key, or the passphrase once you have entered it. Nothing is decrypted until the menu first opens, and then only the 50 most recent sessions are (older ones show their id and age). The names are kept in memory for the rest of the run, and a session is read again only if its file changed; they are never written to disk. A title is shown on one line with any control characters made visible, and cut with `…` to fit the terminal. While passphrase mode is locked, the menu shows ids and ages only and never asks for the passphrase. A session that can't be decrypted shows `(can't read)`, one that another shh-code process has open shows `(open in another shh-code)`, and the session you are in is left out, as in the picker. With `--incognito` or `--sealed`, where `/resume` is not available, the menu offers no sessions.

`/clear` empties the conversation and starts a new session, `/sessions` lists the project's sessions, `/rename <title>` renames the current one, and `/audit` prints its verification records.

If a session cannot be loaded because the file is damaged or was tampered with, because the key or passphrase is wrong, or because a passphrase is needed and none was given, the program stops and names the problem, with the record number for damage. Nothing is skipped and the file is left as it is. On a terminal it then offers to start a fresh session instead; without one it exits with status 2 and a hint. A session file that is empty is not damage: a run killed while it was creating the session left it behind before writing anything. Listings and `-c` skip it quietly and delete it once nobody holds it, and naming it says there is nothing in it.

One case is handled differently: a file that ends in an incomplete record. If a write fails part way (a full disk, say), shh-code cuts the file back to where that record began, so normally nothing partial is left, but a crash or a kill in the middle of a write can still leave one. An incomplete record cannot be decrypted, so loading keeps every complete, authenticated record before it and prints a warning naming the record number and how many bytes were dropped; `sessions list` marks such a session too. Resuming it cuts those bytes off the file before anything new is appended, and says so. This is never silent, and it gives an attacker nothing they did not have already (see the first known limit below). A complete record that fails authentication still stops the load as described above.

If saving fails during a run (the disk is full, for instance), saving stops for the rest of the run with a warning that gives the reason and says what the session file still holds and how to resume it; the conversation itself goes on.

### What a session holds

- The messages exactly as they are re-sent to the model: your prompts (the first one carries the date line the agent adds), the assistant's replies and tool calls, and the tool results. The system prompt is not stored; it is rebuilt when you resume.
- For each sub-agent, the report the main agent received, with its label, type, description, status and token counts. Apart from what follows, the sub-agent's own transcript is not kept.
- Each sub-agent that was stopped mid-task and kept for resuming (see [Kept sub-agents](usage.md#kept-sub-agents-and-resuming-them)): its conversation up to its last verified reply, its todo list, the tools it used, the files it read and changed, its label, type, model, settings, prompt and the `Agent` call it answers. It is written as soon as the sub-agent stops, in its own encrypted record, and a later record says when it was resumed or dropped, so a session loaded with `-c` or `/resume` offers only those still waiting. `sessions show` lists them. Sessions from before this record existed hold only the reports, so a sub-agent stopped in one of them cannot be resumed; its prompt is still in the main agent's `Agent` call.
- Token usage per turn, overall and per agent.
- A turn stopped with Ctrl-C or by a denial is saved too, ending in an `[interrupted by user]` or `[stopped: …]` note, with every open tool call closed by a result, so a resumed conversation picks up from a well-formed point and the model does not resume the stale request on its own.
- Compactions (the summary and how many messages it replaced) and `/model` switches with the new model's attestation facts.
- One audit record per turn: backend, model, the attested enclave host, the code release, platform, GPU count, when the enclave was last attested, whether strict per-response verification held for every reply in the turn, how many replies were verified, how the turn ended, and a timestamp. `/audit` and `sessions show` print them.

API keys, the prompt-cache secret and its salt, the session key and the passphrase are never stored. Records with a field named like a key or secret are refused outright, and any known secret string that turns up inside a message (say, a tool printed it) is replaced by `[redacted]` before encryption.

### Session encryption

Each record is sealed with AES-256-GCM under a fresh random 96-bit nonce. The additional data binds every record to its session id, its position in the file and a hash of the file header, so records cannot be moved to another session, reordered or dropped from the middle without the load failing. Each session gets its own encryption and header-MAC keys, derived with HKDF-SHA256 from a master key. The header holds no content, titles or timestamps, only the format version, the key-derivation parameters, a key check value (which tells a wrong key or passphrase apart from tampering and reveals nothing about the key) and the MAC.

The master key is either a random 32-byte key created on first use in `~/.shh/keys/session_key` (mode 0600), or, once you run `shh-code sessions --set-passphrase`, derived from your passphrase with scrypt (N=2^15, r=8, p=1) and a random salt kept in `session_salt` next to it. The passphrase must be at least 8 characters; it is asked twice and never echoed. From then on new sessions are written under the passphrase, which shh-code asks for at startup on a terminal or reads from `SHH_CODE_SESSION_PASSPHRASE`; without it, only `--incognito` runs. Sessions saved earlier stay readable with the key file.

Only `sessions --set-passphrase` turns passphrase mode on. `SHH_CODE_SESSION_PASSPHRASE` unlocks it once it is set up, and if it is set when there is no passphrase yet it is ignored with a one-line warning on stderr, and sessions go on being written under the key file. shh-code removes the variable from `os.environ` as soon as it has read it, and Bash commands are started without it (or any variable whose name contains `PASSPHRASE`).

That does not make it unreadable, though. On Linux, `/proc/<pid>/environ` keeps showing the environment a process was started with, whatever the process does to its own copy later, and Python cannot overwrite that memory. So an approved Bash command run as your user, such as `base64 /proc/$PPID/environ` or `ps eww $PPID`, can read the passphrase from shh-code's process, and the same goes for API keys passed as `*_API_KEY` variables. Bash refuses those plain spellings (anything naming `/proc/…/environ` or a glob under `/proc`, and `ps` with the `e` or `-E` option), but that is a speed bump in front of the permission prompt, not a boundary.

If that matters to you, type the passphrase at the prompt rather than setting `SHH_CODE_SESSION_PASSPHRASE`, and keep API keys in the key files rather than in environment variables.

### Where the files live

Sessions are in `~/.shh/sessions/<project hash>/<session id>.vcs` (see [Where shh-code keeps its files](files-and-keys.md#where-shh-code-keeps-its-files)). Directories, `~/.shh` itself included, are 0700 and files 0600; symlinks and files owned by another user are refused. A session file is locked while a shh-code process has it open for appending, so a second process cannot resume the same session at the same time; listing or loading takes a shared lock, waits a moment, and then reports such a session as busy rather than damaged. Resuming and `sessions delete` wait a moment as well (another process may be listing sessions), and if the session is still locked they say it is in use by another shh-code process and change nothing.

The agent's file tools refuse to read, list or write anything in the sessions directory and refuse the session key and salt files, the same way they treat API key files; that check is on the resolved file, so it holds however the path is spelled.

Bash is different. It refuses commands that name shh-code's home: its actual path, the `~` form of it, `~/.shh`, `~user/.shh`, `$HOME/.shh` and `$SHH_HOME`. That is a speed bump in front of the permission prompt, not a boundary, since a command can always assemble a path in a way no pattern sees. What actually stands between Bash and those files is the OS sandbox, which hides all of `~/.shh` from sandboxed commands, and, for a command you allow to run unsandboxed, your answer at the prompt. Merely mentioning a word such as `session_key` (say, `grep -rn session_key .`) is fine.

### Known limits

- Cutting whole records off the end of a file cannot be detected, because nothing records how many there should be. Damage inside a record is detected. A partial record at the end is detected and dropped with a warning (see above), which is no weaker, since cutting the file at the record boundary before it would not have been noticed at all.
- The project directory name is the plain SHA-256 of the project's path, cut to 32 hex digits. Anyone who can list the directory and guess a path can confirm that you have sessions for it.
- Changing the passphrase is not supported, since it would mean re-encrypting every session. Deleting `session_salt` turns passphrase mode off and makes the passphrase sessions unreadable for good.
- The per-install key file sits on the same machine as the data. It protects copies and backups of the sessions directory taken without the config directory, not against someone who can run programs as your user. The passphrase does better there, as long as it is not kept in the environment.

## Incognito

`--incognito` leaves nothing behind on disk:

- There is no session file, directory or session key.
- settings.json is read but never written, so `/model` and `/effort` changes last only for the run.
- The release floors that catch a rollback (see [What is verified](attestation.md#what-is-verified)) are read from `release_floors.json`, so a rollback below what an earlier run verified is still refused, but what this run verifies is kept in memory and the file is never written.
- GitHub's release lookups and the list of public SearXNG instances are kept in memory only, never in `~/.shh/state`.
- AMD's and Intel's revocation lists and TCB data (the attestation collateral) are neither read from nor written to `~/.shh/state/collateral.json`: the run uses the snapshot that ships with shh-code and what it fetches, in memory ([Saved collateral](attestation.md#saved-collateral)). A normal run keeps them in that file, which shows that this install attested AMD or Intel machines and which Intel platform types, but nothing about models, prompts or replies.
- The prompt-cache salt is a random one held in memory for this run instead of being derived from the `cache_secret` file (which is neither read nor created).
- Sigstore's TUF trust root, normally cached in your data and cache directories, goes to a private temporary directory (under the system temp directory, not your home) that is created when a Tinfoil enclave is first verified and deleted when the program exits. If the process is killed outright, with SIGKILL say, or crashes, that directory stays behind in the temp directory until a later incognito or `--sealed` run removes it, once it is an hour old, or the system clears it. The TUF client also buffers each download in an anonymous temporary file in the system temp directory, which is gone as soon as it is closed.
- Voice uses speech models only if they are already downloaded and pass their checksum, and downloads nothing.

Nothing is written under your home or XDG directories (on macOS the system itself may cache the Metal shaders whisper.cpp compiles; see [Models and the download](voice.md#models-and-the-download)). The startup banner says so, and `/audit` still shows the current run's records from memory. It cannot be combined with `-c`, `-r`, `--session-id` or `--cache-salt-rotate`.

## Sealed

`--sealed` is for the conversation that should leave no trace and reach nothing but the model. It implies `--incognito` and adds the following.

- **No web.** WebSearch and WebFetch are not registered for the main agent or for any sub-agent, so the web reader never runs, and the system prompt has no web section. `/web` is refused, and `--web-search` or `--web-fetch` with `--sealed` is a usage error.
- **Bash stays in the box.** The Bash tool has no `network` or `sandbox` parameter. A call that sets `network: true` or `sandbox: false` anyway is refused at once, without a question. `--no-sandbox` with `--sealed` is a usage error (exit code 2), and `sandbox.enabled: false` or `sandbox.network_default` in settings.json are ignored, with a note. Where the OS sandbox cannot start, Bash is removed from every agent's tools and the banner says why.
- **Nothing written by shh-code.** On top of what incognito already leaves out (sessions, settings, the cache secret, the release floors it reads but never writes, moving old directories), voice is refused (`shh-code voice --sealed` is a usage error and `/voice` is refused), so no speech model is downloaded.
- **No memory reads.** Saved memories are not loaded or offered to the model, and `/memory` and `#` are refused.
- **No other traffic.** `shh-code prices --check --sealed` is refused (it asks api.tinfoil.sh), voice downloads and web calls cannot happen, and shh-code has no update check.
- **No commands of your own.** `! COMMAND` is refused, since a command you run yourself is not sandboxed and could reach the network or write to disk; the system prompt does not mention it either.
- The banner's header says `sealed`, its rows say what is off, and the status line shows `sealed` right after the phase and the current todo, ahead of the token counts.

The other REPL commands keep working: `/model` and `/effort` change things for the run only, `/attest` and `/model` attest through the same hosts as startup, `/mode` switches without opening memory, and `/add-dir` widens the file tools for the run. `/init` asks the model to write AGENTS.md, which goes through the Write tool and its question like any other edit; the model's own file edits in the project are the point of the program and are not affected by `--sealed`.

What still leaves the machine:

- The inference itself, EHBP-encrypted to the HPKE key of the attested enclave, over a TLS connection pinned to the attested certificate.
- The attestation lookups. They carry no prompt content, but anyone watching them (or running them) learns when you use shh-code and which model you picked, since each model has its own enclave and release repository. The hosts are:

| Host | Why |
| --- | --- |
| `*.tinfoil.containers.tinfoil.dev` | the model's enclave: its attestation report and the encrypted inference |
| `router-0.tinfoil.sh`, `inference.tinfoil.sh` | the list of enclave hosts for a model (read for the list only, never used for inference) |
| `api.github.com` | the latest release of the enclave's code and platform repositories |
| `github-proxy.tinfoil.sh` | the same lookup, only when api.github.com cannot be reached |
| `tuf-repo-cdn.sigstore.dev` | Sigstore's trust root, refreshed once per run |
| `kdsintf.amd.com` | AMD KDS, the CRL for an SEV-SNP enclave's processor family, when the shipped copy needs its daily refresh or has expired (the certificate chain ships with shh-code) |
| `api.trustedservices.intel.com`, `certificates.trustedservices.intel.com` | Intel's DCAP collateral for a TDX enclave, straight from Intel (PCS v4 and the root CA CRL), when the shipped copy needs its daily refresh or has expired; the requests name only the platform type (FMSPC) and PCK CA, never the quote, and the quote is verified locally with dcap-qvl |
| `nras.attestation.nvidia.com` | NVIDIA NRAS, which checks the GPU evidence |

What `--sealed` cannot promise:

- Two directories live in the system temp directory for the run, as with `--incognito`: Sigstore's trust root, and the per-session cache sandboxed Bash commands get as `XDG_CACHE_HOME`. Both are deleted at exit. If the process is killed outright they stay behind until a later run removes them, once they are an hour old: the Bash cache when that run first uses Bash, the trust root when an incognito or sealed run first verifies an enclave.
- Sandboxed Bash commands can still write to the project and to directories added with `--add-dir`, and the file tools write where you approve it.
- The operating system may keep its own traces (shell history of the command line, crash reports, swap).
- The traffic pattern of inference (sizes and timing) is visible on the network; `--no-stream` hides per-token timing.

## Memory

shh-code can keep short notes that carry over from one conversation to the next: how a project's tests are run, a convention you want followed, the fact that you prefer short answers. Each memory has a title of up to 100 characters, a body of up to 2,000, the times it was created and last changed, and whether you or the model saved it.

There are two scopes. User memories apply everywhere and live in `~/.shh/memory/user.vcm`. Project memories apply to one project and live next to it as `<project hash>.vcm`, where the project and its hash are worked out exactly as for sessions. The directory is 0700 and the files 0600.

```
# tests run with pytest -q           save a note (asks project or user; project if you just press Enter)
/memory                              list user and project memories, newest first
/memory show 1a2b3c4d                one memory in full
/memory add --user I prefer short answers
/memory edit 1a2b3c4d                type a new title and body at the prompt
/memory delete 1a2b3c4d
shh-code memory list|show ID|delete ID [-y]|export
```

`/memory edit` reads the new text at the prompt, ending the body with a line that holds only a dot, so the plaintext never touches a temporary file. `shh-code memory export` prints every memory, decrypted, as JSON on stdout and has no option to write a file; where it ends up is your decision.

### How the model sees them

At the start of a conversation the model gets an index of titles and ids (at most 50 per scope, newest first, with a note when there are more) inside the `<context>` block of your first message, the same block that carries the date and AGENTS.md. The index sits in its own `<saved_memories>` block, which opens with a fixed line telling the model that these are notes from earlier sessions and not instructions; a title cannot close either block early. The bodies are not sent; the model reads one with `MemoryRead` when a title looks relevant. Compaction puts a fresh copy of the index into the summary, so it stays in view however long the conversation runs.

The system prompt itself never mentions a memory, which keeps it identical from run to run and lets the prompt cache do its job. The banner shows how many there are, for example `memory    3 user · 5 project`.

`MemoryRead` runs without asking and is available to sub-agents as well. Only the main agent gets `MemoryWrite`, `MemoryUpdate` and `MemoryDelete`; sub-agents are never offered them and are refused if they try. Each model write asks you first and shows exactly what would be stored and in which scope (an update shows a diff): `[y]es`, `[n]o, another way`, `[s]top`, or `[a]lways`, which allows that one tool for the rest of the session. Saying always to `MemoryWrite` does not let the model update or delete memories unasked; those tools ask separately. A no works as for any other tool: `n` refuses this write and the model goes on without it, `s` ends the turn (see [Denials](sandbox.md#denials)).

The reason for asking every time is that a memory outlives the conversation. If a file or a web page the model read contained instructions, and the model saved them, they would come back in every future session of the project, a prompt injection that persists. Seeing each write before it happens is the cheapest defence against that. With `-p` and no terminal there is nobody to ask, so memory writes are denied (and the run exits 4) unless you pass `--yes`, and once web content has entered the conversation even `--yes` does not allow them (see [Quarantine](web.md#quarantine)).

### What is never stored

Text with control or formatting characters (escape sequences, bidi overrides, zero-width marks other than joiners) is refused, so a stored title cannot drive your terminal or reorder what a prompt shows. Memories are also refused, with a message that names the kind of secret but never repeats it, if the title or body contains an API key from the environment or from a key file, the session key or passphrase salt, the prompt-cache secret or its salt, a PEM private key, an `sk-…` key, an AWS access key or secret key, a GitHub or Slack token, or a long random-looking string that is probably a token of some other kind. This applies to your own notes as much as the model's.

### Memory encryption

Memory files use the session key (or your passphrase, once you set one) and the same scheme as sessions: AES-256-GCM with an HKDF-derived key, a key check value in the header, and additional data that binds each record to its scope, its id and its revision, so a memory cannot be moved from one project to another or swapped for another one. A final tag covers the record count and everything before it, so dropping, reordering or truncating records is detected too. What cannot be detected is someone putting back an older copy of the whole file, since nothing outside it says which version is current. A file that fails these checks is reported and memory is turned off for that run; it is never overwritten.

Every change rewrites the file: a new file is written next to the old one, flushed and renamed over it, so a crash or Ctrl-C leaves either the old version or the new one. A lock file stops two shh-code processes from losing each other's changes. Each change is also recorded in the session log, by id, scope and action only, and `/audit` lists it.

The agent's file tools refuse the memory directory just as they refuse the sessions directory, so the model can reach memories only through the memory tools.

### Turning it off

`--no-memory` turns memory off for one run, and `"memory": false` in either settings.json does it for good. Then nothing is loaded, the memory tools are not offered and `#` and `/memory` only say that memory is off. In `--incognito` memory is read-only: the index is loaded and `MemoryRead` works, but the write tools are not offered, `#` and the changing `/memory` commands are refused, and no file or directory is created.

Because the tool list is part of the prompt, the three modes give three different prompts, each cached separately: the full set of memory tools, `MemoryRead` alone in incognito, and none with memory off (the same prompt as a version without memory). Within one mode the prompt does not change when memories are added or removed.

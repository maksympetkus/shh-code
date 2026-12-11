# Files, data and API keys

Where shh-code keeps what it saves, and how it finds and guards API keys.

## Where shh-code keeps its files

Everything shh-code saves lives in one directory, `~/.shh`:

```
~/.shh/                         0700
  settings.json                 0600  your settings (see configuration.md)
  .settings.json.lock           0600  empty; locked while a save of settings.json is under way
  AGENTS.md SHH.md SHH.local.md       your user-level instructions, if you write any
  keys/                         0700
    session_key                 0600  encrypts saved sessions and memories
    session_salt                0600  only once a session passphrase is set up
    cache_secret                0600  derives the prompt-cache salt
    TINFOIL_API_KEY             0600  if you keep the API key in a file (optional)
  sessions/<project hash>/      0700  saved sessions, <session id>.vcs (0600)
  sessions/chat/                0700  chat-mode sessions
  memory/                       0700  user.vcm and <project hash>.vcm (0600)
  state/                        0700  release_floors.json (+ .lines.json): rollback floors (0600)
    github_cache.json           0600  GitHub's release replies, reused for 10 minutes
    collateral.json             0600  AMD's CRLs and Intel's DCAP collateral, reused within their signed windows
    searx-instances.json        0600  the public SearXNG list from searx.space, kept a day
    searx-good.json             0600  public SearXNG instances that answered searches
```

Set `SHH_HOME` to an absolute path to use another directory instead of `~/.shh`. It has to be a directory of its own: a relative path, `/`, your home directory or one of its parents is refused at startup with an error and exit code 2. Symlinks are resolved for that check.

The one thing shh-code keeps outside `~/.shh` is the voice models, which are a download cache rather than your data: they live in `~/.cache/shh-code/voice`, under `$XDG_CACHE_HOME` when that is set.

Each directory is created 0700 when something is first written there, `~/.shh` itself included, and every file is written 0600. Nothing is created up front, and an incognito run creates nothing at all. One thing lives outside `~/.shh` and is not shh-code's own: the Sigstore library keeps the trust root it downloads (public data, no secrets) in its own cache, `~/.local/share/sigstore-python` and `~/.cache/sigstore-python` on Linux and the matching Application Support and Caches folders on macOS; incognito and `--sealed` runs put it in a temporary directory instead.

### Backups

Keep `~/.shh/keys` out of anything shared or synced to a cloud: whoever has `session_key` (or `session_salt` and your passphrase) and a copy of `sessions/` can read your conversations, which is why the two are kept apart. But keep a private backup of `keys/` if you care about old sessions, because the sessions and memories cannot be opened without it: lose `session_key` (or, in passphrase mode, `session_salt`) and every session and memory written under it is unreadable for good. That is by design; there is no recovery key. Losing `cache_secret` only costs you a cold prompt cache.

### Out of the agent's reach

The agent's file tools refuse all of `~/.shh`, and `SHH_HOME` when it is set, for reading and for writing, and its cache directory. Bash commands that spell out `~/.shh`, `~user/.shh`, `$HOME/.shh` or `$SHH_HOME` are refused before you are asked, and under the OS sandbox the whole directory is hidden from Bash: bubblewrap mounts an empty read-only directory over it and the Seatbelt profile denies reads and writes below it, so `cat ~/.shh/keys/session_key` finds nothing even when the command builds the path in a way no pattern catches. The one reader that gets in is the instructions loader, and only for files at the top level of `~/.shh` (`SHH.md`, `AGENTS.md`, `SHH.local.md` and what they import from beside them), never anything in `keys/`, `sessions/`, `memory/` or `state/`. A project's own `.shh/SHH.md` is an ordinary project file and is not affected.

## API keys

Tinfoil needs `TINFOIL_API_KEY`. Any other `*_API_KEY` file is never read, and the file tools refuse to touch it. Sandboxed Bash cannot read such files either in the project, the directories above it and one level beside those (on macOS, anywhere), and it never sees the places in the list below; [What a command cannot see](sandbox.md#what-a-command-cannot-see) has the details. For a key named NAME the lookup order is, first hit wins:

1. the NAME environment variable;
2. `~/.shh/keys/NAME` (`$SHH_HOME/keys/NAME` when `SHH_HOME` is set), the place we recommend;
3. a file called NAME at the root of the source checkout the package runs from, only for an editable install (recognised by the `pyproject.toml` next to `src/`), a convenience for working on shh-code itself that never applies to an installed copy.

The current directory is deliberately not searched: the agent works there, and a key file lying in a project being edited should neither be picked up silently nor be the one that gets trusted.

The file holds the raw key on one line and has to be private to you (`chmod 600 <file>`): a key file that the group or other users can read or write is refused before it is read, with an error that names the file and the `chmod` that fixes it, the same rule the session key and cache secret follow.

Every `*_API_KEY` file, `*.key` and `.env` are gitignored. When no key is found, the error names the recommended place, `~/.shh/keys/NAME` (or `$SHH_HOME/keys/NAME`); no error ever echoes the key, and it never appears in log output or in excerpts of API error bodies.

### What the tools refuse

The agent's own tools keep away from keys as well. Read, Write, Edit and Grep refuse any file whose name ends in `_API_KEY` (in any case) or that resolves to one of the locations above, symlinks, hard links and differently cased spellings included, and Glob and Grep leave such files out of directory walks.

Bash refuses commands that mention an API key (see [Words a command may not mention](sandbox.md#words-a-command-may-not-mention)) and runs with the usual secret-holding variables removed from its environment: anything named like `*_API_KEY`, `*_KEY`, `*_TOKEN`, `*_SECRET`, `*_ACCESS_KEY*`, `*PASSWORD*`, `*PASSPHRASE*` (the session passphrase included), `*_PASS`, `*_PWD`, `*CREDENTIALS*`, `*_PRIVATE_KEY*`, `*_DSN` or `*DATABASE_URL*`, the `AWS_*_KEY*` pair and `AWS_SESSION_TOKEN`, and named ones such as `GITHUB_TOKEN`, `GH_TOKEN` and `HF_TOKEN`, matched without regard to case, plus any variable whose value is a URL with a user name or password in it. The list lives in one place, `SECRET_ENV_PATTERNS` in `keyfile.py`; `PATH`, `HOME`, the locale and the rest are passed on as they are.

A key passed as an environment variable is still visible in shh-code's own `/proc/<pid>/environ`, which removing it from the process's copy does not change, so Bash also refuses commands that read a process environment (see [Encryption](sessions-and-memory.md#session-encryption) under Sessions); that refusal is a speed bump, and the key files are the safer place for keys.

The same protections cover the prompt-cache secret described under the Tinfoil backend, the session key and passphrase salt, and the saved-sessions directory (see [Sessions](sessions-and-memory.md#sessions)), and every other tool that takes a path (LS, FileInfo, Diff, Data, MultiEdit, Git) refuses key files too.

The tools that read files (Read, Grep, Data, Diff, FileInfo, Edit, MultiEdit) only read regular files: FIFOs, devices and sockets are refused rather than waited on, and nothing under `/proc` or `/sys` is read, since `/proc/self/environ` would hand over the process environment. Read and Grep stop after 20 MB of one file and say so.

Finally, any key the process has loaded, every secret variable from that list in its environment at startup, and the cache secret and salt are replaced by `<redacted API key>` in whatever a tool returns, and by `<redacted>` in excerpts of API error bodies, so even a copy under another file name does not reach the model.

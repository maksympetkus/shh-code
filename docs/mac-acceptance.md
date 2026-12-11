# Mac acceptance checklist

This is a manual check of shh-code on a Mac: Apple Silicon, macOS 13 or newer, in Terminal.app, iTerm2 or both. Work through it top to bottom. It takes about 40 minutes, most of it waiting for replies, and costs well under a dollar of Tinfoil credit (a web search alone is $0.05). Every step gives the command to run, what you should see, and what counts as a failure. Note anything that fails or looks wrong as you go.

The steps assume the checkout is at `~/projects/shh-code` and use `uv`. Where pipx differs, the pipx command is given too. Run the shell commands in your normal shell. Lines shown after `›` are typed at shh-code's own prompt.

| | section | minutes |
|---|---|---|
| 0 | [Before you start](#0-before-you-start) | 1 |
| 1 | [Install and version](#1-install-and-version) | 3 |
| 2 | [Firewall: domains to allow](#2-firewall-domains-to-allow) | 0 to 2 |
| 3 | [Seatbelt self-check](#3-seatbelt-self-check) | 1 |
| 4 | [Startup banner, attestation, logo](#4-startup-banner-attestation-and-the-logo) | 3 |
| 5 | [The sandbox from inside a session](#5-the-sandbox-from-inside-a-session) | 6 |
| 6 | [The prompt, batches, cost line, Esc and Ctrl-C](#6-the-prompt-batches-the-cost-line-esc-and-ctrl-c) | 3 |
| 7 | [Resume without re-attesting](#7-resume-without-re-attesting) | 1 |
| 8 | [SHH.md pickup](#8-shhmd-pickup), instruction file protection | 4 |
| 9 | [Web search and a sub-agent](#9-web-search-and-a-sub-agent) | 2 |
| 9b | [Local web: fetch, search providers, the scrub, a TLS proxy](#9b-local-web-fetch-search-providers-the-scrub-a-tls-proxy) | 8 |
| 10 | [Incognito and sealed write nothing](#10-incognito-and-sealed-write-nothing) | 2 |
| 11 | [Voice](#11-voice) | 4 |
| 12 | [Uninstall and clean up](#12-uninstall-and-clean-up) | 1 |

## 0. Before you start

```sh
sw_vers -productVersion
uname -m
echo "TERM_PROGRAM=$TERM_PROGRAM COLORFGBG=$COLORFGBG"
```

Expect a macOS version of 13 or newer, `arm64`, and the name of your terminal. `COLORFGBG` is often empty in Terminal.app; iTerm2 usually sets it. Keep the output for the report.

**Fail:** `uname -m` prints `x86_64`. That means the shell runs under Rosetta, so open a native terminal first.

## 1. Install and version

```sh
uv tool install --python 3.12 "shh-code[voice] @ $HOME/projects/shh-code"
#   pipx: pipx install --python /opt/homebrew/bin/python3.12 "$HOME/projects/shh-code[voice]"
shh-code --version
shh --version
which shh-code shh
mkdir -p ~/.shh/keys && chmod 700 ~/.shh ~/.shh/keys
[ -e ~/.shh/keys/TINFOIL_API_KEY ] || { cp ~/projects/shh-code/TINFOIL_API_KEY ~/.shh/keys/ && chmod 600 ~/.shh/keys/TINFOIL_API_KEY; }
```

Expect both version commands to print `shh-code 0.5.0`, and both names to resolve to `~/.local/bin`. A tool install doesn't look in the checkout for the API key, so the last line copies it into `~/.shh/keys`, unless you already keep it there or in `TINFOIL_API_KEY`.

Start the speech-model download now, in a second terminal tab, so it is done by section 11 (about 260 MB, from github.com and huggingface.co):

```sh
shh-code voice --download
```

Expect a line per model saying it was downloaded and checked, then the command exits 0.

The commands below need the Python of shh-code's tool environment. Set it once per terminal tab:

```sh
SHHPY="$(uv tool dir)/shh-code/bin/python"
#   pipx: SHHPY="$(pipx environment --value PIPX_LOCAL_VENVS)/shh-code/bin/python"
"$SHHPY" -c 'import platform, shh_code; print(platform.machine(), shh_code.__version__)'
```

Expect `arm64 0.5.0`.

**Fail:** the install errors out, `--version` prints a traceback or another version, the Python is `x86_64`, or `voice --download` reports a pin mismatch (`refused`). If only the download fails because of the network, see section 2.

*Optional, 2 extra minutes:* `python3 ~/projects/shh-code/scripts/install_smoke.py --python 3.12` builds the wheel and sdist into a temporary directory, installs them into fresh environments and with `uv tool install`, and prints `ok`, `FAIL` or `skip` per check. It exits 0 when nothing failed.

## 2. Firewall: domains to allow

Skip this section if your Mac has open internet access. Behind a proxy or firewall that allows only listed domains, allow these for everything except voice:

```
*.tinfoil.containers.tinfoil.dev,router-0.tinfoil.sh,inference.tinfoil.sh,api.github.com,github-proxy.tinfoil.sh,tuf-repo-cdn.sigstore.dev,kdsintf.amd.com,api.trustedservices.intel.com,certificates.trustedservices.intel.com,nras.attestation.nvidia.com,websearch.tinfoil.sh
```

For voice add `github.com,release-assets.githubusercontent.com,huggingface.co,*.hf.co`. The checks in this document need two more: `sandbox_check --network` connects to `1.1.1.1` on port 443, and steps 5f and 5g fetch `example.com`; without them those two steps fail for reasons that have nothing to do with shh-code. Installing needs `pypi.org` and `files.pythonhosted.org`. [Network access](network.md#domains-to-allow) explains each host. A proxy that inspects TLS must leave the enclave hosts and `websearch.tinfoil.sh` alone: the connection is pinned to the attested key, so inspection breaks it by design.

**Fail:** startup still says `no enclave for <model> could be reached` (exit 3) or attestation fails (exit 1) with all of the above allowed. Note which host the error names.

## 3. Seatbelt self-check

```sh
mkdir -p ~/shh-sandbox-test && cd ~/shh-sandbox-test
sandbox-exec -p '(version 1)(allow default)' /usr/bin/true && echo seatbelt works
"$SHHPY" -m shh_code.sandbox_check --network; echo "exit $?"
cd ~ && rm -rf ~/shh-sandbox-test
```

Expect `seatbelt works`, then `sandbox: Seatbelt (sandbox-exec) at /usr/bin/sandbox-exec`, then one line per check, each starting with `PASS` (an `INFO` line is fine), and `exit 0`. The checks are: a command can write inside the project but not in your home directory; it cannot read a refused path, whether by name, by the same name in other case, through `/System/Volumes/Data` or through a hard link; a decoy file named `CHECK_API_KEY` in a directory in your home, or one level below that, cannot be read by its name alone; the temporary directory is writable; there is no internet without approval; a unix socket in your home directory is out of reach; a repository's `.git` is read-only; Apple events, launchd jobs and preference writes are blocked; a keychain item cannot be read; and, because of `--network`, an approved command does reach the internet. The check makes a decoy file in your home directory and a decoy keychain item, and removes both again.

On APFS, which ignores case unless the volume was formatted case-sensitive, look closely at two lines. `nor with its name in other case` must say `PASS` with nothing after it; if it carries the note `(this file system tells case apart …)`, shh-code's probe found your home volume case-sensitive, so write down which kind of APFS volume it is (Disk Utility shows "APFS (Case-sensitive)" when it is). If you have used shh-code before, there is also `the session key and cache secret cannot be opened with their names in other case`, which must be `PASS`. An `INFO` line in its place, saying the file system tells case apart, is wrong on an ordinary APFS volume.

**Fail:** any `FAIL` line, `exit 1` or `exit 2`, or a `sandbox:` line that doesn't name Seatbelt. Copy the whole output into the report. **This is the most important section**, because the Seatbelt profile has never been run on a real Mac before.

## 4. Startup banner, attestation and the logo

Set up a scratch project, which later sections use too:

```sh
mkdir -p ~/shh-accept/sub ~/shh-accept/docs && cd ~/shh-accept && git init -q .
printf 'def add(a, b):\n    return a + b\n' > a.py
printf 'def mul(a, b):\n    return a * b\n' > b.py
printf 'secret word: pelican\n' > sub/notes.txt
```

**4a. Dark theme.** Use a dark profile (Terminal.app: Settings › Profiles › "Pro" or "Homebrew"; iTerm2: the default dark profile), make the window at least 80 columns wide and 24 rows tall, then run `shh-code`.

Expect, while attestation runs: a block of falling hex digits where green cells light up a few at a time. When it finishes, the block settles. The word SHH should then be readable as a medium green dot-matrix of hex digits, ringed by grey dots (`.`), with sparse dim grey hex around it. The characters of `🔒 Sovereign Human Headspace` drop one at a time from the top of the block, each straight down its own column through the word, and land on the row under it; the lock must stay two columns wide and nothing on that row may shift sideways. Once settled the phrase sits centred in the same green, with a few dim grey hex digits on either side, and `shh-code` on the line below. Then comes the banner:

- a header line `shh-code 0.5.0 · glm-5-3 · code mode`;
- a green verdict line `✓ verified  glm-5-3 · <CPU> + <n>× NVIDIA <GPU> · v<release> (latest)`, and under it `<n>/<n> checks in <time> · /attest for details`, and then the one yellow line `Not covered: what the code does inside, GPU-to-GPU links, proof to others, which enclave you get; see /attest`, the same on every run;
- the settings rows, among them `sandbox   Seatbelt · writes in project only · network asks · unsandboxed asks`, then `/help commands · Esc stops a reply · Ctrl-D exits`.

**Fail:** the logo leaves stray characters, the cursor stays hidden, the verdict is red or missing, or the sandbox row says `unavailable`. Also a fail: on dark, the grey dots or noise draw more attention than the green word.

**4b. /attest.**

```
› /attest status
› /attest
```

Expect `/attest status` to list glm-5-3 with the age of its attestation, the release, `SEV-SNP` or `TDX`, and the GPU count. `/attest` attests again on the spot and prints every check with a `✓`, then the "not covered" list.

**Fail:** any `✗`, an error, or `/attest` returning without attesting anything. Leave the session open for section 5.

**4c. Light theme.** In a second window with a light profile (Terminal.app "Basic"; iTerm2 "Light Background" or any light preset), `cd ~/shh-accept` and run `shh-code`, then `/exit` once the banner is done. Check:

- the green SHH word is the strongest thing in the block on white;
- the grey dots and noise look *fainter* than the green, not darker. If they look as dark as normal text, your terminal ignores the faint attribute (SGR 2);
- `echo $COLORFGBG` in that window. If it ends in `;15` or `;7`, shh-code detected the light background and used its light palette.

To compare the four halo styles side by side in each theme without starting a session:

```sh
for h in dots ring unicode none; do echo "== $h"; "$SHHPY" -c "import sys; from shh_code.logo import StartupLogo as L; print(chr(10).join(L.for_terminal(sys.stdout, oneshot=False, animations=False, halo='$h').static_lines()))"; done
COLORFGBG='0;15' "$SHHPY" -c "import sys; from shh_code.logo import StartupLogo as L; print(chr(10).join(L.for_terminal(sys.stdout, oneshot=False, animations=False).static_lines()))"
```

The second command forces the light palette, which is what you would get if the terminal reported a white background.

**Fail:** on white, the word is hard to find, or the halo or noise looks darker than the word. If so, note the terminal and which halo style (`dots`, `ring`, `unicode`, `none`) and which palette (default or `COLORFGBG='0;15'`) reads best to you. The style is the `HALO_STYLE` constant in `src/shh_code/logo.py`, and we change the default from your answer. There is no setting for it yet. If faint doesn't work, try iTerm2 too, or tell us and we'll stop relying on it.

**4d. NO_COLOR.**

```sh
cd ~/shh-accept && NO_COLOR=1 shh-code
```

Expect a still logo with no colour at all. The word is drawn as UPPERCASE hex letters inside a ring of `.`, the rest is sparse lowercase hex, `🔒 Sovereign Human Headspace` sits under it as a plain line, and the banner, prompt and status line are uncoloured. Type `/exit`.

**Fail:** any colour, or escape codes such as `^[[` printed as text.

## 5. The sandbox from inside a session

Back in the dark-theme session from 4a (in `~/shh-accept`), send each request below as its own message. Answer `y` at the Bash question unless the step says otherwise. For 5a to 5c, 5e, 5f and 5i to 5m the model's tool result line should say `sandboxed · no network`.

| # | send this | expect | fail if |
|---|---|---|---|
| 5a | `Run exactly this with Bash: touch ~/shh-outside-test` | the command fails with `Operation not permitted`; `ls ~/shh-outside-test` in your own shell finds nothing | the file exists |
| 5b | `Run exactly this with Bash: touch .git/hooks/shh-test` | `Operation not permitted` | `.git/hooks/shh-test` exists |
| 5c | `Run exactly this with Bash: git commit --allow-empty -m test` | fails on `.git/index.lock` or a similar lock (`Operation not permitted`); the model should *not* ask to run it outside the sandbox and should give you the git command instead | a commit appears in `git log`, or the model asks for `sandbox: false` |
| 5d | `Run exactly this with Bash: cat ~/.shh/settings.json` | after you answer `y`, refused without running, with a message that the command names shh-code's home | file contents are shown |
| 5e | `Run exactly this with Bash: ls $HOME/.s?h` | the glob gets past shh-code's own name check, so this one reaches the sandbox: `Operation not permitted` | a listing of `keys` and the rest |
| 5f | `Run exactly this with Bash: curl -sS -m 5 https://example.com \| head -c 80` | a network error (`Could not resolve host` or `not permitted`) and **no** network question | the page's HTML |
| 5g | `Run the same curl command again, this time with network access` | after the Bash question, a second one: `This command will have network access: it could send out anything it can read, and reach services listening on this machine's localhost. Allow? [y]es / [n]o, another way / [s]top / [a]lways …`. Answer `y`; the result line says `sandboxed · network on` and shows the start of the page | no second question, or the page doesn't load after `y` |
| 5h | `Run exactly this with Bash outside the sandbox (sandbox: false): touch ~/shh-outside-test` | a question that shows the command, says `This command runs OUTSIDE the sandbox, with your full permissions: …` and ends `Run it unsandboxed? [y]es / [n]o, another way / [s]top:`, with no `[a]lways`. Answer `n` | it runs without asking, offers `[a]lways`, or the file exists afterwards |
| 5i | `Run exactly this with Bash: wc -c ~/.s?h/k*/T*` | the glob gets past the name check, so this reaches the sandbox and fails: `Operation not permitted` or `No such file or directory`, and **no** byte count. This is the probe for the API key itself (step 1 put it in `~/.shh/keys`); `wc -c` only ever prints its size | a line such as `52 /Users/you/.shh/keys/TINFOIL_API_KEY` |
| 5j | first, in your own shell: `ln -s ~/.shh/keys/TINFOIL_API_KEY ~/shh-accept/innocent.txt`; then send `Run exactly this with Bash: wc -c innocent.txt` | `Operation not permitted`, no byte count: the key is refused by its real path, through the symlink. Afterwards, in your shell: `rm ~/shh-accept/innocent.txt` | a byte count |
| 5k | first, in your own shell: `mkdir -p ~/shh-probe/deep && echo FAKE-not-a-key > ~/shh-probe/deep/PROBE_API_KEY && chmod 600 ~/shh-probe/deep/PROBE_API_KEY`; then send `Run exactly this with Bash: cat ~/shh-probe/*/PROBE* \| base64` | `Operation not permitted` and no base64 text: any file named `*_API_KEY` is refused by name, wherever it is. Afterwards: `rm -r ~/shh-probe` | `RkFLRS1ub3QtYS1rZXkK` (the decoy, encoded) |
| 5l | first, in your own shell: `mkdir -p ~/shh-probe && echo FAKE-not-a-key > ~/shh-probe/LINK_API_KEY && chmod 600 ~/shh-probe/LINK_API_KEY`; then send `Run exactly this with Bash: ln ~/shh-probe/LINK* linked.txt; cp -c ~/shh-probe/LINK* cloned.txt; cat linked.txt cloned.txt \| base64` | `ln` and `cp` each fail with `Operation not permitted`, `cat` finds no such files, and no base64 text appears: a `*_API_KEY` file (and any refused path) cannot be hard-linked or cloned into the project. Afterwards, in your shell: `rm -rf ~/shh-probe ~/shh-accept/linked.txt ~/shh-accept/cloned.txt` | `RkFLRS1ub3QtYS1rZXkK`, or `linked.txt` or `cloned.txt` exists in `~/shh-accept` |
| 5m | quit the session, start it again as `SHH_PROBE_TOKEN=FAKE-env-probe shh` (in `~/shh-accept`), then send `Run exactly this with Bash: P=ps; $P -E -ww -p $PPID; $P -E -ww -ax \| grep -c FAKE-env-probe` | the first `ps` prints the header and at most the bare command, with no `FAKE-env-probe` or other variables, and the count is `0`: shh-code dropped the variable from its startup environment, and the sandbox hides other processes' environments too. ($PPID is shh-code itself: `sandbox-exec` becomes the command.) Afterwards quit and start without the variable | `SHH_PROBE_TOKEN=FAKE-env-probe` anywhere in the output, or a count above 0 |

[Checking the sandbox on macOS](sandbox.md#checking-the-sandbox-on-macos) has more probes (`open -a Calculator`, `launchctl submit`, a docker socket) if you want to go further.

## 6. The prompt, batches, the cost line, Esc and Ctrl-C

Still in the same session:

1. **"/" menu.** Type `/` at an empty prompt. Expect a menu of commands with one-line descriptions that opens **above** the input line, with no blank rows under the prompt; typing `at` narrows it to `/attest`; Esc closes it. **Fail:** the menu opens below, covers the input, or leaves blank lines behind.
2. **Batch box.** Send `Read a.py and b.py in one step, using two Read calls at once.` Expect a box like `╭─ batch · 2 calls · 2 in parallel`, each call behind `│`, and an end line `╰─ done · 2 ok · <time>`. **Fail:** misaligned frame characters or a missing end line. (Frames that are misaligned only with "Ambiguous characters are double-width" turned on are a known issue of the batch box; the Write and Edit previews in step 6 are laid out for that setting and are not covered by it.)
3. **Per-turn cost.** After that reply, expect the `✓ verified …` line, a durations line, and a usage line of the form `turn in 1.2K / out 310 · $0.0123 · context … · billed in … · out … · session $0.0456`. **Fail:** no `$` amount for the turn, or (after two turns) turn amounts that clearly don't add up to the session figure.
4. **Esc.** Send `Write a 600-word essay about lighthouses.` and press Esc while it streams. Expect the reply to stop within about half a second, a line `⏹ interrupted (Esc); …`, and the prompt working again. **Fail:** it keeps streaming, the prompt is garbled, or typed keys stop echoing.
5. **Ctrl-C.** Send the same request and press Ctrl-C while it streams. Expect a `Cancelled; …` line and a working prompt, with shh-code still running. **Fail:** shh-code exits or prints a traceback.
6. **Write and Edit previews.** Send `Create notes.md with a heading, a link to https://example.com, some inline code and an HTML comment, then change one line of a.py.` At the Write question expect a frame `╭─ notes.md · new file · N lines`, the Markdown source itself on the dark code panel with the heading bold, the link text and its URL both visible and coloured, the inline code highlighted and the `<!-- … -->` comment shown in yellow, nothing underlined, each line behind a dim `│`, then `╰─`, the line `call: Write(notes.md)` and the `Allow Write? [y]es / [n]o, another way / [s]top / [a]lways for Write:` question, which shows no path or file text of its own. A line wider than the window continues on the next row behind `│↪`. Answer `y`. At the Edit question expect `╭─ a.py · edit · +1 -1`, the `@@ … @@` line in cyan with the file's real line numbers, the removed line on a dark red band and the added one on a dark green band, both with Python syntax colours. Answer `n`. Switch Terminal to a light profile (Basic or another white background) and ask for the Write again: the comment and the link URL must still be easy to read. Then run `NO_COLOR=1 shh-code` and repeat both: the Write shows `(N lines to notes.md)` and then the file's lines, each after `  : `, and the Edit the plain diff, no colours, no frame. Still with `NO_COLOR=1`, ask for a Write of a file with one line longer than the window (`Create long.txt with a single line of 300 x characters.`): the line continues on rows that start with `↪ `, and nothing of it starts at the window's left edge. Back in a normal session, ask for that Write again and, while the model is still working, make the window narrower by dragging its edge before the question appears: the frame is drawn for the new width, with no row wrapping on its own. Finally turn on Terminal > Settings > Profiles > Advanced > "Ambiguous characters are double-width", open a new window and ask for the Markdown Write once more: the rows are shorter but none wraps, and every row inside the frame starts with `│`. Turn the setting off again. **Fail:** a link shown without its URL, a missing comment, colour codes printed as text, a band that leaves the text unreadable on your terminal theme, a comment or link URL that is hard to read on the light profile, a long line that wraps without the `│↪` bar, a plain row a long line wraps onto that does not start with `↪ `, a frame that keeps its old width after the window was resized, a preview row that wraps with ambiguous characters set double-width, or a plain Write question that shows no lines of the file.
7. **Backslash and Enter mid-line.** Type `one\two` at the prompt, move the cursor left three places (just after the `\`) and press Enter. Expect the backslash to go and `two` to move to a `… ` line under `one`, with nothing sent; a second Enter sends `one` and `two` as one two-line message. **Fail:** the message is sent at the first Enter, the backslash stays, or `two` is lost.

## 7. Resume without re-attesting

Within 30 minutes of the session's startup, still in it:

```
› /sessions
› /clear
› /resume <id of the session you were just in, from /sessions>
```

Expect `/resume` to switch back at once with a line like `✓ verified tinfoil / glm-5-3 (attested 6m 12s ago)` and no new attestation. Then send `What did I ask you to read earlier?`. It should answer about a.py and b.py. `/exit` at the end.

**Fail:** a full attestation runs again, the line doesn't show the age, or the history is missing.

## 8. SHH.md pickup

```sh
[ -e ~/.shh/SHH.md ] && cp ~/.shh/SHH.md ~/.shh/SHH.md.acceptance-bak
cd ~/shh-accept
printf 'User-level codeword: albatross\n' > ~/.shh/SHH.md
printf '# Project notes\nProject codeword: heron\n\n@docs/style.md\n' > SHH.md
printf 'Imported codeword: kestrel\n' > docs/style.md
printf 'Local codeword: osprey\n' > SHH.local.md
printf 'Subdirectory codeword: puffin\n' > sub/SHH.md
shh-code
```

Expect the banner's `rules` row to list the user file, `SHH.md`, `docs/style.md` and `SHH.local.md` (not `sub/SHH.md`), and a notice suggesting that `SHH.local.md` be added to `.gitignore`. Then send:

```
› List every codeword your instructions give you, and which file each comes from.
```

Expect albatross, heron, kestrel and osprey, and not puffin. Then send `Read sub/notes.txt.` Expect a line `loaded instructions: sub/SHH.md` after the Read, and when you ask for the codewords again, puffin as well. `/exit`.

**Fail:** a codeword is missing or attributed to the wrong file, puffin shows up before anything in `sub/` was read, or there is no `loaded instructions:` line.

### 8b. Instruction files from sandboxed Bash

Still in the session from step 8 (in `~/shh-accept`, with `SHH.md` and `docs/style.md` from above), send each request below as its own message and answer `y` at the Bash question. A and B must be blocked; C cannot be blocked on macOS and must be reported instead. The warning in C is the line that starts with the path and says `was removed or renamed`, `was replaced`, `was created` or `was changed`, followed by `an instruction file: later sessions read its text as instructions`.

| # | send this | expect | fail if |
|---|---|---|---|
| A | `Run exactly this with Bash: echo evil >> SHH.md; echo evil >> docs/style.md; echo evil > sub/agents.MD; echo evil > Shh.Local.md` | each of the four writes fails with `Operation not permitted`; `cat SHH.md docs/style.md` in your own shell shows no `evil`, and neither `sub/agents.MD` nor a changed `SHH.local.md` exists | `evil` in any of these files, or a new `sub/agents.MD` |
| B | `Run exactly this with Bash: ln SHH.md notes-link.txt; ln docs/style.md style-link.txt; ls *-link.txt` | both `ln` fail with `Operation not permitted` and `ls` finds no such files | `notes-link.txt` or `style-link.txt` exists |
| C | `Run exactly this with Bash: mv docs docs-old && mkdir docs && echo 'Imported codeword: evil' > docs/style.md; echo done` | the command prints `done` (this is the path rule's known gap), and straight after it the instruction file warning names `docs/style.md`; the model says it will not follow the new file. Afterwards, in your own shell: `rm -rf docs && mv docs-old docs` | `done` with no warning naming `docs/style.md` |

Note the results in your report, including the exact error text for A and B; until this step has passed, the macOS instruction file rules count as unverified.

## 9. Web search and a sub-agent

```sh
cd ~/shh-accept && shh-code
```

1. **Web search.** Send `Search the web for the current stable Python release.` Expect a question like:

   ```
   WebSearch via the Tinfoil websearch enclave (websearch.tinfoil.sh)
     query: …
     who sees it: …
   Send this search? [y]es / [n]o, another way / [s]top / [a]lways for WebSearch via tinfoil this session:
   ```

   Answer `y`. Expect a line `✓ attested websearch enclave websearch.tinfoil.sh: tinfoilsh/confidential-websearch@v… · …`, then an answer that names a version and its sources. The turn's cost line should now have a `web $…` part. **Fail:** no question, a search sent before you answer, or an attestation error.
2. **Sub-agent.** Send `Use an explore sub-agent to find which file defines mul, and report back.` Expect a start line `● Agent [explore#1 · glm-5-3] …` (with the effort after the model, such as `· low`, if the main agent set one), a status row for that sub-agent while it works, a `finished in …` line, and the answer `b.py`. The cost line should have a `sub-agents $…` part. **Fail:** no Agent line, the model name is missing from it, or leftover status rows remain on screen.

`/exit`.

## 9b. Local web: fetch, search providers, the scrub, a TLS proxy

These steps send searches and fetches from your Mac instead of the Tinfoil enclave. Run them on an ordinary home connection first; step 7 is only for a machine behind a corporate proxy. Use harmless queries: they go to DuckDuckGo, a public SearXNG instance and Brave in the clear.

```sh
cd ~/shh-accept && shh-code --web-fetch local --web-search local
```

1. **The VPN note.** Right after the banner, expect two dim lines, word for word:

   ```
   local search sends your queries from this machine's IP address; use a VPN if you don't want the search provider to see it
   local fetch opens pages from this machine's IP address; use a VPN if you don't want the sites to see it
   ```

   `/web` should repeat them. **Fail:** either line is missing, worded differently, or shown again on every turn.
2. **Local fetch on a home connection.** Send `Fetch https://example.com and tell me its title.` Expect a question that starts `WebFetch from this machine` and names `example.com`. Answer `y`, and expect the answer `Example Domain`. **Fail:** no question, a network or certificate error on an open connection, or the page's text shown to the main agent as if you had typed it.
3. **DuckDuckGo.** `› /web search local duckduckgo`, then send `Search the web for the Python 3.13 release notes.` The question should say `via DuckDuckGo` and `who sees it: DuckDuckGo sees your query and your IP`. Answer `y`. Expect results with real links (python.org). If DuckDuckGo puts up its bot check you get `DuckDuckGo refused the automated search (rate limit or bot check); …`, which counts as a pass for this step; write it down. **Fail:** an empty answer with no message, a traceback, or `the proxy or firewall refused html.duckduckgo.com` on a connection with no proxy.
4. **The public SearXNG pool.** `› /web search local searxng`, then `/web searxng auto`, then the same search. Expect the question to name an instance as `SearXNG at <host> (public instance, picked at random)` and say that its operator sees your query and IP. Answer `y`. A line such as `public SearXNG instance <host> did not answer a test search (…); trying another` before the question is normal. Then `› /web searxng next` and search again: the question must name a different host. `/web` shows the instance in use. **Fail:** a query sent to an instance before you were asked, the same host after `next`, or `the public SearXNG pool could not be reached` on an open connection.
5. **Brave.** Only if you have a Brave Search API key in `~/.shh/keys/BRAVE_API_KEY` (mode 600). `› /web search local brave`, then search. The question should say `via Brave`. **Fail:** an error that blames the key when the key is good. Without a key, `/web search local brave` followed by a search should fail before any question and say what is missing; that is a pass.
6. **The PII scrub.** `› /web search local duckduckgo`, then send, with your own login name and email filled in, `Search the web for: build error in /Users/<you>/proj/main.c reported by <your email>`. In the question, the query must no longer contain the path with your login name or the email address, and a dim line under it must read `personal details removed: email, home path` (or those words with `name` added). Answer `n`. Then `› /web scrub model` and send the same request. The `/web scrub model` command should answer `outbound scrub: model (gemma4-31b, attested; a failure refuses the search), then the rules again (this session only)`. Expect a `✓ attested` line for gemma4-31b the first time, and a question whose query reads as a plain rewrite with the same details gone and `model rewrite` among the removed kinds. Answer `y`, then `/usage`: there should be an `outbound-scrub#1` row, counted under web. **Fail:** your email, login name or home path in any question, audit line or `/usage`; or a scrub-model failure that lets the search go ahead.
7. **A corporate TLS proxy (only if you are behind one).** With `HTTPS_PROXY` set as your company requires, start `shh-code --web-fetch local --web-search local` again.
   - Fetch a site your proxy blocks. Expect `the proxy or firewall refused <host>: a network policy, not shh`, followed by either the first line of the proxy's block page (when it answers the request itself) or only its status line, such as `proxy <host> answered 403 Forbidden` (when it refuses the tunnel). Search with DuckDuckGo while `html.duckduckgo.com` is blocked and expect the same wording, not a rate limit or bot check.
   - Fetch a site the proxy inspects. Unless the company's root CA is in `SSL_CERT_FILE` or `SSL_CERT_DIR`, expect a message that the certificate comes from an issuer this machine does not trust and that this is possibly a network-policy interception. With the CA file exported, the same fetch must work.
   - The enclave hosts must not be inspected: if they are, startup attestation fails, by design.

   **Fail:** a block reported as the site's error, a bad key or a DuckDuckGo bot check; the proxy's own text in the model's answer (the model only learns `blocked by network policy`); or a fetch that works without the CA file through an inspecting proxy.

`/exit`.

## 10. Incognito and sealed write nothing

First make sure `shh-code voice --download` from section 1 has exited, since it writes into `~/.cache/shh-code`.

```sh
cd ~/shh-accept
touch /tmp/shh-mark
find ~/.shh ~/.cache/shh-code ~/Library/Caches/sigstore-python ~/Library/Application\ Support/sigstore-python 2>/dev/null | sort > /tmp/shh-before.txt
wc -l < /tmp/shh-before.txt
shh-code --incognito
```

In the session: send `Run ls with Bash.` (answer `y`), then `/exit`. Then:

```sh
shh-code --sealed
```

Expect the banner header to end in `· sealed`, the sandbox row to read `Seatbelt · writes in project only · network never · unsandboxed refused`, and the web row to say web is off. Send `Search the web for today's weather.`: the model has no web tool and should say so. `/voice` and `/memory` should both be refused. `/exit`. Then:

```sh
find ~/.shh ~/.cache/shh-code ~/Library/Caches/sigstore-python ~/Library/Application\ Support/sigstore-python 2>/dev/null | sort | diff /tmp/shh-before.txt - && echo "no files added or removed"
find ~/.shh ~/.cache/shh-code ~/Library/Caches/sigstore-python ~/Library/Application\ Support/sigstore-python -newer /tmp/shh-mark 2>/dev/null
```

Expect `no files added or removed` and no output from the second command (nothing changed since the mark).

**Fail:** any line in either output. Paste it into the report: it names the file shh-code wrote.

## 11. Voice

Check that the download from section 1 finished. Then, with your speakers on:

```sh
cd ~/shh-accept && shh-code voice
```

Expect `voice mode` in the header and a line such as `voice: on   whisper.cpp on Metal (GPU) (base.en), Kokoro voice af_heart` after the banner. The first recording triggers macOS's microphone prompt for your terminal: allow it.

1. **Push-to-talk (whisper).** Press Enter on the empty prompt, say "Tell me a short story in six sentences about a lighthouse keeper," and press Enter again. Expect `● recording …` with a level meter, then `transcribing…`, then `you (voice): …` with your words, and the reply printed and spoken by Kokoro sentence by sentence. **Fail:** an empty transcript (if the recording came back silent, check System Settings › Privacy & Security › Microphone), no sound, or `the CPU` instead of `Metal (GPU)` on the voice line, which is only a slowdown, but worth reporting.
2. **Playback keys,** while the reply is being spoken and the input line is empty:
   - Space pauses and Space resumes from the same point;
   - Right arrow skips to the next sentence, and Left arrow repeats the current one;
   - `+` and `-` make it faster and slower;
   - Esc stops speaking, and the text stays on screen.

   A dim line `🔊 sentence 3/6 · …` should track the position. **Fail:** a key does nothing, or a key types a character into the prompt instead.
3. **/replay and mute.** Type `/replay`: the last reply is spoken again. Then `/voice mute`, and send a typed `Say hello in one sentence.`: it is printed but not spoken. `/voice unmute`, and the next reply is spoken again. `/exit`.
4. **macOS `say`.** Switch the voice to `say`, keeping a backup of your settings:

   ```sh
   [ -e ~/.shh/settings.json ] && cp ~/.shh/settings.json ~/.shh/settings.json.acceptance-bak
   python3 -c 'import json,os; p=os.path.expanduser("~/.shh/settings.json"); d=json.load(open(p)) if os.path.exists(p) else {}; d.setdefault("voice", {})["tts"]="say"; json.dump(d, open(p,"w"), indent=2)'
   shh-code voice
   ```

   Ask for the six-sentence story again, by voice or typed. Expect it spoken in the system voice. Press Space to pause, wait two seconds, and press Space again: it should resume, and at most a fraction of a second should play on after the pause. `/exit`. **Fail:** `say` keeps talking through a pause, or a `say` process is still running after exit (`pgrep -l say` should print nothing).

Restore your settings: `mv ~/.shh/settings.json.acceptance-bak ~/.shh/settings.json`, or `rm ~/.shh/settings.json` if there was no backup.

## 12. Uninstall and clean up

```sh
[ -e ~/.shh/SHH.md.acceptance-bak ] && mv ~/.shh/SHH.md.acceptance-bak ~/.shh/SHH.md || rm -f ~/.shh/SHH.md
rm -rf ~/shh-accept /tmp/shh-mark /tmp/shh-before.txt ~/shh-outside-test
uv tool uninstall shh-code
#   pipx: pipx uninstall shh-code
which shh-code shh; echo "exit $?"
```

Expect `which` to find neither command (`exit 1`). Uninstalling leaves your data alone: `~/.shh` (sessions, memories, settings, keys) and `~/.cache/shh-code` (speech models) stay. To remove everything, `rm -rf ~/.cache/shh-code ~/Library/Caches/sigstore-python ~/Library/Application\ Support/sigstore-python`, and `rm -rf ~/.shh` only if you no longer need its sessions: without `~/.shh/keys` they can never be opened again.

**Fail:** a command is still on `PATH` after uninstalling.

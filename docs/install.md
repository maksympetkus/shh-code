# Installing shh-code

How to install shh-code as a command or from a checkout, and the notes for macOS. The short version is in the [README](../README.md#install).

## Requirements

Python 3.11 or newer. Dependencies: httpx and httpcore, cryptography, pycryptodome (keccak), dcap-qvl (Intel quote verification), pyhpke (EHBP), sigstore (release provenance), rich (Markdown rendering) and prompt_toolkit (the `›` prompt). Voice mode needs the optional `voice` extra on top, which adds pywhispercpp, kokoro-onnx (with onnxruntime, phonemizer and espeakng-loader), piper-tts, sounddevice and numpy (see [Voice](voice.md)); nothing else in the program imports them.

## As a command, with uv or pipx

To use shh-code rather than work on it, install it as a tool: uv and pipx each give it a virtual environment of its own and put the commands on your `PATH` (uv in `~/.local/bin`, pipx too by default). shh-code is **not published on PyPI yet**, so `uv tool install shh-code` and `pipx install shh-code` do not work; install from GitHub, a checkout or a built wheel instead. On a Mac, use a native Python, and on an Intel Mac add `--with 'cryptography<49'` (see [Running on macOS](#running-on-macos)).

```
uv tool install git+https://github.com/maksympetkus/shh-code   # the latest commit on GitHub
uv tool install /path/to/shh-code                     # from a checkout (any path to it)
uv tool install git+file:///path/to/shh-code          # the last commit of a git repository; git+https://… works the same way
uv tool install ./shh_code-0.5.0-py3-none-any.whl          # a wheel built with `uv build`
uv tool install 'shh-code[voice] @ /path/to/shh-code'  # with the voice extra
uv tool install --python 3.12 /path/to/shh-code       # pick the Python (uv downloads it if needed)
```

With pipx the same installs read

```
pipx install git+https://github.com/maksympetkus/shh-code
pipx install /path/to/shh-code
pipx install '/path/to/shh-code[voice]'
pipx install --python /opt/homebrew/bin/python3.12 /path/to/shh-code
```

Once shh-code is on PyPI, the commands become `uv tool install shh-code`, `uv tool install 'shh-code[voice]'` and `pipx install 'shh-code[voice]'`.

These installs resolve the dependencies afresh, within the ranges in `pyproject.toml`; dcap-qvl, which verifies Intel quotes, is pinned to exactly 0.7.0 there and checked again at run time. For a hash-checked install of exactly the locked versions, run `pip install --require-hashes -r requirements.lock && pip install --no-deps .` from a checkout, in a virtual environment of its own.

### Updating

To move to newer code, install again over the installed copy: `uv tool install --reinstall git+https://github.com/maksympetkus/shh-code` (or the path you installed from), or `pipx reinstall shh-code` (pipx remembers where it came from). Add the extra again if you had it.

### Uninstalling

`uv tool uninstall shh-code` or `pipx uninstall shh-code` removes the program and its environment. Your data is not touched: sessions, memories, settings and keys stay in `~/.shh`, and downloaded speech models in `~/.cache/shh-code/voice`. Delete those two directories yourself if you want them gone, keeping in mind that without `~/.shh/keys` the saved sessions and memories can never be opened again (see [Where shh-code keeps its files](files-and-keys.md#where-shh-code-keeps-its-files)).

### The API key

An installed copy does not look in the checkout it was built from, so put the key where every install finds it, or set `TINFOIL_API_KEY`:

```
mkdir -p ~/.shh/keys && chmod 700 ~/.shh ~/.shh/keys
cat > ~/.shh/keys/TINFOIL_API_KEY       # paste the key, press Enter, then Ctrl-D
chmod 600 ~/.shh/keys/TINFOIL_API_KEY
```

If the key is already in a file, `cp` it there instead and run the same `chmod 600`.

### Voice from a tool install

The speech models are checked against SHA-256 pins compiled into the package. The defaults are pinned (Kokoro's files, whisper.cpp's `base.en` and Piper's `en_US-lessac-medium`), so `uv tool install 'shh-code[voice] @ …'` is all voice needs. The other whisper.cpp models (`base`, `small`) and Piper voices (`en_US-amy-medium`, `en_GB-alan-medium`) are not pinned yet and are refused until `python scripts/pin_voice_models.py --write` has been run in the checkout and the tool installed again from it (see [Models and the download](voice.md#models-and-the-download)).

`shh-code --version` prints the installed version. `scripts/install_smoke.py` builds the wheel and the sdist, installs the wheel into fresh environments on Python 3.11 and 3.14 and with `uv tool install`, and runs the commands that need no model, all in a temporary directory with its own `HOME`.

## From a checkout, for development

```
git clone https://github.com/maksympetkus/shh-code.git && cd shh-code
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'     # pytest, ruff and mypy; '.[voice]' for voice mode
```

Or, with uv, `uv sync --locked --extra dev` builds `.venv` from `uv.lock`, the exact versions the tests were run with, and fails if the lock no longer matches `pyproject.toml`.

An editable install picks up code changes without reinstalling, and finds the API key files at the root of the checkout (see [API keys](files-and-keys.md#api-keys)). After a version bump, run the `pip install -e` again so the installed metadata (which `--version` reports) catches up.

## Two names: shh-code and shh

The install gives you two names for the same program, `shh-code` and the shorter `shh`. Use `shh-code` in scripts, aliases and anything you write down. `shh` is also the name of an unrelated Linux tool, [desbma/shh](https://github.com/desbma/shh), which generates systemd service hardening options, so on a machine that has both, whichever comes first on `PATH` wins. And `shh` is one transposed letter away from `ssh`: a typo in either direction runs the other program, which is harmless here (shh-code asks before doing anything) but confusing when it happens.

## Running on macOS

shh-code runs natively on Apple Silicon and should run on an Intel Mac too, though no one has tried that yet (see [Intel Macs](#intel-macs)). To check a Mac install end to end, work through [docs/mac-acceptance.md](mac-acceptance.md), a manual checklist of about 30 minutes with a report to paste back. The one thing to get right is the Python itself: on Apple Silicon it has to be an arm64 build, or the speech engines run under Rosetta and lose their speed. Homebrew's Python (`/opt/homebrew/bin/python3.12`) and the one `uv python install 3.12` puts in place are both native. You can check with

```
python3 -c 'import platform; print(platform.machine())'
```

which should print `arm64` (an x86_64 Python prints `x86_64`). You need macOS 13 or newer.

Make the virtual environment outside the repository, for example in `~/.venvs/shh-code`. The repository's own `.venv` belongs to the Linux sandbox it was developed in; don't use it, or touch it, from macOS.

```
/opt/homebrew/bin/python3.12 -m venv ~/.venvs/shh-code
. ~/.venvs/shh-code/bin/activate
pip install -e '/path/to/shh-code[voice]'
shh-code voice --download      # fetch and check the speech models once
shh-code voice                 # chat with push-to-talk
```

The default models (Kokoro, whisper.cpp `base.en` and Piper `en_US-lessac-medium`) are pinned in the code. To use `stt_model` `base` or `small`, or another Piper voice, run `python /path/to/shh-code/scripts/pin_voice_models.py --write --save` once first: it checks each file against the checksum its publisher lists before it writes a pin (see [Models and the download](voice.md#models-and-the-download)).

Replies are spoken by Kokoro unless you pick another voice; to use the voices that come with macOS instead, put `{"voice": {"tts": "say"}}` in `~/.shh/settings.json` (see [Text-to-speech](voice.md#text-to-speech)).

### Intel Macs

Nothing in shh-code is tied to Apple Silicon: the code makes no architecture checks, the Seatbelt sandbox is the same on both, and every dependency has an Intel wheel for Python 3.11 to 3.14, with one catch. cryptography 49 and later ship macOS wheels for Apple Silicon only, so a plain install on an Intel Mac would try to build the newest one from source, which needs a Rust toolchain. Hold it at the last release with an Intel wheel instead:

```
uv tool install --with 'cryptography<49' /path/to/shh-code
pip install 'cryptography<49' /path/to/shh-code     # in a virtual environment of its own
```

Voice mode needs Apple Silicon, because its speech recogniser, pywhispercpp, publishes no Intel wheel. This was checked by resolving the dependencies for `x86_64-apple-darwin` with wheels only (2026-11-20); no one has run shh-code on an Intel Mac yet.

Because this is an editable install, the API key files sitting in the repository (`/path/to/shh-code/TINFOIL_API_KEY`) are found wherever you start the program from: the lookup is the environment variable first, then `~/.shh/keys/`, then the file at the root of the checkout the package runs from. The current directory is never searched (see [API keys](files-and-keys.md#api-keys)), so running `shh-code` in some other project directory works and does not pick up a stray key file there.

The first recording triggers macOS's microphone prompt for the terminal app you run it in (Terminal or iTerm). If you said no, or the prompt never appeared, macOS does not report an error: the microphone simply delivers silence, and shh-code tells you so when a recording comes back as nothing but zeros. Turn it on again under System Settings › Privacy & Security › Microphone, then restart the terminal app. To get the prompt back from scratch, run `tccutil reset Microphone com.apple.Terminal` (for iTerm, `com.googlecode.iterm2`).

whisper.cpp should use the GPU through Metal. If the line `voice: on` in the banner says "whisper.cpp on the CPU" instead of "on Metal (GPU)", the pywhispercpp wheel was built without Metal (its log has no `ggml_metal_init`). Transcription still works, just more slowly. If you need the speed, rebuild it from source with Metal switched on. The build needs cmake (`brew install cmake`) and Xcode's command line tools (`xcode-select --install`):

```
GGML_METAL=1 pip install --no-binary pywhispercpp --force-reinstall pywhispercpp
```

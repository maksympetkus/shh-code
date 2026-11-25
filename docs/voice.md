# Voice

> **Experimental.** Voice mode is experimental and may be unstable. It depends on your audio devices and on speech models downloaded separately, and parts of it, such as pausing macOS `say`, have not yet been tested on a Mac.

`shh-code voice` is chat mode with push-to-talk. It takes chat mode's options, plus `--confirm` (described below) and `--download`, which fetches and checks the configured speech models and exits. In either mode, `/voice on` and `/voice off` switch voice during a session and `/voice` on its own says whether it is on. `/voice mute` keeps push-to-talk but stops speaking the replies (they are still printed), and `/voice unmute` speaks them again from the next reply on. `/replay` speaks the last reply again (also while muted, since you asked for it).

Speech runs entirely on your machine. whisper.cpp turns what you say into text and Kokoro reads the replies aloud (or Piper, or macOS's own `say`; see [Text-to-speech](#text-to-speech)), all on the CPU or GPU of this computer, and no audio is sent to the model provider or anywhere else. What the model receives is the transcript, as an ordinary user message, exactly as if you had typed it. The recording is held in memory only while it is transcribed: there are no temporary audio files, nothing is saved, and the session record holds the transcript text and nothing else.

How it works at the prompt:

- Press Enter on an empty prompt to start recording. The status line shows `● recording 3.2s` with a small level meter. Press Enter again to stop, or Ctrl-C to throw the recording away. Typing a message and pressing Enter works as it always does.
- The recording is transcribed (`transcribing…`), printed as `you (voice): …` and sent. If nothing was understood, nothing is sent. A transcript is always sent as a message, never run as a command, so saying "slash clear" does not clear anything.
- With `--confirm`, or `"confirm": true` in the voice settings, the transcript is put on the input line for you to edit first. Enter sends what is there, and an empty line cancels.
- Replies are printed as usual and spoken as well, sentence by sentence while they stream. Markdown is cleaned up for listening: emphasis and heading marks go, a link is read as its text, inline code as what it contains, URLs are left out, and a code block or table is replaced by "code block omitted" or "table with 3 rows omitted". Reasoning, tool calls and sub-agent output are never spoken.
- Pressing Enter while a reply is being spoken stops it (and does nothing else: it neither records nor sends). So does Ctrl-C, and so does typing a new message.
- While a reply is being spoken, a few keys control it, as long as nothing is typed on the input line; once you type a character, every key does what it always does. They work while the turn runs and at the prompt after it:

  | Key | What it does |
  | --- | --- |
  | Space | pause, and resume from the same point |
  | Right arrow | skip to the next sentence |
  | Left arrow | say the current sentence again from its start |
  | `+` / `-` | faster or slower, in steps of 0.1 between 0.5 and 2.0, from the next sentence on, for this session only (your settings are not changed) |
  | Esc | stop speaking; the text stays on screen (during a turn Esc stops the turn too, as it always has) |

  Skipping or repeating while paused also resumes. A dim line shows where the speech is, such as `🔊 sentence 3/7 · paused · Space resumes` (`voice: sentence 3/7 - paused - Space resumes` when the terminal does not take UTF-8): during a turn it is part of the status line, and at the prompt it is a row under the input that goes away when the speech ends. The total counts the sentences known so far, so it grows while a reply streams. With the plain line editor (when prompt_toolkit cannot run) the keys work only while the turn runs; at that prompt, Enter or Ctrl-C stop the speech, and the commands work as usual.
- Pausing never holds up the model: the reply keeps streaming and its sentences wait in the queue. With Kokoro and Piper the sound output stays open and is fed silence, so nothing is lost and resuming goes on mid-word. With `say`, the process is suspended (SIGSTOP) and continued (SIGCONT); what CoreAudio had already buffered, a fraction of a second, plays out after the pause starts. Should a signal not get through, the sentence is stopped and said again from its start when you resume. A paused `say` is always continued before it is stopped, also when shh-code exits, so none is left suspended. Speed: Kokoro uses its own speed setting, `say` its `-r` rate (175 words a minute times the speed), and Piper its `length_scale`; a piper-tts without that option keeps its pace, and the speech line says so.
- Permission questions (tool approvals, memory changes, any y/N) are never answered by voice. Speech stops while the question is shown, and the answer comes from the keyboard.

Voice never speaks ahead of the backend's own checks, and never says anything the screen has not shown. Tinfoil authenticates every chunk of a streamed reply as it is decrypted, so voice speaks each sentence once it is complete and on screen (in Markdown mode a block appears when it has been rendered, so the speech follows the blocks). If a check fails, a backend error cuts the reply off, or you press Ctrl-C, playback stops at once and everything still queued is dropped. (Backends declare this with the `per_chunk_authenticated` property; one that does not say has its whole reply held back and spoken only after the reply as a whole has been verified.)

## Text-to-speech

There are three voices to choose from with `voice.tts`, and all three run on this machine:

- **Kokoro** (`kokoro`, the default) is an 82-million-parameter neural voice from the kokoro-onnx project, run by onnxruntime on the CPU. It needs the `voice` extra and two downloaded files: the int8 model (92 MB) and the voices file (28 MB) that holds its 54 voices. American English voices start with `af_` and `am_` (female and male), British ones with `bf_` and `bm_`, and there are a few Spanish, French, Hindi, Italian, Japanese, Portuguese and Chinese ones; the default is `af_heart`. Text is turned into sounds by espeak-ng, whose library and data come inside the espeakng-loader wheel for macOS (Apple Silicon and Intel) and Linux (x86_64 and arm64), so there is nothing to install on the system and nothing is fetched while it runs. `voice.kokoro_model: "full"` uses the 326 MB fp32 model instead. The int8 one is the default because it is a quarter of the size and a little faster, and in a spectral comparison with the full model it came out as close as the fp16 export does; if you can hear a difference, switch.
- **macOS say** (`say`) uses the voices that come with macOS, through `/usr/bin/say`. Nothing is downloaded and no pin is needed. `say -v '?'` lists the installed voices; the Premium and Enhanced ones sound much better and are downloaded by you, outside shh-code, in System Settings › Accessibility › Spoken Content › System Voice › Manage Voices. They are Apple's on-device voices, so the text stays on this machine here too. On macOS, when Kokoro cannot be used (the extra is missing kokoro-onnx, a file has no pin, or an incognito run has not downloaded it yet), voice says so in one line and speaks with `say` instead. On Linux `say` does not exist, and choosing it is an error.
- **Piper** (`piper`) is the voice shh-code had first, with three English voices of about 63 MB each, from Hugging Face. `en_US-lessac-medium` is pinned; the other two are refused until `scripts/pin_voice_models.py --write` pins them.

Pick one in your own settings.json, for example `{"voice": {"tts": "say", "tts_voice": "Ava (Premium)"}}` or `{"voice": {"tts_voice": "bm_george", "speed": 1.1}}` for Kokoro. `tts_voice` names a voice of the backend `tts` selects; to keep one per backend, give it an object such as `{"kokoro": "bf_emma", "say": "Samantha"}`, which also chooses the voice for the `say` fallback. A Kokoro voice name is checked against the list the voices file holds, and a `say` voice against `say -v '?'` when voice starts.

Whichever voice speaks, it can be stopped the same way: Enter, Ctrl-C or a new message stop the sentence at once (for `say`, its process is killed), and so does every permission question. The voice runs inside shh-code, not through the Bash tool, so the model has no way to start it or hand it anything but the reply text that has passed verification and been shown. Text sent to `say` goes in on its standard input, with control characters and `say`'s `[[...]]` embedded commands taken out.

## Models and the download

The models (whisper.cpp, and Kokoro's or Piper's files; `say` needs none) are downloaded the first time voice starts, or ahead of time with `shh-code voice --download`, into `~/.cache/shh-code/voice` (`$XDG_CACHE_HOME/shh-code/voice` if that is set). The directory is private (0700) and the files 0600; a download goes into a temporary file in the same directory and is renamed into place only after its SHA-256 has matched the pin in the code.

Every file is hashed again before each load, so a file that changed in the cache is refused, deleted, and fetched again next time rather than used. The directory must be yours and 0700 for a model to be loaded from it, a model file is opened without following symlinks and hashed from that open file, and once the engines have loaded the files shh-code checks that they are still the same files (inode, size and modification time) and refuses them otherwise.

Incognito runs use only models that are already downloaded and match their pins: shh-code never downloads, never creates the cache directory, and writes nothing else either. One thing is outside its control: on macOS the system may keep the GPU shaders it compiles for whisper.cpp's Metal backend in its own cache, as it does for any program that uses Metal.

| setting | default | choices |
|---|---|---|
| `voice.stt_model` | `base.en` | `base.en` (English, about 142 MB), `base` (multilingual, same size), `small` (multilingual, about 466 MB) |
| `voice.tts` | `kokoro` | `kokoro`, `piper`, `say` (macOS only) |
| `voice.tts_voice` | `af_heart` for Kokoro, `en_US-lessac-medium` for Piper, the system voice for `say` | a voice of the chosen backend (Kokoro's 54, Piper's `en_US-lessac-medium`, `en_US-amy-medium`, `en_GB-alan-medium`, or a name from `say -v '?'`), or an object with one per backend. Without `voice.tts`, a Piper voice name selects Piper, as before |
| `voice.speed` | `1.0` | 0.5 to 2.0; for `say`, 1.0 keeps the voice's own rate and anything else becomes `-r` at 175 words a minute times the speed |
| `voice.kokoro_model` | `int8` | `int8` (92 MB) or `full` (fp32, 326 MB) |
| `voice.device_in`, `voice.device_out` | the system default | a device name (or part of one) or its number |
| `voice.confirm` | `false` | `true` to edit or confirm each transcript |

These go in your own settings.json as one object, for example `{"voice": {"stt_model": "small", "confirm": true}}`. A project's settings file cannot set them, since they choose this machine's microphone and what gets downloaded.

Kokoro's files are pinned: the SHA-256 and the size of the int8 and fp32 models and the voices file, taken from the kokoro-onnx GitHub release. GitHub lists only the size for those assets, and the project publishes no checksums of its own, so the hashes are the ones first downloaded over TLS from GitHub (twice, the same both times); from then on a changed file is refused, and a file of the wrong size is refused before it is even hashed. whisper.cpp's `base.en` and Piper's `en_US-lessac-medium` are pinned too, each after it matched the checksum its publisher lists.

The other whisper.cpp models (`base`, `small`) and Piper voices (`en_US-amy-medium`, `en_GB-alan-medium`) are not pinned yet, and voice refuses to download or load them until they are.

`scripts/pin_voice_models.py` closes the gap on any machine with network access. It downloads each file from the repository's current commit, checks it against a checksum published separately by the model's own project (the SHA-1 values in the whisper.cpp README, the MD5 and size in Piper's voices.json, and for Kokoro the size the GitHub release lists), refuses to go on if anything differs, and with `--write` records the SHA-256 pins and the commit in `src/shh_code/voice/models.py`. Add `--save` to keep the checked files in the cache, so `--download` has nothing left to do. `pytest -m voice_pins` fails until the pins are there.

If the speech packages are missing, or there is no microphone or speaker, voice says so in one line and stays off, and the conversation carries on as text. There is no speech option that goes through Tinfoil: its speech enclaves can only be reached through Tinfoil's router, not attested directly the way the chat models are, so the code has a placeholder for them that nothing can select.

## Licences of the speech models

The speech models that voice mode downloads are not part of shh-code and carry their own licences: Kokoro's model and voices are Apache-2.0, the whisper.cpp models are MIT, and each Piper voice has its own licence, given in the model card next to it on Hugging Face (rhasspy/piper-voices).

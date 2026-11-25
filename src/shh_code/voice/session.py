"""VoiceMode: push-to-talk at the REPL prompt and spoken replies.

The REPL keeps reading lines with input() as always, so typing works as it did. With voice on:

  * an empty Enter starts a recording, shown on the status line as "● recording 3.2s" with a level meter,
    and the next Enter stops it (Ctrl-C throws it away). Whatever was typed meanwhile is ignored;
  * the audio is transcribed on a worker thread ("transcribing…"; Ctrl-C abandons it), the transcript is
    shown as the user's message block (ui.user_message) and returned to the REPL, which sends it as an
    ordinary user message, never as a command. Nothing is sent for an empty transcript. With confirm on, the
    transcript is put on an editable line first (readline) and an empty line cancels;
  * any line entered while a reply is being spoken stops the speech first, and an empty Enter that stopped
    it does nothing else (it neither records nor submits). Ctrl-C at the prompt stops it too;
  * while a reply is spoken, keys on an empty input line control it (speechkeys.py: Space pauses, the arrows
    skip or repeat a sentence, + and - change the speed, Esc stops); VoiceMode is what they act on, and its
    status_text() is the dim speech line ("🔊 sentence 3/7 · paused · Space resumes");
  * /voice mute keeps push-to-talk but stops speaking replies (they are still printed) until /voice unmute;
    /replay says the last turn's reply again.

Questions asked while a turn runs (tool permissions, memory confirmations, any y/N) never come here: they
read the keyboard through their own input function, and stop_speaking() is called before each one so the
question has the user's attention (see permissions.Permissions.before_ask).

The audio never leaves memory: the recording is dropped once transcribed, and only the transcript text goes
on, into the conversation and the session record like anything typed.
"""
from __future__ import annotations

import threading
from collections.abc import Callable

from .. import speechkeys
from .base import AudioIO, NoDevice, SpeechToText, TextToSpeech, VoiceError, all_zero
from .speaker import ReplySpeech, Speaker

MIN_SECONDS = 0.3
CAP_TEXT = "five-minute"  # audio_io.MAX_SECONDS
MIC_PERMISSION = ("The microphone delivered pure silence (every sample zero). On macOS that almost always means "
                  "the terminal app is not allowed to use it: open System Settings › Privacy & Security › "
                  "Microphone and turn it on for Terminal or iTerm, then restart the terminal app.")


class VoiceMode:
    def __init__(self, ui, stt: SpeechToText, tts: TextToSpeech, audio: AudioIO, *, confirm: bool = False,
                 description: str = "") -> None:
        self.ui = ui
        self.stt = stt
        self.tts = tts
        self.audio = audio
        self.confirm = confirm
        self.description = description
        self.on = True
        self.speaker = Speaker(tts, audio, on_error=self._speech_failed, on_change=speechkeys.notify)
        self.reply = ReplySpeech(self.speaker)  # what the agent feeds (agent.speech) while voice is on
        self._level = 0.0
        self._transcribing: threading.Thread | None = None  # still running after a cancelled transcription
        status = getattr(ui, "status", None)
        if status is not None and hasattr(status, "set_segment"):
            status.set_segment("speech", self.status_variants)  # shown beside the activity while a turn runs

    # ------------------------------------------------------------------ speaking

    def stop_speaking(self) -> bool:
        """Stop the reply being spoken and drop the rest; True if it was speaking."""
        return self.speaker.stop()

    def _speech_failed(self, e: Exception) -> None:
        self.ui.warn(f"Speaking failed ({e}); the replies are still printed.")

    @property
    def muted(self) -> bool:
        return self.reply.muted

    def mute(self) -> None:
        """Replies are no longer spoken (push-to-talk stays); what is being said now stops."""
        self.reply.muted = True
        self.stop_speaking()

    def unmute(self) -> None:
        """Replies are spoken again, from the next one on."""
        self.reply.muted = False

    def replay(self) -> int:
        return self.reply.replay()

    # the playback keys (speechkeys.Controls)

    def active(self) -> bool:
        return self.on and self.speaker.speaking()

    def key(self, name: str) -> bool:
        sp = self.speaker
        if name == speechkeys.PAUSE:
            sp.toggle_pause()
        elif name == speechkeys.NEXT:
            sp.skip()
        elif name == speechkeys.REPEAT:
            sp.repeat()
        elif name == speechkeys.FASTER:
            sp.change_speed(+1)
        elif name == speechkeys.SLOWER:
            sp.change_speed(-1)
        elif name == speechkeys.STOP:
            sp.stop()
        else:
            return False
        return True

    def status_text(self, utf8: bool = True, short: bool = False) -> str:
        """"🔊 sentence 3/7 · paused · Space resumes" while speaking, "" otherwise (ASCII without UTF-8)."""
        progress = self.speaker.progress() if self.on else None
        if progress is None:
            return ""
        icon, sep = ("🔊", " · ") if utf8 else ("voice:", " - ")
        parts = [f"{icon} sentence {progress.index}/{progress.total}"]
        if progress.paused:
            parts.append("paused")
        if progress.speed != 1.0:
            parts.append(f"{progress.speed:.1f}x")
        if progress.note:
            parts.append(progress.note)
        if not short:
            parts.append("Space resumes" if progress.paused else "Space pauses")
        return sep.join(parts)

    def status_variants(self) -> list:
        """The status-line segment while a turn runs: widest first (the line itself dims and folds it)."""
        utf8 = getattr(self.ui, "utf8", True)
        full = self.status_text(utf8)
        if not full:
            return []
        return [[(full, None)], [(self.status_text(utf8, short=True), None)]]

    def close(self) -> None:
        if speechkeys.current() is self:
            speechkeys.install(None)
        status = getattr(self.ui, "status", None)
        if status is not None and hasattr(status, "set_segment"):
            status.set_segment("speech", None)
        self.speaker.close()

    # ------------------------------------------------------------------ listening

    def level(self) -> float:
        return self._level

    def listen(self, input_fn: Callable[[str], str]) -> str | None:
        """Record until Enter, transcribe and return the text to send (None: nothing to send)."""
        from ..status import IDLE, RECORD

        if not self._finish_previous():
            return None
        stop = threading.Event()
        cancelled = threading.Event()
        box: dict = {}
        self._level = 0.0

        def on_level(rms: float) -> None:
            self._level = rms

        def record() -> None:
            try:
                box["audio"] = audio = self.audio.record(stop, on_level)
            except Exception as e:  # noqa: BLE001
                box["error"] = e
                return
            if audio.capped and not cancelled.is_set():  # the user is still at "Enter stops": say why it did
                self.ui.set_status(IDLE)
                self.ui.ensure_newline()
                self.ui.info(f"Recording stopped at the {CAP_TEXT} limit; press Enter to send it.")

        worker = threading.Thread(target=record, name="voice-record", daemon=True)
        worker.start()
        status = self.ui.status
        status.meter = self.level
        if not status.enabled:  # no status line to show "● recording": say it once
            self.ui.info("Recording… Enter stops, Ctrl-C cancels.")
        self.ui.set_status(RECORD)
        try:
            input_fn("")  # Enter stops; what was typed is ignored
        except (EOFError, KeyboardInterrupt):
            cancelled.set()
            stop.set()
            worker.join()
            self.ui.set_status(IDLE)
            self.ui.ensure_newline()
            self.ui.info("Recording cancelled; nothing was sent.")
            return None
        finally:
            stop.set()
            worker.join()
            status.meter = None
        self.ui.set_status(IDLE)
        if status.enabled and hasattr(status, "erase_row_above"):  # the Enter that stopped the recording left
            status.erase_row_above()  # its status row behind, one row up
        if "error" in box:
            if isinstance(box["error"], VoiceError):
                raise box["error"]
            raise NoDevice(f"recording failed: {box['error']}")
        audio = box.get("audio")
        if audio is None or audio.seconds < MIN_SECONDS:
            self.ui.info("Too short to transcribe; nothing was sent.")
            return None
        if all_zero(audio.samples):
            self.ui.warn(MIC_PERMISSION)
            return None
        text = self._transcribe(audio)
        box.clear()  # the recording is not kept anywhere once transcribed
        audio = None
        if text is None:
            return None
        if not text.strip():
            self.ui.info("Heard nothing; nothing was sent.")
            return None
        show = getattr(self.ui, "user_message", None)
        if show is not None:
            show(text)  # the same "›" block a typed message gets
        else:
            self.ui.line(f"you (voice): {text}", "cyan")
        if self.confirm:
            return self._confirm(text, input_fn)
        return text

    def _transcribe(self, audio) -> str | None:
        from ..status import IDLE, TRANSCRIBE

        box: dict = {}

        def run() -> None:
            try:
                box["text"] = self.stt.transcribe(audio.samples, audio.rate)
            except Exception as e:  # noqa: BLE001
                box["error"] = e

        worker = threading.Thread(target=run, name="voice-transcribe", daemon=True)
        self.ui.set_status(TRANSCRIBE)
        self._transcribing = worker
        try:
            worker.start()  # inside the try: a Ctrl-C can land while start() waits for the thread to run
            while worker.is_alive():
                worker.join(0.1)
        except KeyboardInterrupt:  # the C call cannot be stopped; its result is simply never used
            self.ui.set_status(IDLE)
            self.ui.ensure_newline()
            self.ui.info("Transcription cancelled; nothing was sent.")
            return None
        finally:
            self.ui.set_status(IDLE)
        if "error" in box:
            self.ui.warn(f"Transcription failed: {box['error']}")
            return None
        return box.get("text") or ""

    def _finish_previous(self) -> bool:
        """Wait for a transcription abandoned with Ctrl-C (the C call cannot be stopped) before recording again,
        so two never run on the same engine. False if the user gave up waiting (Ctrl-C again)."""
        from ..status import IDLE, TRANSCRIBE

        worker = self._transcribing
        if worker is None or not worker.is_alive():
            self._transcribing = None
            return True
        self.ui.info("Finishing the previous transcription…")
        self.ui.set_status(TRANSCRIBE)
        try:
            while worker.is_alive():
                worker.join(0.1)
        except KeyboardInterrupt:
            self.ui.ensure_newline()
            self.ui.info("Not recording; the previous transcription is still running.")
            return False
        finally:
            self.ui.set_status(IDLE)
        self._transcribing = None
        return True

    def _confirm(self, text: str, input_fn: Callable[[str], str]) -> str | None:
        """Let the user edit the transcript (pre-filled when readline is there); an empty line cancels."""
        hook = _prefill(text)
        try:
            line = input_fn(self.ui.style("send (edit, Enter sends, empty cancels) › ", "bold"))
        except (EOFError, KeyboardInterrupt):
            line = ""
        finally:
            hook()
        line = line.strip()
        if not line:
            self.ui.info("Cancelled; nothing was sent.")
            return None
        return line


def _prefill(text: str) -> Callable[[], None]:
    """Put `text` on the next input() line for editing; returns the function that undoes it."""
    try:
        import readline
    except ImportError:
        return lambda: None
    try:
        readline.set_startup_hook(lambda: readline.insert_text(text))
    except Exception:  # noqa: BLE001 - some libedit builds lack it; the user then types the message
        return lambda: None

    def undo() -> None:
        try:
            readline.set_startup_hook(None)
        except Exception:  # noqa: BLE001
            pass

    return undo

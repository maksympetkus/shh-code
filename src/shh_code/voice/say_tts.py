"""Text-to-speech with macOS's own `say`, using Apple's on-device voices. Nothing to download.

/usr/bin/say is started by its absolute path, without a shell, as `say [-v VOICE] [-r RATE]`; the text goes
to its standard input, never onto the command line. It plays the sound itself, so this engine overrides
TextToSpeech.speak(): it waits for the process and kills it as soon as the interrupt event is set (Enter,
Esc or Ctrl-C while speaking, a permission question, a failed verification), the way SoundDeviceIO.play()
aborts its stream.

Before the text reaches say, control characters are replaced by spaces and "[[" is broken up, because
say reads [[...]] as embedded speech commands (rate, volume, raw phonemes) and the text comes from the
model.

Pausing (Space while a reply is spoken) sends say SIGSTOP and resuming SIGCONT: a stopped process stops
feeding CoreAudio, so the sound halts mid-word and goes on from there (what CoreAudio had already buffered, a
fraction of a second, plays out first). If a signal cannot be delivered, the sentence is stopped instead and
said again from its start on resume. A stopped say always gets SIGCONT before it is killed, and an atexit
handler does the same for any say still running when shh-code exits, so no process is left suspended.

Voices: `say -v '?'` lists those installed; the better-sounding Premium and Enhanced voices are downloaded
by the user in System Settings > Accessibility > Spoken Content > System Voice > Manage Voices, outside
shh-code. Speech runs on this machine either way.
"""
from __future__ import annotations

import atexit
import contextlib
import os
import re
import signal
import subprocess
import sys
import threading

from .base import Audio, AudioIO, TextToSpeech, VoiceError, wait_while_held

SAY = "/usr/bin/say"
BASE_RATE = 175  # words per minute that voice.speed 1.0 stands for when a rate is passed at all
MIN_RATE, MAX_RATE = 50, 500
POLL = 0.03  # seconds between interrupt checks while say runs
MAX_CHARS = 20_000  # a sentence never comes near this; anything longer is cut rather than piped in whole
VOICE_NAME = re.compile(r"[\w .()'-]{1,80}")  # e.g. "Samantha", "Ava (Premium)", "Eddy (English (US))"
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def clean(text: str) -> str:
    """`text` safe to hand to say: no control characters, no embedded [[speech commands]]."""
    text = _CONTROL.sub(" ", text[:MAX_CHARS])
    while "[[" in text:
        text = text.replace("[[", "[ [")
    return text


def rate_for(speed: float) -> int | None:
    """say's -r value (words per minute) for voice.speed, or None to keep the voice's own rate."""
    if speed == 1.0:
        return None
    return max(MIN_RATE, min(MAX_RATE, round(BASE_RATE * speed)))


def command(voice: str | None, speed: float) -> list[str]:
    """The argv say is started with; the text is never part of it."""
    argv = [SAY]
    if voice:
        argv += ["-v", voice]
    rate = rate_for(speed)
    if rate is not None:
        argv += ["-r", str(rate)]
    return argv


_live: set = set()  # say processes running now, for the atexit sweep
_live_lock = threading.Lock()


def _resume_and_kill(proc) -> None:
    """End `proc` for good: SIGCONT first (a stopped process would otherwise stay stopped), then kill."""
    if proc.poll() is not None:
        return
    with contextlib.suppress(OSError):
        proc.send_signal(signal.SIGCONT)
    with contextlib.suppress(OSError):
        proc.kill()
    with contextlib.suppress(subprocess.TimeoutExpired, OSError):
        proc.wait(timeout=2)


@atexit.register
def _sweep() -> None:
    with _live_lock:
        procs = list(_live)
    for proc in procs:
        _resume_and_kill(proc)


def installed_voices(run=subprocess.run) -> list[str] | None:
    """The voice names `say -v '?'` lists, or None if it could not be asked."""
    try:
        out = run([SAY, "-v", "?"], capture_output=True, text=True, timeout=10, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    names = []
    for line in out.splitlines():
        m = re.match(r"(.+?)\s+[a-z]{2,3}[_-][A-Za-z0-9]+\s+#", line)
        if m:
            names.append(m.group(1).strip())
    return names or None


class SayTTS(TextToSpeech):
    name = "macOS say"

    def __init__(self, voice: str | None = None, speed: float = 1.0, *, platform: str | None = None,
                 popen=subprocess.Popen, run=subprocess.run) -> None:
        if (platform or sys.platform) != "darwin":
            raise VoiceError('voice.tts "say" uses the macOS say command, which this system does not have; '
                             'use "kokoro" (the default) or "piper"')
        if not (os.path.isfile(SAY) and os.access(SAY, os.X_OK)) and popen is subprocess.Popen:
            raise VoiceError(f"{SAY} is missing, so the say voice cannot be used")
        if voice is not None and not VOICE_NAME.fullmatch(voice):
            raise VoiceError(f"voice.tts_voice {voice!r} is not a voice name say knows")
        if voice is not None:
            names = installed_voices(run)
            if names is not None and voice not in names:
                raise VoiceError(f"the say voice {voice!r} is not installed (`say -v '?'` lists those that are; "
                                 "more in System Settings > Accessibility > Spoken Content > Manage Voices)")
        self.voice = voice
        self.speed = float(speed)
        self.argv = command(voice, self.speed)
        self._popen = popen
        self.paused_by_signal = 0  # pauses done with SIGSTOP; restarts counts the fallback, for tests
        self.restarts = 0

    def set_speed(self, speed: float) -> str | None:
        """say's -r, scaled from BASE_RATE, from the next sentence on."""
        self.speed = float(speed)
        self.argv = command(self.voice, self.speed)
        return None

    def synthesize(self, text: str) -> Audio:
        raise VoiceError("the say voice plays its own sound; it has no audio to hand over")

    def speak(self, text: str, audio: AudioIO, interrupt: threading.Event,
              hold: threading.Event | None = None) -> bool:
        text = clean(text)
        if not text.strip() or interrupt.is_set():
            return not interrupt.is_set()
        while True:
            if not wait_while_held(hold, interrupt, POLL):  # paused between sentences: start nothing yet
                return False
            outcome = self._run_once(text, interrupt, hold)
            if outcome != "restart":
                return outcome == "done"
            self.restarts += 1  # SIGSTOP failed: the sentence was stopped and is said again after the pause

    def _run_once(self, text: str, interrupt: threading.Event, hold: threading.Event | None) -> str:
        """Run say once: "done", "interrupted", or "restart" (paused where SIGSTOP could not be used)."""
        try:
            proc = self._popen(self.argv, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                               close_fds=True)
        except OSError as e:
            raise VoiceError(f"cannot start {SAY}: {e.strerror or e}") from None
        with _live_lock:
            _live.add(proc)
        stopped = False
        try:
            try:
                proc.stdin.write(text.encode("utf-8"))
                proc.stdin.close()
            except (BrokenPipeError, OSError):
                pass  # say has already gone; its exit status says why
            while True:
                if interrupt.is_set():
                    return "interrupted"
                held = hold is not None and hold.is_set()
                if held != stopped:
                    try:
                        proc.send_signal(signal.SIGSTOP if held else signal.SIGCONT)
                    except OSError:
                        if held:
                            return "restart"  # finally kills it; the caller waits out the pause and starts over
                    else:
                        stopped = held
                        self.paused_by_signal += held
                if stopped:
                    interrupt.wait(POLL)  # a stopped process is not waited for: it would never exit
                    continue
                try:
                    code = proc.wait(timeout=POLL)
                    break
                except subprocess.TimeoutExpired:
                    continue
            if code != 0:
                detail = (proc.stderr.read() or b"").decode("utf-8", "replace").strip()[:200] if proc.stderr else ""
                raise VoiceError(f"say failed (exit status {code}){': ' + detail if detail else ''}")
            return "interrupted" if interrupt.is_set() else "done"
        finally:
            # interrupted, or something went wrong: the sound stops with the process (resumed first if stopped)
            _resume_and_kill(proc)
            with _live_lock:
                _live.discard(proc)
            if proc.stderr:
                proc.stderr.close()

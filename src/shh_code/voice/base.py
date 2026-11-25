"""The speech interfaces and the errors every voice problem is reported with.

Each engine is a small class behind one of three interfaces, so tests can use fakes and a different
engine (another STT model, an attested speech service once one can be reached directly) can be added
without touching the REPL. Audio is passed around as Audio: mono samples as floats in [-1, 1] plus their
sample rate. The real engines use numpy float32 arrays; the interfaces only need len() and iteration, so
fakes can use plain lists.

A VoiceError carries one message meant for the user. Whatever raises it, the caller prints it and turns
voice off; the rest of the program keeps working.
"""
from __future__ import annotations

import importlib.util
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

# what the optional extra installs: import name -> package name on PyPI
EXTRA_MODULES = {"numpy": "numpy", "pywhispercpp": "pywhispercpp", "piper": "piper-tts",
                 "sounddevice": "sounddevice", "kokoro_onnx": "kokoro-onnx", "onnxruntime": "onnxruntime"}
# what each part needs from it: speech-to-text and the audio devices, then each text-to-speech backend
# (macOS say is a program that comes with the system, so it needs none of them)
STT_MODULES = ("numpy", "pywhispercpp", "sounddevice")
TTS_MODULES: dict[str, tuple[str, ...]] = {
    "kokoro": ("numpy", "onnxruntime", "kokoro_onnx"),
    "piper": ("numpy", "piper"),
    "say": (),
}
INSTALL_HINT = "pip install 'shh-code[voice]' (from a checkout: pip install -e '.[voice]')"


class VoiceError(Exception):
    """A voice problem with a message for the user; voice turns off, nothing else is affected."""


class MissingExtra(VoiceError):
    """The optional speech packages are not installed."""


class NoDevice(VoiceError):
    """No usable microphone or speaker."""


class ModelError(VoiceError):
    """A model file is missing, not pinned, failed its checksum or could not be loaded."""


class SilentInput(VoiceError):
    """The microphone delivered nothing but zeros (on macOS: almost always a denied permission)."""


@dataclass
class Audio:
    samples: Any  # mono, float in [-1, 1]: a numpy float32 array in the real engines
    rate: int
    capped: bool = False  # a recording that stopped at the time limit rather than at Enter

    @property
    def seconds(self) -> float:
        return len(self.samples) / self.rate if self.rate else 0.0


class SpeechToText(ABC):
    name = "abstract"

    @abstractmethod
    def transcribe(self, pcm, rate: int) -> str:
        """The text spoken in `pcm` (mono floats in [-1, 1] at `rate` Hz); "" if nothing was said."""


class TextToSpeech(ABC):
    name = "abstract"

    @abstractmethod
    def synthesize(self, text: str) -> Audio:
        """`text` spoken aloud, as mono floats in [-1, 1] with their rate."""

    def speak(self, text: str, audio: AudioIO, interrupt: threading.Event,
              hold: threading.Event | None = None) -> bool:
        """Say `text` through `audio`: True when it played to the end, False once `interrupt` is set. While
        `hold` is set the sound is paused where it is and goes on from there once it is cleared. An engine
        that plays the sound itself (macOS say) overrides this and stops when `interrupt` is set."""
        sound = self.synthesize(text)
        if interrupt.is_set():
            return False
        if hold is None:
            return audio.play(sound, interrupt)
        return audio.play(sound, interrupt, hold)

    def set_speed(self, speed: float) -> str | None:
        """Use `speed` (0.5-2.0, 1.0 is the configured voice's own pace) from the next sentence on. None when it
        took; otherwise a short note saying why the speed stays as it is."""
        return "this voice cannot change its speed"


class AudioIO(ABC):
    name = "abstract"

    @abstractmethod
    def record(self, stop: threading.Event, on_level: Callable[[float], None] | None = None) -> Audio:
        """Record from the microphone until `stop` is set. `on_level` gets the input level (0..1) as it
        changes, for the status line's meter. The audio stays in memory."""

    @abstractmethod
    def play(self, audio: Audio, interrupt: threading.Event, hold: threading.Event | None = None) -> bool:
        """Play `audio` and return True when it played to the end; return False as soon as `interrupt` is
        set, with the sound stopped. While `hold` is set nothing more is played and nothing is dropped:
        playback goes on from the same sample once it is cleared."""


def wait_while_held(hold: threading.Event | None, interrupt: threading.Event, poll: float = 0.03) -> bool:
    """Wait as long as `hold` is set (paused before anything was played). False if `interrupt` came first."""
    while hold is not None and hold.is_set():
        if interrupt.wait(poll):
            return False
    return not interrupt.is_set()


def missing_extra(modules=None) -> list[str]:
    """PyPI names of the voice packages that are not installed (looked up without importing them): of
    `modules` (import names), or of the whole extra."""
    wanted = EXTRA_MODULES if modules is None else modules
    return [EXTRA_MODULES[mod] for mod in wanted if importlib.util.find_spec(mod) is None]


def require_extra(modules=None) -> None:
    """Raise MissingExtra, with the install command, unless the voice packages in `modules` (default: the
    whole extra) are installed."""
    missing = missing_extra(modules)
    if missing:
        raise MissingExtra(f"voice needs the optional speech packages ({', '.join(missing)} missing). "
                           f"Install them with: {INSTALL_HINT}")


def all_zero(samples) -> bool:
    """True if there are samples and every one is exactly 0.0, the mark of a microphone the OS blocks."""
    if len(samples) == 0:
        return False
    any_fn = getattr(samples, "any", None)
    return not (any_fn() if callable(any_fn) else any(samples))

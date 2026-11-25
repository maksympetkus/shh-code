"""Fake speech engines for the voice tests: no audio devices, no models, no numpy needed."""
from __future__ import annotations

import threading

from shh_code.voice.base import Audio, AudioIO, SpeechToText, TextToSpeech


class FakeSTT(SpeechToText):
    name = "fake-stt"

    def __init__(self, text: str = "what time is it") -> None:
        self.text = text
        self.heard: list[tuple[int, int]] = []  # (samples, rate) of each call

    def transcribe(self, pcm, rate: int) -> str:
        self.heard.append((len(pcm), rate))
        return self.text


class FakeTTS(TextToSpeech):
    name = "fake-tts"

    def __init__(self) -> None:
        self.said: list[str] = []

    def synthesize(self, text: str) -> Audio:
        self.said.append(text)
        return Audio([0.25] * 8, 8)


class FakeAudio(AudioIO):
    """record() returns `samples` once stopped; play() returns at once unless `hold` is set, in which case it
    blocks until interrupted (so a test can stop speech in the middle of a sentence)."""
    name = "fake-audio"

    def __init__(self, samples=None, rate: int = 16_000, *, hold: bool = False, fail: Exception | None = None) -> None:
        self.samples = [0.1] * rate if samples is None else samples
        self.rate = rate
        self.hold = hold
        self.fail = fail
        self.records = 0
        self.played = 0
        self.interrupted = 0
        self.playing = threading.Event()
        self.tick = 0.0  # > 0: play() emits one sample per tick into `out`, honouring the pause
        self.out: list = []
        self.held_ticks = 0

    def record(self, stop, on_level=None) -> Audio:
        self.records += 1
        if on_level is not None:
            on_level(0.2)
        if getattr(self, "cap", False):  # the time limit, reached at once
            stop.set()
            return Audio(list(self.samples), self.rate, capped=True)
        stop.wait(5)
        if self.fail is not None:
            raise self.fail
        return Audio(list(self.samples), self.rate)

    def play(self, audio: Audio, interrupt: threading.Event, hold: threading.Event | None = None) -> bool:
        self.playing.set()
        if self.tick:  # frame by frame, like the sounddevice callback: a pause holds the position
            for sample in audio.samples:
                while hold is not None and hold.is_set():
                    self.held_ticks += 1
                    if interrupt.wait(self.tick):
                        break
                if interrupt.wait(self.tick):
                    break
                self.out.append(sample)
        elif self.hold:
            interrupt.wait(5)
        if interrupt.is_set():
            self.interrupted += 1
            return False
        self.played += 1
        return True


class FakeSpeaker:
    """Stands in for voice.speaker.Speaker in the agent tests: records say() and stop() calls in order."""

    def __init__(self, probe=None) -> None:
        self.events: list[tuple] = []
        self.probe = probe  # called at each say() to note the stream's progress

    def say(self, sentence: str) -> None:
        self.events.append(("say", sentence, self.probe() if self.probe else None))

    def stop(self) -> bool:
        self.events.append(("stop",))
        return False

    def new_reply(self) -> None:
        self.events.append(("new_reply",))

    @property
    def said(self) -> list[str]:
        return [e[1] for e in self.events if e[0] == "say"]


def pin_fake_models(monkeypatch, body=lambda name: name.encode()) -> None:
    """Pin every model file in the table to the bytes body(name), and shrink each published size to match, so a
    test can stand in tiny files for the real models."""
    import dataclasses
    import hashlib

    from shh_code.voice import models

    def small(f):
        return dataclasses.replace(f, size=len(body(f.name))) if f.size is not None else f

    monkeypatch.setattr(models, "STT_MODELS", {k: small(f) for k, f in models.STT_MODELS.items()})
    monkeypatch.setattr(models, "TTS_VOICES", {k: (small(a), small(b)) for k, (a, b) in models.TTS_VOICES.items()})
    monkeypatch.setattr(models, "KOKORO_MODELS", {k: small(f) for k, f in models.KOKORO_MODELS.items()})
    monkeypatch.setattr(models, "KOKORO_VOICES_FILE", small(models.KOKORO_VOICES_FILE))
    for f in models.all_files():
        monkeypatch.setitem(models.PINS, f.name, hashlib.sha256(body(f.name)).hexdigest())

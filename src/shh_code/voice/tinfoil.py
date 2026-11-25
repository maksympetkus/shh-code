"""TinfoilSpeech: not available.

Tinfoil runs speech models (Whisper, Kokoro) in enclaves too, but today they are only reachable through
Tinfoil's router, not by attesting the model's own enclave directly the way the chat backend does, and
shh-code only sends data to an enclave it has attested itself. Add this when direct attested access
to a speech enclave exists.

Nothing can select it: no setting, flag or command names it (settings only accept the local models in
models.py), and constructing it raises.
"""
from __future__ import annotations

from .base import SpeechToText, TextToSpeech, VoiceError

NOT_AVAILABLE = ("not available: Tinfoil speech enclaves are router-only; add when direct attested access "
                 "exists")


class TinfoilSpeech(SpeechToText, TextToSpeech):
    name = "tinfoil"
    available = False

    def __init__(self, *args, **kwargs) -> None:
        raise VoiceError(f"TinfoilSpeech is {NOT_AVAILABLE}")

    def transcribe(self, pcm, rate: int) -> str:  # pragma: no cover - cannot be constructed
        raise VoiceError(NOT_AVAILABLE)

    def synthesize(self, text: str):  # pragma: no cover
        raise VoiceError(NOT_AVAILABLE)

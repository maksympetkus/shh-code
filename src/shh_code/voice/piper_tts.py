"""Text-to-speech with Piper (piper-tts), on onnxruntime's CPU provider.

The voice is loaded from the verified .onnx file and its .onnx.json config, both pinned in models.py. The
English voices offered here phonemize with the espeak-ng data bundled in the wheel, so Piper fetches
nothing; its download_dir (only used for Chinese voices) points at the voice cache rather than the
current directory, just in case.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import TTS_MODULES, Audio, ModelError, TextToSpeech, require_extra


class PiperTTS(TextToSpeech):
    name = "Piper"

    def __init__(self, model_path, config_path, speed: float = 1.0) -> None:
        require_extra(TTS_MODULES["piper"])
        try:
            import onnxruntime

            onnxruntime.set_default_logger_severity(3)  # errors only; its warnings would land in the terminal
        except Exception:  # noqa: BLE001
            pass
        from piper import PiperVoice

        try:
            self._voice = PiperVoice.load(str(model_path), config_path=str(config_path),
                                          download_dir=str(Path(model_path).parent))
        except Exception as e:  # noqa: BLE001
            raise ModelError(f"Piper could not load {model_path}: {e}") from None
        self.rate = int(self._voice.config.sample_rate)
        self._base_scale = float(getattr(self._voice.config, "length_scale", 1.0) or 1.0)
        self.speed = 1.0
        self._syn_config: Any = None
        if speed != 1.0:
            note = self.set_speed(speed)
            if note is not None:
                raise ModelError(f"voice.speed: {note}")

    def set_speed(self, speed: float) -> str | None:
        """Piper's length_scale (the voice's own scale divided by `speed`: a shorter scale speaks faster), from
        the next sentence on. A piper-tts without SynthesisConfig keeps its pace and says so."""
        try:
            from piper import SynthesisConfig

            config = None if speed == 1.0 else SynthesisConfig(length_scale=self._base_scale / speed)
        except (ImportError, TypeError):
            return "this piper-tts cannot change the speed (no length_scale)"
        self._syn_config = config
        self.speed = float(speed)
        return None

    def synthesize(self, text: str) -> Audio:
        import numpy as np

        chunks = [c.audio_int16_array for c in self._voice.synthesize(text, syn_config=self._syn_config)]
        if not chunks:
            return Audio(np.zeros(0, dtype=np.float32), self.rate)
        samples = np.concatenate(chunks).astype(np.float32) / 32768.0
        return Audio(samples, self.rate)

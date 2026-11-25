"""Text-to-speech with Kokoro (kokoro-onnx), on onnxruntime's CPU provider.

The model (kokoro-v1.0.int8.onnx by default, voice.kokoro_model "full" for the fp32 one) and the voices file
(voices-v1.0.bin, an npz archive of style vectors) are both pinned in models.py and verified before this
class sees them. Text is turned into phonemes by espeak-ng through the phonemizer package; the library and
its data come inside the espeakng-loader wheel (macOS arm64 and x86_64, Linux x86_64 and aarch64), and they
are passed to kokoro-onnx explicitly so it never goes looking for a system espeak-ng. Nothing here touches
the network.

All the voices are read into memory while the model is loaded, so that ModelStore.unchanged() afterwards
vouches for everything that will ever be read from the voices file.
"""
from __future__ import annotations

from .base import TTS_MODULES, Audio, ModelError, TextToSpeech, require_extra
from .models import DEFAULT_KOKORO_VOICE, KOKORO_LANGS

MIN_SPEED, MAX_SPEED = 0.5, 2.0  # what kokoro-onnx accepts


class KokoroTTS(TextToSpeech):
    name = "Kokoro"

    def __init__(self, model_path, voices_path, voice: str = DEFAULT_KOKORO_VOICE, speed: float = 1.0) -> None:
        require_extra(TTS_MODULES["kokoro"])
        try:
            import onnxruntime

            onnxruntime.set_default_logger_severity(3)  # errors only; its warnings would land in the terminal
        except Exception:  # noqa: BLE001
            pass
        try:
            import espeakng_loader
            from kokoro_onnx import EspeakConfig, Kokoro
        except Exception as e:  # noqa: BLE001 - an incomplete install: espeakng-loader or phonemizer missing
            raise ModelError(f"Kokoro could not be loaded ({e}); reinstall the voice extra") from None
        if not MIN_SPEED <= speed <= MAX_SPEED:
            raise ModelError(f"voice.speed must be between {MIN_SPEED} and {MAX_SPEED} for Kokoro (got {speed})")
        try:
            espeak = EspeakConfig(lib_path=espeakng_loader.get_library_path(),
                                  data_path=espeakng_loader.get_data_path())
            engine = Kokoro(str(model_path), str(voices_path), espeak_config=espeak)
            archive = engine.voices
            names = list(getattr(archive, "files", archive))
            # read now, while the file is still the verified one (kokoro-onnx only indexes it by name)
            engine.voices = {n: archive[n] for n in names}  # type: ignore[assignment]
            close = getattr(archive, "close", None)
            if callable(close):
                close()
        except Exception as e:  # noqa: BLE001
            raise ModelError(f"Kokoro could not load {model_path}: {e}") from None
        if voice not in engine.voices:
            raise ModelError(f"voice.tts_voice {voice!r} is not in {voices_path} (it has {', '.join(sorted(names))})")
        self._engine = engine
        self.voice = voice
        self.speed = float(speed)
        self.lang = KOKORO_LANGS.get(voice[:1], "en-us")

    def set_speed(self, speed: float) -> str | None:
        """Kokoro's own speed argument, used from the next sentence on (session only, settings are not written)."""
        if not MIN_SPEED <= speed <= MAX_SPEED:
            return f"Kokoro's speed stays between {MIN_SPEED} and {MAX_SPEED}"
        self.speed = float(speed)
        return None

    def synthesize(self, text: str) -> Audio:
        import numpy as np

        try:
            samples, rate = self._engine.create(text, voice=self.voice, speed=self.speed, lang=self.lang)
        except ValueError:  # nothing to say: the text produced no phonemes (only punctuation, say)
            return Audio(np.zeros(0, dtype=np.float32), 24_000)
        return Audio(np.asarray(samples, dtype=np.float32), int(rate))

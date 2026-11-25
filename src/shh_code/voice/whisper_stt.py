"""Speech-to-text with whisper.cpp, through the pywhispercpp bindings.

The model is always given as a path to a file that models.py has just verified, never as a model name:
pywhispercpp downloads a model only when it is handed one of its own names (utils.download_model checks the
name against constants.AVAILABLE_MODELS first), and a full path is never one of those, so it cannot fetch
anything. Importing it creates no files either (MODELS_DIR is only a path until a download).

whisper.cpp logs to stderr from C. Its log callback is pointed at a small in-memory buffer instead, which
keeps the terminal clean and tells us whether the Metal (GPU) backend came up, for the banner. A model
file that whisper.cpp cannot parse does not raise in pywhispercpp (the context is just NULL), so that is
checked here.
"""
from __future__ import annotations

import atexit
import collections
import re
import threading
from typing import Any

from .base import STT_MODULES, ModelError, SpeechToText, require_extra

RATE = 16_000  # what whisper expects
_LOG: collections.deque[str] = collections.deque(maxlen=400)
_NOISE = re.compile(r"^\s*[\[(][^\])]*[\])]\s*$")  # "[BLANK_AUDIO]", "(silence)", "[Music]"


def _log(*args) -> None:
    if args and isinstance(args[-1], str):
        _LOG.append(args[-1])


def _unhook_log() -> None:
    """At exit, hand whisper.cpp back its own logger. Left in place, the Python callback outlives the
    interpreter: whisper.cpp's static clean-up after Python has shut down logs through it (or the bindings drop
    their reference to it) without the GIL, and the process aborts with "PyThreadState_Get" instead of exiting."""
    import _pywhispercpp

    _pywhispercpp.whisper_log_set(None)


_hooked = False


def resample(samples, src: int, dst: int):
    """Linear resampling of mono float samples (numpy); plenty for speech going into whisper."""
    import numpy as np

    x = np.asarray(samples, dtype=np.float32)
    if src == dst or x.size == 0:
        return x
    n = max(1, int(round(x.size * dst / src)))
    return np.interp(np.linspace(0, x.size - 1, n), np.arange(x.size), x).astype(np.float32)


class WhisperCppSTT(SpeechToText):
    name = "whisper.cpp"

    def __init__(self, model_path, *, english_only: bool = True, threads: int | None = None) -> None:
        require_extra(STT_MODULES)
        import _pywhispercpp
        from pywhispercpp.model import Model

        global _hooked
        _pywhispercpp.whisper_log_set(_log)
        if not _hooked:
            atexit.register(_unhook_log)
            _hooked = True
        _LOG.clear()
        params: dict[str, Any] = dict(print_progress=False, print_realtime=False, print_timestamps=False,
                                      no_context=True, language="en" if english_only else "auto")
        if threads:
            params["n_threads"] = threads
        try:
            self._model: Any = Model(str(model_path), redirect_whispercpp_logs_to=False, **params)
        except Exception as e:  # noqa: BLE001 - whatever the bindings raise, voice just turns off
            raise ModelError(f"whisper.cpp could not load {model_path}: {e}") from None
        logs = " ".join(_LOG).lower()
        # a file whisper.cpp cannot read does not raise: the bindings hand back a context wrapping NULL, and
        # only the log says so (pywhispercpp 1.5.1), so both are checked
        if getattr(self._model, "_ctx", None) is None or "failed to load model" in logs or "invalid model" in logs:
            self._model = None
            raise ModelError(f"whisper.cpp could not load {model_path} (not a ggml model?)")
        self.gpu = "metal" in logs and ("ggml_metal_init" in logs or "using metal" in logs)
        # one whisper.cpp context must never run two transcriptions at once: an abandoned one (Ctrl-C during
        # "transcribing…") keeps running in its thread, and the next must wait for it
        self._lock = threading.Lock()

    @property
    def description(self) -> str:
        return "whisper.cpp on " + ("Metal (GPU)" if self.gpu else "the CPU")

    def transcribe(self, pcm, rate: int) -> str:
        import numpy as np

        audio = np.clip(resample(pcm, rate, RATE), -1.0, 1.0).astype(np.float32, copy=False)
        audio = np.ascontiguousarray(audio)
        if audio.size < RATE // 10:
            return ""
        with self._lock:
            segments = self._model.transcribe(audio)
        parts = [s.text.strip() for s in segments if s.text and not _NOISE.match(s.text)]
        return " ".join(p for p in parts if p).strip()

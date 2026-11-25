"""Microphone and speaker through python-sounddevice (PortAudio; the macOS wheel bundles the library).

Recording collects 16 kHz mono float32 blocks in a list in memory and returns them joined; nothing is
written anywhere. Playback feeds an output stream from a callback, so an interrupt can stop the sound
within one block (abort() drops what is queued in the device instead of letting it drain). A pause (the
`hold` event) makes the callback write silence without moving its read position, so the device stays open,
nothing is dropped, and resuming goes on from the sample where it stopped; what the device had already
buffered (one block, a few milliseconds) still plays out.

macOS answers a microphone it has not been allowed to use with silence, not an error: the stream runs and
every sample is 0.0. The caller checks for that (base.all_zero) and says where the permission lives.
"""
from __future__ import annotations

import threading
import time
from collections.abc import Callable

from .base import STT_MODULES, Audio, AudioIO, NoDevice, VoiceError, require_extra, wait_while_held

RECORD_RATE = 16_000
MAX_SECONDS = 300  # a forgotten recording stops itself after five minutes


def _sounddevice():
    require_extra(STT_MODULES)
    try:
        import sounddevice
    except OSError as e:  # PortAudio itself could not be loaded (Linux without libportaudio2)
        raise NoDevice(f"the audio library PortAudio could not be loaded ({e}); voice needs it for the "
                       "microphone and speaker") from None
    return sounddevice


class SoundDeviceIO(AudioIO):
    name = "sounddevice"

    def __init__(self, device_in: str | int | None = None, device_out: str | int | None = None) -> None:
        self.sd = _sounddevice()
        self.device_in = device_in
        self.device_out = device_out
        self.check()

    def check(self) -> None:
        """Raise NoDevice unless the chosen (or default) input and output devices can be opened."""
        sd = self.sd
        try:
            sd.check_input_settings(device=self.device_in, channels=1, samplerate=RECORD_RATE, dtype="float32")
        except Exception as e:  # noqa: BLE001 - PortAudioError, ValueError for an unknown name
            which = f"the input device {self.device_in!r} (voice.device_in)" if self.device_in is not None \
                else "a microphone"
            raise NoDevice(f"no usable microphone: {which} cannot record ({e})") from None
        try:
            sd.check_output_settings(device=self.device_out, channels=1, dtype="float32")
        except Exception as e:  # noqa: BLE001
            which = f"the output device {self.device_out!r} (voice.device_out)" if self.device_out is not None \
                else "a speaker or headphones"
            raise NoDevice(f"no usable audio output: {which} cannot play ({e})") from None

    def record(self, stop: threading.Event, on_level: Callable[[float], None] | None = None) -> Audio:
        import numpy as np

        blocks: list = []
        capped = False

        def callback(indata, frames, when, status) -> None:
            block = indata[:, 0].copy()
            blocks.append(block)
            if on_level is not None and block.size:
                on_level(float(np.sqrt(np.mean(block * block))))

        try:
            with self.sd.InputStream(samplerate=RECORD_RATE, channels=1, dtype="float32", device=self.device_in,
                                     callback=callback):
                started = time.monotonic()
                while not stop.wait(0.05):
                    if time.monotonic() - started > MAX_SECONDS:
                        capped = True
                        stop.set()
                        break
        except Exception as e:  # noqa: BLE001
            raise NoDevice(f"recording failed: {e}") from None
        samples = np.concatenate(blocks) if blocks else np.zeros(0, dtype=np.float32)
        return Audio(samples, RECORD_RATE, capped=capped)

    def play(self, audio: Audio, interrupt: threading.Event, hold: threading.Event | None = None) -> bool:
        import numpy as np

        data = np.asarray(audio.samples, dtype=np.float32)
        if data.size == 0:
            return True
        if not wait_while_held(hold, interrupt):  # paused before the sentence started: no stream yet
            return False
        pos = [0]
        finished = threading.Event()

        def callback(outdata, frames, when, status) -> None:
            if hold is not None and hold.is_set():  # paused: silence, and the position stays where it is
                outdata[:, 0] = 0.0
                return
            chunk = data[pos[0]:pos[0] + frames]
            outdata[:len(chunk), 0] = chunk
            outdata[len(chunk):, 0] = 0.0
            pos[0] += frames
            if pos[0] >= data.size:
                raise self.sd.CallbackStop

        try:
            stream = self.sd.OutputStream(samplerate=audio.rate, channels=1, dtype="float32",
                                          device=self.device_out, callback=callback,
                                          finished_callback=finished.set)
        except Exception as e:  # noqa: BLE001
            raise VoiceError(f"cannot play audio: {e}") from None
        with stream:
            while not finished.wait(0.03):
                if interrupt.is_set():
                    stream.abort()
                    return False
        return not interrupt.is_set()

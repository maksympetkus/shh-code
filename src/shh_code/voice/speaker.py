"""Speaking replies: a worker thread that synthesizes and plays sentences, and the gate in front of it.

The hard rule is that nothing is ever spoken that the backend has not authenticated. ReplySpeech enforces it
with the backend's `per_chunk_authenticated` property (backends/base.py, False unless a backend says
otherwise):

  * per-chunk (Tinfoil): every chunk the agent hands over was already authenticated when it was decrypted,
    so sentences are spoken as soon as they are complete, while the reply streams;
  * otherwise (no such backend today): the decrypted text would only be authenticated once the whole reply
    has been checked after the stream ends, so it is held here and spoken only after commit(), which the
    agent calls once that check has passed.

feed() gets exactly the reply text the screen has shown, through ui.on_shown (raw mode: as it is written;
Markdown mode: each block once rendered), so held-back text that a later failure discards is never heard. That
is the main agent's reply after the tool-call filter, never tool-call JSON, never reasoning, never a
sub-agent's output (sub-agents get no ReplySpeech).
abort() (a failed verification, Ctrl-C, a backend error) drops the held text, stops the sound at once and
throws away every queued sentence.

Synthesis and playback run on the Speaker's own thread, so the streaming display never waits for audio.
Each stop() starts a new generation: sentences queued before it are skipped even if the worker already
took one off the queue, and the interrupt event of the old generation cuts off what is playing.

Playback controls (voice/session.py maps the keys onto them): pause() sets the hold event that the audio
output (or the say process, by SIGSTOP) honours without dropping anything, while the queue keeps filling, so
the agent never waits; skip() and repeat() set only the current sentence's own interrupt, and repeat plays
the same sentence again; change_speed() asks the engine to use a new speed from the next sentence on.
progress() is what the status line shows: sentence N of those queued so far for the reply, paused or not.
"""
from __future__ import annotations

import collections
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from .base import AudioIO, TextToSpeech
from .speechtext import SpeechText

SPOKEN_KEPT = 16
GRACE = 0.6  # seconds after speech ended in which an Enter still counts as "stop speaking"
MIN_SPEED, MAX_SPEED, SPEED_STEP = 0.5, 2.0, 0.1
NOTE_SECONDS = 3.0  # how long a note ("slowest already", "Piper cannot change speed") stays on the status line
SKIP, REPEAT = "skip", "repeat"


@dataclass(frozen=True)
class Progress:
    """What the status line shows while speaking: sentence `index` of the `total` queued for this reply."""
    index: int
    total: int
    paused: bool
    speed: float
    note: str = ""


class Speaker:
    def __init__(self, tts: TextToSpeech, audio: AudioIO, on_error: Callable[[Exception], None] | None = None,
                 on_change: Callable[[], None] | None = None, clock: Callable[[], float] = time.monotonic) -> None:
        self.tts = tts
        self.audio = audio
        self.on_error = on_error
        self.on_change = on_change  # called (on any thread) whenever what the status line shows changes
        self._clock = clock
        self._lock = threading.Lock()
        self._queue: queue.Queue = queue.Queue()
        self._gen = 0
        self._cancel = threading.Event()
        self._hold = threading.Event()  # set while paused: playback holds where it is
        self._item: threading.Event | None = None  # the interrupt of the sentence playing now
        self._action: str | None = None  # why that interrupt was set: SKIP, REPEAT, or None (a stop)
        self._index = 0  # the number of the sentence playing (or last played) within this reply
        self._total = 0  # sentences queued for this reply so far
        self._busy = False
        self._last_active = 0.0
        self._closed = False
        self.speed = float(getattr(tts, "speed", 1.0) or 1.0)
        self._note, self._note_until = "", 0.0
        # the last few sentences that played to the end, for tests; a long session does not pile them up
        self.spoken: collections.deque[str] = collections.deque(maxlen=SPOKEN_KEPT)
        self._thread = threading.Thread(target=self._run, name="voice-speaker", daemon=True)
        self._thread.start()

    def say(self, sentence: str) -> None:
        with self._lock:
            if self._closed:
                return
            self._total += 1
            self._queue.put((self._gen, sentence, self._total))
        self._changed()

    def new_reply(self) -> None:
        """The next sentences start a new reply: numbering starts again at 1 (only once nothing is queued)."""
        with self._lock:
            if not self._busy and self._queue.empty():
                self._index = self._total = 0

    def stop(self) -> bool:
        """Stop speaking now and drop everything queued. True if it was speaking (or had just stopped)."""
        with self._lock:
            was = self._busy or not self._queue.empty() or self._clock() - self._last_active < GRACE
            self._gen += 1
            old, self._cancel = self._cancel, threading.Event()
            while True:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
            old.set()
            if self._item is not None:
                self._action = None
                self._item.set()
            self._hold.clear()  # a stop is never left paused: the next reply plays
            self._index = self._total = 0
            self._last_active = 0.0
        self._changed()
        return was

    # ------------------------------------------------------------------ playback controls

    @property
    def paused(self) -> bool:
        return self._hold.is_set()

    def pause(self) -> bool:
        """Hold the sound where it is; the queued sentences wait. False if nothing is being spoken."""
        if not self.speaking():
            return False
        self._hold.set()
        self._changed()
        return True

    def resume(self) -> bool:
        was = self._hold.is_set()
        self._hold.clear()
        self._changed()
        return was

    def toggle_pause(self) -> bool:
        """Space: pause or resume. True if it is paused now."""
        if self._hold.is_set():
            self.resume()
            return False
        return self.pause()

    def skip(self) -> bool:
        """Right arrow: drop the rest of this sentence and go on with the next one (and out of a pause)."""
        return self._cut(SKIP)

    def repeat(self) -> bool:
        """Left arrow: say the current sentence again from its start (and out of a pause)."""
        return self._cut(REPEAT)

    def _cut(self, action: str) -> bool:
        with self._lock:
            if self._item is None:
                return False
            self._action = action
            self._item.set()
            self._hold.clear()
        self._changed()
        return True

    def change_speed(self, steps: int) -> float:
        """+ / -: `steps` of SPEED_STEP within MIN_SPEED..MAX_SPEED, from the next sentence on, for this session
        only. Returns the speed now; a note says why when it did not change."""
        new = round(min(MAX_SPEED, max(MIN_SPEED, self.speed + steps * SPEED_STEP)), 1)
        if new == self.speed:
            self._set_note("fastest already" if steps > 0 else "slowest already")
            return self.speed
        try:
            note = self.tts.set_speed(new)
        except Exception as e:  # noqa: BLE001 - a voice that cannot take it keeps its speed
            note = str(e) or type(e).__name__
        if note:
            self._set_note(note)
        else:
            self.speed = new
            self._set_note("")
        return self.speed

    def _set_note(self, note: str) -> None:
        self._note, self._note_until = note, self._clock() + NOTE_SECONDS
        self._changed()

    def progress(self) -> Progress | None:
        """What the status line shows, or None when nothing is being spoken."""
        with self._lock:
            active = self._busy or not self._queue.empty()
            if not active:
                return None
            note = self._note if self._clock() < self._note_until else ""
            return Progress(max(1, self._index), max(self._total, self._index, 1), self._hold.is_set(),
                            self.speed, note)

    def _changed(self) -> None:
        if self.on_change is not None:
            try:
                self.on_change()
            except Exception:  # noqa: BLE001 - a redraw must never break playback
                pass

    # ------------------------------------------------------------------ state

    def speaking(self) -> bool:
        with self._lock:
            return self._busy or not self._queue.empty()

    def wait_idle(self, timeout: float = 5.0) -> bool:
        """Wait until everything queued has been played (or skipped); for tests and the end of a run."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if not self.speaking():
                return True
            time.sleep(0.01)
        return False

    def close(self) -> None:
        """Stop, and wait (briefly) for the worker, so a paused say process is resumed and ended before exit."""
        self.stop()
        with self._lock:
            self._closed = True
            self._queue.put(None)
        if self._thread is not threading.current_thread():
            self._thread.join(3.0)

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            gen, text, number = item
            with self._lock:
                if gen != self._gen:
                    continue
                self._busy = True
                cancel = self._cancel
            try:
                self._play(gen, text, number, cancel)
            except Exception as e:  # noqa: BLE001 - a broken device must not kill the thread or the turn
                self.stop()
                if self.on_error is not None:
                    try:
                        self.on_error(e)
                    except Exception:  # noqa: BLE001
                        pass
            finally:
                with self._lock:
                    self._busy = False
                    self._item = None
                    if not cancel.is_set():  # a stopped sentence must not make the next Enter a "stop" too
                        self._last_active = self._clock()
                self._changed()

    def _play(self, gen: int, text: str, number: int, cancel: threading.Event) -> None:
        """Synthesize and play one sentence (or, for macOS say, run the program) until it ends, is stopped
        (cancel), skipped, or repeated (played again from the start)."""
        while True:
            with self._lock:
                if cancel.is_set() or gen != self._gen:
                    return
                interrupt = threading.Event()  # this sentence's own: skip and repeat cut only it
                self._item, self._action = interrupt, None
                self._index = number
            self._changed()
            done = self.tts.speak(text, self.audio, interrupt, self._hold)
            with self._lock:
                action, self._item, self._action = self._action, None, None
            if action == REPEAT:
                continue
            if done and not interrupt.is_set():
                self.spoken.append(text)
            return


class ReplySpeech:
    """What the agent talks to (agent.speech): begin() per reply, feed() with the shown text, then commit()
    after the reply passed verification or abort() when it did not.

    Every sentence that passes the gate is also kept for /replay: the sentences of the latest turn that had
    any (new_turn() starts a turn). Muted, the sentences are kept but not spoken, so /voice mute keeps
    push-to-talk and the text on screen while the speaker stays quiet, and /replay can still say them."""

    def __init__(self, speaker: Speaker) -> None:
        self.speaker = speaker
        self.per_chunk = False
        self.muted = False
        self._text = SpeechText()
        self._held: list[str] = []
        self._turn: list[str] = []
        self.last: list[str] = []  # the latest turn's sentences that passed the gate, for /replay

    def new_turn(self) -> None:
        """A message was sent: what is said from now on is the turn /replay will repeat."""
        self._turn = []
        new_reply = getattr(self.speaker, "new_reply", None)
        if new_reply is not None:
            new_reply()

    def begin(self, per_chunk_authenticated: bool) -> None:
        self.per_chunk = bool(per_chunk_authenticated)
        self._text = SpeechText()
        self._held = []

    def _say(self, sentence: str) -> None:
        if not self._turn:
            self.last = self._turn  # this turn has something to say: it is the one /replay repeats now
        self._turn.append(sentence)
        if not self.muted:
            self.speaker.say(sentence)

    def feed(self, text: str) -> None:
        if not text:
            return
        if self.per_chunk:
            for sentence in self._text.feed(text):
                self._say(sentence)
        else:
            self._held.append(text)  # not authenticated until the whole reply is

    def commit(self) -> None:
        """The reply passed verification: speak the rest (or, end-authenticated, all of it)."""
        if self.per_chunk:
            sentences = self._text.finish()
        else:
            t = SpeechText()
            sentences = t.feed("".join(self._held)) + t.finish()
        self._held = []
        self._text = SpeechText()
        for sentence in sentences:
            self._say(sentence)

    def abort(self) -> None:
        """Verification failed, Ctrl-C or a backend error: drop what is held, stop and clear the queue."""
        self._held = []
        self._text = SpeechText()
        self.speaker.stop()

    def replay(self) -> int:
        """/replay: say the last turn's sentences again (even when muted: it was asked for). Returns how many."""
        sentences = list(self.last)
        self.speaker.stop()
        new_reply = getattr(self.speaker, "new_reply", None)
        if new_reply is not None:
            new_reply()
        for sentence in sentences:
            self.speaker.say(sentence)
        return len(sentences)

"""Playback controls for spoken replies: pause/resume without losing audio, skip, repeat, speed per backend,
mute and /replay, the keys (only on an empty input line) and say's SIGSTOP/SIGCONT. Fake engines only."""
import os
import signal
import sys
import textwrap
import threading
import time
from types import SimpleNamespace

import pytest

from shh_code import escwatch, speechkeys
from shh_code.voice import say_tts, speaker as speaker_mod
from shh_code.voice.base import Audio
from shh_code.voice.session import VoiceMode
from shh_code.voice.speaker import ReplySpeech, Speaker
from shh_code.voice_cli import replay_command, voice_command

sys.path.insert(0, os.path.dirname(__file__))
from test_voice_tts import FakeProc, make_say
from voice_fakes import FakeAudio, FakeSpeaker, FakeSTT, FakeTTS


def wait_for(cond, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.005)
    return cond()


class CountingTTS(FakeTTS):
    """Each sentence is N distinct samples, so what reached the output can be compared exactly."""

    def __init__(self, n=40) -> None:
        super().__init__()
        self.n = n
        self.speeds: list[float] = []
        self.speed = 1.0

    def synthesize(self, text):
        self.said.append(text)
        self.speeds.append(self.speed)
        return Audio([(text, i) for i in range(self.n)], 8)

    def set_speed(self, speed):
        self.speed = speed
        return None


@pytest.fixture
def ticking():
    audio = FakeAudio()
    audio.tick = 0.002
    tts = CountingTTS()
    sp = Speaker(tts, audio)
    yield sp, tts, audio
    sp.close()


@pytest.fixture(autouse=True)
def _no_controls():
    yield
    speechkeys.install(None)
    FakeProc.refuse_signals = False


# ---------------------------------------------------------------- pause, skip, repeat

def test_pause_and_resume_drop_no_frames_and_do_not_block_say(ticking):
    sp, tts, audio = ticking
    sp.say("One.")
    assert wait_for(lambda: len(audio.out) > 5)
    assert sp.pause() and sp.paused
    time.sleep(0.03)
    stuck = len(audio.out)
    started = time.monotonic()
    sp.say("Two.")  # queued while paused: returns at once
    assert time.monotonic() - started < 0.05
    time.sleep(0.05)
    assert len(audio.out) == stuck and 0 < stuck < 40 and audio.held_ticks > 0
    p = sp.progress()
    assert (p.index, p.total, p.paused) == (1, 2, True)
    assert sp.toggle_pause() is False and not sp.paused
    assert sp.wait_idle(3)
    assert audio.out == [("One.", i) for i in range(40)] + [("Two.", i) for i in range(40)]
    assert list(sp.spoken) == ["One.", "Two."] and sp.progress() is None


def test_skip_goes_on_with_the_next_sentence(ticking):
    sp, tts, audio = ticking
    sp.say("One.")
    sp.say("Two.")
    assert wait_for(lambda: len(audio.out) > 3)
    sp.pause()
    assert sp.skip() and not sp.paused  # skipping also resumes
    assert sp.wait_idle(3)
    assert list(sp.spoken) == ["Two."]
    assert [x for x in audio.out if x[0] == "Two."] == [("Two.", i) for i in range(40)]
    assert len([x for x in audio.out if x[0] == "One."]) < 40


def test_repeat_says_the_current_sentence_again_from_its_start(ticking):
    sp, tts, audio = ticking
    sp.say("One.")
    assert wait_for(lambda: len(audio.out) > 10)
    assert sp.repeat()
    assert sp.wait_idle(3)
    assert tts.said == ["One.", "One."] and list(sp.spoken) == ["One."]
    cut = audio.out.index(("One.", 0), 1)  # the second start
    assert audio.out[cut:] == [("One.", i) for i in range(40)] and 10 <= cut < 40


def test_skip_and_repeat_need_a_sentence_playing():
    sp = Speaker(FakeTTS(), FakeAudio())
    try:
        assert sp.skip() is False and sp.repeat() is False and sp.pause() is False
    finally:
        sp.close()


def test_stop_while_paused_stops_cleanly_and_the_next_reply_is_not_paused(ticking):
    sp, tts, audio = ticking
    sp.say("One.")
    sp.say("Two.")
    assert wait_for(lambda: len(audio.out) > 2)
    sp.pause()
    assert sp.stop() is True
    assert sp.wait_idle(2) and not sp.paused and list(sp.spoken) == []
    sp.say("Three.")
    assert sp.wait_idle(3) and list(sp.spoken) == ["Three."]


def test_close_while_paused_ends_the_worker():
    audio = FakeAudio()
    audio.tick = 0.002
    sp = Speaker(CountingTTS(), audio)
    sp.say("One.")
    assert wait_for(lambda: len(audio.out) > 2)
    sp.pause()
    started = time.monotonic()
    sp.close()
    assert not sp._thread.is_alive() and time.monotonic() - started < 2


# ---------------------------------------------------------------- speed

def test_speed_steps_clamp_and_apply_from_the_next_sentence(ticking):
    sp, tts, audio = ticking
    assert sp.change_speed(+1) == 1.1 and tts.speed == 1.1
    for _ in range(20):
        sp.change_speed(+1)
    assert sp.speed == 2.0
    sp.say("Fast.")
    assert wait_for(lambda: audio.out)  # synthesized at 2.0; changes from here on are for the next sentence
    sp.change_speed(+1)
    assert sp.progress().note == "fastest already"
    for _ in range(30):
        sp.change_speed(-1)
    assert sp.speed == 0.5 and sp.change_speed(-1) == 0.5
    assert sp.wait_idle(3) and tts.speeds[0] == 2.0


def test_a_voice_without_speed_control_keeps_its_speed_with_a_note():
    sp = Speaker(FakeTTS(), FakeAudio(hold=True))
    try:
        sp.say("Hello.")
        assert wait_for(lambda: sp.progress() is not None)
        assert sp.change_speed(+1) == 1.0
        assert "cannot change" in sp.progress().note
    finally:
        sp.close()


def test_kokoro_speed():
    from shh_code.voice.kokoro_tts import KokoroTTS

    tts = object.__new__(KokoroTTS)
    tts.speed = 1.0
    assert tts.set_speed(1.3) is None and tts.speed == 1.3
    assert tts.set_speed(2.5) is not None and tts.speed == 1.3


def test_piper_speed_uses_length_scale(monkeypatch):
    pytest.importorskip("piper")
    import piper

    from shh_code.voice.piper_tts import PiperTTS

    tts = object.__new__(PiperTTS)
    tts._base_scale, tts.speed, tts._syn_config = 1.2, 1.0, None
    assert tts.set_speed(1.5) is None and tts._syn_config.length_scale == pytest.approx(0.8)
    assert tts.set_speed(1.0) is None and tts._syn_config is None
    monkeypatch.delattr(piper, "SynthesisConfig")
    note = tts.set_speed(1.2)
    assert "cannot change the speed" in note and tts.speed == 1.0


def test_say_speed_scales_the_rate():
    tts = make_say()
    assert tts.set_speed(1.2) is None and tts.argv == ["/usr/bin/say", "-r", "210"]
    assert tts.set_speed(1.0) is None and tts.argv == ["/usr/bin/say"]  # the voice's own rate


# ---------------------------------------------------------------- say: SIGSTOP / SIGCONT

def test_say_pause_stops_and_continues_the_process():
    tts = make_say(runs=0.15)
    hold, interrupt = threading.Event(), threading.Event()
    box = {}
    t = threading.Thread(target=lambda: box.setdefault("ok", tts.speak("Hello.", FakeAudio(), interrupt, hold)))
    t.start()
    assert wait_for(lambda: FakeProc.made)
    hold.set()
    proc = FakeProc.made[0]
    assert wait_for(lambda: proc.stopped)
    time.sleep(0.25)  # longer than the sentence: paused time does not count
    assert t.is_alive() and proc.poll() is None
    hold.clear()
    t.join(3)
    assert box["ok"] is True and proc.signals == [signal.SIGSTOP, signal.SIGCONT]
    assert tts.paused_by_signal == 1 and tts.restarts == 0 and not proc.killed.is_set()


def test_say_interrupted_while_paused_is_continued_before_it_is_killed():
    tts = make_say(runs=None)
    sp = Speaker(tts, FakeAudio())
    errors = []
    sp.on_error = errors.append
    sp.say("This goes on.")
    assert wait_for(lambda: FakeProc.made)
    sp.pause()
    proc = FakeProc.made[0]
    assert wait_for(lambda: proc.stopped)
    sp.close()  # exit while paused
    assert proc.killed.is_set() and proc.signals[-1] == signal.SIGCONT and not proc.stopped
    assert errors == [] and not say_tts._live


def test_say_without_signals_restarts_the_sentence_after_the_pause():
    tts = make_say(runs=0.1)
    FakeProc.refuse_signals = True
    hold, interrupt = threading.Event(), threading.Event()
    box = {}
    t = threading.Thread(target=lambda: box.setdefault("ok", tts.speak("Hello.", FakeAudio(), interrupt, hold)))
    t.start()
    assert wait_for(lambda: FakeProc.made)
    hold.set()
    assert wait_for(lambda: FakeProc.made[0].killed.is_set())
    time.sleep(0.05)
    assert len(FakeProc.made) == 1  # nothing new starts while paused
    hold.clear()
    t.join(3)
    assert box["ok"] is True and tts.restarts == 1 and len(FakeProc.made) == 2


def test_the_atexit_sweep_continues_and_kills_a_stopped_say():
    proc = FakeProc(["/usr/bin/say"], runs=None)
    proc.stopped = True
    say_tts._live.add(proc)
    try:
        say_tts._sweep()
    finally:
        say_tts._live.discard(proc)
    assert proc.signals == [signal.SIGCONT] and proc.killed.is_set()


# ---------------------------------------------------------------- mute, /replay

def test_mute_keeps_the_sentences_and_replay_speaks_them():
    fake = FakeSpeaker()
    rs = ReplySpeech(fake)
    rs.new_turn()
    rs.begin(True)
    rs.muted = True
    rs.feed("First one. Second one. ")
    rs.commit()
    assert fake.said == [] and rs.last == ["First one.", "Second one."]
    assert rs.replay() == 2 and fake.said == ["First one.", "Second one."]
    rs.muted = False
    rs.new_turn()  # a turn that says nothing keeps the last one for /replay
    assert rs.last == ["First one.", "Second one."]
    rs.begin(True)
    rs.feed("Third. ")
    rs.commit()
    assert rs.last == ["Third."] and fake.said[-1] == "Third."


def test_held_text_that_is_aborted_is_never_replayed():
    fake = FakeSpeaker()
    rs = ReplySpeech(fake)
    rs.new_turn()
    rs.begin(False)  # end-authenticated: nothing is spoken before commit()
    rs.feed("Unverified. ")
    rs.abort()
    assert rs.last == [] and rs.replay() == 0 and fake.said == []


class FakeUI:
    utf8 = True

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.status = SimpleNamespace(segments={}, set_segment=self._seg)

    def _seg(self, name, fn, first=False):
        if fn is None:
            self.status.segments.pop(name, None)
        else:
            self.status.segments[name] = fn

    def info(self, text):
        self.lines.append(text)

    success = warn = info


@pytest.fixture
def voice():
    ui = FakeUI()
    audio = FakeAudio()
    audio.tick = 0.002
    vm = VoiceMode(ui, FakeSTT(), CountingTTS(), audio, description="fake")
    agent = SimpleNamespace(speech=None, permissions=SimpleNamespace(before_ask=None))
    from shh_code.voice_cli import attach

    attach(agent, vm)
    sessions = SimpleNamespace(voice=vm, incognito=True)
    yield vm, ui, agent, sessions
    vm.close()


def test_voice_mute_unmute_and_replay_commands(voice):
    vm, ui, agent, sessions = voice
    voice_command("mute", agent, ui, sessions)
    assert vm.muted and "muted" in ui.lines[-1]
    agent.speech.new_turn()
    agent.speech.begin(True)
    agent.speech.feed("Quiet please. ")
    agent.speech.commit()
    assert not vm.speaker.speaking() and vm.audio.out == []
    voice_command("", agent, ui, sessions)
    assert "replies muted" in ui.lines[-1]
    replay_command(ui, sessions)  # spoken although muted: it was asked for
    assert vm.speaker.wait_idle(3) and list(vm.speaker.spoken) == ["Quiet please."]
    voice_command("unmute", agent, ui, sessions)
    assert not vm.muted
    agent.speech.new_turn()
    agent.speech.begin(True)
    agent.speech.feed("Loud. ")
    agent.speech.commit()
    assert vm.speaker.wait_idle(3) and list(vm.speaker.spoken)[-1] == "Loud."
    voice_command("bogus", agent, ui, sessions)
    assert "usage: /voice [on|off|mute|unmute]" in ui.lines[-1]


def test_replay_with_nothing_to_say_and_with_voice_off(voice):
    vm, ui, agent, sessions = voice
    replay_command(ui, sessions)
    assert ui.lines[-1] == "Nothing to replay yet."
    vm.on = False
    replay_command(ui, sessions)
    assert "Voice is off" in ui.lines[-1]
    voice_command("mute", agent, ui, sessions)
    assert "Voice is off" in ui.lines[-1]


def test_status_text_and_segment(voice):
    vm, ui, agent, sessions = voice
    assert vm.status_text() == "" and vm.status_variants() == []
    vm.speaker.say("One.")
    vm.speaker.say("Two.")
    assert wait_for(lambda: vm.audio.out)
    vm.speaker.pause()
    assert vm.status_text() == "🔊 sentence 1/2 · paused · Space resumes"
    assert vm.status_text(utf8=False) == "voice: sentence 1/2 - paused - Space resumes"
    assert ui.status.segments["speech"]() == [[("🔊 sentence 1/2 · paused · Space resumes", None)],
                                              [("🔊 sentence 1/2 · paused", None)]]
    vm.speaker.change_speed(+2)
    assert "1.2x" in vm.status_text()
    vm.speaker.resume()
    assert vm.status_text().endswith("Space pauses")
    assert vm.speaker.wait_idle(3) and vm.status_text() == ""
    vm.close()
    assert "speech" not in ui.status.segments and speechkeys.current() is None


def test_the_keys_map_onto_the_speaker(voice):
    vm, ui, agent, sessions = voice
    assert speechkeys.current() is vm
    assert speechkeys.press_text(" ") is False  # nothing is being spoken: the key is the user's
    vm.speaker.say("One.")
    vm.speaker.say("Two.")
    assert wait_for(lambda: vm.audio.out)
    assert speechkeys.press_text(" ") and vm.speaker.paused
    assert speechkeys.press_text(" ") and not vm.speaker.paused
    assert speechkeys.press_text("+") and vm.speaker.speed == 1.1
    assert speechkeys.press_text("-") and vm.speaker.speed == 1.0
    assert speechkeys.press_seq(b"\x1b[D")  # repeat
    assert speechkeys.press_seq(b"\x1bOC")  # skip
    assert speechkeys.press_text("x") is False
    assert speechkeys.press(speechkeys.STOP) and vm.speaker.wait_idle(2)
    assert list(vm.speaker.spoken) == ["Two."] or list(vm.speaker.spoken) == []


# ---------------------------------------------------------------- the Esc watcher: empty type-ahead only

class FakeControls:
    def __init__(self, active=True) -> None:
        self.keys: list[str] = []
        self.on = active

    def active(self):
        return self.on

    def key(self, name):
        self.keys.append(name)
        return True

    def status_text(self, utf8=True):
        return "🔊 sentence 1/1 · Space pauses" if self.on else ""


def watcher():
    return escwatch.EscWatcher(0, termios_mod=SimpleNamespace(), on_esc=lambda: None)


def test_watcher_keys_only_while_nothing_is_typed_ahead():
    c = FakeControls()
    speechkeys.install(c)
    w = watcher()
    w._dispatch([(escwatch.TEXT, " +-"), (escwatch.SEQ, b"\x1b[C"), (escwatch.SEQ, b"\x1b[D")])
    assert c.keys == ["pause", "faster", "slower", "next", "repeat"] and w.typeahead.take() == ""
    c.keys.clear()
    w._dispatch([(escwatch.TEXT, "a b+"), (escwatch.SEQ, b"\x1b[C")])
    assert c.keys == [] and w.typeahead.take() == "a b+"
    w._dispatch([(escwatch.TEXT, "x\x7f ")])  # typed and erased: the line is empty again
    assert c.keys == ["pause"]


def test_watcher_keys_are_type_ahead_when_nothing_is_spoken_and_pastes_are_text():
    c = FakeControls(active=False)
    speechkeys.install(c)
    w = watcher()
    w._dispatch([(escwatch.TEXT, " hi")])
    assert c.keys == [] and w.typeahead.take() == "hi"
    c.on = True
    w._dispatch([(escwatch.TEXT, " pasted"), (escwatch.SEQ, escwatch.PASTE_END)])
    assert c.keys == [] and w.typeahead.take() == "pasted"


def test_watcher_parses_arrows_into_keys():
    c = FakeControls()
    speechkeys.install(c)
    w = watcher()
    parser = escwatch.EscParser()
    w._dispatch(parser.feed(b"\x1b[C \x1bOD", 0.0))
    assert c.keys == ["next", "pause", "repeat"]


# ---------------------------------------------------------------- the prompt_toolkit prompt

def test_prompt_keys_only_on_an_empty_line():
    pytest.importorskip("prompt_toolkit")
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    from shh_code.ptkinput import PromptReader

    c = FakeControls()
    speechkeys.install(c)
    with create_pipe_input() as inp:
        r = PromptReader(input=inp, output=DummyOutput())
        buf = r.session.default_buffer

        def until(done) -> None:
            end = time.monotonic() + 10
            while not done() and time.monotonic() < end:
                time.sleep(0.01)

        def feed():
            # Each key is sent only once the reader has acted on the one before. Fixed sleeps raced the reader:
            # when a loaded machine delayed it past ESC_TIMEOUT, the lone Esc and the "a +" after it were read
            # together as Meta-a (prompt_toolkit's emacs "escape a"), so "stop" never came and the "a" vanished.
            until(lambda: r.session.app.is_running)
            for chunk, n in ((" ", 1), ("\x1b[C", 2), ("\x1b[D", 3), ("+", 4), ("-", 5), ("\x1b", 6)):
                inp.send_text(chunk)
                until(lambda n=n: len(c.keys) >= n)
            inp.send_text("a +")
            until(lambda: buf.text == "a +")
            inp.send_text("\x1b[D")
            until(lambda: buf.cursor_position == 2)
            inp.send_text("\r")

        threading.Thread(target=feed, daemon=True).start()
        line = r("› ")
    assert c.keys == ["pause", "next", "repeat", "faster", "slower", "stop"]
    assert line == "a +"


def test_prompt_shows_the_speech_row_only_while_speaking():
    pytest.importorskip("prompt_toolkit")
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    from shh_code.ptkinput import PromptReader

    c = FakeControls()
    speechkeys.install(c)
    with create_pipe_input() as inp:
        r = PromptReader(input=inp, output=DummyOutput())
        row = r.session.layout.container.children[-1]
        assert row.filter()
        c.on = False
        assert not row.filter()
        r.invalidate()  # no prompt running: nothing happens


PTY_SCRIPT = textwrap.dedent("""
    import sys
    from shh_code import speechkeys
    from shh_code.ptkinput import PromptReader

    class C:
        def active(self): return True
        def key(self, name):
            sys.stdout.write("[KEY " + name + "]"); sys.stdout.flush(); return True
        def status_text(self, utf8=True): return "SPEECH-ROW sentence 1/1"

    speechkeys.install(C())
    line = PromptReader()("> ")
    print("GOT[" + line + "]")
""")


def test_pty_space_is_a_key_on_an_empty_line_and_text_once_typed(tmp_path):
    pexpect = pytest.importorskip("pexpect")
    pytest.importorskip("prompt_toolkit")
    script = tmp_path / "keys.py"
    script.write_text(PTY_SCRIPT)
    env = {**os.environ, "TERM": "xterm-256color", "HOME": str(tmp_path), "PYTHONIOENCODING": "utf-8",
           "LANG": "C.UTF-8"}
    p = pexpect.spawn(sys.executable, [str(script)], dimensions=(24, 80), env=env, cwd=str(tmp_path), timeout=10)
    try:
        p.expect("SPEECH-ROW")
        p.send(" ")
        p.expect(r"\[KEY pause\]")
        p.send("\x1b[C")
        p.expect(r"\[KEY next\]")
        time.sleep(0.2)
        p.send("hi there")
        time.sleep(0.2)
        p.send("\x1b[D")  # moves the cursor now, no key
        time.sleep(0.2)
        p.send("\r")
        p.expect(r"GOT\[(.*)\]")
        assert p.match.group(1) == b"hi there"
        assert b"[KEY repeat]" not in p.before
    finally:
        p.close(force=True)


def test_speaker_module_defaults():
    assert (speaker_mod.MIN_SPEED, speaker_mod.MAX_SPEED, speaker_mod.SPEED_STEP) == (0.5, 2.0, 0.1)

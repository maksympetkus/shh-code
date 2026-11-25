"""Spoken replies: Markdown to speech text, sentence chunking, the speaker thread, and the rule that only
authenticated text is ever spoken (per-chunk backends during the stream, end-authenticated backends only after
the whole reply verified; nothing more after a failure, Ctrl-C or a backend error). Offline, fake engines."""
from __future__ import annotations

import io
import threading
import time

import pytest

from shh_code.backends.base import BackendError, ResponseVerification, StreamEvent, VerificationError
from shh_code.ui import UI
from shh_code.voice.speaker import ReplySpeech, Speaker
from shh_code.voice.speechtext import CODE_OMITTED, SpeechText, clean_inline, to_speech
from test_agent_loop import FakeBackend, call, make_agent
from voice_fakes import FakeAudio, FakeSpeaker, FakeTTS

# ---------------------------------------------------------------- Markdown -> speech

MD = """# Setup guide

Here is **how** to do it. See [the docs](https://example.com/docs) for _more_. Run `pip install` now!

- First item with *emphasis*.
- Second item
1. Numbered one

```python
print("never read aloud")
```

| name | size |
|------|-----:|
| a    | 1    |
| b    | 2    |

Visit https://example.org/path?x=1 today. That is e.g. fine. Done
"""

EXPECTED = ["Setup guide", "Here is how to do it.", "See the docs for more.", "Run pip install now!",
            "First item with emphasis.", "Second item", "Numbered one", CODE_OMITTED, "Table with 2 rows omitted.",
            "Visit today.", "That is e.g. fine.", "Done"]


def test_markdown_is_stripped_for_speech():
    assert to_speech(MD) == EXPECTED


@pytest.mark.parametrize("step", [1, 2, 3, 5, 8, 13, 50])
def test_streamed_in_any_pieces_gives_the_same_sentences(step):
    t = SpeechText()
    out = []
    for i in range(0, len(MD), step):
        out += t.feed(MD[i:i + step])
    assert out + t.finish() == EXPECTED


def test_sentences_come_out_while_streaming():
    t = SpeechText()
    assert t.feed("First sentence. Second sen") == ["First sentence."]
    assert t.feed("tence is here! Third") == ["Second sentence is here!"]
    assert t.finish() == ["Third"]


def test_code_and_tables_are_never_read_while_streaming():
    t = SpeechText()
    said = []
    for piece in ["Intro.\n", "```", "bash\nrm -rf / ", "# dangerous.", " More. text\n", "```\n", "| a | b. c |\n",
                  "|---|---|\n", "| x. | y. |\n", "\nAfter."]:
        said += t.feed(piece)
    said += t.finish()
    assert said == ["Intro.", CODE_OMITTED, "Table with 1 row omitted.", "After."]


def test_unterminated_code_block_and_table():
    assert to_speech("Look:\n```\ncode. more.\n") == ["Look:", CODE_OMITTED]
    assert to_speech("| a |\n|---|") == ["Table omitted."]


def test_inline_cleanup():
    assert clean_inline("Use **bold**, __strong__, ~~old~~ and `x = 1`.") == "Use bold, strong, old and x = 1."
    assert clean_inline("![diagram](a.png) and [link](http://x) <https://y.z> www.example.com") == "diagram and link"
    assert clean_inline("snake_case stays, _emph_ goes") == "snake_case stays, emph goes"
    assert clean_inline("<b>tag</b> and a footnote[^1]") == "tag and a footnote"


def test_no_split_inside_inline_code_or_after_abbreviations():
    assert to_speech("Run `a. b` then go. Mr. Smith agrees.") == ["Run a. b then go.", "Mr. Smith agrees."]


def test_long_run_without_punctuation_is_cut():
    words = " ".join(["word"] * 120)
    out = to_speech(words)
    assert len(out) > 1 and " ".join(out) == words and all(len(s) <= 280 for s in out)


def test_headings_quotes_and_rules():
    assert to_speech("## Title\n> quoted text.\n\n---\nend") == ["Title", "quoted text.", "end"]


# ---------------------------------------------------------------- the speaker thread

def test_speaker_plays_in_order_off_the_calling_thread():
    tts, audio = FakeTTS(), FakeAudio()
    sp = Speaker(tts, audio)
    caller = threading.current_thread()
    seen = []
    real = tts.synthesize
    tts.synthesize = lambda text: (seen.append(threading.current_thread()), real(text))[1]
    for s in ("one.", "two.", "three."):
        sp.say(s)
    assert sp.wait_idle()
    assert list(sp.spoken) == ["one.", "two.", "three."] and all(t is not caller for t in seen)
    sp.close()


def test_stop_interrupts_and_drops_the_queue():
    tts, audio = FakeTTS(), FakeAudio(hold=True)
    sp = Speaker(tts, audio)
    for s in ("one.", "two.", "three."):
        sp.say(s)
    assert audio.playing.wait(2)
    assert sp.stop() is True
    assert sp.wait_idle()
    assert not sp.spoken and audio.interrupted == 1 and tts.said == ["one."]
    audio.hold = False
    sp.say("after.")
    assert sp.wait_idle() and list(sp.spoken) == ["after."]
    sp.close()


def test_stop_when_idle_reports_false_and_errors_turn_into_a_message():
    errors = []

    class Broken(FakeTTS):
        def synthesize(self, text):
            raise RuntimeError("no voice")

    sp = Speaker(Broken(), FakeAudio(), on_error=errors.append)
    assert sp.stop() is False
    sp.say("x.")
    assert sp.wait_idle()
    deadline = time.monotonic() + 2
    while not errors and time.monotonic() < deadline:
        time.sleep(0.01)
    assert [str(e) for e in errors] == ["no voice"]
    sp.close()


# ---------------------------------------------------------------- ReplySpeech: the gate

def test_reply_speech_per_chunk_speaks_as_it_goes():
    fake = FakeSpeaker()
    gate = ReplySpeech(fake)
    gate.begin(True)
    gate.feed("One. Two")
    assert fake.said == ["One."]
    gate.commit()
    assert fake.said == ["One.", "Two"]


def test_reply_speech_end_authenticated_holds_everything():
    fake = FakeSpeaker()
    gate = ReplySpeech(fake)
    gate.begin(False)
    gate.feed("One. Two. ")
    gate.feed("Three.")
    assert fake.said == []
    gate.commit()
    assert fake.said == ["One.", "Two.", "Three."]


def test_reply_speech_abort_drops_held_text():
    fake = FakeSpeaker()
    gate = ReplySpeech(fake)
    gate.begin(False)
    gate.feed("Unverified. Text.")
    gate.abort()
    gate.commit()  # a late commit has nothing left to say
    assert fake.said == [] and fake.events[0] == ("stop",)


# ---------------------------------------------------------------- the agent feeds only verified text

class Probe(FakeBackend):
    """FakeBackend that counts streamed events, with a settable per_chunk_authenticated."""

    def __init__(self, replies, *, per_chunk, native=False, **kw):
        super().__init__(replies, **kw)
        self.per_chunk_authenticated = per_chunk
        self.native_tools = native
        self.yielded = 0
        self.total = 0

    def chat_stream(self, messages, *, tools=None, **kw):
        for ev in super().chat_stream(messages, **kw):
            self.yielded += 1
            yield ev

    def finished(self) -> bool:
        return self._last is not None  # set only after the stream ended and the reply verified


def speaking_agent(tmp_path, replies, *, per_chunk, native=False, answers=(), markdown=False, **kw):
    backend = Probe(replies, per_chunk=per_chunk, native=native, verification=kw.pop("verification", None))
    agent, backend, out, err = make_agent(tmp_path, replies, backend=backend, answers=answers, **kw)
    if markdown:  # rendered block by block, as on a terminal
        out = io.StringIO()
        agent.ui = UI(out=out, err=io.StringIO(), color=True, markdown=True)
    fake = FakeSpeaker(probe=lambda: (backend.yielded, backend.finished()))
    agent.speech = ReplySpeech(fake)
    return agent, backend, fake, out


TEXT = "Hello there. This is the second sentence. And a third"


def test_per_chunk_backend_speaks_during_the_stream(tmp_path):
    agent, backend, fake, _ = speaking_agent(tmp_path, [TEXT], per_chunk=True)
    assert agent.run_turn("hi").status == "done"
    says = [e for e in fake.events if e[0] == "say"]
    assert [s[1] for s in says] == ["Hello there.", "This is the second sentence.", "And a third"]
    first_at, first_verified = says[0][2]
    assert first_at < backend.yielded and first_verified is False  # spoken while the reply was still streaming
    assert ("stop",) not in fake.events


def test_end_authenticated_backend_speaks_only_after_verification(tmp_path):
    agent, backend, fake, _ = speaking_agent(tmp_path, [TEXT], per_chunk=False)
    assert agent.run_turn("hi").status == "done"
    says = [e for e in fake.events if e[0] == "say"]
    assert [s[1] for s in says] == ["Hello there.", "This is the second sentence.", "And a third"]
    assert all(verified for _, (_, verified) in [(s[1], s[2]) for s in says])


def test_backend_property_defaults_to_not_per_chunk():
    from shh_code.backends.base import Backend
    from shh_code.backends.tinfoil import TinfoilBackend

    assert Backend.per_chunk_authenticated is False and TinfoilBackend.per_chunk_authenticated is True


def test_agent_reads_the_property_safely(tmp_path):
    agent, backend, fake, _ = speaking_agent(tmp_path, [TEXT], per_chunk=True)
    del backend.per_chunk_authenticated  # a backend without the attribute at all: class default False
    assert agent.run_turn("hi").status == "done"
    assert all(e[2][1] for e in fake.events if e[0] == "say")


@pytest.mark.parametrize("per_chunk", [True, False])
def test_verification_failure_mid_stream_stops_and_speaks_nothing_more(tmp_path, per_chunk):
    reply = ("Hello there. Second authenticated sentence. Even more", VerificationError("bad AEAD tag"))
    agent, backend, fake, _ = speaking_agent(tmp_path, [reply], per_chunk=per_chunk)
    assert agent.run_turn("hi").status == "verification_failed"
    said, stop_at = fake.said, fake.events.index(("stop",))
    assert said == (["Hello there.", "Second authenticated sentence."] if per_chunk else [])
    assert all(e[0] == "stop" for e in fake.events[stop_at:])  # nothing said after the stop


@pytest.mark.parametrize("markdown", [False, True])
@pytest.mark.parametrize("per_chunk", [True, False])
def test_failed_post_stream_check_speaks_nothing_held(tmp_path, per_chunk, markdown):
    agent, backend, fake, _ = speaking_agent(tmp_path, ["All of this. Is unverified."], per_chunk=per_chunk,
                                             markdown=markdown,
                                             verification=ResponseVerification(False, None, detail="bad signature"))
    assert agent.run_turn("hi").status == "verification_failed"
    # per-chunk: what the screen had shown may already be queued (Markdown shows the whole block at the end of the
    # stream); the failed check then stops playback and drops the queue. End-authenticated: nothing at all.
    shown = ["All of this.", "Is unverified."] if markdown else ["All of this."]
    assert fake.said == (shown if per_chunk else []) and fake.events[-1] == ("stop",)


@pytest.mark.parametrize("exc, status", [(KeyboardInterrupt(), "cancelled"), (BackendError("cut off"), "backend_error")])
def test_ctrl_c_and_backend_errors_stop_speech(tmp_path, exc, status):
    agent, backend, fake, _ = speaking_agent(tmp_path, [("Spoken already. Not this", exc)], per_chunk=True)
    assert agent.run_turn("hi").status == status
    assert fake.said == ["Spoken already."] and fake.events[-1] == ("stop",)


def test_reasoning_is_never_spoken(tmp_path):
    events = [StreamEvent("reasoning", "Secret plan. Do not say. "), StreamEvent("content", "Visible answer.")]
    for show in (False, True):
        agent, backend, fake, _ = speaking_agent(tmp_path, [events], per_chunk=True, show_reasoning=show)
        agent.run_turn("hi")
        assert fake.said == ["Visible answer."]


def test_tool_call_json_is_never_spoken(tmp_path):
    first = "Let me compute that. " + call("Calc", expression="2+2")
    agent, backend, fake, out = speaking_agent(tmp_path, [first, "The answer is 4."], per_chunk=False)
    assert agent.run_turn("what is 2+2").status == "done"
    assert fake.said == ["Let me compute that.", "The answer is 4."]
    assert not any("{" in s or "tool_call" in s or "Calc" in s for s in fake.said)


def test_sub_agents_never_speak(tmp_path):
    from shh_code.agent import Agent
    from shh_code.permissions import Permissions

    sub = Agent(FakeBackend([]), Permissions(interactive=False), depth=1, cwd=tmp_path)
    sub.speech = ReplySpeech(FakeSpeaker())
    assert sub._speech() is None


def test_permission_prompt_stops_speech_and_reads_the_keyboard(tmp_path):
    log = []
    first = "I will write the file now. " + call("Write", path="out.txt", content="x")
    agent, backend, fake, _ = speaking_agent(tmp_path, [first, "Okay, I left it."], per_chunk=True)
    agent.permissions.input_fn = lambda question: (log.append(("asked", question)), "n")[1]
    agent.permissions.before_ask = lambda: log.append(("stop",))
    result = agent.run_turn("write it")
    assert result.status == "denied"
    assert [e[0] for e in log] == ["stop", "asked"] and "Allow" in log[1][1]
    assert not (tmp_path / "out.txt").exists()


def test_markdown_speaks_a_block_only_once_it_is_shown(tmp_path):
    reply = "First paragraph. Done here.\n\nSecond paragraph is still streaming along. Yes."
    agent, backend, fake, out = speaking_agent(tmp_path, [reply], per_chunk=True, markdown=True)
    assert agent.run_turn("hi").status == "done"
    says = [e for e in fake.events if e[0] == "say"]
    assert [s[1] for s in says] == ["First paragraph.", "Done here.", "Second paragraph is still streaming along.",
                                    "Yes."]
    assert says[0][2][1] is False  # the first block was spoken while the reply still streamed
    assert all(s[2][0] == backend.yielded for s in says[2:])  # the second only once rendered, at the end


def test_markdown_held_text_cut_off_by_a_failure_is_never_spoken(tmp_path):
    """Per-chunk backend, Markdown mode: text the renderer is still holding when the stream fails (a truncated
    stream, no [DONE]) is discarded unseen, so it must not have been heard either."""
    reply = ("Shown first. Really.\n\nHeld back sentence one. Held two", VerificationError("stream ended before [DONE]"))
    agent, backend, fake, out = speaking_agent(tmp_path, [reply], per_chunk=True, markdown=True)
    assert agent.run_turn("hi").status == "verification_failed"
    assert fake.said == ["Shown first.", "Really."]
    assert not any("Held" in s for s in fake.said) and "Held" not in out.getvalue()
    assert agent.ui.on_shown is None


@pytest.mark.parametrize("step", [1, 5, 1000])
def test_indented_code_block_is_omitted(step):
    text = ("Run this:\n\n    pip install foo\n    foo --run\n\n    more code\nBack to prose. Fine.\n\n"
            "- An item.\n\n    Its second paragraph, indented.\n\nA paragraph\n    continued by an indented line.\n")
    t = SpeechText()
    out = []
    for i in range(0, len(text), step):
        out += t.feed(text[i:i + step])
    out += t.finish()
    assert out == ["Run this:", CODE_OMITTED, "Back to prose.", "Fine.", "An item.", "Its second paragraph, indented.",
                   "A paragraph continued by an indented line."]
    assert to_speech("Intro.\n\n    x = 1") == ["Intro.", CODE_OMITTED]

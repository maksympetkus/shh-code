"""The turn's verification line: "✓ verified" in green (every accepted reply passed strict verification; one
whose bytes are not bound to the attested key is rejected), the rest of the line and the durations dim,
failures red, and plain text without colour."""
import io
import re

from shh_code.agent import VERIFIED_HEAD, Agent
from shh_code.backends.base import ResponseVerification, VerificationError
from shh_code.permissions import Permissions
from shh_code.ui import UI
from test_agent_native import NativeBackend

SGR = re.compile(r"\033\[[0-9;]*m")


class TTY(io.StringIO):
    def isatty(self):
        return True


class UnboundBackend(NativeBackend):
    """Authenticated replies whose bytes are not bound to the attested key (what a removed backend gave): rejected."""
    name = "unbound"

    def chat_stream(self, messages, **kw):
        yield from super().chat_stream(messages, **kw)
        if self._last is not None:
            self._last = ResponseVerification(True, False)

    def describe_verification(self, v):
        return "✓ unbound · signature ok"


def run(backend_cls, color=True, replies=(("hi", [], None),)):
    out, err = TTY(), TTY()
    agent = Agent(backend_cls(list(replies)), Permissions(interactive=False), UI(out=out, err=err, color=color,
                                                                                    markdown=False))
    result = agent.run_turn("go")
    return result, out.getvalue(), err.getvalue()


def test_strict_turn_is_green_verified_and_rest_dim():
    _, out, _ = run(NativeBackend)
    line = next(ln for ln in out.splitlines() if VERIFIED_HEAD in ln)
    assert line.startswith("\033[32m✓ verified\033[0m\033[2m 1 response · native · strict ✓\033[0m")
    timing = next(ln for ln in out.splitlines() if "turn " in ln and "reply" in ln)
    assert timing.startswith("\033[2m") and timing.endswith("\033[0m")  # durations dim


def test_unbound_reply_is_rejected_not_shown_as_a_weaker_pass():
    result, out, err = run(UnboundBackend)
    assert result.status == "verification_failed"
    assert "couldn't confirm that reply" in err and "not bound to the attested key" in err
    assert VERIFIED_HEAD not in out and "baseline" not in out + err


def test_strict_reply_needs_byte_binding():
    from shh_code.agent import strict_reply
    assert strict_reply(ResponseVerification(True, True))
    assert not strict_reply(ResponseVerification(True, None))
    assert not strict_reply(ResponseVerification(True, False))


def test_failure_is_red_and_has_no_verified_line():
    result, out, err = run(NativeBackend, replies=[("x", [], VerificationError("forged"))])
    assert result.status == "verification_failed"
    assert "\033[31m⚠ shh couldn't confirm" in err
    assert VERIFIED_HEAD not in out


def test_no_color_is_plain_text():
    _, out, _ = run(NativeBackend, color=False)
    assert "\033" not in out and "✓ verified 1 response · native" in out

"""parallel_tool_calls in the sealed Tinfoil request body, and the one-time fallback when an enclave rejects it."""
import pytest

from shh_code import ehbp
from shh_code.backends import tinfoil as tb
from shh_code.backends.base import BackendError
from test_tinfoil_backend import TOOLS, Enclave, chunk, make_backend, sse

HI = [{"role": "user", "content": "hi"}]


def ok_reply():
    return sse(chunk({"content": "ok"}), chunk(finish="stop"))


def test_parallel_tool_calls_is_sent_with_tools_only(monkeypatch):
    enclave = Enclave(ehbp.ServerForTests(), ok_reply())
    b = make_backend(enclave, monkeypatch)
    list(b.chat_stream(HI, tools=TOOLS))
    list(b.chat_stream(HI))
    with_tools, without = enclave.requests
    assert with_tools["parallel_tool_calls"] is True and with_tools["tools"] == TOOLS
    assert "parallel_tool_calls" not in without


def test_module_switch_turns_it_off(monkeypatch):
    monkeypatch.setattr(tb, "PARALLEL_TOOL_CALLS", False)
    enclave = Enclave(ehbp.ServerForTests(), ok_reply())
    b = make_backend(enclave, monkeypatch)
    list(b.chat_stream(HI, tools=TOOLS))
    assert "parallel_tool_calls" not in enclave.requests[0]


class RejectsField(Enclave):
    """Answers 400 naming parallel_tool_calls whenever the field is in the request."""

    def __call__(self, request):
        import json
        pt = self.server.open_request(request.headers[ehbp.ENCAPSULATED_KEY_HEADER], request.read())[0]
        if "parallel_tool_calls" in json.loads(pt):
            self.status, self.reply = 400, [b'{"error": "unknown field: parallel_tool_calls"}']
        else:
            self.status, self.reply = 200, ok_reply()
        return Enclave.__call__(self, request)


def test_a_400_naming_the_field_is_retried_once_without_it(monkeypatch):
    enclave = RejectsField(ehbp.ServerForTests(), None)
    b = make_backend(enclave, monkeypatch)
    text = "".join(e.text for e in b.chat_stream(HI, tools=TOOLS))
    assert text == "ok" and b.last_verification().signature_ok
    assert ["parallel_tool_calls" in r for r in enclave.requests] == [True, False]
    # remembered: later requests leave it out straight away
    list(b.chat_stream(HI, tools=TOOLS))
    assert len(enclave.requests) == 3 and "parallel_tool_calls" not in enclave.requests[2]


def test_other_400s_are_not_retried(monkeypatch):
    enclave = Enclave(ehbp.ServerForTests(), [b'{"error": "messages too long"}'], status=400)
    b = make_backend(enclave, monkeypatch)
    with pytest.raises(BackendError, match="HTTP 400"):
        list(b.chat_stream(HI, tools=TOOLS))
    assert len(enclave.requests) == 1

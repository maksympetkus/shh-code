"""A small scripted backend for the phase 11 compaction and sub-agent parameter tests."""
import io
import json
import threading

from shh_code.agent import Agent
from shh_code.backends.base import AttestationReport, Backend, Check, ModelInfo, ResponseVerification, StreamEvent
from shh_code.permissions import Permissions
from shh_code.ui import UI

SUMMARY_ASK = "Summarise the conversation above"


def is_summary_request(messages):
    return SUMMARY_ASK in (messages[-1].get("content") or "")


class Fake(Backend):
    """respond(messages, kwargs, backend) returns a reply: text, (text, native calls), or an exception to raise
    after the text (a tuple (text, calls, exc)), or raises itself before anything streams."""

    name = "fake"

    def __init__(self, respond, *, native=False, models=("m1", "m2", "m3"), shared=None):
        super().__init__()
        self.native_tools = native
        self.respond = respond
        self.models = list(models)
        self.shared = shared if shared is not None else {"requests": [], "attests": [], "lock": threading.Lock()}
        self.model = None
        self.last_report = None
        self.dropped = 0

    @property
    def requests(self):
        return self.shared["requests"]

    def list_models(self):
        return [ModelInfo(m, "TEST") for m in self.models]

    def attest(self, model, phase=None):
        with self.shared["lock"]:
            self.shared["attests"].append(model)
        self.model = model
        self.last_report = AttestationReport("fake", model, "TEST", f"0x{model}", [Check("x", True)], [])
        return self.last_report

    def clone(self):
        return Fake(self.respond, native=self.native_tools, models=self.models, shared=self.shared)

    def drop_session(self):
        self.dropped += 1

    def session_model(self):
        return self.model  # the model of its last attestation (pool.ModelSessions.ready reuses only that)

    def chat_stream(self, messages, *, max_tokens=None, temperature=None, tools=None, top_p=None, effort=None):
        kw = {"max_tokens": max_tokens, "temperature": temperature, "tools": tools, "top_p": top_p,
              "effort": effort, "model": self.model}
        with self.shared["lock"]:
            self.requests.append(([dict(m) for m in messages], kw))
        self._last = None
        self.last_usage = None
        reply = self.respond(messages, kw, self)
        fail = None
        if isinstance(reply, tuple) and len(reply) == 3:
            reply, fail = reply[:2], reply[2]
        text, calls = reply if isinstance(reply, tuple) else (reply, None)
        if text:
            yield StreamEvent("content", text)
        if fail is not None:
            raise fail
        self._last = ResponseVerification(True, True, [Check("aead", True)])
        if calls:
            yield StreamEvent("tool_calls", "", calls)

    def last_verification(self):
        return self._last


def tc(name, cid, **args):
    return {"id": cid, "name": name, "arguments": json.dumps(args)}


def make(tmp_path, respond, *, native=False, answers=None, backend=None, **kw):
    backend = backend or Fake(respond, native=native)
    if backend.model is None:
        backend.attest("m1")
    out = io.StringIO()
    perms = Permissions(interactive=True, input_fn=lambda q: answers(q) if answers else "y")
    agent = Agent(backend, perms, UI(out=out, err=out, color=False), cwd=tmp_path, **kw)
    return agent, backend, out

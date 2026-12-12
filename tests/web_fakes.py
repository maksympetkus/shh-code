"""Offline fakes for the web tool tests: a scripted model backend that tells the web reader's requests apart from
the agents', and a WebBackends stand-in that records everything it would have sent."""
import io
import json
import threading

from prompt_echo import echoed
from shh_code.agent import Agent
from shh_code.backends.base import AttestationReport, Backend, Check, ModelInfo, ResponseVerification, StreamEvent
from shh_code.permissions import Permissions
from shh_code.prompt import first_turn_context
from shh_code.ui import UI
from shh_code.web.types import EnclaveSummary, FetchedPage, NotConfigured, SearchHit
from shh_code.web.webtools import READER_PROMPT, Routing, WebAccess

SUMMARY = EnclaveSummary(host="websearch.tinfoil.sh", repo="tinfoilsh/confidential-websearch", tag="v1.2.3",
                         platform="SEV-SNP", platform_detail="Genoa", measurement="ab" * 24,
                         tls_fingerprint="cd" * 32, ehbp=True)


def tc(name, cid, **args):
    return {"id": cid, "name": name, "arguments": json.dumps(args)}


def emu(name, **args):
    return f'<tool_call>{json.dumps({"name": name, "arguments": args})}</tool_call>'


def _key(messages):
    text = next(m["content"] for m in messages if m["role"] == "user")
    prefix = first_turn_context()
    if text.startswith(prefix):
        text = text[len(prefix):]
    return text.split("\n\n")[0]


class Model(Backend):
    """Agent replies looked up by the conversation's first user message (as in test_subagents.Script); the web
    reader's requests (recognised by its system prompt) get reader(messages), default a short answer."""

    name = "model"

    def __init__(self, script, *, native=True, reader=None, reader_fail=None):
        super().__init__()
        self.native_tools = native
        self.script = {k: list(v) for k, v in script.items()}
        self.reader = reader or (lambda messages: "The page says hello.\nSources:\nhttps://example.org/")
        self.reader_fail = reader_fail
        self.lock = threading.Lock()
        self.requests = []      # (key, messages, tools, kwargs) of agent requests
        self.reader_requests = []  # (messages, tools, kwargs)
        self.dropped = 0
        self._last = None
        self.last_usage = None

    def list_models(self):
        return [ModelInfo("m", "TEST")]

    def attest(self, model):
        return AttestationReport("model", model, "TEST", "", [Check("x", True)], [])

    def drop_session(self):
        self.dropped += 1

    def chat_stream(self, messages, *, max_tokens=None, temperature=None, tools=None, top_p=None, effort=None):
        self._last = None
        self.last_usage = None
        if messages[0]["content"] == READER_PROMPT:
            with self.lock:
                self.reader_requests.append(([dict(m) for m in messages], tools, {"max_tokens": max_tokens}))
            text = self.reader(messages)
            yield StreamEvent("content", text)
            if self.reader_fail is not None:
                raise self.reader_fail
            self.last_usage = {"prompt_tokens": 100, "completion_tokens": 20}
            self._last = ResponseVerification(True, True, [Check("aead", True)])
            return
        key = _key(messages)
        with self.lock:
            self.requests.append((key, [dict(m) for m in messages], tools))
            reply = self.script[key].pop(0)
        if self.native_tools:
            text, calls = reply
        else:
            text, calls = reply, None
        if text:
            yield StreamEvent("content", text)
        self._last = ResponseVerification(True, True, [Check("aead", True)])
        if calls:
            yield StreamEvent("tool_calls", "", calls)

    def last_verification(self):
        return self._last

    def describe_verification(self, v):
        return "✓ model · strict ✓"


class FakeWeb:
    """Stands in for webtools.WebBackends. `sent` lists every operation that would have left the machine."""

    def __init__(self, *, hits=None, page=None, verify_error=None, tinfoil_fetch_error=None, provider="Brave",
                 proxy=None, local_errors=None):
        """local_errors: {url: WebError} raised by local_fetch for that URL, after recording the attempt (a refused
        connection or a failed TLS handshake still sends packets, but no request)."""
        self.hits = hits if hits is not None else [
            SearchHit("Example", "https://example.org/", "an example snippet"),
            SearchHit("Other", "https://other.example/x", "another snippet")]
        self.page = page or FetchedPage("https://example.org/", "https://example.org/", "text/html",
                                        "RAW-PAGE-TEXT hello world")
        self.verify_error = verify_error
        self.tinfoil_fetch_error = tinfoil_fetch_error
        self.provider = provider
        self.proxy = proxy
        self.local_errors = dict(local_errors or {})
        self.sent = []
        self.verified = 0

    def verify(self):
        if self.verify_error is not None:
            raise self.verify_error
        self.verified += 1
        return SUMMARY

    def tinfoil_search(self, query, max_results):
        self.verify()
        self.sent.append(("tinfoil_search", query, max_results))
        return self.hits

    def tinfoil_fetch(self, url):
        self.verify()
        if self.tinfoil_fetch_error is not None:
            raise self.tinfoil_fetch_error
        self.sent.append(("tinfoil_fetch", url))
        return self.page

    def local_fetch(self, url, *, allow_http, cancelled=None, **kw):
        self.sent.append(("local_fetch", url, allow_http, *([kw] if kw else [])))
        if url in self.local_errors:
            raise self.local_errors[url]
        return self.page

    def local_proxy(self, url):
        return self.proxy

    def local_search_provider(self, searxng_url, choice="auto", *, public=False):
        if choice == "duckduckgo":
            return "DuckDuckGo"
        if searxng_url and choice in ("auto", "searxng"):
            return "SearXNG at searx.local"
        if self.provider is None or choice == "searxng":
            raise NotConfigured(f"no {choice} configured")
        return self.provider

    def local_search(self, query, max_results, *, searxng_url, choice="auto"):
        self.sent.append(("local_search", query, max_results, searxng_url))
        self.choices = [*getattr(self, "choices", []), choice]
        return self.hits

    def close(self):
        pass


def make(tmp_path, script, *, answers=None, native=True, routing=None, web=None, fake=None, interactive=True,
         auto_yes=False, incognito=False, reader=None, reader_fail=None, **kw):
    """(agent, model backend, fake web backends, prompts, output). `answers`: a list (in order) or a callable
    of the prompt text; default "y"."""
    model = Model(script, native=native, reader=reader, reader_fail=reader_fail)
    fake = fake or FakeWeb()
    web = web or WebAccess(routing or Routing(), fake, incognito=incognito)
    prompts = []
    it = iter(answers) if isinstance(answers, (list, tuple)) else None

    def ask(question):
        prompts.append(question)
        if it is not None:
            return next(it)
        return answers(question) if callable(answers) else "y"

    out = io.StringIO()
    ui = UI(out=out, err=out, color=False)
    agent = Agent(model, echoed(Permissions(interactive=interactive, auto_yes=auto_yes, input_fn=ask)), ui, cwd=tmp_path,
                  web=web, **kw)
    return agent, model, fake, prompts, out


def tool_results(agent):
    return [m["content"] for m in agent.history if m.get("role") == "tool"]

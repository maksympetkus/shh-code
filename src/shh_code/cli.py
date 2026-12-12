"""Command-line entry point: argument parsing, backend setup, banner, REPL and one-shot mode.

Exit codes:

  0    success
  1    verification failure (attestation, or a reply of the main agent or a sub-agent)
  2    usage or configuration error: a bad flag, subcommand, setting or environment variable, an unusable SHH_HOME
       or settings.json, a missing API key (or, without -p, one rejected at startup), a model the backend does not
       allow, a saved session that cannot be resumed, a --session-id that is taken, an empty -p prompt
  3    the request did not complete (backend or network error, DNS failure, unparseable tool calls, --max-turns),
       or an unexpected internal error (a bug: one line, the traceback only with --verbose)
  4    -p only: a gated tool call was denied, at the prompt or because there was no terminal to ask on and
       no --yes (or, for Bash, no --allow-bash; a Bash command's network access and a run outside the OS
       sandbox are never approved without a terminal) (agent.PERMISSION_EXIT)
  5    -p only: the provider refused a request of the turn: the Tinfoil account is out of credit, the API
       key was rejected, or requests were still rate limited after the retries (refusal.py). That
       includes the key check right after startup attestation, which is exit code 2 without -p.
  130  interrupted with Ctrl-C: during startup (model list, attestation, a passphrase prompt), during
       the -p turn or in a subcommand. In the REPL Ctrl-C only cancels the reply in progress.
  141  the reader of stdout or stderr went away (`shh-code -p ... | head -1`): 128 + SIGPIPE, as for other Unix
       tools; nothing more is printed

In -p mode stdout carries only the final answer (or, with --output-format json, one JSON object); the
banner, status line, tool lines, check lines, notes and warnings go to stderr. Piped stdin is appended to
the -p prompt.

`shh-code sessions ...`, `shh-code memory ...` and `shh-code prices [--check]` are subcommands (see session_cli.py,
memory_cli.py and prices_main below); the main command takes no positional arguments, so the words can never be
mistaken for a prompt. `shh-code chat [options]` takes the main command's options and starts in chat mode: a general
assistant with a handful of pure tools (Calc, DateTime, Encode, RegexTest and the memory tools, user scope only), no
files, shell, Git or sub-agents, no AGENTS.md, no project memory and nothing about the working directory in what the
model sees. Its sessions live in their own bucket (sessions.CHAT_PROJECT), so -c and -r in one mode never pick up a
session of the other. /mode chat and /mode code switch in the REPL; a switch starts a fresh conversation (a new
session) in the other mode rather than carrying the old one over, since the two modes have different system prompts,
tools and context.
`shh-code voice [options]` is chat mode with local push-to-talk voice switched on (voice_cli.py and the
voice package); it takes chat mode's options plus --confirm and --download. Voice is interactive only, so -p
with it is a usage error (exit 2). /voice on|off switches it in either mode.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import dataclasses
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import escwatch, jsondepth, keyfile, lineinput, package_version, settings
from .agent import (
    CHAT,
    CODE,
    DROP_NEXT,
    MODES,
    OUTDATED_NEXT,
    PERMISSION_EXIT,
    UNREACHABLE_NEXT,
    VERIFICATION_NEXT,
    layout_unsupported,
    policy_outdated,
)
from .backends.base import (
    IDLE,
    MODELS,
    AttestationReport,
    Backend,
    BackendError,
    ChecksUnavailable,
    ProviderRefusal,
    VerificationError,
)
from .backends.sampling import EFFORTS, reasoning_params
from .banner import Notice, Row, Startup
from .historysearch import earlier_messages
from .lineinput import clear_history, prompt_input, read_message, set_prefill, setup_readline, stdin_pending
from .status import StatusLine
from .ui import UI
from .usage import approx_tokens

if TYPE_CHECKING:
    from .backends.pool import ModelSessions

EXIT_OK, EXIT_VERIFY, EXIT_USAGE, EXIT_INCOMPLETE = 0, 1, 2, 3
EXIT_DENIED = PERMISSION_EXIT
EXIT_REFUSED = 5  # -p: the provider refused a request (out of credit, API key rejected, rate limited)
EXIT_INTERRUPTED = 130
EXIT_PIPE = 141  # 128 + SIGPIPE, as for any Unix tool whose reader went away (`shh-code -p ... | head -1`)
EXIT_CODES_HELP = ("exit codes: 0 success; 1 verification failure; 2 usage or configuration error (including a "
                   "missing API key, or a key rejected at startup without -p); 3 the request did not complete "
                   "(including a network or DNS failure, or an internal error); 4 (-p) a tool call was denied; 5 (-p) "
                   "the provider refused a request, the startup key check included: out of credit, API key "
                   "rejected, or rate limited; 130 Ctrl-C; 141 the output pipe was closed (| head)")
MAX_STDIN_CHARS = 100_000


def _make_tinfoil(args: argparse.Namespace) -> Backend:
    from .backends.tinfoil import TinfoilBackend
    from .cachesalt import cache_salt
    from .keyfile import TINFOIL_KEY_NAME, load_api_key

    # incognito: an in-memory salt and a throwaway Sigstore trust root, so nothing is written; sealed also reads
    # the release floors (without writing them)
    sealed = bool(getattr(args, "sealed", False))
    incognito = bool(getattr(args, "incognito", False)) or sealed
    return TinfoilBackend(load_api_key(TINFOIL_KEY_NAME), reattest_every_request=args.reattest_every_request,
                          cache_salt=cache_salt(incognito=incognito), incognito=incognito, sealed=sealed,
                          stream=not getattr(args, "no_stream", False),
                          # -p: no extra attestations to find a host on the latest release (docs/attestation.md)
                          prefer_latest=getattr(args, "prompt", None) is None)


# name -> factory(args) -> Backend. New backends register here.
BACKENDS: dict[str, Callable[[argparse.Namespace], Backend]] = {
    "tinfoil": _make_tinfoil,
}
DEFAULT_BACKEND = "tinfoil"


def removed_backend_refusal(session_id: str, backend: str) -> str:
    """Why a session recorded on a backend this version no longer has is not resumed (listing, show and delete
    still work)."""
    return (f"error: session {session_id} was recorded on the {backend} backend, which has been removed, so it "
            "cannot be resumed. `shh-code sessions show` still prints it and `shh-code sessions delete` removes it.")


def _removed(saved_backend) -> bool:
    return isinstance(saved_backend, str) and bool(saved_backend) and saved_backend not in BACKENDS


def _backend_name(value: str) -> str:
    """--backend: only tinfoil is left; an old value gets a clear reason instead of argparse's choice list."""
    name = value.strip().lower()
    if name not in BACKENDS:
        raise argparse.ArgumentTypeError(f"unknown backend {value!r} (the only backend is {DEFAULT_BACKEND})")
    return name


HELP_TEXT = """Commands:
  /help            show this help
  /clear           forget the conversation so far and start a new session
  /resume [ID]     switch to a saved session of this project (a picker without ID)
  /sessions        list the saved sessions of this project
  /rename <title>  rename this session
  /audit           this session's per-turn verification records
  /usage           tokens in/out/cached per agent for the last turn and the session, context use and cost
  /todos, /plan    the main agent's todo list and those of recent sub-agents
  /model [NAME]    list the models, or attest NAME and switch to it (saved as your default
                   unless --session-only is added)
  /effort [LEVEL]  show or set the reasoning effort: low, medium, high, off or default
                   (saved as your default unless --session-only is added)
  /attest          drop every attested session and attest the current model's enclave again now
                   (fresh nonce, full report); the others attest again before their next request.
                   /attest status: each attested model's age, release, platform and GPUs. On Tinfoil
                   an attestation is used for at most 30 minutes before the next request re-attests
  /agents          list the sub-agents that were stopped mid-task and kept (a reply failed verification,
                   or a request failed); /agents resume [N|all] runs them on now, from their kept
                   conversations, /agents drop [N|all] lets them go. Their reports (or partial work)
                   reach the model with your next message
  /compact [TEXT]  replace the conversation so far with a summary written by the model
                   (TEXT: what the summary should keep); also happens on its own at 80% context
  /init            ask the model to write (or improve) AGENTS.md for this project (code mode)
  /mode [chat|code] show the mode, or switch: chat is a general assistant without file, shell or
                   project access; a switch starts a new conversation (and session) in that mode
  /memory          list saved memories; /memory show|delete|edit ID, /memory add [--user] TEXT
  /voice [on|off]  show or switch local push-to-talk voice: Enter on an empty prompt talks, Enter
                   again sends; replies are spoken as well as printed (Enter or Ctrl-C stops them).
                   /voice mute prints replies without speaking them (push-to-talk stays on);
                   /voice unmute speaks them again from the next reply
  /replay          speak the last reply again
  /web             show where web searches and fetches go and the websearch enclave's attestation;
                   /web search tinfoil|local|off, /web search local auto|duckduckgo|brave|searxng,
                   /web fetch tinfoil-then-local|tinfoil|local|off, /web searxng URL|auto|next|retry
                   and /web scrub rules|model (outbound quarantine) change it for this session only;
                   /web searxng keep [URL] saves an instance in settings, forget removes it again
  /auto [on|off]   show or switch auto mode (like --auto); risky calls are still asked
  /add-dir [PATH]  list the directories the file tools may use, or add PATH for this session (like
                   --add-dir); anywhere else they ask first, and sensitive paths are always refused
  # TEXT           save TEXT as a memory (asks project or user; no model call)
  ! COMMAND        run COMMAND yourself in your own shell in the project directory (code mode; not
                   sandboxed, nothing asked); its output joins the conversation with your next message
  /exit, /quit     leave (Ctrl-D works too)
Typing / at the start of the prompt lists the commands as you type (arrows choose, Tab or Enter
takes one); Tab also completes their arguments (model names, effort levels, session ids, ...).
Multi-line messages: end a line with \\ to go on with the next one (Enter right after a \\ breaks
the line there, mid-line too), press Alt-Enter for a new line, or paste several lines (a paste is
one message; Enter sends it). Ctrl-C drops a message being written; Ctrl-D sends a multi-line one.
Commands, # and ! only count on a one-line message.
Esc or Ctrl-C cancels the response in progress (Esc at a permission question answers no, Ctrl-C
there cancels the turn); keys typed while a reply is in progress start the next prompt.
While voice speaks a reply, these keys control it as long as nothing has been typed on the line
(during the turn and at the prompt after it): Space pauses and resumes, Right skips to the next
sentence, Left says the current one again, + and - change the speed by 0.1 (0.5 to 2.0, this
session only), Esc stops speaking (during a turn Esc also stops the turn, as always). With the
plain line editor (no prompt_toolkit) the keys work only while the turn runs; at its prompt use
Enter or Ctrl-C to stop, and the /commands."""


class _Explicit(argparse.Action):
    """Stores the value and remembers that the user gave the option (a resumed session's saved backend and
    model only give way to options typed on the command line)."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        explicit = set(getattr(namespace, "explicit", None) or ())
        explicit.add(self.dest)
        namespace.explicit = explicit


def build_parser(mode: str = CODE, voice: bool = False) -> argparse.ArgumentParser:
    chat = mode == CHAT
    p = argparse.ArgumentParser(
        prog="shh-code voice" if voice else "shh-code chat" if chat else "shh-code",
        description=("Voice mode: chat mode with local push-to-talk. Speech is recognised and spoken on this "
                     "machine; only the transcript goes to the attested, end-to-end encrypted model." if voice else
                     "Chat mode: a general assistant (no files, shell or project access) that only talks to "
                     "attested, end-to-end encrypted TEE models." if chat else
                     "A terminal coding agent that only talks to attested, end-to-end encrypted TEE models. "
                     "`shh-code chat` starts it in chat mode, `shh-code voice` in chat mode with voice."),
        epilog=EXIT_CODES_HELP,
    )
    hide = argparse.SUPPRESS if voice else None  # voice mode refuses these (interactive only, models on disk)
    # chat and voice mode have no files, Bash or sub-agents, so their help leaves the flags for those out; the
    # parser still takes them, as `/mode code` goes on with the same arguments
    code_only = argparse.SUPPRESS if chat or voice else None
    p.add_argument("-p", "--prompt", help=hide or "run a single prompt non-interactively and exit")
    p.add_argument("--backend", type=_backend_name, default=DEFAULT_BACKEND, action=_Explicit, metavar="tinfoil",
                   help="inference backend; tinfoil is the only one")
    p.add_argument("--model", action=_Explicit,
                   help="model id (default: from settings.json, else the backend's default; a resumed session "
                        "keeps its own model)")
    p.add_argument("--effort", choices=EFFORTS, type=str.lower, action=_Explicit,
                   help="reasoning effort (default: from settings.json, else the model's own default)")
    p.add_argument("--output-format", choices=("text", "json"), default="text",
                   help=hide or "with -p: print only the answer (text) or one JSON object with the answer, status, "
                        "exit code, model, token usage and verification summary (json)")
    p.add_argument("-c", "--continue", dest="continue_session", action="store_true",
                   help=("resume the most recent saved chat (works with -p)" if chat else
                         "resume the most recent saved session of this project (works with -p)"))
    p.add_argument("-r", "--resume", nargs="?", const="", metavar="ID",
                   help="resume a saved session by id or unique prefix; without ID, pick one from a list")
    p.add_argument("--incognito", action="store_true",
                   help="write nothing to disk: no session, settings, cache secret or trust-root cache")
    p.add_argument("--sealed", action="store_true",
                   help=hide or "a stricter --incognito: no web tools, Bash never gets the network or leaves the OS "
                        "sandbox (no Bash where there is no sandbox), no saved memories read, no disk writes "
                        "(release floors are read, not written) and no network but inference and attestation")
    p.add_argument("--session-id", metavar="ID",
                   help="id for the new session (16 lowercase hex digits; default: random)")
    p.add_argument("--list-models", action="store_true", help="list the models the backend allows and exit")
    p.add_argument("--reattest-every-request", action="store_true",
                   help="run a fresh attestation before every request")
    p.add_argument("--no-stream", dest="no_stream", action="store_true",
                   help="ask for each reply in one piece instead of streamed token by token: hides per-token sizes "
                        "and timing from network observers, and shows the answer only when it is complete "
                        "(Tinfoil only)")
    p.add_argument("--yes", action="store_true",
                   help=("allow the model's memory writes without asking (needed for them to run without a "
                         "terminal). It never approves a web search or fetch: each outgoing query or URL is asked "
                         "at the terminal, and without one it is denied") if chat or voice else
                        "allow Write, Edit, MultiEdit and the model's memory writes without asking (needed for them "
                        "to run without a terminal). It never approves Bash (see --allow-bash) or a web search or "
                        "fetch: each outgoing query or URL is asked at the terminal, and without one it is denied. "
                        "Nor does it approve a change to an instruction file, a shell startup file or any other dot "
                        "file in your home directory, or a file inside a .git directory: each is asked every time")
    p.add_argument("--allow-bash", dest="allow_bash", action="store_true",
                   help=code_only or "allow every sandboxed Bash command without asking (needed for Bash to run "
                        "without a terminal, as with -p in a pipe). It never approves a command's network access or "
                        "a run outside the sandbox")
    p.add_argument("--auto", action="store_true",
                   help=("auto mode: allow the model's memory writes without asking, as --yes does; web searches "
                         "and fetches are still asked each time. /auto on|off changes it during the session")
                   if chat or voice else
                        "auto mode: --yes and --allow-bash together (file edits in the session's directories, memory "
                        "writes and sandboxed Bash run without asking). Still asked: Bash outside the sandbox or with "
                        "network (even with sandbox.network_default; with --no-sandbox, every command), files outside "
                        "the session's directories, instruction files, shell start-up and other home dot-files, "
                        ".git directories, every web search and fetch, and release questions; a new instruction or "
                        "start-up file a command created is kept only if you say so. /auto on|off changes it during "
                        "the session")
    p.add_argument("--no-sandbox", dest="no_sandbox", action="store_true",
                   help=code_only or "run Bash without the OS sandbox (bubblewrap on Linux, Seatbelt on macOS), with "
                        "your full permissions; settings.json: sandbox.enabled. The file tools stay confined either "
                        "way")
    p.add_argument("--add-dir", dest="add_dir", action="append", default=[], metavar="PATH",
                   help=code_only or "let the file tools use this directory too, besides the project directory "
                        "(repeatable; settings.json: sandbox.additional_dirs). Anywhere else they ask first, and --yes "
                        "does not answer that; sensitive paths such as ~/.ssh are always refused")
    p.add_argument("--no-memory", dest="no_memory", action="store_true",
                   help="do not load saved memories and offer no memory tools (settings.json: \"memory\": false)")
    p.add_argument("--show-thinking", dest="show_reasoning", action="store_true",
                   help="print the model's reasoning, dimmed (by default only the status line counts it)")
    p.add_argument("--no-markdown", dest="markdown", action="store_false",
                   help="print the reply as raw Markdown text (the default when stdout is not a terminal "
                        "or NO_COLOR is set)")
    p.add_argument("--no-animations", dest="no_animations", action="store_true",
                   help="no secure-activity animation (lock and ciphertext strip), no spinner on the status line and "
                        "a still startup logo (settings.json: \"ui\": {\"animations\": false})")
    p.add_argument("--verbose", action="store_true",
                   help="without a terminal on stderr, print one plain status line there per phase change; "
                        "also print a short note per sub-agent tool call and verified reply")
    p.add_argument("--max-tokens", type=int,
                   help="maximum tokens per response, a sub-agent's too (an Agent call asking for more gets this)")
    p.add_argument("--max-turns", type=int, metavar="N",
                   help="stop a turn after N rounds of tool calls by the main agent (default: no limit)")
    p.add_argument("--subagent-max-turns", dest="subagent_max_turns", type=int, metavar="N",
                   help=code_only or "stop a sub-agent (Agent tool) after N rounds of tool calls (default: no limit)")
    p.add_argument("--web-search", dest="web_search",
                   choices=("tinfoil", "local", "off", "local:auto", "local:duckduckgo", "local:brave",
                            "local:searxng"), metavar="{tinfoil,local[:PROVIDER],off}",
                   help="where WebSearch goes: the attested Tinfoil websearch enclave (default), local "
                        "(from this machine; local:duckduckgo, local:brave, local:searxng or local:auto pick "
                        "the provider, settings.json: web.local_search) or off (settings.json: web.search)")
    p.add_argument("--web-fetch", dest="web_fetch", choices=("tinfoil-then-local", "tinfoil", "local", "off"),
                   help="where WebFetch goes: tinfoil-then-local (default; the local fallback is asked for "
                        "separately), tinfoil, local or off (settings.json: web.fetch); an http:// URL fetched "
                        "from this machine is tried as https:// first")
    p.add_argument("--no-web", dest="no_web", action="store_true",
                   help="no web search or fetch in this run (the model gets no web tools; settings.json: "
                        "\"web\": false). Nothing in settings.json or /web turns them back on")
    p.add_argument("--cache-salt-rotate", action="store_true",
                   help="replace this install's prompt-cache secret with a new random one, then continue")
    if voice:
        p.add_argument("--confirm", action="store_true",
                       help="show each transcript for editing before it is sent (empty cancels; settings.json: "
                            "voice.confirm)")
        p.add_argument("--download", action="store_true",
                       help="download and verify the configured speech models, then exit")
    p.add_argument("--version", action="version", version=f"shh-code {package_version()}")
    p.set_defaults(explicit=set(), mode=mode, voice=voice, confirm=False, download=False, web_search=None,
                   web_fetch=None, no_web=False, sealed=False)
    return p


def print_attestation(ui: UI, report: AttestationReport, *, limits: str = "full") -> None:
    """The attestation part of the banner: summary lines, one line per check, and what it does not cover:
    `limits` "full" lists each item in plain words (/attest, a failed attestation), "line" gives the one-line
    summary pointing to /attest (-p, /model), "none" leaves it out (the interactive banner says it itself)."""
    from .banner import attestation_words, check_tone, emphasize

    words = attestation_words(report)  # the hardware, the release tag, "AEAD-bound": bold on a terminal
    if report.signing_address:
        ui.line(f"signing address: {report.signing_address}")
    for extra in report.summary:
        ui.paragraph(emphasize(extra, words))
    for c in report.checks:
        # yellow only for an accepted withdrawn release; an older listed one passed in full
        ui.check(c.ok, emphasize(c.name + (f": {c.detail}" if c.detail else ""), words), tone=check_tone(c))
    if limits == "line" and report.limits_line:
        ui.paragraph(report.limits_line, "yellow")
    elif limits != "none" and report.limits:
        from .banner import LIMITS_DETAIL, LIMITS_HEAD

        ui.line(LIMITS_HEAD, "yellow")
        for lim in report.limits:
            ui.paragraph(lim, "yellow", indent="  - ", hang="    ")
        ui.line(LIMITS_DETAIL, "dim")


def print_banner(ui: UI, backend: Backend, report: AttestationReport) -> None:
    """The plain banner: -p (on stderr), with the one-line "Not covered" summary, and a failed attestation,
    with every item in full."""
    ui.line(f"shh-code {package_version()}", "bold")
    ui.line(f"backend: {report.backend or backend.name}   model: {report.model}   provider: {report.provider}")
    print_attestation(ui, report, limits="line" if report.ok else "full")
    ui.line("strict mode: on" + ("   re-attest every request: on" if backend.reattest_every_request else ""))


def _startup(ui: UI) -> Startup | None:
    """The interactive banner being collected (banner.Startup), or None: -p, after startup, or a test that
    drives _run itself; then every line is printed where it is said, as it always was."""
    return getattr(ui, "startup", None)


def _notice(ui: UI, text: str, tone: str = "yellow", legacy: Callable[[str], None] | None = None) -> None:
    """A warning ("yellow") or note ("dim") of the startup: into the banner's notices block while it is being
    collected, else printed at once with `legacy` (ui.warn or ui.info by tone when not given)."""
    st = _startup(ui)
    if st is not None:
        st.notice(text, tone)
        return
    (legacy or (ui.warn if tone == "yellow" else ui.info))(text)


def _row(ui: UI, label: str, *parts: str) -> bool:
    """A settings row of the banner being collected; False (and nothing done) when there is none."""
    st = _startup(ui)
    if st is None:
        return False
    st.row(label, *parts)
    return True


def mode_label(args: argparse.Namespace) -> str:
    if getattr(args, "voice", False):
        return "voice mode"
    return f"{getattr(args, 'mode', CODE)} mode"


def print_verdict(ui: UI, backend: Backend, report: AttestationReport, args: argparse.Namespace,
                  seconds: float | None) -> None:
    """The interactive banner's header and verdict (banner.py), after a passed attestation, with the one-line
    summary of what the attestation does not cover (/attest lists it); with --verbose the full per-check list
    too."""
    from .banner import glyphs, header_row, limits_line_rows, verdict_of, verdict_rows, width_of

    st = _startup(ui)
    if st is None:
        return
    g, width = glyphs(ui.utf8), width_of(ui.out)
    incognito = bool(getattr(args, "incognito", False))
    parts = [report.model, mode_label(args)]
    if getattr(args, "sealed", False):
        parts.append("sealed")
    elif incognito:
        parts.append("incognito")
    verdict = verdict_of(report, seconds, reattest=bool(getattr(backend, "reattest_every_request", False)))
    rows: list[Row] = ([[]] if st.logo else []) + [header_row(package_version(), parts, g), []]
    rows += verdict_rows(verdict, g, width) + limits_line_rows(report.limits_line, width)
    ui.rows(rows)
    if getattr(args, "verbose", False):
        ui.line()
        print_attestation(ui, report, limits="none")
    if verdict.grace:
        # an older release that is still listed passed every check: a dim note. A withdrawn one the user chose to
        # continue with stays a yellow warning
        older = verdict.older_detail or ("" if verdict.withdrawn_detail else verdict.grace_detail)
        notes = ([Notice(f"older release, still listed: {older or 'see /attest'}", "dim")]
                 if older or not verdict.withdrawn_detail else []) + (
            [Notice(f"withdrawn release, accepted by you this session: {verdict.withdrawn_detail}", "yellow")]
            if verdict.withdrawn_detail else [])
        for n in reversed(notes):
            st.notices.insert(0, n)
    for extra in report.summary:  # "skipped 3 unreachable hosts"; which and why are in the --verbose list above
        if extra.startswith("skipped ") and not extra.startswith("skipped hosts:"):
            st.notice(extra, "dim")


def finish_banner(ui: UI) -> None:
    """The rest of the interactive banner: the notices block and the settings block, then collecting stops
    (whatever is said after this is printed where it is said)."""
    from .banner import glyphs, notice_rows, settings_rows, width_of

    st = _startup(ui)
    if st is None:
        return
    ui.startup = None
    g, width = glyphs(ui.utf8), width_of(ui.out)
    rows: list[Row] = []
    notices = notice_rows(st.take_notices(), g, width)
    if notices:
        rows += [[], *notices]
    settings_block = settings_rows(st.rows, g, width)
    if settings_block:
        rows += [[], *settings_block]
    ui.rows([*rows, []])  # the REPL's hint line follows


def describe_effort(model: str, effort: str | None) -> str:
    """'medium (sent to glm-5-3 as reasoning_effort=high)', or the model default."""
    if effort is None:
        return "the model's default"
    params, note = reasoning_params(model, effort)
    sent = f"sent to {model} as reasoning_effort={params['reasoning_effort']}" if params else ""
    return f"{effort} ({'; '.join(x for x in (sent, note) if x)})" if sent or note else effort


def _stdin_interactive() -> bool:
    from .session_cli import stdin_is_terminal

    return stdin_is_terminal()


def read_piped_stdin(stream=None, cap: int = MAX_STDIN_CHARS) -> tuple[str, int]:
    """(up to `cap` characters of stdin, total characters) when stdin is not a terminal, else ("", 0).
    Invalid UTF-8 is replaced; stdin that cannot be read counts as empty."""
    import codecs

    stream = sys.stdin if stream is None else stream
    try:
        if stream is None or stream.isatty():
            return "", 0
    except (AttributeError, ValueError):
        return "", 0
    raw = getattr(stream, "buffer", None)
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    kept: list[str] = []
    total = 0
    try:
        while True:
            chunk = raw.read(65536) if raw is not None else stream.read(65536)
            if not chunk:
                text = decoder.decode(b"", final=True) if raw is not None else ""
            else:
                text = decoder.decode(chunk) if raw is not None else chunk
            if total < cap:
                kept.append(text[:cap - total])
            total += len(text)
            if not chunk:
                break
    except (OSError, ValueError):
        return "", 0
    return "".join(kept), total


def prompt_with_stdin(prompt: str, data: str, total: int) -> str:
    """The -p prompt followed by the piped input, as Claude Code does it; nothing is added for empty input."""
    if not data.strip():
        return prompt
    text = f"{prompt}\n\n<stdin>\n{data}\n</stdin>"
    if total > len(data):
        text += f"\n[stdin truncated: showed {len(data)} of {total} chars]"
    return text


@dataclasses.dataclass
class OneShot:
    """What -p --output-format json reports."""
    status: str = ""
    result: str = ""
    model: str | None = None
    usage: dict = dataclasses.field(default_factory=dict)
    verification: dict = dataclasses.field(default_factory=dict)
    duration_ms: int | None = None  # wall time of the turn (tools and sub-agents included; not startup)
    ttft_ms: int | None = None  # from sending the first request to its first streamed token

    def to_json(self, exit_code: int) -> dict:
        status = self.status or {EXIT_VERIFY: "verification_failed", EXIT_USAGE: "usage_error",
                                 EXIT_INTERRUPTED: "interrupted"}.get(exit_code, "error")
        return {"result": self.result, "status": status, "exit_code": exit_code, "model": self.model,
                "duration_ms": self.duration_ms, "ttft_ms": self.ttft_ms,
                "usage": self.usage, "verification": self.verification}


PRICES_MAX_BYTES = 2_000_000  # the list is a few KB; a larger one (decoded) is refused
PRICES_DEADLINE = 30.0  # seconds for the whole read, besides the per-read timeout


def _fetch_prices() -> object:
    """Tinfoil's price list, streamed raw (Accept-Encoding: identity; gzip or deflate sent anyway is inflated
    under the cap) and read through localfetch's bounded reader with an overall deadline, as other small JSON
    replies are since 4ee6ba4. Raises on an HTTP error, an over-long or slow reply, or bad JSON."""
    import time

    import httpx

    from . import pricing
    from .web.localfetch import USER_AGENT, read_capped

    deadline = time.monotonic() + PRICES_DEADLINE
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json", "Accept-Encoding": "identity"}
    with httpx.Client(timeout=20.0, follow_redirects=False) as http, \
            http.stream("GET", pricing.PRICES_URL, headers=headers) as r:
        r.raise_for_status()
        body = read_capped(r, PRICES_MAX_BYTES, deadline=deadline, what="Tinfoil's price list")
    try:
        return jsondepth.loads(body)
    except (RecursionError, jsondepth.TooDeep):
        raise ValueError("Tinfoil's price list is nested too deeply") from None


PRICES_HELP = """usage: shh-code prices [-h] [--check]

Print the Tinfoil list prices this version of shh-code uses for its cost estimates (the status line, the
turn summary and /usage), pinned in the source on the date shown. Nothing is fetched unless --check is given.

options:
  -h, --help  show this help message and exit
  --check     fetch Tinfoil's current price list from api.tinfoil.sh and print any difference from the
              pinned table (nothing is updated); exit 0 when they agree, 1 when they differ or the list
              cannot be read. Not allowed with --sealed.
"""


def prices_main(argv: list[str], ui: UI, fetch=_fetch_prices) -> int:
    """`shh-code prices [--check]`: print the pinned Tinfoil prices; with --check, fetch Tinfoil's price
    list again and report differences (nothing is updated). Exit 0 when they agree, 1 when they differ or the
    list cannot be read, 2 for bad arguments."""
    from . import pricing

    if "-h" in argv or "--help" in argv:
        print(PRICES_HELP, end="")
        return EXIT_OK
    if "--sealed" in argv:
        argv = [a for a in argv if a != "--sealed"]
        if argv == ["--check"]:
            ui.error("error: prices --check asks api.tinfoil.sh for the current list; it cannot go with --sealed")
            return EXIT_USAGE
    if argv not in ([], ["--check"]):
        ui.error("usage: shh-code prices [-h] [--check]")
        return EXIT_USAGE
    print(f"Tinfoil prices pinned {pricing.PRICES_CHECKED} "
          f"(US dollars per million tokens; from {pricing.PRICES_SOURCE})")
    for model, p in pricing.PRICES.items():
        if p is None:
            print(f"  {model}: no price (tokens only)")
        else:
            cached = "same as input" if p.cached_per_m is None else f"{p.cached_per_m:g}"
            print(f"  {model}: input {p.input_per_m:g}, cached input {cached}, output {p.output_per_m:g}")

    def usd(v: float | None) -> str:
        return "no price" if v is None else f"${v:g}"

    print(f"  websearch enclave: {usd(pricing.WEBSEARCH_PER_CALL)} per search, {usd(pricing.WEBFETCH_PER_CALL)} "
          f"per fetch, plus {usd(pricing.PII_FILTER_PER_CALL)} PII filter per search; the injection check "
          f"({pricing.SAFEGUARD_MODEL}, or {pricing.SAFEGUARD_MODEL_BEFORE} before websearch v0.6.0) is not estimated")
    if note := pricing.stale_note():
        print(f"  note: {note}")
    if not argv:
        return EXIT_OK
    try:
        data = fetch()
    except Exception as e:  # noqa: BLE001 - network, HTTP status or JSON: report and fail, never guess
        import httpx

        from . import neterr

        detail = neterr.reason(e) if isinstance(e, httpx.TransportError) else f"{type(e).__name__}: {str(e)[:200]}"
        ui.error(f"error: could not read {pricing.PRICES_URL}: {detail}")
        return 1
    diffs = pricing.check(data)
    if not diffs:
        print("check: Tinfoil's current list matches the pinned table")
        return EXIT_OK
    print(f"check: {len(diffs)} difference(s) from Tinfoil's current list; the estimates keep using the pinned "
          f"table until a new shh-code release updates it:")
    for d in diffs:
        print(f"  {d}")
    return 1


def wants_verbose(argv: list[str]) -> bool:
    """--verbose, or any prefix argparse takes for it (--verb, --verbo, ...; "--ver" could be --version), before a
    bare "--": whether a crash shows its traceback."""
    for a in argv:
        if a == "--":
            return False
        if a.startswith("--verb") and "--verbose".startswith(a):
            return True
    return False


def main(argv: list[str] | None = None) -> int:
    if argv is None:  # the real command line (not a test): start over without secrets in the exec-time environment
        keyfile.reexec_without_secret_env()
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        return _entry(argv)
    except BrokenPipeError:  # the reader of stdout (or stderr) went away: `shh-code ... | head -1`
        silence_closed_pipes()
        return EXIT_PIPE
    except KeyboardInterrupt:  # Ctrl-C in a subcommand (`sessions`, `memory`, `prices`) or before startup
        print("\nInterrupted.", file=sys.stderr)
        return EXIT_INTERRUPTED
    except Exception as e:  # a bug: one line saying so, the traceback only with --verbose
        if wants_verbose(argv):
            raise
        from .tools import redact

        detail = redact(f"{type(e).__name__}: {e}")[:300]
        print(f"error: unexpected internal error ({detail}). This is a bug in shh-code; run the same command with "
              "--verbose to see the traceback.", file=sys.stderr)
        return EXIT_INCOMPLETE


def silence_closed_pipes() -> None:
    """Point stdout and stderr at /dev/null, so that the interpreter's final flush of what is still buffered
    for a closed pipe cannot print "Exception ignored ... BrokenPipeError" on the way out."""
    for stream in (sys.stdout, sys.stderr):
        try:
            fd = os.open(os.devnull, os.O_WRONLY)
            os.dup2(fd, stream.fileno())
            os.close(fd)
        except (OSError, ValueError, AttributeError):  # no real file descriptor behind it (tests, a closed stream)
            pass


def _entry(argv: list[str]) -> int:
    from . import paths

    keyfile.remember_env_keys()  # scrubbed from tool output like loaded keys
    problem = paths.home_problem()  # a relative SHH_HOME, before anything reads or writes a file
    if problem:
        print(f"error: {problem}", file=sys.stderr)
        return EXIT_USAGE
    if argv and argv[0] == "sessions":
        from .recorder import project_root
        from .session_cli import sessions_main

        return sessions_main(argv[1:], UI(markdown=False), interactive=_stdin_interactive(), project=project_root())
    if argv and argv[0] == "memory":
        from .memory_cli import memory_main
        from .recorder import project_root

        return memory_main(argv[1:], UI(markdown=False), interactive=_stdin_interactive(), project=project_root())
    if argv and argv[0] == "prices":
        return prices_main(argv[1:], UI(markdown=False))
    mode, voice = CODE, False
    if argv and argv[0] in (CHAT, "voice"):
        mode, voice, argv = CHAT, argv[0] == "voice", argv[1:]
    args = build_parser(mode, voice).parse_args(argv)
    if voice and args.sealed:
        UI(markdown=False).error("error: voice mode cannot go with --sealed (it loads or downloads speech models "
                                 "and opens audio devices); use `shh-code chat --sealed`")
        return EXIT_USAGE
    if voice and (args.prompt is not None or args.download):
        ui = UI(markdown=False)
        if args.prompt is not None:
            ui.error("error: voice mode is interactive; it cannot go with -p (use `shh-code chat -p` instead)")
            return EXIT_USAGE
        from .voice_cli import download_main

        return download_main(args, ui)
    oneshot = args.prompt is not None and not args.list_models
    ui = UI(status=make_status(args), markdown=None if args.markdown else False, oneshot=oneshot)
    if not oneshot and not args.list_models:
        ui.startup = Startup()
    outcome = OneShot() if oneshot else None
    try:
        code = _main(args, ui, outcome)
    except KeyboardInterrupt:  # Ctrl-C at startup (attestation, model list, passphrase) or in the -p turn
        ui.status.close()
        ui.ensure_newline()
        ui.flush_notices()
        ui.warn("Interrupted.")
        code = EXIT_INTERRUPTED
        if outcome is not None:
            outcome.status = "interrupted"
    finally:
        ui.status.close()
        ui.flush_notices()  # a start that ended before its banner was finished: the notices, still said
        ui.startup = None
    if outcome is not None and args.output_format == "json":
        import json

        ui.result_out.write(json.dumps(outcome.to_json(code), ensure_ascii=False) + "\n")
        ui.result_out.flush()
    return code


def _main(args: argparse.Namespace, ui: UI, outcome: OneShot | None) -> int:
    if args.max_tokens is not None and args.max_tokens < 1:
        ui.error("error: --max-tokens must be positive")
        return EXIT_USAGE
    for flag, value in (("--max-turns", args.max_turns), ("--subagent-max-turns", args.subagent_max_turns)):
        if value is not None and value < 1:
            ui.error(f"error: {flag} must be positive")
            return EXIT_USAGE
    if args.output_format != "text" and args.prompt is None:
        ui.error("error: --output-format only applies to -p")
        return EXIT_USAGE
    if getattr(args, "sealed", False):
        problem = sealed_conflict(args)
        if problem:
            ui.error(f"error: {problem}")
            return EXIT_USAGE
        args.incognito = True  # --sealed implies --incognito
        args.no_web = True
    if args.cache_salt_rotate:
        if args.incognito:
            ui.error("error: --cache-salt-rotate writes a new secret to disk; it cannot go with --incognito")
            return EXIT_USAGE
        from .cachesalt import rotate
        try:
            rotate()
        except OSError as e:
            ui.error(f"error: could not rotate the cache salt: {e.strerror or e}")
            return EXIT_USAGE
        _notice(ui, "cache salt rotated", "dim")

    interactive = _stdin_interactive()
    resuming = args.continue_session or args.resume is not None
    if args.continue_session and args.resume is not None:
        ui.error("error: use either -c/--continue or -r/--resume, not both")
        return EXIT_USAGE
    if args.incognito and resuming:
        ui.error("error: --incognito cannot resume a saved session (it neither reads nor writes them)")
        return EXIT_USAGE
    if args.session_id is not None:
        import re

        if resuming or args.incognito:
            ui.error("error: --session-id names a new saved session; it cannot go with -c, -r or --incognito")
            return EXIT_USAGE
        if not re.fullmatch(r"[0-9a-f]{16}", args.session_id):
            ui.error("error: --session-id must be 16 lowercase hex digits")
            return EXIT_USAGE
    if args.prompt is not None and not args.list_models:
        data, total = read_piped_stdin()
        args.prompt = prompt_with_stdin(args.prompt, data, total)
        if total > len(data):
            ui.warn(f"stdin truncated: only the first {approx_tokens(len(data))} of {approx_tokens(total)} are sent")
        if not args.prompt.strip():
            ui.error("error: -p needs a prompt: the one given is empty and nothing was piped in")
            return EXIT_USAGE
    store = loaded = None
    if not args.incognito and not args.list_models:
        from .session_cli import open_store, warn_env_ignored
        from .sessions import SessionError

        try:
            store = open_store(interactive)
        except SessionError as e:
            ui.error(f"error: cannot open the saved sessions: {e}")
            return EXIT_USAGE
        warn_env_ignored(store, ui)
        if args.session_id is not None:
            from .sessions import SUFFIX

            if os.path.lexists(store.project_dir(bucket(getattr(args, "mode", CODE))) / f"{args.session_id}{SUFFIX}"):
                ui.error(f"error: --session-id {args.session_id}: that session already exists; -r "
                         f"{args.session_id} continues it")
                return EXIT_USAGE
        if resuming:
            outcome_ = _load_for_resume(args, store, ui, interactive)
            if isinstance(outcome_, int):
                return outcome_
            loaded = outcome_
            if loaded is not None and _pick_backend_and_model(args, loaded, ui) is not None:
                return EXIT_USAGE
    if not args.list_models and _apply_settings(args, ui) is not None:
        return EXIT_USAGE
    if not args.list_models and _apply_web_settings(args, ui) is not None:
        return EXIT_USAGE

    try:
        backend = BACKENDS[args.backend](args)
    except (BackendError, RuntimeError, ValueError, OSError) as e:
        # ApiKeyError is a RuntimeError; its messages never contain the key itself
        ui.error(f"error: {e}")
        return EXIT_USAGE

    if store is not None:
        store.add_secrets(keyfile.loaded_secrets())  # the API keys and cache secret/salt are never stored
    backend.on_status = ui.set_status
    backend.on_note = ui.note  # e.g. "skipped <host>: runs <tag>, a release line shh doesn't accept ..."
    try:
        return _run(args, backend, ui, store=store, loaded=loaded, interactive=interactive, outcome=outcome)
    finally:
        ui.status.close()
        try:
            backend.close()
        except Exception:  # noqa: BLE001
            pass


def _apply_settings(args: argparse.Namespace, ui: UI) -> int | None:
    """Fill args.model and args.effort from flags, environment and settings files (see settings.py), with
    args.model_source and args.effort_source saying where each came from. A resumed session's model (set
    on args.model already) stays unless --model was typed. Returns EXIT_USAGE on a bad value."""
    from .instructions import find_project_root

    explicit: set[str] = getattr(args, "explicit", set())
    chat = getattr(args, "mode", CODE) == CHAT
    try:
        res = settings.resolve(args.model if "model" in explicit else None, args.effort,
                               None if chat else find_project_root(), chat=chat)
    except settings.SettingsError as e:
        ui.error(f"error: {e}")
        return EXIT_USAGE
    if "model" in explicit:
        args.model_source = "--model"
    elif args.model is not None:
        args.model_source = "the resumed session"
    else:
        args.model, args.model_source = res.model, res.model_source
    args.effort, args.effort_source = res.effort, res.effort_source
    return None


def sealed_conflict(args: argparse.Namespace) -> str:
    """Why these options cannot go with --sealed ("" if they can)."""
    if getattr(args, "no_sandbox", False):
        return ("--no-sandbox runs Bash outside the OS sandbox, which --sealed never does; leave out one of the "
                "two")
    if getattr(args, "web_search", None) is not None or getattr(args, "web_fetch", None) is not None:
        return "--sealed has no web access; it cannot go with --web-search or --web-fetch"
    if getattr(args, "continue_session", False) or getattr(args, "resume", None) is not None:
        return "--sealed cannot resume a saved session (it neither reads nor writes them)"
    if getattr(args, "session_id", None) is not None:
        return "--session-id names a new saved session; it cannot go with --sealed"
    if getattr(args, "cache_salt_rotate", False):
        return "--cache-salt-rotate writes a new secret to disk; it cannot go with --sealed"
    return ""


def _apply_web_settings(args: argparse.Namespace, ui: UI) -> int | None:
    """Resolve args.web_routing (web/webtools.Routing) from --no-web, --web-search, --web-fetch and the user
    settings file's "web" object. Returns EXIT_USAGE on a bad value or a contradiction. --sealed: no routing at
    all (None), so the run has no WebAccess and the agents no web tools."""
    from .web.webtools import resolve_routing

    if getattr(args, "sealed", False):
        args.web_routing = None
        return None

    search, fetch = getattr(args, "web_search", None), getattr(args, "web_fetch", None)
    if getattr(args, "no_web", False) and (search is not None or fetch is not None):
        ui.error("error: --no-web turns web search and fetch off; it cannot go with --web-search or --web-fetch")
        return EXIT_USAGE
    try:
        user, where = settings.web_settings()
        args.web_routing = resolve_routing(search, fetch, getattr(args, "no_web", False), user,
                                           settings.display_path(where))
    except (settings.SettingsError, ValueError) as e:
        ui.error(f"error: {e}")
        return EXIT_USAGE
    return None


def make_status(args: argparse.Namespace, stream=None) -> StatusLine:
    """Spinner on stderr only when it is a terminal; NO_COLOR and TERM=dumb are respected."""
    stream = stream or sys.stderr
    try:
        tty = stream.isatty()
    except (AttributeError, ValueError):
        tty = False
    plain_env = "NO_COLOR" in os.environ
    dumb = os.environ.get("TERM") == "dumb"
    return StatusLine(stream, enabled=tty and not dumb, color=not plain_env, verbose=args.verbose,
                      animations=animations_setting(args))


def animations_setting(args: argparse.Namespace) -> bool | None:
    """True: the secure-activity animation; False: none and a still spinner (--no-animations, ui.animations
    false); None: -p, which keeps the plain spinner it always had and never animates the lock."""
    if getattr(args, "no_animations", False):
        return False
    if getattr(args, "prompt", None) is not None:
        return None
    try:
        return settings.animations_enabled()
    except settings.SettingsError:
        return True  # the bad file is reported where settings are resolved at startup


def _load_for_resume(args: argparse.Namespace, store, ui: UI, interactive: bool,
                     input_fn: Callable[[str], str] | None = None):
    """The session -c/-r asks for: a LoadedSession, None to start fresh (the user agreed), or an exit code."""
    from .session_cli import offer_fresh, pick
    from .sessions import AmbiguousSession, SessionError, SessionNotFound

    input_fn = input_fn or prompt_input
    project = bucket(getattr(args, "mode", CODE))
    try:
        if args.continue_session:
            sid = _newest_readable(store, project, ui)
            if sid is None:
                return EXIT_USAGE
        elif args.resume:
            sid = args.resume
        else:
            if not interactive:
                ui.error("error: -r/--resume without an ID needs a terminal to pick from; pass the id "
                         "(`shh-code sessions list` shows them)")
                return EXIT_USAGE
            sid = pick(store, project, ui, input_fn)
            if sid is None:  # pick() has said why
                return EXIT_OK
        return store.load(sid, project)
    except (SessionNotFound, AmbiguousSession) as e:
        ui.error(f"error: {e}")
        return EXIT_USAGE
    except SessionError as e:
        if offer_fresh(e, ui, interactive, input_fn):
            return None
        return EXIT_USAGE


def _newest_readable(store, project: str, ui: UI) -> str | None:
    """Id of the newest session -c can continue. Newer ones that cannot be read are skipped, each named in a
    line (a damaged or tampered one as a warning, so it is never passed over silently). If none can be read,
    the newest, so that loading it reports the problem."""
    from .session_cli import where

    sessions = store.list_sessions(project)
    if not sessions:
        ui.error(f"error: there is no saved session {where(project)} to continue")
        return None
    readable = next((n for n, info in enumerate(sessions) if info.error is None), None)
    if readable is None:
        return sessions[0].id  # loading it reports why it cannot be read (and may offer a fresh start)
    for info in sessions[:readable]:
        if info.corrupt:
            _notice(ui, f"warning: skipping session {info.id}: {info.error}")
        else:
            _notice(ui, f"skipping session {info.id}, which cannot be read: {info.error}", "dim")
    return sessions[readable].id


def _pick_backend_and_model(args: argparse.Namespace, loaded, ui: UI) -> int | None:
    """Use the resumed session's backend and model unless --backend/--model were given; say so if they differ.
    A session recorded on a removed backend is refused with EXIT_USAGE after saying why."""
    saved_backend, saved_model = loaded.meta.get("backend"), loaded.meta.get("model")
    explicit: set[str] = getattr(args, "explicit", set())
    flag_backend, flag_model = args.backend, args.model
    if _removed(saved_backend):
        ui.error(removed_backend_refusal(loaded.id, saved_backend))
        return EXIT_USAGE
    if saved_backend in BACKENDS and "backend" not in explicit:
        args.backend = saved_backend
    if isinstance(saved_model, str) and saved_model and "model" not in explicit \
            and args.backend == saved_backend:
        args.model = saved_model
    if (saved_backend, saved_model) == (args.backend, args.model):
        if (flag_backend, flag_model) != (args.backend, args.model):
            _notice(ui, f"Resuming on the session's own backend and model: {args.backend} / {args.model}.", "dim")
        return None
    used = f"{args.backend} / {args.model or 'the default model'}"
    _notice(ui, f"This session was saved with {saved_backend} / {saved_model}; continuing on {used} as you asked.")
    return None


def startup_logo(args: argparse.Namespace, ui: UI, **kw):
    """The startup logo (logo.py) for this run: off with -p or --list-models and when the output is not a
    terminal; plain with NO_COLOR; static with animations off; a wordmark on a narrow terminal."""
    from .logo import StartupLogo

    oneshot = getattr(args, "prompt", None) is not None or getattr(args, "list_models", False)
    status = ui.status
    return StartupLogo.for_terminal(ui.out, oneshot=oneshot, animations=animations_setting(args),
                                    lock=status.lock, pause=status.paused, idle=lambda: ui.set_status(IDLE), **kw)


def _ask_withdrawn_with(backend: Backend, permissions) -> None:
    """Point the backend's withdrawn-release question (backends/tinfoil.py WithdrawnPolicy) at `permissions`: a
    yes/no question with no "always", which --yes and auto mode never answer and which is refused without a
    terminal, with the warning itself as the reason. The new-release-line and expired-collateral questions go the
    same way."""
    policy = getattr(backend, "withdrawn", None)
    if policy is None:
        return
    from .attestation.tinfoil import NEW_LINE_NO_TERMINAL, NEW_LINE_QUESTION, WITHDRAWN_QUESTION

    def ask(text: str) -> bool:
        return permissions.ask("withdrawn release", text, WITHDRAWN_QUESTION, always_ok=False,
                               no_terminal=text, denial=False).allowed  # not a tool call: a plain yes or no

    def ask_line(text: str) -> bool:  # a model's release line this install has not accepted (tfa.NewLine)
        return permissions.ask("new release line", text, NEW_LINE_QUESTION, always_ok=False,
                               no_terminal=f"{text} {NEW_LINE_NO_TERMINAL}", denial=False).allowed

    def ask_stale(text: str, question: str) -> bool:  # expired collateral, its issuer down (collateral.Stale)
        return permissions.ask("expired revocation data", text, question, always_ok=False, no_terminal=text,
                               denial=False).allowed
    policy.asker = ask
    policy.line_asker = ask_line
    policy.stale_asker = ask_stale


def attest_with_logo(args: argparse.Namespace, backend: Backend, ui: UI, model: str, **kw):
    """The startup attestation with the logo animating over it: the report, or an exit code after the error.

    The logo hears the attestation's progress reports alongside the status line, and is stopped the moment
    attest() returns or raises (Ctrl-C included: then it only restores the cursor and colours)."""
    show = startup_logo(args, ui, **kw)
    st = _startup(ui)
    if st is not None:
        st.logo = getattr(show, "mode", "off") != "off"
    listener = backend.on_status

    def tee(phase: str, detail: str = "", count: int | None = None) -> None:
        show.on_status(phase, detail, count)
        if listener is not None:
            listener(phase, detail, count)

    backend.on_status = tee
    # a host skipped while the logo animates becomes a dim notice of the banner instead of a line over the logo
    note_listener = getattr(backend, "on_note", None)
    if st is not None:
        backend.on_note = lambda text: st.notice(text, "dim")

    def stop(ok: bool, **kw) -> None:
        # the logo only decorates: a terminal that has gone away (OSError) must not turn into a traceback
        with contextlib.suppress(OSError):
            show.stop(ok, **kw)

    policy = getattr(backend, "withdrawn", None)
    if policy is not None:  # a question about a withdrawn release stops the animation before it is asked
        policy.before_ask = lambda: stop(False, interrupted=True)
    show.start()
    try:
        report = backend.attest(model)
        stop(report.ok)
    except VerificationError as e:
        stop(False)
        ui.error(f"ATTESTATION FAILED: {e}", wrap=True)
        return EXIT_VERIFY
    except ChecksUnavailable as e:  # a service the checks need is down: no check failed, nothing was sent
        stop(False)
        ui.error(f"error: {e.lead}. Try again in a few minutes.", wrap=True)
        return EXIT_INCOMPLETE
    except BackendError as e:
        stop(False)
        ui.error(f"error: attestation request failed: {e}")
        return EXIT_INCOMPLETE
    except BaseException:
        stop(False, interrupted=True)
        raise
    finally:
        try:
            stop(False, interrupted=True)  # a no-op once stopped above; never leaves the cursor hidden
        finally:
            backend.on_status = listener
            if st is not None:
                backend.on_note = note_listener
            if policy is not None:
                policy.before_ask = None
            ui.set_status(IDLE)
    return report


def _run(args: argparse.Namespace, backend: Backend, ui: UI, *, store=None, loaded=None,
         interactive: bool | None = None, outcome: OneShot | None = None) -> int:
    ui.set_status(MODELS)
    try:
        models = backend.list_models()
    except VerificationError as e:
        ui.error(f"VERIFICATION FAILED: {e}")
        return EXIT_VERIFY
    except BackendError as e:
        ui.error(f"error: could not list models: {e}")
        return EXIT_INCOMPLETE
    finally:
        ui.set_status(IDLE)

    if args.list_models:
        for m in models:
            ctx = f"  context {m.context_length}" if m.context_length else ""
            note = f"  ({m.note})" if m.note else ""
            ui.line(f"{m.id}  [{m.provider}]{ctx}{note}")
        return EXIT_OK

    if not models:
        ui.error("error: the backend offers no models that meet the trust policy")
        return EXIT_USAGE
    ids = [m.id for m in models]
    _remember_models(ids)
    model = args.model or ids[0]
    if outcome is not None:
        outcome.model = model
    if model not in ids:
        source = getattr(args, "model_source", "--model")
        ui.error(f"error: model {model!r} (from {source}) is not allowed by the {args.backend} backend. "
                 f"Allowed: {', '.join(ids)}")
        return EXIT_USAGE

    import time

    from .permissions import Permissions

    if interactive is None:
        interactive = _stdin_interactive()
    oneshot = getattr(args, "prompt", None) is not None
    # a withdrawn release is asked about at a terminal only, never in -p (then it is refused with the warning)
    _ask_withdrawn_with(backend, Permissions(interactive=interactive and not oneshot))
    started = time.monotonic()
    report = attest_with_logo(args, backend, ui, model)
    if isinstance(report, int):
        return report
    seconds = time.monotonic() - started
    sealed = bool(getattr(args, "sealed", False))
    if _startup(ui) is not None and report.ok:
        print_verdict(ui, backend, report, args, seconds)
    else:  # -p (on stderr), and a failed attestation: every check in full
        print_banner(ui, backend, report)
        if sealed:
            from .sealed import BANNER

            ui.line(BANNER, "green")
    if sealed:
        if hasattr(ui.status, "set_segment"):
            ui.status.set_segment("sealed", lambda: ("sealed", "green"), first=True)
    if outcome is not None:
        outcome.verification = verification_summary(backend, report)
    if not report.ok:
        ui.error("ATTESTATION FAILED: not every check passed; refusing to continue.", wrap=True)
        return EXIT_VERIFY
    try:
        backend.check_api_key()  # over the attested channel only, so it cannot come earlier
    except VerificationError as e:
        ui.error(f"VERIFICATION FAILED: {e}")
        return EXIT_VERIFY
    except ProviderRefusal as e:
        from .refusal import detail_line, headline

        ui.error(headline(e, startup=True))  # nothing has been sent or saved yet, so there is no session line
        if args.verbose:
            ui.info(detail_line(e))
        if getattr(args, "prompt", None) is not None:  # -p: the same exit code as a refusal during the turn
            if outcome is not None:
                outcome.status = "provider_refused"
            return EXIT_REFUSED
        return EXIT_USAGE
    except BackendError as e:
        ui.error(f"error: {e}")
        return EXIT_USAGE
    finally:
        ui.set_status(IDLE)
    from .agent import max_tokens_problem

    problem = max_tokens_problem(args.max_tokens, backend.max_tokens_limit(model), model)
    if problem:
        ui.error(f"error: --max-tokens: {problem}")
        return EXIT_USAGE

    effort = getattr(args, "effort", None)
    if effort is not None and not _row(ui, "effort", describe_effort(model, effort)):
        ui.line(f"effort: {describe_effort(model, effort)}")
    mode = getattr(args, "mode", CODE)
    scope = _build_scope(args, ui, mode)  # first: it bounds what the instruction files may import
    if isinstance(scope, int):
        return scope
    instructions, lazy = _load_instructions(ui, mode, scope, startup=True)
    memory, memory_off = _open_memory(args, ui, store, mode)

    from .agent import Agent
    from .backends.pool import ModelSessions
    from .web.webtools import WebAccess

    box = _build_bash_sandbox(args, ui, mode)
    box.broad_root = _broad_root_fact(scope)  # told to the model in the Bash description, fixed for the session
    permissions = Permissions(interactive=interactive, auto_yes=args.yes, allow_bash=args.allow_bash, scope=scope,
                              bash_sandbox=box, auto=bool(getattr(args, "auto", False)))
    if hasattr(ui.status, "set_segment"):  # a short marker while auto mode is on (first, so it is dropped last)
        ui.status.set_segment("auto", lambda: ("auto", "yellow") if permissions.auto else "", first=True)
    if not oneshot:  # from now on through the session's own questions, one at a time with the tools'
        _ask_withdrawn_with(backend, permissions)
    pool = ModelSessions(backend, model, report)
    routing = getattr(args, "web_routing", None)
    web = (WebAccess(routing, incognito=bool(args.incognito), withdrawn=getattr(backend, "withdrawn", None))
           if routing is not None else None)
    if web is not None and web.enabled and routing is not None:
        if not _row(ui, "web", *web_parts(routing)):
            ui.line(f"web: search {routing.search}, fetch {routing.fetch} (every query and URL is asked; /web)")
        _vpn_notes(ui, web)
    else:
        _row(ui, "web", web_off_reason(args, routing))

    def on_compaction(info: dict) -> None:  # auto and manual compactions both end up in the session
        if agent.recorder is not None:
            agent.recorder.record_compaction(agent, info)

    agent = Agent(backend, permissions, ui, cwd=os.getcwd(), max_tokens=args.max_tokens,
                  show_reasoning=args.show_reasoning, signing_address=report.signing_address,
                  max_iterations=args.max_turns, max_agent_turns=args.subagent_max_turns,
                  verbose=args.verbose, sessions=pool, project_instructions=instructions,
                  effort=effort, on_compaction=on_compaction, memory=memory, mode=mode, web=web,
                  lazy_instructions=lazy, steps=_steps_setting(ui, mode),
                  history_search=_history_search_setting(ui, mode))
    _attach_memory(agent, memory, memory_off)
    print_mode(ui, agent)
    if permissions.auto and not oneshot:  # what --auto lets through here, and what it still asks
        _auto_command("", agent, ui, started=True)
    _set_usage_model(agent, pool, models, model)

    sessions = None
    try:
        sessions = _start_recording(args, agent, ui, store, loaded, report, model, interactive)
        if isinstance(sessions, int):
            return sessions
        sessions.pool = pool
        sessions.incognito = bool(args.incognito)
        sessions.args = args
        finish_banner(ui)
        if getattr(args, "voice", False) and args.prompt is None:
            from .voice_cli import start_voice

            sessions.voice = start_voice(ui, agent, incognito=bool(args.incognito), confirm_flag=args.confirm)
        if args.prompt is not None:
            agent.oneshot = True  # a refused request is then explained for the shell, not the REPL
            try:
                result = agent.run_turn(args.prompt)
            except KeyboardInterrupt:
                if outcome is not None:  # main() reports the interruption; the usage the line showed goes too
                    outcome.model = getattr(agent, "model", model)
                    outcome.usage = usage_summary(agent)
                raise
            ui.ensure_newline()
            code = oneshot_exit(result.status)
            if outcome is not None:
                outcome.status, outcome.result = result.status, result.text
                outcome.model = getattr(agent, "model", model)
                outcome.usage = usage_summary(agent)
                outcome.verification = verification_summary(backend, report, agent)
                outcome.duration_ms, outcome.ttft_ms = timing_summary(agent)
            if result.status == "done" and args.output_format == "text":
                ui.result(result.text)
            return code

        return repl(agent, ui, interactive, sessions=sessions)
    finally:
        if getattr(sessions, "voice", None) is not None:
            from .voice_cli import close as close_voice

            close_voice(sessions)
        if agent.recorder is not None:
            agent.recorder.close()
        if web is not None:
            try:
                web.backends.close()
            except Exception:  # noqa: BLE001
                pass
        pool.close()  # the backends of other models; main() closes the main one after this


def bucket(mode: str) -> str:
    """Where a mode's sessions live: the project directory (code), or the chat bucket."""
    from .recorder import project_root
    from .sessions import CHAT_PROJECT

    return CHAT_PROJECT if mode == CHAT else project_root()


def print_mode(ui: UI, agent) -> None:
    """The banner line of chat mode: the mode and the tools the model has (a row of the interactive banner,
    whose header names the mode)."""
    if getattr(agent, "mode", CODE) == CHAT and not _row(ui, "tools", *(agent.tools or ["none"])):
        ui.line(f"chat mode   tools: {', '.join(agent.tools) or 'none'}", "bold")


def web_parts(routing) -> list[str]:
    """The banner's web row: where search and fetch go, and that each one asks."""
    def where(value: str) -> str:
        return "tinfoil, then local" if value == "tinfoil-then-local" else value

    return [f"search: {where(routing.search)}", f"fetch: {where(routing.fetch)}", "asks each time"]


def _vpn_notes(ui: UI, web) -> None:
    """The dim VPN notes for search or fetch that just became local (WebAccess.take_vpn_notes): in the banner's
    notices while it is being collected, else as dim lines."""
    st = _startup(ui)
    for note in web.take_vpn_notes():
        if st is not None:
            st.notice(note, "dim")
        else:
            ui.info(note)


def web_off_reason(args: argparse.Namespace, routing) -> str:
    if getattr(args, "sealed", False):
        return "off (sealed)"
    source = getattr(routing, "search_source", "") if routing is not None else ""
    if getattr(args, "no_web", False) or source == "--no-web":
        return "off (--no-web)"
    if source.startswith("settings") or "settings.json" in source:
        return "off (settings.json)"
    return "off"


# The run's code-mode instructions as first read (real cwd -> (text, tree, loaded)). A /mode switch back to code
# mode reuses them rather than reading the files again: by then the model may have written ./SHH.md, ../SHH.md, an
# SHH.local.md, a .shh/SHH.md or a file one of them imports, and none of that may become instructions.
_RUN_INSTRUCTIONS: dict[str, tuple[str | None, Any, list[str]]] = {}


def _load_instructions(ui: UI, mode: str, scope=None, *, startup: bool = False):
    """(text, tree): the AGENTS.md / SHH.md / SHH.local.md text for code mode (with the banner line, warnings
    and the once-per-run SHH.local.md hint) and the run's snapshot of the instruction files below the current
    directory, which are loaded later, as the agent reaches them (instructions.InstructionTree); chat mode
    loads none. `scope` bounds what @imports may reach. The files are read once per run: at startup, or at the
    first switch to code mode of a run that started in chat mode (whose tools cannot write files); later calls
    give that first reading again (_RUN_INSTRUCTIONS)."""
    if startup:
        _RUN_INSTRUCTIONS.clear()
    if mode == CHAT:
        return None, None
    from .instructions import SNAPSHOT_MAX_ENTRIES, SNAPSHOT_MAX_SECONDS, gitignore_hint, load as load_instructions

    key = os.path.realpath(os.getcwd())
    if key in _RUN_INSTRUCTIONS:
        text, cached_tree, loaded = _RUN_INSTRUCTIONS[key]
        if loaded:
            ui.line(f"instructions: {', '.join(loaded)} (as read at startup; changes since then are not used)")
        return text, cached_tree
    instructions = load_instructions(scope=scope, lazy=True)
    _RUN_INSTRUCTIONS[key] = (instructions.text, instructions.tree, list(instructions.loaded))
    for w in instructions.warnings:
        _notice(ui, w)
    if not _row(ui, "rules", *(instructions.loaded or ["none"])) and instructions.loaded:
        ui.line(f"instructions: {', '.join(instructions.loaded)}")
    tree = instructions.tree
    if tree is not None and tree.truncated:
        _notice(ui, f"warning: the scan for instruction files below this directory stopped after "
                f"{tree.entries - 1:,} entries (at most {SNAPSHOT_MAX_ENTRIES:,} or {SNAPSHOT_MAX_SECONDS:g} s); "
                "files it did not reach are not loaded")
    hint = gitignore_hint(instructions, scope=scope)
    if hint:
        _notice(ui, hint, legacy=ui.info)
    return instructions.text, tree


def _steps_setting(ui: UI, mode: str) -> bool:
    """settings "steps": whether the model gets the Steps tool (ordered steps). A bad value warns and leaves it off."""
    from .instructions import find_project_root

    try:
        return settings.steps_enabled(None if mode == CHAT else find_project_root())
    except settings.SettingsError as e:
        _notice(ui, f"warning: {e}; the Steps tool is off for this run")
        return False


def _history_search_setting(ui: UI, mode: str) -> bool:
    """settings "history_search": whether the model gets SearchHistory. A bad value warns and leaves it off."""
    from .instructions import find_project_root

    try:
        return settings.history_search_enabled(None if mode == CHAT else find_project_root())
    except settings.SettingsError as e:
        _notice(ui, f"warning: {e}; SearchHistory is off for this run")
        return False


def _attach_memory(agent, memory, memory_off: str | None) -> None:
    agent.memory_off = memory_off  # why memory is off, for '#' and /memory
    if memory is not None:  # memory changes go into the session log (and /audit), whichever session is current
        memory.on_change = lambda change: agent.recorder.memory_change(change) if agent.recorder else None


def _open_memory(args: argparse.Namespace, ui: UI, store, mode: str = CODE):
    """(the run's memory.Memory, None) after printing the banner's memory line, or (None, why it is off) when
    memory is off or unreadable. In incognito mode it is read-only and opening it creates nothing. In chat mode
    it holds the user scope only, and only the user settings file can turn it off."""
    from .instructions import find_project_root
    from .memory import Memory, MemoryStore
    from .sessions import SessionError, SessionStore

    chat = mode == CHAT
    if getattr(args, "sealed", False):  # not even read: nothing saved earlier reaches the model
        if not _row(ui, "memory", "off (sealed: saved memories are not read)"):
            ui.line("memory: off (--sealed: saved memories are not read)")
        return None, "--sealed reads and writes no saved memories"
    if args.no_memory:
        if not _row(ui, "memory", "off (--no-memory)"):
            ui.line("memory: off (--no-memory)")
        return None, "--no-memory was given"
    try:
        if not settings.memory_enabled(None if chat else find_project_root()):
            if not _row(ui, "memory", "off (settings.json)"):
                ui.line("memory: off (settings.json)")
            return None, '"memory": false in settings.json'
    except settings.SettingsError as e:
        _notice(ui, f"warning: {e}; memory is off for this run")
        _row(ui, "memory", "off (bad setting)")
        return None, "settings.json has a bad \"memory\" value (see the warning at startup)"
    keys = store if store is not None else SessionStore(fsync=False)  # incognito: only reads, creates nothing
    memory = Memory(MemoryStore(keys, bucket(mode), user_only=chat), writable=not args.incognito)
    try:
        user, project = memory.store.counts()
    except (SessionError, OSError) as e:
        _notice(ui, f"warning: the saved memories cannot be read ({e}); memory is off for this run")
        _row(ui, "memory", "off (cannot be read)")
        return None, "the saved memories could not be read (see the warning at startup); nothing was changed"
    if _startup(ui) is not None:
        parts = [f"{user} user"] if chat else [f"{user} user", f"{project} project"]
        if args.incognito:
            parts[-1] += " (read-only)"
        _row(ui, "memory", *parts)
        return memory, None
    counts = f"{user} user" if chat else f"{user} user, {project} project"
    ui.line(f"memory: {counts}" + ("  (read-only: incognito)" if args.incognito else ""))
    return memory, None


def oneshot_exit(status: str) -> int:
    """Exit code of a -p run from the turn's status."""
    return {"done": EXIT_OK, "verification_failed": EXIT_VERIFY, "denied": EXIT_DENIED,
            "provider_refused": EXIT_REFUSED, "cancelled": EXIT_INTERRUPTED}.get(status, EXIT_INCOMPLETE)


def usage_summary(agent) -> dict:
    s = agent.usage.run()  # this run's: a resumed session's earlier runs are in session_cost_usd only
    usd, complete = agent.usage.cost(earlier=False)
    session_usd, session_complete = agent.usage.cost()
    mark, end = getattr(agent, "turn_cost_mark", None), getattr(agent, "turn_cost_end", None)
    return {"input_tokens": s.prompt, "output_tokens": s.completion, "cached_tokens": s.cached,
            "requests": s.requests, "provenance": s.provenance,
            # tokens x pinned Tinfoil list prices (pricing.py); null when no model in use has a pinned price
            "estimated_cost_usd": None if usd is None else round(usd, 6), "estimated_cost_complete": complete,
            # the same for the whole session, a resumed one's earlier runs included (the turn line's "session $x")
            "session_cost_usd": None if session_usd is None else round(session_usd, 6),
            "session_cost_complete": session_complete,
            # what the turn line showed: everything recorded since the last settled turn line (normally this run's
            # turn alone; the session's cost went up by this much): usd null when unpriced
            "turn_cost": None if mark is None else agent.usage.turn_cost(mark, end)}


def timing_summary(agent) -> tuple[int | None, int | None]:
    """(duration_ms, ttft_ms) of the agent's last turn, for --output-format json."""
    from .timing import ms

    t = getattr(agent, "turn_timing", None)
    if t is None:
        return None, None
    return ms(t.total), ms(t.ttft)


def verification_summary(backend: Backend, report: AttestationReport, agent=None) -> dict:
    """A compact account of what was verified, for --output-format json."""
    a = report.audit or {}
    out = {"backend": report.backend or backend.name, "model": report.model, "strict": True,
           "attestation_ok": report.ok, "enclave": a.get("enclave_host"), "release": a.get("release"),
           "platform": a.get("platform"), "gpus": a.get("gpus"),
           "signing_address": report.signing_address or None}
    if agent is not None:
        log = list(agent.verification_log)
        out["responses_verified"] = len(log)
        out["byte_binding"] = all(e.get("byte_binding") is True for e in log) if log else None
    return out


def _set_usage_model(agent, pool, models, model: str) -> None:
    """Point the usage tracker at `model`, with the attested enclave's own context window when it gave one."""
    info = next((m for m in models if m.id == model), None)
    if info is None:
        return
    window = pool.context_length(model)
    if window:  # read from the attested enclave itself, so no "?" guess is needed
        info = dataclasses.replace(info, context_length=window)
    agent.usage.set_model(info)


@dataclasses.dataclass
class Sessions:
    """What the REPL's session commands need."""
    store: object  # SessionStore, or None in incognito mode
    project: str  # the bucket: the project directory, or sessions.CHAT_PROJECT in chat mode
    meta: dict
    report: AttestationReport
    interactive: bool
    pool: ModelSessions | None = None
    incognito: bool = False  # nothing may be written (settings included)
    args: Any = None  # the parsed command line (for /mode: --no-memory, --incognito)
    voice: object = None  # voice.session.VoiceMode once voice has been switched on (voice_cli.py)

    @property
    def mode(self) -> str:
        return self.meta.get("mode", CODE)


def _start_recording(args, agent, ui: UI, store, loaded, report: AttestationReport, model: str,
                     interactive: bool):
    """Attach a SessionRecorder to the agent (restoring a resumed conversation first). Returns the REPL's
    Sessions, or an exit code."""
    from .recorder import SessionRecorder
    from .sessions import SessionError

    mode = getattr(args, "mode", CODE)
    project = bucket(mode)
    meta = session_meta(args.backend, model, mode)
    ctx = Sessions(store, project, meta, report, interactive)
    if store is None:
        agent.recorder = SessionRecorder(None, project, meta, ui, report=report)
        if not args.list_models and not _row(ui, "saving", "off (sealed)" if getattr(args, "sealed", False)
                                             else "off (incognito)"):
            ui.line("incognito: nothing from this conversation is saved", "yellow")
        return ctx
    writer = None
    if loaded is not None:
        try:
            # locks the file, then reads and verifies it again; the conversation is restored from that read,
            # not from the one before the attestation, so nothing appended in between is lost or doubled
            writer = store.open_append(loaded.id, project)
        except SessionError as e:
            from .session_cli import describe_load_error

            ui.error(f"error: {describe_load_error(e)}")
            return EXIT_USAGE
        loaded = writer.loaded
        if loaded.warning:
            _notice(ui, f"warning: {loaded.warning}")
        try:
            agent.restore(loaded.messages, loaded.todos, loaded.subagent_summaries, loaded.todos_now,
                      earlier=earlier_messages(loaded), kept=loaded.kept)
            _restore_web_taint(agent, loaded)
        except ValueError as e:
            writer.close()
            ui.error(f"error: {e}")
            return EXIT_USAGE
        agent.usage.new_session(agent.usage.earlier_from(loaded.records))
    agent.recorder = SessionRecorder(store, project, meta, ui, report=report, writer=writer, loaded=loaded,
                                     session_id=args.session_id)
    if loaded is not None:
        resumed = (f"resumed session {loaded.id}: {loaded.title or '(untitled)'} ({loaded.turns} earlier "
                   f"turn{'' if loaded.turns == 1 else 's'}; history re-sent encrypted to the enclave attested above)")
        if _row(ui, "saving", "on", f"session {loaded.id} (resumed)"):
            _notice(ui, resumed, "dim")
        else:
            ui.line(resumed)
        _kept_notice(agent, ui, interactive)
    elif getattr(args, "session_id", None):
        _row(ui, "saving", "on", f"session {args.session_id}")
    else:
        _row(ui, "saving", "on", "encrypted, from the first turn")
    return ctx


def _kept_notice(agent, ui: UI, interactive: bool) -> None:
    """After -c, -r or /resume: say that the session has sub-agents stopped mid-task (kept.py) and what happens."""
    items = getattr(getattr(agent, "kept", None), "items", None)
    if not items:
        return
    n = len(items)
    what = f"{n} sub-agent{'s were' if n != 1 else ' was'} stopped mid-task in this session and kept"
    if interactive:
        ui.warn(f"{what}: after your next message is verified you'll be asked whether to resume "
                f"{'them' if n != 1 else 'it'} (/agents lists, resumes or drops them now).")
    else:
        ui.warn(f"{what}; without a terminal {'they stay' if n != 1 else 'it stays'} kept, not resumed.")


def _restore_web_taint(agent, loaded) -> None:
    """A resumed session that had web content in it keeps the memory-after-web rule (web/webtools.py)."""
    from .web.webtools import session_tainted

    agent.web_tainted = bool(getattr(agent, "web_tainted", False) or session_tainted(loaded))


def session_meta(backend: str | None, model: str | None, mode: str) -> dict:
    """Record 0 of a new session; chat sessions say so and name no directory."""
    if mode == CHAT:
        return {"backend": backend, "model": model, "mode": CHAT, "version": package_version()}
    from .recorder import project_root

    return {"backend": backend, "model": model, "cwd": project_root(), "version": package_version()}


def repl(agent, ui: UI, interactive: bool, input_fn: Callable[[str], str] | None = None,
         sessions: Sessions | None = None) -> int:
    pending = None
    watcher = None
    read_line = None
    if input_fn is None:
        input_fn = prompt_input  # colour codes in prompts made safe for readline's width count
        if interactive:
            slash = _slash_commands(agent, sessions)
            read_line = _make_reader(slash)  # prompt_toolkit: "/" suggestions; None means readline
            # line editing, in-memory history and bracketed paste; nothing is written to disk. Questions
            # asked during a turn go through readline even when the main prompt is prompt_toolkit's.
            setup_readline(None if read_line is not None else _readline_completer(slash))
            if read_line is None:
                pending = stdin_pending  # a paste without bracketed paste arrives as lines already waiting
            if esc_interrupt_setting():
                watcher = escwatch.make_watcher()  # Esc stops a turn like Ctrl-C (None without a terminal)
    queue = None
    if watcher is not None and getattr(agent, "depth", 0) == 0:
        from .msgqueue import MessageQueue

        queue = MessageQueue(_is_command)  # Enter during a turn queues the line (msgqueue.py)
        watcher.queue = queue
        with contextlib.suppress(AttributeError):
            agent.queued = queue.take_messages
    escwatch.install(watcher)
    try:
        return _repl_loop(agent, ui, interactive, input_fn, sessions, pending, watcher is not None, read_line,
                          queue)
    finally:
        clear_history()  # the prompts typed here are not kept in memory past the REPL either
        lineinput.detach_external()
        escwatch.install(None)
        if queue is not None:
            with contextlib.suppress(AttributeError):
                agent.queued = None
        if watcher is not None:
            watcher.stop()


_MODEL_IDS: list[str] = []  # the allowed models as last listed (startup, /model): /model completes these


def _remember_models(ids: list[str]) -> None:
    _MODEL_IDS[:] = ids


def _slash_commands(agent, sessions):
    """What "/" completes: the commands, the model ids last listed (no network call), and this project's
    saved sessions for /resume, each with its name (session_cli.SessionNames: decrypted locally the first time
    the menu asks, kept in memory only, ids alone while passphrase mode is locked). Incognito and sealed runs
    have no store, so /resume completes nothing there, as /resume itself lists nothing."""
    from .ptkinput import SlashCommands
    from .session_cli import SessionNames
    from .status import _utf8

    def models():
        current = getattr(agent, "model", None)
        return list(dict.fromkeys(([current] if current else []) + _MODEL_IDS))

    def current():
        return getattr(getattr(agent, "recorder", None), "session_id", None)

    def session_ids():
        return store.session_ids(sessions.project)

    store = getattr(sessions, "store", None)
    source = None
    if store is not None and hasattr(store, "session_stats"):
        source = SessionNames(store, sessions.project, current)
    elif store is not None and hasattr(store, "session_ids"):
        source = session_ids
    return SlashCommands(models=models, sessions=source, utf8=_utf8(sys.stdout))


def _make_reader(slash):
    """The prompt_toolkit main prompt, or None where it cannot run (not a terminal, TERM=dumb, no package)."""
    from . import ptkinput

    if not ptkinput.usable():
        return None
    try:
        reader = ptkinput.PromptReader(slash, erase_when_done=True)  # _repl_loop shows it again (ui.user_message)
    except Exception:  # noqa: BLE001 - e.g. a terminal prompt_toolkit cannot drive: keep readline
        return None
    lineinput.use_external_prefill(True)
    return reader


def _readline_completer(slash):
    from .ptkinput import readline_completer

    def line_buffer() -> str:
        rl = sys.modules.get("readline")
        return rl.get_line_buffer()[:rl.get_endidx()] if rl is not None else ""

    return readline_completer(slash, line_buffer)


def _tty_state():
    """The terminal's termios settings, to put back if the prompt_toolkit prompt fails (None: no terminal)."""
    try:
        import termios

        return termios.tcgetattr(sys.stdin.fileno())
    except Exception:  # noqa: BLE001 - no terminal, or no termios: nothing to restore
        return None


def _restore_tty(saved) -> None:
    """After the prompt_toolkit prompt failed: line mode and echo as they were, bracketed paste off, the
    cursor shown, and a fresh line."""
    try:
        if saved is not None:
            import termios

            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, saved)
    except Exception:  # noqa: BLE001 - best effort; readline sets its own mode per line anyway
        pass
    try:
        sys.stdout.write("\x1b[?2004l\x1b[?25h\r\n")
        sys.stdout.flush()
    except Exception:  # noqa: BLE001
        pass


def esc_interrupt_setting() -> bool:
    try:
        return settings.esc_interrupt_enabled()
    except settings.SettingsError:
        return True  # the bad file is reported where settings are resolved at startup


def _queued_backlog(entries: list[str]) -> list[str]:
    """What was queued during the turn just ended, in the order it runs: the commands as typed, then the plain
    messages, which go as one message (_next_queued), so a queued "!" command's output goes along with them."""
    return [e for e in entries if _is_command(e)] + [e for e in entries if not _is_command(e)]


def _next_queued(backlog: collections.deque[str]) -> tuple[str, str]:
    """The next line from the backlog and how the screen shows it: a command as itself, or all the queued
    messages as one (msgqueue.delivery_text), shown as typed (msgqueue.shown_text). The backlog keeps the
    entries as typed until then, so a stop before this puts them back unchanged."""
    from .msgqueue import delivery_text, shown_text

    first = backlog.popleft()
    if _is_command(first):
        return first, first
    messages = [first]
    while backlog and not _is_command(backlog[0]):
        messages.append(backlog.popleft())
    return delivery_text(messages), shown_text(messages)


def _not_sent(ui: UI, backlog, queue) -> None:
    """A queued /exit: say what was queued after it and is not being sent or run."""
    left = list(backlog) + (queue.take_all() if queue is not None else [])
    backlog.clear()
    if left:
        ui.warn(f"Not sent or run (queued with /exit): {len(left)} item{'s' if len(left) != 1 else ''}.")
        for item in left:
            ui.line(item, "dim")


def _repl_loop(agent, ui: UI, interactive: bool, input_fn: Callable[[str], str], sessions, pending,
               esc: bool, read_line: Callable[[str, str], str] | None = None, queue=None) -> int:
    from .banner import glyphs, hint

    ui.info(hint(esc, glyphs(getattr(ui, "utf8", True))))  # "  /help commands · Esc stops a reply · Ctrl-D exits"
    last_status = "done"
    # how the message just typed stays on screen: prompt_toolkit erases it on Enter and the loop shows it again
    # (a message as ui.user_message's "›" block, a command as a dim echo); readline leaves the typed text where
    # it is, prompt and continuation lines included, and it is not redrawn: counting the rows it took (wrapped
    # lines, a paste, a terminal resized meanwhile) cannot be done reliably enough to overwrite them safely
    erased = bool(getattr(read_line, "erases", False))
    # the main prompt on readline takes the type-ahead as its starting text; questions never do
    main_input = lineinput.main_input if input_fn is prompt_input else input_fn
    # queued during a turn, run before the next prompt; kept on the queue so a stop can take it back
    backlog: collections.deque[str] = queue.backlog if queue is not None else collections.deque()
    while True:
        if interactive:
            ui.gap()  # a blank line between turns, and before the prompt after a command's output
        if not backlog and queue is not None and len(queue):
            backlog.extend(_queued_backlog(queue.take_all()))
        from_queue = bool(backlog)
        shown = ""
        saved_tty = _tty_state() if interactive and read_line is not None and not from_queue else None
        try:
            if from_queue:
                line, shown = _next_queued(backlog)
            elif interactive:
                with ui.status.paused():  # nothing may draw over the prompt while it is being edited
                    if read_line is not None:
                        run_above = getattr(read_line, "run_above", None)
                        # other threads' lines (a voice error, say) go above the prompt, not into it
                        gate = ui.foreign_writes(run_above) if run_above is not None and hasattr(
                            ui, "foreign_writes") else contextlib.nullcontext()
                        if hasattr(read_line, "shell_prompt"):  # "!" at the start shows shell mode
                            offered = getattr(agent, "user_shell_offered", None)
                            read_line.shell_prompt = (ui.style("! ", "bold", "yellow")
                                                      if callable(offered) and offered() else None)
                        with gate:
                            line = read_line(ui.style("› ", "bold"), ui.style("… ", "dim"))
                    else:
                        line = read_message(main_input, ui.style("› ", "bold"), ui.style("… ", "dim"),
                                            pending=pending)
            else:
                line = input_fn("")
        except EOFError:
            ui.ensure_newline()
            return EXIT_VERIFY if last_status == "verification_failed" and not interactive else EXIT_OK
        except KeyboardInterrupt:
            if getattr(sessions, "voice", None) is not None:
                sessions.voice.stop_speaking()  # Ctrl-C at the prompt stops a reply being spoken
            ui.line()
            continue
        except Exception as e:  # only the prompt_toolkit prompt; readline's errors propagate
            if read_line is None:
                raise
            # the prompt_toolkit prompt broke (a terminal it cannot drive, a bug): carry on with readline
            # rather than end the session, with the terminal put back the way it was before the prompt
            _restore_tty(saved_tty)
            ui.warn(f"The prompt failed ({type(e).__name__}: {e}); continuing with the plain line editor.")
            clear = getattr(read_line, "clear_history", None)
            if clear is not None:
                clear()
            lineinput.detach_external()
            read_line, erased, pending = None, False, stdin_pending
            setup_readline(_readline_completer(_slash_commands(agent, sessions)))
            continue
        text = line.strip()
        if from_queue:  # shown once, the way a message typed at the prompt is
            if "\n" not in text and _is_command(text):
                ui.echo(text)
            else:
                ui.user_message(shown.strip())
        elif interactive and not erased:
            ui.typed()  # readline left the message on screen as typed
        if from_queue:
            pass
        elif text and erased:
            if "\n" not in text and _is_command(text):
                ui.echo(text)
            else:
                ui.user_message(text)
        elif text and interactive and not _is_command(text):
            ui.gap()  # readline: the typed message, a blank line, then the reply
        voice = _active_voice(sessions)
        if voice is not None:
            # any line entered stops a reply being spoken; an empty Enter that did so does nothing more
            stopped = voice.stop_speaking()
            if not text and not stopped:
                from .voice_cli import listen

                said = listen(voice, agent, ui, input_fn)
                if said:  # a transcript is a message, never a command (a spoken "# ..." saves no memory)
                    last_status = _turn(agent, ui, said) or last_status
                continue
        if not text:
            continue
        if "\n" in text:  # a multi-line message is always a message: commands are single lines
            last_status = _turn(agent, ui, text) or last_status
            continue
        if text in ("/exit", "/quit"):
            _not_sent(ui, backlog, queue)
            return EXIT_OK
        sealed_refusal = _sealed_refusal(text, sessions)
        if sealed_refusal:
            ui.warn(sealed_refusal)
            continue
        if text.startswith("!"):
            if from_queue:
                lineinput.discard_pending()  # keys typed since the turn ended are not the command's input
            _shell_command(text, agent, ui, interactive)
            continue
        if text.startswith("#"):
            from .memory_cli import quick_add

            quick_add(text, getattr(agent, "memory", None), ui, interactive, input_fn,
                      off=getattr(agent, "memory_off", None))
            continue
        if text == "/help":
            ui.line(HELP_TEXT)
            continue
        if text == "/usage":
            ui.line(agent.usage.table())
            continue
        if text in ("/todos", "/plan"):
            ui.line(agent.todo_report())
            continue
        if text == "/clear":
            agent.reset()
            clear_history()  # Up-arrow no longer recalls the cleared conversation's prompts
            _new_usage_session(agent)
            if agent.recorder is not None:
                agent.recorder.close()
                agent.recorder = _fresh_recorder(agent.recorder, ui)
            ui.info("Conversation cleared." + ("" if agent.recorder is None or agent.recorder.incognito
                                               else " The next prompt starts a new session."))
            continue
        command, _, rest = text.partition(" ")
        rest = rest.strip()
        if command in ("/sessions", "/rename", "/audit", "/resume"):
            _session_command(command, rest, agent, ui, interactive, input_fn, sessions)
            continue
        if command == "/model":
            _model_command(rest, agent, ui, sessions)
            continue
        if command == "/effort":
            _effort_command(rest, agent, ui, sessions)
            continue
        if command == "/attest":
            from .attest_cli import attest_command

            attest_command(rest, agent, ui, sessions)
            continue
        if command == "/compact":
            _compact_command(rest, agent, ui)
            continue
        if command == "/agents":
            last_status = _agents_command(rest, agent, ui) or last_status
            continue
        if command == "/mode":
            _mode_command(rest, agent, ui, sessions)
            continue
        if command == "/memory":
            from .memory_cli import memory_command

            memory_command(rest, getattr(agent, "memory", None), ui, interactive, input_fn,
                           off=getattr(agent, "memory_off", None))
            continue
        if command == "/voice":
            from .voice_cli import voice_command

            voice_command(rest, agent, ui, sessions)
            continue
        if text == "/replay":
            from .voice_cli import replay_command

            replay_command(ui, sessions)
            continue
        if command == "/web":
            _web_command(rest, agent, ui)
            continue
        if command == "/add-dir":
            _add_dir_command(rest, agent, ui)
            continue
        if command == "/auto":
            _auto_command(rest, agent, ui)
            continue
        if command == "/init":
            status = _init_command(agent, ui, interactive, input_fn)
            last_status = status or last_status
            continue
        if text.startswith("/") and " " not in text:
            ui.warn(f"Unknown command {text}; type /help.")
            continue
        last_status = _turn(agent, ui, text) or last_status


def _sealed_refusal(text: str, sessions) -> str:
    """The message for a REPL command --sealed refuses ("" when the run is not sealed or the command is fine)."""
    if not getattr(getattr(sessions, "args", None), "sealed", False):
        return ""
    from .sealed import command_refusal

    return command_refusal(text)


def _is_command(text: str) -> bool:
    """Whether _repl_loop takes this line as a command (a "#" memory, a "!" shell command) rather than a message:
    multi-line text is always a message, and so is "/..." with a space unless it names a command."""
    if "\n" in text:
        return False
    if text.startswith(("#", "!")):
        return True
    if not text.startswith("/"):
        return False
    from .commands import COMMANDS

    return " " not in text or text.split(" ", 1)[0] in {name for name, _ in COMMANDS} | {"/exit", "/quit"}


def _shell_command(text: str, agent, ui: UI, interactive: bool) -> None:
    """"! <command>": run it in the user's own shell and put it, scrubbed, into the conversation (usershell.py)."""
    from . import usershell
    from .ui import sanitize_line

    if getattr(agent, "mode", CODE) == CHAT:
        ui.warn(usershell.CHAT_REFUSAL)
        return
    offered = getattr(agent, "user_shell_offered", None)
    if callable(offered) and not offered():  # --sealed (refused before this already), or not the main agent
        from .sealed import command_refusal

        ui.warn(command_refusal("!") or "! is not available here; nothing was run.")
        return
    command = usershell.parse(text) or ""
    if not command:
        ui.info(usershell.USAGE)
        return
    ui.info(f"$ {sanitize_line(command)}")
    with ui.status.paused():
        r = usershell.run(command, Path(agent.cwd), ui.out,
                          terminal=usershell.terminal_fd() if interactive else None)
    ui.typed()  # the command wrote to the screen itself
    if r.error:
        ui.warn(f"Not run: {r.error}.")
    elif r.interrupted:
        ui.warn(f"stopped (exit {r.exit_code})")
    elif r.exit_code:
        ui.warn(f"exit {r.exit_code}")
    scrubbed = usershell.scrub(r)
    agent.add_user_shell(usershell.block(r, scrubbed))
    if scrubbed.withheld:
        ui.warn(f"Kept from the model: {'; '.join(scrubbed.withheld)}. Your screen above shows the output as it was.")
    if not getattr(agent, "user_shell_told", False):
        agent.user_shell_told = True
        ui.info("Added to the conversation: the model sees it with your next message. It ran in your own shell, "
                "not in the sandbox.")


def _active_voice(sessions):
    if getattr(sessions, "voice", None) is None:
        return None
    from .voice_cli import active

    return active(sessions)


def _agents_command(rest: str, agent, ui: UI) -> str | None:
    """/agents: the kept sub-agents (kept.py); /agents resume [N|all] runs them now, /agents drop [N|all]."""
    from .kept import summary

    kept = getattr(agent, "kept", None)
    items = list(kept.items) if kept is not None else []
    verb, _, which = rest.partition(" ")
    verb, which = verb.strip().lower(), which.strip().lower() or "all"
    if not verb or verb == "list":
        if not items:
            ui.info("No sub-agents are kept: one is kept when it stops mid-task because a reply failed "
                    "verification or a request failed.")
            return None
        ui.line(f"Sub-agents stopped mid-task and kept ({len(items)}):")
        for i, k in enumerate(items, 1):
            ui.line(f"  {i}. {summary(k)}")
            ui.info(f"     stopped: {k.reason}")
        ui.info("  /agents resume [N|all] runs them on now; /agents drop [N|all] lets them go.")
        return None
    if verb not in ("resume", "drop"):
        ui.warn("usage: /agents, /agents resume [N|all], /agents drop [N|all]")
        return None
    if which == "all":
        chosen = items
    elif which.isdigit() and 1 <= int(which) <= len(items):
        chosen = [items[int(which) - 1]]
    else:
        ui.warn(f"No kept sub-agent {which!r}; /agents lists them." if items else "No sub-agents are kept.")
        return None
    if not chosen:
        ui.info("No sub-agents are kept.")
        return None
    if verb == "drop" and kept is not None:
        for k in chosen:
            kept.drop(k.id, "dropped")
        ui.info(f"Dropped {', '.join(k.label for k in chosen)}.")
        return None
    return _turn(agent, ui, "", kept_only=[k.id for k in chosen])


def _turn(agent, ui: UI, text: str, *, kept_only: list[str] | None = None) -> str | None:
    """One REPL turn; the turn's status, or None after Ctrl-C (or Esc, escwatch.py). kept_only: /agents resume,
    a turn that only resumes those kept sub-agents (Agent.run_turn)."""
    esc = escwatch.Turn()
    new_turn = getattr(getattr(agent, "speech", None), "new_turn", None)
    if callable(new_turn):
        new_turn()  # what this turn says is what /replay repeats
    stopped = True  # also on an exception: nothing queued is sent or run after it
    try:
        with escwatch.during_turn(esc, getattr(ui, "status", None)):
            result = agent.run_turn(text) if kept_only is None else agent.run_turn("", add=False,
                                                                                    kept_only=kept_only)
        stopped = result.status not in QUEUE_GOES_ON
    except KeyboardInterrupt:
        ui.warn(escwatch.NOTICE if esc.fired else "Cancelled.")
        return None
    finally:
        _keep_typeahead(ui, esc, stopped=stopped)
    if esc.fired and not getattr(agent, "cancel_noticed", False):  # the agent's own notice already says it
        ui.warn(escwatch.NOTICE)
    if result.status == "verification_failed":
        # the agent has already said what failed and that the reply was dropped
        if getattr(result, "outdated", False):
            ui.warn(OUTDATED_NEXT)
        else:
            ui.warn(VERIFICATION_NEXT)
    elif result.status == "backend_error" and getattr(result, "dropped", False):
        ui.warn(DROP_NEXT)  # the network, not the enclave: the agent has said the partial reply was discarded
    elif result.status == "backend_error" and getattr(result, "unreachable", False):
        ui.warn(UNREACHABLE_NEXT)  # no host answered: the next message starts the host search over
    return result.status


# ---------------------------------------------------------------- /model, /effort, /compact, /init

SESSION_ONLY = "--session-only"


def _split_session_only(rest: str) -> tuple[list[str], bool]:
    words = rest.split()
    return [w for w in words if w != SESSION_ONLY], SESSION_ONLY in words


def _save_default(ui: UI, sessions: Sessions | None, key: str, value: str | None, session_only: bool) -> None:
    """Make `value` the user default for `key` in settings.json, unless --session-only or incognito."""
    if session_only:
        ui.info(f"Not saved as your default ({SESSION_ONLY}).")
        return
    if sessions is None or sessions.incognito:
        ui.info("Not saved as your default: " + ("incognito writes nothing to disk."
                                                 if sessions is not None else "settings are not available here."))
        return
    chat = sessions.mode == CHAT
    if chat and key == "model":
        key = "chat_model"  # chat mode keeps its own default model
    try:
        path = settings.save_user({key: value})
    except settings.SettingsError as e:
        ui.warn(f"Could not save it as your default: {e}")
        return
    msg = f"Saved as your default{' chat model' if key == 'chat_model' else ''} in {settings.display_path(path)}."
    from .instructions import find_project_root

    env = settings.EFFORT_ENV if key == "effort" else settings.MODEL_ENV
    if os.environ.get(env):
        msg += f" {env} is set, though, and wins over it."
    elif not chat and settings.project_sets(find_project_root(), key):
        where = settings.project_path(find_project_root())
        msg += f" This project's {where.parent.name}/{where.name} sets {key} too and wins here."
    ui.info(msg)


def _model_list(agent, sessions: Sessions | None):
    pool = sessions.pool if sessions is not None else None
    models = pool.list_models() if pool is not None else agent.backend.list_models()
    _remember_models([m.id for m in models])
    return models


def _model_command(rest: str, agent, ui: UI, sessions: Sessions | None) -> None:
    from .usage import fmt

    words, session_only = _split_session_only(rest)
    current = getattr(agent, "model", None) or (sessions.meta.get("model") if sessions is not None else None)
    if len(words) > 1 or (words and words[0].startswith("-")):
        ui.warn(f"usage: /model [NAME] [{SESSION_ONLY}]")
        return
    try:
        models = _model_list(agent, sessions)
    except (VerificationError, BackendError) as e:
        ui.error(f"error: could not list models: {e}")
        return
    finally:
        ui.set_status(IDLE)
    if not words:
        pool = sessions.pool if sessions is not None else None
        ui.line("Models (* current):")
        for m in models:
            window = (pool.context_length(m.id) if pool is not None else None) or m.context_length
            attested = "attested" if m.attested or m.id == current else "not attested yet"
            ctx = f"context {fmt(window)}" if window else "context ?"
            ui.line(f"{'*' if m.id == current else ' '} {m.id}  {m.platform or m.provider}  {ctx}  {attested}")
        ui.info(f"/model NAME switches (after attesting its enclave); {SESSION_ONLY} keeps it out of your settings.")
        return
    name = words[0]
    ids = [m.id for m in models]
    if name not in ids:
        ui.warn(f"Model {name!r} is not allowed by this backend. Allowed: {', '.join(ids)}")
        return
    if name == current:
        ui.info(f"Already on {name}.")
        return
    pool = sessions.pool if sessions is not None else None
    if pool is None or not pool.live(name):
        ui.info(f"Attesting {name} before switching…")
    try:
        report = agent.switch_model(name)
    except VerificationError as e:
        ui.error(f"ATTESTATION FAILED: {e}; staying on {current}.", wrap=True)
        return
    except ChecksUnavailable as e:  # a service the checks need is down: no check failed, nothing was sent
        ui.error(f"error: {e.lead}; staying on {current}.", wrap=True)
        return
    except BackendError as e:
        ui.error(f"error: could not reach {name}: {e}; staying on {current}.")
        return
    except (ValueError, RuntimeError) as e:
        ui.warn(f"{e}; staying on {current}.")
        return
    except KeyboardInterrupt:
        ui.warn(f"Cancelled; staying on {current}.")
        return
    finally:
        ui.set_status(IDLE)
    if getattr(agent, "switch_attested", True):
        ui.line(f"backend: {report.backend or agent.backend.name}   model: {report.model}   "
                f"provider: {report.provider}")
        print_attestation(ui, report, limits="line")
    else:  # as /resume says it: the session attested earlier in this run is still live
        from .attest_cli import fmt_age

        where = f"{report.backend or agent.backend.name} / {report.model}"
        age = agent.backend.session_age()
        ui.check(True, f"verified {where} (attested {fmt_age(age)} ago)" if age is not None
                 else f"verified {where} (attested earlier in this run)")
    if agent.recorder is not None:
        agent.recorder.model_switch(current, name, report)
        agent.recorder.report = report
    if sessions is not None:
        sessions.meta["model"] = name
        sessions.report = report
        if sessions.pool is not None:
            _set_usage_model(agent, sessions.pool, models, name)
    ui.success(f"Switched to {name}.")
    effort = getattr(agent, "effort", None)
    if effort is not None:
        ui.info(f"effort: {describe_effort(name, effort)}")
    _save_default(ui, sessions, "model", name, session_only)


def _effort_command(rest: str, agent, ui: UI, sessions: Sessions | None) -> None:
    words, session_only = _split_session_only(rest)
    model = getattr(agent, "model", None) or (sessions.meta.get("model") if sessions is not None else "")
    if not words:
        ui.info(f"effort: {describe_effort(str(model), getattr(agent, 'effort', None))}")  # None shows as None
        return
    if len(words) > 1:
        ui.warn(f"usage: /effort [{'|'.join(EFFORTS)}|default] [{SESSION_ONLY}]")
        return
    level = words[0].lower()
    value = None if level == "default" else level
    try:
        note = agent.set_effort(value)
    except ValueError as e:
        ui.warn(f"{e} (or default)")
        return
    ui.success(f"Effort set to {level}." if value else "Effort back to the model's default.")
    if note:
        ui.info(note)
    _save_default(ui, sessions, "effort", value, session_only)


# turn endings after which what was queued during the turn is sent and run (msgqueue.py); after any other
# (Ctrl-C, Esc, a denial, a failed verification, an error) it goes into the next prompt's buffer instead
QUEUE_GOES_ON = frozenset({"done", "max_iterations"})


def _keep_typeahead(ui: UI, esc: escwatch.Turn, *, stopped: bool = False) -> None:
    """What was typed during the turn starts the next prompt (or, where readline cannot do that, a note).
    `stopped`: the turn did not end normally, so the queue (msgqueue.py) joins it there, unsent, in order."""
    watcher = escwatch.current()
    queue = getattr(watcher, "queue", None)
    queued: list[str] = []
    if stopped and queue is not None:  # what was still to run from an earlier turn's queue, then this turn's
        queued = list(queue.backlog) + queue.take_all()
        queue.backlog.clear()
    texts = queued + ([esc.typeahead] if esc.typeahead else [])
    if not texts:
        return
    text = ("\n" if lineinput.prefill_is_external() else " ").join(texts)  # readline's line has no newlines
    if not set_prefill(text):
        ui.info("(text typed during the turn was dropped: this line editor cannot put it on the prompt)")
        if queued:  # never lose what was queued: show it, to copy
            ui.warn(f"Not sent: {len(queued)} queued item{'s' if len(queued) != 1 else ''}.")
            for item in queued:
                ui.line(item, "dim")
    elif queued:
        n = len(queued)
        ui.info(f"{n} queued message{'s' if n != 1 else ''} not sent; {'they are' if n != 1 else 'it is'} on the "
                "prompt to edit or send.")


def _compact_command(rest: str, agent, ui: UI) -> None:
    from .usage import fmt

    esc = escwatch.Turn()
    new_turn = getattr(getattr(agent, "speech", None), "new_turn", None)
    if callable(new_turn):
        new_turn()  # what this turn says is what /replay repeats
    stopped = True
    try:
        with escwatch.during_turn(esc, getattr(ui, "status", None)):
            result = agent.compact(rest or None)
        stopped = result.status != "done"
    except KeyboardInterrupt:
        ui.warn((escwatch.NOTICE if esc.fired else "Cancelled") + "; the conversation is unchanged.")
        return
    finally:
        ui.set_status(IDLE)
        _keep_typeahead(ui, esc, stopped=stopped)
    note = result.note[:1].upper() + result.note[1:]
    if result.status == "done":
        if note:
            return  # compaction.compact() has already printed it, once, as it does for auto-compaction
        ui.info(f"Compacted the conversation: {fmt(result.tokens_before)} → {fmt(result.tokens_after)} "
                "tokens of context.")
    elif result.status == "verification_failed":  # compaction has already said what failed and that nothing changed
        if policy_outdated(result.error or "") or layout_unsupported(result.error or ""):
            ui.warn(OUTDATED_NEXT)
        else:
            ui.warn(VERIFICATION_NEXT)  # a dropped connection is a backend error, never a verification failure
    elif result.status == "provider_refused" and result.error is not None:
        agent.report_refusal(result.error)
        ui.info("Not compacted; the conversation is unchanged.")
    else:
        ui.warn(note or f"Not compacted ({result.status}).")


INIT_PROMPT = """Please write an AGENTS.md file for this project at {path}.

First look at the repository: use LS for the layout, Read for the README, build files and a few \
representative sources and tests, Grep to confirm patterns, and Git (status, log) for context. Then write a \
concise AGENTS.md for coding agents working here, with the Write tool. Cover:

- how to build, run, lint and test the project (exact commands, including how to run a single test);
- the layout: the main directories and what lives in each;
- the conventions you can see in the code (style, naming, error handling, how tests are written) and \
anything surprising a newcomer would trip over.

Keep it short and specific to this repository. Leave out generic advice and anything you have not checked."""

INIT_IMPROVE_PROMPT = """There is already an AGENTS.md for this project at {path}. Read it, check it against \
the repository (LS, Read, Grep, Git), and improve it: correct anything wrong or out of date, add missing \
build and test commands, layout or conventions, and keep it concise and specific to this repository. Save \
the result with the Edit or Write tool."""


def _build_scope(args: argparse.Namespace, ui: UI, mode: str):
    """The session's allowed directories (scope.py): the project directory, --add-dir and the user settings'
    sandbox.additional_dirs, with the settings' extra refused paths. EXIT_USAGE for a bad --add-dir."""
    from .instructions import find_project_root
    from .recorder import project_root
    from .scope import Scope

    try:
        sandbox = settings.sandbox_settings(None if mode == CHAT else find_project_root())
    except settings.SettingsError as e:
        ui.error(f"error: {e}")
        return EXIT_USAGE
    wanted = [project_root(), *(os.path.expanduser(d) for d in getattr(args, "add_dir", None) or ())]
    scope = Scope([project_root()], extra_refused=_usable_refused(sandbox.refused_paths, wanted, ui))
    for raw, flag in [*((d, "--add-dir") for d in getattr(args, "add_dir", None) or ()),
                      *((d, "sandbox.additional_dirs") for d in sandbox.additional_dirs)]:
        path = Path(os.path.expanduser(raw))
        problem = ""
        if not path.is_dir():
            problem = "is not a directory"
        else:
            state, _real, reason = scope.classify(path)
            if state == "refused":
                problem = f"is an always-refused sensitive path ({reason}) and cannot be added"
        if problem and flag == "--add-dir":
            ui.error(f"error: --add-dir {raw} {problem}")
            return EXIT_USAGE
        if problem:
            _notice(ui, f"warning: {flag}: {raw} {problem}; skipped")
            continue
        scope.add_root(path)
    _limit_broad_root(scope, project_root(), args, ui, mode)
    if _startup(ui) is not None:
        if mode != CHAT:
            root = project_root()
            _row(ui, "project", settings.display_path(root) + (" (git)" if os.path.lexists(Path(root) / ".git")
                                                               else ""))
            if len(scope.roots) > 1:
                _row(ui, "add-dir", *(settings.display_path(r) for r in scope.roots[1:]))
    elif len(scope.roots) > 1:
        ui.line("directories: " + ", ".join(settings.display_path(r) for r in scope.roots))
    return scope


def _usable_refused(entries, roots, ui: UI) -> tuple[str, ...]:
    """sandbox.refused_paths without the entries that would refuse the project directory or an --add-dir
    directory as a whole (a typo such as "~" would otherwise refuse everything); each one dropped is warned
    about. An entry inside a root is fine: that is what the setting is for."""
    from .scope import SETTINGS_REASON, Scope

    kept = []
    for e in entries:
        probe = Scope(extra_refused=[e])
        hit = [r for r in roots if probe.lexical_reason(os.path.realpath(r)) == SETTINGS_REASON
               or probe.lexical_reason(r) == SETTINGS_REASON]
        if hit:
            _notice(ui, f"warning: sandbox.refused_paths entry {e} covers {settings.display_path(hit[0])}, a "
                    "directory this session works in, so it is ignored", legacy=ui.error)
            continue
        kept.append(e)
    return tuple(kept)


def broad_root(path: str | os.PathLike, home: str | os.PathLike | None = None) -> bool:
    """A directory too broad to hand to every Bash command for writing: /, the home directory, or a directory
    that contains it (/home, /Users)."""
    real = os.path.realpath(path)
    if home is None:  # $HOME, and the password database's home when HOME points elsewhere
        from .paths import other_homes

        return any(broad_root(path, h) for h in [os.path.expanduser("~"), *map(str, other_homes())])
    home = os.path.realpath(home)
    return real == "/" or home == real or home.startswith(real.rstrip("/") + "/")


def _broad_root_fact(scope) -> tuple[str, bool] | None:
    """(directory, writable by sandboxed Bash) for the first of the session's directories that is ~ or / (or holds
    ~), a writable one first; None when there is none. Taken at startup: a later /add-dir does not change it."""
    broad = [r for r in scope.roots if broad_root(r)]
    if not broad:
        return None
    writable = [r for r in broad if r not in scope.bash_readonly]
    pick = (writable or broad)[0]
    return settings.display_path(pick), bool(writable)


def _limit_broad_root(scope, root, args: argparse.Namespace, ui: UI, mode: str) -> None:
    """Started in / or the home directory (or above it): Bash commands would be able to write everywhere the
    user can, start-up files and all. The file tools keep the directory (they ask before every write anyway),
    but Bash gets it read-only, unless --add-dir names it explicitly."""
    if mode == CHAT or not broad_root(root):
        return
    named = {os.path.realpath(os.path.expanduser(d)) for d in getattr(args, "add_dir", None) or ()}
    if os.path.realpath(root) in named:
        _notice(ui, f"warning: the project directory is {settings.display_path(root)} and --add-dir names it, so "
                "sandboxed Bash commands may write anywhere under it", legacy=ui.error)
        return
    scope.set_bash_readonly(root)
    _notice(ui, f"warning: the project directory is {settings.display_path(root)}, which holds your whole home "
            "directory; sandboxed Bash commands get it read-only (they can still write in their temporary "
            f"directory). Start shh-code in a project directory, or pass --add-dir {root} to let them write "
            "here", legacy=ui.error)


def _build_bash_sandbox(args: argparse.Namespace, ui: UI, mode: str):
    """The session's Bash sandbox (sandbox.BashSandbox) from --no-sandbox and the user settings. A sandbox that
    is off or cannot start is said on stderr at every start (code mode; chat mode has no Bash)."""
    from .instructions import find_project_root
    from .sandbox import BashSandbox

    try:
        conf = settings.sandbox_settings(None if mode == CHAT else find_project_root())
    except settings.SettingsError:  # _build_scope has reported it already
        conf = settings.Sandbox()
    if getattr(args, "sealed", False):
        # never off and never the network, whatever settings.json says (--no-sandbox was refused at startup)
        box = BashSandbox(sealed=True)
        if mode == CHAT:
            return box
        from .sealed import BASH_REMOVED

        overridden = [k for k, on in (("sandbox.enabled false", not conf.enabled),
                                      ("sandbox.network_default", conf.network_default)) if on]
        if overridden:
            _notice(ui, f"note: --sealed ignores {' and '.join(overridden)} in settings.json", "dim")
        ok, why = box.available()
        if not ok:
            _notice(ui, f"{BASH_REMOVED}: {why}")
        _row(ui, "sandbox", *sandbox_parts(box, ok, why))
        return box
    if getattr(args, "no_sandbox", False):
        box = BashSandbox(enabled=False, disabled_by="--no-sandbox")
    elif not conf.enabled:
        box = BashSandbox(enabled=False, disabled_by="sandbox.enabled is false in settings.json")
    else:
        box = BashSandbox(network_default=conf.network_default)
    if mode == CHAT:
        return box
    if not box.enabled:
        _notice(ui, f"warning: the OS sandbox is off ({box.disabled_by}): Bash commands run with your full "
                "permissions, reading and writing anything you can and reaching the network", legacy=ui.error)
        _row(ui, "sandbox", *sandbox_parts(box, False, ""))
    else:
        ok, why = box.available()
        if not ok:
            _notice(ui, f"warning: the OS sandbox is not available, so every Bash command will ask to run "
                    f"unsandboxed: {why}", legacy=ui.error)
        _row(ui, "sandbox", *sandbox_parts(box, ok, why))
    return box


def sandbox_parts(box, ok: bool, why: str) -> list[str]:
    """The banner's sandbox row: the OS sandbox, where sandboxed Bash may write, the network, and what a run
    outside the sandbox needs."""
    if not box.enabled:
        return [f"off ({box.disabled_by or 'sandbox off'})", "Bash runs unsandboxed"]
    if not ok:
        return ["unavailable", "Bash removed (sealed)"] if box.sealed else ["unavailable", "every Bash command asks"]
    name = why.split(" at ")[0]
    name = {"bubblewrap": "bwrap", "Seatbelt (sandbox-exec)": "Seatbelt"}.get(name, name)
    broad = getattr(box, "broad_root", None)
    writes = "project read-only" if broad is not None and not broad[1] else "writes in project only"
    if box.sealed:
        return [name, writes, "network never", "unsandboxed refused"]
    return [name, writes, "network on" if box.network_default else "network asks", "unsandboxed asks"]


def _add_dir_command(rest: str, agent, ui: UI) -> None:
    """/add-dir: list the allowed directories; /add-dir PATH adds one for the rest of the session."""
    scope = getattr(agent, "scope", None)
    if scope is None:
        ui.info("The file tools are not available here.")
        return
    if not rest:
        ui.line("The file tools may use: " + ", ".join(settings.display_path(r) for r in scope.roots))
        if scope.grants:
            ui.line("Allowed at a question, for the file tools only: " + ", ".join(
                f"{settings.display_path(d)} ({'read and write' if w else 'read'})" for d, w in scope.grants))
        if scope.bash_readonly:
            ui.line("Read-only for Bash: " + ", ".join(settings.display_path(r) for r in scope.bash_readonly))
        ui.line("Anywhere else they ask first; sensitive paths (~/.ssh, keychains, browser profiles, ...) are "
                "always refused.")
        return
    path = Path(os.path.expanduser(rest))
    if not path.is_absolute():
        path = Path(agent.cwd) / path
    if not path.is_dir():
        ui.warn(f"{path} is not a directory.")
        return
    state, real, reason = scope.classify(path)
    if state == "refused":
        ui.warn(f"{real} is an always-refused sensitive path ({reason}); it cannot be added.")
        return
    if scope.contains(real) and real not in scope.bash_readonly:
        ui.info(f"{real} is already allowed.")
        return
    from .paths import other_homes
    from .sandbox import persistence_paths

    startup = [p for h in [os.path.expanduser("~"), *map(str, other_homes())] for p in persistence_paths(h)]
    if broad_root(real) or any(scope._inside(p, str(real)) for p in startup):
        ui.warn(f"{real} holds your shell start-up files or your whole home directory; sandboxed Bash commands "
                "will be able to write there (start-up files, instruction files and .git directories stay read-only).")
    scope.set_bash_readonly(real, False)
    scope.add_root(real)
    ui.info(f"Added {real}: the file tools may read and write it, and sandboxed Bash commands may write in it, for "
            "the rest of this session (always-refused paths inside it stay refused).")


def auto_line(agent) -> str:
    """The one-line summary of auto mode for this agent (permissions.auto_summary with what applies here)."""
    from .permissions import auto_summary

    perms = agent.permissions
    box = getattr(perms, "bash_sandbox", None)
    memory = getattr(agent, "memory", None)
    web = getattr(agent, "web", None)
    return auto_summary(on=perms.auto, code=getattr(agent, "mode", CODE) != CHAT,
                        sealed=bool(getattr(box, "sealed", False)),
                        memory_writes=memory is not None and not getattr(memory, "read_only_reason", ""),
                        web=web is not None and bool(getattr(web, "enabled", False)),
                        auto_yes=bool(perms.auto_yes), allow_bash=bool(perms.allow_bash),
                        no_sandbox=not perms.auto_covers_bash(),
                        network_default=bool(getattr(box, "network_default", False)))


def _auto_command(rest: str, agent, ui: UI, *, started: bool = False) -> None:
    """/auto shows auto mode and what it covers; /auto on|off switches it for the rest of the session (and for
    every sub-agent, which asks through the same permissions)."""
    arg = rest.strip().lower()
    if arg not in ("", "on", "off"):
        ui.warn("usage: /auto [on|off]")
        return
    perms = agent.permissions
    if arg:
        perms.auto = arg == "on"
    ui.info(auto_line(agent))
    if ((arg == "on" or started) and perms.auto and getattr(agent, "mode", CODE) != CHAT
            and not perms.auto_covers_bash()):
        ui.warn("The OS sandbox is off, so auto mode does not approve Bash: every command still asks.")


def _web_command(rest: str, agent, ui: UI) -> None:
    """/web: the routing and the websearch enclave; /web search|fetch VALUE (and /web search local PROVIDER,
    /web searxng URL|auto|next|retry, /web scrub rules|model) changes it for this session; /web searxng
    keep [URL]|forget writes web.searxng_url in the user settings file."""
    web = getattr(agent, "web", None)
    if web is None:
        ui.info("Web access is not available here.")
        return
    words = rest.split()
    if not words:
        for line in web.describe():
            ui.line(line)
        return
    from .web.webtools import WEB_USAGE

    if len(words) not in (2, 3) or (words[0] == "scrub" and len(words) != 2) or (
            words[0] == "searxng" and len(words) == 3 and words[1] != "keep"):
        ui.warn(f"usage: {WEB_USAGE}")
        return
    try:
        if words[0] == "scrub":
            ui.info(web.set_scrub(words[1]))
            return
        if words[0] == "searxng":
            ui.info(web.set_searxng(words[1], words[2] if len(words) == 3 else None))
        else:
            ui.info(web.set_route(words[0], words[1], words[2] if len(words) == 3 else None))
    except ValueError as e:
        ui.warn(str(e))
        return
    _vpn_notes(ui, web)


def _init_command(agent, ui: UI, interactive: bool, input_fn) -> str | None:
    from .instructions import FILE_NAME, find_project_root

    if getattr(agent, "mode", CODE) == CHAT:
        ui.warn("/init writes a project's AGENTS.md, which needs code mode (/mode code).")
        return None
    path = find_project_root(agent.cwd) / FILE_NAME
    if os.path.lexists(path):
        if interactive:
            try:
                answer = input_fn(f"{path} already exists. Ask the model to review and improve it? [y/N] ")
            except (EOFError, KeyboardInterrupt):
                answer = ""
            if answer.strip().lower() not in ("y", "yes"):
                ui.info(f"Left {FILE_NAME} as it is.")
                return None
        else:
            ui.info(f"{path} already exists; asking the model to improve it.")
        prompt = INIT_IMPROVE_PROMPT.format(path=path)
    else:
        prompt = INIT_PROMPT.format(path=path)
    status = _turn(agent, ui, prompt)
    if os.path.lexists(path):
        ui.info(f"{FILE_NAME} is read at startup, so it takes effect from the next session (shh-code -c "
                "continues this one).")
    return status


def _mode_command(rest: str, agent, ui: UI, sessions: Sessions | None) -> None:
    """/mode [chat|code]: show the mode, or switch to the other one. The switch starts a fresh conversation in
    the new mode (its own system prompt, tools, memory scope and session bucket); the old session stays saved
    and can be resumed from its own mode. The model, effort and attested enclave stay as they are."""
    current = getattr(agent, "mode", CODE)
    words = rest.split()
    if not words:
        ui.info(f"mode: {current} (/mode {CHAT if current == CODE else CODE} switches)")
        return
    if len(words) > 1 or words[0].lower() not in MODES:
        ui.warn(f"usage: /mode [{'|'.join(MODES)}]")
        return
    mode = words[0].lower()
    if mode == current:
        ui.info(f"Already in {mode} mode.")
        return
    if sessions is None or sessions.args is None:
        ui.warn("Switching modes is not available here.")
        return
    instructions, lazy = _load_instructions(ui, mode, getattr(agent.permissions, "scope", None))
    memory, memory_off = _open_memory(sessions.args, ui, sessions.store, mode)
    if agent.recorder is not None:
        agent.recorder.close()
    agent.set_mode(mode, memory=memory, project_instructions=instructions, lazy_instructions=lazy)
    _new_usage_session(agent)
    _attach_memory(agent, memory, memory_off)
    sessions.project = bucket(mode)
    sessions.meta = session_meta(sessions.meta.get("backend"), sessions.meta.get("model"), mode)
    if agent.recorder is not None:
        from .recorder import SessionRecorder

        agent.recorder = SessionRecorder(agent.recorder.store, sessions.project, sessions.meta, ui,
                                         report=sessions.report)
    print_mode(ui, agent)
    saved = "" if agent.recorder is None or agent.recorder.incognito else \
        " The previous session stays saved in its own mode."
    ui.success(f"Switched to {mode} mode; this is a new conversation.{saved}")


def _new_usage_session(agent, earlier=None) -> None:
    """The usage tracker starts a new session (/clear, /mode: at zero) or a resumed one (`earlier`)."""
    usage = getattr(agent, "usage", None)
    if usage is not None:
        usage.new_session(earlier)


def _fresh_recorder(old, ui: UI):
    from .recorder import SessionRecorder

    return SessionRecorder(old.store, old.project, old.meta, ui, report=old.report)


def _session_command(command: str, rest: str, agent, ui: UI, interactive: bool, input_fn, sessions) -> None:
    from .recorder import format_audit

    recorder = agent.recorder
    if command == "/audit":
        audits = recorder.audits if recorder is not None else []
        if not audits:
            ui.info("No verification records in this session yet.")
        for a in audits:
            ui.line(format_audit(a))
        return
    if command == "/rename":
        if not rest:
            ui.warn("usage: /rename <title>")
        elif recorder is None:
            ui.warn("Sessions are not available here.")
        else:
            from .sessions import SessionError

            try:
                ui.info(recorder.rename(rest))
            except (SessionError, OSError) as e:  # the conversation goes on either way
                ui.error(f"Could not rename the session: {e.strerror if isinstance(e, OSError) and e.strerror else e}")
            except KeyboardInterrupt:  # held off until the record was written whole, so the rename stands
                ui.warn(f"Interrupted; {recorder.describe()}.")
        return
    if sessions is None or sessions.store is None:
        ui.warn("Incognito: saved sessions are neither listed nor resumed in this run."
                if sessions is not None else "Sessions are not available here.")
        return
    from .session_cli import describe_load_error, list_lines, pick
    from .sessions import AmbiguousSession, SessionError, SessionNotFound

    store = sessions.store
    if command == "/sessions":
        for line in list_lines(store, sessions.project):
            ui.line(line)
        if recorder is not None:
            ui.info(f"current: {recorder.describe()}")
        return
    # /resume [ID]
    if not rest and not interactive:
        ui.warn("usage: /resume ID (the picker needs a terminal); /sessions lists the ids")
        return
    try:
        current = recorder.session_id if recorder is not None else None
        sid = rest or pick(store, sessions.project, ui, input_fn, exclude=current)
        if sid is None:  # pick() has said why
            return
        loaded = store.load(sid, sessions.project)
    except (SessionNotFound, AmbiguousSession) as e:
        ui.warn(str(e))
        return
    except SessionError as e:
        ui.error(f"error: {describe_load_error(e)} The current conversation goes on.")
        return
    if recorder is not None and recorder.session_id == loaded.id:
        ui.info("That is the current session.")
        return
    if _removed(loaded.meta.get("backend")):
        ui.error(removed_backend_refusal(loaded.id, loaded.meta["backend"]) + " The current conversation goes on.")
        return
    # the saved history goes only to an attested enclave: the current model's session is reused while it is
    # live and within its maximum age (as /model does), otherwise it is attested again with a fresh nonce first.
    # /resume keeps the current model, so the history is sent only to the attested enclave of the model it will
    # run on, and pool.ready() checks that this session was attested for that very model before reusing it.
    model = getattr(agent, "model", None) or sessions.meta.get("model")
    try:
        if sessions.pool is not None:
            backend, fresh = sessions.pool.ready(model)
            report = sessions.pool.report(model)
        else:
            backend, fresh = agent.backend, True
            report = backend.attest(model)
    except ChecksUnavailable as e:  # a service the checks need is down: no check failed, nothing was sent
        ui.error(f"error: {e.lead}; staying in the current conversation.", wrap=True)
        return
    except (VerificationError, BackendError) as e:
        ui.error(f"ATTESTATION FAILED: {e}; staying in the current conversation.", wrap=True)
        return
    except KeyboardInterrupt:
        ui.warn("Cancelled; staying in the current conversation.")
        return
    finally:
        ui.set_status(IDLE)
    if report is None or not report.ok:
        ui.error("ATTESTATION FAILED: not every check passed; staying in the current conversation.",
                 wrap=True)
        return
    where = f"{report.backend or backend.name} / {report.model}"
    if fresh:
        ui.check(True, f"re-attested {where} with a fresh nonce")
    else:
        from .attest_cli import fmt_age

        age = backend.session_age()
        ui.check(True, f"verified {where} (attested {fmt_age(age)} ago)" if age is not None
                 else f"verified {where} (attested earlier in this run)")
    old_history, old_todos, old_sub_todos = list(agent.history), agent.todos.items(), dict(agent.sub_todos)
    old_todos_now = agent.todos.now
    # restore() raises its ValueError before it resets anything, and open_append fails before restore() runs, so
    # a failed resume leaves the old conversation's records in place; putting this copy back is only a guard
    old_protected = dict(agent._protected)
    writer = None
    try:
        writer = store.open_append(loaded.id, sessions.project)  # re-read under the lock; restore from that
        loaded = writer.loaded
        if loaded.warning:
            ui.warn(f"warning: {loaded.warning}")
        agent.restore(loaded.messages, loaded.todos, loaded.subagent_summaries, loaded.todos_now,
                      earlier=earlier_messages(loaded), kept=loaded.kept)
        _restore_web_taint(agent, loaded)
    except (ValueError, SessionError) as e:
        if writer is not None:
            writer.close()
        agent.history = old_history
        agent.sync_lazy_instructions()
        agent.todos.replace(old_todos, old_todos_now)
        agent.sub_todos.clear()
        agent.sub_todos.update(old_sub_todos)
        agent._protected = old_protected
        ui.error(f"error: {e}")
        return
    from .recorder import SessionRecorder

    if recorder is not None:
        recorder.close()
    agent.usage.new_session(agent.usage.earlier_from(loaded.records))  # replaces the old session's totals
    agent.recorder = SessionRecorder(store, sessions.project, sessions.meta, ui, report=report, writer=writer,
                                     loaded=loaded)
    saved = (loaded.meta.get("backend"), loaded.meta.get("model"))
    if saved != (sessions.meta.get("backend"), model):
        ui.warn(f"This session was saved with {saved[0]} / {saved[1]}; continuing on {sessions.meta.get('backend')} "
                f"/ {model} (restart with -r {loaded.id[:8]} to use the saved ones).")
    ui.info(f"Resumed session {loaded.id}: {loaded.title or '(untitled)'} ({loaded.turns} earlier "
            f"turn{'' if loaded.turns == 1 else 's'}).")
    _kept_notice(agent, ui, interactive)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

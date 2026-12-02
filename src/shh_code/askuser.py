"""AskUser: the main agent asks the user a question in the middle of a turn and gets the answer as the tool's result.

Only the main agent has the tool (sub-agents never do: a question from one of several agents running side by side
would have no clear owner). The agent loop runs it (agent.Agent._ask_user), never run_tool: it asks through
permissions.Permissions.ask_user, the same terminal path as shh's other questions, so the Esc watcher reads the
answer key by key and keys typed before the question appeared go to the type-ahead, never to the answer
(escwatch.EscWatcher.ask drains them and ignores keys within PROMPT_GRACE of the question).

The user picks a choice by its number or types an answer of their own. Esc, Ctrl-C, Ctrl-D or an empty answer
mean the user declined to answer: the tool says so and the turn goes on (Ctrl-C here does not stop the turn, as it
would at a permission question). With nobody at a terminal (-p, piped input) the tool answers at once that no
answer is available, so a run never hangs on it. --yes and auto mode never answer it, as they never answer shh's
other special questions (the web, release-line and outside-the-sandbox questions): only the user can.

The question and the choices are model text: like a tool call's update (toolcalls.split_update) they are kept to
one line each, with escape sequences dropped and control, bidi and zero-width characters turned into spaces, and
cut (QUESTION_MAX, CHOICE_MAX). AskUser is refused as a Steps step and when its reply makes other calls too
(TodoWrite aside): a question is answered before the work it decides is done, not in the middle of it.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .toolcalls import one_line
from .tools import Param, Tool, ToolError

ASK_USER_NAME = "AskUser"
QUESTION_MAX = 500
CHOICE_MAX = 80
MIN_CHOICES, MAX_CHOICES = 2, 4
ANSWER_MAX = 2000  # characters of a typed answer the terminal takes

NO_TERMINAL = "no answer is available; use your judgement and say what you assumed"
DECLINED = "the user declined to answer; use your judgement and say what you assumed"
NOT_ALONE = ("AskUser refused: it must be the only call in its reply (a TodoWrite update may go with it). Nothing "
             "was asked; ask in a reply of its own, then make the calls.")
SUB_AGENT = "AskUser is only available to the main agent; decide yourself and say in your report what you assumed"


def _not_direct(args: dict, cwd: Path) -> str:
    raise ToolError("AskUser is run by the agent loop, not as a plain tool")


ASK_USER_TOOL = Tool(
    ASK_USER_NAME,
    "Ask the user a question and wait for the answer, which comes back as the result. Use it only when the answer "
    "changes what you would do and you cannot settle it yourself from the code, the docs or a sensible default; "
    "never to ask whether to continue. Make it the only call in its reply. The user may decline or not be there; "
    "then decide yourself and say what you assumed.",
    [Param("question", "string", "the question, short and self-contained"),
     Param("choices", "array", f"{MIN_CHOICES} to {MAX_CHOICES} short answers to pick from; the user can still type "
           "their own", False, items={"type": "string"})],
    _not_direct, summary_keys=("question",))


def parse_ask(args: Any) -> tuple[str, list[str], str]:
    """(question, choices, problem): the question and choices made safe to show, or a problem saying why the call
    cannot be asked ("" when it can)."""
    raw_q = args.get("question") if isinstance(args, dict) else None
    if not isinstance(raw_q, str) or not one_line(raw_q, QUESTION_MAX):
        return "", [], "question must be a non-empty string"
    raw_c = args.get("choices")
    if raw_c is None or raw_c == []:
        choices: list[str] = []
    elif not isinstance(raw_c, list) or not all(isinstance(c, str) for c in raw_c):
        return "", [], "choices must be a list of strings"
    else:
        choices = [one_line(c, CHOICE_MAX) for c in raw_c]
        if not MIN_CHOICES <= len(choices) <= MAX_CHOICES or not all(choices):
            return "", [], f"choices must hold {MIN_CHOICES} to {MAX_CHOICES} non-empty strings"
    return one_line(raw_q, QUESTION_MAX), choices, ""


def answer_text(answer: str | None, choices: list[str]) -> str:
    """The tool's result for the user's answer (None: declined)."""
    if answer is None:
        return DECLINED
    text = answer.strip()
    if text.isdigit() and choices and 1 <= int(text) <= len(choices):
        n = int(text)
        return f"The user chose option {n}: {choices[n - 1]}"
    for n, choice in enumerate(choices, 1):  # the choice typed out in full
        if text.casefold() == choice.casefold():
            return f"The user chose option {n}: {choice}"
    return f"The user answered: {text}"


def detail_lines(question: str, choices: list[str]) -> str:
    """What is shown above the answer line: our own heading, then the question and the numbered choices, indented,
    so no line of model text starts at column 0."""
    lines = ["The model asks you:", f"  {question}"]
    lines += [f"  {n}) {c}" for n, c in enumerate(choices, 1)]
    return "\n".join(lines)


def answer_prompt(choices: list[str]) -> str:
    """The answer line: our own words only."""
    if choices:
        pick = "1" if len(choices) == 1 else f"1-{len(choices)}"
        return f"Your answer ({pick}, or type your own; Esc skips): "
    return "Your answer (Esc skips): "

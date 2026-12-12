"""The REPL's commands, each with a one-line description, in the order /help lists them.

COMMANDS is the single list of what can be typed at the prompt; completion menus and checks read it.
The longer /help text (usage and sub-commands) stays in cli.HELP_TEXT, and a test keeps the two in step.
"""
from __future__ import annotations

COMMANDS: list[tuple[str, str]] = [
    ("/help", "show the commands"),
    ("/clear", "forget the conversation so far and start a new session"),
    ("/resume", "switch to a saved session of this project"),
    ("/sessions", "list the saved sessions of this project"),
    ("/rename", "rename this session"),
    ("/audit", "this session's per-turn verification records"),
    ("/usage", "tokens in/out/cached, context use and the cost estimate"),
    ("/todos", "the main agent's and recent sub-agents' todo lists"),
    ("/plan", "the same as /todos"),
    ("/model", "list the models, or attest one and switch to it"),
    ("/effort", "show or set the reasoning effort"),
    ("/attest", "attest the model's enclave again now; /attest status shows each attestation"),
    ("/agents", "list, resume or drop sub-agents that were stopped mid-task"),
    ("/compact", "replace the conversation so far with a summary"),
    ("/init", "write or improve this project's AGENTS.md"),
    ("/mode", "show the mode, or switch between chat and code"),
    ("/memory", "list, show, add, edit or delete saved memories"),
    ("/voice", "show or switch local push-to-talk voice, or mute the spoken replies"),
    ("/replay", "speak the last reply again (voice)"),
    ("/web", "show or change where web searches and fetches go"),
    ("/auto", "show auto mode, or switch it on or off"),
    ("/add-dir", "list or add the directories the file tools may use"),
    ("/exit", "leave"),
    ("/quit", "leave"),
]


def names() -> list[str]:
    return [name for name, _ in COMMANDS]

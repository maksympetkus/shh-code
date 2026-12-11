import io

from shh_code.permissions import Permissions


def scripted(*answers):
    it = iter(answers)
    asked = []

    def fn(prompt):
        asked.append(prompt)
        a = next(it)
        if isinstance(a, BaseException):
            raise a
        return a
    fn.asked = asked
    return fn


def test_read_only_tools_never_ask():
    fn = scripted()
    p = Permissions(interactive=True, input_fn=fn)
    for t in ("Read", "Glob", "Grep"):
        assert p.check(t, f"{t}(x)").allowed
    assert fn.asked == []


def test_yes_and_no():
    p = Permissions(interactive=True, input_fn=scripted("y", "n", ""))
    assert p.check("Bash", "Bash(ls)").allowed
    d = p.check("Bash", "Bash(rm x)")
    assert not d.allowed and "denied" in d.reason
    assert not p.check("Write", "Write(a)").allowed  # empty answer means no


def test_always_is_per_tool_for_the_session():
    fn = scripted("a", "n")
    p = Permissions(interactive=True, input_fn=fn)
    assert p.check("Edit", "Edit(a)").allowed
    assert p.check("Edit", "Edit(b)").allowed
    assert len(fn.asked) == 1
    assert not p.check("Bash", "Bash(ls)").allowed  # other tools still ask
    assert len(fn.asked) == 2


def test_reprompts_on_garbage_and_denies_on_eof():
    fn = scripted("maybe", "yes")
    p = Permissions(interactive=True, input_fn=fn)
    assert p.check("Bash", "Bash(ls)").allowed and len(fn.asked) == 2
    p = Permissions(interactive=True, input_fn=scripted(EOFError()))
    assert not p.check("Bash", "Bash(ls)").allowed


def test_non_interactive_denies_unless_yes():
    fn = scripted()
    p = Permissions(interactive=False, input_fn=fn)
    d = p.check("Bash", "Bash(ls)")
    assert not d.allowed and "--yes" in d.reason
    assert p.check("Read", "Read(x)").allowed
    assert Permissions(interactive=False, auto_yes=True, input_fn=fn).check("Write", "Write(x)").allowed
    assert fn.asked == []


def test_yes_never_approves_bash():
    fn = scripted()
    p = Permissions(interactive=False, auto_yes=True, input_fn=fn)
    for t in ("Write", "Edit", "MultiEdit", "MemoryWrite"):
        assert p.check(t, f"{t}(x)").allowed
    d = p.check("Bash", "Bash(ls)")
    assert not d.allowed and "--allow-bash was not given" in d.reason and "--yes does not cover Bash" in d.reason
    assert fn.asked == []
    # at a terminal --yes leaves Bash to the question
    fn = scripted("n")
    assert not Permissions(interactive=True, auto_yes=True, input_fn=fn).check("Bash", "Bash(ls)").allowed
    assert len(fn.asked) == 1


def test_allow_bash_covers_bash_only():
    fn = scripted()
    p = Permissions(interactive=False, allow_bash=True, input_fn=fn)
    d = p.check("Bash", "Bash(ls)")
    assert d.allowed and d.reason == "allowed by --allow-bash"
    assert not p.check("Write", "Write(x)").allowed
    assert not p.ask("WebFetch via local", "", "Fetch this page?").allowed
    assert not p.check("Bash", "Bash(ls)", once=True, why="x").allowed  # once=True is never pre-approved
    both = Permissions(interactive=False, auto_yes=True, allow_bash=True, input_fn=fn)
    assert both.check("Bash", "Bash(ls)").allowed and both.check("Edit", "Edit(x)").allowed
    assert fn.asked == []


def test_prompt_escapes_control_characters_but_keeps_newlines():
    fn = scripted("n")
    p = Permissions(interactive=True, input_fn=fn, out=io.StringIO())
    p.check("Bash", "Bash(ls\x1b[1A\r)", "  $ ls\n  \x1b[31mred\x9b")
    q, shown = fn.asked[0], p.out.getvalue()  # the detail is written before the one-line question
    for text in (q, shown):
        assert "\x1b" not in text and "\r" not in text and "\x9b" not in text
    assert q == "Allow Bash? [y]es / [n]o, another way / [s]top / [a]lways for Bash: "
    assert shown == "  $ ls\n  \\x1b[31mred\\x9b\n"  # Bash: the command is the call's line


def test_ask_is_never_answered_by_yes():
    # web questions: --yes is not an answer, without a terminal they are denied, "always" from the terminal counts
    fn = scripted()
    p = Permissions(interactive=False, auto_yes=True, input_fn=fn)
    d = p.ask("WebFetch via local", "  url: https://a.example/", "Fetch this page?")
    assert not d.allowed and "no terminal" in d.reason and "--yes does not approve web requests" in d.reason
    p.always.add("WebFetch via local")
    assert p.ask("WebFetch via local", "", "Fetch this page?").allowed
    assert not p.ask("WebFetch via local", "", "Fetch this page?", always_ok=False).allowed
    fn = scripted("a", "n")
    p = Permissions(interactive=True, auto_yes=True, input_fn=fn)
    assert p.ask("WebSearch via tinfoil", "", "Send this search?").allowed
    assert p.ask("WebSearch via tinfoil", "", "Send this search?").allowed  # always, not --yes
    assert not p.ask("WebSearch via local", "", "Send this search?").allowed
    assert len(fn.asked) == 2

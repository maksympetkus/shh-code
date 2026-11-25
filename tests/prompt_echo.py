"""Tests that read a permission question as the user sees it: Permissions writes what the question is about
(the detail) to its `out` just before asking, and echoed() hands that text to the test's input_fn in front of the
question, so the test sees "detail\\nAllow ...? [y]es ...: " in one piece."""
import io


class Wide(io.StringIO):
    size = (1000, 50)  # preview.terminal_width: a terminal wide enough that no detail line is wrapped


def echoed(perms):
    out, ask = Wide(), perms.input_fn

    def fn(question):
        shown = out.getvalue()
        out.seek(0)
        out.truncate()
        return ask(shown + question)

    perms.out, perms.input_fn = out, fn
    return perms

import pytest

from shh_code.toolcalls import StreamFilter, load_json_lenient, parse_tool_calls

K = ["Read", "Write", "Edit", "Bash", "Glob", "Grep"]


def one(reply):
    r = parse_tool_calls(reply, K)
    assert not r.errors, r.errors
    assert len(r.calls) == 1
    return r.calls[0]


def test_basic_call_and_surrounding_text():
    r = parse_tool_calls('Let me look.\n<tool_call>{"name": "Read", "arguments": {"path": "a.py"}}</tool_call>\n', K)
    assert [(c.name, c.arguments) for c in r.calls] == [("Read", {"path": "a.py"})]
    assert r.text == "Let me look."


def test_whitespace_and_tag_case():
    c = one('<TOOL_CALL >\n  {"name":"Bash","arguments":{"command":"ls"}}  \n</ tool_call>')
    assert c.arguments == {"command": "ls"}


def test_code_fence_inside_tags():
    c = one('<tool_call>\n```json\n{"name": "Glob", "arguments": {"pattern": "*.py"}}\n```\n</tool_call>')
    assert c.name == "Glob"


def test_multiple_calls_and_trailing_text():
    r = parse_tool_calls('<tool_call>{"name":"Read","arguments":{"path":"a"}}</tool_call>'
                         '<tool_call>{"name":"Read","arguments":{"path":"b"}}</tool_call> then I will edit.', K)
    assert [c.arguments["path"] for c in r.calls] == ["a", "b"]
    assert r.text == "then I will edit."


def test_unclosed_final_call():
    c = one('Running it.\n<tool_call>{"name": "Bash", "arguments": {"command": "pytest"}}')
    assert c.arguments["command"] == "pytest"


def test_repairs_trailing_comma_raw_newline_missing_brace():
    c = one('<tool_call>{"name": "Write", "arguments": {"path": "x", "content": "a\nb",},}</tool_call>')
    assert c.arguments["content"] == "a\nb"
    c = one('<tool_call>{"name": "Read", "arguments": {"path": "x"}</tool_call>')
    assert c.arguments == {"path": "x"}


def test_trailing_comma_inside_string_is_kept():
    c = one('<tool_call>{"name": "Bash", "arguments": {"command": "echo a,}"}}</tool_call>')
    assert c.arguments["command"] == "echo a,}"


def test_aliases_and_case_insensitive_names():
    assert one('<tool_call>{"name": "read", "parameters": {"path": "x"}}</tool_call>').name == "Read"
    c = one('<tool_call>{"function": {"name": "Grep", "arguments": "{\\"pattern\\": \\"x\\"}"}}</tool_call>')
    assert c.name == "Grep" and c.arguments == {"pattern": "x"}


def test_malformed_calls_are_errors_not_guesses():
    for bad in ['<tool_call>{name: Bash}</tool_call>',
                '<tool_call></tool_call>',
                '<tool_call>{"name": "Rm", "arguments": {}}</tool_call>',
                '<tool_call>{"name": "Bash", "arguments": ["ls"]}</tool_call>',
                '<tool_call>{"name": "Bash", "command": "ls"}</tool_call>',
                '<tool_call>{"name": "Write", "arguments": {"path": "x", "content": "unterminated</tool_call>',
                '<tool_call>{"name": "Bash", "arguments": {"command": "ls"}} and more junk</tool_call>']:
        r = parse_tool_calls(bad, K)
        assert r.malformed and not r.calls, bad


def test_one_bad_call_among_good_is_reported():
    r = parse_tool_calls('<tool_call>{"name":"Read","arguments":{"path":"a"}}</tool_call>'
                         '<tool_call>{oops}</tool_call>', K)
    assert len(r.calls) == 1 and r.errors and "#2" in r.errors[0]


def test_untagged_call_is_a_soft_warning():
    r = parse_tool_calls('```json\n{"name": "Read", "arguments": {"path": "x"}}\n```', K)
    assert not r.calls and not r.errors and r.untagged
    assert not parse_tool_calls("Just a normal answer with {braces}.", K).untagged


def test_no_calls():
    r = parse_tool_calls("All done.", K)
    assert r.calls == [] and r.errors == [] and r.text == "All done."


def test_load_json_lenient_rejects_ambiguous():
    assert load_json_lenient('{"a": 1}')[0] == {"a": 1}
    assert load_json_lenient("{'a': 1}")[1]


@pytest.mark.parametrize("size", [1, 2, 3, 7, 1000])
def test_stream_filter_hides_markup_across_chunks(size):
    text = ('Sure, <b>bold</b> a<b.\n<tool_call>{"name":"Read","arguments":{"path":"<x>"}}</tool_call>'
            'after <tool_call>{"name":"Bash","arguments":{}}</tool_call>end')
    f = StreamFilter()
    shown = "".join(f.feed(text[i:i + size]) for i in range(0, len(text), size)) + f.flush()
    assert shown == "Sure, <b>bold</b> a<b.\nafter end"
    assert f.calls_seen == 2


def test_stream_filter_unclosed_call_is_hidden():
    f = StreamFilter()
    shown = f.feed('hi <tool_call>{"name": "Bash"') + f.flush()
    assert shown == "hi "


def test_glm_native_arg_pairs_are_accepted():
    from shh_code.toolcalls import parse_tool_calls
    r = parse_tool_calls(
        "ok <tool_call>Bash<arg_key>command</arg_key><arg_value>ls -la</arg_value></tool_call>"
        "<tool_call>read<arg_key>path</arg_key><arg_value>a.txt</arg_value>"
        "<arg_key>offset</arg_key><arg_value>3</arg_value></tool_call>",
        ["Read", "Bash", "Glob"])
    assert not r.errors
    assert [(c.name, c.arguments) for c in r.calls] == [
        ("Bash", {"command": "ls -la"}), ("Read", {"path": "a.txt", "offset": 3})]


def test_glm_native_arg_pairs_reject_garbage():
    from shh_code.toolcalls import parse_tool_calls
    for body in ("Bash<arg_key>command</arg_key>", "Bash<arg_key>a</arg_key><arg_value>1</arg_value>junk",
                 "Nope<arg_key>a</arg_key><arg_value>1</arg_value>"):
        r = parse_tool_calls(f"<tool_call>{body}</tool_call>", ["Read", "Bash"])
        assert r.errors and not r.calls

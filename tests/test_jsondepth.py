"""The explicit JSON nesting limit (jsondepth): the same answer on every interpreter, whether or not its json
module would have recursed too deeply on its own."""
import json

import pytest

from shh_code import jsondepth
from shh_code.jsondepth import MAX_DEPTH, TooDeep


def nest(n: int) -> str:
    return "[" * n + "]" * n


def test_up_to_the_limit_parses_and_one_more_is_refused():
    assert jsondepth.loads(nest(MAX_DEPTH)) == json.loads(nest(MAX_DEPTH))
    with pytest.raises(TooDeep):
        jsondepth.loads(nest(MAX_DEPTH + 1))


def test_2000_deep_is_refused_before_json_sees_it(monkeypatch):
    monkeypatch.setattr(jsondepth.json, "loads", lambda *a, **k: pytest.fail("json.loads was reached"))
    with pytest.raises(TooDeep):
        jsondepth.loads(nest(2000).encode())
    with pytest.raises(ValueError):  # what the callers catch as "not JSON"
        jsondepth.loads('{"a": ' + "{" * 2000 + "}" * 2000 + "}")


def test_brackets_inside_strings_do_not_count():
    text = json.dumps({"s": "[" * 5000, "t": 'a\\"[[[' + "{" * 300, "u": ["\\\\", "]]]"]})
    assert jsondepth.loads(text) == json.loads(text)


def test_bytes_in_utf16_are_read_like_json_reads_them():
    doc = {"k": ["é", {"n": 1}]}
    assert jsondepth.loads(json.dumps(doc).encode("utf-16")) == doc
    with pytest.raises(TooDeep):
        jsondepth.loads(nest(MAX_DEPTH + 1).encode("utf-16-le"))


def test_malformed_text_is_still_json_loads_error():
    with pytest.raises(json.JSONDecodeError):
        jsondepth.loads('{"a": [1, 2}')

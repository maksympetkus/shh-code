"""scripts/avoidable_requests.py: the strict/loose classifier on small synthetic transcripts."""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("avoidable_requests", ROOT / "scripts" / "avoidable_requests.py")
ar = importlib.util.module_from_spec(spec)
sys.modules["avoidable_requests"] = ar  # dataclasses look the module up while the class is built
spec.loader.exec_module(ar)


class H:
    """Builds an OpenAI-format history: H(user).reply(calls, results).final(text)."""

    def __init__(self, user: str, system: str = "You are a coding agent."):
        self.msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        self.n = 0

    def reply(self, calls, results, prose=""):
        tcs = []
        for name, args in calls:
            self.n += 1
            tcs.append({"id": f"c{self.n}", "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args)}})
        self.msgs.append({"role": "assistant", "content": prose, "tool_calls": tcs})
        for tc, res in zip(tcs, results, strict=True):
            self.msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": res})
        return self

    def final(self, text):
        self.msgs.append({"role": "assistant", "content": text})
        return self

    def verdicts(self):
        return ar.classify(ar.parse_history(self.msgs))


OK_EDIT = "Edited /work/repo/calc.py: replaced 1 occurrence(s)."
TEST_CMD = "python3 -m unittest discover -s tests"


def test_edit_then_known_test_command_is_strict():
    h = (H(f"Fix add() in calc.py and run `{TEST_CMD}`.")
         .reply([("Read", {"path": "calc.py"})], ["     1\tdef add(a, b):\n     2\t    return a - b"])
         .reply([("Edit", {"path": "calc.py", "old_string": "return a - b", "new_string": "return a + b"})], [OK_EDIT])
         .reply([("Bash", {"command": TEST_CMD})], ["exit code: 0 · sandboxed\nOK"])
         .final("Fixed."))
    v = h.verdicts()
    assert [x.index for x in v] == [1, 2, 3]
    edit, test, final = v
    assert not edit.strict and not edit.loose  # its old text came from the file read just before
    assert edit.new_from_results == ["return"]  # "return" first appears in the file that was read
    assert test.strict and test.loose and test.verbatim  # needs only that the edit worked
    assert not final.strict and not final.loose  # a final answer never counts


def test_path_found_by_search_is_not_avoidable():
    h = (H("Where is the parser?")
         .reply([("Grep", {"pattern": "def parse"})], ["src/pkg/parser_impl.py:3:def parse(text):"])
         .reply([("Read", {"path": "src/pkg/parser_impl.py"})], ["     1\timport re"]))
    (read,) = h.verdicts()
    assert not read.strict and not read.loose
    assert "src/pkg/parser_impl.py" in read.new_from_results


def test_failed_previous_call_is_loose_only():
    h = (H("Run the tests.")
         .reply([("Bash", {"command": "python -m unittest"})], ["exit code: 127 · sandboxed\npython: command not found"])
         .reply([("Bash", {"command": "python3 -m unittest"})], ["exit code: 0\nOK"]))
    (retry,) = h.verdicts()
    assert retry.prev_failed and retry.loose and not retry.strict


def test_copied_line_is_caught_by_word_pairs_even_when_each_word_was_known():
    # every word of the old text is in the prompt, but "Hello name" only appears in the file that was read
    h = (H('greet("Ann") should return "Hello Ann!"; the name comes first.')
         .reply([("Read", {"path": "greet.py"})], ['     1\tdef greet(name):\n     2\t    return "Hello " + name'])
         .reply([("Edit", {"path": "greet.py", "old_string": 'return "Hello " + name',
                           "new_string": 'return "Hello " + name + "!"'})], [OK_EDIT]))
    (edit,) = h.verdicts()
    assert "Hello name" in edit.new_from_results and not edit.strict


def test_model_written_text_is_allowed_but_not_verbatim():
    h = (H("Add a CHANGES file, then commit it.")
         .reply([("Write", {"path": "CHANGES", "content": "first release"})], ["Created /work/repo/CHANGES (1 lines)."])
         .reply([("Bash", {"command": "git add CHANGES && git commit -m 'Add changes file'"})], ["exit code: 0"]))
    (commit,) = h.verdicts()
    assert commit.strict and not commit.verbatim
    assert "Add changes" in commit.unseen  # the commit message is the model's own text


def test_interrupted_reply_is_not_a_request_and_errors_fail():
    h = (H("Do it.")
         .reply([("Bash", {"command": "make"})], ["[error] interrupted by the user"])
         .final("[interrupted by user]"))
    reqs = ar.parse_history(h.msgs)
    assert len(reqs) == 1 and ar.classify(reqs) == []
    assert ar.is_failure("[error] denied") and ar.is_failure("exit code: 2 · sandboxed")
    assert not ar.is_failure("exit code: 0 · sandboxed") and not ar.is_failure(OK_EDIT)


def test_tokens_match_relative_paths_inside_absolute_ones():
    t = ar.tokens("Edited /home/u/repo/tests/test_a.py: ok")
    assert {"tests/test_a.py", "test_a.py", "test_a", "Edited"} <= t
    assert "x" not in ar.tokens("x = 1") and "1" in ar.tokens("x = 1")
    assert "return round" in ar.tokens("    return round(c)")


def test_repeats_and_bash_reruns_are_counted():
    h = (H(f"Run `{TEST_CMD}` twice.")
         .reply([("Bash", {"command": TEST_CMD})], ["exit code: 0"])
         .reply([("Bash", {"command": TEST_CMD})], ["exit code: 0"]))
    (again,) = h.verdicts()
    assert again.repeat_any and again.repeat_all and again.bash_rerun and again.strict


def test_request_inputs_fit_the_recorded_total():
    h = (H("Run it.").reply([("Bash", {"command": "ls"})], ["exit code: 0\n" + "a" * 400])
         .reply([("Bash", {"command": "ls -a"})], ["exit code: 0"]))
    reqs = ar.parse_history(h.msgs)
    est = ar.request_inputs(reqs, 2000)
    assert round(sum(est)) == 2000 and est[1] > est[0]


def test_main_reads_a_run_directory(tmp_path, capsys):
    run = tmp_path / "T9-new-r1-000000"
    run.mkdir()
    h = (H(f"Fix calc.py, then run `{TEST_CMD}`.")
         .reply([("Edit", {"path": "calc.py", "old_string": "a", "new_string": "b"})], [OK_EDIT])
         .reply([("Bash", {"command": TEST_CMD})], ["exit code: 0"])
         .final("Done."))
    (run / "transcript.json").write_text(json.dumps([{"label": "main", "depth": 0, "model": "glm-5-3",
                                                      "history": h.msgs}]))
    (run / "child.json").write_text(json.dumps({"usage": {"input_tokens": 9000, "cached_tokens": 6000,
                                                          "requests": 3}}))
    assert ar.main([str(tmp_path), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    (row,) = out["per_run"]
    assert (row["requests"], row["recorded_requests"], row["strict"], row["loose"]) == (3, 3, 1, 1)
    assert row["saved_tokens_strict"] > 0 and row["saved_usd_strict"] > 0
    assert out["steps_overhead_tokens_per_request"] > 100
    assert out["by_model"]["glm-5-3"]["strict_mean"] == 1

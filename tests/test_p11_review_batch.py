"""Review fixes for concurrent no-prompt calls: only a contiguous run of them starts early, never past a
gated, Agent or TodoWrite call; an interrupted call that had started says so."""
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from shh_code.safetools import make_todo_tool
from test_p11_batch_agent import batch_agent, results
from test_p11_compact_fakes import make


@pytest.mark.parametrize("native", [True, False])
def test_read_after_a_write_in_the_same_batch_sees_the_new_content(tmp_path, native):
    (tmp_path / "f").write_text("OLD TEXT\n")
    batch = [("Read", {"path": "f"}), ("Read", {"path": "f"}), ("Write", {"path": "f", "content": "NEW TEXT\n"}),
             ("Read", {"path": "f"}), ("Read", {"path": "f"})]
    agent, b, out = batch_agent(tmp_path, lambda tag: tag, batch, native=native)
    assert agent.run_turn("go").ok
    r = results(agent, native)
    assert "OLD TEXT" in r[0] and "OLD TEXT" in r[1]
    assert "NEW TEXT" in r[3] and "NEW TEXT" in r[4] and "OLD TEXT" not in r[3] + r[4]


@pytest.mark.parametrize("native", [True, False])
def test_each_run_of_safe_calls_starts_after_the_gated_call_before_it(tmp_path, native):
    events = []
    lock = threading.Lock()
    pair = threading.Barrier(2, timeout=5)  # both calls of a run are running at the same time

    def behaviour(tag):
        pair.wait()
        with lock:
            events.append(tag)
        return f"probe {tag}"

    def answer(q):
        with lock:
            events.append("asked")
        return "y"

    batch = [("Probe", {"tag": "a"}), ("Probe", {"tag": "b"}), ("Write", {"path": "w", "content": "1"}),
             ("Probe", {"tag": "c"}), ("Probe", {"tag": "d"})]
    agent, b, out = batch_agent(tmp_path, behaviour, batch, native=native, answers=answer)
    assert agent.run_turn("go").ok
    assert sorted(events[:2]) == ["a", "b"] and events[2] == "asked" and sorted(events[3:]) == ["c", "d"]
    assert results(agent, native)[3:] == ["probe c", "probe d"]


@pytest.mark.parametrize("native", [True, False])
def test_safe_calls_after_todowrite_wait_for_it(tmp_path, native):
    seen = []
    agent = None

    def behaviour(tag):
        seen.append(agent.todos.current())
        return tag

    batch = [("TodoWrite", {"todos": [{"content": "step one", "status": "in_progress"}]}),
             ("Probe", {"tag": "a"}), ("Probe", {"tag": "b"})]
    agent, b, out = batch_agent(tmp_path, behaviour, batch, native=native)
    agent.tools = {**agent.tools, "TodoWrite": make_todo_tool(agent.todos)}
    assert agent.run_turn("go").ok
    assert seen == ["step one", "step one"]


def test_interrupted_result_tells_started_calls_from_unstarted_ones(tmp_path):
    agent, b, _ = make(tmp_path, lambda *a: "x")
    release = threading.Event()
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        started = pool.submit(release.wait, 5)
        waiting = pool.submit(lambda: (True, "never"))
        agent._prefetched = {"s": started, "w": waiting}
        assert agent._interrupted_result("w") == ("error", "not run: the user interrupted")
        status, text = agent._interrupted_result("s")
        assert status == "error" and "had started" in text and "discarded" in text
    finally:
        release.set()
        pool.shutdown()

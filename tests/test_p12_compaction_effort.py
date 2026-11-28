"""The wait after an auto-compaction that could not get under the threshold is re-based on the server's
prompt count, and an inherited effort a model cannot take gets the fallback note."""
from test_p11_compact_agent import answers, overfill, three_turns
from test_p11_compact_fakes import Fake, is_summary_request, make as fake_make, tc as ftc

# ------------------------------------------------------------------ 5. compaction wait re-based on the server's count

def test_compaction_wait_uses_the_server_prompt_count(tmp_path):
    state = {"after": None}
    base = answers(summary="S" * 6000)

    def respond(messages, kw, backend):
        reply = base(messages, kw, backend)
        if not is_summary_request(messages) and state["after"] is not None:
            # the server counts more than the estimate: past the old wait, though well within the window
            backend.last_usage = {"prompt_tokens": state["after"], "completion_tokens": 10}
        return reply

    agent, b, out, infos = three_turns(tmp_path, respond)
    overfill(agent)
    wait = []
    real_compact = agent.compact

    def compact(*a, **kw):
        r = real_compact(*a, **kw)
        state["after"] = agent.context_tokens() + 1200  # more than 10 % of the 10K window above the estimate
        return r

    agent.compact = compact
    assert agent.run_turn("four").ok
    wait.append(agent._compact_retry_at)
    assert len([m for m, _ in b.requests if is_summary_request(m)]) == 1
    assert agent._compact_retry_at == state["after"] + 1000  # COMPACT_RETRY_GROWTH: 10 % of the window
    assert agent.run_turn("five").ok
    assert len([m for m, _ in b.requests if is_summary_request(m)]) == 1


# ------------------------------------------------------------------ 7. effort note for an inherited effort

def test_inherited_off_on_glm_gets_the_fallback_note(tmp_path):
    def respond(messages, kw, backend):
        if "# Your role:" in messages[0]["content"]:
            return ("report", [])
        if messages[-1]["role"] == "tool":
            return ("done", [])
        return ("", [ftc("Agent", "a1", description="d", prompt="job")])

    main = Fake(respond, native=True, models=("glm-5-3",))
    main.attest("glm-5-3")
    agent, b, out = fake_make(tmp_path, respond, backend=main, effort="off")
    assert agent.run_turn("go").ok
    assert "note: glm-5-3 can't turn reasoning off; using low" in out.getvalue()
    result = [m["content"] for m in agent.history if m["role"] == "tool"][0]
    assert result.startswith("[note: glm-5-3 can't turn reasoning off; using low]")


def test_inherited_effort_on_a_model_without_a_table_gets_no_note(tmp_path):
    def respond(messages, kw, backend):
        if "# Your role:" in messages[0]["content"]:
            return ("report", [])
        if messages[-1]["role"] == "tool":
            return ("done", [])
        return ("", [ftc("Agent", "a1", description="d", prompt="job")])

    agent, b, out = fake_make(tmp_path, respond, native=True, effort="high")
    assert agent.run_turn("go").ok
    assert "note:" not in out.getvalue()

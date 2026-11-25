"""Only a SamplingError from the backend becomes a backend error; any other ValueError is a bug and is not
swallowed. Also: the --incognito flag line in docs/configuration.md matches the Incognito section."""
from pathlib import Path

import pytest

from shh_code.backends.sampling import SamplingError, check_sampling
from test_p11_compact_fakes import make


def test_check_sampling_raises_sampling_error():
    with pytest.raises(SamplingError):
        check_sampling(max_tokens=10, max_tokens_limit=5)
    assert issubclass(SamplingError, ValueError)


def test_sampling_error_is_a_backend_error(tmp_path):
    def respond(messages, kw, backend):
        raise SamplingError("top_p must be greater than 0")

    agent, b, out = make(tmp_path, respond)
    assert agent.run_turn("hi").status == "backend_error"


def test_other_value_errors_are_not_swallowed(tmp_path):
    def respond(messages, kw, backend):
        raise ValueError("a bug")

    agent, b, out = make(tmp_path, respond)
    with pytest.raises(ValueError, match="a bug"):
        agent.run_turn("hi")


def test_readme_incognito_flag_line():
    docs = Path(__file__).parent.parent / "docs"
    flags, sections = (docs / "configuration.md").read_text(), (docs / "sessions-and-memory.md").read_text()
    assert "write nothing to disk at all" not in flags + sections
    line = next(ln for ln in flags.splitlines() if ln.startswith("- `--incognito`"))
    assert "temporary" in line and "SIGKILL" in sections

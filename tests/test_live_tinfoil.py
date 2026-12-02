"""Live smoke test against a Tinfoil glm-5-3 enclave. Run with: pytest -m live tests/test_live_tinfoil.py

Fetches one attestation (plus AMD/Intel, Sigstore, GitHub and NVIDIA lookups) and sends one short chat.
"""
import pytest

from shh_code.backends.tinfoil import TinfoilBackend
from shh_code.keyfile import TINFOIL_KEY_NAME, ApiKeyError, load_api_key

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def api_key():
    try:
        return load_api_key(TINFOIL_KEY_NAME)
    except ApiKeyError:
        pytest.skip("no Tinfoil API key available")


def test_live_tinfoil_attest_and_chat(api_key):
    backend = TinfoilBackend(api_key)
    try:
        report = backend.attest("glm-5-3")
        assert report.ok and len(report.checks) in (11, 14)  # release layout, config-registry layout
        for c in report.checks:
            print(f"  [{'ok' if c.ok else 'FAIL'}] {c.name}: {c.detail}")
        for line in report.summary:
            print(f"  {line}")
        events = list(backend.chat_stream(
            [{"role": "system", "content": "Answer in at most five words."},
             {"role": "user", "content": "What is the capital of France?"}],
            max_tokens=400,
        ))
        content = "".join(e.text for e in events if e.kind == "content")
        print(f"reply: {content!r}")
        v = backend.last_verification()
        assert v is not None and v.signature_ok and v.byte_binding_ok
        line = backend.describe_verification(v)
        print(line)
        assert "strict: response AEAD-bound to attested key ✓" in line
        assert "paris" in content.lower()
    finally:
        backend.close()


def test_live_sigstore_on_fixture_bundles():
    """Real Sigstore verification (public-good trust root via TUF) of the captured bundles."""
    import json
    from pathlib import Path

    from shh_code.attestation import provenance, tinfoil as tfa

    fix = Path(__file__).parent / "fixtures" / "tinfoil"
    for name, spec in (("v3_snp_glm", "tinfoilsh/confidential-glm5-3-nvfp4"),
                       ("v3_tdx_deepseek", "tinfoilsh/confidential-deepseek-v4-1-flash")):
        doc = json.loads((fix / f"{name}.json").read_text())
        for cid, workflow, ptype in (("code", "tinfoil-release-publish.yml", tfa.CODE_PREDICATE),
                                     ("platform", "build.yml", tfa.PLATFORM_PREDICATE)):
            data = next(c for c in doc["collateral"] if c["id"] == cid)["data"]
            st = provenance.verify_bundle(data["sigstore_bundle"], repo=data["repo"], tag=data["tag"],
                                          digest=data["digest"], workflow=workflow, predicate_type=ptype)
            assert st.subject_digest == data["digest"].lower()
            if cid == "code":
                assert data["repo"] == spec
                for repo, tag in (("tinfoilsh/confidential-gpt-oss-120b", data["tag"]), (spec, "v0.0.1")):
                    with pytest.raises(provenance.ProvenanceError, match="Sigstore verification failed"):
                        provenance.sigstore_verify_dsse(data["sigstore_bundle"], repo, tag)

"""A fake attestation report shaped like the Tinfoil backend's, for the startup banner tests (test_banner.py and
the PTY test through cli_child.py). Nothing here is fetched or verified."""
from shh_code.backends.base import AttestationReport, Check
from shh_code.backends.tinfoil import GRACE_LIMIT, LIMITS, LIMITS_LINE

REPO = "tinfoilsh/confidential-glm-5-3"
GRACE = f"{REPO}: v0.0.6 is an older release, still listed; the latest is v0.0.7"
WITHDRAWN = f"{REPO}: v0.0.7 was withdrawn by the provider; continued at the user's answer"
NAMES = ["document format and nonce", "REPORT_DATA binding", "attested keys", "code provenance (Sigstore)",
         "enclave config policy", "latest release", "platform endorsements (Sigstore)", "CPU attestation",
         "measurements", "NVIDIA GPU attestation (NRAS)", "GPUs in an accepted confidential mode", "release floor",
         "TLS pinned to the attested key", "API key accepted by the enclave"]


def tinfoil_report(model: str = "glm-5-3", kind: str = "tinfoil") -> AttestationReport:
    grace = kind == "grace"
    checks = [Check(n, True, f"detail of {n.lower()}") for n in NAMES]
    if grace:
        checks[5] = Check("latest release", True, GRACE.split(": ", 1)[1], warn=True)
    if kind == "fail":
        checks[8] = Check("measurements", False, "SEV-SNP launch measurement differs from the signed release")
    tag = "v0.0.6" if grace else "v0.0.7"
    audit = {"enclave_host": "glm.example.tinfoil.sh", "release": f"{REPO}@{tag}", "platform": "SEV-SNP",
             "cpu": "AMD Turin", "gpus": 4, "gpu_model": "GB110", "attested_at": 1.0}
    if grace:
        audit["release_grace"] = GRACE
    if kind == "withdrawn":
        audit["release_grace"] = WITHDRAWN
        audit["withdrawn"] = "v0.0.7 (withdrawn by the provider)"
        checks.append(Check("withdrawn release", True, WITHDRAWN, warn=True))
    summary = ["enclave: glm.example.tinfoil.sh (direct; the Tinfoil router is not used for inference)",
               f"code: {REPO}@{tag} (latest release per api.github.com, Sigstore-verified)",
               "platform: SEV-SNP, 4 NVIDIA GPU(s) attested via NRAS",
               "strict: response AEAD-bound to attested key ✓"]
    return AttestationReport("tinfoil", model, "Tinfoil", "", checks, list(LIMITS) + ([GRACE_LIMIT] if grace else []),
                             summary, audit, LIMITS_LINE)

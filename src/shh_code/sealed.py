"""--sealed: incognito with the doors shut. What it promises, the hosts it still talks to, and the REPL commands
it refuses.

--sealed implies --incognito and adds:

- no web tools at all: WebSearch and WebFetch are not registered for the main agent or any sub-agent (so the
  web reader never runs), and the system prompt has no web section; /web is refused, and --web-search and
  --web-fetch are usage errors;
- Bash never gets the network and never leaves the OS sandbox: its schema has no network or sandbox
  parameter, a call that sets network: true or sandbox: false anyway is refused without a question, and
  sandbox.network_default and sandbox.enabled false in settings.json are overridden; --no-sandbox is a usage
  error. Where no OS sandbox can start, Bash is removed and the banner says why;
- nothing written to disk by shh-code itself: on top of incognito (no session, settings, cache secret or
  migration), the release floors and first-seen times are read, so a rollback is still refused, but kept in
  memory only, and no voice model is downloaded (voice is refused altogether);
- no memory reads: saved memories are neither listed nor offered to the model, and /memory and "#" are
  refused;
- no outbound connections but inference and the attestation lookups (ALLOWED_HOSTS): no price check, no
  voice download, no web search or fetch. shh-code has no update check.

The model's own file tools still write in the project when you approve it (that is the job), and two
temporary directories live in the system temp directory for the run only: Sigstore's trust root (as in
incognito) and the sandbox's per-session cache for Bash. Both are removed at exit.
"""
from __future__ import annotations

FLAG = "--sealed"

# Every host the code can reach, with what --sealed does about it. Allowed: inference and the attestation
# collateral, none of which carries prompt content (the lookups do show when shh-code runs and which model).
ALLOWED_HOSTS: dict[str, str] = {
    "*.tinfoil.containers.tinfoil.dev": "the model enclave itself: attestation report and EHBP-sealed inference",
    "router-0.tinfoil.sh": "the list of enclave hosts for a model (never used for inference; carries nothing)",
    "inference.tinfoil.sh": "the same host list, when router-0 does not answer",
    "api.github.com": "the latest release of the enclave's code and platform, for the Sigstore check",
    "github-proxy.tinfoil.sh": "the same release lookup, only when api.github.com is unreachable",
    "tuf-repo-cdn.sigstore.dev": "Sigstore's trust root (TUF), refreshed once per run",
    "kdsintf.amd.com": "AMD KDS: the VCEK certificate chain of an SEV-SNP enclave",
    "api.trustedservices.intel.com": "Intel PCS: DCAP collateral (TCB info, QE identity, PCK CRL) for a TDX "
                                     "quote; it is told the platform type (FMSPC), never sent the quote",
    "certificates.trustedservices.intel.com": "Intel's SGX root CA CRL, for a TDX quote (carries nothing)",
    "nras.attestation.nvidia.com": "NVIDIA NRAS: the GPU evidence and its signing keys",
}
SKIPPED_HOSTS: dict[str, str] = {
    "websearch.tinfoil.sh": "WebSearch / WebFetch through the Tinfoil websearch enclave (no web tools)",
    "any web site": "WebFetch from this machine (no web tools)",
    "SearXNG / api.search.brave.com": "local web search (no web tools)",
    "api.tinfoil.sh": "`shh-code prices --check` (refused with --sealed)",
    "huggingface.co": "voice model downloads (voice is refused)",
    "anything a Bash command reaches": "Bash never gets the network",
}

_MEMORY = "saved memories are neither read nor written"
# command -> why it is refused under --sealed. The rest of cli.COMMANDS keeps working (a test checks every one
# is either here or known to be safe).
REFUSED_COMMANDS: dict[str, str] = {
    "/memory": _MEMORY,
    "#": _MEMORY,
    "/voice": "voice is off (no model downloads, no audio devices)",
    "/replay": "voice is off (no model downloads, no audio devices)",
    "/web": "there are no web tools in this run",
    "!": "a command you run yourself is not sandboxed and could reach the network or write to disk",
}
# commands that work as usual under --sealed, with why that is safe
ALLOWED_COMMANDS: dict[str, str] = {
    "/help": "text only",
    "/clear": "incognito: nothing is saved",
    "/resume": "incognito: no saved sessions are read",
    "/sessions": "incognito: no saved sessions are read",
    "/rename": "incognito: nothing is saved",
    "/audit": "this run's records, from memory",
    "/usage": "from memory",
    "/todos": "from memory",
    "/agents": "kept sub-agents, from memory; resuming one sends only to attested enclaves",
    "/plan": "from memory (the same as /todos)",
    "/model": "attests the new model's enclave (allowed hosts only); never saved as the default",
    "/effort": "never saved as the default",
    "/attest": "allowed hosts only",
    "/compact": "the summary is written by the attested model",
    "/init": "the model writes AGENTS.md through the Write tool, which asks first",
    "/mode": "the other mode opens no memory and keeps the sealed tools",
    "/auto": "approves only what sealed mode allows; web, network and unsandboxed Bash stay refused",
    "/add-dir": "widens the file tools only for this run",
    "/exit": "",
    "/quit": "",
}


def command_refusal(text: str) -> str:
    """The message for a REPL line --sealed refuses ("" if it is allowed)."""
    word = text[0] if text.startswith(("#", "!")) else text.split(" ", 1)[0]
    why = REFUSED_COMMANDS.get(word)
    if why is None:
        return ""
    return f"{word} is not available with --sealed: {why}."


BANNER = ("sealed: no web tools, Bash without network or unsandboxed runs, no memory, nothing written to disk; "
          "only inference and attestation lookups leave this machine")
BASH_REMOVED = ("sealed: Bash is not available in this run, because --sealed needs the OS sandbox and it cannot "
                "start here")

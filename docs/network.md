# Network access

Every host shh-code connects to, what breaks when one is blocked, and how to run shh itself inside an agent sandbox or behind a filtering proxy. For the sandbox shh puts its own Bash commands in, see [Permissions and the sandbox](sandbox.md).

## Domains to allow

shh-code connects to a short, fixed set of hosts. On a network that lets only allowed domains through (a corporate proxy, a firewall, a sandbox), these are the ones to open. The list is taken from the code, and `tests/test_docs_consistency.py` fails when a host name turns up in `src/` or `scripts/` without being listed here.

| host | what shh-code uses it for | needed |
|---|---|---|
| `*.tinfoil.containers.tinfoil.dev` | the model enclaves: the attestation document, a keyless `/health` knock when a model has many hosts, `/v1/models`, and the EHBP-sealed inference itself. Every model has hosts of its own, named after it: `glm-5-3-inf<node>-<0 or 1>`, `deepseek-v4-1-flash-inf<node>-<n>` and `gemma4-31b-inf<node>-<n>` | always |
| `router-0.tinfoil.sh`, `inference.tinfoil.sh` | the public list of a model's enclave hosts (`/.well-known/tinfoil-proxy`), read for the list only and never used for inference | recommended: without them only the few hosts built into the code are tried (or the list a router gave earlier in the same run), and that list goes stale |
| `api.github.com` | the latest release of each enclave's code repository and of `tinfoilsh/cvmimage`, which publishes the platform endorsements (cached for 10 minutes; see [GitHub's rate limit](attestation.md#githubs-rate-limit)) | always, unless the proxy below answers instead |
| `github-proxy.tinfoil.sh` | the same release lookup, asked only when api.github.com cannot be reached or is rate-limiting; Tinfoil then vouches for what "latest" means, and the banner says so | optional fallback |
| `tuf-repo-cdn.sigstore.dev` | Sigstore's trust root (TUF metadata), refreshed once per run before the first release bundle is checked. Rekor and Fulcio are not contacted: each bundle carries its certificate and inclusion proof and is checked offline against that root | always |
| `kdsintf.amd.com` | AMD's key distribution server: the CRL for the processor family of an SEV-SNP enclave (glm-5-3, and gemma4-31b on AMD hosts), asked at most once a day per family while the saved copy is inside its window, or when it has expired (see [Saved collateral](attestation.md#saved-collateral)). The ASK and ARK certificates ship with shh-code and are no longer fetched | for SEV-SNP enclaves, though a saved or shipped CRL inside its window carries an outage |
| `api.trustedservices.intel.com` | Intel's Provisioning Certification Service (PCS v4): the DCAP collateral for a TDX enclave (deepseek-v4-1-flash, and gemma4-31b on Intel hosts), that is the TCB info for the platform's FMSPC, the TDX QE identity and the PCK CRL. GET requests that name only the platform type (FMSPC) and the PCK CA, each made at most once a day per piece while the saved copy is inside its window, or when it has expired ([Saved collateral](attestation.md#saved-collateral)); the quote is never sent, and the quote is verified locally with dcap-qvl | for TDX enclaves, though saved or shipped copies inside their windows carry an outage |
| `certificates.trustedservices.intel.com` | Intel's SGX root CA CRL (`/IntelSGXRootCA.der`, the address Intel's root certificate names), one GET with no parameters, at most once a day or when the saved copy has expired | for TDX enclaves, likewise |
| `nras.attestation.nvidia.com` | NVIDIA's attestation service: the GPU evidence, and the key set that signs its tokens | always |
| `websearch.tinfoil.sh` | the attested websearch enclave, for WebSearch and for WebFetch on its default `tinfoil-then-local` route | for web search |
| the sites you approve | WebFetch from this machine (`--web-fetch local`, or the fallback once you agree to it), and each host a redirect leads to, which is asked about again; an `http://` URL is tried over https first (port 443, or the port it names), and port 80 is used only if you approve plain http after that fails | per approved URL |
| `html.duckduckgo.com`, `api.search.brave.com`, or a SearXNG host | `--web-search local`: SearXNG at `web.searxng_url` when that is a URL, otherwise the Brave Search API with a `BRAVE_API_KEY`, otherwise the chosen SearXNG instance (a public one picked at random), otherwise DuckDuckGo's HTML results page (or whichever one `web.local_search` names) | only for local search |
| `searx.space` | the list of public SearXNG instances, fetched at most once a day when local search uses the public pool (no SearXNG URL of your own and no Brave key, or `web.local_search: searxng` without a URL); the request carries no query, only your IP and the `shh-code` User-Agent | only for local search through the public pool |
| `api.tinfoil.sh` | `shh-code prices --check`, which downloads Tinfoil's current price list; never during a chat | only for the price check |
| `github.com`, and `release-assets.githubusercontent.com` | the Kokoro model and voices files, from the kokoro-onnx release `model-files-v1.0`, on the first voice start, with `shh-code voice --download` and in `scripts/pin_voice_models.py` (which also reads the release's asset list from `api.github.com`). github.com answers with a redirect to GitHub's asset CDN; older releases were served from `objects.githubusercontent.com`, which you may want to allow too | only for voice with Kokoro (the default voice) |
| `huggingface.co`, and its file CDN | the whisper.cpp and Piper model files, on the first voice start, with `shh-code voice --download` and in `scripts/pin_voice_models.py`. huggingface.co answers a download with a redirect to its file CDN, and the code follows a redirect to any https host. When this was written those hosts were under `hf.co` (`cdn-lfs.hf.co`, `cas-bridge.xethub.hf.co`), so allow `*.hf.co` too | only for voice |

### When a host is blocked

Here is what breaks when one of them is blocked. If no enclave host can be reached, startup stops with "no enclave for <model> could be reached" and exit code 3, after one more round with a longer wait (see [Finding an enclave host](attestation.md#finding-an-enclave-host)); in the REPL, the next message tries every host again. Blocking api.github.com and the proxy together, or NRAS, means no enclave can be checked for any model; blocking AMD's server means it for SEV-SNP enclaves only, and blocking either Intel host for TDX enclaves only (there is no other source for Intel's collateral), so a model whose every host is on the other platform keeps working. For AMD and Intel that holds only once the saved or shipped copies have expired: until then a blocked host costs a dim note at most, and after it you are asked at the terminal whether the expired copy may be used for the session ([Saved collateral](attestation.md#saved-collateral)). The same goes for one of these services being down, or answering 429 or a 5xx (500 included) after three tries. Startup then stops with `couldn't verify <model>: <service> is not answering (<why>), so nothing was sent` and exit code 3, not as a failed attestation; behind an sbx sandbox's proxy the message ends with the `sbx policy allow network <host>` to run (see [When a service the checks need is down](attestation.md#when-a-service-the-checks-need-is-down)). Blocking the Sigstore CDN still fails the attestation (exit code 1) for every model. Without websearch.tinfoil.sh a search ends with an error the model is told about (a search never falls back to this machine), while a fetch offers the local fallback question. Without api.tinfoil.sh, `prices --check` says it could not read the list and exits 1, and without Hugging Face (or, for Kokoro, GitHub) voice says why in one line and the session carries on as text. On macOS a Kokoro download that fails falls back to the system's say voice instead.

### The allowlist in one line

For everything except voice, local search and the price check, this one line is the allowlist, in the comma-separated form most tools take:

```
*.tinfoil.containers.tinfoil.dev,router-0.tinfoil.sh,inference.tinfoil.sh,api.github.com,github-proxy.tinfoil.sh,tuf-repo-cdn.sigstore.dev,kdsintf.amd.com,api.trustedservices.intel.com,certificates.trustedservices.intel.com,nras.attestation.nvidia.com,websearch.tinfoil.sh
```

Add `api.tinfoil.sh` for the price check, `huggingface.co,*.hf.co,github.com,release-assets.githubusercontent.com` for voice and `html.duckduckgo.com`, `api.search.brave.com` or your SearXNG host (whichever local search uses) for local search; for the public SearXNG pool, `searx.space` plus the chosen SearXNG instance, which changes from session to session, so a strict allowlist is better served by a SearXNG URL of your own. A local fetch needs the sites themselves, which no fixed list can cover: allow them one by one, or leave local fetching off (`--web-fetch tinfoil`). `--sealed` needs exactly the first ten hosts of that line, without websearch.tinfoil.sh; it never contacts anything else (see [Sealed](sessions-and-memory.md#sealed)). Installing needs PyPI (`pypi.org`, `files.pythonhosted.org`), and github.com for a `git+https` install.

### Proxies that inspect TLS

A proxy that inspects TLS cannot sit in front of the enclaves or the websearch enclave: the connection is pinned to the key the attestation vouches for, so an intercepting proxy fails the pin by design. Exempt those hosts from inspection; a plain `CONNECT` tunnel (`HTTPS_PROXY`) works, and so does inspection of the other hosts when its CA is in `SSL_CERT_FILE`.

### Names that are never contacted

Some names in the code are not contacted by shh-code at all. `tinfoil.sh` appears only in the identifiers of attestation formats, `ghcr.io` in the container image names the config policy pins, and `token.actions.githubusercontent.com` in the Sigstore signing identities; `github.com` is there too, but outside those identities it is contacted only for the Kokoro download above. For an enclave on Tinfoil's config-registry layout, `registry.tinfoil.sh` is only the scope named in the signed config endorsement, `in-toto.io`, `slsa.dev` and `vnd.dev` (from `application/vnd.dev.sigstore.bundle`) only name statement and bundle formats, and `rekor.sigstore.dev` only identifies the Rekor logs, whose inclusion proofs and signed checkpoints come inside the enclave's own bundles and are checked offline against Sigstore's trusted root, the same one fetched from `tuf-repo-cdn.sigstore.dev` above. That layout adds no host. `pii-filter.tinfoil.sh`, and `api.tinfoil.sh` as Tinfoil's control plane, are what the websearch enclave itself talks to; the config policy pins those names, and they are not needed on your side for web search.

### Models served only through Tinfoil's router

Models that Tinfoil serves only through its router are not on shh-code's allowlist (`MODELS` in `backends/tinfoil.py`) and are refused before any connection, so no domain makes them work. Kimi is one of them. It was tried again on 2026-10-15 with its enclave host allowed: the proxy's `CONNECT` went through, but the TLS handshake with the enclave stalled on Tinfoil's side, so it cannot be attested directly and stays excluded.

## Running shh inside a sandbox or behind a filtering proxy

An agent sandbox, a corporate proxy or a firewall that lets only allowed domains through needs the hosts in the table above for the features you use; anything left out fails at the step that needs it, as described above.

Such environments often have no working DNS of their own, so every new site a local fetch or local search reaches triggers the question about letting the proxy resolve the name. When the proxy is the thing enforcing network policy, `"web": {"proxy_dns": true}` in your own settings.json answers that once for all hosts. It does trade something away: the proxy's DNS answer is never checked against private addresses, so a name could be pointed at an address inside the proxy's network (see [Web access](web.md)).

A host the proxy or firewall blocks now reads "the proxy or firewall refused <host>: a network policy, not shh", so a refusal by policy is not mistaken for a fault in shh-code or in the site.

### When a local fetch or search is blocked

shh recognises an sbx sandbox's refusal by the proxy's answer: an HTTP 403 whose body starts `Blocked by network policy: domain <host>` (with `origin:` and `detail:` lines, and `rule:` for an explicit deny rule), or `Approval required for <host>:<port>.` when the sandbox asks for approvals. It counts only on an answer the proxy itself gave, over its own certificate, so a site cannot dress its own 403 up as one. Over plain http a site can write any body, so there it counts only when the answer also carries a proxy's own header (`Via`, `X-Squid-Error` or `Proxy-Agent`); the sbx proxy sends none, so a plain-http request it refuses shows as an HTTP 403 the firewall may have given, without the allow prompt. A proxy that refuses the `CONNECT` with 403 counts too, as does a 403 over a certificate a proxy or firewall issued. Without a proxy, a connection refused or reset by the host is treated as a possible firewall.

In the REPL, the main agent stops and asks:

```
WebFetch: the sandbox firewall blocked example.net (network policy), so nothing was read.
  origin: local policy
  detail: no matching allow rule — blocked by default deny policy
  To allow it, run this on the host (outside the sandbox): sbx policy allow network example.net
  Then retry, and the fetch is asked about and run again from the start.
Retry? [r]etry (after allowing it) / [s]kip this fetch / skip [a]ll blocked fetches this turn:
```

Run the command on the host machine (your Mac, not inside the sandbox), then answer `r`. A retry runs the whole call again: the question about fetching the page is asked again (unless you answered "always" for it earlier), the guard runs again, and nothing is let through because of the retry itself. `s` (or Enter, or Esc) skips this one; `a` skips every blocked request of the same tool for the rest of the turn without asking (skipping all blocked fetches still asks about a blocked search, and the other way round). After five retries of one call it ends as skipped, without asking again. Either way the model is told the host and the command, so it can pass them on, and is told not to try another route.

The other wordings:

- an approval request: `the sandbox firewall is holding example.net until it is approved`, with `sbx policy approval ls` (only when the proxy named exactly that command) and `sbx policy allow network example.net`;
- an origin of `corporate policy` or `system policy`: `example.net is blocked by your organisation's network policy`, with the origin and detail and a pointer to your IT team; no sbx command, since sbx cannot override it;
- a refused `CONNECT` with no explanation: `a proxy or firewall refused example.net (a network policy, not shh)`, and the sbx command for the case that it is a sandbox;
- a firewall that is not a proxy: `couldn't reach example.net (connection reset); if a firewall blocks it, allow it and retry`.

With `-p`, and in a sub-agent, nothing waits for an answer. The block is shown once per host and turn (a sub-agent's line carries its label), and the model gets the same host and command as text, so they end up in the reply you read. The enclave hosts are different: an attestation or inference host that is blocked stays a hard stop with its usual wording, which now ends with the `sbx policy allow network <host>` hint when the proxy refused the tunnel; the table above lists those hosts.

In a sandbox, local search with the public SearXNG pool stops at the first instance the firewall refuses and names it, rather than trying more random hosts. Allow that one host (`sbx policy allow network <host>`), run `/web searxng retry`, and once a search works `/web searxng keep` saves it so later sessions don't need a new exception. Even without `keep`, an instance that answered is preferred next time unless `web.searxng_rotate` is true. `searx.space` has to be allowed as well, for the instance list.

If the project folder sits on a file system that ignores case (on Linux, typically a folder shared from a Mac), key files such as `TINFOIL_API_KEY` in the project root make sandboxed Bash refuse to run: bubblewrap can only hide the exact name there, so a command could read the key under another spelling. Move the key files out of the project, for example into `~/.shh/keys` (see [API keys](files-and-keys.md#api-keys)).

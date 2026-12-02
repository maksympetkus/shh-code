# Tinfoil's config-registry collateral layout (attestation-collaterals/v3)

Written 2026-12-02 from tinfoil-go v0.17.0 (commit e8992cf), read in full on its verify path, and from documents captured live from glm-5-3 and deepseek-v4-1-flash enclaves on the new layout. Citations are to files in that tinfoil-go commit. The implementation is `src/shh_code/attestation/configlayout.py`, called from `verify_document` in `attestation/tinfoil.py`.

## What changed

The attestation document keeps format v3 and the same challenge, keys and evidence. What changes is the collateral, now marked `collateral_format: https://tinfoil.sh/predicate/attestation-collaterals/v3` (`verify/document/collateral/collateral.go:18-20`; an absent value means v2, `verify/document/collateral.go:11-16`). There is no `code` release any more. A deployment is now a config, endorsed by Tinfoil's config registry for an identity and revision such as `/tinfoil-inference/glm-5-3/v0.0.15`. That config pins a cvmimage runtime and lists container images with their GitHub provenance. The hardware attests the config's hash directly.

## (a) The config hash in HOST_DATA and MRCONFIGID

`r.Hash` (`verify/internal/quote/config.go:17`) is filled at `verify/config.go:177` from the approved config's subject digest, after `verify/internal/endorsement/config.go:158-177` has checked that this digest is the SHA-256 of the raw config bytes (`config_base64`, decoded). So the hash is simply SHA-256 over the config file as delivered. For SEV-SNP, HOST_DATA must equal it (`quote/config.go:33`). For TDX, MRCONFIGID must be the hash followed by 16 zero bytes (`quote/config.go:38`, copied into a zeroed 48-byte field).

We recompute it ourselves, as SHA-256 of the decoded `config_base64`. It must equal the endorsed subject digest, and then the attested HOST_DATA or MRCONFIGID. The live glm fixture's HOST_DATA is `3e0beabb…04495`, which is exactly that hash. Resolved.

## (b) REPORT_DATA

This has not changed. `ComputeReportData` (`verify/document/document.go:304`) is SHA-256("https://tinfoil.sh/report-data/v1" ‖ nonce ‖ SHA-256(crypto_material) ‖ SHA-256(device_evidence)), padded with 32 zero bytes. `crypto_material` holds the TLS SPKI fingerprint and the X25519 HPKE key. Our existing `binding` and `keys` steps run unchanged on both layouts, and the hardware-signed report must carry the recomputed value. Resolved.

## (c) device_evidence

tinfoil-go v0.17.0 binds the GPU evidence only through its hash in REPORT_DATA; it does not appraise it. We keep NVIDIA NRAS and our own check of every GPU's signed confidential-computing mode. The GPU count is compared with the config's top-level `gpus`, since the new layout has no `vm_shape`.

## (d) Order of the steps

`configReferences` (`verify/config.go:141`) runs `resolveConfig` (`:188`; endorsement, scope policy, freshness, runtime pin), then `authenticateContainers` (`:243`), `resolveRuntime` (`:255`) and `resolvePlatform` (`:275`). After that, the CPU quote is checked against the resulting reference values. Our order is the same, with an extra strict collateral-set check first and the platform's freshness checked together with the runtime's.

## (e) Measurements from the runtime manifest

`verify/internal/runtime/manifest.go` parses the manifest whose SHA-256 the config pins in `cvm-version` (`<ver>@sha256:<digest>`). `igvm.snp_launch.measurement` is the expected SEV-SNP launch digest. `igvm.tdx_launch.{mrtd, rtmr0..3}` are the TDX values, and format version 1 requires the RTMRs to be zero. The runtime's SLSA provenance must come from cvmimage's `release.yml` at the tag (`verify/internal/endorsement/runtime.go:22-46`, `provenance.go:447-482`).

The old layout took the launch measurement from the signed release predicate, and TDX MRTD/RTMR0 from the platform's `measurements`. Platform endorsements v2 drop both `measurements` and SNP `host_data`, and select TDX policies by the machine's PPID from the PCK certificate rather than by measurement (`verify/internal/policy/artifact.go:42-45, 139-173`; `verify/internal/quote/tdx/identity.go`). Our existing TCB floors, debug and migration checks, the AMD KDS chain and CRL, Intel PCS through dcap-qvl, and the TDX policy fields all still apply.

## (f) Freshness keys

One P-256 key, hard-coded in `verify/internal/endorsement/signing_keys.go:9-12` (SPKI SHA-256 `278fddc2…2bad`), does three jobs:

- it issues the registry's short-lived signing certificates;
- it signs the runtime approvals;
- it signs the platform freshness approvals.

`artifact_freshness.go` states that verification "never learns keys from collateral". Each approval carries an RFC 3161 token over a domain-separated, JCS-canonical statement and is logged in Rekor v2. The maximum age is 7 days, with 5 minutes of future skew (`freshness.go`). We pin the same key as a constant with its hash, compare it with the issuer certificate the enclave sends, and use the same 7-day limit.

## (g) Offline verification of Rekor and the timestamps

Yes, with the sigstore-python we already ship and the production trusted root we already fetch through TUF. Because the Rekor v2 and timestamp checks use sigstore internals (`TransparencyLogEntry._verify`, the trusted root's `_inner.tlogs`, `sigstore._internal.trust`) and import `rfc3161_client` and `sigstore_models` directly, all three are pinned exactly (sigstore 4.5.0, sigstore-models 0.0.6, rfc3161-client 1.0.9) in pyproject.toml and checked again at run time (`configlayout.require_sigstore_stack`), as dcap-qvl is. The trusted root itself comes from sigstore's public `ClientTrustConfig.production()`.

- **Rekor v1 bundles** (runtime, platform, containers; dsse 0.0.1 on rekor.sigstore.dev, Fulcio certificates): `Verifier.verify_dsse` verifies them fully offline. That covers the inclusion proof, the checkpoint, the SCT, and the certificate checked at the integrated time.
- **Rekor v2 entries** (hashedrekord 0.0.2 on log2025-1.rekor.sigstore.dev, used for the config and freshness bundles): `TransparencyLogEntry._verify` checks the Merkle inclusion proof and the checkpoint signature. We hand it a keyring holding only the key of the log the entry names, not the trusted root's whole Rekor keyring, whose "verify" purpose also admits expired keys. sigstore's high-level `Bundle` refuses public-key bundles, so we compose the rest ourselves. We check:
  - that the canonicalized body names exactly our DSSE PAE digest, signature and signing key;
  - that the checkpoint's origin, tree size and root hash match the proof;
  - that the index lies inside the tree;
  - that the log is a Rekor v2 log of the trusted root;
  - that the log's key was valid (its `validFor` window) at the statement's timestamped time: the config's signature time, or the approval time for a freshness bundle, which has no timestamp of its own.
- **RFC 3161 tokens**: these verify with `rfc3161_client` against the trusted root's timestamp authorities. We also check the authority's validity window and Sigstore's TSA policy OID.

All six entries in the live fixture verify this way. Nothing is missing. Resolved.

## Where shh-code is stricter than tinfoil-go

| Area | tinfoil-go | shh-code |
|---|---|---|
| Registry scope | any listed in the verifier's policy | `https://registry.tinfoil.sh/scopes/public` only |
| Config identity | caller's pin | `/tinfoil-inference/<model>` for the model asked for |
| Revision | any revision string | `vX.Y.Z` only, held to a per-identity floor |
| Rekor entries | 1 to 8 per bundle | exactly 1 |
| Containers without provenance | skipped | refused |
| Container repositories | any repository named, checked by its ID | only `tinfoilsh/*` repositories pinned here by repository ID, with the owner ID as the tinfoilsh organisation |
| Refs | any | tag refs only (`refs/tags/…`) |
| Runner | github-hosted for the runtime | github-hosted for the runtime, platform and containers |
| Build trigger | not checked | Fulcio's build-trigger extension pinned per workflow to what Tinfoil's builds carry: `push` for the runtime and containers, `workflow_dispatch` for the platform only |
| Container workflow | the one the config names | the one shh pins for that repository (`containers.yml` for `tinfoilsh/inference`) |
| Rekor key | any key of the trusted root, expired ones included | the named log's key, valid when the statement was timestamped |
| Lower revision | not checked | the host is skipped; the floor never drops |
| Collateral | unknown entries ignored | exactly the expected ids, formats, roles and fields, with no duplicates |
| Config contents | not judged | the existing config policy (one pinned vLLM container, no network, known settings) |

## Trust model

On the old layout, a deployment was trusted because GitHub Actions in a Tinfoil repository built and signed it. On this layout it is trusted because Tinfoil's registry key endorsed it, and its runtime and containers still trace back to GitHub Actions builds in Tinfoil's organisation. The user judged the registry key about as trustworthy as Tinfoil's GitHub. So a new identity or revision is accepted without a question, is noted once, and is held to a floor that never goes back.

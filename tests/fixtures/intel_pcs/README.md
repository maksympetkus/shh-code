# Intel PCS fixtures

What Intel's Provisioning Certification Service (`api.trustedservices.intel.com`, v4) answered on 2026-12-01, used by `tests/tdx_fixtures.py` (`IntelPCS`) and `tests/test_attestation.py`.

- `tcb_90c06f000000.json`, `tcb_50806f000000.json`: TDX TCB info for the captured quote's FMSPC and for another TDX platform, byte for byte.
- `qe_identity.json`: the TD QE identity.
- `pckcrl_platform.der`, `pckcrl_processor.der`: the PCK CRLs of both PCK CAs (DER).
- `expired_*`: the same pieces from October 2026, now out of their validity window.
- `IntelSGXRootCA.der`: Intel's SGX root CA CRL, valid 2026-02-26 to 2027-02-26 (it lists no revoked certificates).
- `headers.json`: per answer, the issuer-chain header exactly as sent (URL-encoded) and the `Content-Type`. None of the answers came with a `Content-Encoding`. The content types, captured with the same request headers shh-code sends, were `application/json` for the TCB info and QE identity and `application/pkix-crl` for both PCK CRLs.

The root CA CRL (`certificates.trustedservices.intel.com/IntelSGXRootCA.der`) could not be fetched from the sandbox at first, whose firewall answered 403 "Approval required" on 2026-12-01. Its `Content-Type` was observed instead from a user's machine on 2026-12-08, when shh-code refused it: Intel serves it as `binary/octet-stream`, not a CRL media type. Once the host was allowed, a live fetch on 2026-12-10 with shh-code's own request headers confirmed it: HTTP 200, `Content-Type: binary/octet-stream`, `Content-Length: 294`, no `Content-Encoding`, `Last-Modified: Wed, 30 Sep 2026 07:01:36 GMT`, and a body byte for byte the same as `IntelSGXRootCA.der`. That `Content-Type` is the `"root"` entry in `headers.json`, and the mock serves it. `dcap.ROOT_CRL_TYPES` accepts it on top of `dcap.CRL_TYPES`; the PCK CRLs keep `dcap.CRL_TYPES`. Its `Content-Encoding` was not observed; shh-code asks for `identity` and refuses any other.

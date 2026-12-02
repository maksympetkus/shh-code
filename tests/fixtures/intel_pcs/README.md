# Intel PCS fixtures

What Intel's Provisioning Certification Service (`api.trustedservices.intel.com`, v4) answered on 2026-12-01, used by `tests/tdx_fixtures.py` (`IntelPCS`) and `tests/test_attestation.py`.

- `tcb_90c06f000000.json`, `tcb_50806f000000.json`: TDX TCB info for the captured quote's FMSPC and for another TDX platform, byte for byte.
- `qe_identity.json`: the TD QE identity.
- `pckcrl_platform.der`, `pckcrl_processor.der`: the PCK CRLs of both PCK CAs (DER).
- `expired_*`: the same pieces from October 2026, now out of their validity window.
- `IntelSGXRootCA.der`: Intel's SGX root CA CRL, valid 2026-02-26 to 2027-02-26 (it lists no revoked certificates).
- `headers.json`: per answer, the issuer-chain header exactly as sent (URL-encoded) and the `Content-Type`. None of the answers came with a `Content-Encoding`. The content types, captured with the same request headers shh-code sends, were `application/json` for the TCB info and QE identity and `application/pkix-crl` for both PCK CRLs.

TODO: the root CA CRL (`certificates.trustedservices.intel.com/IntelSGXRootCA.der`) could not be fetched from the sandbox, whose firewall answered 403 "Approval required" on 2026-12-01, so its live `Content-Type` is unknown. The mock serves `application/pkix-crl` for it (`IntelPCS.ROOT_CRL_TYPE`), and `dcap.CRL_TYPES` still allows the wider set of CRL types. Once the host is reachable, capture its `Content-Type` and `Content-Encoding` into `headers.json` (as a `"root"` entry), serve that from the mock, and narrow `CRL_TYPES` if Intel's answer allows it.

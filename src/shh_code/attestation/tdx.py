"""Intel TDX quote parsing.

Only the fields we check are parsed. The quote is v4: a 48-byte header followed
by the 584-byte TD report body. Signature verification is done by dcap.py; the
values parsed here are only trusted once that has passed.
"""
from __future__ import annotations

from dataclasses import dataclass

HEADER_LEN = 48
BODY_LEN = 584
TEE_TYPE_TDX = 0x81
ATT_KEY_ECDSA_P256 = 2


class QuoteError(ValueError):
    pass


@dataclass(frozen=True)
class TdxQuote:
    raw: bytes
    version: int
    att_key_type: int
    tee_type: int
    td_attributes: bytes
    mrtd: bytes
    mrconfigid: bytes
    rtmrs: tuple[bytes, bytes, bytes, bytes]
    report_data: bytes

    @property
    def debug(self) -> bool:
        # TDATTRIBUTES bit 0 (TUD.DEBUG): the host can read and modify TD memory.
        return bool(self.td_attributes[0] & 1)


def parse_quote(raw: bytes) -> TdxQuote:
    if len(raw) < HEADER_LEN + BODY_LEN:
        raise QuoteError(f"quote too short ({len(raw)} bytes)")
    version = int.from_bytes(raw[0:2], "little")
    att_key_type = int.from_bytes(raw[2:4], "little")
    tee_type = int.from_bytes(raw[4:8], "little")
    if version != 4:
        raise QuoteError(f"unsupported quote version {version} (expected 4)")
    if tee_type != TEE_TYPE_TDX:
        raise QuoteError(f"not a TDX quote (tee_type 0x{tee_type:x})")
    if att_key_type != ATT_KEY_ECDSA_P256:
        raise QuoteError(f"unexpected attestation key type {att_key_type}")
    b = raw[HEADER_LEN:HEADER_LEN + BODY_LEN]
    return TdxQuote(
        raw=raw,
        version=version,
        att_key_type=att_key_type,
        tee_type=tee_type,
        td_attributes=b[120:128],
        mrtd=b[136:184],
        mrconfigid=b[184:232],
        rtmrs=(b[328:376], b[376:424], b[424:472], b[472:520]),
        report_data=b[520:584],
    )

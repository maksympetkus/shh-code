"""The GPUs' confidential-computing mode, read from their signed SPDM measurement response.

Each GPU evidence item that shh posts to NRAS is base64 of an SPDM GET_MEASUREMENTS request followed by the
GPU's response, which the GPU signs (NRAS checks that signature; the bytes are also hash-bound into the CPU
report's REPORT_DATA). The response's OpaqueData carries, among NVIDIA's fields, OPAQUE_DATA_VERSION (id 34)
and FEATURE_FLAG (id 36), the mode the GPU's confidential computing runs in: 0 single-GPU passthrough (SPT),
1 multi-GPU passthrough (MPT, GPU-to-GPU traffic encrypted), 2 protected PCIe (PPCIe, GPU-to-GPU traffic in
the clear and the NVSwitches attested separately, which shh does not do). The layout follows NVIDIA's nvtrust
local GPU verifier (spdm_msrt_resp_msg.py):

    request   version(1) code 0xE0(1) param1(1) param2(1) nonce(32) slot(1)            = 37 bytes
    response  version(1) code 0x60(1) param1(1) param2(1) blocks(1) record_len(3 LE)
              record(record_len) nonce(32) opaque_len(2 LE) opaque(opaque_len) signature(96, P-384)
    record    per block: index(1) spec 1 = DMTF(1) size(2 LE) [type(1) value_size(2 LE) value]
    opaque    per field: type(2 LE) size(2 LE) value(size)

Blackwell GPUs send the opaque data in NVIDIA's newer "NVDAOD" form instead, as NVIDIA's attestation SDK parses
it (NVIDIA/attestation-sdk, nv-attestation-sdk-cpp spdm_opaque_data_parser.cpp and gpu_opaque_data_parser.cpp,
e1f9881 of 2026-12-07):

    header    magic "NVDAOD"(6) profile(2 LE, must be 0) major(1) minor(1) reserved(2)   = 12 bytes
    opaque    per field: type(2 LE) value_type(2 LE) size(2 LE) value(size)

There the header's major number is the opaque-data version (at most 2, as NVIDIA's SDK requires), and an id-34
entry, if one is still sent, is ignored as NVIDIA ignores it. FEATURE_FLAG (id 36) is read the same way in both.

The parser is strict: every length is checked before it is read, the record must hold exactly its blocks, the
opaque data exactly its fields, the signature must fill the rest exactly, and ids 34 and 36 must each appear
once. Anything else is an error, never a partial answer.
"""
from __future__ import annotations

import base64
import binascii
from collections.abc import Iterable

from .nras import NrasError

REQUEST_LEN = 37
SIGNATURE_LEN = 96  # ECDSA P-384, raw r || s
OPAQUE_DATA_VERSION = 34
FEATURE_FLAG = 36
SPT, MPT, PPCIE = 0, 1, 2
NVDAOD_MAGIC = b"NVDAOD"
NVDAOD_HEADER_LEN = 12
NVDAOD_MAX_VERSION = 2  # NVIDIA's MAX_OPAQUE_DATA_VERSION
# the modes shh accepts, as /attest names them
MODES = {SPT: "single-GPU (SPT)", MPT: "multi-GPU (MPT)"}
_REPORTED = {SPT: "SPT", MPT: "MPT", PPCIE: "PPCIe, protected PCIe: GPU-to-GPU traffic is not encrypted"}


class GpuModeError(NrasError):
    """The GPUs are not in a confidential-computing mode shh accepts, or their evidence cannot be read. Always
    a hard stop: never skippable, whatever NRAS says."""


class _Reader:
    def __init__(self, data: bytes, what: str) -> None:
        self.data, self.pos, self.what = data, 0, what

    def take(self, n: int, field: str) -> bytes:
        if n < 0 or self.pos + n > len(self.data):
            raise ValueError(f"{self.what} is truncated at the {field}")
        out = self.data[self.pos:self.pos + n]
        self.pos += n
        return out

    def num(self, n: int, field: str) -> int:
        return int.from_bytes(self.take(n, field), "little")

    def left(self) -> int:
        return len(self.data) - self.pos


def _record(record: bytes, blocks: int) -> None:
    r = _Reader(record, "the measurement record")
    for _ in range(blocks):
        r.take(1, "block index")
        if r.num(1, "measurement specification") != 1:
            raise ValueError("a measurement block is not in DMTF form")
        size = r.num(2, "block size")
        b = _Reader(r.take(size, "block"), "a measurement block")
        b.take(1, "value type")
        b.take(b.num(2, "value size"), "value")
        if b.left():
            raise ValueError("a measurement block has trailing bytes")
    if r.left():
        raise ValueError("the measurement record has trailing bytes")


def opaque_fields(raw: bytes) -> dict[int, bytes]:
    """The OpaqueData fields of one GPU's evidence (request || signed response), by id. Raises ValueError on
    anything malformed, including a repeated version or feature-flag field."""
    return _opaque(raw)[1]


def _opaque(raw: bytes) -> tuple[int | None, dict[int, bytes]]:
    """The opaque-data version from an NVDAOD header (None in the older form, which carries it as field 34) and
    the fields by id."""
    if len(raw) < REQUEST_LEN:
        raise ValueError("the evidence is truncated in the request")
    req = raw[:REQUEST_LEN]
    if req[1] != 0xE0:
        raise ValueError("the evidence does not start with a GET_MEASUREMENTS request")
    r = _Reader(raw[REQUEST_LEN:], "the measurement response")
    version, code = r.num(1, "SPDM version"), r.num(1, "response code")
    if code != 0x60:
        raise ValueError("the evidence holds no MEASUREMENTS response")
    if version != req[0]:
        raise ValueError("the response's SPDM version differs from the request's")
    r.take(2, "parameters")
    blocks = r.num(1, "block count")
    _record(r.take(r.num(3, "record length"), "measurement record"), blocks)
    r.take(32, "nonce")
    o = _Reader(r.take(r.num(2, "opaque data length"), "opaque data"), "the opaque data")
    r.take(SIGNATURE_LEN, "signature")
    if r.left():
        raise ValueError(f"the response has {r.left()} trailing bytes after the signature")
    header: int | None = None
    if o.data[:len(NVDAOD_MAGIC)] == NVDAOD_MAGIC and len(o.data) >= NVDAOD_HEADER_LEN:
        o.take(len(NVDAOD_MAGIC), "header")
        if (profile := o.num(2, "header profile")) != 0:
            raise ValueError(f"the opaque data is in NVDAOD profile {profile}, not 0")
        header = o.num(1, "header version")
        o.take(3, "header")  # minor version and reserved bytes
        if not 1 <= header <= NVDAOD_MAX_VERSION:
            raise ValueError(f"the opaque data is NVDAOD version {header}, which shh-code can't read")
    fields: dict[int, bytes] = {}
    while o.left():
        kind = o.num(2, "field type")
        if header is not None:
            o.take(2, "field value type")
            if kind == OPAQUE_DATA_VERSION:  # the header's version decides, as in NVIDIA's SDK
                o.take(o.num(2, "field size"), "field value")
                continue
        value = o.take(o.num(2, "field size"), "field value")
        if kind in fields and kind in (OPAQUE_DATA_VERSION, FEATURE_FLAG):
            raise ValueError(f"opaque field {kind} appears more than once")
        fields.setdefault(kind, value)
    return header, fields


def _small_int(value: bytes, name: str) -> int:
    if not 1 <= len(value) <= 8:
        raise ValueError(f"the {name} field is {len(value)} bytes long")
    return int.from_bytes(value, "little")


def gpu_mode(evidence_b64: str) -> int:
    """The FEATURE_FLAG of one GPU's base64 evidence (as posted to NRAS), after checking the opaque-data
    version. ValueError when the evidence is malformed or the field is missing."""
    try:
        raw = base64.b64decode(evidence_b64, validate=True)
    except (binascii.Error, ValueError, TypeError):
        raise ValueError("the evidence is not base64") from None
    version, fields = _opaque(raw)
    if version is None:
        if OPAQUE_DATA_VERSION not in fields:
            raise ValueError("the opaque data has no version field")
        version = _small_int(fields[OPAQUE_DATA_VERSION], "opaque-data version")
    if version < 1:
        raise ValueError(f"the opaque data is version {version}, which has no mode field")
    if FEATURE_FLAG not in fields:
        raise ValueError("the opaque data has no feature-flag (mode) field")
    return _small_int(fields[FEATURE_FLAG], "feature-flag")


def _refuse(reported: str) -> GpuModeError:
    return GpuModeError(f"the GPUs are not in a confidential-computing mode shh-code accepts (reported {reported}; "
                         "only single- or multi-GPU passthrough, SPT/MPT, is accepted)")


def check_modes(evidence: Iterable[str]) -> str:
    """The one confidential-computing mode all of a host's GPUs report, as /attest names it ("multi-GPU
    (MPT)"). Raises GpuModeError unless every GPU's evidence reads cleanly, every GPU reports the same mode,
    and that mode is SPT or MPT."""
    modes: list[int] = []
    for i, ev in enumerate(evidence):
        try:
            modes.append(gpu_mode(ev))
        except ValueError as e:
            raise _refuse(f"no readable mode: GPU {i}: {e}") from None
    if not modes:
        raise _refuse("no GPU evidence")
    if len(set(modes)) != 1:
        raise _refuse("different modes on one host: " + ", ".join(_REPORTED.get(m, f"mode {m}") for m in modes))
    mode = modes[0]
    if mode not in MODES:
        raise _refuse(_REPORTED.get(mode, f"unknown mode {mode}"))
    return MODES[mode]

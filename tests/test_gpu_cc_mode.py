"""The GPUs' confidential-computing mode (SPDM OpaqueData FEATURE_FLAG, id 36), read from the same evidence bytes
shh posts to NRAS: SPT or MPT on every GPU alike passes; PPCIe, any other value, mixed modes, a missing or
repeated field, opaque-data version 0 and any malformed evidence are refused."""
from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

from shh_code.attestation import gpuopaque
from shh_code.attestation.gpuopaque import GpuModeError, check_modes
from shh_code.attestation.nras import NrasError

FIX = Path(__file__).parent / "fixtures" / "tinfoil"


def tlv(kind: int, value: bytes) -> bytes:
    return kind.to_bytes(2, "little") + len(value).to_bytes(2, "little") + value


def evidence(mode: int | None = 1, *, version: int | None = 1, extra: bytes = b"", sig: int = 96,
             trailing: bytes = b"", dup: int | None = None) -> bytes:
    """One GPU's evidence the way nvtrust lays it out: a 37-byte GET_MEASUREMENTS request, then the response
    with two DMTF measurement blocks, the nonce, the opaque data and a P-384 signature."""
    req = bytes([0x11, 0xE0, 0x01, 0xFF]) + bytes(32) + b"\x00"
    blocks = b""
    for i in (1, 2):
        m = b"\x01" + (48).to_bytes(2, "little") + bytes([i]) * 48
        blocks += bytes([i, 1]) + len(m).to_bytes(2, "little") + m
    opaque = tlv(3, b"570.86\x00") + extra
    if version is not None:
        opaque += tlv(34, version.to_bytes(2, "little"))
    if mode is not None:
        opaque += tlv(36, mode.to_bytes(2, "little"))
    if dup is not None:
        opaque += tlv(dup, (1).to_bytes(2, "little"))
    resp = (bytes([0x11, 0x60, 0x00, 0x00, 2]) + len(blocks).to_bytes(3, "little") + blocks + bytes(range(32))
            + len(opaque).to_bytes(2, "little") + opaque + b"\x5a" * sig + trailing)
    return req + resp


def b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode()


def refused(evs, text: str) -> None:
    with pytest.raises(GpuModeError) as e:
        check_modes([b64(x) if isinstance(x, bytes) else x for x in evs])
    assert str(e.value).startswith("the GPUs are not in a confidential-computing mode shh-code accepts (reported ")
    assert text in str(e.value), str(e.value)
    assert isinstance(e.value, NrasError) and e.value.network is False  # a hard failure, never "no answer"


def test_mpt_on_four_gpus_passes():
    assert check_modes([b64(evidence(1))] * 4) == "multi-GPU (MPT)"


def test_spt_on_one_gpu_passes():
    assert check_modes([b64(evidence(0))]) == "single-GPU (SPT)"


def test_a_later_opaque_data_version_passes():
    assert check_modes([b64(evidence(1, version=2))] * 2) == "multi-GPU (MPT)"


def test_ppcie_is_refused():
    refused([evidence(2)] * 4, "PPCIe")


@pytest.mark.parametrize("mode", [3, 255, 0x0101])
def test_any_other_mode_is_refused(mode):
    refused([evidence(mode)], f"unknown mode {mode}")


def test_mixed_modes_are_refused():
    refused([evidence(1), evidence(1), evidence(0), evidence(1)], "different modes on one host: MPT, MPT, SPT, MPT")


def test_one_ppcie_among_mpt_is_refused():
    refused([evidence(1), evidence(2)], "different modes")


def test_missing_mode_is_refused():
    refused([evidence(1), evidence(None)], "GPU 1: the opaque data has no feature-flag (mode) field")


def test_repeated_mode_is_refused():
    refused([evidence(1, dup=36)], "opaque field 36 appears more than once")


def test_repeated_version_is_refused():
    refused([evidence(1, dup=34)], "opaque field 34 appears more than once")


def test_opaque_data_version_0_is_refused():
    refused([evidence(1, version=0)], "version 0")


def test_missing_opaque_data_version_is_refused():
    refused([evidence(1, version=None)], "no version field")


def test_no_evidence_is_refused():
    refused([], "no GPU evidence")


@pytest.mark.parametrize("cut", [1, 20, 36, 37, 40, 45, 100, 150, 180, 200, 240])
def test_truncated_evidence_is_refused(cut):
    raw = evidence(1)
    refused([raw[:len(raw) - cut]], "no readable mode")


@pytest.mark.parametrize("cut", range(1, 300, 7))
def test_every_short_prefix_is_refused(cut):
    raw = evidence(1)
    with pytest.raises(GpuModeError):
        check_modes([b64(raw[:cut])])


def test_trailing_garbage_is_refused():
    refused([evidence(1, trailing=b"\x00")], "1 trailing bytes after the signature")


def test_short_signature_is_refused():
    refused([evidence(1, sig=64)], "truncated")


def test_an_opaque_field_running_past_its_end_is_refused():
    raw = bytearray(evidence(1))
    # the last field (the mode) claims one byte more than the opaque data holds
    i = raw.rfind(tlv(36, b"\x01\x00"))
    raw[i + 2:i + 4] = (3).to_bytes(2, "little")
    refused([bytes(raw)], "truncated")


def test_a_measurement_block_not_in_dmtf_form_is_refused():
    raw = bytearray(evidence(1))
    raw[37 + 8 + 1] = 0  # the first block's measurement specification
    refused([bytes(raw)], "not in DMTF form")


def test_a_record_longer_than_its_blocks_is_refused():
    raw = bytearray(evidence(1))
    raw[37 + 4] = 1  # one block declared, two in the record
    refused([bytes(raw)], "measurement record has trailing bytes")


def test_not_a_measurements_response_is_refused():
    raw = bytearray(evidence(1))
    raw[37 + 1] = 0x61
    refused([bytes(raw)], "no MEASUREMENTS response")
    raw = bytearray(evidence(1))
    raw[1] = 0xE1
    refused([bytes(raw)], "GET_MEASUREMENTS request")


@pytest.mark.parametrize("value", ["not base64!", "", None, 7, evidence(1).hex()])
def test_unreadable_encoding_is_refused(value):
    refused([value], "no readable mode")


def test_a_wide_mode_field_is_refused():
    refused([evidence(None, extra=tlv(36, bytes(9)))], "feature-flag field is 9 bytes long")


def _fixture_evidence(name):
    doc = json.loads((FIX / f"{name}.json").read_text())
    de = json.loads(base64.b64decode(doc["device_evidence"]))
    return [it["evidence"]["evidence"] for it in de["items"]]


@pytest.mark.parametrize("name, gpus, mode", [
    ("v3_snp_glm", 4, "multi-GPU (MPT)"),
    ("v3_tdx_deepseek", 8, "multi-GPU (MPT)"),
    ("v3_tdx_deepseek_legacy", 8, "multi-GPU (MPT)"),
    ("v3_snp_gemma", 1, "single-GPU (SPT)"),  # the older Hopper capture
])
def test_real_evidence(name, gpus, mode):
    evs = _fixture_evidence(name)
    assert len(evs) == gpus
    assert check_modes(evs) == mode
    for ev in evs:
        fields = gpuopaque.opaque_fields(base64.b64decode(ev))
        assert fields[34] == b"\x01\x00"


def test_attest_shows_the_mode_in_bold():
    from types import SimpleNamespace

    from shh_code.banner import attestation_words, emphasize
    from shh_code.ui import BOLD_OFF, BOLD_ON

    report = SimpleNamespace(audit={"platform": "SEV-SNP", "gpus": 4, "gpu_model": "GB100",
                                    "gpu_mode": "multi-GPU (MPT)"})
    line = emphasize("NVIDIA GPU attestation (NRAS): 4 GPU(s) GB100: signed by NVIDIA; confidential computing: "
                     "multi-GPU (MPT); evidence hash-bound into REPORT_DATA", attestation_words(report))
    assert f"confidential computing: {BOLD_ON}multi-GPU (MPT){BOLD_OFF};" in line

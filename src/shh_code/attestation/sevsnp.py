"""AMD SEV-SNP attestation report checks (report layout from AMD's SEV-SNP ABI spec, table 23).

verify_report() checks, in this order:
  - format: report version >= 2, ECDSA P-384 signature, signed by a VCEK (not a VLEK), VMPL 0;
  - guest policy: debugging and migration agents disallowed;
  - the VCEK -> ASK -> ARK chain (RSA-PSS SHA-384), where the ARK must be AMD's root for the
    product named in the VCEK, pinned here by its public-key hash; the ASK and ARK ship with
    shh-code (bundled_collateral.AMD_CHAINS, see bundled_chain()) and are checked again on every
    use; the CRL signed by that ARK must be current (or an expired one the user allowed while AMD
    was not answering, see collateral.py) and revoke neither;
  - the VCEK is the one for this chip at this TCB: its hwID equals the report's chip id and its
    TCB extensions equal the report's reported_tcb;
  - the platform policy that Tinfoil publishes (Sigstore-signed, see provenance.py) for this
    machine: minimum reported and launch TCB, minimum firmware build and API version, minimum guest
    SVN, no provisional firmware, VMPL, host data, family and image id, platform info flags;
  - the report signature verifies under the VCEK;
  - report_data equals the value the caller expects (for Tinfoil, recomputed from our nonce).
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import struct
import warnings
from dataclasses import dataclass

from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature

from . import collateral, netretry

REPORT_LEN = 0x4A0
SIGNED_LEN = 0x2A0
POLICY_MIGRATE_MA = 1 << 18
POLICY_DEBUG = 1 << 19
POLICY_RESERVED_ONE = 1 << 17

# sha256 of the SubjectPublicKeyInfo of AMD's root keys (ARK), as served by kdsintf.amd.com
# /vcek/v1/<product>/cert_chain (fetched 2026-10-06; the bundled chains in bundled_collateral.py must match them).
ARK_SPKI_SHA256 = {
    "Turin": "4f125410563a2ab9a50356f9243f6fe0b6f73de98603f53f90339c70e9d7ad08",
    "Genoa": "429a69c9422aa258ee4d8db5fcda9c6470ef15f8cd5a9cebd6cbc7d90b863831",
    "Milan": "9f056bee44377e29308cb5ffa895bdfb62d18881fa6bed8d6f075b0204089cb9",
}

# platform_info bits (SEV-SNP ABI) and the policy names Tinfoil's platform endorsements use for them.
PLATFORM_INFO_BITS = {"smt_enabled": 0, "tsme_enabled": 1, "ecc_enabled": 2, "rapl_disabled": 3,
                      "ciphertext_hiding_dram": 4, "alias_check_complete": 5}
POLICY_TCB_KEYS = _POLICY_TCB_KEYS = {"fmc_spl": "fmc", "bl_spl": "bootloader", "tee_spl": "tee", "snp_spl": "snp",
                    "ucode_spl": "microcode"}

_OID = "1.3.6.1.4.1.3704.1."
_TCB_OIDS = {"bootloader": "3.1", "tee": "3.2", "snp": "3.3", "microcode": "3.8", "fmc": "3.9"}


class SnpError(netretry.Unanswered, ValueError):
    pass


@dataclass(frozen=True)
class SnpReport:
    raw: bytes
    version: int
    policy: int
    vmpl: int
    sig_algo: int
    flags: int
    report_data: bytes
    measurement: bytes
    reported_tcb: bytes
    chip_id: bytes
    guest_svn: int = 0
    family_id: bytes = b""
    image_id: bytes = b""
    platform_info: int = 0
    host_data: bytes = b""
    current_tcb: bytes = b""
    committed_tcb: bytes = b""
    launch_tcb: bytes = b""
    current_version: tuple[int, int, int] = (0, 0, 0)  # (major, minor, build)
    committed_version: tuple[int, int, int] = (0, 0, 0)

    @property
    def debug_allowed(self) -> bool:
        return bool(self.policy & POLICY_DEBUG)


@dataclass
class SnpResult:
    product: str
    measurement: str
    tcb: dict
    detail: str


def parse_report(raw: bytes) -> SnpReport:
    if len(raw) < REPORT_LEN:
        raise SnpError(f"SEV-SNP report too short ({len(raw)} bytes)")
    u32 = lambda o: struct.unpack_from("<I", raw, o)[0]  # noqa: E731
    return SnpReport(
        raw=raw[:REPORT_LEN], version=u32(0x00), policy=struct.unpack_from("<Q", raw, 0x08)[0],
        vmpl=u32(0x30), sig_algo=u32(0x34), flags=u32(0x48), report_data=raw[0x50:0x90],
        measurement=raw[0x90:0xC0], reported_tcb=raw[0x180:0x188], chip_id=raw[0x1A0:0x1E0],
        guest_svn=u32(0x04), family_id=raw[0x10:0x20], image_id=raw[0x20:0x30],
        platform_info=struct.unpack_from("<Q", raw, 0x40)[0], host_data=raw[0xC0:0xE0],
        current_tcb=raw[0x38:0x40], committed_tcb=raw[0x1E0:0x1E8], launch_tcb=raw[0x1F0:0x1F8],
        current_version=(raw[0x1EA], raw[0x1E9], raw[0x1E8]), committed_version=(raw[0x1EE], raw[0x1ED], raw[0x1EC]),
    )


def decode_tcb(tcb: bytes, product: str) -> dict:
    if product == "Turin":
        return {"fmc": tcb[0], "bootloader": tcb[1], "tee": tcb[2], "snp": tcb[3], "microcode": tcb[7]}
    return {"bootloader": tcb[0], "tee": tcb[1], "snp": tcb[6], "microcode": tcb[7]}


def _der_int(value: bytes) -> int:
    if len(value) < 3 or value[0] != 0x02 or value[1] != len(value) - 2:
        raise SnpError("malformed integer extension in the VCEK")
    return int.from_bytes(value[2:], "big")


def _ext(cert: x509.Certificate, suffix: str) -> bytes | None:
    try:
        ext = cert.extensions.get_extension_for_oid(x509.ObjectIdentifier(_OID + suffix)).value
    except x509.ExtensionNotFound:
        return None
    if not isinstance(ext, x509.UnrecognizedExtension):  # AMD's own OIDs are never ones cryptography knows
        raise SnpError(f"VCEK extension {_OID + suffix} is not a raw value")
    return ext.value


def vcek_product(vcek: x509.Certificate) -> str:
    raw = _ext(vcek, "2")
    if not raw or raw[0] != 0x16 or raw[1] != len(raw) - 2:
        raise SnpError("VCEK has no product name")
    return raw[2:].decode("ascii").split("-")[0]


def spki_sha256(cert: x509.Certificate) -> str:
    return hashlib.sha256(cert.public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)).hexdigest()


def _pss_verify(issuer: x509.Certificate, signed: bytes, signature: bytes, what: str) -> None:
    key = issuer.public_key()
    if not isinstance(key, rsa.RSAPublicKey):
        raise SnpError(f"{what} signature does not verify (the issuer key is not RSA)")
    try:
        key.verify(signature, signed, padding.PSS(mgf=padding.MGF1(hashes.SHA384()), salt_length=48), hashes.SHA384())
    except (InvalidSignature, TypeError, AttributeError):
        raise SnpError(f"{what} signature does not verify") from None


def _check_validity(cert: x509.Certificate, name: str, now: _dt.datetime) -> None:
    if not (cert.not_valid_before_utc <= now <= cert.not_valid_after_utc):
        raise SnpError(f"{name} certificate is outside its validity period")


def check_roots(ask: x509.Certificate, ark: x509.Certificate, product: str, now: _dt.datetime) -> None:
    """The ASK and ARK of `product`: the ARK is AMD's pinned root key and signed itself, the ARK signed the ASK,
    and both are within their validity. Run on the bundled certificates every time they are used."""
    pin = ARK_SPKI_SHA256.get(product)
    if pin is None:
        raise SnpError(f"unknown AMD product {product!r}")
    if spki_sha256(ark) != pin:
        raise SnpError(f"ARK is not AMD's pinned {product} root key")
    _pss_verify(ark, ark.tbs_certificate_bytes, ark.signature, "ARK self")
    _pss_verify(ark, ask.tbs_certificate_bytes, ask.signature, "ASK (by ARK)")
    for cert, name in ((ark, "ARK"), (ask, "ASK")):
        _check_validity(cert, name, now)


def bundled_chain(product: str, now: _dt.datetime) -> tuple[x509.Certificate, x509.Certificate]:
    """(ASK, ARK) of `product` as shipped with shh-code (bundled_collateral.AMD_CHAINS), after check_roots."""
    from .bundled_collateral import AMD_CHAINS

    pem = AMD_CHAINS.get(product)
    if pem is None or product not in ARK_SPKI_SHA256:
        raise SnpError(f"unknown AMD product {product!r}")
    try:
        ask, ark = x509.load_pem_x509_certificates(pem.encode("ascii"))
    except ValueError:
        raise SnpError(f"the bundled AMD certificates for {product} do not parse") from None
    check_roots(ask, ark, product, now)
    return ask, ark


def check_crl(crl_der: bytes, ark: x509.Certificate) -> collateral.Checked:
    """AMD's CRL signed by `ark` (already pinned), with its window; everything but the window is checked."""
    try:
        crl = x509.load_der_x509_crl(crl_der)
    except ValueError:
        raise SnpError("AMD CRL does not parse") from None
    _pss_verify(ark, crl.tbs_certlist_bytes, crl.signature, "CRL (by ARK)")
    if crl.next_update_utc is None:
        raise SnpError("AMD CRL has no nextUpdate")
    return collateral.Checked(crl.last_update_utc.timestamp(), crl.next_update_utc.timestamp(), value=crl)


def verify_chain(vcek: x509.Certificate, ask: x509.Certificate, ark: x509.Certificate,
                 crl_der: bytes | None, now: _dt.datetime, *, crl_expired_ok: bool = False) -> str:
    """crl_expired_ok: the CRL is an expired one the user allowed for this session while AMD was not answering
    (collateral.py); its signature is still checked and what it revokes is still refused."""
    product = vcek_product(vcek)
    check_roots(ask, ark, product, now)
    _pss_verify(ask, vcek.tbs_certificate_bytes, vcek.signature, "VCEK (by ASK)")
    _check_validity(vcek, "VCEK", now)
    if crl_der is None:
        raise SnpError("no AMD certificate revocation list")
    crl = check_crl(crl_der, ark).value
    if crl.last_update_utc > now:
        raise SnpError("AMD CRL is dated in the future (check this machine's clock)")
    if crl.next_update_utc < now and not crl_expired_ok:
        raise SnpError("AMD CRL is out of date")
    with warnings.catch_warnings():  # AMD's VCEK serial numbers trip a cryptography deprecation warning
        warnings.simplefilter("ignore")
        for cert, name in ((ask, "ASK"), (vcek, "VCEK")):
            if crl.get_revoked_certificate_by_serial_number(cert.serial_number) is not None:
                raise SnpError(f"{name} is revoked by AMD's CRL")
    return product


def check_policy(report: SnpReport, product: str, policy: dict) -> None:
    """Apply one sev_snp policy from Tinfoil's signed platform endorsements."""
    def tcb_floor(field: str, tcb: bytes, label: str) -> None:
        floor = policy.get(field)
        if not isinstance(floor, dict) or not floor:
            raise SnpError(f"platform policy has no {field}")
        have = decode_tcb(tcb, product)
        for key, want in floor.items():
            name = _POLICY_TCB_KEYS.get(key)
            if name is None or name not in have:
                raise SnpError(f"platform policy names an unknown TCB component {key!r} for {product}")
            if have[name] < int(want):
                raise SnpError(f"{label} {name} SPL {have[name]} is below the minimum {want}")

    tcb_floor("minimum_tcb", report.reported_tcb, "reported TCB")
    tcb_floor("minimum_launch_tcb", report.launch_tcb, "launch TCB")
    major, minor, build = report.current_version
    try:
        want_major, want_minor = (int(x) for x in str(policy.get("minimum_api_version", "")).split("."))
    except ValueError:
        raise SnpError("platform policy has no usable minimum_api_version") from None
    if (major, minor) < (want_major, want_minor):
        raise SnpError(f"firmware API {major}.{minor} is below the minimum {want_major}.{want_minor}")
    if build < int(policy.get("minimum_build", 0)):
        raise SnpError(f"firmware build {build} is below the minimum {policy.get('minimum_build')}")
    if report.guest_svn < int(policy.get("minimum_guest_svn", 0)):
        raise SnpError("guest SVN is below the minimum")
    if not policy.get("permit_provisional_firmware", False) and (
            report.current_tcb != report.committed_tcb or report.current_version != report.committed_version):
        raise SnpError("provisional (uncommitted) firmware is running")
    if "vmpl" in policy and report.vmpl != int(policy["vmpl"]):
        raise SnpError(f"VMPL {report.vmpl} differs from the policy's {policy['vmpl']}")
    for field, have in (("host_data", report.host_data), ("family_id", report.family_id),
                        ("image_id", report.image_id)):
        if field in policy and have.hex() != str(policy[field]).lower():
            raise SnpError(f"{field} differs from the platform policy")
    gp = policy.get("guest_policy") or {}
    if gp.get("debug") is not False or gp.get("migrate_ma") is not False:
        raise SnpError("platform policy does not forbid debugging and migration agents")
    info = policy.get("platform_info") or {}
    for name, bit in PLATFORM_INFO_BITS.items():
        if name in info and bool(report.platform_info >> bit & 1) != bool(info[name]):
            raise SnpError(f"platform_info {name} is {bool(report.platform_info >> bit & 1)}, "
                           f"policy wants {info[name]}")


def verify_report(report: SnpReport, vcek: x509.Certificate, ask: x509.Certificate, ark: x509.Certificate,
                  crl_der: bytes | None, expected_report_data: bytes, now: _dt.datetime,
                  policy: dict, *, crl_expired_ok: bool = False) -> SnpResult:
    if report.version < 2:
        raise SnpError(f"report version {report.version} is too old")
    if report.sig_algo != 1:
        raise SnpError(f"unexpected signature algorithm {report.sig_algo} (expected ECDSA P-384)")
    if (report.flags >> 2) & 0b111 != 0:
        raise SnpError("report is signed by a VLEK, not by a chip-unique VCEK")
    if report.flags & 0b10:
        raise SnpError("MASK_CHIP_KEY is set, the report cannot be tied to a chip")
    if report.vmpl != 0:
        raise SnpError(f"report was requested at VMPL {report.vmpl}, not VMPL 0")
    if report.policy & POLICY_DEBUG:
        raise SnpError("guest policy allows debugging")
    if report.policy & POLICY_MIGRATE_MA:
        raise SnpError("guest policy allows a migration agent")
    if not report.policy & POLICY_RESERVED_ONE:
        raise SnpError("guest policy reserved bit 17 is not set")

    product = verify_chain(vcek, ask, ark, crl_der, now, crl_expired_ok=crl_expired_ok)
    hwid = _ext(vcek, "4")
    if not hwid or report.chip_id[:len(hwid)] != hwid or any(report.chip_id[len(hwid):]):
        raise SnpError("VCEK hwID is not this report's chip id")
    tcb = decode_tcb(report.reported_tcb, product)
    for name, value in tcb.items():
        raw = _ext(vcek, _TCB_OIDS[name])
        if raw is None or _der_int(raw) != value:
            raise SnpError(f"VCEK {name} SPL does not match the report's reported_tcb")
    check_policy(report, product, policy)

    sig = report.raw[SIGNED_LEN:]
    r = int.from_bytes(sig[0:72], "little")
    s = int.from_bytes(sig[72:144], "little")
    vcek_key = vcek.public_key()
    if not isinstance(vcek_key, ec.EllipticCurvePublicKey):
        raise SnpError("report signature does not verify under the VCEK (its key is not EC)")
    try:
        vcek_key.verify(encode_dss_signature(r, s), report.raw[:SIGNED_LEN], ec.ECDSA(hashes.SHA384()))
    except (InvalidSignature, TypeError, AttributeError, ValueError):
        raise SnpError("report signature does not verify under the VCEK") from None
    if report.report_data != expected_report_data:
        raise SnpError("report_data does not match the value recomputed from our nonce")
    tcb_txt = " ".join(f"{k}={v}" for k, v in tcb.items())
    return SnpResult(product, report.measurement.hex(), tcb,
                     f"AMD {product}, VCEK chain to pinned ARK, CRL ok, signature ok, debug off, "
                     f"platform policy met, TCB {tcb_txt}")

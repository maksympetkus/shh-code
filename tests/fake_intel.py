"""A stand-in for Intel's SGX PKI, to show what dcap-qvl itself checks (no network).

Intel's keys are not ours, so a quote whose PCK certificate is revoked, or whose QE report does not match the QE
identity, cannot be had from Intel. This module builds the same structure under keys we hold: a root named
"Intel SGX Root CA", a PCK Platform CA and a TCB Signing certificate under it, a PCK leaf carrying the real quote's
SGX extension (so the real FMSPC and TCB levels apply), CRLs, and the real captured TCB info and QE identity signed
again with our TCB signing key. The real quote from tdx_fixtures is re-signed to match: a new attestation key,
the QE report's report_data bound to it, the QE report signed by our PCK leaf, the quote signed by the attestation
key. dcap-qvl is then asked with dcap.ROOT_CA_DER swapped for our root (dcap._local's root_der), the only change
from the production path. The baseline must pass (test_fake_intel_baseline_passes) for a rejection to mean
anything.
"""
from __future__ import annotations

import datetime
import hashlib
import struct

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature
from cryptography.x509.oid import NameOID

from shh_code.attestation import dcap
from tdx_fixtures import PCS_FIX, attestation

T0, T1 = datetime.datetime(2020, 1, 1), datetime.datetime(2040, 1, 1)
QE_REPORT = 636 + 128 + 6  # after the quote signature, the attestation key and the certification data header
# offsets inside the 384-byte QE report (an SGX report body)
QE_MRSIGNER, QE_ISVPRODID, QE_REPORT_DATA = 128, 256, 320


def _name(cn: str) -> x509.Name:
    return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn),
                      x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Intel Corporation"),
                      x509.NameAttribute(NameOID.LOCALITY_NAME, "Santa Clara"),
                      x509.NameAttribute(NameOID.STATE_OR_PROVINCE_NAME, "CA"),
                      x509.NameAttribute(NameOID.COUNTRY_NAME, "US")])


def _key() -> ec.EllipticCurvePrivateKey:
    return ec.generate_private_key(ec.SECP256R1())


def _raw_sig(key: ec.EllipticCurvePrivateKey, data: bytes) -> bytes:
    r, s = decode_dss_signature(key.sign(data, ec.ECDSA(hashes.SHA256())))
    return r.to_bytes(32, "big") + s.to_bytes(32, "big")


def pem(cert: x509.Certificate) -> str:
    return cert.public_bytes(serialization.Encoding.PEM).decode()


class FakeIntel:
    def __init__(self) -> None:
        self.raw = bytes.fromhex(attestation()["intel_quote"])
        self.root_key = _key()
        self.root = self.cert(_name("Intel SGX Root CA"), self.root_key, None, None, 1, ca=True)
        self.pck_ca_key = _key()
        self.pck_ca = self.cert(_name("Intel SGX PCK Platform CA"), self.pck_ca_key, self.root, self.root_key, 2,
                                ca=True)
        self.tcb_key = _key()
        self.tcb_signer = self.cert(_name("Intel SGX TCB Signing"), self.tcb_key, self.root, self.root_key, 3)
        self._pem_start = self.raw.index(b"-----BEGIN CERTIFICATE-----")
        real_leaf = x509.load_pem_x509_certificate(self.raw[self._pem_start:])
        self.leaf_key = _key()
        self.leaf = self.cert(real_leaf.subject, self.leaf_key, self.pck_ca, self.pck_ca_key, 0x5EED,
                              ext=real_leaf.extensions.get_extension_for_oid(dcap.SGX_EXTENSION).value)

    @property
    def root_der(self) -> bytes:
        return self.root.public_bytes(serialization.Encoding.DER)

    def cert(self, subject: x509.Name, key, issuer, issuer_key, serial: int, *, ca: bool = False, ext=None):
        signer = issuer_key or key
        b = (x509.CertificateBuilder().subject_name(subject).issuer_name(issuer.subject if issuer else subject)
             .public_key(key.public_key()).serial_number(serial).not_valid_before(T0).not_valid_after(T1)
             .add_extension(x509.BasicConstraints(ca=ca, path_length=None), critical=True)
             .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
             .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(signer.public_key()), critical=False)
             .add_extension(x509.KeyUsage(digital_signature=not ca, content_commitment=False, key_encipherment=False,
                                          data_encipherment=False, key_agreement=False, key_cert_sign=ca,
                                          crl_sign=ca, encipher_only=False, decipher_only=False), critical=True))
        if ext is not None:
            b = b.add_extension(ext, critical=False)
        return b.sign(signer, hashes.SHA256())

    def quote(self, qe_edit=None) -> bytes:
        """The real quote under our keys; qe_edit(bytearray) may change the QE report before it is signed."""
        raw, p = self.raw, self._pem_start
        att_key = _key()
        n = att_key.public_key().public_numbers()
        att = n.x.to_bytes(32, "big") + n.y.to_bytes(32, "big")
        q = bytearray(raw[:p])
        q[636 + 64:636 + 128] = att
        auth_pos = QE_REPORT + 384 + 64
        (auth_len,) = struct.unpack_from("<H", q, auth_pos)
        auth = bytes(q[auth_pos + 2:auth_pos + 2 + auth_len])
        qe = bytearray(q[QE_REPORT:QE_REPORT + 384])
        qe[QE_REPORT_DATA:] = hashlib.sha256(att + auth).digest() + bytes(32)
        if qe_edit is not None:
            qe_edit(qe)
        q[QE_REPORT:QE_REPORT + 384] = qe
        q[QE_REPORT + 384:QE_REPORT + 448] = _raw_sig(self.leaf_key, bytes(qe))
        chain = (pem(self.leaf) + pem(self.pck_ca) + pem(self.root)).encode()
        q += chain
        d = len(chain) - (len(raw) - p)
        for off in (p - 4, 766, 632):  # PCK chain size, QE certification data size, signature data size
            struct.pack_into("<I", q, off, struct.unpack_from("<I", raw, off)[0] + d)
        q[636:700] = _raw_sig(att_key, bytes(q[:632]))
        return bytes(q)

    def crl(self, issuer: x509.Certificate, key, revoked=()) -> bytes:
        b = (x509.CertificateRevocationListBuilder().issuer_name(issuer.subject).last_update(T0).next_update(T1)
             .add_extension(x509.CRLNumber(1), critical=False)
             .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(issuer.public_key()), critical=False))
        for serial in revoked:
            b = b.add_revoked_certificate(x509.RevokedCertificateBuilder().serial_number(serial)
                                          .revocation_date(T0).build())
        return b.sign(key, hashes.SHA256()).public_bytes(serialization.Encoding.DER)

    def signed(self, file: str, key, edit=None) -> tuple[str, str]:
        text = (PCS_FIX / file).read_text()
        inner = dcap._top_level_raw(text, "tcbInfo" if file.startswith("tcb") else "enclaveIdentity")
        assert inner is not None
        if edit is not None:
            inner = edit(inner)
        return inner, _raw_sig(key, inner.encode()).hex()

    def collateral(self, *, pck_revoked=(), root_revoked=(), qe_edit=None, qe_key=None, qe_chain=None) -> dict:
        tcb, tcb_sig = self.signed("tcb_90c06f000000.json", self.tcb_key)
        qe, qe_sig = self.signed("qe_identity.json", qe_key or self.tcb_key, qe_edit)
        chain = pem(self.tcb_signer) + pem(self.root)
        return {"pck_crl_issuer_chain": pem(self.pck_ca) + pem(self.root),
                "root_ca_crl": self.crl(self.root, self.root_key, root_revoked).hex(),
                "pck_crl": self.crl(self.pck_ca, self.pck_ca_key, pck_revoked).hex(),
                "tcb_info_issuer_chain": chain, "tcb_info": tcb, "tcb_info_signature": tcb_sig,
                "qe_identity_issuer_chain": chain if qe_chain is None else qe_chain, "qe_identity": qe,
                "qe_identity_signature": qe_sig}

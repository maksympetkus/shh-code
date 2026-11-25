"""Encrypted HTTP Body Protocol (EHBP), client side, following Tinfoil's SPEC.md.

Spec: https://github.com/tinfoilsh/encrypted-http-body-protocol/blob/main/SPEC.md
The constants and the response-key derivation mirror Tinfoil's MIT-licensed Python SDK
(tinfoil-ehbp 0.4.0, package `ehbp`); the code here is a smaller rewrite of it.

Request: a fresh HPKE base-mode context (DHKEM X25519 / HKDF-SHA256 / AES-256-GCM, info
"ehbp request") to the attested server key. The body is sent as frames
LEN(u32 big-endian) || HPKE-seal(chunk), at most 64 KiB of plaintext per frame, and the
encapsulated key goes in the Ehbp-Encapsulated-Key header.

Response: the server picks a 32-byte nonce (Ehbp-Response-Nonce header) and encrypts the body
with AES-256-GCM under keys derived from our request context:

    secret = HPKE-Export("ehbp response", 32)
    prk    = HKDF-Extract(salt = enc || response_nonce, secret)
    key    = HKDF-Expand(prk, "key", 32); base = HKDF-Expand(prk, "nonce", 12)
    nonce_i = base XOR i (big-endian, low 8 bytes), framed like the request.

Only someone holding the attested HPKE private key can derive `secret`, so every frame that opens
was produced by the attested enclave for this very request. Two gaps the protocol leaves open
are closed by the caller: EHBP has no end-of-body sentinel (a cut at a frame boundary looks like
a complete body), and HTTP headers and status are not authenticated.
"""
from __future__ import annotations

import struct

from cryptography.hazmat.primitives import hashes, hmac
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDFExpand
from pyhpke import AEADId, CipherSuite, KDFId, KEMId

ENCAPSULATED_KEY_HEADER = "Ehbp-Encapsulated-Key"
RESPONSE_NONCE_HEADER = "Ehbp-Response-Nonce"
REQUEST_INFO = b"ehbp request"
EXPORT_LABEL = b"ehbp response"
EXPORT_LENGTH = 32
ENC_LENGTH = 32
RESPONSE_NONCE_LENGTH = 32
REQUEST_FRAME_SIZE = 64 * 1024
MAX_RESPONSE_FRAME = 64 * 1024 * 1024


class EhbpError(Exception):
    """Any EHBP failure: bad key, bad framing, failed authentication. Always fatal."""


def suite() -> CipherSuite:
    return CipherSuite.new(KEMId.DHKEM_X25519_HKDF_SHA256, KDFId.HKDF_SHA256, AEADId.AES256_GCM)


def _frame(ciphertext: bytes) -> bytes:
    return struct.pack(">I", len(ciphertext)) + ciphertext


class RequestContext:
    """One encrypted request and the material needed to open its response."""

    def __init__(self, enc: bytes, body: bytes, exported_secret: bytes) -> None:
        self.enc = enc
        self.body = body
        self._secret = exported_secret

    def __repr__(self) -> str:  # never print key material
        return f"RequestContext(enc={self.enc.hex()[:8]}…, body={len(self.body)} bytes)"

    @property
    def headers(self) -> dict[str, str]:
        return {ENCAPSULATED_KEY_HEADER: self.enc.hex()}

    def response_decryptor(self, nonce_header: str | None) -> FrameDecryptor:
        """Validate the Ehbp-Response-Nonce header value and derive the response keys."""
        if nonce_header is None:
            raise EhbpError("response has no Ehbp-Response-Nonce header, so it is not EHBP-authenticated")
        value = nonce_header.strip()
        if len(value) != 2 * RESPONSE_NONCE_LENGTH or value != value.lower():
            raise EhbpError("Ehbp-Response-Nonce is not 64 lowercase hex characters")
        try:
            nonce = bytes.fromhex(value)
        except ValueError:
            raise EhbpError("Ehbp-Response-Nonce is not hex") from None
        return FrameDecryptor(*derive_response_keys(self._secret, self.enc, nonce))


def encrypt_request(server_public_key: bytes, plaintext: bytes) -> RequestContext:
    """Seal a non-empty request body to the server's X25519 HPKE key."""
    if len(server_public_key) != ENC_LENGTH:
        raise EhbpError(f"HPKE public key must be {ENC_LENGTH} bytes")
    if not plaintext:
        raise EhbpError("refusing to send a bodyless request: EHBP would leave the response unencrypted")
    s = suite()
    try:
        pk = s.kem.deserialize_public_key(server_public_key)
        enc, sender = s.create_sender_context(pk, info=REQUEST_INFO)
        secret = sender.export(EXPORT_LABEL, EXPORT_LENGTH)
        frames = [_frame(sender.seal(plaintext[i:i + REQUEST_FRAME_SIZE], b""))
                  for i in range(0, len(plaintext), REQUEST_FRAME_SIZE)]
    except Exception as e:  # noqa: BLE001 - pyhpke raises its own error types
        raise EhbpError(f"HPKE setup failed: {type(e).__name__}") from None
    return RequestContext(bytes(enc), b"".join(frames), bytes(secret))


def _hkdf_extract(salt: bytes, ikm: bytes) -> bytes:
    h = hmac.HMAC(salt, hashes.SHA256())
    h.update(ikm)
    return h.finalize()


def derive_response_keys(secret: bytes, enc: bytes, response_nonce: bytes) -> tuple[bytes, bytes]:
    if len(secret) != EXPORT_LENGTH or len(enc) != ENC_LENGTH or len(response_nonce) != RESPONSE_NONCE_LENGTH:
        raise EhbpError("bad response key derivation input lengths")
    prk = _hkdf_extract(enc + response_nonce, secret)
    key = HKDFExpand(hashes.SHA256(), 32, b"key").derive(prk)
    base = HKDFExpand(hashes.SHA256(), 12, b"nonce").derive(prk)
    return key, base


def chunk_nonce(base: bytes, seq: int) -> bytes:
    return base[:4] + (int.from_bytes(base[4:], "big") ^ seq).to_bytes(8, "big")


class FrameDecryptor:
    """Incremental, fail-closed decryption of a framed AES-256-GCM response body."""

    def __init__(self, key: bytes, nonce_base: bytes) -> None:
        self._aead = AESGCM(key)
        self._base = nonce_base
        self._buf = bytearray()
        self._seq = 0
        self._failed = False

    @property
    def frames(self) -> int:
        return self._seq

    def push(self, data: bytes) -> list[bytes]:
        if self._failed:
            raise EhbpError("response already failed authentication")
        self._buf += data
        out: list[bytes] = []
        while len(self._buf) >= 4:
            n = struct.unpack_from(">I", self._buf, 0)[0]
            if n == 0:  # empty write: skipped, does not advance the sequence (SPEC 4.3)
                del self._buf[:4]
                continue
            if n > MAX_RESPONSE_FRAME:
                self._failed = True
                raise EhbpError("response frame exceeds the 64 MiB limit")
            if len(self._buf) < 4 + n:
                break
            ct = bytes(self._buf[4:4 + n])
            del self._buf[:4 + n]
            try:
                out.append(self._aead.decrypt(chunk_nonce(self._base, self._seq), ct, b""))
            except Exception:  # noqa: BLE001 - InvalidTag; say nothing more specific
                self._failed = True
                raise EhbpError(f"response frame {self._seq} failed AEAD authentication") from None
            self._seq += 1
        return out

    def finish(self) -> None:
        if self._buf:
            self._failed = True
            raise EhbpError("response ended in the middle of an encrypted frame")


# ------------------------------------------------------------------ server side (tests only)

class ServerForTests:
    """The enclave's half of EHBP, used by the offline tests to produce genuine responses."""

    def __init__(self, seed: bytes | None = None) -> None:
        import os

        self._suite = suite()
        kp = self._suite.kem.derive_key_pair(seed or os.urandom(32))
        self._sk = kp.private_key
        self.public_key = kp.public_key.to_public_bytes()

    def open_request(self, enc_hex: str, body: bytes) -> tuple[bytes, bytes, bytes]:
        """Returns (plaintext, enc, exported_secret)."""
        enc = bytes.fromhex(enc_hex)
        recipient = self._suite.create_recipient_context(enc, self._sk, info=REQUEST_INFO)
        out, pos = [], 0
        while pos < len(body):
            n = struct.unpack_from(">I", body, pos)[0]
            out.append(recipient.open(body[pos + 4:pos + 4 + n], b""))
            pos += 4 + n
        return b"".join(out), enc, recipient.export(EXPORT_LABEL, EXPORT_LENGTH)

    @staticmethod
    def seal_response(enc: bytes, secret: bytes, chunks: list[bytes], response_nonce: bytes) -> bytes:
        key, base = derive_response_keys(secret, enc, response_nonce)
        aead = AESGCM(key)
        return b"".join(_frame(aead.encrypt(chunk_nonce(base, i), c, b"")) for i, c in enumerate(chunks))

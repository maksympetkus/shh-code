"""A loopback TLS lab for localfetch tests: a throwaway CA, an HTTPS server and a CONNECT proxy that can pass
through, refuse the CONNECT, or intercept TLS with its own CA and answer 403 (as the Docker sandbox proxy does).
Everything listens on 127.0.0.1 and lives only for one test."""
from __future__ import annotations

import datetime
import socket
import ssl
import threading
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

HOST = "www.fixture.test"


def _name(cn: str, org: str = "shh test") -> x509.Name:
    return x509.Name([x509.NameAttribute(NameOID.ORGANIZATION_NAME, org), x509.NameAttribute(NameOID.COMMON_NAME, cn)])


class CA:
    def __init__(self, cn: str, org: str = "shh test") -> None:
        self.key = ec.generate_private_key(ec.SECP256R1())
        now = datetime.datetime.now(datetime.UTC)
        self.name = _name(cn, org)
        self.cert = (x509.CertificateBuilder().subject_name(self.name).issuer_name(self.name)
                     .public_key(self.key.public_key()).serial_number(x509.random_serial_number())
                     .not_valid_before(now - datetime.timedelta(days=1)).not_valid_after(now + datetime.timedelta(days=2))
                     .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
                     .add_extension(x509.KeyUsage(digital_signature=True, key_cert_sign=True, crl_sign=True,
                                                  content_commitment=False, key_encipherment=False,
                                                  data_encipherment=False, key_agreement=False, encipher_only=False,
                                                  decipher_only=False), critical=True)
                     .sign(self.key, hashes.SHA256()))

    def pem(self) -> bytes:
        return self.cert.public_bytes(serialization.Encoding.PEM)

    def server_context(self, host: str, tmp: Path) -> ssl.SSLContext:
        key = ec.generate_private_key(ec.SECP256R1())
        now = datetime.datetime.now(datetime.UTC)
        cert = (x509.CertificateBuilder().subject_name(_name(host)).issuer_name(self.name)
                .public_key(key.public_key()).serial_number(x509.random_serial_number())
                .not_valid_before(now - datetime.timedelta(days=1)).not_valid_after(now + datetime.timedelta(days=1))
                .add_extension(x509.SubjectAlternativeName([x509.DNSName(host)]), critical=False)
                .sign(self.key, hashes.SHA256()))
        stem = tmp / f"{host}-{id(cert)}"
        crt, k = stem.with_suffix(".crt"), stem.with_suffix(".key")
        crt.write_bytes(cert.public_bytes(serialization.Encoding.PEM) + self.pem())
        k.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                        serialization.NoEncryption()))
        ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
        ctx.load_cert_chain(crt, k)
        return ctx


def _listener() -> socket.socket:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(8)
    s.settimeout(10)
    return s


def _read_head(conn) -> bytes:
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = conn.recv(4096)
        if not chunk:
            break
        data += chunk
    return data


class Server:
    """HTTPS on 127.0.0.1 answering every GET with a small text page."""

    def __init__(self, ctx: ssl.SSLContext, body: bytes = b"hello over tls") -> None:
        self.sock = _listener()
        self.port = self.sock.getsockname()[1]
        self.ctx, self.body = ctx, body
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self._one, args=(conn,), daemon=True).start()

    def _one(self, conn) -> None:
        try:
            with self.ctx.wrap_socket(conn, server_side=True) as tls:
                _read_head(tls)
                tls.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: %d\r\n"
                            b"Connection: close\r\n\r\n%s" % (len(self.body), self.body))
        except (OSError, ssl.SSLError):
            pass

    def close(self) -> None:
        self.sock.close()


class Proxy:
    """A CONNECT proxy. mode "pass" tunnels to the server, "refuse" answers 403 to the CONNECT, "intercept"
    accepts the CONNECT, terminates TLS with `intercept_ctx` and answers 403 with an explanation."""

    def __init__(self, target_port: int, mode: str = "pass", intercept_ctx: ssl.SSLContext | None = None) -> None:
        self.sock = _listener()
        self.port = self.sock.getsockname()[1]
        self.target_port, self.mode, self.intercept_ctx = target_port, mode, intercept_ctx
        self.connects: list[str] = []
        threading.Thread(target=self._run, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def _run(self) -> None:
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self._one, args=(conn,), daemon=True).start()

    def _one(self, conn) -> None:
        try:
            head = _read_head(conn).decode("latin-1")
            target = head.split(" ", 2)[1] if head.startswith("CONNECT ") else ""
            self.connects.append(target)
            if self.mode == "refuse":
                conn.sendall(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
                conn.close()
                return
            conn.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
            if self.mode == "intercept":
                assert self.intercept_ctx is not None
                with self.intercept_ctx.wrap_socket(conn, server_side=True) as tls:
                    _read_head(tls)
                    body = f"Approval required for {target}.\n\nReview and respond with:\n  sbx policy\n".encode()
                    tls.sendall(b"HTTP/1.1 403 Forbidden\r\nContent-Type: text/plain\r\nContent-Length: %d\r\n"
                                b"Connection: close\r\n\r\n%s" % (len(body), body))
                return
            up = socket.create_connection(("127.0.0.1", self.target_port), timeout=10)
            threading.Thread(target=_pipe, args=(up, conn), daemon=True).start()
            _pipe(conn, up)
        except (OSError, ssl.SSLError):
            pass

    def close(self) -> None:
        self.sock.close()


def _pipe(src, dst) -> None:
    try:
        while True:
            data = src.recv(65536)
            if not data:
                break
            dst.sendall(data)
    except OSError:
        pass
    finally:
        for s in (src, dst):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

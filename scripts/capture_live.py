"""Live egress capture for shh-code: does anything private leave the machine unsealed?

Run from the repo root with the project's interpreter, stdin from /dev/null:

    .venv/bin/python scripts/capture_live.py [model ...]        (default: glm-5-3 deepseek-v4-1-flash gemma4-31b)

The script monkeypatches the HTTP stack at the lowest practical points and then runs the CLI's own `main()`
in-process, once per model, in chat mode (`--no-web --no-memory --incognito`), with a one-line prompt that
carries a random marker string. It records, for every byte any library in the process sends:

  - ssl.SSLSocket.send/.write: the plaintext handed to the TLS layer, per TLS connection (SNI host);
  - socket.socket.send/.sendall: bytes written to plain sockets (behind an HTTP proxy that is the CONNECT line);
  - httpcore's SyncStream.write (what httpx hands its transport);
  - httpx.HTTPTransport.handle_request and urllib3's urlopen: method, host, path, header names, body shape.

Nothing captured is kept beyond the process and nothing sensitive is printed: the Authorization header and
other credential headers are dropped at capture, bodies and ciphertext are reduced to lengths and booleans,
and every secret the package has loaded (see shh_code.keyfile.loaded_secrets) is blanked from any text
this script prints. The script itself opens no key, salt or secret file; the CLI reads TINFOIL_API_KEY the way
it always does, and the websearch attestation at the end gets the key through the package's own loader.

What is asserted per run: the marker appears in no plaintext handed to TLS for any host, in no URL, header or
body any HTTP library recorded, and in no plain-socket write; apart from the attestation evidence posted to
NVIDIA's NRAS (and Phala, for TDX collateral), which carries only the nonce and hardware evidence, the only
requests with a body went to the attested enclave host and that body was EHBP framing (binary, not JSON); and
the model's reply came back verified.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import socket
import ssl
import sys
import threading
import time
from typing import Any

MODELS_DEFAULT = ("glm-5-3", "deepseek-v4-1-flash", "gemma4-31b")
MARKER = "MARKER-" + os.urandom(8).hex()
DROP_HEADERS = {"authorization", "proxy-authorization", "cookie", "x-api-key"}
CONNECT_RE = re.compile(rb"^CONNECT ([^ ]+) HTTP/1\.[01]", re.M)
# Attestation evidence that is posted as plaintext JSON by design and carries nothing of ours but the nonce:
# the GPU evidence to NVIDIA's NRAS and (TDX enclaves) the quote to Phala for Intel's DCAP collateral.
EVIDENCE_POSTS = {("nras.attestation.nvidia.com", "/v3/attest/gpu"),
                  ("cloud-api.phala.network", "/api/v1/attestations/verify")}
REQUEST_LINE_RE = re.compile(rb"^(GET|POST|PUT|HEAD|DELETE|PATCH|OPTIONS) ([^ ]+) HTTP/1\.[01]\r\n", re.M)


class Capture:
    """Everything recorded for one run; bytes are checked and then dropped."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.tls: dict[int, dict] = {}        # id(sock) -> {"host", "buf"}
        self.plain: dict[int, dict] = {}      # id(sock) -> {"peer", "buf"}
        self.sni: list[str] = []
        self.connects: list[str] = []
        self.httpcore_writes = 0
        self.httpcore_marker = False
        self.http: list[dict] = []           # httpx / urllib3 request records

    def tls_write(self, sock, data) -> None:
        with self.lock:
            rec = self.tls.setdefault(id(sock), {"host": getattr(sock, "server_hostname", None) or "?",
                                                 "buf": bytearray()})
            if len(rec["buf"]) < 8 << 20:
                rec["buf"] += bytes(data)

    def plain_write(self, sock, data) -> None:
        with self.lock:
            rec = self.plain.setdefault(id(sock), {"peer": None, "buf": bytearray()})
            if rec["peer"] is None:
                try:
                    rec["peer"] = "{}:{}".format(*sock.getpeername()[:2])
                except OSError:
                    rec["peer"] = "?"
            if len(rec["buf"]) < 1 << 20:
                rec["buf"] += bytes(data)

    def summary(self, marker: bytes) -> dict:
        with self.lock:
            tls_hosts: dict[str, dict] = {}
            for rec in self.tls.values():
                h = tls_hosts.setdefault(rec["host"], {"connections": 0, "plaintext_bytes": 0, "marker": False,
                                                       "messages_key": False, "requests": 0})
                buf = bytes(rec["buf"])
                h["connections"] += 1
                h["plaintext_bytes"] += len(buf)
                h["marker"] |= marker in buf
                h["messages_key"] |= b'"messages"' in buf
                h["requests"] += len(REQUEST_LINE_RE.findall(buf))
            connect_targets, plain_marker = [], False
            for rec in self.plain.values():
                buf = bytes(rec["buf"])
                connect_targets += [t.decode("ascii", "replace") for t in CONNECT_RE.findall(buf)]
                plain_marker |= marker in buf
            return {"tls_hosts": tls_hosts, "connect_targets": sorted(set(connect_targets)),
                    "plain_socket_marker": plain_marker,
                    "plain_socket_peers": sorted({r["peer"] for r in self.plain.values()}),
                    "sni": sorted(set(self.sni)), "tcp_connects": sorted(set(self.connects)),
                    "httpcore_writes": self.httpcore_writes, "httpcore_marker": self.httpcore_marker,
                    "http_requests": list(self.http)}


CAP = Capture()


def install_patches() -> None:
    import httpcore._backends.sync as hc_sync
    import httpx

    # --- TLS layer: plaintext handed to OpenSSL -------------------------------------------------
    orig_ssl_send, orig_ssl_write = ssl.SSLSocket.send, ssl.SSLSocket.write

    def ssl_send(self, data, flags=0):
        CAP.tls_write(self, data)
        return orig_ssl_send(self, data, flags)

    def ssl_write(self, data):
        CAP.tls_write(self, data)
        return orig_ssl_write(self, data)

    ssl.SSLSocket.send, ssl.SSLSocket.write = ssl_send, ssl_write  # sendall funnels into send

    orig_wrap = ssl.SSLContext.wrap_socket

    def wrap_socket(self, sock, *a, server_hostname=None, **k):
        with CAP.lock:
            CAP.sni.append(server_hostname or "?")
        return orig_wrap(self, sock, *a, server_hostname=server_hostname, **k)

    ssl.SSLContext.wrap_socket = wrap_socket

    # --- plain sockets: raw bytes (the CONNECT to the proxy, or cleartext if anything ever sent it) --------
    orig_sendall, orig_send, orig_connect = socket.socket.sendall, socket.socket.send, socket.socket.connect

    def sendall(self, data, *a):
        if not isinstance(self, ssl.SSLSocket):
            CAP.plain_write(self, data)
        return orig_sendall(self, data, *a)

    def send(self, data, *a):
        if not isinstance(self, ssl.SSLSocket):
            CAP.plain_write(self, data)
        return orig_send(self, data, *a)

    def connect(self, addr):
        with CAP.lock:
            CAP.connects.append("{}:{}".format(*addr[:2]) if isinstance(addr, tuple) else str(addr))
        return orig_connect(self, addr)

    socket.socket.sendall, socket.socket.send, socket.socket.connect = sendall, send, connect

    # --- httpcore stream writes (what httpx hands down, pinned client included) ----------------------
    orig_stream_write = hc_sync.SyncStream.write

    def stream_write(self, buffer, timeout=None):
        with CAP.lock:
            CAP.httpcore_writes += 1
            CAP.httpcore_marker |= MARKER.encode() in bytes(buffer)
        return orig_stream_write(self, buffer, timeout)

    hc_sync.SyncStream.write = stream_write

    # --- HTTP layer: httpx and urllib3 (sigstore/tuf use requests) ----------------------------------
    orig_handle = httpx.HTTPTransport.handle_request

    def handle_request(self, request):
        body = request.read()
        CAP.http.append(_http_record("httpx", request.method, request.url.host, request.url.path,
                                     str(request.url), request.headers.multi_items(), body))
        return orig_handle(self, request)

    httpx.HTTPTransport.handle_request = handle_request

    try:
        import urllib3.connectionpool as u3
    except ImportError:  # pragma: no cover
        return
    orig_urlopen = u3.HTTPConnectionPool.urlopen

    def urlopen(self, method, url, body=None, headers=None, *a, **k):
        data = body if isinstance(body, (bytes, bytearray)) else (body.encode() if isinstance(body, str) else b"")
        CAP.http.append(_http_record("urllib3", method, self.host, url.split("?")[0], f"https://{self.host}{url}",
                                     list((headers or {}).items()), data))
        return orig_urlopen(self, method, url, body, headers, *a, **k)

    u3.HTTPConnectionPool.urlopen = urlopen


def _http_record(lib, method, host, path, url, headers, body: bytes) -> dict:
    names = sorted({k.lower() for k, _ in headers})
    kept = {k.lower(): v for k, v in headers if k.lower() not in DROP_HEADERS and k.lower() in
            ("content-type", "accept", "accept-encoding", "user-agent", "ehbp-encapsulated-key")}
    if "ehbp-encapsulated-key" in kept:
        kept["ehbp-encapsulated-key"] = f"<{len(kept['ehbp-encapsulated-key'])} hex chars>"
    marker = MARKER.encode()
    return {"lib": lib, "method": method, "host": host, "path": path, "url_has_marker": marker in url.encode(),
            "header_has_marker": any(marker in f"{k}{v}".encode() for k, v in headers),
            "header_names": names, "headers_kept": kept, "body_len": len(body), "body_has_marker": marker in body,
            "body_has_messages_key": b'"messages"' in body,
            "body_looks_json": body[:1] in (b"{", b"["), "credential_header": "authorization" in names}


def scrub(text: str) -> str:
    """Blank every secret the package has loaded, so nothing this script prints can carry one."""
    try:
        from shh_code.keyfile import loaded_secrets
        secrets = sorted({s for s in loaded_secrets() if s}, key=len, reverse=True)
    except Exception:  # noqa: BLE001
        secrets = []
    for s in secrets:
        text = text.replace(s, "<redacted>")
    return text


def run_model(model: str) -> dict:
    from shh_code.cli import main

    Capture.__init__(CAP)  # start with an empty capture
    argv = ["chat", "-p", f"Reply with the word ok. {MARKER}", "--model", model, "--no-web", "--no-memory",
            "--incognito", "--output-format", "json", "--max-tokens", "64", "--effort", "off",
            "--no-animations", "--no-markdown"]
    out, err = io.StringIO(), io.StringIO()
    t0 = time.time()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(argv)
    elapsed = round(time.time() - t0, 1)
    try:
        result = json.loads(out.getvalue())
    except ValueError:
        result = {"result": "", "status": "no-json-output", "exit_code": code, "usage": {}, "verification": {}}
    summary = CAP.summary(MARKER.encode())
    with_body = [r for r in summary["http_requests"] if r["body_len"]]
    evidence = [r for r in with_body if (r["host"], r["path"]) in EVIDENCE_POSTS]
    other = [r for r in with_body if (r["host"], r["path"]) not in EVIDENCE_POSTS]
    enclave_hosts = {r["host"] for r in other}
    stderr_lines = [scrub(line) for line in err.getvalue().splitlines() if line.strip()]
    attested = [line for line in stderr_lines if "attested" in line.lower() or "✓" in line]
    return {
        "model": model, "exit_code": code, "status": result.get("status"), "elapsed_s": elapsed,
        "reply": scrub(str(result.get("result", "")))[:120],
        "reply_received": bool(str(result.get("result", "")).strip()) and result.get("exit_code", code) == 0,
        "usage": result.get("usage", {}), "verification": result.get("verification", {}),
        "hosts_sni": summary["sni"], "connect_targets": summary["connect_targets"],
        "tcp_connects": summary["tcp_connects"], "plain_socket_peers": summary["plain_socket_peers"],
        "tls_per_host": summary["tls_hosts"],
        "marker_in_tls_plaintext_any_host": any(h["marker"] for h in summary["tls_hosts"].values()),
        "messages_key_in_tls_plaintext_any_host": any(h["messages_key"] for h in summary["tls_hosts"].values()),
        "marker_in_plain_socket": summary["plain_socket_marker"],
        "marker_in_httpcore_writes": summary["httpcore_marker"], "httpcore_writes": summary["httpcore_writes"],
        "marker_in_any_url_header_or_body": any(r["url_has_marker"] or r["header_has_marker"] or r["body_has_marker"]
                                                for r in summary["http_requests"]),
        "http_requests_total": len(summary["http_requests"]),
        "http_hosts": sorted({r["host"] for r in summary["http_requests"]}),
        "requests_with_body": [{k: r[k] for k in ("lib", "host", "path", "body_len", "body_looks_json",
                                                   "body_has_messages_key", "headers_kept")} for r in with_body],
        "evidence_posts": [f"{r['host']}{r['path']} ({r['body_len']} bytes JSON)" for r in evidence],
        "body_only_to_enclave": bool(other) and all(
            r["path"] == "/v1/chat/completions" and not r["body_looks_json"]
            and "ehbp-encapsulated-key" in r["headers_kept"]
            and not r["body_has_messages_key"] for r in other),
        "enclave_hosts_with_body": sorted(enclave_hosts),
        "credential_header_hosts": sorted({r["host"] for r in summary["http_requests"] if r["credential_header"]}),
        "stderr_tail": stderr_lines[-12:] if code != 0 else attested[-6:],
    }


def attest_websearch() -> dict:
    from shh_code.keyfile import TINFOIL_KEY_NAME, load_api_key
    from shh_code.web.tinfoil_ws import WebsearchEnclave

    Capture.__init__(CAP)  # start with an empty capture
    enclave = WebsearchEnclave(load_api_key(TINFOIL_KEY_NAME), incognito=True)
    try:
        s = enclave.verify()
        out = {"attested": True, "host": s.host, "repo": s.repo, "tag": s.tag, "platform": s.platform,
               "measurement": s.measurement[:32] + "…", "tls_fingerprint": s.tls_fingerprint[:16] + "…", "ehbp": s.ehbp,
               "checks": [scrub(n)[:160] for n in s.notes]}
    except Exception as e:  # noqa: BLE001
        out = {"attested": False, "error": scrub(f"{type(e).__name__}: {e}")[:400],
               "checks": [f"[{'ok' if c.ok else 'FAIL'}] {c.name}: {scrub(c.detail)[:160]}" for c in enclave.checks]}
    finally:
        enclave.close()
    summary = CAP.summary(MARKER.encode())
    out["hosts_sni"] = summary["sni"]
    out["http_hosts"] = sorted({r["host"] for r in summary["http_requests"]})
    return out


def main(argv: list[str]) -> int:
    models = argv or list(MODELS_DEFAULT)
    install_patches()
    report: dict[str, Any] = {"marker_length": len(MARKER), "runs": [], "websearch": None}
    for m in models:
        try:
            report["runs"].append(run_model(m))
        except Exception as e:  # noqa: BLE001
            report["runs"].append({"model": m, "exit_code": -1, "status": "exception",
                                   "error": scrub(f"{type(e).__name__}: {e}")[:400]})
    report["websearch"] = attest_websearch()
    text = json.dumps(report, indent=1, ensure_ascii=False)
    print(scrub(text))
    ok = all(r.get("reply_received") and not r.get("marker_in_tls_plaintext_any_host")
             and not r.get("marker_in_any_url_header_or_body") and not r.get("marker_in_plain_socket")
             and r.get("body_only_to_enclave") for r in report["runs"]) and report["websearch"]["attested"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""Live check that the per-install cache_salt scopes Tinfoil's prefix cache. Not part of the test suite.

Run: .venv/bin/python scripts/cache_check.py [model]   (default glm-5-3)

Attests the model enclave with the package's own TinfoilBackend, then sends three small requests that
share a long random system prompt (well over 2K tokens, fresh each run so nothing is cached beforehand):

  1. salt A, first turn                -> cold, cached_tokens should be 0
  2. salt A, second turn of that chat  -> the system prompt and first turn should be served from cache
  3. salt B, the first turn again      -> a different salt must not see A's cache, so ~0

Only token counts are printed: never the API key, the salts or the cache secret. The salts here are
random throwaways, not the install's own salt.
"""
from __future__ import annotations

import random
import secrets
import sys

from shh_code.backends.tinfoil import TinfoilBackend
from shh_code.keyfile import TINFOIL_KEY_NAME, load_api_key

WORDS = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa "
         "quebec romeo sierra tango").split()


def long_prefix() -> str:
    r = random.Random(secrets.token_bytes(16))  # noqa: S311 - filler text, not a secret
    notes = " ".join(r.choice(WORDS) + str(r.randint(0, 999)) for _ in range(1600))
    return "You are a terse assistant. Reference notes, not relevant to the question:\n" + notes


def send(backend: TinfoilBackend, messages: list[dict]) -> tuple[str, dict]:
    text = "".join(e.text for e in backend.chat_stream(messages, max_tokens=16, temperature=0) if e.kind == "content")
    v = backend.last_verification()
    if v is None or not (v.signature_ok and v.byte_binding_ok):
        sys.exit("response did not verify")
    return text, backend.last_usage or {}


def counts(usage: dict) -> str:
    details = usage.get("prompt_tokens_details") or {}
    return f"prompt_tokens={usage.get('prompt_tokens')} cached_tokens={details.get('cached_tokens')}"


def main() -> None:
    model = sys.argv[1] if len(sys.argv) > 1 else "glm-5-3"
    salt_a, salt_b = secrets.token_hex(32), secrets.token_hex(32)
    backend = TinfoilBackend(load_api_key(TINFOIL_KEY_NAME), cache_salt=salt_a)
    try:
        if not backend.attest(model).ok:
            sys.exit("attestation failed")
        first = [{"role": "system", "content": long_prefix()}, {"role": "user", "content": "Reply with just: ok"}]

        reply, usage = send(backend, first)
        print(f"1 salt A, turn 1: {counts(usage)}")

        second = first + [{"role": "assistant", "content": reply or "ok"},
                          {"role": "user", "content": "Once more, reply with just: ok"}]
        _, usage = send(backend, second)
        print(f"2 salt A, turn 2: {counts(usage)}")

        backend._cache_salt = salt_b  # same attested session, different salt (a script, not an API)
        _, usage = send(backend, first)
        print(f"3 salt B, turn 1: {counts(usage)}")
    finally:
        backend.close()


if __name__ == "__main__":
    main()

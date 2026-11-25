"""The public SearXNG pool: a random healthy instance from searx.space, for local search with no SearXNG of
your own.

The list
  https://searx.space/data/instances.json, the instance list searx.space publishes (refreshed there several
  times a day). Fetching it sends no query: only this machine's IP address and the fixed User-Agent reach
  searx.space. It is cached in the state directory (~/.shh/state/searx-instances.json, written atomically,
  0600) for CACHE_TTL; a damaged or unreadable cache counts as missing. --incognito keeps it in memory only.
  --sealed and --no-web never get here: there is no local search to run.

The filter (parse defensively: a missing or odd field never raises, it only keeps an instance out)
  - an https:// URL whose host is not .onion, and network_type "normal" when the field is there;
  - working at searx.space's last check: http.status_code 200 with no http.error, and a version;
  - TLS grade A+, A or A- (tls.grade, from cryptcheck);
  - uptime over the last week at least MIN_UPTIME percent (uptime.uptimeWeek, else uptimeMonth); an
    instance with no uptime data is left out;
  - no analytics detected (analytics is not true);
  - searches mostly working at the last check: timing.search.success_percentage at least MIN_SEARCH_SUCCESS
    when present, and the median search time at most MAX_SEARCH_SECONDS when present.

The pick
  One instance per session, at random among the survivors (random.SystemRandom). Unless web.searxng_rotate is
  true, survivors that answered real searches in earlier sessions (GOOD_FILE in the state directory, 0600, the
  last MAX_GOOD of them; never written with --incognito) are preferred: rotating spreads your queries over more
  operators, sticking means one operator sees more of them but fewer new hosts are contacted. Before its first
  use the pick is probed with a real search for a fixed, harmless word (PROBE_QUERY) in format=json, since many
  instances switch JSON off or rate-limit it; this happens before the user is asked, so the question can name
  the host that will see the query, and the probe itself carries nothing of the user's. A failed probe (or a
  later failed search) marks the instance failed for the session and the next one is tried, up to MAX_TRIES
  per search. When none is left the pool is exhausted for that search (webtools falls back to DuckDuckGo in
  web.local_search auto, and says so plainly for an explicit searxng choice).

A firewall in the way
  A probe the proxy or firewall refuses (kind NETWORK_POLICY) stops the search's tries at once: rolling on
  would only reach more hosts the same firewall refuses. The instance is not marked failed but kept as the
  session's waiting instance, which the next search tries first, so allowing that one host (in an sbx sandbox,
  `sbx policy allow network <host>`) and /web searxng retry is all it takes. /web searxng next drops it.
"""
from __future__ import annotations

import contextlib
import json
import os
import random
import secrets
import threading
import time
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from .. import jsondepth
from .types import NETWORK_POLICY, WebError

INSTANCES_URL = "https://searx.space/data/instances.json"
INSTANCES_HOST = "searx.space"
CACHE_FILE = "searx-instances.json"
GOOD_FILE = "searx-good.json"  # public instances that answered real searches, preferred unless rotating
GOOD_VERSION = 1
MAX_GOOD = 8
CACHE_VERSION = 1  # bump when the filter changes, so an older cached survivor list is not reused
CACHE_TTL = 24 * 3600.0
MAX_LIST_BYTES = 16_000_000  # the real file is a few MB (it carries engine statistics too)
LIST_TIMEOUT = 20.0    # per connect or read
LIST_DEADLINE = 60.0   # the whole list download, so a slow drip ends too
PROBE_TIMEOUT = 10.0
MAX_TRIES = 5          # instances tried (probes and failed searches together) per search
LIST_RETRY = 600.0     # seconds before a failed list fetch is tried again in the same session

GOOD_TLS = frozenset({"A+", "A", "A-"})
MIN_UPTIME = 95.0          # percent, over the last week
MIN_SEARCH_SUCCESS = 80.0  # percent of searx.space's test searches that worked at its last check
MAX_SEARCH_SECONDS = 3.0   # median time of those searches
PROBE_QUERY = "weather"


class PoolExhausted(WebError):
    """No public SearXNG instance is usable for this search (the list could not be had, nothing passed the
    filter, or every instance tried failed)."""

    def __init__(self, message: str, *, kind: str = "no public searxng instance") -> None:
        super().__init__(message, kind=kind)


def blocked_text(host: str, *, again: bool = False) -> str:
    """What to tell the user when the firewall refused the public instance `host`."""
    still = "still blocks" if again else "blocked"
    return (f"the firewall {still} the public SearXNG instance {host}. To use it, allow it (in an sbx sandbox: "
            f"`sbx policy allow network {host}`) and run `/web searxng retry`. Or `/web searxng next` for another.")


class PoolBlocked(PoolExhausted):
    """The proxy or firewall refused the instance `base`: the pool stops there and keeps it as the waiting one."""

    def __init__(self, base: str, detail: str = "", *, again: bool = False) -> None:
        super().__init__(blocked_text(host_of(base), again=again), kind=NETWORK_POLICY)
        self.base, self.detail = base, detail


def _num(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _dict(value) -> dict:
    return value if isinstance(value, dict) else {}


def _median_seconds(search: dict) -> float | None:
    timing = _dict(search.get("all"))
    for key in ("median", "value", "mean"):
        v = _num(timing.get(key))
        if v is not None:
            return v
    return None


def acceptable(url, info) -> bool:
    """Whether one instances.json entry passes the filter (see the module docstring)."""
    if not isinstance(url, str) or not isinstance(info, dict):
        return False
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
    except ValueError:
        return False
    if parts.scheme != "https" or not host or host.endswith(".onion") or parts.username or parts.password:
        return False
    network_type = info.get("network_type", "normal")
    if not isinstance(network_type, str) or network_type != "normal":
        return False
    http = _dict(info.get("http"))
    if http.get("status_code") != 200 or http.get("error") or not info.get("version"):
        return False
    grade = _dict(info.get("tls")).get("grade")
    if not isinstance(grade, str) or grade not in GOOD_TLS:  # type first: a list or dict is unhashable
        return False
    uptime = _dict(info.get("uptime"))
    up = _num(uptime.get("uptimeWeek"))
    if up is None:
        up = _num(uptime.get("uptimeMonth"))
    if up is None or up < MIN_UPTIME:
        return False
    if info.get("analytics") is True:
        return False
    search = _dict(_dict(info.get("timing")).get("search"))
    success = _num(search.get("success_percentage"))
    if success is not None and success < MIN_SEARCH_SUCCESS:
        return False
    median = _median_seconds(search)
    return not (median is not None and median > MAX_SEARCH_SECONDS)


def parse_instances(data) -> list[str]:
    """The base URLs (ending in /) of the instances in a parsed instances.json that pass the filter, sorted."""
    instances = data.get("instances") if isinstance(data, dict) else None
    if not isinstance(instances, dict):
        raise WebError("the searx.space instance list has an unexpected shape", kind="remote error")
    out = set()
    for url, info in instances.items():
        try:
            ok = acceptable(url, info)
        except Exception:  # noqa: BLE001 - an entry odd in a way the filter did not foresee is left out, never raised
            ok = False
        if ok:
            out.add(url if url.endswith("/") else url + "/")
    return sorted(out)


def host_of(url: str) -> str:
    try:
        return urlsplit(url).hostname or url
    except ValueError:
        return url


class SearxPool:
    """The session's public SearXNG pool (see the module docstring). Thread-safe; sub-agents share it.

    `cache_path`: where the survivor list is cached (None: memory only, for --incognito). `http_factory`
    makes the httpx client for the list fetch and the probes; `clock` and `rng` are test seams."""

    def __init__(self, *, cache_path: Path | None, http_factory: Callable[[], httpx.Client] | None = None,
                 clock: Callable[[], float] = time.time, rng: random.Random | None = None,
                 probe: Callable[[httpx.Client, str], None] | None = None, good_path: Path | None = None,
                 rotate: bool = False) -> None:
        """`good_path`: the remembered good instances (None: none are read or written, for --incognito);
        `rotate`: web.searxng_rotate, never prefer them."""
        self.cache_path = cache_path
        self.good_path = good_path
        self.rotate = rotate
        self.http_factory = http_factory
        self.clock = clock
        self.rng = rng or random.SystemRandom()
        self._probe_fn = probe
        self._lock = threading.RLock()
        self._memory: tuple[float, list[str]] | None = None  # (fetched at, survivors)
        self._list_failed_at: float | None = None
        self.failed: set[str] = set()    # instances that failed this session
        self.skipped: set[str] = set()   # instances re-rolled away from (/web searxng next)
        self.current: str | None = None  # the probed pick in use
        self.waiting: str | None = None  # refused by the firewall: tried first by the next search
        self.last_tried: str | None = None  # the last instance probed or searched, for /web searxng retry|keep

    # ------------------------------------------------------------ the list

    def _client(self) -> httpx.Client:
        if self.http_factory is not None:
            return self.http_factory()
        return httpx.Client(timeout=LIST_TIMEOUT, follow_redirects=False)

    def _read_cache(self) -> tuple[float, list[str]] | None:
        if self.cache_path is None:
            return None
        try:
            raw = jsondepth.loads(self.cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            return None  # missing or damaged: fetched again (and overwritten)
        if not isinstance(raw, dict) or raw.get("version") != CACHE_VERSION:
            return None
        at, urls = _num(raw.get("fetched_at")), raw.get("instances")
        if at is None or not isinstance(urls, list) or not all(isinstance(u, str) for u in urls):
            return None
        return at, [u for u in urls if acceptable_base(u)]

    def _write_cache(self, at: float, urls: list[str]) -> None:
        if self.cache_path is None:
            return
        _write_private(self.cache_path, {"version": CACHE_VERSION, "fetched_at": at, "instances": urls})

    def _fresh(self, entry: tuple[float, list[str]] | None) -> bool:
        if entry is None:
            return False
        age = self.clock() - entry[0]
        return 0 <= age < CACHE_TTL  # a time in the future (clock moved back) counts as stale

    def _fetch_list(self) -> list[str]:
        from .localfetch import policy_refusal, proxy_refused, read_capped

        headers = {"User-Agent": _user_agent(), "Accept": "application/json", "Accept-Encoding": "identity"}
        deadline = time.monotonic() + LIST_DEADLINE
        try:
            with self._client() as http, http.stream("GET", INSTANCES_URL, headers=headers,
                                                     timeout=LIST_TIMEOUT) as r:
                blocked = policy_refusal(r, deadline=deadline)
                if blocked is not None:
                    raise blocked
                if r.status_code != 200:
                    raise WebError(f"searx.space returned HTTP {r.status_code}", kind=f"http status {r.status_code}")
                # raw and capped by its decoded size (gzip sent anyway is inflated under the cap)
                body = read_capped(r, MAX_LIST_BYTES, deadline=deadline, what="the searx.space instance list")
        except httpx.TimeoutException:
            raise WebError("searx.space timed out", kind="timeout") from None
        except httpx.ProxyError as e:
            raise proxy_refused(INSTANCES_URL, e) from None
        except (httpx.HTTPError, httpx.StreamError) as e:
            raise WebError(f"network error talking to searx.space ({type(e).__name__})",
                           kind="network error") from None
        try:
            data = jsondepth.loads(body)
        except (ValueError, RecursionError):
            raise WebError("searx.space did not return JSON", kind="remote error") from None
        return parse_instances(data)

    def instances(self) -> list[str]:
        """The survivors: from memory, else the cache if under a day old, else fetched (and cached). Raises
        WebError when they cannot be had."""
        with self._lock:
            if self._fresh(self._memory):
                return list(self._memory[1])  # type: ignore[index]
            cached = self._read_cache()
            if self._fresh(cached):
                self._memory = cached
                return list(cached[1])  # type: ignore[index]
            now = self.clock()
            if self._list_failed_at is not None and 0 <= now - self._list_failed_at < LIST_RETRY:
                raise WebError("the searx.space instance list could not be fetched a moment ago",
                               kind="network error")
            try:
                urls = self._fetch_list()
            except Exception as e:
                self._list_failed_at = now
                if isinstance(e, WebError):
                    raise
                raise WebError(f"the searx.space instance list could not be read ({type(e).__name__})",
                               kind="remote error") from None
            self._list_failed_at = None
            self._memory = (now, urls)
            self._write_cache(now, urls)
            return list(urls)

    # ------------------------------------------------------------ the pick

    def _probe(self, base: str) -> None:
        """A real format=json search for PROBE_QUERY on `base`; raises WebError when it does not work."""
        from .localsearch import probe_searxng

        probe = self._probe_fn or probe_searxng
        with self._client() as http:
            probe(http, base)

    def _try(self, base: str) -> WebError | None:
        """Probe `base`; the error, or None when it answered (it is then the current pick)."""
        self.last_tried = base
        try:
            self._probe(base)
        except Exception as e:  # noqa: BLE001 - any failed probe (WebError or a malformed reply) is a failure
            return e if isinstance(e, WebError) else WebError(f"malformed reply ({type(e).__name__})")
        self.current = base
        return None

    def pick(self, *, tell: Callable[[str], None] | None = None) -> str:
        """The instance to use: the current pick, the waiting one if it answers now, or a newly probed one
        (remembered good ones first unless rotating). Raises PoolBlocked when the firewall refuses the one
        tried (it becomes the waiting one), PoolExhausted after MAX_TRIES failed probes, or when there is no
        instance left (or no list)."""
        with self._lock:
            if self.current is not None and self.current not in self.failed:
                return self.current
            self.current = None
            if self.waiting is not None:
                base = self.waiting
                err = self._try(base)
                if err is None:
                    self.waiting = None
                    return base
                if err.kind == NETWORK_POLICY:
                    raise PoolBlocked(base, str(err), again=True)
                self.waiting = None
                self.failed.add(base)
                if tell is not None:
                    tell(f"public SearXNG instance {host_of(base)} did not answer a test search ({err}); "
                         "trying another")
            try:
                candidates = self.instances()
            except Exception as e:  # noqa: BLE001 - always PoolExhausted, so auto falls back to DuckDuckGo
                if isinstance(e, WebError) and e.kind == NETWORK_POLICY:  # the pool was never reached
                    raise PoolExhausted(f"the public SearXNG pool could not be reached: {e}",
                                        kind=NETWORK_POLICY) from None
                detail = e if isinstance(e, WebError) else f"the instance list could not be read ({type(e).__name__})"
                raise PoolExhausted(f"no public SearXNG instance: {detail}") from None
            if not candidates:
                raise PoolExhausted("no public SearXNG instance passed the health filter")
            good = set() if self.rotate else set(self.remembered())
            for _ in range(MAX_TRIES):
                left = [u for u in candidates if u not in self.failed and u not in self.skipped]
                if not left and self.skipped:  # every one re-rolled away from: start over on those
                    self.skipped.clear()
                    left = [u for u in candidates if u not in self.failed]
                if not left:
                    break
                base = self.rng.choice([u for u in left if u in good] or left)
                err = self._try(base)
                if err is None:
                    return base
                if err.kind == NETWORK_POLICY:  # more random hosts would meet the same firewall: stop here
                    self.waiting = base
                    raise PoolBlocked(base, str(err))
                self.failed.add(base)
                if tell is not None:
                    tell(f"public SearXNG instance {host_of(base)} did not answer a test search ({err}); "
                         "trying another")
            remaining = len([u for u in candidates if u not in self.failed])
            raise PoolExhausted("no public SearXNG instance answered a test search"
                                + (f" ({remaining} untried left for later searches)" if remaining else ""))

    def blocked(self, base: str) -> None:
        """A search on `base` was refused by the firewall: it becomes the waiting instance (not failed)."""
        with self._lock:
            self.waiting, self.last_tried = base, base
            if self.current == base:
                self.current = None

    def retry(self, base: str | None = None) -> tuple[str, WebError | None]:
        """/web searxng retry: clear the failed or waiting state of `base` (default: the waiting, current or
        last tried instance) and probe it now. Returns (the instance, the error or None); on success it is the
        current pick, refused by the firewall again it stays waiting, otherwise it is failed again. Raises
        ValueError when there is nothing to retry."""
        with self._lock:
            base = base or self.waiting or self.current or self.last_tried
            if base is None:
                raise ValueError("no public SearXNG instance has been tried in this session yet; the next local "
                                 "search picks one")
            self.failed.discard(base)
            self.skipped.discard(base)
            self.waiting = None
            if self.current == base:
                self.current = None
            err = self._try(base)
            if err is not None:
                if err.kind == NETWORK_POLICY:
                    self.waiting = base
                else:
                    self.failed.add(base)
            return base, err

    def candidate(self) -> str | None:
        """The instance /web searxng keep would save: the current pick, else the waiting or last tried one."""
        with self._lock:
            return self.current or self.waiting or self.last_tried

    def known(self, url: str) -> bool:
        """Whether `url` is a public instance as far as is known without network access: on the instance list
        (in memory or cached, of any age) or remembered as good."""
        base = url if url.endswith("/") else url + "/"
        host = host_of(base)
        with self._lock:
            listed = list(self._memory[1]) if self._memory else []
            cached = self._read_cache()
            if cached:
                listed += cached[1]
            listed += self.remembered()
        return any(u == base or host_of(u) == host for u in listed)

    def list_known(self) -> bool:
        """Whether the public instance list is at hand without network access (in memory, or cached at any
        age): if it is not, known() cannot say that a URL is not a public instance."""
        with self._lock:
            return self._memory is not None or self._read_cache() is not None

    # ------------------------------------------------------------ remembered good instances

    def remembered(self) -> list[str]:
        """The public instances that answered real searches before, most recent first ([] when none, unreadable
        or incognito)."""
        if self.good_path is None:
            return []
        try:
            raw = jsondepth.loads(self.good_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            return []
        urls = raw.get("instances") if isinstance(raw, dict) and raw.get("version") == GOOD_VERSION else None
        if not isinstance(urls, list):
            return []
        return [u for u in urls if isinstance(u, str) and acceptable_base(u)][:MAX_GOOD]

    def remember(self, base: str) -> None:
        """`base` answered a real search: keep it at the front of the remembered list (no-op when incognito)."""
        if self.good_path is None or not acceptable_base(base):
            return
        with self._lock:
            old = self.remembered()
            urls = ([base] + [u for u in old if u != base])[:MAX_GOOD]
            if urls != old:
                _write_private(self.good_path, {"version": GOOD_VERSION, "instances": urls})

    def mark_failed(self, base: str) -> None:
        with self._lock:
            self.failed.add(base)
            if self.current == base:
                self.current = None

    def reroll(self) -> str | None:
        """/web searxng next: drop the current pick or the waiting one (neither is marked failed); the next
        search picks another.
        Returns the host dropped, or None if there was no pick."""
        with self._lock:
            old = self.current or self.waiting
            self.current = self.waiting = None
            if old is not None:
                self.skipped.add(old)
            return host_of(old) if old else None

    def reset(self) -> None:
        """/web searxng auto: forget the pick, the waiting instance and the failures of this session (the cached
        list and the remembered good instances stay)."""
        with self._lock:
            self.current, self.waiting, self._list_failed_at = None, None, None
            self.failed.clear()
            self.skipped.clear()


def acceptable_base(url: str) -> bool:
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    host = (parts.hostname or "").lower()
    return parts.scheme == "https" and bool(host) and not host.endswith(".onion")


def _write_private(path: Path, data: dict) -> None:
    """Write `data` as JSON to `path` atomically, 0600. A failure is ignored: both files are only preferences
    (a failed write costs a fetch, or a random pick, next time)."""
    from ..paths import make_private_dir

    tmp = path.parent / f".{path.name}.{secrets.token_hex(6)}.tmp"
    try:
        make_private_dir(path.parent)
        fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0), 0o600)
        try:
            os.write(fd, json.dumps(data, indent=1).encode() + b"\n")
        finally:
            os.close(fd)
        os.replace(tmp, path)
    except OSError:
        with contextlib.suppress(OSError):
            os.unlink(tmp)


def _user_agent() -> str:
    from .localfetch import USER_AGENT

    return USER_AGENT

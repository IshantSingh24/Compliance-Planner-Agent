"""Exact-match LRU+TTL response cache with single-flight coalescing."""

import asyncio
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import hashlib
import json
import re
import time
from typing import Generic, TypeVar

T = TypeVar("T")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_scenario(scenario: str) -> str:
    return _WHITESPACE_RE.sub(" ", scenario).strip()


def fingerprint(components: dict) -> str:
    """Compute a deterministic digest of pipeline configuration inputs."""
    return hashlib.sha256(json.dumps(components, sort_keys=True, default=str).encode()).hexdigest()[:16]


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    coalesced: int = 0


class ResponseCache(Generic[T]):
    def __init__(self, max_entries: int = 512, ttl_s: float = 86_400.0) -> None:
        self.max_entries = max_entries
        self.ttl_s = ttl_s
        self.stats = CacheStats()
        self._store: OrderedDict[str, tuple[float, T]] = OrderedDict()
        self._pending: dict[str, asyncio.Future[T]] = {}

    @property
    def enabled(self) -> bool:
        return self.max_entries > 0 and self.ttl_s > 0

    def key(self, scenario: str, config_fingerprint: str) -> str:
        return hashlib.sha256(f"{config_fingerprint}\n{normalize_scenario(scenario)}".encode()).hexdigest()

    def get(self, cache_key: str) -> T | None:
        entry = self._store.get(cache_key)
        if entry is None:
            return None
        created_at, payload = entry
        if time.monotonic() - created_at > self.ttl_s:
            del self._store[cache_key]
            return None
        self._store.move_to_end(cache_key)
        return payload

    def put(self, cache_key: str, payload: T) -> None:
        self._store[cache_key] = (time.monotonic(), payload)
        self._store.move_to_end(cache_key)
        while len(self._store) > self.max_entries:
            self._store.popitem(last=False)

    async def get_or_compute(
        self, cache_key: str, compute: Callable[[], Awaitable[T]], rerun_on: tuple[type[Exception], ...] = ()
    ) -> tuple[T, bool]:
        """Return `(value, cache_hit)` while deduplicating concurrent identical computations."""
        if not self.enabled:
            return await compute(), False
        if (cached_val := self.get(cache_key)) is not None:
            self.stats.hits += 1
            return cached_val, True
        if (inflight := self._pending.get(cache_key)) is not None:
            self.stats.coalesced += 1
            try:
                return await asyncio.shield(inflight), True
            except asyncio.CancelledError:
                current = asyncio.current_task()
                if current is not None and current.cancelling():
                    raise
            except rerun_on:
                pass
            return await compute(), False

        self.stats.misses += 1
        fut: asyncio.Future[T] = asyncio.get_running_loop().create_future()
        self._pending[cache_key] = fut
        try:
            result = await compute()
        except BaseException as exc:
            fut.set_exception(exc)
            fut.exception()
            raise
        else:
            self.put(cache_key, result)
            fut.set_result(result)
            return result, False
        finally:
            self._pending.pop(cache_key, None)

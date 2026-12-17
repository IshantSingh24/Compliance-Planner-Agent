"""Exact 60-second sliding-window rate limiting for per-model requests and tokens."""

import asyncio
from collections import deque
import time

WINDOW_S = 60.0


class TokenLimitExceeded(ValueError):
    """Raised when a single request's estimated tokens exceed a model's per-minute cap."""


class _WindowSlot:
    __slots__ = ("at", "amount")

    def __init__(self, at: float, amount: float) -> None:
        self.at = at
        self.amount = amount


class SlidingWindowLimiter:
    def __init__(
        self,
        limit_per_minute: float,
        clock=time.monotonic,
        sleep=asyncio.sleep,
        window_s: float = WINDOW_S,
    ) -> None:
        if limit_per_minute <= 0:
            raise ValueError("limit_per_minute must be > 0")
        self.limit = float(limit_per_minute)
        self.window_s = window_s
        self._clock = clock
        self._sleep = sleep
        self._entries: deque[_WindowSlot] = deque()
        self._lock = asyncio.Lock()

    def _expire(self, now: float) -> float:
        while self._entries and self._entries[0].at <= now - self.window_s:
            self._entries.popleft()
        return sum(entry.amount for entry in self._entries)

    def _wait_for(self, amount: float, now: float) -> float:
        """Seconds until `amount` fits inside the active window (caller holds `_lock`)."""
        used = self._expire(now)
        if used + amount <= self.limit:
            return 0.0
        deficit, released = used + amount - self.limit, 0.0
        for entry in self._entries:
            released += entry.amount
            if released >= deficit:
                return max(entry.at + self.window_s - now, 1e-3)
        return self.window_s * (1 + (deficit - released) / self.limit)

    def _book(self, amount: float, now: float) -> _WindowSlot:
        slot = _WindowSlot(now, amount)
        self._entries.append(slot)
        return slot

    async def take(self, amount: float) -> _WindowSlot:
        needed = float(amount)
        if needed > self.limit:
            raise TokenLimitExceeded(f"request quota ({needed:.0f}) exceeds per-minute limit ({self.limit:.0f})")
        async with self._lock:
            while (delay := self._wait_for(needed, self._clock())) > 0:
                await self._sleep(delay)
            return self._book(needed, self._clock())

    def adjust(self, slot: _WindowSlot, actual: float) -> None:
        """Update an earlier reservation with actual measured usage."""
        slot.amount = max(0.0, float(actual))

    def used(self) -> float:
        return self._expire(self._clock())


class ModelLimiter:
    """Admits request count and token quota together at the exact dispatch instant."""

    def __init__(
        self,
        requests_per_minute: int,
        tokens_per_minute: int,
        clock=time.monotonic,
        sleep=asyncio.sleep,
        window_s: float = WINDOW_S,
    ) -> None:
        self.requests = SlidingWindowLimiter(requests_per_minute, clock=clock, sleep=sleep, window_s=window_s)
        self.tokens = SlidingWindowLimiter(tokens_per_minute, clock=clock, sleep=sleep, window_s=window_s)
        self._clock = clock
        self._sleep = sleep
        self._lock = asyncio.Lock()
        self._queued_requests = 0
        self._queued_tokens = 0.0

    def estimated_wait(self, estimated_tokens: int) -> float:
        needed = float(estimated_tokens)
        if needed > self.tokens.limit:
            return float("inf")
        now = self._clock()
        return max(
            self.requests._wait_for(self._queued_requests + 1, now),
            self.tokens._wait_for(self._queued_tokens + needed, now),
        )

    async def acquire(self, estimated_tokens: int) -> _WindowSlot:
        needed = float(estimated_tokens)
        if needed > self.tokens.limit:
            raise TokenLimitExceeded(
                f"estimated tokens ({int(needed)}) exceed model tokens_per_minute limit ({int(self.tokens.limit)})"
            )
        self._queued_requests += 1
        self._queued_tokens += needed
        try:
            async with self._lock:
                while True:
                    now = self._clock()
                    delay = max(self.requests._wait_for(1, now), self.tokens._wait_for(needed, now))
                    if delay <= 0:
                        self.requests._book(1, now)
                        return self.tokens._book(needed, now)
                    await self._sleep(delay)
        finally:
            self._queued_requests -= 1
            self._queued_tokens -= needed

    def settle(self, token_slot: _WindowSlot, actual_tokens: int) -> None:
        self.tokens.adjust(token_slot, actual_tokens)

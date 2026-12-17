"""Unified model gateway: cost reservation, rate limiting, retries, timeouts, and fallback chains."""

import asyncio
from collections import deque
from dataclasses import dataclass, replace
import logging
import os
import random
import time

from compliance_agent.providers.limiter import ModelLimiter, TokenLimitExceeded
from compliance_agent.providers.meter import CostMeter, RequestBudget
from compliance_agent.providers.registry import ModelSpec
from compliance_agent.providers.transport import (
    LLMClient,
    LLMError,
    LLMProviderError,
    LLMRateLimited,
    LLMRequestError,
    LLMResponse,
    LLMResponseError,
    LLMTimeout,
)

logger = logging.getLogger(__name__)

RETRYABLE = (LLMRateLimited, LLMProviderError, LLMTimeout, LLMResponseError)
CHARS_PER_TOKEN_WORST_CASE = 3.0


class NoModelAvailable(LLMRequestError):
    """Raised when every model in a step chain lacks usable credentials."""


def estimate_tokens(text: str) -> int:
    return int(len(text) / CHARS_PER_TOKEN_WORST_CASE) + 16


@dataclass(frozen=True)
class CallRecord:
    step: str
    model_id: str
    started: float
    outcome: str
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 2
    base_delay_s: float = 1.0
    max_delay_s: float = 30.0
    rate_limit_max_wait_s: float = 5.0


class AllModelsRateLimited(LLMRateLimited):
    """Raised when no model in the chain can clear its rate limit before the request deadline."""


class ModelRouter:
    def __init__(
        self,
        models: dict[str, ModelSpec],
        chains: dict[str, list[str]],
        client: LLMClient,
        meter: CostMeter | None = None,
        policy: RetryPolicy = RetryPolicy(),
        sleep=asyncio.sleep,
        jitter=random.random,
    ) -> None:
        missing = {model_id for chain in chains.values() for model_id in chain} - set(models)
        if missing:
            raise ValueError(f"model chain references unknown model ids: {sorted(missing)}")
        self.models = models
        self.chains = chains
        self.client = client
        self.meter = meter or CostMeter()
        self.policy = policy
        self.limiters = {m.id: ModelLimiter(m.requests_per_minute, m.tokens_per_minute) for m in models.values()}
        self._sleep = sleep
        self._jitter = jitter
        self._input_overhead: dict[str, int] = {m: 0 for m in models}
        self.overruns = 0
        self.records: deque[CallRecord] = deque(maxlen=10_000)
        self.diverted: dict[str, int] = {m: 0 for m in models}

    @staticmethod
    def usable(spec: ModelSpec) -> bool:
        return not spec.api_key_env or bool(os.getenv(spec.api_key_env))

    def chain(self, step: str) -> list[ModelSpec]:
        if step not in self.chains:
            raise ValueError(f"no models configured for step {step!r}")
        return [self.models[mid] for mid in self.chains[step]]

    def _backoff_delay(self, exc: LLMError, attempt: int) -> float:
        retry_after = getattr(exc, "retry_after", None)
        if retry_after is not None:
            return min(float(retry_after), self.policy.max_delay_s)
        backoff = self.policy.base_delay_s * (2**attempt)
        return min(backoff, self.policy.max_delay_s) + self._jitter() * self.policy.base_delay_s

    async def complete(
        self,
        step: str,
        system: str,
        user: str,
        max_tokens: int,
        budget: RequestBudget,
        skip: set[str] = frozenset(),
    ) -> LLMResponse:
        candidates = [spec for spec in self.chain(step) if self.usable(spec) and spec.id not in skip]
        if not candidates:
            missing_vars = list(dict.fromkeys(spec.api_key_env for spec in self.chain(step)))
            raise NoModelAvailable(f"step {step!r}: no usable model; set one of the env vars {missing_vars}")

        base_in_tokens = estimate_tokens(system) + estimate_tokens(user)
        ordered = self._order_by_capacity(step, candidates, base_in_tokens, max_tokens, budget)
        last_err: LLMError | None = None
        for idx, spec in enumerate(ordered):
            limiter = self.limiters[spec.id]
            has_backup = idx < len(ordered) - 1
            for attempt in range(self.policy.max_retries + 1):
                if self._remaining_time(budget) == 0.0:
                    raise LLMTimeout(f"step {step!r}: request deadline passed") from last_err
                est_in = base_in_tokens + self._input_overhead[spec.id]
                est_total = est_in + max_tokens
                if est_total > spec.tokens_per_minute:
                    last_err = LLMRequestError(
                        f"{spec.id}: estimated tokens ({est_total}) exceed tokens_per_minute ({spec.tokens_per_minute})"
                    )
                    self.records.append(CallRecord(step, spec.id, time.monotonic(), "TokenLimitExceeded"))
                    break
                reservation = await self.meter.reserve(budget, spec.cost_usd(est_in, max_tokens))
                token_slot = None
                dispatched_at = None
                try:
                    try:
                        token_slot = await asyncio.wait_for(limiter.acquire(est_total), self._remaining_time(budget))
                    except TokenLimitExceeded as exc:
                        await self.meter.settle(budget, reservation, 0.0)
                        last_err = LLMRequestError(f"{spec.id}: {exc}")
                        self.records.append(CallRecord(step, spec.id, time.monotonic(), "TokenLimitExceeded"))
                        break
                    except asyncio.TimeoutError:
                        await self.meter.settle(budget, reservation, 0.0)
                        last_err = AllModelsRateLimited(f"{spec.id}: rate limit wait would pass the request deadline")
                        break
                    dispatched_at = time.monotonic()
                    resp = await self.client.complete(
                        self._bounded_spec(spec, budget, idx == 0 and has_backup),
                        system,
                        user,
                        max_tokens=max_tokens,
                    )
                except RETRYABLE as exc:
                    self.records.append(CallRecord(step, spec.id, dispatched_at or time.monotonic(), type(exc).__name__))
                    billed = dispatched_at is not None and isinstance(exc, (LLMTimeout, LLMResponseError))
                    charge = 0.0
                    if billed:
                        charge = spec.cost_usd(est_in, 0) if isinstance(exc, LLMTimeout) else reservation.amount_usd
                    await self.meter.settle(budget, reservation, charge)
                    if token_slot is not None:
                        limiter.settle(token_slot, est_in + max_tokens if billed else 0)
                    last_err = exc
                    logger.warning(
                        "%s: %s attempt %d failed after %.0fs: %s",
                        step,
                        spec.id,
                        attempt + 1,
                        time.monotonic() - dispatched_at if dispatched_at else 0.0,
                        type(exc).__name__,
                    )
                    if isinstance(exc, LLMTimeout) and has_backup:
                        break
                    if attempt < self.policy.max_retries:
                        await self._sleep(self._backoff_delay(exc, attempt))
                        continue
                    break
                except LLMRequestError as exc:
                    self.records.append(CallRecord(step, spec.id, dispatched_at or time.monotonic(), type(exc).__name__))
                    await self.meter.settle(budget, reservation, 0.0)
                    if token_slot is not None:
                        limiter.settle(token_slot, 0)
                    last_err = exc
                    break
                except BaseException:
                    await self.meter.settle(
                        budget, reservation, reservation.amount_usd if dispatched_at is not None else 0.0
                    )
                    if token_slot is not None:
                        limiter.settle(token_slot, est_in + max_tokens if dispatched_at is not None else 0)
                    raise
                if resp.cost_usd > reservation.amount_usd + 1e-12:
                    self.overruns += 1
                if resp.input_tokens > est_in:
                    overhead = resp.input_tokens - base_in_tokens
                    self._input_overhead[spec.id] = max(self._input_overhead[spec.id], int(overhead * 1.1) + 1)
                await self.meter.settle(budget, reservation, resp.cost_usd, resp.input_tokens, resp.output_tokens)
                limiter.settle(token_slot, resp.input_tokens + resp.output_tokens)
                budget.calls.append((step, spec.id))
                budget.cost_by_step[step] = budget.cost_by_step.get(step, 0.0) + resp.cost_usd
                self.records.append(CallRecord(step, spec.id, dispatched_at, "ok", resp.input_tokens, resp.output_tokens))
                return resp
        assert last_err is not None
        raise last_err

    def worst_call_usd(self, step: str, input_tokens: int, max_tokens: int, whole_chain: bool = False) -> float:
        """Compute upper-bound reservation USD for `step` across primary or entire fallback chain."""
        chain = [spec for spec in self.chain(step) if self.usable(spec)] or self.chain(step)
        return max(
            spec.cost_usd(input_tokens + self._input_overhead[spec.id], max_tokens)
            for spec in (chain if whole_chain else chain[:1])
        )

    def _bounded_spec(self, spec: ModelSpec, budget: RequestBudget, split_half: bool) -> ModelSpec:
        remaining = self._remaining_time(budget)
        if remaining is None:
            return spec
        cap_s = remaining / 2 if split_half else remaining
        return replace(spec, timeout_s=max(1.0, cap_s)) if cap_s < spec.timeout_s else spec

    def _remaining_time(self, budget: RequestBudget) -> float | None:
        return None if budget.deadline is None else max(0.0, budget.deadline - time.monotonic())

    def _order_by_capacity(
        self,
        step: str,
        chain: list[ModelSpec],
        base_in_tokens: int,
        max_tokens: int,
        budget: RequestBudget,
    ) -> list[ModelSpec]:
        fitting = [
            spec
            for spec in chain
            if base_in_tokens + self._input_overhead[spec.id] + max_tokens <= spec.tokens_per_minute
        ]
        if not fitting:
            min_needed = min(base_in_tokens + self._input_overhead[spec.id] + max_tokens for spec in chain)
            caps = {spec.id: spec.tokens_per_minute for spec in chain}
            raise LLMRequestError(
                f"step {step!r}: request (~{min_needed} tokens) exceeds tokens_per_minute on all usable models ({caps})"
            )
        waits = {
            spec.id: self.limiters[spec.id].estimated_wait(base_in_tokens + self._input_overhead[spec.id] + max_tokens)
            for spec in fitting
        }
        ready = [spec for spec in fitting if waits[spec.id] <= self.policy.rate_limit_max_wait_s]
        queued = sorted((spec for spec in fitting if spec not in ready), key=lambda item: waits[item.id])
        if ready:
            for spec in fitting:
                if spec in ready:
                    break
                self.diverted[spec.id] += 1
        remaining = self._remaining_time(budget)
        if not ready and remaining is not None and waits[queued[0].id] > remaining:
            raise AllModelsRateLimited(
                f"step {step!r}: every model is at its rate limit; the soonest frees up in "
                f"{waits[queued[0].id]:.0f}s, after the request deadline",
                retry_after=waits[queued[0].id],
            )
        return ready + queued

"""Atomic reserve-then-settle cost accounting across concurrent requests."""

import asyncio
from dataclasses import dataclass, field
import logging

logger = logging.getLogger(__name__)


class BudgetExceeded(Exception):
    pass


class RequestCapExceeded(BudgetExceeded):
    """Raised when a single request's own spending cap blocks a call."""


RAISE_CAP_HINT = (
    "Send a higher max_cost_usd, or raise DEFAULT_MAX_COST_USD and PER_REQUEST_CAP_USD "
    "(left unset, they are sized from the configured models' prices)."
)


@dataclass
class RequestBudget:
    cap_usd: float
    spent_usd: float = 0.0
    reserved_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    calls: list[tuple[str, str]] = field(default_factory=list)
    cost_by_step: dict[str, float] = field(default_factory=dict)
    deadline: float | None = None


@dataclass
class Reservation:
    amount_usd: float
    settled: bool = False


class CostMeter:
    def __init__(self, total_budget_usd: float = float("inf")) -> None:
        self.total_budget_usd = total_budget_usd
        self.spent_usd = 0.0
        self.reserved_usd = 0.0
        self.input_tokens = 0
        self.output_tokens = 0
        self._lock = asyncio.Lock()

    @property
    def remaining_usd(self) -> float:
        return self.total_budget_usd - self.spent_usd - self.reserved_usd

    async def reserve(self, budget: RequestBudget, max_cost_usd: float) -> Reservation:
        async with self._lock:
            if self.spent_usd + self.reserved_usd + max_cost_usd > self.total_budget_usd:
                logger.warning(
                    "total budget $%.4f would be exceeded (spent $%.4f, reserved $%.4f, call up to $%.4f)",
                    self.total_budget_usd,
                    self.spent_usd,
                    self.reserved_usd,
                    max_cost_usd,
                )
                raise BudgetExceeded("the service's total LLM budget is used up")
            if budget.spent_usd + budget.reserved_usd + max_cost_usd > budget.cap_usd:
                raise RequestCapExceeded(
                    f"this request's cost cap (${budget.cap_usd:.4f}) is too low for the configured models: the next "
                    f"model call may cost up to ${max_cost_usd:.4f} and ${budget.spent_usd:.4f} is already spent. {RAISE_CAP_HINT}"
                )
            self.reserved_usd += max_cost_usd
            budget.reserved_usd += max_cost_usd
            return Reservation(max_cost_usd)

    async def settle(
        self,
        budget: RequestBudget,
        reservation: Reservation,
        cost_usd: float,
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> None:
        """Finalize a reservation with actual observed cost and token usage."""
        async with self._lock:
            if reservation.settled:
                return
            reservation.settled = True
            self.reserved_usd -= reservation.amount_usd
            budget.reserved_usd -= reservation.amount_usd
            self.spent_usd += cost_usd
            budget.spent_usd += cost_usd
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens
            budget.input_tokens += input_tokens
            budget.output_tokens += output_tokens

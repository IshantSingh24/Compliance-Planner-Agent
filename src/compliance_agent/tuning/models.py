from dataclasses import dataclass

from compliance_agent.providers import ModelSpec

_EST_INPUT_TOKENS = 10_000
_EST_OUTPUT_TOKENS = 3_000


@dataclass(frozen=True)
class TrialResult:
    stage: str
    steps: dict[str, str]
    quality: float
    accuracy: float
    hallucination_rate: float
    cost_per_answer_usd: float
    p50_ms: int
    p95_ms: int
    scenarios_run: int
    search_cost_usd: float
    passed: bool
    cap_refusals: int = 0

    def combo_key(self) -> tuple[str, str, str]:
        return (self.steps["decompose"], self.steps["plan"], self.steps["verify"])


@dataclass(frozen=True)
class OptimizeOutcome:
    selected_steps: dict[str, str]
    fallbacks: dict[str, list[str]]
    winner: TrialResult | None
    met_min_quality: bool
    total_search_cost_usd: float
    budget_exhausted: bool
    trials: list[TrialResult]


def blended_cost(spec: ModelSpec) -> float:
    return spec.cost_usd(_EST_INPUT_TOKENS, _EST_OUTPUT_TOKENS)


def rank_passing_key(trial: TrialResult) -> tuple[float, int, float]:
    return (trial.cost_per_answer_usd, trial.p95_ms, -trial.quality)


def rank_best_effort_key(trial: TrialResult) -> tuple[bool, float, float, int]:
    return (trial.cap_refusals > 0, -trial.quality, trial.cost_per_answer_usd, trial.p95_ms)

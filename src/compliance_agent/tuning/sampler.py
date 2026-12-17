from compliance_agent.agent import STEPS
from compliance_agent.benchmark import EvalScenario
from compliance_agent.tuning.models import TrialResult


def select_pilot_scenarios(scenarios: list[EvalScenario], sample_size: int) -> list[EvalScenario]:
    pool = [sc for sc in scenarios if "holdout" not in sc.tags] or list(scenarios)
    if sample_size <= 0 or len(pool) <= sample_size:
        return pool

    by_tag: dict[str, list[EvalScenario]] = {}
    for sc in pool:
        tag = sc.tags[0] if sc.tags else "general"
        by_tag.setdefault(tag, []).append(sc)

    picked: list[EvalScenario] = []
    seen_ids: set[str] = set()
    buckets = list(by_tag.values())
    idx = 0
    while len(picked) < sample_size and any(buckets):
        bucket = buckets[idx % len(buckets)]
        if bucket:
            item = bucket.pop(0)
            if item.id not in seen_ids:
                picked.append(item)
                seen_ids.add(item.id)
        else:
            buckets.pop(idx % len(buckets))
            continue
        idx += 1
    return picked


def build_fallbacks(
    selected: dict[str, str], ordered_ids: list[str], trials: list[TrialResult]
) -> dict[str, list[str]]:
    best_quality: dict[tuple[str, str], float] = {}
    for trial in trials:
        for step, mid in trial.steps.items():
            best_quality[(step, mid)] = max(best_quality.get((step, mid), -1.0), trial.quality)

    cost_rank = {mid: i for i, mid in enumerate(ordered_ids)}
    chains: dict[str, list[str]] = {}
    for step in STEPS:
        primary = selected[step]
        others = [m for m in ordered_ids if m != primary]

        def rank_key(mid: str) -> tuple[int, float, int]:
            q = best_quality.get((step, mid))
            if q is None:
                return (1, 0.0, cost_rank[mid])  # untested models precede models tested and proven weak
            if q >= 0.5:
                return (0, -q, cost_rank[mid])  # tested good models first, highest quality first
            return (2, -q, cost_rank[mid])  # tested failing/poor models last

        others.sort(key=rank_key)
        chains[step] = others
    return chains

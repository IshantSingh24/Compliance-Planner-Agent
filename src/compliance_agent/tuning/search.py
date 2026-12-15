from collections.abc import Awaitable, Callable

from compliance_agent.agent import STEPS, ComplianceAgent
from compliance_agent.benchmark import EvalScenario, evaluate_end_to_end
from compliance_agent.manifest import RuleManifest
from compliance_agent.providers import LLMClient, ModelSpec
from compliance_agent.providers.meter import BudgetExceeded, CostMeter
from compliance_agent.providers.router import ModelRouter, RetryPolicy
from compliance_agent.store import PassageStore
from compliance_agent.tuning.models import (
    OptimizeOutcome,
    TrialResult,
    blended_cost,
    rank_best_effort_key,
    rank_passing_key,
)
from compliance_agent.tuning.reports import to_trial
from compliance_agent.tuning.sampler import build_fallbacks, select_pilot_scenarios


async def optimize_models(
    *,
    models: list[ModelSpec],
    judge: ModelSpec,
    scenarios: list[EvalScenario],
    min_quality: float,
    budget_usd: float,
    evaluate_fn: Callable[[dict[str, str], list[EvalScenario], str], Awaitable[TrialResult]] | None = None,
    index: PassageStore | None = None,
    manifest: RuleManifest | None = None,
    llm: LLMClient | None = None,
    policy: RetryPolicy = RetryPolicy(),
    request_timeout_s: float = 300.0,
    request_cap: Callable[[ComplianceAgent], float] | None = None,
    sample_size: int = 6,
    concurrency: int = 4,
    exclude_ids: set[str] | None = None,
    on_trial: Callable[[TrialResult], None] | None = None,
) -> OptimizeOutcome:
    if budget_usd <= 0:
        raise ValueError(f"budget_usd must be > 0, got {budget_usd}")
    if not 0.0 <= min_quality <= 1.0:
        raise ValueError(f"min_quality must be in [0, 1], got {min_quality}")
    scenarios = [sc for sc in scenarios if "holdout" not in sc.tags]
    if not scenarios:
        raise ValueError("no non-holdout scenarios to tune on")

    excluded = set(exclude_ids or ())
    candidates = [m for m in models if ModelRouter.usable(m) and m.id not in excluded]
    if not candidates:
        raise ValueError("no usable candidate models found (check API keys and --exclude)")

    ordered = sorted(candidates, key=lambda m: (blended_cost(m), candidates.index(m)))
    ordered_ids = [m.id for m in ordered]
    model_map = {m.id: m for m in models}
    meter = CostMeter(total_budget_usd=budget_usd)

    async def _default_eval(steps: dict[str, str], subset: list[EvalScenario], stage: str) -> TrialResult:
        assert index is not None and manifest is not None and llm is not None
        chains = {s: [steps[s]] for s in STEPS}
        router = ModelRouter(model_map, chains, llm, meter, policy)
        agent = ComplianceAgent(index, manifest, router, cache=None, request_timeout_s=request_timeout_s, answer_checks=True)
        spent_before = meter.spent_usd
        report = await evaluate_end_to_end(
            agent,
            llm,
            judge,
            manifest,
            subset,
            max_cost_usd=request_cap(agent) if request_cap else budget_usd,
            concurrency=concurrency,
            meter=meter,
            stop_on_budget=True,
        )
        return to_trial(stage, steps, report, min_quality, meter.spent_usd - spent_before)

    runner = evaluate_fn or _default_eval
    pilot = select_pilot_scenarios(scenarios, sample_size)
    use_pilot = sample_size > 0 and len(pilot) < len(scenarios)

    trials: list[TrialResult] = []
    seen: dict[tuple[str, tuple[str, str, str]], TrialResult] = {}
    budget_exhausted = False

    async def run_trial(steps: dict[str, str], subset: list[EvalScenario], stage: str) -> TrialResult | None:
        nonlocal budget_exhausted
        key = (stage, (steps["decompose"], steps["plan"], steps["verify"]))
        if key in seen:
            return seen[key]
        if meter.remaining_usd <= 0:
            budget_exhausted = True
            return None
        try:
            res = await runner(dict(steps), subset, stage)
        except BudgetExceeded:
            budget_exhausted = True
            return None
        seen[key] = res
        trials.append(res)
        if on_trial:
            on_trial(res)
        return res

    search_subset = pilot if use_pilot else scenarios
    search_stage = "pilot" if use_pilot else "full"

    cheapest_id = ordered_ids[0]
    base_combo = {"decompose": cheapest_id, "plan": cheapest_id, "verify": cheapest_id}
    base_res = await run_trial(base_combo, search_subset, search_stage)

    if base_res is not None and not base_res.passed and len(ordered_ids) > 1 and not budget_exhausted:
        lo, hi = 1, len(ordered_ids) - 1
        while lo <= hi and not budget_exhausted:
            mid = (lo + hi) // 2
            cand = {"decompose": cheapest_id, "plan": ordered_ids[mid], "verify": cheapest_id}
            res = await run_trial(cand, search_subset, search_stage)
            if res is None:
                break
            if res.passed:
                hi = mid - 1
            else:
                lo = mid + 1

        passing_plan_idxs = [
            ordered_ids.index(t.steps["plan"])
            for t in trials
            if t.stage == search_stage and t.passed and t.steps["decompose"] == cheapest_id and t.steps["verify"] == cheapest_id
        ]
        if passing_plan_idxs and not budget_exhausted:
            best_idx = min(passing_plan_idxs)
            for idx in range(1, best_idx):
                if budget_exhausted:
                    break
                await run_trial({"decompose": cheapest_id, "plan": ordered_ids[idx], "verify": cheapest_id}, search_subset, search_stage)

    stage_trials = [t for t in trials if t.stage == search_stage]
    passing_stage = [t for t in stage_trials if t.passed]
    anchor = (
        min(passing_stage, key=rank_passing_key)
        if passing_stage
        else (min(stage_trials, key=rank_best_effort_key) if stage_trials else None)
    )

    if anchor is not None and not anchor.passed and not budget_exhausted:
        for step in ("decompose", "verify"):
            cur_idx = ordered_ids.index(anchor.steps[step])
            for idx in range(cur_idx + 1, len(ordered_ids)):
                if budget_exhausted:
                    break
                cand = dict(anchor.steps)
                cand[step] = ordered_ids[idx]
                res = await run_trial(cand, search_subset, search_stage)
                if res is not None and res.passed:
                    anchor = res
                    break

    if use_pilot and not budget_exhausted:
        pilot_trials = [t for t in trials if t.stage == "pilot"]
        pilot_passing = sorted((t for t in pilot_trials if t.passed), key=rank_passing_key)
        confirmed = False
        if pilot_passing:
            for cand in pilot_passing:
                if budget_exhausted:
                    break
                full_res = await run_trial(cand.steps, scenarios, "full")
                if full_res is not None and full_res.passed:
                    confirmed = True
                    break
        elif pilot_trials:
            for cand in sorted(pilot_trials, key=rank_best_effort_key)[:2]:
                if budget_exhausted:
                    break
                full_res = await run_trial(cand.steps, scenarios, "full")
                if full_res is not None and full_res.passed:
                    confirmed = True
                    break

        if not confirmed and not budget_exhausted:
            full_so_far = [t for t in trials if t.stage == "full"]
            best_full = min(full_so_far, key=rank_best_effort_key) if full_so_far else None
            if best_full is not None:
                pilot_best_plan = max(
                    (t.quality for t in pilot_trials if t.steps["plan"] == best_full.steps["plan"]),
                    default=best_full.quality,
                )
                poor_plan_models = {
                    t.steps["plan"]
                    for t in pilot_trials
                    if t.steps["plan"] != best_full.steps["plan"] and t.quality < pilot_best_plan * 0.5
                }
                for step in ("plan", "decompose", "verify"):
                    cur_idx = ordered_ids.index(best_full.steps[step])
                    for idx in range(cur_idx + 1, len(ordered_ids)):
                        if budget_exhausted:
                            break
                        if step == "plan" and ordered_ids[idx] in poor_plan_models:
                            continue
                        cand_steps = dict(best_full.steps)
                        cand_steps[step] = ordered_ids[idx]
                        full_res = await run_trial(cand_steps, scenarios, "full")
                        if full_res is not None and full_res.passed:
                            confirmed = True
                            break
                    if confirmed or budget_exhausted:
                        break

    full_trials = [t for t in trials if t.stage == "full"]
    full_passing = [t for t in full_trials if t.passed]
    pilot_passing_only = [t for t in trials if t.passed and t.stage != "full"]

    if full_passing:
        winner: TrialResult | None = min(full_passing, key=rank_passing_key)
    elif full_trials:
        winner = min(full_trials, key=rank_best_effort_key)
    elif pilot_passing_only:
        winner = min(pilot_passing_only, key=rank_passing_key)
    elif trials:
        winner = min(trials, key=rank_best_effort_key)
    else:
        winner = None

    selected_steps = dict(winner.steps) if winner else dict(base_combo)
    fallbacks = build_fallbacks(selected_steps, ordered_ids, trials)
    return OptimizeOutcome(
        selected_steps=selected_steps,
        fallbacks=fallbacks,
        winner=winner,
        met_min_quality=bool(winner and winner.passed and winner.stage == "full"),
        total_search_cost_usd=round(meter.spent_usd, 6),
        budget_exhausted=budget_exhausted,
        trials=trials,
    )

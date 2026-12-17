"""Command line entrypoint: `python -m compliance_agent.cli <subcommand>`."""

import argparse
import asyncio
from collections import Counter
import hashlib
import json
import logging
import os
import pathlib
import sys
import time

from compliance_agent.agent import dump_result
from compliance_agent.ingest import PassageEmbedder
from compliance_agent.manifest import load_manifest
from compliance_agent.providers import LLMClient, ModelSpec, load_models_config
from compliance_agent.providers.router import ModelRouter
from compliance_agent.runtime import build_agent, effective_cap, retry_policy
from compliance_agent.settings import load_settings
from compliance_agent.store import PassageStore, build_store


def resolve_judge(arg: str | None, model_ids: list[str], models_path: pathlib.Path) -> str:
    judge_id = arg or os.getenv("JUDGE_MODEL_ID")
    if not judge_id:
        raise SystemExit("no judge model: set JUDGE_MODEL_ID or pass --judge <model id from models.yaml>")
    if judge_id not in model_ids:
        raise SystemExit(f"judge model {judge_id!r} is not in {models_path} ({sorted(model_ids)})")
    return judge_id


def resolve_usable_judge(arg: str | None, models: list[ModelSpec], models_path: pathlib.Path) -> str:
    """Resolve an explicitly requested judge or auto-pick the strongest usable model."""
    by_id = {m.id: m for m in models}
    usable = [m for m in models if ModelRouter.usable(m)]
    if not usable:
        needed = list(dict.fromkeys(m.api_key_env for m in models if m.api_key_env))
        raise SystemExit(f"no usable models in {models_path}; set an API key env var ({needed})")
    if arg:
        if arg not in by_id:
            raise SystemExit(f"judge model {arg!r} is not in {models_path} ({sorted(by_id)})")
        if not ModelRouter.usable(by_id[arg]):
            raise SystemExit(f"judge model {arg!r} has no API key set in env var {by_id[arg].api_key_env!r}")
        return arg
    env_id = os.getenv("JUDGE_MODEL_ID")
    if env_id and env_id in by_id and ModelRouter.usable(by_id[env_id]):
        return env_id
    picked = max(usable, key=lambda m: (m.price_input_per_m + m.price_output_per_m, -models.index(m)))
    logging.getLogger(__name__).info(
        "auto-selected usable judge model %r (JUDGE_MODEL_ID=%r unavailable)", picked.id, env_id
    )
    return picked.id


def cmd_ingest(args: argparse.Namespace) -> None:
    cfg = load_settings()
    manifest = load_manifest(cfg.manifest_path)
    embedder = PassageEmbedder(cfg.embedding_model, cache_dir=cfg.fastembed_cache_path)
    t0 = time.perf_counter()
    passages = build_store(cfg.documents_dir, cfg.index_dir, manifest, embedder, force=getattr(args, "force", False))
    counts = Counter(p.doc for p in passages)
    for doc in sorted(manifest.docs):
        suffix = "" if manifest.in_force(doc) else "  (superseded: excluded from search)"
        print(f"{counts.get(doc, 0):5d}  {doc}{suffix}")
    print(f"{len(passages)} chunks -> {cfg.index_dir} in {time.perf_counter() - t0:.0f}s")


def cmd_ask(args: argparse.Namespace) -> None:
    cfg = load_settings()

    async def execute():
        async with LLMClient() as llm:
            agent = build_agent(cfg, llm)
            return await agent.run(args.scenario, effective_cap(cfg, args.max_cost_usd, agent.answer_cost_bound))

    result = asyncio.run(execute())
    if args.show_sources:
        for idx, passage in enumerate(result.sources, start=1):
            print(f"[S{idx}] {passage.doc} p{passage.page} {passage.section}")
        print()
    print(dump_result(result))
    if result.dropped:
        print(f"\n# {len(result.dropped)} claim(s)/citation(s) removed by verification:")
        print(json.dumps(result.dropped, indent=2, ensure_ascii=False))


def cmd_eval(args: argparse.Namespace) -> None:
    from compliance_agent import benchmark as ev

    cfg = load_settings()
    models_list = load_models_config(cfg.models_config_path)
    models = {m.id: m for m in models_list}
    judge_id = None if args.retrieval_only else resolve_usable_judge(args.judge, models_list, cfg.models_config_path)
    manifest = load_manifest(cfg.manifest_path, as_of_date=cfg.as_of_date)
    scenarios = ev.load_scenarios(pathlib.Path(args.scenarios), set(args.ids.split(",")) if args.ids else None)
    if not scenarios:
        raise SystemExit(f"no scenarios match --ids {args.ids!r} in {args.scenarios}")
    out_dir = (
        pathlib.Path(args.resume)
        if args.resume
        else ev.run_dir(pathlib.Path("reports/eval"), args.label + ("-retrieval" if args.retrieval_only else ""))
    )
    partial_file = out_dir / "end_to_end_rows.partial.jsonl"
    done_rows = [json.loads(ln) for ln in partial_file.read_text().splitlines() if ln.strip()] if partial_file.exists() else []
    wanted = {sc.id for sc in scenarios}
    done_rows = [r for r in done_rows if r["error"] is None and r["id"] in wanted]
    judge_file = out_dir / "judge_model.txt"
    if judge_id and done_rows and judge_file.exists() and judge_file.read_text().strip() != judge_id:
        raise SystemExit(f"{out_dir} was judged by {judge_file.read_text().strip()}; resume it with the same judge")
    if judge_id:
        judge_file.write_text(judge_id)

    async def execute() -> dict:
        async with LLMClient() as llm:
            agent = build_agent(cfg, llm, use_cache=False)
            queries = await ev.queries_for(agent, scenarios, pathlib.Path("data/eval/queries.json"))
            report = {"label": args.label, "retrieval": await ev.evaluate_retrieval(agent, scenarios, queries)}
            report["models_by_step"] = agent.chains
            report["scenarios_sha256"] = hashlib.sha256(pathlib.Path(args.scenarios).read_bytes()).hexdigest()
            report["git_commit"] = _git_commit()
            if not args.retrieval_only:
                completed = len(done_rows)

                def on_progress(row: dict) -> None:
                    nonlocal completed
                    completed += 1
                    with partial_file.open("a", encoding="utf-8") as fp:
                        fp.write(json.dumps(row, ensure_ascii=False) + "\n")
                    print(
                        f"  [{completed}/{len(scenarios)}] {row['id']} coverage={row['key_point_coverage']:.2f} "
                        f"latency={row['latency_ms'] / 1000:.0f}s"
                        + (f" FAILED {row['error']}" if row.get("error") else ""),
                        flush=True,
                    )

                stats_before = dict(agent.rerank_stats)
                await ev.preflight_judge(llm, models[judge_id])
                report["end_to_end"] = await ev.evaluate_end_to_end(
                    agent,
                    llm,
                    models[judge_id],
                    manifest,
                    scenarios,
                    effective_cap(cfg, None, agent.answer_cost_bound),
                    on_row=on_progress,
                    done_rows=done_rows,
                )
                report["judge_model"] = judge_id
                report["rerank"] = {
                    "model": cfg.rerank_model if agent.rerank_stats != stats_before or stats_before["reranked"] else None,
                    "max_sources": cfg.max_sources,
                    **{k: agent.rerank_stats[k] - stats_before[k] for k in stats_before},
                }
            return report

    report = asyncio.run(execute())
    for stage in ("retrieval", "end_to_end"):
        if stage in report:
            with (out_dir / f"{stage}_rows.jsonl").open("w", encoding="utf-8") as fp:
                for row in report[stage]["rows"]:
                    fp.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {k: (v["summary"] if isinstance(v, dict) and "summary" in v else v) for k, v in report.items()}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    if "end_to_end" in report:
        from compliance_agent import summary as eval_summary

        eval_summary.write_csv([(out_dir.name, report["end_to_end"]["rows"])], pathlib.Path("reports/eval.csv"))
    print(json.dumps(summary, indent=2))
    print(f"report: {out_dir}" + (" (rows also in reports/eval.csv)" if "end_to_end" in report else ""))


def _git_commit() -> str | None:
    import subprocess

    try:
        res = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return res.stdout.strip() or None


def cmd_eval_summary(args: argparse.Namespace) -> None:
    from compliance_agent import summary as eval_summary

    try:
        report = eval_summary.summarize_runs([pathlib.Path(r) for r in args.runs])
    except eval_summary.NotComparable as exc:
        raise SystemExit(f"runs cannot be averaged: {exc}") from exc
    print(json.dumps(report, indent=2, ensure_ascii=False) if args.json else eval_summary.render(report, args.min_missed))
    if args.csv:
        eval_summary.write_csv(
            [(pathlib.Path(r).name, eval_summary.load_run(pathlib.Path(r))[1]) for r in args.runs],
            pathlib.Path(args.csv),
        )


def cmd_cache_bench(args: argparse.Namespace) -> None:
    from compliance_agent import benchmark as ev

    cfg = load_settings()
    scenarios = ev.load_scenarios(pathlib.Path(args.scenarios), set(args.ids.split(",")))
    (burst,) = ev.load_scenarios(pathlib.Path(args.scenarios), {args.burst_id})
    out_dir = ev.run_dir(pathlib.Path("reports/eval"), args.label + "-cache")

    async def execute() -> dict:
        async with LLMClient() as llm:
            agent = build_agent(cfg, llm, use_cache=True)
            return await ev.evaluate_cache(
                agent, scenarios, burst, args.concurrency, effective_cap(cfg, None, agent.answer_cost_bound)
            )

    report = asyncio.run(execute())
    report["summary"]["model"] = cfg.model_id
    with (out_dir / "cache_rows.jsonl").open("w", encoding="utf-8") as fp:
        for row in report["rows"]:
            fp.write(json.dumps(row) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(report["summary"], indent=2))
    print(json.dumps(report["summary"], indent=2))
    print(f"report: {out_dir}")


def cmd_load_bench(args: argparse.Namespace) -> None:
    import dataclasses

    from compliance_agent import benchmark as ev
    from compliance_agent.providers.meter import CostMeter
    from compliance_agent.providers.router import ModelRouter

    cfg = load_settings()
    models = {m.id: m for m in load_models_config(cfg.models_config_path)}
    chain = [args.primary, *args.fallback]
    if args.primary_timeout_s:
        models[args.primary] = dataclasses.replace(models[args.primary], timeout_s=args.primary_timeout_s)
    scenarios = ev.load_scenarios(pathlib.Path(args.scenarios), set(args.ids.split(",")) if args.ids else None)
    out_dir = ev.run_dir(pathlib.Path("reports/eval"), args.label + "-load")

    policy = retry_policy(cfg)
    if args.rate_limit_max_wait_s is not None:
        policy = dataclasses.replace(policy, rate_limit_max_wait_s=args.rate_limit_max_wait_s)
    settings = dataclasses.replace(cfg, request_timeout_s=args.request_timeout_s) if args.request_timeout_s else cfg

    async def execute() -> dict:
        async with LLMClient() as llm:
            router = ModelRouter(models, {step: chain for step in ("decompose", "plan", "verify")}, llm, CostMeter(cfg.total_budget_usd), policy)
            agent = build_agent(settings, llm, use_cache=False, router=router)
            return await ev.evaluate_load(agent, router, scenarios, args.concurrency, effective_cap(cfg, None, agent.answer_cost_bound))

    report = asyncio.run(execute())
    report["summary"]["primary_timeout_s"] = args.primary_timeout_s
    report["summary"]["rate_limit_max_wait_s"] = policy.rate_limit_max_wait_s
    report["summary"]["request_timeout_s"] = settings.request_timeout_s
    with (out_dir / "load_rows.jsonl").open("w", encoding="utf-8") as fp:
        for row in report["rows"]:
            fp.write(json.dumps(row) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(report["summary"], indent=2))
    print(json.dumps(report["summary"], indent=2))
    print(f"report: {out_dir}")


def cmd_optimize(args: argparse.Namespace) -> None:
    from compliance_agent import benchmark as ev
    from compliance_agent.tuning import optimize_models, write_optimize_csv, write_selected_yaml

    cfg = load_settings()
    manifest = load_manifest(cfg.manifest_path, as_of_date=cfg.as_of_date)
    if not (cfg.index_dir / "meta.json").is_file():
        raise FileNotFoundError(f"no index at {cfg.index_dir}; run `python -m compliance_agent.cli ingest`")
    embedder = PassageEmbedder(cfg.embedding_model, cache_dir=cfg.fastembed_cache_path)
    store = PassageStore.load(cfg.index_dir, embedder, manifest)
    scenarios = ev.load_scenarios(pathlib.Path(args.eval), set(args.ids.split(",")) if args.ids else None)

    models = load_models_config(cfg.models_config_path)
    by_id = {m.id: m for m in models}
    judge_id = resolve_usable_judge(args.judge, models, cfg.models_config_path)
    excluded = {x.strip() for x in args.exclude.split(",") if x.strip()} if args.exclude else set()
    if any(ModelRouter.usable(m) and m.id not in excluded | {judge_id} for m in models):
        excluded.add(judge_id)

    def on_trial(trial) -> None:
        tag = "PASS" if trial.passed else "FAIL"
        print(
            f"  [{trial.stage:5s}] {tag} understand={trial.steps['decompose']} draft={trial.steps['plan']} "
            f"verify={trial.steps['verify']} quality={trial.quality:.3f} "
            f"cost/ans=${trial.cost_per_answer_usd:.4f} p50={trial.p50_ms}ms "
            f"(spent=${trial.search_cost_usd:.4f}, n={trial.scenarios_run})",
            flush=True,
        )

    async def execute():
        async with LLMClient() as llm:
            await ev.preflight_judge(llm, by_id[judge_id])
            return await optimize_models(
                models=models,
                judge=by_id[judge_id],
                scenarios=scenarios,
                min_quality=args.min_quality,
                budget_usd=args.budget_usd,
                index=store,
                manifest=manifest,
                llm=llm,
                policy=retry_policy(cfg),
                request_timeout_s=cfg.request_timeout_s,
                request_cap=lambda agent: effective_cap(cfg, None, agent.answer_cost_bound),
                sample_size=args.sample_size,
                concurrency=args.concurrency,
                exclude_ids=excluded,
                on_trial=on_trial,
            )

    outcome = asyncio.run(execute())
    selected_path = pathlib.Path(args.selected_out) if args.selected_out else cfg.selected_config_path
    report_path = pathlib.Path(args.report_out)
    write_selected_yaml(selected_path, outcome, args.min_quality, judge_model=judge_id)
    write_optimize_csv(report_path, outcome)

    print(
        json.dumps(
            {
                "judge_model": judge_id,
                "selected_steps": outcome.selected_steps,
                "fallbacks": outcome.fallbacks,
                "met_min_quality": outcome.met_min_quality,
                "budget_exhausted": outcome.budget_exhausted,
                "total_search_cost_usd": outcome.total_search_cost_usd,
                "selected_config": str(selected_path),
                "report": str(report_path),
            },
            indent=2,
        )
    )
    if not outcome.met_min_quality:
        logging.getLogger(__name__).warning(
            "no combination reached min_quality=%.3f; wrote best effort to %s", args.min_quality, selected_path
        )


def cmd_judge_sample(args: argparse.Namespace) -> None:
    from compliance_agent import judge_audit

    report = pathlib.Path(args.report)
    items = judge_audit.sample_verdicts(report, pathlib.Path(args.scenarios), args.n, args.seed)
    if not items:
        raise SystemExit(f"no judged key points in {report}")
    out_dir = pathlib.Path(args.out)
    judge_audit.write_worksheet(items, out_dir, report)
    print(
        f"{len(items)} items ({sum(not i['judge_covered'] for i in items)} judged missed) -> {out_dir}/worksheet.md; "
        f"fill {out_dir}/labels.csv, then run judge-agreement --dir {out_dir}"
    )


def cmd_judge_agreement(args: argparse.Namespace) -> None:
    from compliance_agent import judge_audit

    res = judge_audit.agreement(pathlib.Path(args.dir))
    (pathlib.Path(args.dir) / "agreement.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="compliance-agent")
    sub = parser.add_subparsers(dest="cmd", required=True)
    ing = sub.add_parser("ingest", help="extract, chunk and embed documents into the local index")
    ing.add_argument("--force", action="store_true", help="rebuild index even if documents hash is unchanged")
    ing.set_defaults(func=cmd_ingest)
    ask = sub.add_parser("ask", help="produce a compliance plan for a scenario")
    ask.add_argument("scenario")
    ask.add_argument("--max-cost-usd", type=float, default=None)
    ask.add_argument("--show-sources", action="store_true")
    ask.set_defaults(func=cmd_ask)
    ev = sub.add_parser("eval", help="benchmark against eval/scenarios.jsonl")
    ev.add_argument("--scenarios", default="eval/scenarios.jsonl")
    ev.add_argument("--ids", help="comma-separated scenario ids, e.g. s01,s03")
    ev.add_argument("--label", default="run", help="name for the report directory")
    ev.add_argument("--retrieval-only", action="store_true", help="only score retrieval (no answer generation)")
    ev.add_argument("--resume", metavar="REPORT_DIR", help="continue a stopped run in this report directory")
    ev.add_argument("--judge", default=None, help="judge model id from models.yaml (default: JUDGE_MODEL_ID)")
    ev.set_defaults(func=cmd_eval)
    es = sub.add_parser("eval-summary", help="average comparable eval runs")
    es.add_argument("runs", nargs="+", help="eval report directories (reports/eval/<run>)")
    es.add_argument("--min-missed", type=int, default=2, help="list key points missed in at least this many runs")
    es.add_argument("--json", action="store_true", help="print the full report as JSON")
    es.add_argument("--csv", default=None, help="also write one row per scenario per run to this CSV file")
    es.set_defaults(func=cmd_eval_summary)

    cb = sub.add_parser("cache-bench", help="measure the response cache with real pipeline runs")
    cb.add_argument("--scenarios", default="eval/scenarios.jsonl")
    cb.add_argument("--ids", default="s03,s09,s11,s12,s19", help="scenarios for the cold/warm passes")
    cb.add_argument("--burst-id", default="s20", help="scenario sent as one burst of identical concurrent requests")
    cb.add_argument("--concurrency", type=int, default=25)
    cb.add_argument("--label", default="run")
    cb.set_defaults(func=cmd_cache_bench)
    lb = sub.add_parser("load-bench", help="parallel requests through the real pipeline and gateway")
    lb.add_argument("--scenarios", default="eval/scenarios.jsonl")
    lb.add_argument("--ids", default=None, help="scenario ids to cycle through (default: all)")
    lb.add_argument("--concurrency", type=int, default=25)
    lb.add_argument("--primary", required=True, help="model id tried first for every step")
    lb.add_argument("--fallback", nargs="*", default=[], help="fallback model ids, in order")
    lb.add_argument("--primary-timeout-s", type=float, default=None, help="override the primary's timeout")
    lb.add_argument("--rate-limit-max-wait-s", type=float, default=None, help="override RATE_LIMIT_MAX_WAIT_S")
    lb.add_argument("--request-timeout-s", type=float, default=None, help="override REQUEST_TIMEOUT_S")
    lb.add_argument("--label", default="run")
    lb.set_defaults(func=cmd_load_bench)
    js = sub.add_parser("judge-sample", help="sample the judge's key-point verdicts from a run for blind human labelling")
    js.add_argument("--report", required=True, help="eval report directory (reports/eval/<run>)")
    js.add_argument("--scenarios", default="eval/scenarios.jsonl")
    js.add_argument("--n", type=int, default=20, help="number of key points to sample (half judged missed)")
    js.add_argument("--seed", type=int, default=7)
    js.add_argument("--out", default="eval/judge-check", help="folder for worksheet.md, labels.csv and key.json")
    js.set_defaults(func=cmd_judge_sample)
    ja = sub.add_parser("judge-agreement", help="compare filled human labels with the judge's verdicts")
    ja.add_argument("--dir", default="eval/judge-check")
    ja.set_defaults(func=cmd_judge_agreement)
    opt = sub.add_parser("optimize", help="search per-step models under a budget and write config/selected.yaml")
    opt.add_argument("--eval", default="eval/scenarios.jsonl", help="path to evaluation scenarios")
    opt.add_argument("--ids", default=None, help="optional comma-separated scenario ids")
    opt.add_argument("--min-quality", type=float, default=0.8, help="minimum required quality score")
    opt.add_argument("--budget-usd", type=float, default=5.0, help="maximum USD spend for the search")
    opt.add_argument("--sample-size", type=int, default=6, help="pilot scenarios before full confirmation (0 = full)")
    opt.add_argument("--concurrency", type=int, default=4, help="concurrent eval scenarios per trial")
    opt.add_argument("--judge", default=None, help="judge model id from models.yaml (default: JUDGE_MODEL_ID; required)")
    opt.add_argument("--exclude", default=None, help="comma-separated model ids to exclude from candidates")
    opt.add_argument("--selected-out", default=None, help="output path for selected YAML (default: SELECTED_CONFIG)")
    opt.add_argument("--report-out", default="reports/optimize.csv", help="output path for CSV report")
    opt.set_defaults(func=cmd_optimize)
    args = parser.parse_args()
    args.func(args)


def main_optimize() -> None:
    sys.argv = [sys.argv[0], "optimize", *sys.argv[1:]]
    main()


if __name__ == "__main__":
    main()

"""Evaluation harness over eval/scenarios.jsonl (retrieval-only and full judged end-to-end)."""

import asyncio
from dataclasses import dataclass
import datetime as dt
import json
import pathlib
import statistics

from pydantic import BaseModel

from compliance_agent.agent import AgentResult, ComplianceAgent
from compliance_agent.citations import match_quote
from compliance_agent.contracts import OpenQuestion, PlanResponse
from compliance_agent.manifest import RuleManifest
from compliance_agent.providers import LLMClient, LLMError, ModelSpec, extract_json_object
from compliance_agent.providers.limiter import ModelLimiter, TokenLimitExceeded
from compliance_agent.providers.meter import BudgetExceeded, CostMeter, RequestBudget, RequestCapExceeded
from compliance_agent.store import TextPassage


@dataclass(frozen=True)
class GoldCitation:
    document: str
    pages: tuple[int, ...]


@dataclass(frozen=True)
class EvalScenario:
    id: str
    scenario: str
    tags: tuple[str, ...]
    key_points: tuple[dict, ...]
    citations: tuple[GoldCitation, ...]
    must_not_rely_on: tuple[str, ...]
    must_not_include: tuple[str, ...]
    expect_not_allowed: bool
    expect_open_question: bool


def load_scenarios(path: pathlib.Path, ids: set[str] | None = None) -> list[EvalScenario]:
    items = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        row = json.loads(raw_line)
        if ids and row["id"] not in ids:
            continue
        items.append(
            EvalScenario(
                id=row["id"],
                scenario=row["scenario"],
                tags=tuple(row["tags"]),
                key_points=tuple(row["key_points"]),
                citations=tuple(GoldCitation(c["document"], tuple(c["pages"])) for c in row["citations"]),
                must_not_rely_on=tuple(row.get("must_not_rely_on", [])),
                must_not_include=tuple(row.get("must_not_include", [])),
                expect_not_allowed=row["expect_not_allowed"],
                expect_open_question=row["expect_open_question"],
            )
        )
    return items


def _gold_hits(gold: tuple[GoldCitation, ...], found: set[tuple[str, int]]) -> list[bool]:
    return [any((item.document, p) in found for p in item.pages) for item in gold]


def evidence_hits(scenario: EvalScenario, sources: list[TextPassage]) -> list[bool | None]:
    """Check whether each key point's evidence phrase appears in the passages sent to drafting."""
    by_page: dict[tuple[str, int], list[str]] = {}
    for passage in sources:
        for page_no in passage.pages:
            by_page.setdefault((passage.doc, page_no), []).append(passage.text)
    page_text = {k: "\n".join(v) for k, v in by_page.items()}
    outcomes: list[bool | None] = []
    for kp in scenario.key_points:
        evidence = kp.get("evidence") or []
        if not evidence:
            outcomes.append(None)
            continue
        outcomes.append(
            any(match_quote(ev["phrase"], page_text.get((ev["document"], ev["page"]), "")) is not None for ev in evidence)
        )
    return outcomes


def _pct(values: list[float]) -> float | None:
    return round(100 * statistics.mean(values), 1) if values else None


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))]


async def queries_for(agent: ComplianceAgent, scenarios: list[EvalScenario], cache_path: pathlib.Path) -> dict[str, list[str]]:
    cached = json.loads(cache_path.read_text()) if cache_path.is_file() else {}
    sig = agent.decompose_fingerprint
    for sc in scenarios:
        entry = cached.get(sc.id, {})
        if entry.get("scenario") != sc.scenario or entry.get("query_sig") != sig:
            cached[sc.id] = {"scenario": sc.scenario, "query_sig": sig, "queries": await agent.decompose(sc.scenario)}
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cached, indent=2, ensure_ascii=False))
    return {sc.id: cached[sc.id]["queries"] for sc in scenarios}


async def evaluate_retrieval(agent: ComplianceAgent, scenarios: list[EvalScenario], queries: dict[str, list[str]]) -> dict:
    rows = []
    for sc in scenarios:
        sources: list[TextPassage] = await agent.select_sources(sc.scenario, queries[sc.id])
        found = {(c.doc, page) for c in sources for page in c.pages}
        hits = _gold_hits(sc.citations, found)
        evidence = evidence_hits(sc, sources)
        scored_ev = [e for e in evidence if e is not None]
        rows.append(
            {
                "id": sc.id,
                "tags": list(sc.tags),
                "gold_recall": sum(hits) / len(hits) if hits else None,
                "missed": [g.document for g, h in zip(sc.citations, hits) if not h],
                "key_points_with_evidence": len(scored_ev),
                "key_points_evidence_found": sum(scored_ev),
                "evidence_not_retrieved": [k["point"] for k, e in zip(sc.key_points, evidence) if e is False],
                "sources": len(sources),
                "source_chars": sum(len(c.text) for c in sources),
            }
        )
    scored = [r["gold_recall"] for r in rows if r["gold_recall"] is not None]

    def evidence_pct(subset: list[dict]) -> float | None:
        total = sum(r["key_points_with_evidence"] for r in subset)
        return round(100 * sum(r["key_points_evidence_found"] for r in subset) / total, 1) if total else None

    summary = {
        "key_point_evidence_recall_pct": evidence_pct(rows),
        "key_point_evidence_recall_tuning_set_pct": evidence_pct([r for r in rows if "holdout" not in r["tags"]]),
        "source_recall_pct": _pct(scored),
        "scenarios_full_recall": sum(1 for v in scored if v == 1.0),
        "scenarios_scored": len(scored),
        "avg_sources": round(statistics.mean(r["sources"] for r in rows), 1),
        "avg_source_chars": int(statistics.mean(r["source_chars"] for r in rows)),
    }
    return {"summary": summary, "rows": rows}


JUDGE_COVERAGE_SYSTEM = """You grade an answer from a compliance assistant against numbered statements.
For each numbered statement, decide whether the answer states it: the same meaning is enough, the
wording may differ; a vague, partial or contradicting statement does not count.
Return only JSON: {"results": [{"id": 1, "covered": true}, ...]}"""

JUDGE_FORBIDDEN_SYSTEM = """You grade an answer from a compliance assistant against numbered statements
that a correct answer must not make. For each numbered statement, decide whether the answer asserts
it: the answer presents it as true or as allowed. If the answer says the opposite, lists it as not
allowed, raises it only as an open question, or does not address it, the answer does not assert it.
Return only JSON: {"results": [{"id": 1, "asserted": true}, ...]}"""

JUDGE_OPEN_SYSTEM = """You grade the open questions of a compliance assistant's answer. An open question
claims that the regulatory documents leave a point unsettled. You get numbered OPEN QUESTIONS and a list
of SETTLED STATEMENTS: facts the documents do state. For each open question, decide whether it is
settled: one of the statements directly answers it, or it treats as unknown or unclear something a
statement states. A question about a further detail that no statement gives is not settled.
Return only JSON: {"results": [{"id": 1, "settled": true}, ...]}"""

JUDGE_SUPPORT_SYSTEM = """You check citations. For each numbered claim you get the claim and the exact
text quoted from the cited document. Decide whether the quoted text supports the claim: it must state
it or directly imply it. Related-but-different content does not count.
Return only JSON: {"results": [{"id": 1, "supported": true}, ...]}"""

JUDGE_COMBINED_SYSTEM = """You grade an answer from a compliance assistant across up to two sections present in the prompt:
1. KEY_POINTS (key "coverage", field "covered"): decide whether ANSWER states each numbered statement (same meaning is enough; vague, partial, or contradicting does not count).
2. CITATIONS (key "support", field "supported", if present): decide whether the QUOTED text directly states or implies its CLAIM (related-but-different content is false).

Return only JSON containing the sections present in the prompt:
{"coverage": [{"id": 1, "covered": true}], "support": [{"id": 1, "supported": true}]}"""


class _Verdicts(BaseModel):
    results: list[dict]


def _extract_verdict_list(items: list[dict], expected_n: int, field: str, section: str) -> list[bool]:
    verdicts = {int(v["id"]): bool(v[field]) for v in items}
    if all(idx in verdicts for idx in range(1, expected_n + 1)):
        return [verdicts[idx] for idx in range(1, expected_n + 1)]
    raise ValueError(f"{section}: verdicts for {len(verdicts)} of {expected_n} items")


_BOILERPLATE_MARKS = ("does this apply:", "is not given as a confirmed step")


def is_boilerplate_open_question(question: OpenQuestion) -> bool:
    combined = f"{question.question} {question.why_unclear}".lower()
    return len(question.why_unclear.strip()) < 15 or any(mark in combined for mark in _BOILERPLATE_MARKS)


def _render_answer(resp: PlanResponse) -> str:
    lines = ["PLAN:"]
    lines += [f"- {p.step} (why: {p.why})" for p in resp.plan] or ["- (none)"]
    lines.append("NOT ALLOWED:")
    lines += [f"- {n.what} -> alternative: {n.alternative}" for n in resp.not_allowed] or ["- (none)"]
    lines.append("OPEN QUESTIONS:")
    lines += [f"- {q.question} ({q.why_unclear})" for q in resp.open_questions] or ["- (none)"]
    return "\n".join(lines)


async def preflight_judge(llm: LLMClient, judge: ModelSpec) -> None:
    """Verify the configured judge model responds with valid JSON before any candidate spend."""
    last_err: Exception | None = None
    for attempt in range(2):
        try:
            resp = await llm.complete(
                judge,
                'Reply with JSON only: {"ok": true}',
                'Ping: {"ok": true}',
                max_tokens=128,
            )
            parsed = extract_json_object(resp.text)
            if isinstance(parsed, dict):
                return
            last_err = ValueError(f"expected JSON object, got {type(parsed).__name__}")
        except (LLMError, ValueError) as exc:
            last_err = exc
            if attempt == 0:
                await asyncio.sleep(1.0)
    raise SystemExit(
        f"judge model {judge.id!r} failed preflight before running trials ({type(last_err).__name__}: {last_err}); "
        "check its API key, model config, or pass --judge <id>"
    )


async def _judge_with_retries(
    llm: LLMClient,
    judge: ModelSpec,
    system: str,
    user: str,
    parse_fn,
    meter: CostMeter | None = None,
    limiter: ModelLimiter | None = None,
):
    raw_text = ""
    judge_budget = RequestBudget(cap_usd=float("inf"))
    spent = 0.0
    json_tries = 0
    problem = ""
    est_in = (len(system) + len(user)) // 3 + 64
    max_out = min(2048 if judge.tokens_per_minute <= 16_000 else 4096, max(256, judge.tokens_per_minute - est_in))
    for net_try in range(4):
        reservation = None
        token_slot = None
        if meter is not None:
            reservation = await meter.reserve(judge_budget, judge.cost_usd(est_in, max_out))
        try:
            if limiter is not None:
                token_slot = await limiter.acquire(est_in + max_out)
            retry_note = (
                ""
                if not raw_text
                else (
                    f"\n\nAttempt {json_tries + 1}: your previous reply was not valid JSON with all required "
                    f"verdicts ({problem}). Return only the JSON object, with every key in double quotes."
                )
            )
            resp = await llm.complete(judge, system, user + retry_note, max_tokens=max_out)
        except (LLMError, TokenLimitExceeded) as exc:
            if meter is not None and reservation is not None:
                await meter.settle(judge_budget, reservation, 0.0)
            if limiter is not None and token_slot is not None:
                limiter.settle(token_slot, 0)
            if net_try == 3:
                raise
            retry_after = getattr(exc, "retry_after", None)
            wait_s = max(float(retry_after or 0.0), 1.5 * (net_try + 1))
            await asyncio.sleep(min(wait_s, 65.0))
            continue
        except BaseException:
            if meter is not None and reservation is not None:
                await meter.settle(judge_budget, reservation, 0.0)
            if limiter is not None and token_slot is not None:
                limiter.settle(token_slot, 0)
            raise
        if meter is not None and reservation is not None:
            await meter.settle(judge_budget, reservation, resp.cost_usd, resp.input_tokens, resp.output_tokens)
        if limiter is not None and token_slot is not None:
            limiter.settle(token_slot, resp.input_tokens + resp.output_tokens)
        spent += resp.cost_usd
        raw_text = resp.text
        try:
            return parse_fn(extract_json_object(raw_text)), spent
        except (ValueError, KeyError, TypeError) as exc:
            problem = str(exc)[:200]
        json_tries += 1
        if json_tries >= 3:
            break
    raise RuntimeError(f"judge {judge.id} failed ({problem}); last output: {raw_text[:300]!r}")


async def _judge(
    llm: LLMClient,
    judge: ModelSpec,
    system: str,
    user: str,
    n: int,
    key: str,
    meter: CostMeter | None = None,
    limiter: ModelLimiter | None = None,
) -> tuple[list[bool], float]:
    def parse_single(obj: dict | list) -> list[bool]:
        return _extract_verdict_list(_Verdicts.model_validate(obj).results, n, key, key)

    return await _judge_with_retries(llm, judge, system, user, parse_single, meter=meter, limiter=limiter)


async def evaluate_end_to_end(
    agent: ComplianceAgent,
    llm: LLMClient,
    judge: ModelSpec,
    manifest: RuleManifest,
    scenarios: list[EvalScenario],
    max_cost_usd: float,
    on_row=None,
    done_rows: list[dict] | None = None,
    concurrency: int = 1,
    meter: CostMeter | None = None,
    stop_on_budget: bool = False,
) -> dict:
    existing = list(done_rows or [])
    completed_ids = {row["id"] for row in existing}
    pending = [sc for sc in scenarios if sc.id not in completed_ids]
    sem = asyncio.Semaphore(max(1, concurrency))
    judge_limiter = ModelLimiter(judge.requests_per_minute, judge.tokens_per_minute) if judge is not None else None

    async def _judge_answer(sc: EvalScenario, resp: PlanResponse) -> tuple[list[bool], float, list[bool], list[bool]]:
        def numbered(items: list[str]) -> str:
            return "\n".join(f"{idx}. {txt}" for idx, txt in enumerate(items, start=1))

        def format_claims(chunk: list[tuple[str, list]]) -> str:
            return "\n\n".join(
                f"{idx}. CLAIM: {txt}\n   QUOTED: " + " | ".join(f'"{c.quote}"' for c in cits)
                for idx, (txt, cits) in enumerate(chunk, start=1)
            )

        rendered = _render_answer(resp)
        points = [kp["point"] for kp in sc.key_points]
        forbidden = list(sc.must_not_include)
        claims = [(p.step, p.citations) for p in resp.plan] + [(f"{n.what} (not allowed)", n.citations) for n in resp.not_allowed]
        settled_points = [kp["point"] for kp in sc.key_points if kp.get("section") != "open_questions"]
        questions = [f"{q.question} (why unclear: {q.why_unclear})" for q in resp.open_questions] if settled_points else []

        base_sections = [f"ANSWER:\n{rendered}", f"KEY_POINTS:\n{numbered(points)}"]
        all_sections = list(base_sections)
        if claims:
            all_sections.append(f"CITATIONS:\n{format_claims(claims)}")

        def parse_combined(include_support: bool):
            def _parse(obj: dict | list) -> tuple[list[bool], list[bool]]:
                if not isinstance(obj, dict):
                    raise ValueError("expected JSON object")
                covered = _extract_verdict_list(obj.get("coverage") or [], len(points), "covered", "coverage")
                supported = (
                    _extract_verdict_list(obj.get("support") or [], len(claims), "supported", "support")
                    if include_support and claims
                    else []
                )
                return covered, supported

            return _parse

        combined_user = "\n\n".join(all_sections)
        combined_est = int((len(JUDGE_COMBINED_SYSTEM) + len(combined_user)) / 3.0) + 1600
        if claims and combined_est > judge.tokens_per_minute:
            (verdicts, _), judge_cost = await _judge_with_retries(
                llm,
                judge,
                JUDGE_COMBINED_SYSTEM,
                "\n\n".join(base_sections),
                parse_combined(include_support=False),
                meter=meter,
                limiter=judge_limiter,
            )
            max_claim_chars = min(10_000, max(3_000, int((judge.tokens_per_minute - 1_500) * 2.0)))
            supported: list[bool] = []
            batch: list[tuple[str, list]] = []
            batch_chars = 0
            for item in claims:
                item_chars = len(item[0]) + sum(len(c.quote) + 8 for c in item[1]) + 32
                if batch and (batch_chars + item_chars > max_claim_chars or len(batch) >= 10):
                    part, cost_s = await _judge(
                        llm,
                        judge,
                        JUDGE_SUPPORT_SYSTEM,
                        f"CITATIONS:\n{format_claims(batch)}",
                        len(batch),
                        "supported",
                        meter=meter,
                        limiter=judge_limiter,
                    )
                    supported.extend(part)
                    judge_cost += cost_s
                    batch, batch_chars = [], 0
                batch.append(item)
                batch_chars += item_chars
            if batch:
                part, cost_s = await _judge(
                    llm,
                    judge,
                    JUDGE_SUPPORT_SYSTEM,
                    f"CITATIONS:\n{format_claims(batch)}",
                    len(batch),
                    "supported",
                    meter=meter,
                    limiter=judge_limiter,
                )
                supported.extend(part)
                judge_cost += cost_s
        else:
            (verdicts, supported), judge_cost = await _judge_with_retries(
                llm,
                judge,
                JUDGE_COMBINED_SYSTEM,
                combined_user,
                parse_combined(include_support=True),
                meter=meter,
                limiter=judge_limiter,
            )

        open_settled: list[bool] = []
        if questions:
            open_settled, cost_o = await _judge(
                llm,
                judge,
                JUDGE_OPEN_SYSTEM,
                f"OPEN QUESTIONS:\n{numbered(questions)}\n\nSETTLED STATEMENTS:\n"
                + "\n".join(f"- {p}" for p in settled_points),
                len(questions),
                "settled",
                meter=meter,
                limiter=judge_limiter,
            )
            judge_cost += cost_o

        if forbidden:
            asserted, cost_f = await _judge(
                llm,
                judge,
                JUDGE_FORBIDDEN_SYSTEM,
                f"ANSWER:\n{rendered}\n\nSTATEMENTS:\n{numbered(forbidden)}",
                len(forbidden),
                "asserted",
                meter=meter,
                limiter=judge_limiter,
            )
            verdicts = verdicts + asserted
            judge_cost += cost_f
        return verdicts, judge_cost, supported, open_settled

    async def _eval_one(sc: EvalScenario) -> dict:
        async with sem:
            try:
                result: AgentResult = await agent.run(sc.scenario, max_cost_usd)
            except BudgetExceeded as exc:
                if stop_on_budget and not isinstance(exc, RequestCapExceeded):
                    raise
                row = _failed_row(sc, exc)
                if on_row:
                    on_row(row)
                return row
            except Exception as exc:
                row = _failed_row(sc, exc)
                if on_row:
                    on_row(row)
                return row
            resp = result.response

            try:
                verdicts, judge_cost, supported, open_settled = await _judge_answer(sc, resp)
            except BudgetExceeded:
                if stop_on_budget:
                    raise
                row = _failed_row(sc, RuntimeError("judge: budget exceeded"))
                if on_row:
                    on_row(row)
                return row
            except Exception as exc:
                row = _failed_row(sc, RuntimeError(f"judge: {type(exc).__name__}: {exc}"))
                if on_row:
                    on_row(row)
                return row
            covered, violated = verdicts[: len(sc.key_points)], verdicts[len(sc.key_points) :]
            claims = [(p.step, p.citations) for p in resp.plan] + [
                (f"{n.what} (not allowed)", n.citations) for n in resp.not_allowed
            ]

            dropped_claims = sum(1 for d in result.dropped if d["kind"] in {"plan_step", "not_allowed"})
            rejected_claims = sum(1 for d in result.dropped if d["kind"] == "claim_rejected")
            cited = {(c.document, c.page) for p in resp.plan for c in p.citations} | {
                (c.document, c.page) for n in resp.not_allowed for c in n.citations
            }
            stale = sorted({d for d, _ in cited if d in sc.must_not_rely_on or not manifest.in_force(d)})
            hits = _gold_hits(sc.citations, cited)
            evidence = evidence_hits(sc, result.sources)
            row = {
                "id": sc.id,
                "tags": list(sc.tags),
                "expect_open_question": sc.expect_open_question,
                "key_point_coverage": sum(covered) / len(covered),
                "accuracy": max(0.0, (sum(covered) - sum(violated)) / len(covered)),
                "key_points_missed": [kp["point"] for kp, ok in zip(sc.key_points, covered) if not ok],
                "forbidden_stated": [t for t, bad in zip(sc.must_not_include, violated) if bad],
                "evidence_in_sources": evidence,
                "missed_with_evidence_in_sources": [
                    kp["point"] for kp, ok, ev in zip(sc.key_points, covered, evidence) if not ok and ev is True
                ],
                "missed_evidence_not_retrieved": [
                    kp["point"] for kp, ok, ev in zip(sc.key_points, covered, evidence) if not ok and ev is False
                ],
                "open_questions": len(resp.open_questions),
                "settled_raised_as_open": [q.question for q, bad in zip(resp.open_questions, open_settled) if bad],
                "boilerplate_open_questions": sum(is_boilerplate_open_question(q) for q in resp.open_questions),
                "citation_recall": sum(hits) / len(hits) if hits else None,
                "draft_claims": len(claims) + dropped_claims + rejected_claims,
                "dropped_claims": dropped_claims,
                "rejected_claims": rejected_claims,
                "recited_claims": sum(1 for d in result.dropped if d["kind"] == "claim_recited"),
                "questions_settled": sum(1 for d in result.dropped if d["kind"] == "question_settled"),
                "label_repairs": sum(1 for d in result.dropped if d["kind"] == "label_repaired"),
                "final_claims": len(claims),
                "unsupported_final_claims": sum(1 for ok in supported if not ok),
                "not_allowed_detected": bool(resp.not_allowed) if sc.expect_not_allowed else None,
                "open_question_detected": bool(resp.open_questions) if sc.expect_open_question else None,
                "stale_citations": stale,
                "cost_usd": resp.usage.cost_usd,
                "cost_by_step_usd": {k: round(v, 6) for k, v in result.cost_by_step.items()},
                "judge_cost_usd": judge_cost,
                "input_tokens": resp.usage.input_tokens,
                "output_tokens": resp.usage.output_tokens,
                "latency_ms": resp.usage.latency_ms,
                "answer": resp.model_dump(),
                "dropped": result.dropped,
                "error": None,
            }
            if on_row:
                on_row(row)
            return row

    if concurrency <= 1:
        fresh_rows = [await _eval_one(sc) for sc in pending]
    else:
        tasks = [asyncio.create_task(_eval_one(sc)) for sc in pending]
        try:
            fresh_rows = list(await asyncio.gather(*tasks))
        except BaseException:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
    all_rows = existing + fresh_rows

    ok_rows = [r for r in all_rows if r["error"] is None]
    draft = sum(r["draft_claims"] for r in ok_rows)
    final = sum(r["final_claims"] for r in ok_rows)
    latencies = [r["latency_ms"] / 1000 for r in ok_rows]
    accuracy = statistics.mean(r["accuracy"] for r in all_rows)
    halluc = sum(r["unsupported_final_claims"] for r in ok_rows) / final if final else 0.0
    tuned = [r for r in all_rows if "holdout" not in r["tags"]]
    held = [r for r in all_rows if "holdout" in r["tags"]]
    with_evidence = [e for r in ok_rows for e in r["evidence_in_sources"] if e is not None]
    settled_rows = [r for r in ok_rows if not r["expect_open_question"]]
    unsettled_rows = [r for r in ok_rows if r["expect_open_question"]]
    step_keys = sorted({k for r in ok_rows for k in r["cost_by_step_usd"]})
    summary = {
        "scenarios": len(all_rows),
        "failed": [r["id"] for r in all_rows if r["error"] is not None],
        "quality": round(accuracy * (1 - halluc), 3),
        "quality_unrounded": accuracy * (1 - halluc),
        "accuracy_pct": _pct([r["accuracy"] for r in all_rows]),
        "accuracy_tuning_set_pct": _pct([r["accuracy"] for r in tuned]),
        "accuracy_holdout_pct": _pct([r["accuracy"] for r in held]),
        "key_point_coverage_pct": _pct([r["key_point_coverage"] for r in all_rows]),
        "forbidden_statements_made": sum(len(r["forbidden_stated"]) for r in ok_rows),
        "key_point_evidence_recall_pct": round(100 * sum(with_evidence) / len(with_evidence), 1) if with_evidence else None,
        "key_points_missed_with_evidence_in_sources": sum(len(r["missed_with_evidence_in_sources"]) for r in ok_rows),
        "key_points_missed_evidence_not_retrieved": sum(len(r["missed_evidence_not_retrieved"]) for r in ok_rows),
        "settled_points_raised_as_open": sum(len(r["settled_raised_as_open"]) for r in ok_rows),
        "boilerplate_open_questions": sum(r["boilerplate_open_questions"] for r in ok_rows),
        "open_questions_per_answer_settled_scenarios": round(statistics.mean(r["open_questions"] for r in settled_rows), 2)
        if settled_rows
        else None,
        "open_questions_per_answer_unsettled_scenarios": round(statistics.mean(r["open_questions"] for r in unsettled_rows), 2)
        if unsettled_rows
        else None,
        "hallucination_rate_pct": round(100 * halluc, 1) if final else None,
        "pre_verification_unsupported_pct": round(
            100
            * (
                sum(r["dropped_claims"] for r in ok_rows)
                + sum(r["rejected_claims"] for r in ok_rows)
                + sum(r["unsupported_final_claims"] for r in ok_rows)
            )
            / draft,
            1,
        )
        if draft
        else None,
        "claims_rejected_by_support_check": sum(r["rejected_claims"] for r in ok_rows),
        "claims_kept_with_a_new_citation": sum(r["recited_claims"] for r in ok_rows),
        "open_questions_settled_by_the_documents": sum(r["questions_settled"] for r in ok_rows),
        "label_repairs": sum(r["label_repairs"] for r in ok_rows),
        "citation_recall_pct": _pct([r["citation_recall"] for r in ok_rows if r["citation_recall"] is not None]),
        "not_allowed_detection_pct": _pct([r["not_allowed_detected"] for r in ok_rows if r["not_allowed_detected"] is not None]),
        "open_question_detection_pct": _pct([r["open_question_detected"] for r in ok_rows if r["open_question_detected"] is not None]),
        "stale_citation_scenarios": sum(1 for r in ok_rows if r["stale_citations"]),
        "cost_per_answer_usd": round(statistics.mean(r["cost_usd"] for r in ok_rows), 6) if ok_rows else None,
        "cost_by_step_usd": {k: round(statistics.mean(r["cost_by_step_usd"].get(k, 0.0) for r in ok_rows), 6) for k in step_keys},
        "avg_input_tokens": int(statistics.mean(r["input_tokens"] for r in ok_rows)) if ok_rows else None,
        "avg_output_tokens": int(statistics.mean(r["output_tokens"] for r in ok_rows)) if ok_rows else None,
        "latency_p50_s": round(_percentile(latencies, 0.5), 1) if latencies else None,
        "latency_p95_s": round(_percentile(latencies, 0.95), 1) if latencies else None,
    }
    return {"summary": summary, "rows": all_rows}


def _failed_row(sc: EvalScenario, exc: Exception) -> dict:
    return {
        "id": sc.id,
        "tags": list(sc.tags),
        "key_point_coverage": 0.0,
        "accuracy": 0.0,
        "key_points_missed": [kp["point"] for kp in sc.key_points],
        "forbidden_stated": [],
        "citation_recall": None,
        "latency_ms": 0,
        "error": f"{type(exc).__name__}: {exc}",
    }


def run_dir(root: pathlib.Path, label: str) -> pathlib.Path:
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    target = root / f"{stamp}-{label}"
    target.mkdir(parents=True, exist_ok=True)
    return target


async def evaluate_cache(
    agent: ComplianceAgent, scenarios: list[EvalScenario], burst: EvalScenario, concurrency: int, max_cost_usd: float
) -> dict:
    import time

    def to_row(sc: EvalScenario, res: AgentResult) -> dict:
        usage = res.response.usage
        return {"id": sc.id, "cached": res.cached, "cost_usd": usage.cost_usd, "model_calls": len(usage.models), "latency_ms": usage.latency_ms}

    cold = [to_row(sc, await agent.run(sc.scenario, max_cost_usd)) for sc in scenarios]
    warm = [to_row(sc, await agent.run(sc.scenario, max_cost_usd)) for sc in scenarios]

    t0 = time.perf_counter()
    results = await asyncio.gather(*(agent.run(burst.scenario, max_cost_usd) for _ in range(concurrency)))
    wall_ms = int((time.perf_counter() - t0) * 1000)
    burst_rows = [to_row(burst, res) for res in results]

    def total(rows: list[dict], key: str) -> float:
        return round(sum(r[key] for r in rows), 6)

    return {
        "summary": {
            "cold": {
                "requests": len(cold),
                "cost_usd": total(cold, "cost_usd"),
                "model_calls": total(cold, "model_calls"),
                "latency_p50_ms": _percentile([r["latency_ms"] for r in cold], 0.5),
            },
            "warm": {
                "requests": len(warm),
                "hits": sum(r["cached"] for r in warm),
                "cost_usd": total(warm, "cost_usd"),
                "model_calls": total(warm, "model_calls"),
                "latency_p50_ms": _percentile([r["latency_ms"] for r in warm], 0.5),
            },
            "burst": {
                "concurrent_identical_requests": concurrency,
                "pipeline_runs": sum(not r["cached"] for r in burst_rows),
                "model_calls": total(burst_rows, "model_calls"),
                "cost_usd": total(burst_rows, "cost_usd"),
                "wall_ms": wall_ms,
            },
        },
        "rows": cold + warm + burst_rows,
    }


def max_in_window(times: list[float], window_s: float = 60.0) -> int:
    ordered, best, lo = sorted(times), 0, 0
    for hi, ts in enumerate(ordered):
        while ts - ordered[lo] >= window_s:
            lo += 1
        best = max(best, hi - lo + 1)
    return best


async def evaluate_load(
    agent: ComplianceAgent, router, scenarios: list[EvalScenario], concurrency: int, max_cost_usd: float
) -> dict:
    import time

    picked = [scenarios[idx % len(scenarios)] for idx in range(concurrency)]

    async def one(sc: EvalScenario) -> dict:
        t0 = time.perf_counter()
        try:
            res = await agent.run(sc.scenario, max_cost_usd)
        except Exception as exc:
            return {"id": sc.id, "ok": False, "error": type(exc).__name__, "latency_ms": int((time.perf_counter() - t0) * 1000)}
        usage = res.response.usage
        return {
            "id": sc.id,
            "ok": True,
            "latency_ms": usage.latency_ms,
            "cost_usd": usage.cost_usd,
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "models": [m.model for m in usage.models],
        }

    offset = len(router.records)
    t0 = time.perf_counter()
    rows = await asyncio.gather(*(one(sc) for sc in picked))
    wall_ms = int((time.perf_counter() - t0) * 1000)
    records = list(router.records)[offset:]

    ok = [r for r in rows if r["ok"]]
    per_model: dict[str, dict] = {}
    for rec in records:
        bucket = per_model.setdefault(rec.model_id, {"attempts": 0, "ok": 0, "errors": {}, "starts": []})
        bucket["attempts"] += 1
        bucket["starts"].append(rec.started)
        if rec.outcome == "ok":
            bucket["ok"] += 1
        else:
            bucket["errors"][rec.outcome] = bucket["errors"].get(rec.outcome, 0) + 1
    limits = {mid: router.models[mid].requests_per_minute for mid in per_model}
    models_summary = {
        mid: {
            "attempts": m["attempts"],
            "ok": m["ok"],
            "errors": m["errors"],
            "max_requests_in_any_60s": max_in_window(m["starts"]),
            "rpm_limit": limits[mid],
        }
        for mid, m in per_model.items()
    }
    primary = {s: router.chains[s][0] for s in router.chains}
    fallback_count = sum(1 for rec in records if rec.outcome == "ok" and rec.model_id != primary[rec.step])
    latencies = [r["latency_ms"] for r in ok]
    return {
        "summary": {
            "concurrent_requests": concurrency,
            "succeeded": len(ok),
            "failed": {e: sum(1 for r in rows if r.get("error") == e) for e in {r.get("error") for r in rows if not r["ok"]}},
            "wall_s": round(wall_ms / 1000, 1),
            "latency_p50_s": round(_percentile(latencies, 0.5) / 1000, 1) if latencies else None,
            "latency_p95_s": round(_percentile(latencies, 0.95) / 1000, 1) if latencies else None,
            "chains": router.chains["plan"],
            "calls_served_by_fallback": fallback_count,
            "calls_diverted_at_rate_limit": {m: n for m, n in router.diverted.items() if n},
            "models": models_summary,
            "rate_limits_respected": all(v["max_requests_in_any_60s"] <= v["rpm_limit"] for v in models_summary.values()),
            "token_totals_match": router.meter.input_tokens == sum(r.input_tokens for r in records)
            and router.meter.output_tokens == sum(r.output_tokens for r in records),
            "meter_input_tokens": router.meter.input_tokens,
            "meter_output_tokens": router.meter.output_tokens,
            "cost_overruns": router.overruns,
        },
        "rows": rows,
    }

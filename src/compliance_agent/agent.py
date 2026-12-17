"""Compliance pipeline: understand (LLM) -> retrieve (hybrid + optional rerank) -> draft (LLM) -> verify."""

import asyncio
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
import hashlib
import json
import logging
import pathlib
import re
import time

from pydantic import BaseModel, ValidationError

from compliance_agent.citations import locate_quote
from compliance_agent.contracts import (
    MAX_SCENARIO_CHARS,
    Citation,
    DraftCitation,
    DraftPlan,
    ModelUse,
    NotAllowed,
    OpenQuestion,
    PlanResponse,
    PlanStep,
    QueryDecomposition,
    Usage,
)
from compliance_agent.manifest import RuleManifest
from compliance_agent.providers import LLMError, LLMTimeout, ModelSpec, extract_json_object
from compliance_agent.providers.meter import RAISE_CAP_HINT, BudgetExceeded, RequestBudget, RequestCapExceeded
from compliance_agent.providers.router import CHARS_PER_TOKEN_WORST_CASE, ModelRouter, estimate_tokens
from compliance_agent.reranker import Reranker
from compliance_agent.response_cache import ResponseCache, fingerprint
from compliance_agent.store import PassageStore, TextPassage

logger = logging.getLogger(__name__)

STEPS = ("decompose", "plan", "verify")
UNDERSTAND_TIME_SHARE = 0.2

PER_QUERY_K = 80
RETRIEVE_RRF_K = 15
SCENARIO_QUERY_WEIGHT = 1.5
TOP_QUERY_HIT_BOOST = 0.15
MAX_SOURCES = 40
SOURCE_CHAR_BUDGET = 24_000
MAX_CHUNKS_PER_DOC_PASS1 = 10
SUPPORT_CTX_CHAR_BUDGET = 7_500
PASSAGE_HEADER_EXTRA_CHARS = 160

DECOMPOSE_MAX_TOKENS = 3072
DRAFT_MAX_TOKENS = 8192
VERIFY_MAX_TOKENS = 2048
CALL_ATTEMPTS = 2

__all__ = ["BudgetExceeded", "ComplianceAgent", "ModelOutputError", "ModelRouter", "AgentResult", "chains_for_steps"]


class ModelOutputError(Exception):
    """Raised when a model fails to emit schema-valid JSON after a repair attempt."""


DECOMPOSE_SYSTEM = """You prepare search queries over Indian SEBI and NSE regulatory documents on \
algorithmic trading, API trading, algo providers, research analysts, market infrastructure, and stock brokers.{catalog_block}

Given a business scenario, write 4 to 6 short, focused search queries (each 4 to 8 words; no long \
keyword lists) that together retrieve every rule deciding whether and how the scenario can be done. Cover \
only topics relevant to the scenario, including as applicable:
- registration, empanelment, or exemptions for each participant, plus required submissions, audits, and timelines
- strategy classification (disclosed/white-box vs undisclosed/black-box), Research Analyst rules, and testing or simulation duties
- order-speed thresholds, tagging rules, restricted order types, segment-specific bans, and stated penalties or caps
- technical controls (authentication, IP or server hosting rules, audit trails, eligibility restrictions, and sharing rules)
- amendments, corrigenda, consolidated replacements, or uncertain tracked-changes drafts that modify earlier clauses

Return only JSON: {"queries": ["...", "..."]}"""


def _build_decompose_prompt(store: object, manifest: RuleManifest) -> str:
    catalog_txt = store.catalog(manifest) if hasattr(store, "catalog") else ""
    catalog_section = f"\n\nIn-force documents and sections in the index:\n{catalog_txt}" if catalog_txt else ""
    return DECOMPOSE_SYSTEM.replace("{catalog_block}", catalog_section)


PLAN_SYSTEM = """You are a compliance planner for Indian securities rules (SEBI and NSE). You are \
given a business scenario and numbered SOURCES. Each source shows its document, page, precedence \
note, and optional section heading.

Rules:
1. Use ONLY the sources. Never use outside knowledge. If the sources do not settle a point the \
scenario asks or hinges on, put it in open_questions instead of guessing.
2. Every plan step and every not_allowed item must cite at least one source, using its label \
(e.g. "S3") and a short quote (one sentence or less) copied word for word from the passage text \
under that [S#] header. Never quote the header line itself.
3. Precedence: a superseding or amending document prevails over the document it amends; a FAQ \
is lower authority than the circulars; regulations prevail over circulars; an uncertain draft \
never overrides an in-force circular (and if a point rests solely on an uncertain document, state \
that clearly). Inside one consolidated circular, updated operative clauses prevail over earlier \
sample templates or annexures when limits differ. Whenever a source's `[S#]` header shows \
`amended by <doc> (<scope>)`, NEVER copy the older pre-amendment requirement on `<scope>` as a \
blanket rule — discard the overridden wording, apply ONLY the amending circular's narrower scope \
or prohibition instead, and in "why" name the prevailing document and the earlier one it overrides. \
In particular, when an amending circular restricts a control or prerequisite to a qualified subset \
of investors and forbids giving it to ordinary platform users, never instruct ordinary platform end \
users to provide it — state whose infrastructure or credentials apply under the latest rule.
4. plan: the concrete, atomic steps and conditions needed to handle the scenario compliantly. Keep \
each step focused on one specific requirement, exemption, or condition rather than bundling unrelated \
parties or rules. Cover cleanly as supported by the sources:
- who must register or be empanelled, and with whom (for example Exchange empanelment vs SEBI \
registration — state clearly when only Exchange empanelment applies and when SEBI registration applies \
to a specific category such as undisclosed-logic strategies);
- eligibility criteria, required applications/certificates, operational controls, hosting location, \
and stated timelines or milestones;
- both sides of any numeric threshold or rule split, full regulatory identifiers/codes, testing \
obligations or exemptions, and principal-vs-agent responsibility.
Apply every rule strictly to the actor and scope it is written for. When multiple sources discuss \
credentials, infrastructure, or controls, verify across ALL sources — especially any newer narrowing \
circular — which actor owns each requirement instead of merging earlier broad language onto the wrong \
party or end user. Never invent conditional exceptions that contradict the scenario's facts.
5. not_allowed: anything in the scenario the rules prohibit, including any stated monetary penalties, \
caps, or suspension/revocation consequences (check [TABLES] passages too), paired with the nearest \
compliant alternative supported by the sources.
6. open_questions: only points the scenario asks about or depends on that the sources leave unstated. \
Never infer permission, prohibition, fee waiver, or automatic surrender from silence: state what the \
sources do specify and raise the unstated part here. If the scenario involves a novel tool, workflow, \
or setup that no source defines or addresses, do not claim in plan or not_allowed that it disqualifies \
or satisfies the rule; state the general rule neutrally and leave the unaddressed classification to \
open_questions. Do not ask about details the scenario did not raise or question figures already settled \
in the sources. Return [] if everything is settled.

Return only JSON with this shape:
{"plan": [{"step": "...", "why": "...", "citations": [{"source": "S1", "quote": "..."}]}],
 "not_allowed": [{"what": "...", "alternative": "...", "citations": [{"source": "S2", "quote": "..."}]}],
 "open_questions": [{"question": "...", "why_unclear": "..."}]}"""


SUPPORT_SYSTEM = """You check a compliance answer against its sources. For each numbered claim you \
get the claim, the exact text quoted from the cited document (with document, page, and optional \
section heading), and surrounding excerpt context from that passage when available. Decide whether \
the cited quote and passage context support the claim: they must state it or directly imply it for \
the same actor and section. Accept clear paraphrases (such as "excluded" for "not required to \
participate") when grounded in the quoted text or context. Note that an in-force document citing an \
older circular reference inside its own text is still valid support unless the cited document itself \
is marked superseded. A claim that contrasts the rule with what the scenario proposes is supported \
when the rule itself comes from the quote.
Reject (supported=false) when the quote and context are on a different topic, apply a rule to a \
different actor or section than it is written for, rely on a document explicitly marked superseded, \
infer a fee, prohibition, permission or consequence from silence, or add numbers, dates or time \
limits the source does not state.
Return only JSON: {"results": [{"id": 1, "supported": true}, ...]}"""

RESOLVE_SYSTEM = """You check open questions from a compliance answer against passages of Indian \
SEBI and NSE regulatory documents (showing document, page, and section heading). Each numbered \
QUESTION claims the documents leave a point open, and names the passages found for it.

Mark settled=true ONLY if one of its passages directly states the answer (the number, threshold, \
rule, prohibition or yes/no) for the same actor and the same condition the question asks about. \
Mark settled=false when the passages only cover a different actor or section, a more general \
case than the one asked, or say nothing about it. Never infer an answer from silence.

For a settled question give the subject (the specific thing the question asks about, copied from \
the question: a named tool, product, market, event, threshold or condition), the passage label, a \
quote of one sentence or less copied word for word from that passage body, and a one-sentence answer \
stating only what that quote supports.
Return only JSON: {"results": [{"id": 1, "settled": true, "subject": "...", "source": "P2", "quote": "...", \
"answer": "..."}, {"id": 2, "settled": false}]}"""

OPEN_FILTER_SYSTEM = """You review the open questions at the end of a compliance answer about Indian \
SEBI and NSE rules. An open question must be a point where the rules themselves are silent or \
contradict each other on something the scenario needs. You get the scenario, the answer's plan and \
not-allowed items, and the numbered open questions with the reason each was raised.

Give each question one type:
- gap: the rules are silent or contradict each other on a requirement the scenario needs, \
including whether a novel tool, method, or product arrangement in the scenario meets a regulatory \
definition or category when the rules neither address nor classify that case.
- answered: the plan, the not-allowed items or the stated reason already give the answer.
- reference: it asks for the contents of a form, annexure, format, checklist or other document the \
rules point to; the requirement (use or follow that document) is already the answer.
- delegated: the rules say who sets the value or decides the detail (for example a broker's own \
limits, or a figure an exchange publishes or a regulator prescribes from time to time).
- scenario_fact: it turns on an unstated fact about the people or business while the legal rules for \
each case are clear; do NOT use scenario_fact when the scenario already states the setup and the \
open point is how the rules classify it.
- commercial: business terms between the parties that no rule fixes.
A question asking for more detail than the rules give about a requirement they explicitly cover \
(its exact form field, format, procedural detail, or sub-checklist) is reference or delegated, not \
gap. Choose gap when the legal outcome depends on an unstated rule or unaddressed classification.

Return only JSON: {"results": [{"id": 1, "type": "gap"}, ...]}"""

_SUBJECT_STOPWORDS = frozenset(
    "the a an of for to in on by with and or is are be does do can what which who whether any this that "
    "its their under as at from it".split()
)


def _passage_names_subject(subject: str, question: str, passage: str) -> bool:
    """Verify the subject originates in the question and is explicitly referenced in the passage."""
    tokens = [w for w in re.findall(r"[a-z0-9]+", subject.lower()) if w not in _SUBJECT_STOPWORDS and len(w) > 1]
    if not tokens:
        return False
    q_low, p_low = question.lower(), passage.lower()
    if not all(re.search(rf"\b{re.escape(w)}", q_low) for w in tokens):
        return False
    hits = sum(1 for w in tokens if re.search(rf"\b{re.escape(w)}s?\b", p_low))
    return hits >= max(1, (len(tokens) + 1) // 2)


RESOLVE_PASSAGES = 4

NO_SUPPORTED_PLAN = OpenQuestion(
    question="Can a compliant plan for this scenario be established from the documents?",
    why_unclear=(
        "The passages found in the documents do not state a rule that settles this scenario, so no plan "
        "is given rather than an unsupported one."
    ),
)


class _Verdict(BaseModel):
    id: int
    supported: bool


class _Verdicts(BaseModel):
    results: list[_Verdict]


class _Resolution(BaseModel):
    id: int
    settled: bool
    subject: str = ""
    source: str = ""
    quote: str = ""
    answer: str = ""


class _Resolutions(BaseModel):
    results: list[_Resolution]


class _QuestionType(BaseModel):
    id: int
    type: str


class _QuestionTypes(BaseModel):
    results: list[_QuestionType]


@dataclass
class AgentResult:
    response: PlanResponse
    sources: list[TextPassage]
    dropped: list[dict]
    cached: bool = False
    cost_by_step: dict[str, float] = field(default_factory=dict)


class ComplianceAgent:
    def __init__(
        self,
        store: PassageStore,
        manifest: RuleManifest,
        router: ModelRouter,
        cache: "ResponseCache[AgentResult] | None" = None,
        request_timeout_s: float | None = None,
        reranker: Reranker | None = None,
        max_sources: int = MAX_SOURCES,
        answer_checks: bool = False,
    ) -> None:
        self._answer_checks = answer_checks
        self._request_timeout_s = request_timeout_s
        self._reranker = reranker if reranker is not None and reranker.active else None
        self._max_sources = max_sources
        self.rerank_stats = {"reranked": 0, "fell_back": 0}
        missing = set(STEPS) - set(router.chains)
        if missing:
            raise ValueError(f"no model configured for steps: {sorted(missing)}")
        self._store = store
        self._manifest = manifest
        self._router = router
        self.chains = {step: list(router.chains[step]) for step in STEPS}
        self._allowed_docs = {doc for doc in manifest.docs if manifest.in_force(doc)}
        self._cache = cache
        self._decompose_system = _build_decompose_prompt(store, manifest)

        def worst_tokens(char_count: int) -> int:
            return int(char_count / CHARS_PER_TOKEN_WORST_CASE) + 16

        self._decompose_input_tokens = worst_tokens(len(self._decompose_system) + MAX_SCENARIO_CHARS + 100)
        max_hdr_chars = PASSAGE_HEADER_EXTRA_CHARS + max(
            (len(doc) + len(manifest.annotation(doc)) for doc in self._allowed_docs), default=0
        )
        self._draft_input_tokens = worst_tokens(
            len(PLAN_SYSTEM) + MAX_SCENARIO_CHARS + SOURCE_CHAR_BUDGET + max_hdr_chars * max_sources + 100
        )
        self._support_input_tokens = worst_tokens(len(SUPPORT_SYSTEM) + SUPPORT_CTX_CHAR_BUDGET) + DRAFT_MAX_TOKENS
        self._resolve_input_tokens = worst_tokens(len(RESOLVE_SYSTEM) + SOURCE_CHAR_BUDGET)
        self._filter_input_tokens = worst_tokens(len(OPEN_FILTER_SYSTEM) + MAX_SCENARIO_CHARS) + DRAFT_MAX_TOKENS
        self._page_chunks: dict[tuple[str, int], list[TextPassage]] | None = None
        primary_decompose = next((m.id for m in router.chain("decompose") if router.usable(m)), self.chains["decompose"][0])
        self.decompose_fingerprint = fingerprint({"prompt": self._decompose_system, "model": primary_decompose})
        self.config_fingerprint = fingerprint(
            {
                "prompts": [self._decompose_system, PLAN_SYSTEM, SUPPORT_SYSTEM, RESOLVE_SYSTEM, OPEN_FILTER_SYSTEM],
                "models": {
                    step: [[m.id, m.api, m.base_url, m.model, m.sampling(), m.extra_body] for m in router.chain(step)]
                    for step in STEPS
                },
                "retrieval": [
                    PER_QUERY_K,
                    RETRIEVE_RRF_K,
                    SCENARIO_QUERY_WEIGHT,
                    TOP_QUERY_HIT_BOOST,
                    max_sources,
                    SOURCE_CHAR_BUDGET,
                    MAX_CHUNKS_PER_DOC_PASS1,
                ],
                "rerank": [reranker.cfg.model, reranker.cfg.base_url, reranker.cfg.pool_k] if self._reranker else None,
                "index": getattr(store, "fingerprint", None),
                "manifest": [manifest.as_of, hashlib.sha256(repr(sorted(manifest.docs.items())).encode()).hexdigest()],
            }
        )

    def _draft_and_checks_usd(self, draft_input_tokens: int, whole_chain: bool) -> float:
        rt = self._router
        return (
            rt.worst_call_usd("plan", draft_input_tokens, DRAFT_MAX_TOKENS, whole_chain)
            + rt.worst_call_usd("verify", self._support_input_tokens, VERIFY_MAX_TOKENS, whole_chain)
            + rt.worst_call_usd("verify", self._resolve_input_tokens, VERIFY_MAX_TOKENS, whole_chain)
            + (
                rt.worst_call_usd("verify", self._filter_input_tokens, VERIFY_MAX_TOKENS, whole_chain)
                if self._answer_checks
                else 0.0
            )
        )

    def answer_cost_bound(self) -> float:
        """Compute upper-bound USD cost for a single full request across configured model chains."""
        decompose_usd = self._router.worst_call_usd("decompose", self._decompose_input_tokens, DECOMPOSE_MAX_TOKENS, True)
        return CALL_ATTEMPTS * (decompose_usd + self._draft_and_checks_usd(self._draft_input_tokens, True))

    def checked_answer_usd(self) -> float:
        """Compute primary-chain worst-case cost for one unretried checked answer."""
        decompose_usd = self._router.worst_call_usd("decompose", self._decompose_input_tokens, DECOMPOSE_MAX_TOKENS)
        return decompose_usd + self._draft_and_checks_usd(self._draft_input_tokens, False)

    def _ensure_checks_affordable(self, budget: RequestBudget, draft_input_tokens: int) -> None:
        required = self._draft_and_checks_usd(draft_input_tokens, False)
        available = budget.cap_usd - budget.spent_usd - budget.reserved_usd
        if required > available:
            raise RequestCapExceeded(
                f"this request's cost cap (${budget.cap_usd:.4f}) is too low for a checked answer with the configured "
                f"models: the draft and its checks may cost up to ${required:.4f} and ${budget.spent_usd:.4f} is "
                f"already spent. {RAISE_CAP_HINT}"
            )

    async def run(self, scenario: str, max_cost_usd: float) -> AgentResult:
        """Execute or serve from cache a compliance plan for `scenario`."""
        if self._cache is None:
            return await self._execute(scenario, max_cost_usd)
        t0 = time.perf_counter()
        cache_key = self._cache.key(scenario, self.config_fingerprint)
        result, cache_hit = await self._cache.get_or_compute(
            cache_key, lambda: self._execute(scenario, max_cost_usd), rerun_on=(BudgetExceeded,)
        )
        if not cache_hit:
            return result
        cloned = result.response.model_copy(deep=True)
        cloned.usage = Usage(latency_ms=int((time.perf_counter() - t0) * 1000))
        return AgentResult(response=cloned, sources=result.sources, dropped=result.dropped, cached=True)

    async def _execute(self, scenario: str, max_cost_usd: float) -> AgentResult:
        t0 = time.perf_counter()
        req_deadline = None if self._request_timeout_s is None else time.monotonic() + self._request_timeout_s
        budget = RequestBudget(cap_usd=max_cost_usd, deadline=req_deadline)

        query_list = await self._understand(scenario, budget)
        sources = await self.select_sources(scenario, query_list, budget)

        if not sources:
            response = PlanResponse(plan=[], not_allowed=[], open_questions=[NO_SUPPORTED_PLAN], usage=Usage())
            audit_log: list[dict] = []
        else:
            draft_user = (
                f"Today's date: {self._manifest.as_of}\n\nScenario:\n{scenario}\n\n"
                f"SOURCES:\n{self._format_sources(sources)}"
            )
            self._ensure_checks_affordable(budget, estimate_tokens(PLAN_SYSTEM) + estimate_tokens(draft_user))
            draft_payload = await self._call_json("plan", PLAN_SYSTEM, draft_user, DraftPlan, budget, DRAFT_MAX_TOKENS)

            response, audit_log = self._verify(draft_payload, sources)
            rejected = await self._check_support(response, audit_log, budget, scenario=scenario, sources=sources)
            for item in rejected:
                label = item.step if isinstance(item, PlanStep) else f"Not allowed: {item.what}"
                audit_log.append({"kind": "claim_rejected", "claim": label})
            await self._resolve(response, audit_log, budget)
            fix_registration_parties(response, self._chunks_of_page, audit_log)
            if self._answer_checks:
                await self._filter_open_questions(response, audit_log, budget, scenario)
            self._name_relied_on(response)
            name_source_labels(response, sources, self._manifest)
            if not response.plan and not response.not_allowed:
                response.open_questions.append(NO_SUPPORTED_PLAN)

        response.usage = Usage(
            cost_usd=round(budget.spent_usd, 6),
            input_tokens=budget.input_tokens,
            output_tokens=budget.output_tokens,
            latency_ms=int((time.perf_counter() - t0) * 1000),
            models=[ModelUse(step=step, model=model_id) for step, model_id in budget.calls],
        )
        return AgentResult(response=response, sources=sources, dropped=audit_log, cost_by_step=dict(budget.cost_by_step))

    async def _understand(self, scenario: str, budget: RequestBudget) -> list[str]:
        saved_deadline = budget.deadline
        if saved_deadline is not None and self._request_timeout_s:
            budget.deadline = min(saved_deadline, time.monotonic() + UNDERSTAND_TIME_SHARE * self._request_timeout_s)
        try:
            return await self.decompose(scenario, budget)
        except LLMTimeout as exc:
            logger.warning("decompose: no model answered in time (%s); searching with scenario text", exc)
            return [scenario]
        finally:
            budget.deadline = saved_deadline

    async def decompose(self, scenario: str, budget: RequestBudget | None = None) -> list[str]:
        """Generate focused search queries from `scenario` (scenario text is always first)."""
        budget = budget or RequestBudget(cap_usd=float("inf"))
        parsed = await self._call_json(
            "decompose", self._decompose_system, f"Scenario:\n{scenario}", QueryDecomposition, budget, DECOMPOSE_MAX_TOKENS
        )
        return [scenario, *parsed.queries[:6]]

    async def select_sources(
        self, scenario: str, queries: list[str], budget: RequestBudget | None = None
    ) -> list[TextPassage]:
        if self._reranker is not None:
            reranked = await self._rerank(scenario, queries, budget or RequestBudget(cap_usd=float("inf")))
            if reranked is not None:
                self.rerank_stats["reranked"] += 1
                return reranked
            self.rerank_stats["fell_back"] += 1
        return await asyncio.to_thread(self.retrieve, queries)

    def _pool(self, queries: list[str], k: int) -> list[TextPassage]:
        candidates: dict[str, TextPassage] = {}
        for query in queries:
            for passage in self._store.search(query, self._allowed_docs, k=k):
                candidates.setdefault(passage.id, passage)
        return list(candidates.values())

    async def _rerank(self, scenario: str, queries: list[str], budget: RequestBudget) -> list[TextPassage] | None:
        reranker = self._reranker
        assert reranker is not None
        pool = await asyncio.to_thread(self._pool, queries, reranker.cfg.pool_k)
        if not pool:
            return None
        passages_txt = [p.text for p in pool]
        try:
            reservation = await self._router.meter.reserve(
                budget, reranker.cfg.cost_usd(reranker.estimate_tokens(scenario, passages_txt))
            )
        except BudgetExceeded:
            return None
        ranking = await reranker.rerank(scenario, passages_txt)
        if ranking is None:
            await self._router.meter.settle(budget, reservation, 0.0)
            return None
        spent = reranker.cfg.cost_usd(ranking.tokens)
        await self._router.meter.settle(budget, reservation, spent)
        budget.calls.append(("rerank", reranker.cfg.model))
        budget.cost_by_step["rerank"] = budget.cost_by_step.get("rerank", 0.0) + spent
        picked = self._pack_sources(pool[idx] for idx in ranking.order)
        return sorted(picked, key=lambda item: self._manifest.uncertain(item.doc))

    def _pack_sources(self, candidates: Iterable[TextPassage], max_per_doc: int | None = None) -> list[TextPassage]:
        """Select up to `self._max_sources` passages fitting within `SOURCE_CHAR_BUDGET` with optional pass-1 per-doc diversity."""
        picked: list[TextPassage] = []
        overflow: list[TextPassage] = []
        doc_counts: dict[str, int] = {}
        used_chars = 0
        for item in candidates:
            if len(picked) >= self._max_sources:
                break
            if max_per_doc is not None and doc_counts.get(item.doc, 0) >= max_per_doc:
                overflow.append(item)
                continue
            if used_chars + len(item.text) > SOURCE_CHAR_BUDGET:
                continue
            picked.append(item)
            doc_counts[item.doc] = doc_counts.get(item.doc, 0) + 1
            used_chars += len(item.text)
        for item in overflow:
            if len(picked) >= self._max_sources:
                break
            if used_chars + len(item.text) > SOURCE_CHAR_BUDGET:
                continue
            picked.append(item)
            used_chars += len(item.text)
        return picked

    def retrieve(self, queries: list[str]) -> list[TextPassage]:
        """Fuse hybrid search rankings across queries via weighted reciprocal-rank fusion."""
        rrf_scores: dict[str, float] = {}
        passages_by_id: dict[str, TextPassage] = {}
        for q_idx, query in enumerate(queries):
            weight = SCENARIO_QUERY_WEIGHT if q_idx == 0 else 1.0
            for rank, item in enumerate(self._store.search(query, self._allowed_docs, k=PER_QUERY_K)):
                bonus = (TOP_QUERY_HIT_BOOST / (rank + 1)) if rank < 3 else 0.0
                rrf_scores[item.id] = rrf_scores.get(item.id, 0.0) + weight / (RETRIEVE_RRF_K + rank + 1) + bonus
                passages_by_id[item.id] = item
        ordered = sorted(
            passages_by_id.values(),
            key=lambda item: -(0.65 if self._manifest.uncertain(item.doc) else 1.0) * rrf_scores[item.id],
        )
        # Ensure active amending circulars for top-ranked sources enter the 24k context alongside older clauses.
        if len(ordered) >= 10 and hasattr(self._store, "embed_query") and hasattr(self._store, "nearest_in_doc"):
            base_query = queries[0] if queries else ""
            top_docs = {item.doc for item in ordered[:15]}
            already_prominent = {item.doc for item in ordered[:12]}
            added = False
            for doc in list(top_docs):
                meta = self._manifest.docs.get(doc)
                if meta is None:
                    continue
                doc_score = max((rrf_scores[item.id] for item in ordered if item.doc == doc), default=0.0)
                for amend in meta.amended_by:
                    if amend.by not in self._allowed_docs or amend.by in already_prominent:
                        continue
                    already_prominent.add(amend.by)
                    q_vec = self._store.embed_query(f"{amend.scope} {base_query}".strip())
                    for hit in self._store.nearest_in_doc(amend.by, q_vec, k=2):
                        passages_by_id.setdefault(hit.id, hit)
                        if rrf_scores.get(hit.id, 0.0) < doc_score:
                            rrf_scores[hit.id] = doc_score
                            added = True
            if added:
                ordered = sorted(
                    passages_by_id.values(),
                    key=lambda item: -(0.65 if self._manifest.uncertain(item.doc) else 1.0) * rrf_scores[item.id],
                )
        return self._pack_sources(ordered, max_per_doc=MAX_CHUNKS_PER_DOC_PASS1)

    def _passage_header(self, label: str, passage: TextPassage) -> str:
        page_str = f"pages {passage.page}-{passage.pages[-1]}" if passage.page_starts else f"page {passage.page}"
        sec_str = f" | section: {passage.heading}" if passage.heading else ""
        return f"[{label}] {passage.doc}, {page_str} | {self._manifest.annotation(passage.doc)}{sec_str}"

    def _format_sources(self, sources: list[TextPassage]) -> str:
        return "\n\n".join(
            f"{self._passage_header(f'S{idx}', item)}\n{item.text.strip()}" for idx, item in enumerate(sources, start=1)
        )

    def _verify(self, draft: DraftPlan, sources: list[TextPassage]) -> tuple[PlanResponse, list[dict]]:
        by_label = {f"S{idx}": item for idx, item in enumerate(sources, start=1)}
        audit_log: list[dict] = []

        def resolve_citation(cit: DraftCitation) -> tuple[TextPassage, tuple[str, int]] | None:
            direct = by_label.get(cit.source.strip().strip("[]").upper())
            if direct and (hit := locate_quote(cit.quote, direct.text)):
                return direct, hit
            matches = [(src, h) for src in sources if src is not direct and (h := locate_quote(cit.quote, src.text))]
            if matches:
                best = min(matches, key=lambda pair: self._manifest.uncertain(pair[0].doc))
                audit_log.append({"kind": "label_repaired", "source": cit.source, "to": best[0].id})
                return best
            return None

        def verify_list(cits: list[DraftCitation]) -> list[Citation]:
            verified: list[Citation] = []
            for cit in cits:
                located = resolve_citation(cit)
                if located:
                    passage, (verbatim, offset) = located
                    verified.append(Citation(document=passage.doc, page=passage.page_at(offset), quote=verbatim))
                else:
                    audit_log.append({"kind": "citation", "source": cit.source, "quote": cit.quote})
            return verified

        plan_steps = []
        for step in draft.plan:
            verified_cits = verify_list(step.citations)
            if verified_cits:
                plan_steps.append(PlanStep(step=step.step, why=step.why, citations=verified_cits))
            else:
                audit_log.append({"kind": "plan_step", "step": step.step})

        not_allowed_items = []
        for item in draft.not_allowed:
            verified_cits = verify_list(item.citations)
            if verified_cits:
                not_allowed_items.append(NotAllowed(what=item.what, alternative=item.alternative, citations=verified_cits))
            else:
                audit_log.append({"kind": "not_allowed", "what": item.what})

        return PlanResponse(plan=plan_steps, not_allowed=not_allowed_items, open_questions=draft.open_questions, usage=Usage()), audit_log

    def _name_relied_on(self, response: PlanResponse) -> None:
        mentioned: set[str] = set()

        def build_notes(cits: list[Citation]) -> str:
            notes = []
            for cit in cits:
                if cit.document not in mentioned and (msg := self._manifest.relied_on(cit.document)):
                    mentioned.add(cit.document)
                    notes.append(msg)
            return " ".join(notes)

        for step in response.plan:
            if note := build_notes(step.citations):
                step.why = f"{step.why} {note}"
        for item in response.not_allowed:
            if note := build_notes(item.citations):
                item.alternative = f"{item.alternative} {note}"

    def _chunk_for_citation(self, cit: Citation, sources: Sequence[TextPassage]) -> TextPassage | None:
        pool: list[TextPassage] = list(sources)
        store_passages = getattr(self._store, "chunks", ())
        if store_passages:
            pool.extend(store_passages)
        for item in pool:
            if item.doc == cit.document and locate_quote(cit.quote, item.text):
                return item
        return None

    async def _judge_support(
        self,
        plan: list[PlanStep],
        not_allowed: list[NotAllowed],
        audit_log: list[dict],
        budget: RequestBudget,
        *,
        scenario: str = "",
        sources: Sequence[TextPassage] = (),
        keep_on_error: bool = False,
    ) -> tuple[list[PlanStep], list[NotAllowed], list[PlanStep | NotAllowed]]:
        claims = [(p.step, p.citations) for p in plan] + [(f"Not allowed: {n.what}", n.citations) for n in not_allowed]
        if not claims:
            return list(plan), list(not_allowed), []

        formatted_claims: list[str] = []
        ctx_chars_used = 0
        for idx, (claim_txt, cits) in enumerate(claims, start=1):
            refs: list[str] = []
            ctx_notes: list[str] = []
            seen_chunks: set[str] = set()
            for cit in cits:
                passage = self._chunk_for_citation(cit, sources)
                sec = f", section: {passage.heading}" if passage is not None and passage.heading else ""
                refs.append(f'"{cit.quote}" ({cit.document}, p.{cit.page}{sec})')
                if passage is not None and passage.id not in seen_chunks and ctx_chars_used < SUPPORT_CTX_CHAR_BUDGET:
                    seen_chunks.add(passage.id)
                    body = " ".join(passage.text.split())
                    if len(body) > len(cit.quote) + 40:
                        pos = body.lower().find(cit.quote.lower()[:40])
                        lo = max(0, (pos if pos >= 0 else 0) - 140)
                        hi = min(len(body), lo + 380)
                        snippet = f"[{passage.doc} p.{passage.page}] {body[lo:hi]}"
                        if ctx_chars_used + len(snippet) <= SUPPORT_CTX_CHAR_BUDGET:
                            ctx_notes.append(snippet)
                            ctx_chars_used += len(snippet)
            entry = f"{idx}. CLAIM: {claim_txt}\n   QUOTED: " + " | ".join(refs)
            if ctx_notes:
                entry += "\n   CONTEXT: " + " || ".join(ctx_notes)
            formatted_claims.append(entry)
        payload_txt = "\n\n".join(formatted_claims)

        try:
            verdicts = await self._call_json("verify", SUPPORT_SYSTEM, payload_txt, _Verdicts, budget, VERIFY_MAX_TOKENS)
        except (ModelOutputError, BudgetExceeded, LLMError) as exc:
            audit_log.append({"kind": "support_check_failed", "reason": type(exc).__name__})
            logger.warning(
                "support check skipped (%s: %s); claims %s unchecked",
                type(exc).__name__,
                exc,
                "returned" if keep_on_error else "removed",
            )
            if keep_on_error:
                return list(plan), list(not_allowed), []
            return [], [], [*plan, *not_allowed]
        unsupported_ids = {v.id for v in verdicts.results if not v.supported}

        rejected: list[PlanStep | NotAllowed] = []
        kept_plan: list[PlanStep] = []
        for idx, step in enumerate(plan, start=1):
            (rejected if idx in unsupported_ids else kept_plan).append(step)
        kept_na: list[NotAllowed] = []
        for idx, item in enumerate(not_allowed, start=len(plan) + 1):
            (rejected if idx in unsupported_ids else kept_na).append(item)
        return kept_plan, kept_na, rejected

    async def _check_support(
        self,
        response: PlanResponse,
        audit_log: list[dict],
        budget: RequestBudget,
        *,
        scenario: str = "",
        sources: Sequence[TextPassage] = (),
    ) -> list[PlanStep | NotAllowed]:
        kept_plan, kept_na, rejected = await self._judge_support(
            response.plan,
            response.not_allowed,
            audit_log,
            budget,
            scenario=scenario,
            sources=sources,
            keep_on_error=False,
        )
        response.plan, response.not_allowed = kept_plan, kept_na
        return rejected

    def _chunks_of_page(self, document: str, page: int) -> list[TextPassage]:
        if self._page_chunks is None:
            self._page_chunks = {}
            for item in getattr(self._store, "chunks", ()):
                pages = {item.page, *(pg for _, pg in getattr(item, "page_starts", ()) or ())}
                for pg in pages:
                    self._page_chunks.setdefault((item.doc, pg), []).append(item)
        return self._page_chunks.get((document, page), [])

    async def _filter_open_questions(
        self, response: PlanResponse, audit_log: list[dict], budget: RequestBudget, scenario: str
    ) -> None:
        questions = response.open_questions
        if not questions:
            return
        plan_txt = "\n".join(f"- {s.step}" for s in response.plan) or "- (none)"
        na_txt = "\n".join(f"- {n.what} -> {n.alternative}" for n in response.not_allowed) or "- (none)"
        q_txt = "\n".join(f"{idx}. QUESTION: {q.question}\n   REASON: {q.why_unclear}" for idx, q in enumerate(questions, 1))
        user_txt = f"Scenario:\n{scenario}\n\nPLAN:\n{plan_txt}\n\nNOT ALLOWED:\n{na_txt}\n\nOPEN QUESTIONS:\n{q_txt}"
        try:
            classified = await self._call_json("verify", OPEN_FILTER_SYSTEM, user_txt, _QuestionTypes, budget, VERIFY_MAX_TOKENS)
        except (ModelOutputError, BudgetExceeded, LLMError) as exc:
            audit_log.append({"kind": "open_question_filter_failed", "reason": type(exc).__name__})
            return
        kind_by_id = {row.id: row.type.strip().lower() for row in classified.results}
        kept: list[OpenQuestion] = []
        for idx, q in enumerate(questions, 1):
            q_kind = kind_by_id.get(idx, "gap")
            if q_kind == "gap":
                kept.append(q)
            else:
                audit_log.append({"kind": "open_question_removed", "type": q_kind, "question": q.question})
        response.open_questions = kept

    async def _resolve(self, response: PlanResponse, audit_log: list[dict], budget: RequestBudget) -> None:
        response.open_questions = [q for q in response.open_questions if q.question.strip() and q.why_unclear.strip()]
        candidates = list(response.open_questions)
        if not candidates:
            return

        def search_questions() -> list[list[TextPassage]]:
            return [self._store.search(q.question, self._allowed_docs, k=RESOLVE_PASSAGES) for q in candidates]

        labelled: dict[str, tuple[str, TextPassage]] = {}
        blocks = []
        for q_idx, (q_item, hits) in enumerate(zip(candidates, await asyncio.to_thread(search_questions)), start=1):
            labels = [labelled.setdefault(h.id, (f"P{len(labelled) + 1}", h))[0] for h in hits]
            blocks.append(f"{q_idx}. QUESTION: {q_item.question}\n   PASSAGES: {', '.join(labels) or 'none'}")
        passages_block = "\n\n".join(f"{self._passage_header(lbl, p)}\n{p.text.strip()}" for lbl, p in labelled.values())
        user_prompt = "ITEMS:\n" + "\n\n".join(blocks) + f"\n\nPASSAGES:\n{passages_block}"

        try:
            verdicts = {
                row.id: row
                for row in (await self._call_json("verify", RESOLVE_SYSTEM, user_prompt, _Resolutions, budget, VERIFY_MAX_TOKENS)).results
            }
        except (ModelOutputError, BudgetExceeded, LLMError) as exc:
            audit_log.append({"kind": "resolve_failed", "reason": type(exc).__name__})
            logger.warning("open-question check skipped (%s: %s); open questions returned as drafted", type(exc).__name__, exc)
            verdicts = {}
        by_label = {lbl: passage for lbl, passage in labelled.values()}

        def resolve_citation(res: _Resolution | None, q_text: str) -> Citation | None:
            if res is None or not res.settled:
                return None
            passage = by_label.get(res.source.strip().strip("[]").upper())
            if passage is None or not _passage_names_subject(res.subject, q_text, passage.text):
                audit_log.append({"kind": "question_settle_rejected", "question": q_text, "reason": "subject not in passage"})
                return None
            if hit := locate_quote(res.quote, passage.text):
                return Citation(document=passage.doc, page=passage.page_at(hit[1]), quote=hit[0])
            return None

        still_open: list[OpenQuestion] = []
        settled_pairs: list[tuple[PlanStep, OpenQuestion]] = []
        for q_idx, q_item in enumerate(candidates, start=1):
            verdict = verdicts.get(q_idx)
            cit = resolve_citation(verdict, q_item.question)
            if cit is not None and verdict is not None and verdict.answer.strip():
                step = PlanStep(
                    step=verdict.answer.strip(),
                    why=f"Settles a point first raised as open: {q_item.question}",
                    citations=[cit],
                )
                settled_pairs.append((step, q_item))
            else:
                still_open.append(q_item)

        if settled_pairs:
            settled_steps = [step for step, _ in settled_pairs]
            kept_steps, _, _ = await self._judge_support(
                settled_steps, [], audit_log, budget, sources=[p for _, p in labelled.values()], keep_on_error=False
            )
            kept_ids = {id(s) for s in kept_steps}
            for step, q_item in settled_pairs:
                if id(step) in kept_ids:
                    response.plan.append(step)
                    audit_log.append({"kind": "question_settled", "question": q_item.question})
                else:
                    still_open.append(q_item)
                    audit_log.append({"kind": "question_settle_rejected", "question": q_item.question})
        response.open_questions = still_open

    async def _call_json(
        self,
        step: str,
        system: str,
        user: str,
        shape: type[BaseModel],
        budget: RequestBudget,
        max_tokens: int,
    ):
        failed_models: list[str] = []
        while True:
            prompt = user
            token_limit = max_tokens
            for attempt in range(2):
                resp = await self._router.complete(step, system, prompt, token_limit, budget, skip=set(failed_models))
                try:
                    return shape.model_validate(extract_json_object(resp.text))
                except (ValueError, ValidationError) as exc:
                    logger.warning("%s: invalid JSON from %s (attempt %d): %s", step, resp.model_id, attempt + 1, exc)
                    if resp.output_tokens >= 0.95 * token_limit:
                        if step != "decompose":
                            token_limit = max_tokens // 2
                        prompt = (
                            f"{user}\n\nYour previous answer was cut off at the length limit. Return a shorter "
                            "answer: merge related items, keep one short quote per citation, and return only "
                            "the JSON object."
                        )
                    else:
                        prompt = (
                            f"{user}\n\nYour previous answer was not valid JSON for the required shape "
                            f"({str(exc)[:300]}). Return only the JSON object."
                        )
            failed_models.append(resp.model_id)
            if not any(spec.id not in failed_models and self._router.usable(spec) for spec in self._router.chain(step)):
                raise ModelOutputError(f"{step}: no model returned valid JSON (tried {failed_models})")


_SOURCE_LABEL_RE = re.compile(r"\bS(\d{1,3})\b")
_FILENAME_RE = re.compile(r"\b\d{2}_[A-Za-z]+_[\w.-]+?\.(?:pdf|docx)\b")

_PARTY_NAMES = {
    "exchange": r"stock exchanges?|exchanges?|nse|bse",
    "broker": r"stock ?brokers?|brokers?|trading members?",
    "SEBI": r"sebi",
}
_REGISTERED_WITH_RE = re.compile(
    r"\b(?:register\w*|empanel+\w*)\b[^.,;]{0,35}?\bwith (?:the |a |an |each |all |every |relevant |concerned |respective )*"
    r"(" + "|".join(_PARTY_NAMES.values()) + r")\b",
    re.I | re.S,
)


def _normalize_party(name: str) -> str | None:
    return next((key for key, pattern in _PARTY_NAMES.items() if re.fullmatch(pattern, name.strip(), re.I)), None)


def fix_registration_parties(response: PlanResponse, chunks_of_page, audit_log: list[dict]) -> None:
    """Correct registration/empanelment party mismatches against the cited pages."""

    def repair_claim(text: str, cits: list[Citation]) -> tuple[str, list[Citation]] | None:
        claimed = [(m, _normalize_party(m.group(1))) for m in _REGISTERED_WITH_RE.finditer(text)]
        claimed = [(m, party) for m, party in claimed if party]
        if not claimed:
            return None
        found: dict[str, Citation] = {}
        for cit in cits:
            for passage in chunks_of_page(cit.document, cit.page):
                for match in _REGISTERED_WITH_RE.finditer(passage.text):
                    party = _normalize_party(match.group(1))
                    if party and party not in found:
                        start = max(passage.text.rfind(".", 0, match.start()), passage.text.rfind("\n", 0, match.start())) + 1
                        quote = passage.text[start:match.end()].strip()
                        found[party] = Citation(document=passage.doc, page=passage.page_at(start), quote=quote)
        mismatched = [(m, party) for m, party in claimed if party not in found]
        if not found or not mismatched:
            return None
        target_party = next(iter(found))
        for match, _ in sorted(mismatched, key=lambda pair: pair[0].start(1), reverse=True):
            replacement = "SEBI" if target_party == "SEBI" else target_party
            text = text[: match.start(1)] + replacement + text[match.end(1) :]
        return text, [*cits, found[target_party]]

    for step in response.plan:
        if fixed := repair_claim(step.step, step.citations):
            audit_log.append({"kind": "party_corrected", "claim": step.step, "to": fixed[0]})
            step.step, step.citations = fixed
    for item in response.not_allowed:
        if fixed := repair_claim(f"{item.what} || {item.alternative}", item.citations):
            audit_log.append({"kind": "party_corrected", "claim": f"Not allowed: {item.what}", "to": fixed[0]})
            what, _, alternative = fixed[0].partition(" || ")
            item.what, item.alternative, item.citations = what, alternative, fixed[1]


def short_document_name(filename: str) -> str:
    """Format filenames like `03_NSE_2025-05-05_Implementation-Standards.pdf` into short titles."""
    parts = re.sub(r"^\d+_", "", pathlib.Path(filename).stem).split("_")
    issuer = parts.pop(0) if len(parts) > 1 and re.fullmatch(r"[A-Z]{2,6}", parts[0]) else None
    dates = [idx for idx, part in enumerate(parts) if re.fullmatch(r"\d{4}-\d{2}(-\d{2})?", part)]
    if dates:
        del parts[dates[0]]
    title = " ".join(parts).replace("-", " ")
    return f"{issuer} {title}" if issuer else title


def name_source_labels(response: PlanResponse, sources: Sequence[TextPassage], manifest: RuleManifest) -> None:
    """Replace prompt-local `S#` labels and raw filenames inside prose with human-readable titles."""

    def replace_label(match: re.Match[str]) -> str:
        idx = int(match.group(1))
        if not 1 <= idx <= len(sources):
            return match.group(0)
        passage = sources[idx - 1]
        return f"{short_document_name(passage.doc)}, p. {passage.page}"

    def clean_text(raw: str) -> str:
        raw = _FILENAME_RE.sub(lambda m: short_document_name(m.group(0)), raw)
        return _SOURCE_LABEL_RE.sub(replace_label, raw)

    for step in response.plan:
        step.step, step.why = clean_text(step.step), clean_text(step.why)
    for item in response.not_allowed:
        item.what, item.alternative = clean_text(item.what), clean_text(item.alternative)
    for q in response.open_questions:
        q.question, q.why_unclear = clean_text(q.question), clean_text(q.why_unclear)


STEP_ALIASES = {"understand": "decompose", "draft": "plan"}


class UnknownSelectedModels(ValueError):
    """Raised when `selected.yaml` names models absent from `models.yaml`."""


def chains_for_steps(
    models: list[ModelSpec], model_id: str | None = None, selected: dict | None = None
) -> dict[str, list[str]]:
    """Resolve per-step primary and fallback model chains."""
    if not models:
        raise ValueError("no models configured")
    model_ids = [m.id for m in models]
    if model_id and model_id not in model_ids:
        raise ValueError(f"MODEL_ID={model_id!r} is not in models.yaml ({sorted(model_ids)})")
    if selected and not model_id:
        steps = {STEP_ALIASES.get(k, k): v for k, v in (selected.get("steps") or {}).items()}
        fallbacks = {STEP_ALIASES.get(k, k): v or [] for k, v in (selected.get("fallbacks") or {}).items()}
        missing = set(STEPS) - set(steps)
        if missing:
            raise ValueError(f"selected config has no model for steps: {sorted(missing)}")
        chains = {s: [steps[s], *[m for m in fallbacks.get(s, []) if m != steps[s]]] for s in STEPS}
        unknown = {m for c in chains.values() for m in c} - set(model_ids)
        if unknown:
            raise UnknownSelectedModels(f"selected config references models not in models.yaml: {sorted(unknown)}")
        return chains
    primary = model_id or model_ids[0]
    return {s: [primary, *[m for m in model_ids if m != primary]] for s in STEPS}


def load_selected(path: pathlib.Path) -> dict | None:
    if not path.is_file():
        return None
    import yaml

    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML in selected config {path}: {exc}") from exc
    if loaded is not None and not isinstance(loaded, dict):
        raise ValueError(f"selected config {path} must be a mapping, got {type(loaded).__name__}")
    return loaded or None


def dump_result(result: AgentResult) -> str:
    return json.dumps(result.response.model_dump(), indent=2, ensure_ascii=False)

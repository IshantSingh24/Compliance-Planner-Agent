"""Application dependency wiring from settings to ComplianceAgent."""

from collections.abc import Callable
import logging
import pathlib

from compliance_agent.agent import ComplianceAgent, UnknownSelectedModels, chains_for_steps, load_selected
from compliance_agent.ingest import PassageEmbedder
from compliance_agent.manifest import load_manifest
from compliance_agent.providers import LLMClient, ModelSpec, load_models_config
from compliance_agent.providers.meter import CostMeter
from compliance_agent.providers.router import ModelRouter, RetryPolicy
from compliance_agent.reranker import RerankConfig, Reranker
from compliance_agent.response_cache import ResponseCache
from compliance_agent.settings import AgentSettings
from compliance_agent.store import PassageStore

logger = logging.getLogger(__name__)


def build_router(settings: AgentSettings, llm: LLMClient, meter: CostMeter | None = None) -> ModelRouter:
    models = load_models_config(settings.models_config_path)
    chains = resolve_chains(models, settings.model_id, settings.selected_config_path)
    meter = meter or CostMeter(total_budget_usd=settings.total_budget_usd)
    return ModelRouter({m.id: m for m in models}, chains, llm, meter, retry_policy(settings))


def resolve_chains(models: list[ModelSpec], model_id: str | None, selected_path: pathlib.Path) -> dict[str, list[str]]:
    try:
        chains = chains_for_steps(models, model_id, load_selected(selected_path))
    except UnknownSelectedModels as exc:
        logger.warning("ignoring %s: %s; using the models in models.yaml until `optimize` is re-run", selected_path, exc)
        chains = chains_for_steps(models, model_id, None)
    usable_ids = [m.id for m in models if ModelRouter.usable(m)]
    if usable_ids:
        unusable_steps = [step for step, chain in chains.items() if not any(mid in usable_ids for mid in chain)]
        if unusable_steps:
            logger.warning(
                "configured models for %s have no API key set; falling back to usable models in models.yaml",
                unusable_steps,
            )
        # Keep any usable configured model available as fallback so adding only user keys never hits 503.
        chains = {
            step: [*chain, *[mid for mid in usable_ids if mid not in chain]]
            for step, chain in chains.items()
        }
    return chains


def retry_policy(settings: AgentSettings) -> RetryPolicy:
    return RetryPolicy(
        max_retries=settings.max_retries,
        max_delay_s=settings.retry_max_delay_s,
        rate_limit_max_wait_s=settings.rate_limit_max_wait_s,
    )


def build_agent(
    settings: AgentSettings, llm: LLMClient, use_cache: bool = True, router: ModelRouter | None = None
) -> ComplianceAgent:
    manifest = load_manifest(settings.manifest_path, as_of_date=settings.as_of_date)
    embedder = PassageEmbedder(settings.embedding_model, cache_dir=settings.fastembed_cache_path)
    if not (settings.index_dir / "meta.json").is_file():
        raise FileNotFoundError(f"no index at {settings.index_dir}; run `python -m compliance_agent.cli ingest`")
    store = PassageStore.load(settings.index_dir, embedder, manifest)
    cache = ResponseCache(settings.cache_max_entries, settings.cache_ttl_s) if use_cache else None
    reranker = build_reranker(settings)
    logger.info("rerank step: %s", f"{reranker.cfg.model}, top {settings.max_sources}" if reranker.active else "off (no key set)")
    return ComplianceAgent(
        store,
        manifest,
        router or build_router(settings, llm),
        cache=cache,
        request_timeout_s=settings.request_timeout_s,
        reranker=reranker,
        max_sources=settings.max_sources,
        answer_checks=True,
    )


def build_reranker(settings: AgentSettings) -> Reranker:
    return Reranker(
        RerankConfig(
            model=settings.rerank_model,
            base_url=settings.rerank_base_url,
            api_key_env=settings.rerank_api_key_env,
            pool_k=settings.rerank_pool_k,
            timeout_s=settings.rerank_timeout_s,
            price_per_million_tokens=settings.rerank_price_per_million,
        )
    )


def effective_cap(settings: AgentSettings, requested: float | None, auto_usd: Callable[[], float]) -> float:
    default_cap = settings.default_max_cost_usd if settings.default_max_cost_usd is not None else auto_usd()
    ceiling = settings.per_request_cap_usd if settings.per_request_cap_usd is not None else default_cap
    return min(default_cap if requested is None else requested, ceiling)


def log_cost_caps(settings: AgentSettings, agent: ComplianceAgent) -> None:
    cap = effective_cap(settings, None, agent.answer_cost_bound)
    origin = "set" if settings.default_max_cost_usd is not None else "auto: the most one answer can cost with the configured models"
    logger.info("cost cap per request: $%.4f (%s)", cap, origin)
    required = agent.checked_answer_usd()
    if cap < required:
        logger.warning(
            "the cost cap ($%.4f) is below what one answer can cost with the configured models (up to $%.4f): "
            "requests will fail with 402 budget_exceeded. Raise DEFAULT_MAX_COST_USD and PER_REQUEST_CAP_USD, "
            "or unset them to size the cap from the models' prices.",
            cap,
            required,
        )

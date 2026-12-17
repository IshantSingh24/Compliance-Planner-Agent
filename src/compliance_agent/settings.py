from dataclasses import dataclass
import datetime as dt
import math
import os
import pathlib


def _read_dotenv(dotenv_path: pathlib.Path = pathlib.Path(".env")) -> None:
    """Load key-value pairs from a local .env file without overriding process env vars."""
    if not dotenv_path.is_file():
        return
    for raw in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        env_key, env_val = line.split("=", 1)
        os.environ.setdefault(env_key.strip(), env_val.strip().strip('"').strip("'"))


def _parse_env_float(
    var_name: str,
    fallback: str,
    *,
    min_val: float = 0.0,
    positive: bool = False,
    allow_inf: bool = False,
) -> float:
    raw = os.getenv(var_name, fallback)
    try:
        parsed = float(raw)
    except ValueError as exc:
        raise ValueError(f"{var_name} must be a number, got {raw!r}") from exc
    if math.isnan(parsed) or (not allow_inf and math.isinf(parsed)):
        raise ValueError(f"{var_name} must be a finite number, got {raw!r}")
    if positive and parsed <= 0:
        raise ValueError(f"{var_name} must be > 0, got {parsed}")
    if not positive and parsed < min_val:
        raise ValueError(f"{var_name} must be >= {min_val}, got {parsed}")
    return parsed


def _parse_env_cap(var_name: str) -> float | None:
    """Return USD cap or None when unset/empty/'auto' (sized dynamically from model prices)."""
    if (os.getenv(var_name) or "").strip().lower() in ("", "auto"):
        return None
    return _parse_env_float(var_name, "0")


def _parse_env_int(var_name: str, fallback: str, *, min_val: int = 0) -> int:
    raw = os.getenv(var_name, fallback)
    try:
        parsed = int(raw)
    except ValueError as exc:
        raise ValueError(f"{var_name} must be an integer, got {raw!r}") from exc
    if parsed < min_val:
        raise ValueError(f"{var_name} must be >= {min_val}, got {parsed}")
    return parsed


def _parse_env_date(var_name: str) -> str | None:
    raw = (os.getenv(var_name) or "").strip()
    if not raw:
        return None
    try:
        return dt.date.fromisoformat(raw).isoformat()
    except ValueError as exc:
        raise ValueError(f"{var_name} must be YYYY-MM-DD, got {raw!r}") from exc


@dataclass(frozen=True)
class AgentSettings:
    documents_dir: pathlib.Path
    manifest_path: pathlib.Path
    index_dir: pathlib.Path
    models_config_path: pathlib.Path
    model_id: str | None
    selected_config_path: pathlib.Path
    embedding_model: str
    fastembed_cache_path: str
    default_max_cost_usd: float | None
    per_request_cap_usd: float | None
    total_budget_usd: float
    max_retries: int
    retry_max_delay_s: float
    rate_limit_max_wait_s: float
    request_timeout_s: float
    cache_max_entries: int
    cache_ttl_s: float
    as_of_date: str | None = None
    history_db_path: pathlib.Path = pathlib.Path("data/history.db")
    frontend_dir: pathlib.Path = pathlib.Path("frontend/dist")
    max_sources: int = 40
    rerank_model: str = "jina-reranker-v3.5"
    rerank_base_url: str = "https://api.jina.ai/v1"
    rerank_api_key_env: str = "JINA_API_KEY"
    rerank_pool_k: int = 20
    rerank_timeout_s: float = 10.0
    rerank_price_per_million: float = 0.05


def load_settings() -> AgentSettings:
    _read_dotenv()
    docs_root = pathlib.Path(os.getenv("DOCUMENTS_DIR", "documents"))
    return AgentSettings(
        documents_dir=docs_root,
        manifest_path=pathlib.Path(os.getenv("MANIFEST_PATH", str(docs_root / "manifest.yaml"))),
        index_dir=pathlib.Path(os.getenv("INDEX_DIR", "data/index")),
        models_config_path=pathlib.Path(os.getenv("MODELS_CONFIG", "config/models.yaml")),
        model_id=os.getenv("MODEL_ID") or None,
        selected_config_path=pathlib.Path(os.getenv("SELECTED_CONFIG", "config/selected.yaml")),
        embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5"),
        fastembed_cache_path=os.getenv("FASTEMBED_CACHE_PATH", "data/fastembed"),
        default_max_cost_usd=_parse_env_cap("DEFAULT_MAX_COST_USD"),
        per_request_cap_usd=_parse_env_cap("PER_REQUEST_CAP_USD"),
        total_budget_usd=_parse_env_float("TOTAL_BUDGET_USD", "inf", allow_inf=True),
        max_retries=_parse_env_int("MAX_RETRIES", "2"),
        retry_max_delay_s=_parse_env_float("RETRY_MAX_DELAY_S", "30"),
        rate_limit_max_wait_s=_parse_env_float("RATE_LIMIT_MAX_WAIT_S", "60"),
        request_timeout_s=_parse_env_float("REQUEST_TIMEOUT_S", "300", positive=True),
        cache_max_entries=_parse_env_int("CACHE_MAX_ENTRIES", "512"),
        cache_ttl_s=_parse_env_float("CACHE_TTL_S", "86400"),
        as_of_date=_parse_env_date("AS_OF_DATE"),
        history_db_path=pathlib.Path(os.getenv("HISTORY_DB", "data/history.db")),
        frontend_dir=pathlib.Path(os.getenv("FRONTEND_DIR", "frontend/dist")),
        max_sources=_parse_env_int("MAX_SOURCES", "40"),
        rerank_model=os.getenv("RERANK_MODEL", "jina-reranker-v3.5"),
        rerank_base_url=os.getenv("RERANK_BASE_URL", "https://api.jina.ai/v1"),
        rerank_api_key_env=os.getenv("RERANK_API_KEY_ENV", "JINA_API_KEY"),
        rerank_pool_k=_parse_env_int("RERANK_POOL_K", "20"),
        rerank_timeout_s=_parse_env_float("RERANK_TIMEOUT_S", "10", positive=True),
        rerank_price_per_million=_parse_env_float("RERANK_PRICE_PER_MILLION", "0.05"),
    )

from dataclasses import dataclass, field
import math
import os
import pathlib

import yaml


@dataclass(frozen=True)
class ModelSpec:
    id: str
    api: str
    base_url: str
    api_key_env: str
    model: str
    price_input_per_m: float
    price_output_per_m: float
    requests_per_minute: int
    tokens_per_minute: int
    timeout_s: float = 120.0
    headers_env: dict[str, str] = field(default_factory=dict)
    temperature: float | None = None
    top_p: float | None = None
    seed: int | None = None
    extra_body: dict = field(default_factory=dict)
    max_tokens_param: str = "max_tokens"

    def sampling(self) -> dict[str, float | int]:
        params = {"temperature": self.temperature, "top_p": self.top_p}
        if self.api == "openai":
            params["seed"] = self.seed
        return {key: val for key, val in params.items() if val is not None}

    def api_key(self) -> str:
        return os.getenv(self.api_key_env, "") if self.api_key_env else ""

    def extra_headers(self) -> dict[str, str]:
        return {hdr: os.environ[env_key] for hdr, env_key in self.headers_env.items() if os.getenv(env_key)}

    def cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.price_input_per_m + output_tokens * self.price_output_per_m) / 1_000_000


def load_models_config(path: str | pathlib.Path) -> list[ModelSpec]:
    cfg_path = pathlib.Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"models config not found at {cfg_path}; check MODELS_CONFIG")
    try:
        raw_doc = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML in models config {cfg_path}: {exc}") from exc
    if not isinstance(raw_doc, dict) or not isinstance(raw_doc.get("models"), list) or not raw_doc["models"]:
        raise ValueError(f"models config {cfg_path} must define a non-empty 'models' list")

    specs: list[ModelSpec] = []
    seen_ids: set[str] = set()
    for pos, row in enumerate(raw_doc["models"]):
        if not isinstance(row, dict):
            raise ValueError(f"models config {cfg_path}: entry {pos} must be a mapping")
        for req_field in ("id", "api", "base_url", "model"):
            if not row.get(req_field):
                raise ValueError(
                    f"models config {cfg_path}: entry {pos} ({row.get('id', '?')}) missing required field {req_field!r}"
                )
        model_id = str(row["id"])
        if model_id in seen_ids:
            raise ValueError(f"models config {cfg_path}: duplicate model id {model_id!r}")
        seen_ids.add(model_id)
        api_kind = str(row["api"]).lower()
        if api_kind not in {"openai", "anthropic"}:
            raise ValueError(f"model {model_id!r}: api must be 'openai' or 'anthropic', got {api_kind!r}")
        pricing = row.get("price_per_million_tokens")
        if not isinstance(pricing, dict) or "input" not in pricing or "output" not in pricing:
            raise ValueError(f"model {model_id!r}: price_per_million_tokens needs input and output (use 0 for a free model)")
        rate_limits = row.get("limits")
        if not isinstance(rate_limits, dict) or "requests_per_minute" not in rate_limits or "tokens_per_minute" not in rate_limits:
            raise ValueError(f"model {model_id!r}: limits needs requests_per_minute and tokens_per_minute")
        sampling_cfg = row.get("sampling") or {}
        spec = ModelSpec(
            id=model_id,
            api=api_kind,
            base_url=str(row["base_url"]).rstrip("/"),
            api_key_env=str(row.get("api_key_env") or ""),
            model=str(row["model"]),
            price_input_per_m=float(pricing["input"]),
            price_output_per_m=float(pricing["output"]),
            requests_per_minute=int(rate_limits["requests_per_minute"]),
            tokens_per_minute=int(rate_limits["tokens_per_minute"]),
            timeout_s=float(row.get("timeout_s", 120.0)),
            headers_env={str(k): str(v) for k, v in (row.get("headers_env") or {}).items()},
            temperature=_opt_cast(sampling_cfg.get("temperature"), float),
            top_p=_opt_cast(sampling_cfg.get("top_p"), float),
            seed=_opt_cast(sampling_cfg.get("seed"), int),
            extra_body=dict(row.get("extra_body") or {}),
            max_tokens_param=str(row.get("max_tokens_param") or "max_tokens"),
        )
        if not all(math.isfinite(val) for val in (spec.price_input_per_m, spec.price_output_per_m, spec.timeout_s)):
            raise ValueError(f"model {model_id!r}: prices and timeout_s must be finite numbers")
        if spec.price_input_per_m < 0 or spec.price_output_per_m < 0:
            raise ValueError(f"model {model_id!r}: prices must be >= 0")
        if spec.requests_per_minute <= 0 or spec.tokens_per_minute <= 0:
            raise ValueError(f"model {model_id!r}: rate limits must be > 0")
        if spec.timeout_s <= 0:
            raise ValueError(f"model {model_id!r}: timeout_s must be > 0")
        specs.append(spec)
    return specs


def _opt_cast(raw: object, caster: type) -> float | int | None:
    return None if raw is None else caster(raw)

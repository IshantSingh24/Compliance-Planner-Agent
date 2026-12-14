"""Optional hosted cross-encoder reranking step with automatic fallback."""

from dataclasses import dataclass
import logging
import os

import httpx

logger = logging.getLogger(__name__)

MAX_PASSAGE_CHARS = 2000


@dataclass(frozen=True)
class RerankConfig:
    model: str = "jina-reranker-v3.5"
    base_url: str = "https://api.jina.ai/v1"
    api_key_env: str = "JINA_API_KEY"
    pool_k: int = 20
    timeout_s: float = 10.0
    price_per_million_tokens: float = 0.05

    @property
    def active(self) -> bool:
        return bool(self.model) and (not self.api_key_env or bool(os.getenv(self.api_key_env)))

    def cost_usd(self, tokens: int) -> float:
        return tokens * self.price_per_million_tokens / 1_000_000


@dataclass(frozen=True)
class Ranking:
    order: list[int]
    tokens: int


class Reranker:
    def __init__(self, cfg: RerankConfig, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.cfg = cfg
        self._transport = transport

    @property
    def active(self) -> bool:
        return self.cfg.active

    def estimate_tokens(self, query: str, texts: list[str]) -> int:
        return (len(query) * len(texts) + sum(min(len(txt), MAX_PASSAGE_CHARS) for txt in texts)) // 3

    async def rerank(self, query: str, texts: list[str]) -> Ranking | None:
        req_headers = {}
        if self.cfg.api_key_env:
            req_headers["Authorization"] = f"Bearer {os.getenv(self.cfg.api_key_env, '')}"
        body = {
            "model": self.cfg.model,
            "query": query,
            "documents": [txt[:MAX_PASSAGE_CHARS] for txt in texts],
            "top_n": len(texts),
            "return_documents": False,
        }
        try:
            async with httpx.AsyncClient(transport=self._transport, follow_redirects=False) as http_client:
                resp = await http_client.post(
                    f"{self.cfg.base_url.rstrip('/')}/rerank",
                    headers=req_headers,
                    json=body,
                    timeout=self.cfg.timeout_s,
                )
            if resp.status_code != 200:
                logger.warning("rerank: %s returned %s; falling back to unranked order", self.cfg.model, resp.status_code)
                return None
            payload = resp.json()
            indices = [int(item["index"]) for item in payload["results"]]
            total_tokens = int(payload.get("usage", {}).get("total_tokens", 0))
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            logger.warning("rerank: %s failed (%s); falling back to unranked order", self.cfg.model, type(exc).__name__)
            return None
        if sorted(set(indices)) != sorted(indices) or any(idx < 0 or idx >= len(texts) for idx in indices):
            logger.warning("rerank: %s returned invalid indices; falling back to unranked order", self.cfg.model)
            return None
        return Ranking(order=indices, tokens=total_tokens)

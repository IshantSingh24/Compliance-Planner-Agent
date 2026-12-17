from dataclasses import dataclass
import json
import logging
import re
import time

import httpx

from compliance_agent.providers.registry import ModelSpec

logger = logging.getLogger(__name__)

_REASONING_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", re.DOTALL)


class LLMError(Exception):
    """Base error for provider transport and response handling."""


class LLMTimeout(LLMError):
    pass


class LLMRateLimited(LLMError):
    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class LLMProviderError(LLMError):
    """Upstream 5xx or network failure."""


class LLMRequestError(LLMError):
    """Client-side 4xx rejection or quota refusal."""


class LLMResponseError(LLMError):
    """Malformed or unexpected 200 OK body."""


_QUOTA_TOKENS = ("insufficient_quota", "spend limit", "payment method", "billing", "credits")


@dataclass(frozen=True)
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    model_id: str
    cost_usd: float
    latency_ms: int


_TRAILING_COMMA_RE = re.compile(r",(\s*[}\]])")
_UNCLOSED_KEY_RE = re.compile(r'([{,]\s*)"([A-Za-z_]\w*): ')


def extract_json_object(raw_text: str) -> dict | list:
    stripped = _REASONING_BLOCK_RE.sub("", raw_text).strip()
    fence_match = _CODE_FENCE_RE.search(stripped)
    candidate = fence_match.group(1) if fence_match else stripped
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        first_brace, last_brace = candidate.find("{"), candidate.rfind("}")
        if first_brace == -1 or last_brace <= first_brace:
            raise
        slice_str = candidate[first_brace : last_brace + 1]
        try:
            return json.loads(slice_str)
        except json.JSONDecodeError:
            repaired = _UNCLOSED_KEY_RE.sub(r'\1"\2": ', _TRAILING_COMMA_RE.sub(r"\1", slice_str))
            return json.loads(repaired)


def _is_quota_refusal(resp: httpx.Response) -> bool:
    """Distinguish billing/quota 429 rejections from transient rate limits."""
    try:
        err_obj = resp.json().get("error")
    except ValueError:
        err_obj = None
    if isinstance(err_obj, dict):
        code_meta = f"{err_obj.get('code') or ''} {err_obj.get('type') or ''}".lower()
        if "rate_limit" in code_meta or "rate limit" in code_meta:
            return False
        if "insufficient_quota" in code_meta or "billing" in code_meta:
            return True
        msg = str(err_obj.get("message") or "").lower()
        if "rate limit" in msg:
            return False
    return any(tok in resp.text.lower() for tok in _QUOTA_TOKENS)


def _parse_retry_after(resp: httpx.Response) -> float | None:
    raw_hdr = resp.headers.get("retry-after")
    try:
        return max(0.0, float(raw_hdr)) if raw_hdr is not None else None
    except ValueError:
        return None


class LLMClient:
    """Shared async HTTP transport for OpenAI-compatible and Anthropic Messages endpoints."""

    def __init__(self, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._http = httpx.AsyncClient(transport=transport, follow_redirects=False)
        self._use_max_completion_tokens: set[str] = set()
        self._drop_sampling: set[str] = set()

    async def aclose(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> "LLMClient":
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def complete(
        self,
        cfg: ModelSpec,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        if cfg.api == "openai":
            param = "max_completion_tokens" if cfg.id in self._use_max_completion_tokens else cfg.max_tokens_param
            target_url, req_headers, req_body = self._build_openai(cfg, system_prompt, user_prompt, max_tokens, param)
        elif cfg.api == "anthropic":
            target_url, req_headers, req_body = self._build_anthropic(cfg, system_prompt, user_prompt, max_tokens)
        else:
            raise LLMRequestError(f"Unsupported api type: {cfg.api}")
        req_headers.update(cfg.extra_headers())

        t0 = time.perf_counter()
        if cfg.api == "openai" and cfg.id in self._drop_sampling:
            for key in ("temperature", "top_p", "seed"):
                req_body.pop(key, None)
        resp = await self._post(cfg, target_url, req_headers, req_body)
        if cfg.api == "openai" and resp.status_code == 400:
            err_low = resp.text.lower()
            retry_body = dict(req_body)
            changed = False
            if "max_tokens" in retry_body and "max_completion_tokens" in err_low:
                self._use_max_completion_tokens.add(cfg.id)
                retry_body["max_completion_tokens"] = retry_body.pop("max_tokens")
                changed = True
            if ("temperature" in err_low or "top_p" in err_low or "sampling" in err_low) and any(
                k in retry_body for k in ("temperature", "top_p", "seed")
            ):
                self._drop_sampling.add(cfg.id)
                for key in ("temperature", "top_p", "seed"):
                    retry_body.pop(key, None)
                changed = True
            if changed:
                resp = await self._post(cfg, target_url, req_headers, retry_body)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)

        if resp.status_code == 429:
            if _is_quota_refusal(resp):
                logger.warning("%s: quota/billing refusal: %s", cfg.id, resp.text[:300])
                raise LLMRequestError(f"{cfg.id}: provider refused for quota or billing")
            raise LLMRateLimited(f"{cfg.id}: rate limited by provider", _parse_retry_after(resp))
        if resp.status_code >= 400:
            logger.warning("%s: provider returned %d: %s", cfg.id, resp.status_code, resp.text[:300])
        if resp.status_code >= 500:
            raise LLMProviderError(f"{cfg.id}: provider error {resp.status_code}")
        if resp.status_code >= 300:
            raise LLMRequestError(f"{cfg.id}: request rejected {resp.status_code}")

        try:
            body = resp.json()
            if cfg.api == "openai":
                content_txt = body["choices"][0]["message"]["content"] or ""
                usage_obj = body.get("usage") or {}
                tok_in, tok_out = int(usage_obj.get("prompt_tokens", 0)), int(usage_obj.get("completion_tokens", 0))
                cost_usd = cfg.cost_usd(tok_in, tok_out)
            else:
                content_txt = "\n".join(blk.get("text", "") for blk in body["content"] if blk.get("type") == "text")
                usage_obj = body.get("usage") or {}
                base_in = int(usage_obj.get("input_tokens", 0))
                cache_write = int(usage_obj.get("cache_creation_input_tokens", 0))
                cache_read = int(usage_obj.get("cache_read_input_tokens", 0))
                tok_in = base_in + cache_write + cache_read
                tok_out = int(usage_obj.get("output_tokens", 0))
                effective_in = base_in + 1.25 * cache_write + 0.1 * cache_read
                cost_usd = (effective_in * cfg.price_input_per_m + tok_out * cfg.price_output_per_m) / 1_000_000
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMResponseError(f"{cfg.id}: unexpected response body: {resp.text[:300]}") from exc

        return LLMResponse(
            text=content_txt,
            input_tokens=tok_in,
            output_tokens=tok_out,
            model_id=cfg.id,
            cost_usd=cost_usd,
            latency_ms=elapsed_ms,
        )

    async def _post(self, cfg: ModelSpec, target_url: str, req_headers: dict[str, str], req_body: dict) -> httpx.Response:
        try:
            return await self._http.post(target_url, headers=req_headers, json=req_body, timeout=cfg.timeout_s)
        except httpx.TimeoutException as exc:
            raise LLMTimeout(f"{cfg.id}: timed out after {cfg.timeout_s}s") from exc
        except httpx.TransportError as exc:
            raise LLMProviderError(f"{cfg.id}: connection failed: {exc}") from exc

    @staticmethod
    def _build_openai(
        cfg: ModelSpec,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        max_tokens_param: str | None = None,
    ) -> tuple[str, dict[str, str], dict]:
        headers = {"Content-Type": "application/json"}
        if secret := cfg.api_key():
            headers["Authorization"] = f"Bearer {secret}"
        param_name = max_tokens_param or cfg.max_tokens_param
        body = {
            **cfg.extra_body,
            **cfg.sampling(),
            "model": cfg.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            param_name: max_tokens,
        }
        return f"{cfg.base_url}/chat/completions", headers, body

    @staticmethod
    def _build_anthropic(
        cfg: ModelSpec, system_prompt: str, user_prompt: str, max_tokens: int
    ) -> tuple[str, dict[str, str], dict]:
        headers = {
            "Content-Type": "application/json",
            "x-api-key": cfg.api_key(),
            "anthropic-version": "2023-06-01",
        }
        system_payload: list[dict] | str = (
            [{"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}]
            if system_prompt
            else ""
        )
        body = {
            **cfg.extra_body,
            **cfg.sampling(),
            "model": cfg.model,
            "system": system_payload,
            "messages": [{"role": "user", "content": user_prompt}],
            "max_tokens": max_tokens,
        }
        return f"{cfg.base_url}/messages", headers, body

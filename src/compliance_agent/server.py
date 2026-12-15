from contextlib import asynccontextmanager
from contextvars import ContextVar
import logging
import math
import pathlib
import time
import uuid

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from compliance_agent.agent import BudgetExceeded, ModelOutputError
from compliance_agent.contracts import HistoryEntry, HistoryItem, HistorySave, PlanRequest, PlanResponse
from compliance_agent.providers import (
    LLMClient,
    LLMProviderError,
    LLMRateLimited,
    LLMRequestError,
    LLMResponseError,
    LLMTimeout,
)
from compliance_agent.providers.router import NoModelAvailable
from compliance_agent.run_history import HistoryStore
from compliance_agent.runtime import build_agent, effective_cap, log_cost_caps
from compliance_agent.settings import load_settings

logger = logging.getLogger(__name__)
request_id_var: ContextVar[str] = ContextVar("request_id", default="-")

_base_record_factory = logging.getLogRecordFactory()
if not getattr(_base_record_factory, "_with_request_id", False):

    def _with_request_id_factory(*args, **kwargs):
        rec = _base_record_factory(*args, **kwargs)
        rec.request_id = request_id_var.get()
        return rec

    _with_request_id_factory._with_request_id = True  # type: ignore[attr-defined]
    logging.setLogRecordFactory(_with_request_id_factory)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s [%(request_id)s] %(name)s: %(message)s",
        )
    settings = load_settings()
    async with LLMClient() as llm:
        app.state.settings = settings
        app.state.agent = build_agent(settings, llm)
        log_cost_caps(settings, app.state.agent)
        app.state.history = HistoryStore(settings.history_db_path)
        _mount_frontend(app, settings.frontend_dir)
        yield


def _mount_frontend(app: FastAPI, dist_dir: pathlib.Path) -> None:
    if any(getattr(route, "name", None) == "frontend" for route in app.routes):
        return
    if (dist_dir / "index.html").is_file():
        app.mount("/", StaticFiles(directory=dist_dir, html=True), name="frontend")
    else:
        logger.info("no web UI build at %s; serving the API only", dist_dir)


app = FastAPI(title="Compliance Planner Agent", version="0.1.0", lifespan=lifespan)

_ERROR_MAP: list[tuple[type[Exception], int, str]] = [
    (BudgetExceeded, 402, "budget_exceeded"),
    (NoModelAvailable, 503, "service_unavailable"),
    (LLMRateLimited, 429, "rate_limited"),
    (LLMTimeout, 504, "upstream_timeout"),
    (LLMProviderError, 502, "upstream_error"),
    (LLMResponseError, 502, "upstream_error"),
    (LLMRequestError, 502, "upstream_rejected"),
    (ModelOutputError, 502, "model_output_invalid"),
]


def _json_error(status: int, kind: str, message: str, headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"type": kind, "message": message}}, headers=headers)


def _translate_exception(exc: Exception) -> JSONResponse:
    for exc_cls, status, err_kind in _ERROR_MAP:
        if isinstance(exc, exc_cls):
            retry_after = getattr(exc, "retry_after", None)
            headers = {"Retry-After": str(max(1, math.ceil(retry_after)))} if status == 429 and retry_after else None
            return _json_error(status, err_kind, str(exc), headers)
    logger.exception("unhandled error request_id=%s", request_id_var.get(), exc_info=exc)
    return _json_error(500, "internal_error", "internal server error")


@app.middleware("http")
async def _request_context_middleware(request: Request, call_next) -> Response:
    req_id = (request.headers.get("x-request-id") or "").strip()[:128] or uuid.uuid4().hex
    token = request_id_var.set(req_id)
    started = time.perf_counter()
    try:
        try:
            response = await call_next(request)
        except Exception as exc:
            response = _translate_exception(exc)
        response.headers["X-Request-ID"] = req_id
        logger.info(
            "%s %s status=%d latency_ms=%d request_id=%s",
            request.method,
            request.url.path,
            response.status_code,
            int((time.perf_counter() - started) * 1000),
            req_id,
        )
        return response
    finally:
        request_id_var.reset(token)


@app.exception_handler(RequestValidationError)
async def _validation_error(_req: Request, exc: RequestValidationError) -> JSONResponse:
    return _json_error(422, "invalid_request", str(exc.errors()))


@app.exception_handler(StarletteHTTPException)
async def _http_error(_req: Request, exc: StarletteHTTPException) -> JSONResponse:
    kind = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
    return _json_error(exc.status_code, kind, str(exc.detail))


@app.exception_handler(Exception)
async def _unhandled_error(_req: Request, exc: Exception) -> JSONResponse:
    return _translate_exception(exc)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/v1/models")
def list_models(request: Request) -> dict[str, object]:
    """List loaded model metadata and active per-step fallback chains without leaking keys."""
    agent = request.app.state.agent
    router = getattr(agent, "_router", None)
    models: list[dict[str, object]] = []
    if router is not None:
        for spec in router.models.values():
            models.append(
                {
                    "id": spec.id,
                    "api": spec.api,
                    "base_url": spec.base_url,
                    "model": spec.model,
                    "usable": router.usable(spec),
                    "price_per_million_tokens": {
                        "input": spec.price_input_per_m,
                        "output": spec.price_output_per_m,
                    },
                    "limits": {
                        "requests_per_minute": spec.requests_per_minute,
                        "tokens_per_minute": spec.tokens_per_minute,
                    },
                }
            )
    step_alias = {"decompose": "understand", "plan": "draft", "verify": "verify"}
    steps = {step_alias.get(step, step): list(chain) for step, chain in getattr(agent, "chains", {}).items()}
    return {"steps": steps, "models": models}


@app.post("/v1/plan", response_model=PlanResponse)
async def plan(req: PlanRequest, request: Request, response: Response) -> PlanResponse:
    agent = request.app.state.agent
    cap = effective_cap(request.app.state.settings, req.max_cost_usd, lambda: agent.answer_cost_bound())
    result = await agent.run(req.scenario, cap)
    response.headers["X-Cache"] = "hit" if result.cached else "miss"
    if result.dropped:
        logger.info(
            "verification removed %d item(s) request_id=%s: %s",
            len(result.dropped),
            request_id_var.get(),
            result.dropped,
        )
    return result.response


@app.get("/v1/history", response_model=list[HistoryItem])
def history_list(request: Request) -> list[HistoryItem]:
    return request.app.state.history.list()


@app.post("/v1/history", response_model=HistoryItem, status_code=201)
def history_save(body: HistorySave, request: Request) -> HistoryItem:
    return request.app.state.history.add(body.scenario, body.response, body.cached)


@app.get("/v1/history/{run_id}", response_model=HistoryEntry)
def history_get(run_id: str, request: Request) -> HistoryEntry:
    entry = request.app.state.history.get(run_id)
    if entry is None:
        raise StarletteHTTPException(status_code=404, detail="no saved answer with this id")
    return entry


@app.delete("/v1/history/{run_id}", status_code=204)
def history_delete(run_id: str, request: Request) -> Response:
    if not request.app.state.history.delete(run_id):
        raise StarletteHTTPException(status_code=404, detail="no saved answer with this id")
    return Response(status_code=204)

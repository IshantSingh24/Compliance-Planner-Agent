"""Public HTTP API schemas and internal structured-output models."""

from pydantic import BaseModel, Field, field_validator, model_validator


MAX_SCENARIO_CHARS = 4000


class PlanRequest(BaseModel):
    scenario: str = Field(min_length=10, max_length=MAX_SCENARIO_CHARS)
    max_cost_usd: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    @field_validator("scenario")
    @classmethod
    def _strip_non_empty(cls, raw_text: str) -> str:
        trimmed = raw_text.strip()
        if len(trimmed) < 10:
            raise ValueError("scenario must contain at least 10 non-whitespace characters")
        return trimmed


class Citation(BaseModel):
    document: str
    page: int
    quote: str


class PlanStep(BaseModel):
    step: str
    why: str
    citations: list[Citation]


class NotAllowed(BaseModel):
    what: str
    alternative: str
    citations: list[Citation]


class OpenQuestion(BaseModel):
    question: str
    why_unclear: str


class ModelUse(BaseModel):
    step: str
    model: str


class Usage(BaseModel):
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    models: list[ModelUse] = []


class PlanResponse(BaseModel):
    plan: list[PlanStep]
    not_allowed: list[NotAllowed]
    open_questions: list[OpenQuestion]
    usage: Usage


# ---- UI run history payloads -------------------------------------------------------------------
class HistorySave(BaseModel):
    scenario: str = Field(min_length=1, max_length=MAX_SCENARIO_CHARS)
    response: PlanResponse
    cached: bool = False


class HistoryItem(BaseModel):
    id: str
    scenario: str
    created_at: str  # UTC ISO-8601 timestamp


class HistoryEntry(HistoryItem):
    response: PlanResponse
    cached: bool = False


# ---- Draft shapes emitted by the LLM using source labels (S1, S2, ...) -------------------------
class DraftCitation(BaseModel):
    source: str
    quote: str


class DraftStep(BaseModel):
    step: str
    why: str
    citations: list[DraftCitation] = []


class DraftNotAllowed(BaseModel):
    what: str
    alternative: str = ""
    citations: list[DraftCitation] = []

    @model_validator(mode="before")
    @classmethod
    def _coerce_step_keys(cls, data: object) -> object:
        if isinstance(data, dict) and "what" not in data and "step" in data:
            return {
                **data,
                "what": data["step"],
                "alternative": data.get("alternative") or data.get("why", ""),
            }
        return data


class DraftPlan(BaseModel):
    plan: list[DraftStep] = []
    not_allowed: list[DraftNotAllowed] = []
    open_questions: list[OpenQuestion] = []


class QueryDecomposition(BaseModel):
    queries: list[str] = Field(min_length=1, max_length=8)

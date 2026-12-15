export interface Citation {
  document: string
  page: number
  quote: string
}

export interface PlanStep {
  step: string
  why: string
  citations: Citation[]
}

export interface NotAllowed {
  what: string
  alternative: string
  citations: Citation[]
}

export interface OpenQuestion {
  question: string
  why_unclear: string
}

export interface ModelUse {
  step: string
  model: string
}

export interface Usage {
  cost_usd: number
  input_tokens: number
  output_tokens: number
  latency_ms: number
  models: ModelUse[]
}

export interface PlanResponse {
  plan: PlanStep[]
  not_allowed: NotAllowed[]
  open_questions: OpenQuestion[]
  usage: Usage
}

export interface HistoryItem {
  id: string
  scenario: string
  created_at: string
}

export interface HistoryEntry extends HistoryItem {
  response: PlanResponse
  cached: boolean
}

export class ApiError extends Error {
  readonly status: number
  readonly kind: string

  constructor(status: number, kind: string, message: string) {
    super(message)
    this.status = status
    this.kind = kind
  }
}

async function apiFetch(path: string, init?: RequestInit): Promise<Response> {
  let response: Response
  try {
    response = await fetch(path, init)
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') throw err
    throw new ApiError(0, 'unreachable', 'The compliance service could not be reached.')
  }
  if (response.ok) return response

  let kind = 'http_error'
  let message = `Service returned HTTP ${response.status}.`
  try {
    const payload = await response.json()
    if (payload?.error?.message) {
      kind = payload.error.type ?? kind
      message = payload.error.message
    }
  } catch {
    // Non-JSON response: keep status fallback message.
  }
  throw new ApiError(response.status, kind, message)
}

const JSON_HEADERS = { 'Content-Type': 'application/json' }

export async function checkServiceHealth(): Promise<boolean> {
  try {
    const res = await fetch('/health')
    if (!res.ok) return false
    const data = await res.json()
    return data?.status === 'ok'
  } catch {
    return false
  }
}

export async function runCompliancePlan(
  scenario: string,
  maxCostUsd: number | null,
  signal: AbortSignal,
): Promise<{ response: PlanResponse; cached: boolean }> {
  const payload = maxCostUsd === null ? { scenario } : { scenario, max_cost_usd: maxCostUsd }
  const res = await apiFetch('/v1/plan', {
    method: 'POST',
    headers: JSON_HEADERS,
    body: JSON.stringify(payload),
    signal,
  })
  return { response: await res.json(), cached: res.headers.get('X-Cache') === 'hit' }
}

export async function fetchRunHistory(): Promise<HistoryItem[]> {
  return (await apiFetch('/v1/history')).json()
}

export async function fetchRunDetail(id: string): Promise<HistoryEntry> {
  return (await apiFetch(`/v1/history/${encodeURIComponent(id)}`)).json()
}

export async function persistRun(
  scenario: string,
  response: PlanResponse,
  cached: boolean,
): Promise<HistoryItem> {
  const res = await apiFetch('/v1/history', {
    method: 'POST',
    headers: JSON_HEADERS,
    body: JSON.stringify({ scenario, response, cached }),
  })
  return res.json()
}

export async function removeSavedRun(id: string): Promise<void> {
  await apiFetch(`/v1/history/${encodeURIComponent(id)}`, { method: 'DELETE' })
}

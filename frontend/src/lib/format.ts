import type { ApiError, Citation, HistoryItem, PlanResponse } from '@/lib/api'

/** Parse structured circular names like "03_NSE_2025-05-05_Implementation-Standards.pdf". */
export function parseRegulatoryFilename(filename: string): {
  issuer: string | null
  title: string
  date: string | null
} {
  const base = filename.replace(/\.[a-z0-9]+$/i, '').replace(/^\d+_/, '')
  const segments = base.split('_')
  const issuer = segments.length > 1 && /^[A-Z]{2,6}$/.test(segments[0]) ? segments.shift()! : null
  const dateIdx = segments.findIndex((seg) => /^\d{4}-\d{2}(-\d{2})?$/.test(seg))
  const date = dateIdx >= 0 ? segments.splice(dateIdx, 1)[0] : null
  return { issuer, date, title: segments.join(' ').replace(/-/g, ' ') }
}

export function formatDuration(ms: number): string {
  return ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)}s`
}

export function formatUsd(usd: number): string {
  if (usd === 0) return '$0.00'
  return usd < 0.01 ? `$${usd.toFixed(4)}` : `$${usd.toFixed(3)}`
}

export function formatTokenCount(tokens: number): string {
  return tokens < 1000 ? String(tokens) : `${(tokens / 1000).toFixed(1)}k`
}

const DAY_MS = 86_400_000

/** Group archived assessments chronologically by local calendar day bucket. */
export function bucketHistoryByDate(
  items: HistoryItem[],
  now = new Date(),
): { label: string; items: HistoryItem[] }[] {
  const todayStart = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime()
  const labels = ['Today', 'Yesterday', 'Past 7 Days', 'Earlier']
  const groups: HistoryItem[][] = [[], [], [], []]

  for (const item of items) {
    const ts = new Date(item.created_at).getTime()
    if (ts >= todayStart) groups[0].push(item)
    else if (ts >= todayStart - DAY_MS) groups[1].push(item)
    else if (ts >= todayStart - 7 * DAY_MS) groups[2].push(item)
    else groups[3].push(item)
  }

  return labels.map((label, idx) => ({ label, items: groups[idx] })).filter((group) => group.items.length > 0)
}

/** Friendly explanation for typed backend API error kinds. */
export function formatErrorBanner(err: ApiError): string {
  switch (err.kind) {
    case 'unreachable':
      return 'Unable to reach the backend service. Ensure FastAPI is running on port 8000 and retry.'
    case 'rate_limited':
      return 'Configured upstream models reached their rate limits. Wait briefly and retry.'
    case 'budget_exceeded':
      return `Request budget cap was too low to run this scenario. ${err.message}`
    case 'upstream_timeout':
      return 'Upstream model timed out before completing verification. Please retry.'
    case 'invalid_request':
      return 'Scenario brief must be between 10 and 4,000 characters.'
    default:
      return err.message
  }
}

/** Export a structured compliance assessment into portable Markdown. */
export function buildMarkdownReport(scenario: string, response: PlanResponse): string {
  const formatCitations = (citations: Citation[]) =>
    citations.map((c) => `   - ${c.document} (p. ${c.page}): "${c.quote}"`).join('\n')

  const lines: string[] = ['# Compliance Assessment', '', '## Scenario', scenario, '', '## Required Compliance Plan']
  if (response.plan.length === 0) {
    lines.push('None.')
  } else {
    response.plan.forEach((item, idx) => {
      lines.push(`${idx + 1}. ${item.step}`, `   Rationale: ${item.why}`)
      if (item.citations.length > 0) lines.push(formatCitations(item.citations))
    })
  }

  lines.push('', '## Prohibited Activities')
  if (response.not_allowed.length === 0) {
    lines.push('None.')
  } else {
    response.not_allowed.forEach((item, idx) => {
      lines.push(`${idx + 1}. ${item.what}`, `   Permitted Alternative: ${item.alternative}`)
      if (item.citations.length > 0) lines.push(formatCitations(item.citations))
    })
  }

  lines.push('', '## Open Regulatory Questions')
  if (response.open_questions.length === 0) {
    lines.push('None.')
  } else {
    response.open_questions.forEach((item, idx) => {
      lines.push(`${idx + 1}. ${item.question}`, `   Why Unclear: ${item.why_unclear}`)
    })
  }

  lines.push(
    '',
    '---',
    `Cost: ${formatUsd(response.usage.cost_usd)} | Latency: ${formatDuration(response.usage.latency_ms)} | Tokens: ${response.usage.input_tokens} in / ${response.usage.output_tokens} out`,
  )
  return lines.join('\n')
}

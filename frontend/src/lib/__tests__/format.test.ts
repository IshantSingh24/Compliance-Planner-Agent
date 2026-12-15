import { describe, expect, it } from 'vitest'
import { ApiError, type PlanResponse } from '@/lib/api'
import { parseBudgetCap } from '@/lib/cost-cap'
import {
  bucketHistoryByDate,
  buildMarkdownReport,
  formatDuration,
  formatErrorBanner,
  formatTokenCount,
  formatUsd,
  parseRegulatoryFilename,
} from '@/lib/format'

describe('parseRegulatoryFilename', () => {
  it('extracts index prefix, issuer, date and human title', () => {
    expect(parseRegulatoryFilename('03_NSE_2025-05-05_Implementation-Standards.pdf')).toEqual({
      issuer: 'NSE',
      date: '2025-05-05',
      title: 'Implementation Standards',
    })
  })

  it('handles embedded dates and month-precision dates', () => {
    expect(parseRegulatoryFilename('05_NSE_2025-07-22_Annexure-I_Operational-Modalities.pdf')).toEqual({
      issuer: 'NSE',
      date: '2025-07-22',
      title: 'Annexure I Operational Modalities',
    })
    expect(parseRegulatoryFilename('16_SEBI_2026-06_Trading-Software-and-2FA.pdf').date).toBe('2026-06')
  })

  it('keeps non-dated names clean', () => {
    expect(parseRegulatoryFilename('13_SEBI_RA-Regulations_as-of-2025-11-25.pdf')).toEqual({
      issuer: 'SEBI',
      date: null,
      title: 'RA Regulations as of 2025 11 25',
    })
    expect(parseRegulatoryFilename('notes.docx')).toEqual({ issuer: null, date: null, title: 'notes' })
  })
})

describe('telemetry formatting', () => {
  it('formats duration, USD spend and token counts', () => {
    expect(formatDuration(840)).toBe('840 ms')
    expect(formatDuration(20140)).toBe('20.1s')
    expect(formatUsd(0)).toBe('$0.00')
    expect(formatUsd(0.0041)).toBe('$0.0041')
    expect(formatUsd(0.0126)).toBe('$0.013')
    expect(formatTokenCount(904)).toBe('904')
    expect(formatTokenCount(6812)).toBe('6.8k')
  })
})

describe('bucketHistoryByDate', () => {
  const anchor = new Date(2026, 11, 11, 15, 0)
  const item = (daysAgo: number, id: string) => ({
    id,
    scenario: id,
    created_at: new Date(2026, 11, 11 - daysAgo, 9, 0).toISOString(),
  })

  it('groups runs by day bucket and skips empty buckets', () => {
    const grouped = bucketHistoryByDate([item(0, 'a'), item(1, 'b'), item(5, 'c'), item(30, 'd')], anchor)
    expect(grouped.map((g) => [g.label, g.items.map((i) => i.id)])).toEqual([
      ['Today', ['a']],
      ['Yesterday', ['b']],
      ['Past 7 Days', ['c']],
      ['Earlier', ['d']],
    ])
    expect(bucketHistoryByDate([item(1, 'b')], anchor).map((g) => g.label)).toEqual(['Yesterday'])
  })
})

describe('formatErrorBanner', () => {
  it('maps typed API error codes cleanly', () => {
    expect(formatErrorBanner(new ApiError(429, 'rate_limited', 'x'))).toMatch(/rate limits/)
    expect(formatErrorBanner(new ApiError(402, 'budget_exceeded', 'cap $0.01 reached'))).toMatch(/cap \$0\.01 reached/)
    expect(formatErrorBanner(new ApiError(502, 'upstream_error', 'provider rejected'))).toBe('provider rejected')
  })
})

describe('buildMarkdownReport', () => {
  it('renders plan, prohibited actions, open questions and telemetry', () => {
    const sample: PlanResponse = {
      plan: [{ step: 'Register algo', why: 'Mandatory rule', citations: [{ document: 'a.pdf', page: 3, quote: 'q' }] }],
      not_allowed: [],
      open_questions: [{ question: 'Is Y allowed?', why_unclear: 'Silent' }],
      usage: { cost_usd: 0.0042, input_tokens: 1200, output_tokens: 300, latency_ms: 4200, models: [] },
    }
    const md = buildMarkdownReport('Test scenario', sample)
    expect(md).toContain('1. Register algo\n   Rationale: Mandatory rule\n   - a.pdf (p. 3): "q"')
    expect(md).toContain('## Prohibited Activities\nNone.')
    expect(md).toContain('1. Is Y allowed?\n   Why Unclear: Silent')
    expect(md).toContain('Cost: $0.0042 | Latency: 4.2s')
  })
})

describe('parseBudgetCap', () => {
  it('handles blank, valid positive decimals and invalid inputs', () => {
    expect(parseBudgetCap('  ')).toBeNull()
    expect(parseBudgetCap('0.05')).toBe(0.05)
    expect(parseBudgetCap('0')).toBe(0)
    expect(parseBudgetCap('-1')).toBe('invalid')
    expect(parseBudgetCap('abc')).toBe('invalid')
    expect(parseBudgetCap('Infinity')).toBe('invalid')
  })
})

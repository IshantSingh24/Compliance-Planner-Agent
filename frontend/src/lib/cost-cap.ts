/** Parse optional budget cap text (`null` = service default, `'invalid'` = bad input). */
export function parseBudgetCap(raw: string): number | null | 'invalid' {
  const trimmed = raw.trim()
  if (trimmed === '') return null
  const parsed = Number(trimmed)
  return Number.isFinite(parsed) && parsed >= 0 ? parsed : 'invalid'
}

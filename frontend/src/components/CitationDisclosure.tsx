import { ChevronDown, FileText } from 'lucide-react'
import { useState } from 'react'
import type { Citation } from '@/lib/api'
import { parseRegulatoryFilename } from '@/lib/format'
import { cn } from '@/lib/utils'

export function CitationDisclosure({
  citations,
  expandAllSignal,
}: {
  citations: Citation[]
  expandAllSignal: { open: boolean; version: number }
}) {
  if (citations.length === 0) return null
  return (
    <div className="mt-3 flex flex-col gap-1.5">
      {citations.map((citation, idx) => (
        <CitationItem
          citation={citation}
          expandAllSignal={expandAllSignal}
          key={`${citation.document}-${citation.page}-${idx}`}
        />
      ))}
    </div>
  )
}

function CitationItem({
  citation,
  expandAllSignal,
}: {
  citation: Citation
  expandAllSignal: { open: boolean; version: number }
}) {
  const [override, setOverride] = useState<{ version: number; open: boolean } | null>(null)
  const expanded =
    override !== null && override.version === expandAllSignal.version ? override.open : expandAllSignal.open
  const meta = parseRegulatoryFilename(citation.document)

  const toggle = () => setOverride({ version: expandAllSignal.version, open: !expanded })

  return (
    <div className="overflow-hidden rounded-lg border border-line bg-canvas/70">
      <button
        aria-expanded={expanded}
        className="flex w-full items-center gap-2 px-3 py-2 text-left text-xs transition-colors hover:bg-recessed/70"
        onClick={toggle}
        title={citation.document}
        type="button"
      >
        <FileText className="size-3.5 shrink-0 text-ink-muted" />
        {meta.issuer ? (
          <span
            className={cn(
              'shrink-0 rounded px-1.5 py-0.5 text-[10px] font-bold tracking-wider uppercase',
              meta.issuer === 'SEBI' ? 'bg-accent-soft text-accent' : 'bg-recessed text-ink',
            )}
          >
            {meta.issuer}
          </span>
        ) : null}
        <span className="min-w-0 flex-1 truncate font-medium text-ink">{meta.title}</span>
        {meta.date ? (
          <span className="hidden shrink-0 text-[11px] text-ink-muted tabular-nums sm:inline">{meta.date}</span>
        ) : null}
        <span className="shrink-0 rounded bg-surface px-1.5 py-0.5 text-[11px] font-medium text-ink-muted tabular-nums">
          p. {citation.page}
        </span>
        <ChevronDown
          className={cn(
            'size-3.5 shrink-0 text-ink-muted transition-transform duration-150',
            expanded && 'rotate-180',
          )}
        />
      </button>

      {expanded ? (
        <blockquote className="border-t border-line bg-surface px-3.5 py-2.5 text-[13px] leading-relaxed text-ink-muted">
          <span className="block border-l-2 border-accent pl-3 text-ink">{citation.quote}</span>
        </blockquote>
      ) : null}
    </div>
  )
}

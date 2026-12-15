import { Loader2, Square } from 'lucide-react'
import { useEffect, useState } from 'react'
import { cn } from '@/lib/utils'

const PIPELINE_STEPS = [
  { id: '01', label: 'Decompose Scenario', detail: 'Deriving targeted regulatory search queries' },
  { id: '02', label: 'Hybrid Retrieval', detail: 'BM25 + dense search across active circulars' },
  { id: '03', label: 'Draft & Resolve Rules', detail: 'Building compliance steps, prohibitions & conflicts' },
  { id: '04', label: 'Quote & Support Audit', detail: 'Verifying page citations and filtering open gaps' },
] as const

export function PipelineLoader({
  scenario,
  isSavedLoad,
  onCancel,
}: {
  scenario: string
  isSavedLoad: boolean
  onCancel?: () => void
}) {
  const [elapsedSec, setElapsedSec] = useState(0)

  useEffect(() => {
    if (isSavedLoad) return
    const timer = window.setInterval(() => setElapsedSec((prev) => prev + 1), 1000)
    return () => window.clearInterval(timer)
  }, [isSavedLoad])

  const activeStage = Math.min(PIPELINE_STEPS.length - 1, Math.floor(elapsedSec / 6))

  return (
    <div className="mx-auto flex w-full max-w-4xl flex-col gap-5">
      <div className="rounded-xl border border-line bg-surface p-4">
        <div className="mb-1.5 text-[11px] font-semibold tracking-wider text-ink-muted uppercase">
          {isSavedLoad ? 'Loading Saved Assessment' : 'Submitted Brief'}
        </div>
        <p className="text-sm leading-relaxed text-ink">{scenario}</p>
      </div>

      <div className="rounded-2xl border border-line bg-surface p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <Loader2 className="size-4 animate-spin text-accent" />
            <h2 className="text-sm font-semibold text-ink">
              {isSavedLoad ? 'Fetching archived compliance plan...' : 'Running Regulatory Verification Pipeline'}
            </h2>
          </div>

          <div className="flex items-center gap-3">
            {!isSavedLoad ? (
              <span className="rounded-md bg-recessed px-2 py-0.5 text-xs font-medium text-ink-muted tabular-nums">
                {elapsedSec}s elapsed
              </span>
            ) : null}
            {onCancel ? (
              <button
                className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-line bg-canvas px-3 text-xs font-medium text-ink transition-colors hover:border-danger/50 hover:text-danger"
                onClick={onCancel}
                type="button"
              >
                <Square className="size-3 fill-current" />
                Cancel &amp; Edit
              </button>
            ) : null}
          </div>
        </div>

        {!isSavedLoad ? (
          <div className="mt-5 grid gap-2.5 sm:grid-cols-2">
            {PIPELINE_STEPS.map((step, index) => {
              const current = index === activeStage
              const done = index < activeStage
              return (
                <div
                  className={cn(
                    'rounded-xl border px-3.5 py-3 transition-colors',
                    current
                      ? 'border-accent/60 bg-accent-soft/60'
                      : done
                        ? 'border-line bg-canvas'
                        : 'border-line/70 bg-canvas/50 opacity-70',
                  )}
                  key={step.id}
                >
                  <div className="flex items-center gap-2">
                    <span
                      className={cn(
                        'rounded px-1.5 py-0.5 text-[11px] font-semibold tabular-nums',
                        current || done ? 'bg-accent text-accent-ink' : 'bg-recessed text-ink-muted',
                      )}
                    >
                      {step.id}
                    </span>
                    <span className="text-xs font-semibold text-ink">{step.label}</span>
                  </div>
                  <p className="mt-1.5 text-xs text-ink-muted">{step.detail}</p>
                </div>
              )
            })}
          </div>
        ) : null}
      </div>
    </div>
  )
}

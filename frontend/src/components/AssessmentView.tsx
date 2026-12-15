import {
  AlertTriangle,
  Ban,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  CircleHelp,
  Copy,
  Edit3,
  Zap,
} from 'lucide-react'
import { useState } from 'react'
import { CitationDisclosure } from '@/components/CitationDisclosure'
import type { PlanResponse } from '@/lib/api'
import { buildMarkdownReport, formatDuration, formatTokenCount, formatUsd } from '@/lib/format'
import { cn } from '@/lib/utils'

type FilterTab = 'all' | 'plan' | 'not_allowed' | 'open_questions'

interface AssessmentViewProps {
  scenario: string
  response: PlanResponse
  cached: boolean
  notSaved: boolean
  onEditScenario: (scenario: string) => void
}

export function AssessmentView({
  scenario,
  response,
  cached,
  notSaved,
  onEditScenario,
}: AssessmentViewProps) {
  const [tab, setTab] = useState<FilterTab>('all')
  const [copied, setCopied] = useState(false)
  const [expandAll, setExpandAll] = useState({ open: false, version: 0 })

  const { plan, not_allowed: notAllowed, open_questions: openQuestions, usage } = response
  const uniqueModels = [...new Set(usage.models.map((item) => `${item.step}:${item.model}`))]

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(buildMarkdownReport(scenario, response))
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1800)
    } catch {
      // Ignore clipboard denials in sandboxed browsers.
    }
  }

  const toggleAllCitations = () => {
    setExpandAll((prev) => ({ open: !prev.open, version: prev.version + 1 }))
  }

  const showPlan = tab === 'all' || tab === 'plan'
  const showBlocked = tab === 'all' || tab === 'not_allowed'
  const showQuestions = tab === 'all' || tab === 'open_questions'

  return (
    <div className="mx-auto flex w-full max-w-4xl flex-col gap-6 pb-8">
      {/* Submitted brief + toolbar */}
      <section className="rounded-2xl border border-line bg-surface p-5 shadow-xs">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="flex items-center gap-2">
            <span className="text-[11px] font-semibold tracking-wider text-ink-muted uppercase">
              Evaluated Scenario
            </span>
            {cached ? (
              <span className="inline-flex items-center gap-1 rounded-full bg-accent-soft px-2 py-0.5 text-[11px] font-medium text-accent">
                <Zap className="size-3" />
                Cached Hit
              </span>
            ) : null}
            {notSaved ? (
              <span className="inline-flex items-center gap-1 rounded-full bg-warn-soft px-2 py-0.5 text-[11px] font-medium text-warn">
                <AlertTriangle className="size-3" />
                Not Saved to Archive
              </span>
            ) : null}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-line bg-canvas px-2.5 text-xs font-medium text-ink transition-colors hover:border-accent/50"
              onClick={toggleAllCitations}
              type="button"
            >
              {expandAll.open ? <ChevronUp className="size-3.5" /> : <ChevronDown className="size-3.5" />}
              {expandAll.open ? 'Collapse Quotes' : 'Expand Quotes'}
            </button>

            <button
              className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-line bg-canvas px-2.5 text-xs font-medium text-ink transition-colors hover:border-accent/50"
              onClick={() => onEditScenario(scenario)}
              type="button"
            >
              <Edit3 className="size-3.5" />
              Edit &amp; Re-run
            </button>

            <button
              className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-line bg-canvas px-2.5 text-xs font-medium text-ink transition-colors hover:border-accent/50"
              onClick={() => void handleCopy()}
              type="button"
            >
              {copied ? <Check className="size-3.5 text-accent" /> : <Copy className="size-3.5" />}
              {copied ? 'Copied Markdown' : 'Copy Markdown'}
            </button>
          </div>
        </div>

        <p className="mt-3 text-[15px] leading-relaxed font-medium text-ink">{scenario}</p>

        {/* Summary KPI Strip / Filter Tabs */}
        <div className="mt-4 grid gap-2.5 sm:grid-cols-4">
          <FilterTile
            active={tab === 'all'}
            count={plan.length + notAllowed.length + openQuestions.length}
            label="All Findings"
            onClick={() => setTab('all')}
            tone="neutral"
          />
          <FilterTile
            active={tab === 'plan'}
            count={plan.length}
            label="Compliance Plan"
            onClick={() => setTab('plan')}
            tone="emerald"
          />
          <FilterTile
            active={tab === 'not_allowed'}
            count={notAllowed.length}
            label="Prohibited"
            onClick={() => setTab('not_allowed')}
            tone="danger"
          />
          <FilterTile
            active={tab === 'open_questions'}
            count={openQuestions.length}
            label="Open Questions"
            onClick={() => setTab('open_questions')}
            tone="warn"
          />
        </div>
      </section>

      {/* Section 1: Required Compliance Plan */}
      {showPlan ? (
        <section className="flex flex-col gap-3">
          <SectionHeading
            count={plan.length}
            icon={<CheckCircle2 className="size-4 text-accent" />}
            title="Required Compliance Plan"
          />
          {plan.length === 0 ? (
            <EmptyCard message="No mandatory action steps were returned for this scenario." />
          ) : (
            <ol className="flex flex-col gap-3">
              {plan.map((item, idx) => (
                <li
                  className="rounded-xl border border-line border-l-4 border-l-accent bg-surface p-4"
                  key={`plan-${idx}`}
                >
                  <div className="flex items-start gap-3">
                    <span className="mt-0.5 flex size-6 shrink-0 items-center justify-center rounded-full bg-accent-soft text-xs font-bold text-accent tabular-nums">
                      {idx + 1}
                    </span>
                    <div className="min-w-0 flex-1">
                      <p className="text-[15px] leading-6 font-semibold text-ink">{item.step}</p>
                      <p className="mt-2 text-sm leading-relaxed text-ink-muted">
                        <span className="font-semibold text-ink">Regulatory basis: </span>
                        {item.why}
                      </p>
                      <CitationDisclosure citations={item.citations} expandAllSignal={expandAll} />
                    </div>
                  </div>
                </li>
              ))}
            </ol>
          )}
        </section>
      ) : null}

      {/* Section 2: Prohibited Activities */}
      {showBlocked ? (
        <section className="flex flex-col gap-3">
          <SectionHeading
            count={notAllowed.length}
            icon={<Ban className="size-4 text-danger" />}
            title="Prohibited / Not Allowed"
          />
          {notAllowed.length === 0 ? (
            <EmptyCard message="No practices in this brief were flagged as prohibited." />
          ) : (
            <ol className="flex flex-col gap-3">
              {notAllowed.map((item, idx) => (
                <li
                  className="rounded-xl border border-line border-l-4 border-l-danger bg-surface p-4"
                  key={`blocked-${idx}`}
                >
                  <div className="flex items-start gap-3">
                    <span className="mt-0.5 flex size-6 shrink-0 items-center justify-center rounded-full bg-danger-soft text-xs font-bold text-danger tabular-nums">
                      {idx + 1}
                    </span>
                    <div className="min-w-0 flex-1">
                      <p className="text-[15px] leading-6 font-semibold text-ink">{item.what}</p>
                      <div className="mt-2.5 rounded-lg border border-accent/25 bg-accent-soft/50 px-3 py-2 text-sm leading-relaxed text-ink">
                        <span className="font-semibold text-accent">Permitted alternative: </span>
                        {item.alternative}
                      </div>
                      <CitationDisclosure citations={item.citations} expandAllSignal={expandAll} />
                    </div>
                  </div>
                </li>
              ))}
            </ol>
          )}
        </section>
      ) : null}

      {/* Section 3: Open Regulatory Questions */}
      {showQuestions ? (
        <section className="flex flex-col gap-3">
          <SectionHeading
            count={openQuestions.length}
            icon={<CircleHelp className="size-4 text-warn" />}
            title="Open Regulatory Questions"
          />
          {openQuestions.length === 0 ? (
            <EmptyCard message="No unresolved gaps or ambiguities were left open." />
          ) : (
            <ol className="flex flex-col gap-3">
              {openQuestions.map((item, idx) => (
                <li
                  className="rounded-xl border border-line border-l-4 border-l-warn bg-surface p-4"
                  key={`open-${idx}`}
                >
                  <div className="flex items-start gap-3">
                    <span className="mt-0.5 flex size-6 shrink-0 items-center justify-center rounded-full bg-warn-soft text-xs font-bold text-warn tabular-nums">
                      {idx + 1}
                    </span>
                    <div className="min-w-0 flex-1">
                      <p className="text-[15px] leading-6 font-semibold text-ink">{item.question}</p>
                      <p className="mt-2 text-sm leading-relaxed text-ink-muted">
                        <span className="font-semibold text-ink">Why unsettled: </span>
                        {item.why_unclear}
                      </p>
                    </div>
                  </div>
                </li>
              ))}
            </ol>
          )}
        </section>
      ) : null}

      {/* Telemetry Footer Ledger */}
      <footer className="rounded-xl border border-line bg-surface px-4 py-3">
        <div className="flex flex-wrap items-center justify-between gap-4 text-xs">
          <div className="flex flex-wrap items-center gap-5">
            <Metric label="Duration" value={formatDuration(usage.latency_ms)} />
            <Metric label="Spend" value={formatUsd(usage.cost_usd)} />
            <Metric
              label="Tokens"
              value={`${formatTokenCount(usage.input_tokens)} in / ${formatTokenCount(usage.output_tokens)} out`}
            />
          </div>

          {uniqueModels.length > 0 ? (
            <div className="flex flex-wrap items-center gap-1.5">
              {usage.models.map((entry, idx) => (
                <span
                  className="rounded-md border border-line bg-canvas px-2 py-0.5 text-[11px] text-ink-muted"
                  key={`${entry.step}-${entry.model}-${idx}`}
                >
                  <span className="font-semibold text-ink">{entry.step}</span> · {entry.model}
                </span>
              ))}
            </div>
          ) : null}
        </div>
      </footer>
    </div>
  )
}

function FilterTile({
  label,
  count,
  active,
  tone,
  onClick,
}: {
  label: string
  count: number
  active: boolean
  tone: 'neutral' | 'emerald' | 'danger' | 'warn'
  onClick: () => void
}) {
  const activeStyles = {
    neutral: 'border-ink bg-recessed',
    emerald: 'border-accent bg-accent-soft/70',
    danger: 'border-danger bg-danger-soft/80',
    warn: 'border-warn bg-warn-soft/80',
  }[tone]

  return (
    <button
      className={cn(
        'flex items-center justify-between rounded-xl border px-3 py-2 text-left transition-colors',
        active ? activeStyles : 'border-line bg-canvas hover:bg-recessed/50',
      )}
      onClick={onClick}
      type="button"
    >
      <span className="text-xs font-medium text-ink">{label}</span>
      <span className="text-sm font-bold text-ink tabular-nums">{count}</span>
    </button>
  )
}

function SectionHeading({
  title,
  count,
  icon,
}: {
  title: string
  count: number
  icon: React.ReactNode
}) {
  return (
    <div className="flex items-center gap-2">
      {icon}
      <h2 className="text-sm font-semibold text-ink">{title}</h2>
      <span className="rounded-full bg-recessed px-2 py-0.5 text-xs font-medium text-ink-muted tabular-nums">
        {count}
      </span>
    </div>
  )
}

function EmptyCard({ message }: { message: string }) {
  return (
    <p className="rounded-xl border border-dashed border-line bg-surface/60 px-4 py-3 text-sm text-ink-muted">
      {message}
    </p>
  )
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-center gap-1.5">
      <span className="text-ink-muted">{label}:</span>
      <span className="font-semibold text-ink tabular-nums">{value}</span>
    </div>
  )
}

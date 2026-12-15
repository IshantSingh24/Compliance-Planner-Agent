import { SendHorizontal, ShieldCheck } from 'lucide-react'
import { type KeyboardEvent, type RefObject, useEffect, useLayoutEffect, useRef } from 'react'
import { parseBudgetCap } from '@/lib/cost-cap'
import { cn } from '@/lib/utils'

const PRESET_CAPS = [
  { label: 'Auto', value: '' },
  { label: '$0.02', value: '0.02' },
  { label: '$0.05', value: '0.05' },
  { label: '$0.10', value: '0.10' },
] as const

interface ScenarioFormProps {
  draft: string
  costCap: string
  minLength: number
  maxLength: number
  submitting: boolean
  compact?: boolean
  textareaRef?: RefObject<HTMLTextAreaElement | null>
  onDraftChange: (value: string) => void
  onCostCapChange: (value: string) => void
  onSubmit: (scenario: string) => void
}

export function ScenarioForm({
  draft,
  costCap,
  minLength,
  maxLength,
  submitting,
  compact = false,
  textareaRef,
  onDraftChange,
  onCostCapChange,
  onSubmit,
}: ScenarioFormProps) {
  const internalRef = useRef<HTMLTextAreaElement>(null)
  const ref = textareaRef ?? internalRef
  const trimmedLen = draft.trim().length
  const capValue = parseBudgetCap(costCap)
  const capInvalid = capValue === 'invalid'
  const tooLong = trimmedLen > maxLength
  const tooShort = trimmedLen > 0 && trimmedLen < minLength
  const canSubmit = trimmedLen >= minLength && !tooLong && !capInvalid && !submitting

  useLayoutEffect(() => {
    const el = ref.current
    if (!el) return
    el.style.height = '0px'
    const floor = compact ? 52 : 108
    el.style.height = `${Math.min(Math.max(el.scrollHeight, floor), 240)}px`
  }, [compact, draft, ref])

  useEffect(() => {
    if (!compact) ref.current?.focus()
  }, [compact, ref])

  const triggerSubmit = () => {
    if (canSubmit) onSubmit(draft.trim())
  }

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault()
      triggerSubmit()
    }
  }

  return (
    <div className="rounded-2xl border border-line bg-surface p-4 shadow-xs transition-colors focus-within:border-accent/60">
      <div className="mb-2 flex items-center justify-between text-xs text-ink-muted">
        <span className="inline-flex items-center gap-1.5 font-medium">
          <ShieldCheck className="size-3.5 text-accent" />
          Scenario Brief
        </span>
        <span className={cn('tabular-nums', tooLong ? 'font-medium text-danger' : 'text-ink-muted')}>
          {trimmedLen.toLocaleString()} / {maxLength.toLocaleString()} chars
        </span>
      </div>

      <textarea
        aria-label="Business compliance scenario"
        className="w-full resize-none bg-transparent text-[15px] leading-relaxed text-ink outline-none placeholder:text-ink-muted/70"
        onChange={(e) => onDraftChange(e.target.value)}
        onKeyDown={handleKeyDown}
        placeholder="Describe your product setup, client access flow, algo registration question, or research workflow..."
        ref={ref}
        rows={compact ? 2 : 4}
        value={draft}
      />

      <div className="mt-3 flex flex-wrap items-center justify-between gap-3 border-t border-line pt-3">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="mr-1 text-xs font-medium text-ink-muted">Budget cap:</span>
          {PRESET_CAPS.map((preset) => {
            const active = costCap.trim() === preset.value
            return (
              <button
                className={cn(
                  'rounded-md border px-2 py-1 text-xs font-medium transition-colors',
                  active
                    ? 'border-accent bg-accent-soft text-accent'
                    : 'border-line bg-canvas text-ink-muted hover:text-ink',
                )}
                key={preset.label}
                onClick={() => onCostCapChange(preset.value)}
                type="button"
              >
                {preset.label}
              </button>
            )
          })}

          <label
            className={cn(
              'inline-flex h-7 items-center gap-1 rounded-md border bg-canvas px-2 text-xs',
              capInvalid ? 'border-danger text-danger' : 'border-line text-ink-muted focus-within:border-accent',
            )}
          >
            <span>$</span>
            <input
              aria-invalid={capInvalid}
              aria-label="Custom budget cap in USD"
              className="w-12 bg-transparent text-ink tabular-nums outline-none placeholder:text-ink-muted"
              inputMode="decimal"
              onChange={(e) => onCostCapChange(e.target.value)}
              placeholder="custom"
              value={costCap}
            />
          </label>
        </div>

        <div className="flex items-center gap-3">
          {tooShort ? (
            <span className="text-xs text-ink-muted">Minimum {minLength} characters</span>
          ) : (
            <span className="hidden text-xs text-ink-muted sm:inline">Enter to analyze · Shift+Enter for newline</span>
          )}
          <button
            className={cn(
              'inline-flex h-9 items-center gap-2 rounded-lg px-4 text-xs font-semibold transition-all',
              canSubmit
                ? 'bg-accent text-accent-ink hover:opacity-90'
                : 'cursor-not-allowed bg-recessed text-ink-muted',
            )}
            disabled={!canSubmit}
            onClick={triggerSubmit}
            type="button"
          >
            Analyze Scenario
            <SendHorizontal className="size-3.5" />
          </button>
        </div>
      </div>
    </div>
  )
}

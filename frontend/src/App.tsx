import { AlertCircle, PanelLeft, RotateCcw, Scale } from 'lucide-react'
import { useRef, useState } from 'react'
import { ArchiveDrawer } from '@/components/ArchiveDrawer'
import { AssessmentView } from '@/components/AssessmentView'
import { PipelineLoader } from '@/components/PipelineLoader'
import { SamplePrompts } from '@/components/SamplePrompts'
import { ScenarioForm } from '@/components/ScenarioForm'
import { ThemeToggle } from '@/components/ThemeToggle'
import { useComplianceSession } from '@/hooks/use-compliance-session'
import { parseBudgetCap } from '@/lib/cost-cap'
import { cn } from '@/lib/utils'

const MIN_SCENARIO_CHARS = 10
const MAX_SCENARIO_CHARS = 4000

const isDesktop = () => window.matchMedia('(min-width: 1024px)').matches

export default function App() {
  const {
    session,
    history,
    historyStatus,
    serviceHealth,
    submitScenario,
    cancelRun,
    resetSession,
    loadSavedRun,
    deleteSavedRun,
  } = useComplianceSession()

  const [draft, setDraft] = useState('')
  const [costCap, setCostCap] = useState('')
  const [drawerOpen, setDrawerOpen] = useState(isDesktop)
  const textareaRef = useRef<HTMLTextAreaElement>(null)

  const submitBrief = (text: string) => {
    const cap = parseBudgetCap(costCap)
    if (cap === 'invalid') return
    void submitScenario(text, cap)
  }

  const closeDrawerOnMobile = () => {
    if (!isDesktop()) setDrawerOpen(false)
  }

  const handleNewAssessment = () => {
    resetSession()
    setDraft('')
    closeDrawerOnMobile()
  }

  const handleEditScenario = (text: string) => {
    resetSession()
    setDraft(text)
    window.setTimeout(() => textareaRef.current?.focus(), 0)
  }

  return (
    <div className="flex h-full flex-col bg-canvas text-ink">
      {/* Top Command Bar */}
      <header className="flex h-14 shrink-0 items-center justify-between border-b border-line bg-surface px-4">
        <div className="flex min-w-0 items-center gap-3">
          <button
            aria-label={drawerOpen ? 'Hide archive drawer' : 'Show archive drawer'}
            aria-pressed={drawerOpen}
            className="inline-flex size-8 items-center justify-center rounded-lg border border-line bg-canvas text-ink-muted transition-colors hover:text-ink"
            onClick={() => setDrawerOpen((prev) => !prev)}
            type="button"
          >
            <PanelLeft className="size-4" />
          </button>

          <div className="flex min-w-0 items-center gap-2.5">
            <span className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-accent text-accent-ink">
              <Scale className="size-4" />
            </span>
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <h1 className="truncate text-sm font-semibold tracking-tight text-ink">
                  Compliance Planner
                </h1>
                <span className="hidden rounded bg-recessed px-1.5 py-0.5 text-[10px] font-semibold tracking-wide text-ink-muted uppercase sm:inline">
                  SEBI &amp; NSE
                </span>
              </div>
              <p className="hidden truncate text-[11px] text-ink-muted sm:block">
                Rule-grounded planning · 16 regulatory circulars
              </p>
            </div>
          </div>
        </div>

        <div className="flex items-center gap-2.5">
          <span
            className="hidden items-center gap-1.5 rounded-full border border-line bg-canvas px-2.5 py-1 text-[11px] font-medium text-ink-muted sm:inline-flex"
            title="Live FastAPI /health status"
          >
            <span
              className={cn(
                'size-2 rounded-full',
                serviceHealth === 'online'
                  ? 'bg-accent'
                  : serviceHealth === 'offline'
                    ? 'bg-danger'
                    : 'bg-warn',
              )}
            />
            {serviceHealth === 'online' ? 'API Ready' : serviceHealth === 'offline' ? 'API Offline' : 'Checking API'}
          </span>
          <ThemeToggle />
        </div>
      </header>

      {/* Split Workspace */}
      <div className="flex min-h-0 flex-1">
        <ArchiveDrawer
          activeId={session?.historyId ?? null}
          items={history}
          onClose={() => setDrawerOpen(false)}
          onCreateNew={handleNewAssessment}
          onDeleteItem={(id) => void deleteSavedRun(id)}
          onOpenItem={(id) => {
            void loadSavedRun(id)
            closeDrawerOnMobile()
          }}
          open={drawerOpen}
          status={historyStatus}
        />

        <main className="min-w-0 flex-1 overflow-y-auto px-4 py-6 sm:px-8">
          {!session ? (
            <div className="mx-auto flex w-full max-w-4xl flex-col gap-6 pt-2">
              <div className="flex flex-col gap-2">
                <span className="w-fit rounded-full bg-accent-soft px-3 py-1 text-xs font-semibold text-accent">
                  Verified Regulatory Workbench
                </span>
                <h2 className="text-2xl font-bold tracking-tight text-ink sm:text-3xl">
                  Assess an algorithmic-trading or research-analyst workflow
                </h2>
                <p className="max-w-2xl text-sm leading-relaxed text-ink-muted">
                  Submit a plain-English business scenario. Every step, prohibition, and unresolved regulatory point
                  is mapped strictly to active circulars with page-level verbatim citations.
                </p>
              </div>

              <ScenarioForm
                costCap={costCap}
                draft={draft}
                maxLength={MAX_SCENARIO_CHARS}
                minLength={MIN_SCENARIO_CHARS}
                onCostCapChange={setCostCap}
                onDraftChange={setDraft}
                onSubmit={(text) => {
                  setDraft('')
                  submitBrief(text)
                }}
                submitting={false}
                textareaRef={textareaRef}
              />

              <SamplePrompts
                onPick={(prompt) => {
                  setDraft(prompt)
                  textareaRef.current?.focus()
                }}
              />
            </div>
          ) : session.phase === 'loading' ? (
            <PipelineLoader
              isSavedLoad={session.historyId !== null}
              onCancel={
                session.historyId === null
                  ? () => {
                      const restored = cancelRun()
                      if (restored !== null) setDraft(restored)
                    }
                  : undefined
              }
              scenario={session.scenario}
            />
          ) : session.phase === 'error' ? (
            <div className="mx-auto flex w-full max-w-3xl flex-col gap-4">
              <div className="rounded-xl border border-line bg-surface p-4">
                <span className="text-[11px] font-semibold tracking-wider text-ink-muted uppercase">Scenario Brief</span>
                <p className="mt-1.5 text-sm text-ink">{session.scenario}</p>
              </div>

              <div className="rounded-2xl border border-danger/40 bg-danger-soft p-5">
                <div className="flex items-start gap-3">
                  <AlertCircle className="mt-0.5 size-5 shrink-0 text-danger" />
                  <div className="min-w-0 flex-1">
                    <h2 className="text-sm font-semibold text-danger">Assessment Failed</h2>
                    <p className="mt-1 text-sm text-ink">{session.error}</p>
                    <div className="mt-4 flex flex-wrap gap-2">
                      {session.historyId === null ? (
                        <button
                          className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-danger px-3 text-xs font-semibold text-white hover:opacity-90"
                          onClick={() => submitBrief(session.scenario)}
                          type="button"
                        >
                          <RotateCcw className="size-3.5" />
                          Retry Request
                        </button>
                      ) : null}
                      <button
                        className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-line bg-surface px-3 text-xs font-medium text-ink hover:bg-recessed"
                        onClick={() => handleEditScenario(session.scenario)}
                        type="button"
                      >
                        Edit Brief
                      </button>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          ) : session.response ? (
            <AssessmentView
              cached={session.cached}
              notSaved={session.notSaved}
              onEditScenario={handleEditScenario}
              response={session.response}
              scenario={session.scenario}
            />
          ) : null}
        </main>
      </div>
    </div>
  )
}

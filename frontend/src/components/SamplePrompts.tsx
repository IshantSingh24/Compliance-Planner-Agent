import { ArrowUpRight } from 'lucide-react'

const SAMPLE_CASES = [
  {
    category: 'API Access & Shared Keys',
    summary: 'Unregistered fintech using a single shared broker API key for retail clients.',
    prompt:
      "A fintech app with no SEBI registration wants to place orders for its users through a broker's API using one shared API key. Is this possible, and if not, what is the nearest compliant setup?",
  },
  {
    category: 'Client Python Algos',
    summary: 'Broker enabling retail users to deploy self-written strategies over trading APIs.',
    prompt:
      'A stockbroker wants to let its retail clients run their own Python strategies through its trading API. What must it do?',
  },
  {
    category: 'AI & Research Analysts',
    summary: 'SEBI obligations when applying AI tools in client research recommendations.',
    prompt:
      'A research analyst wants to use AI tools to generate research recommendations for its clients. What are its obligations?',
  },
] as const

export function SamplePrompts({ onPick }: { onPick: (prompt: string) => void }) {
  return (
    <section aria-label="Sample Compliance Scenarios" className="flex flex-col gap-3">
      <div className="flex items-center justify-between">
        <h2 className="text-xs font-semibold tracking-wider text-ink-muted uppercase">Sample Briefs</h2>
        <span className="text-xs text-ink-muted">Click any card to load into the editor</span>
      </div>

      <div className="grid gap-3 md:grid-cols-3">
        {SAMPLE_CASES.map((item) => (
          <button
            className="group flex flex-col justify-between gap-3 rounded-xl border border-line bg-surface p-4 text-left transition-all hover:border-accent/60 hover:shadow-sm"
            key={item.category}
            onClick={() => onPick(item.prompt)}
            type="button"
          >
            <div className="flex flex-col gap-1.5">
              <div className="flex items-center justify-between gap-2">
                <span className="rounded-md bg-accent-soft px-2 py-0.5 text-[11px] font-medium text-accent">
                  {item.category}
                </span>
                <ArrowUpRight className="size-3.5 text-ink-muted transition-transform group-hover:translate-x-0.5 group-hover:-translate-y-0.5 group-hover:text-accent" />
              </div>
              <p className="text-sm font-medium text-ink">{item.summary}</p>
            </div>
            <p className="line-clamp-2 text-xs leading-relaxed text-ink-muted">{item.prompt}</p>
          </button>
        ))}
      </div>
    </section>
  )
}

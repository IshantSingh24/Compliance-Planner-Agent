import { FilePlus2, Search, Trash2, X } from 'lucide-react'
import { useMemo, useState } from 'react'
import type { HistoryStatus } from '@/hooks/use-compliance-session'
import type { HistoryItem } from '@/lib/api'
import { bucketHistoryByDate } from '@/lib/format'
import { cn } from '@/lib/utils'

interface ArchiveDrawerProps {
  items: HistoryItem[]
  status: HistoryStatus
  activeId: string | null
  open: boolean
  onClose: () => void
  onCreateNew: () => void
  onOpenItem: (id: string) => void
  onDeleteItem: (id: string) => void
}

export function ArchiveDrawer({
  items,
  status,
  activeId,
  open,
  onClose,
  onCreateNew,
  onOpenItem,
  onDeleteItem,
}: ArchiveDrawerProps) {
  const [filter, setFilter] = useState('')

  const grouped = useMemo(() => {
    const q = filter.trim().toLowerCase()
    const matches = q ? items.filter((item) => item.scenario.toLowerCase().includes(q)) : items
    return bucketHistoryByDate(matches)
  }, [filter, items])

  if (!open) return null

  return (
    <>
      <button
        aria-label="Dismiss saved runs drawer"
        className="fixed inset-0 z-20 bg-black/40 backdrop-blur-[1px] lg:hidden"
        onClick={onClose}
        type="button"
      />
      <aside className="fixed inset-y-0 left-0 z-30 flex w-72 shrink-0 flex-col border-r border-line bg-surface lg:static lg:z-auto">
        <div className="flex items-center justify-between border-b border-line px-4 py-3">
          <div className="flex items-center gap-2">
            <span className="text-xs font-semibold tracking-wider text-ink-muted uppercase">Saved Runs</span>
            <span className="rounded-full bg-recessed px-2 py-0.5 text-[11px] font-medium text-ink-muted tabular-nums">
              {items.length}
            </span>
          </div>
          <button
            aria-label="Close drawer"
            className="rounded-md p-1 text-ink-muted hover:bg-recessed hover:text-ink lg:hidden"
            onClick={onClose}
            type="button"
          >
            <X className="size-4" />
          </button>
        </div>

        <div className="flex flex-col gap-2.5 p-3">
          <button
            className="flex h-9 w-full items-center justify-center gap-2 rounded-lg bg-accent px-3 text-xs font-semibold text-accent-ink transition-opacity hover:opacity-90"
            onClick={onCreateNew}
            type="button"
          >
            <FilePlus2 className="size-3.5" />
            New Assessment
          </button>

          <label className="flex h-8 items-center gap-2 rounded-lg border border-line bg-canvas px-2.5 focus-within:border-accent">
            <Search className="size-3.5 shrink-0 text-ink-muted" />
            <input
              aria-label="Filter saved runs"
              className="min-w-0 flex-1 bg-transparent text-xs text-ink outline-none placeholder:text-ink-muted"
              onChange={(e) => setFilter(e.target.value)}
              placeholder="Filter scenarios..."
              type="search"
              value={filter}
            />
          </label>
        </div>

        <nav aria-label="Assessment Archive" className="min-h-0 flex-1 overflow-y-auto px-2 pb-4">
          {status === 'loading' ? <DrawerNote text="Loading saved runs..." /> : null}
          {status === 'unavailable' ? <DrawerNote text="History database offline." /> : null}
          {status === 'ready' && items.length === 0 ? (
            <DrawerNote text="Completed assessments will appear here automatically." />
          ) : null}
          {status === 'ready' && items.length > 0 && grouped.length === 0 ? (
            <DrawerNote text={`No runs match "${filter.trim()}".`} />
          ) : null}

          {grouped.map((bucket) => (
            <div className="mb-3" key={bucket.label}>
              <h3 className="px-2 pt-2 pb-1 text-[11px] font-semibold tracking-wide text-ink-muted uppercase">
                {bucket.label}
              </h3>
              <ul className="flex flex-col gap-0.5">
                {bucket.items.map((item) => {
                  const selected = item.id === activeId
                  return (
                    <li className="group relative" key={item.id}>
                      <button
                        aria-current={selected ? 'true' : undefined}
                        className={cn(
                          'w-full rounded-lg border py-2 pr-8 pl-2.5 text-left text-xs leading-snug transition-colors',
                          selected
                            ? 'border-accent/40 bg-accent-soft font-medium text-ink'
                            : 'border-transparent text-ink-muted hover:bg-recessed/70 hover:text-ink',
                        )}
                        onClick={() => onOpenItem(item.id)}
                        title={item.scenario}
                        type="button"
                      >
                        <span className="line-clamp-2">{item.scenario}</span>
                      </button>
                      <button
                        aria-label="Delete saved run"
                        className="absolute top-2 right-1.5 rounded p-1 text-ink-muted opacity-0 transition-opacity hover:bg-danger-soft hover:text-danger focus-visible:opacity-100 group-hover:opacity-100"
                        onClick={() => onDeleteItem(item.id)}
                        type="button"
                      >
                        <Trash2 className="size-3.5" />
                      </button>
                    </li>
                  )
                })}
              </ul>
            </div>
          ))}
        </nav>
      </aside>
    </>
  )
}

function DrawerNote({ text }: { text: string }) {
  return <p className="px-2 py-2 text-xs leading-5 text-ink-muted">{text}</p>
}

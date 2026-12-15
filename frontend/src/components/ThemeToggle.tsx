import { Moon, Sun } from 'lucide-react'
import { useEffect, useState } from 'react'

export function ThemeToggle() {
  const [dark, setDark] = useState(() =>
    typeof document !== 'undefined' ? document.documentElement.classList.contains('dark') : false,
  )

  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark)
    try {
      localStorage.setItem('cp_theme', dark ? 'dark' : 'light')
    } catch {
      // Ignore storage failures in restricted contexts.
    }
  }, [dark])

  return (
    <button
      aria-label={dark ? 'Switch to daylight paper theme' : 'Switch to slate dark theme'}
      className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-line bg-surface px-2.5 text-xs font-medium text-ink-muted transition-colors hover:border-ink-muted/40 hover:text-ink"
      onClick={() => setDark((prev) => !prev)}
      title={dark ? 'Light paper theme' : 'Dark slate theme'}
      type="button"
    >
      {dark ? <Sun className="size-3.5" /> : <Moon className="size-3.5" />}
      <span className="hidden sm:inline">{dark ? 'Paper' : 'Slate'}</span>
    </button>
  )
}

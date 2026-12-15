import { useCallback, useEffect, useRef, useState } from 'react'
import {
  ApiError,
  checkServiceHealth,
  fetchRunDetail,
  fetchRunHistory,
  type HistoryItem,
  persistRun,
  type PlanResponse,
  removeSavedRun,
  runCompliancePlan,
} from '@/lib/api'
import { formatErrorBanner } from '@/lib/format'

export type SessionPhase = 'loading' | 'ready' | 'error'
export type HistoryStatus = 'loading' | 'ready' | 'unavailable'
export type ServiceHealth = 'checking' | 'online' | 'offline'

export interface ComplianceSession {
  key: string
  scenario: string
  phase: SessionPhase
  historyId: string | null
  response: PlanResponse | null
  cached: boolean
  error: string | null
  notSaved: boolean
}

let seq = 0

export function useComplianceSession() {
  const [session, setSession] = useState<ComplianceSession | null>(null)
  const [history, setHistory] = useState<HistoryItem[]>([])
  const [historyStatus, setHistoryStatus] = useState<HistoryStatus>('loading')
  const [serviceHealth, setServiceHealth] = useState<ServiceHealth>('checking')
  const activeRequest = useRef<{ key: string; controller: AbortController } | null>(null)

  useEffect(() => {
    void checkServiceHealth().then((ok) => setServiceHealth(ok ? 'online' : 'offline'))
    void fetchRunHistory().then(
      (items) => {
        setHistory(items)
        setHistoryStatus('ready')
      },
      () => setHistoryStatus('unavailable'),
    )
  }, [])

  const updateSession = useCallback((key: string, patch: Partial<ComplianceSession>) => {
    setSession((prev) => (prev?.key === key ? { ...prev, ...patch } : prev))
  }, [])

  const abortActive = useCallback(() => {
    activeRequest.current?.controller.abort()
    activeRequest.current = null
  }, [])

  const submitScenario = useCallback(
    async (scenario: string, maxCostUsd: number | null) => {
      abortActive()
      const key = `assess-${seq++}`
      const controller = new AbortController()
      activeRequest.current = { key, controller }
      setSession({
        key,
        scenario,
        phase: 'loading',
        historyId: null,
        response: null,
        cached: false,
        error: null,
        notSaved: false,
      })

      try {
        const { response, cached } = await runCompliancePlan(scenario, maxCostUsd, controller.signal)
        setServiceHealth('online')
        updateSession(key, { phase: 'ready', response, cached })
        try {
          const saved = await persistRun(scenario, response, cached)
          setHistory((prev) => [saved, ...prev])
          setHistoryStatus('ready')
          updateSession(key, { historyId: saved.id })
        } catch {
          updateSession(key, { notSaved: true })
        }
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return
        const message = err instanceof ApiError ? formatErrorBanner(err) : 'Unexpected failure running assessment.'
        if (err instanceof ApiError && err.kind === 'unreachable') setServiceHealth('offline')
        updateSession(key, { phase: 'error', error: message })
      } finally {
        if (activeRequest.current?.key === key) activeRequest.current = null
      }
    },
    [abortActive, updateSession],
  )

  const cancelRun = useCallback((): string | null => {
    if (!session || activeRequest.current?.key !== session.key) return null
    abortActive()
    setSession(null)
    return session.scenario
  }, [abortActive, session])

  const resetSession = useCallback(() => {
    abortActive()
    setSession(null)
  }, [abortActive])

  const loadSavedRun = useCallback(
    async (id: string) => {
      if (session?.historyId === id) return
      abortActive()
      const key = `archive-${id}`
      const summaryScenario = history.find((item) => item.id === id)?.scenario ?? ''
      setSession({
        key,
        scenario: summaryScenario,
        phase: 'loading',
        historyId: id,
        response: null,
        cached: false,
        error: null,
        notSaved: false,
      })
      try {
        const entry = await fetchRunDetail(id)
        updateSession(key, {
          scenario: entry.scenario,
          phase: 'ready',
          response: entry.response,
          cached: entry.cached,
        })
      } catch (err) {
        const message = err instanceof ApiError ? formatErrorBanner(err) : 'Saved assessment could not be loaded.'
        updateSession(key, { phase: 'error', error: message })
      }
    },
    [abortActive, history, session, updateSession],
  )

  const deleteSavedRun = useCallback(async (id: string) => {
    try {
      await removeSavedRun(id)
    } catch (err) {
      if (!(err instanceof ApiError && err.status === 404)) return
    }
    setHistory((prev) => prev.filter((item) => item.id !== id))
    setSession((prev) => (prev?.historyId === id ? null : prev))
  }, [])

  return {
    session,
    history,
    historyStatus,
    serviceHealth,
    submitScenario,
    cancelRun,
    resetSession,
    loadSavedRun,
    deleteSavedRun,
  }
}

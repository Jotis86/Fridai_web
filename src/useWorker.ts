import { useEffect, useState } from 'react'

/** The value once it has stopped changing for a moment (e.g. while dragging a slider). */
export function useDebounced<T>(value: T, ms = 250): T | null {
  const [settled, setSettled] = useState<T | null>(null)
  useEffect(() => {
    const timer = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(timer)
  }, [value, ms])
  return settled
}

/**
 * Run a worker call for a given key (e.g. the selected column) and keep its result.
 * Stale responses are ignored; the previous result stays on screen while the next loads.
 */
export function useWorker<T>(key: string | null, fn: () => Promise<T>) {
  const [state, setState] = useState<{ key: string; data?: T; error?: string } | null>(null)
  useEffect(() => {
    if (key === null) return
    let live = true
    fn().then(
      (data) => live && setState({ key, data }),
      (err: unknown) => live && setState({ key, error: err instanceof Error ? err.message : String(err) }),
    )
    return () => {
      live = false
    }
    // `fn` is rebuilt every render; `key` captures everything it depends on.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key])
  const current = state?.key === key ? state : null
  return {
    data: current ? (current.data ?? null) : (state?.data ?? null),
    error: current?.error ?? null,
    loading: key !== null && current === null,
  }
}

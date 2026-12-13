'use client'

import { useState, useRef, useCallback, useEffect, type RefObject, type DependencyList } from 'react'
import type { Movie } from '@/lib/movies'

export const posterKey = (m: Pick<Movie, 'name' | 'releaseYear'>) => `${m.name}|${m.releaseYear}`

/**
 * One poster store per page. Keys already fetched (or in flight) are never
 * requested again; requests go out in batches of 20, the API's cap.
 */
export function usePosters(postersOn: boolean) {
  const [posters, setPosters] = useState<Record<string, string | null>>({})
  const requested = useRef<Set<string>>(new Set())

  const requestPosters = useCallback((keys: string[]) => {
    if (!postersOn) return
    const fresh = keys.filter(k => !requested.current.has(k))
    if (fresh.length === 0) return
    fresh.forEach(k => requested.current.add(k))
    for (let i = 0; i < fresh.length; i += 20) {
      const batch = fresh.slice(i, i + 20)
      fetch(`/api/posters?${batch.map(k => `f=${encodeURIComponent(k)}`).join('&')}`)
        .then(r => r.ok ? r.json() : { posters: {} })
        .catch(() => ({ posters: {} }))
        // Anything TMDb didn't answer for becomes null, so its slot settles instead of waiting forever.
        .then(({ posters: found }) => setPosters(prev => ({ ...prev, ...Object.fromEntries(batch.map(k => [k, found?.[k] ?? null])) })))
    }
  }, [postersOn])

  return { posters, requestPosters }
}

/**
 * Elements under `root` carrying data-poster-key ask for their poster once they
 * come within about a screen of view. Re-scans whenever `deps` change.
 */
export function useLazyPosters(
  root: RefObject<HTMLElement>,
  postersOn: boolean,
  requestPosters: (keys: string[]) => void,
  deps: DependencyList,
) {
  useEffect(() => {
    const el = root.current
    if (!postersOn || !el) return
    let pending: string[] = []
    let timer: ReturnType<typeof setTimeout> | undefined
    const io = new IntersectionObserver(entries => {
      entries.forEach(e => {
        if (!e.isIntersecting) return
        const key = (e.target as HTMLElement).dataset.posterKey
        if (key) pending.push(key)
        io.unobserve(e.target)
      })
      clearTimeout(timer)
      timer = setTimeout(() => { requestPosters(pending); pending = [] }, 120)
    }, { rootMargin: '600px 0px' })
    el.querySelectorAll('[data-poster-key]').forEach(n => io.observe(n))
    return () => { io.disconnect(); clearTimeout(timer) }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [postersOn, requestPosters, ...deps])
}

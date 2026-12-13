'use client'

import { useEffect, useRef } from 'react'
import type { SeriesViewing } from '@/lib/series'
import Poster from '@/components/Poster'

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
const day = (iso: string, withYear = true) => {
  const [y, m, d] = iso.split('-').map(Number)
  return `${d} ${MONTHS[m - 1]}${withYear ? ` ${y}` : ''}`
}

/** When it was watched, in words. */
export function watchedLabel(v: SeriesViewing): string {
  const { started: s, finished: f } = v
  if (s && f) {
    if (s === f) return day(f)
    return s.slice(0, 4) === f.slice(0, 4) ? `${day(s, false)} to ${day(f)}` : `${day(s)} to ${day(f)}`
  }
  if (s) return `Started ${day(s)}`
  if (f) return `Finished ${day(f)}`
  return v.year ? String(v.year) : 'Before June 2020'
}

/** "Season 4", "Seasons 1–5", or "" when it isn't known. */
export function seasonsLabel(v: SeriesViewing): string {
  const s = [...v.seasons].sort((a, b) => a - b)
  if (!s.length) return v.seasonsLogged ? `Season ${v.seasonsLogged}` : ''
  if (s.length === 1) return `Season ${s[0]}`
  const run = s.every((n, i) => i === 0 || n === s[i - 1] + 1)
  return run ? `Seasons ${s[0]}–${s[s.length - 1]}` : `Seasons ${s.join(', ')}`
}

export function aired(v: SeriesViewing): string {
  const a = v.show.firstAired?.slice(0, 4)
  const b = v.show.lastAired?.slice(0, 4)
  if (!a) return ''
  if (!v.show.ended) return `${a} to now`
  return b && b !== a ? `${a}–${b}` : a
}

export const hours = (mins: number) => Math.round(mins / 60)
export const sortKey = (v: SeriesViewing) => v.finished ?? v.started ?? (v.year ? `${v.year}-00` : '0000')

export default function SeriesDialog({ v, all, onClose }: { v: SeriesViewing; all: SeriesViewing[]; onClose: () => void }) {
  const closeRef = useRef<HTMLButtonElement>(null)
  const onCloseRef = useRef(onClose)
  onCloseRef.current = onClose

  useEffect(() => {
    const previous = document.activeElement as HTMLElement | null
    closeRef.current?.focus()
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onCloseRef.current()
    document.addEventListener('keydown', onKey)
    document.body.style.overflow = 'hidden'
    return () => {
      document.removeEventListener('keydown', onKey)
      document.body.style.overflow = ''
      previous?.focus?.()
    }
  }, [])

  const s = v.show
  const viewingsOfShow = all.filter(x => x.name === v.name).sort((a, b) => sortKey(a).localeCompare(sortKey(b)))
  const totalSeasons = s.seasonCount ?? s.seasons?.length ?? 0
  const facts = [aired(v), s.network, s.language, totalSeasons ? `${totalSeasons} ${totalSeasons === 1 ? 'season' : 'seasons'}` : ''].filter(Boolean).join(', ')
  const genres = (s.genre ?? '').split(',').map(g => g.trim()).filter(Boolean)

  return (
    <div className="dialog-scrim fixed inset-0 z-[100] flex items-end sm:items-center justify-center p-4 sm:p-8 animate-fade-in" onClick={onClose}>
      <div role="dialog" aria-modal="true" aria-labelledby="series-dialog-title"
        className="dialog relative w-full animate-fade-up overflow-y-auto"
        style={{ maxWidth: '34rem', maxHeight: 'calc(100dvh - 32px)', padding: 'var(--s-6)' }}
        onClick={e => e.stopPropagation()}>
        <button ref={closeRef} onClick={onClose} className="icon-btn absolute" style={{ top: 'var(--s-2)', right: 'var(--s-2)' }} aria-label="Close">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" aria-hidden="true">
            <line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/>
          </svg>
        </button>

        <div className="flex flex-col sm:flex-row sm:items-end gap-x-6 gap-y-4">
          <Poster path={s.posterPath ?? null} title={v.name} width={128} eager />
          <div className="min-w-0">
            <h2 id="series-dialog-title" className="font-display pr-10" style={{ fontSize: 'var(--step-4)', lineHeight: 1.05 }}>{v.name}</h2>
            <p className="num" style={{ marginTop: 'var(--s-3)', color: 'var(--text-muted)' }}>
              {facts}
              {s.creators && <>. Created by <span style={{ color: 'var(--text)' }}>{s.creators.split(',').slice(0, 2).join(' and ')}</span></>}
            </p>
          </div>
        </div>

        <dl className="flex gap-8" style={{ marginTop: 'var(--s-5)' }}>
          <div>
            <dt style={{ fontSize: 'var(--step--1)', color: 'var(--text-muted)' }}>IMDb rating</dt>
            <dd className="font-display num" style={{ fontSize: 'var(--step-5)', lineHeight: 1 }}>{v.rating > 0 ? v.rating.toFixed(1) : 'Not rated yet'}</dd>
          </div>
          {s.episodeRuntime ? (
            <div>
              <dt style={{ fontSize: 'var(--step--1)', color: 'var(--text-muted)' }}>Episode length</dt>
              <dd className="font-display num" style={{ fontSize: 'var(--step-5)', lineHeight: 1 }}>{s.episodeRuntime}<span style={{ fontSize: 'var(--step-1)' }}> min</span></dd>
            </div>
          ) : null}
        </dl>

        <p className="measure" style={{ marginTop: 'var(--s-5)', fontSize: 'var(--step-1)', lineHeight: 1.5 }}>
          {s.overview || 'No synopsis on file for this one yet.'}
        </p>

        <h3 style={{ marginTop: 'var(--s-5)', fontSize: 'var(--step--1)', fontWeight: 600, color: 'var(--text-muted)' }}>
          {viewingsOfShow.length > 1 ? 'Watched' : 'When I watched it'}
        </h3>
        <ul className="ledger num" style={{ marginTop: 'var(--s-2)' }}>
          {viewingsOfShow.map(x => (
            <li key={x.no} className="flex justify-between gap-4" style={{ padding: 'var(--s-2) 0' }}>
              <span>{watchedLabel(x)}</span>
              <span style={{ color: 'var(--text-muted)' }} className="text-right">
                {[seasonsLabel(x), x.episodes ? `${x.episodes} episodes` : ''].filter(Boolean).join(', ')}
              </span>
            </li>
          ))}
        </ul>

        {genres.length > 0 && (
          <p style={{ marginTop: 'var(--s-4)', fontSize: 'var(--step--1)', color: 'var(--text-muted)' }}>
            Filed under {genres.slice(0, 3).join(', ').toLowerCase()}.
          </p>
        )}
      </div>
    </div>
  )
}

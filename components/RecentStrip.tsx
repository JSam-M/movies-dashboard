'use client'

import Poster from '@/components/Poster'
import type { Movie } from '@/lib/movies'
import type { SeriesViewing } from '@/lib/series'

export interface RecentItem {
  key: string
  title: string
  /** Poster path; undefined while loading, null when there is none. */
  poster: string | null | undefined
  onSelect: () => void
}

/** "dd/mm/yy" (the film log) → "yyyy-mm-dd", to sort films and series together. */
const filmDate = (d: string) => {
  const [dd, mm, yy] = d.split('/')
  return dd && mm && yy ? `20${yy}-${mm.padStart(2, '0')}-${dd.padStart(2, '0')}` : ''
}

/**
 * The most recent films and series, newest first, one entry per title.
 * `films` arrive newest first already; a series counts from when it was finished (or started).
 */
export function latestWatched(films: Movie[], series: SeriesViewing[], count: number) {
  const all = [
    ...films.slice(0, count).map(m => ({ kind: 'film' as const, date: filmDate(m.date), m })),
    ...series.filter(v => v.finished || v.started).map(v => ({ kind: 'series' as const, date: (v.finished ?? v.started)!, v })),
  ].sort((a, b) => b.date.localeCompare(a.date))
  const seen = new Set<string>()
  return all.filter(x => {
    const k = x.kind === 'film' ? `f:${x.m.name}` : `s:${x.v.name}`
    if (seen.has(k)) return false
    seen.add(k); return true
  }).slice(0, count)
}

interface Props {
  items: RecentItem[]
  postersOn: boolean
  heading?: string
  className?: string
  style?: React.CSSProperties
}

/** The last few films and series watched, as posters with their titles. Each opens its dialog. */
export default function RecentStrip({ items, postersOn, heading = 'Last watched', className = '', style }: Props) {
  if (items.length === 0) return null
  return (
    <div className={className} style={style}>
      <h2 id="recent-heading" style={{ fontSize: 'var(--step--1)', fontWeight: 600, color: 'var(--text-muted)', marginBottom: 'var(--s-3)' }}>
        {heading}
      </h2>
      <ul aria-labelledby="recent-heading" className="grid" style={{ gridTemplateColumns: `repeat(${items.length}, minmax(0, 1fr))`, gap: 'var(--s-3)' }}>
        {items.map(it => (
          <li key={it.key} className="min-w-0">
            <button type="button" onClick={it.onSelect} className="feature-btn block w-full text-left">
              {postersOn && (
                <span className="block" style={{ aspectRatio: '2 / 3' }}>
                  <Poster path={it.poster} title={it.title} width={96} fluid />
                </span>
              )}
              <span className="recent-title block truncate" style={{ fontSize: 'var(--step--1)', marginTop: postersOn ? 'var(--s-2)' : 0, color: 'var(--text)' }}>
                {it.title}
              </span>
            </button>
          </li>
        ))}
      </ul>
    </div>
  )
}

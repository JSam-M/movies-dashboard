'use client'

import type { Movie } from '@/lib/movies'
import { posterKey } from '@/lib/usePosters'
import Poster from '@/components/Poster'

interface Props {
  /** Newest first. */
  movies: Movie[]
  postersOn: boolean
  posters: Record<string, string | null>
  onSelect: (m: Movie) => void
  heading?: string
  className?: string
  style?: React.CSSProperties
}

/** The last few films watched, as posters with their titles. Each opens the film's dialog. */
export default function RecentStrip({ movies, postersOn, posters, onSelect, heading = 'Last watched', className = '', style }: Props) {
  if (movies.length === 0) return null
  return (
    <div className={className} style={style}>
      <h2 id="recent-heading" style={{ fontSize: 'var(--step--1)', fontWeight: 600, color: 'var(--text-muted)', marginBottom: 'var(--s-3)' }}>
        {heading}
      </h2>
      <ul aria-labelledby="recent-heading" className="grid" style={{ gridTemplateColumns: `repeat(${movies.length}, minmax(0, 1fr))`, gap: 'var(--s-3)' }}>
        {movies.map(m => (
          <li key={posterKey(m)} className="min-w-0">
            <button type="button" onClick={() => onSelect(m)} className="feature-btn block w-full text-left">
              {postersOn && (
                <span className="block" style={{ aspectRatio: '2 / 3' }}>
                  <Poster path={posters[posterKey(m)]} title={m.name} width={96} fluid />
                </span>
              )}
              <span className="recent-title block truncate" style={{ fontSize: 'var(--step--1)', marginTop: postersOn ? 'var(--s-2)' : 0, color: 'var(--text)' }}>
                {m.name}
              </span>
            </button>
          </li>
        ))}
      </ul>
    </div>
  )
}

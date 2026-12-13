'use client'

import { useEffect, useRef } from 'react'
import type { Movie } from '@/lib/movies'

export function filmMeta(m: Movie, withDirector = false) {
  const parts = [String(m.releaseYear), m.language, m.runtime]
  if (withDirector) parts.splice(1, 0, m.director.split(',')[0].trim())
  return parts.filter(Boolean).join(', ')
}

export default function FilmDialog({ movie, onClose }: { movie: Movie; onClose: () => void }) {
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

  const genres = movie.genre.split(',').map(g => g.trim()).filter(Boolean)
  const director = movie.director.split(',')[0].trim()

  return (
    <div className="dialog-scrim fixed inset-0 z-[100] flex items-end sm:items-center justify-center p-4 sm:p-8 animate-fade-in"
      onClick={onClose}>
      <div role="dialog" aria-modal="true" aria-labelledby="film-dialog-title"
        className="dialog relative w-full animate-fade-up overflow-y-auto"
        style={{ maxWidth: '34rem', maxHeight: 'calc(100dvh - 32px)', padding: 'var(--s-6)' }}
        onClick={e => e.stopPropagation()}>
        <button ref={closeRef} onClick={onClose} className="icon-btn absolute" style={{ top: 'var(--s-2)', right: 'var(--s-2)' }} aria-label="Close">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" aria-hidden="true">
            <line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/>
          </svg>
        </button>

        <h2 id="film-dialog-title" className="font-display pr-10" style={{ fontSize: 'var(--step-4)', lineHeight: 1.05 }}>
          {movie.name}
        </h2>
        <p className="num" style={{ marginTop: 'var(--s-3)', color: 'var(--text-muted)' }}>
          {filmMeta(movie)}
          {director && director !== 'N/A' && <>. Directed by <span style={{ color: 'var(--text)' }}>{director}</span></>}
        </p>

        <dl className="flex gap-8" style={{ marginTop: 'var(--s-5)' }}>
          <div>
            <dt style={{ fontSize: 'var(--step--1)', color: 'var(--text-muted)' }}>IMDb rating</dt>
            <dd className="font-display num" style={{ fontSize: 'var(--step-5)', lineHeight: 1 }}>
              {movie.tmdbRating > 0 ? movie.tmdbRating.toFixed(1) : 'None'}
            </dd>
          </div>
          {movie.timesWatched >= 2 && (
            <div>
              <dt style={{ fontSize: 'var(--step--1)', color: 'var(--text-muted)' }}>Times watched</dt>
              <dd className="font-display num" style={{ fontSize: 'var(--step-5)', lineHeight: 1 }}>{movie.timesWatched}</dd>
            </div>
          )}
        </dl>

        <p className="measure" style={{ marginTop: 'var(--s-5)', fontSize: 'var(--step-1)', lineHeight: 1.5 }}>
          {movie.overview || 'No synopsis on file for this one.'}
        </p>

        {genres.length > 0 && (
          <p style={{ marginTop: 'var(--s-4)', fontSize: 'var(--step--1)', color: 'var(--text-muted)' }}>
            Filed under {genres.slice(0, 3).join(', ').toLowerCase()}.
          </p>
        )}
      </div>
    </div>
  )
}

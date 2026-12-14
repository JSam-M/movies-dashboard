'use client'

import { useEffect, useState } from 'react'
import Link from 'next/link'
import Poster from '@/components/Poster'
import TitleRows from '@/components/TitleRows'
import { usePosters } from '@/lib/usePosters'

export interface Pick {
  href: string
  title: string
  kind: 'film' | 'series'
  /** "Drama, rated 8.3" style lead-in is built from these. */
  genre: string
  rating: number
  meta: string
  overview: string
  poster?: string | null
  posterKey?: string
}

/** Six titles drawn fresh each day (the same six for everyone that day), from those rated 7.5 or higher. */
function todays(pool: Pick[]): Pick[] {
  const d = new Date()
  const seed = d.getFullYear() * 10000 + (d.getMonth() + 1) * 100 + d.getDate()
  const hash = (s: string) => {
    let h = seed
    for (let i = 0; i < s.length; i++) { h = Math.imul(h ^ s.charCodeAt(i), 2654435761); h ^= h >>> 16 }
    return h >>> 0
  }
  const films = pool.filter(p => p.kind === 'film').sort((a, b) => hash(a.title) - hash(b.title))
  const series = pool.filter(p => p.kind === 'series').sort((a, b) => hash(a.title) - hash(b.title))
  // Five films and a series, the series placed by the day.
  const six = [...films.slice(0, 5)]
  if (series[0]) six.splice(1 + (seed % 5), 0, series[0])
  return six.slice(0, 6)
}

export default function TodaysPicks({ pool, postersOn }: { pool: Pick[]; postersOn: boolean }) {
  // Chosen in the browser, so the picks follow the visitor's date rather than the last deploy.
  const [picks, setPicks] = useState<Pick[]>([])
  useEffect(() => setPicks(todays(pool)), [pool])
  const { posters, requestPosters } = usePosters(postersOn)
  useEffect(() => { if (picks[0]?.posterKey) requestPosters([picks[0].posterKey]) }, [picks, requestPosters])
  const [featured, ...rest] = picks
  if (!featured) return <div style={{ minHeight: 480 }} aria-hidden="true" />

  const poster = featured.posterKey ? (postersOn ? posters[featured.posterKey] : undefined) : featured.poster ?? null
  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-x-12 gap-y-8">
      <Link href={featured.href} className="feature-btn lg:col-span-7 self-start flex flex-col sm:flex-row gap-x-8 gap-y-5 no-underline" style={{ color: 'inherit' }}>
        {(!featured.posterKey || postersOn) && <Poster path={poster} title={featured.title} width={200} eager />}
        <span className="block min-w-0">
          <span className="block num" style={{ color: 'var(--text-muted)' }}>
            {featured.kind === 'series' ? 'Series' : featured.genre}, rated {featured.rating.toFixed(1)}
          </span>
          <span className="block font-display" style={{ fontSize: 'clamp(2.25rem, 5vw, 3.5rem)', lineHeight: 1.02, marginTop: 'var(--s-2)' }}>{featured.title}</span>
          <span className="block num" style={{ marginTop: 'var(--s-3)', color: 'var(--text-muted)' }}>{featured.meta}</span>
          <span className="block measure" style={{ marginTop: 'var(--s-4)', fontSize: 'var(--step-1)', lineHeight: 1.5 }}>{featured.overview}</span>
          <span className="link inline-block" style={{ marginTop: 'var(--s-4)' }}>Read more about this {featured.kind === 'series' ? 'series' : 'film'}</span>
        </span>
      </Link>
      <div className="lg:col-span-5">
        <TitleRows label="More picks for today" postersOn={postersOn} items={rest.map(p => ({ href: p.href, title: p.title, meta: p.meta, rating: p.rating, poster: p.poster, posterKey: p.posterKey }))} />
      </div>
    </div>
  )
}

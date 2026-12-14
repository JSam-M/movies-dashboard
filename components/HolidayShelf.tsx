'use client'

import { useEffect, useRef, useState } from 'react'
import Link from 'next/link'
import Poster from '@/components/Poster'
import Reindeer from '@/components/Reindeer'
import { useAsk } from '@/components/ChatProvider'
import { usePosters } from '@/lib/usePosters'
import { useHolidaySeason, useSnow } from '@/lib/holidaySeason'

export interface HolidayItem { href: string; title: string; sub: string; posterKey: string }

/** Home's "For the holidays" shelf: Christmas and winter films from the list, 1 December to 6 January. */
export default function HolidayShelf({ items, postersOn }: { items: HolidayItem[]; postersOn: boolean }) {
  const season = useHolidaySeason()
  const [snow, setSnow] = useSnow()
  const ask = useAsk()
  const { posters, requestPosters } = usePosters(postersOn)
  const keys = items.map(i => i.posterKey).join('\n')
  useEffect(() => { if (season && keys) requestPosters(keys.split('\n')) }, [season, keys, requestPosters])
  const row = useRef<HTMLUListElement>(null)
  const [ends, setEnds] = useState({ start: true, end: false })
  const measure = () => {
    const el = row.current
    if (el) setEnds({ start: el.scrollLeft < 4, end: el.scrollLeft + el.clientWidth > el.scrollWidth - 4 })
  }
  useEffect(() => {
    if (!season) return
    measure()
    window.addEventListener('resize', measure)
    return () => window.removeEventListener('resize', measure)
  }, [season, items.length]) // eslint-disable-line react-hooks/exhaustive-deps
  // One screenful at a time, less a poster, so the next screen starts with the one that was cut off.
  const move = (dir: 1 | -1) => {
    const el = row.current
    if (el) el.scrollBy({ left: dir * Math.max(el.clientWidth - 180, 180), behavior: 'smooth' })
  }

  if (!season || !items.length) return null

  return (
    <section aria-labelledby="holiday-heading" className="max-w-[1200px] mx-auto px-4 sm:px-8 animate-fade-in" style={{ paddingBottom: 'var(--s-8)' }}>
      <div className="relative flex items-end justify-between gap-x-6" style={{ borderTop: '1px solid var(--text)', paddingTop: 'var(--s-6)' }}>
        {/* Stands on the rule: its hooves sit on the line. */}
        <Reindeer className="absolute w-14 md:w-[84px]" style={{ right: 'var(--s-6)', bottom: '100%', marginBottom: -1 }} />
        <h2 id="holiday-heading" className="font-display" style={{ fontSize: 'var(--step-4)', lineHeight: 1.1 }}>For the <em>holidays</em></h2>
        <div className="hidden md:flex gap-2">
          <button type="button" className="icon-btn" onClick={() => move(-1)} disabled={ends.start} aria-label="Earlier films on the shelf" style={{ opacity: ends.start ? 0.35 : 1 }}>
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" aria-hidden="true"><path d="M15 18l-6-6 6-6" /></svg>
          </button>
          <button type="button" className="icon-btn" onClick={() => move(1)} disabled={ends.end} aria-label="More films on the shelf" style={{ opacity: ends.end ? 0.35 : 1 }}>
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" aria-hidden="true"><path d="M9 18l6-6-6-6" /></svg>
          </button>
        </div>
      </div>
      <div style={{ marginBottom: 'var(--s-5)', marginTop: 'var(--s-1)' }}>
        <p style={{ color: 'var(--text-muted)' }}>
          Christmas and winter films from the list, here until 6 January.{' '}
          <button type="button" className="link" onClick={() => setSnow(!snow)} style={{ padding: '12px 0', margin: '-12px 0' }}>
            {snow ? 'Stop the snow' : 'Let it snow'}
          </button>
        </p>
      </div>
      <ul ref={row} onScroll={measure} className="holiday-row" aria-label="Holiday films">
        {items.map(i => (
          <li key={i.href}>
            <Link href={i.href} className="feature-btn block no-underline" style={{ color: 'inherit' }}>
              <span className="block" style={{ aspectRatio: '2 / 3' }}>
                <Poster path={postersOn ? posters[i.posterKey] ?? null : null} title={i.title} width={160} fluid />
              </span>
              <span className="recent-title block holiday-title" style={{ marginTop: 'var(--s-2)', lineHeight: 1.3 }}>{i.title}</span>
              <span className="block num" style={{ fontSize: 'var(--step--1)', color: 'var(--text-muted)', marginTop: 2 }}>{i.sub}</span>
            </Link>
          </li>
        ))}
      </ul>
      <p style={{ marginTop: 'var(--s-6)' }}>
        <button type="button" className="btn" onClick={() => ask('It’s the holidays. Pick me a Christmas or winter film from the list, and say why.')}>
          Ask for a Christmas film
        </button>
      </p>
    </section>
  )
}

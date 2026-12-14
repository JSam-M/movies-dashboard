'use client'

import { useEffect } from 'react'
import Link from 'next/link'
import Poster from '@/components/Poster'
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
  if (!season || !items.length) return null

  return (
    <section aria-labelledby="holiday-heading" className="max-w-[1200px] mx-auto px-4 sm:px-8 animate-fade-in" style={{ paddingBottom: 'var(--s-8)' }}>
      <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1" style={{ marginBottom: 'var(--s-5)', borderTop: '1px solid var(--text)', paddingTop: 'var(--s-6)' }}>
        <h2 id="holiday-heading" className="font-display" style={{ fontSize: 'var(--step-4)', lineHeight: 1.1 }}>For the <em>holidays</em></h2>
        <p style={{ color: 'var(--text-muted)' }}>
          Christmas and winter films from the list, here until 6 January.{' '}
          <button type="button" className="link" onClick={() => setSnow(!snow)} style={{ minHeight: 44 }}>
            {snow ? 'Stop the snow' : 'Let it snow'}
          </button>
        </p>
      </div>
      <ul className="holiday-grid gap-x-4 gap-y-6" style={{ ['--cols' as string]: items.length <= 9 ? items.length : Math.ceil(items.length / 2) }}>
        {items.map(i => (
          <li key={i.href} className="min-w-0">
            <Link href={i.href} className="feature-btn block no-underline" style={{ color: 'inherit' }}>
              <span className="block" style={{ aspectRatio: '2 / 3' }}>
                <Poster path={postersOn ? posters[i.posterKey] ?? null : null} title={i.title} width={160} fluid />
              </span>
              <span className="recent-title block" style={{ marginTop: 'var(--s-2)', lineHeight: 1.3 }}>{i.title}</span>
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

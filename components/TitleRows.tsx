'use client'

import { useEffect } from 'react'
import Link from 'next/link'
import Poster from '@/components/Poster'
import { usePosters } from '@/lib/usePosters'

export interface RowItem {
  href: string
  title: string
  /** One line under the title, e.g. "2015, Malayalam, 157 min". */
  meta: string
  rating: number
  /** Series bring their poster path; films are looked up by posterKey. */
  poster?: string | null
  posterKey?: string
}

/** A ledger of titles: poster, name, a line of facts, and the IMDb rating on the right. */
export default function TitleRows({ items, postersOn, label, size = 'large' }: { items: RowItem[]; postersOn: boolean; label?: string; size?: 'large' | 'small' }) {
  const { posters, requestPosters } = usePosters(postersOn)
  const keys = items.flatMap(i => i.posterKey ? [i.posterKey] : []).join('\n')
  useEffect(() => { if (keys) requestPosters(keys.split('\n')) }, [keys, requestPosters])
  const big = size === 'large'
  return (
    <ul className="ledger" aria-label={label}>
      {items.map(i => {
        const poster = i.posterKey ? (postersOn ? posters[i.posterKey] : undefined) : i.poster ?? null
        const showPoster = !i.posterKey || postersOn
        return (
          <li key={i.href}>
            <Link href={i.href} className="row-btn flex items-center justify-between gap-4 no-underline" style={{ padding: 'var(--s-3) 0', color: 'inherit' }}>
              {showPoster && <Poster path={poster} title={i.title} width={big ? 56 : 40} />}
              <span className="min-w-0 flex-1">
                <span className="block font-display" style={{ fontSize: big ? 'var(--step-2)' : 'var(--step-1)', lineHeight: 1.15 }}>{i.title}</span>
                <span className="block num" style={{ fontSize: 'var(--step--1)', color: 'var(--text-muted)', marginTop: 'var(--s-1)' }}>{i.meta}</span>
              </span>
              {i.rating > 0 && (
                <span className="font-display num flex-shrink-0" style={{ fontSize: big ? 'var(--step-2)' : 'var(--step-1)' }} aria-label={`IMDb ${i.rating.toFixed(1)}`}>
                  {i.rating.toFixed(1)}
                </span>
              )}
            </Link>
          </li>
        )
      })}
    </ul>
  )
}

'use client'

import { useEffect } from 'react'
import Link from 'next/link'
import Poster from '@/components/Poster'
import { usePosters } from '@/lib/usePosters'

export interface GridItem {
  href: string
  title: string
  sub?: string
  /** Series bring their poster path; films are looked up by posterKey. */
  poster?: string | null
  posterKey?: string
}

/** The last few films and series watched, as small posters with their titles. */
export default function RecentStrip({ items, postersOn, className = '', style }: { items: GridItem[]; postersOn: boolean; className?: string; style?: React.CSSProperties }) {
  const { posters, requestPosters } = usePosters(postersOn)
  const keys = items.flatMap(i => i.posterKey ? [i.posterKey] : []).join('\n')
  useEffect(() => { if (keys) requestPosters(keys.split('\n')) }, [keys, requestPosters])
  if (!items.length) return null
  return (
    <div className={className} style={style}>
      <h2 id="recent-heading" style={{ fontSize: 'var(--step--1)', fontWeight: 600, color: 'var(--text-muted)', marginBottom: 'var(--s-3)' }}>Last watched</h2>
      <ul aria-labelledby="recent-heading" className="grid" style={{ gridTemplateColumns: `repeat(${items.length}, minmax(0, 1fr))`, gap: 'var(--s-3)' }}>
        {items.map(i => (
          <li key={i.href} className="min-w-0">
            <Link href={i.href} className="feature-btn block no-underline" style={{ color: 'inherit' }}>
              <span className="block" style={{ aspectRatio: '2 / 3' }}>
                <Poster path={i.posterKey ? (postersOn ? posters[i.posterKey] : null) : i.poster ?? null} title={i.title} width={96} fluid />
              </span>
              <span className="recent-title block truncate" style={{ fontSize: 'var(--step--1)', marginTop: 'var(--s-2)' }}>{i.title}</span>
            </Link>
          </li>
        ))}
      </ul>
    </div>
  )
}

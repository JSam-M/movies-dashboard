'use client'

import { useEffect } from 'react'
import TitleCard from '@/components/TitleCard'
import { usePosters } from '@/lib/usePosters'

export interface GridItem {
  href: string
  title: string
  sub?: string
  /** Series bring their poster path; films are looked up by posterKey. */
  poster?: string | null
  posterKey?: string
}

/** A row or grid of title cards. Film posters are fetched in one batch. */
export default function PosterGrid({ items, postersOn, className = 'grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6 gap-x-4 gap-y-7', label }:
  { items: GridItem[]; postersOn: boolean; className?: string; label?: string }) {
  const { posters, requestPosters } = usePosters(postersOn)
  const keys = items.flatMap(i => i.posterKey ? [i.posterKey] : []).join('\n')
  useEffect(() => { if (keys) requestPosters(keys.split('\n')) }, [keys, requestPosters])
  return (
    <ul className={className} aria-label={label}>
      {items.map((i, n) => (
        <li key={i.href}>
          <TitleCard href={i.href} title={i.title} sub={i.sub} eager={n < 6}
            poster={i.posterKey ? (postersOn ? posters[i.posterKey] : null) : i.poster ?? null} />
        </li>
      ))}
    </ul>
  )
}

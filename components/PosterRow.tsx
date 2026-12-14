'use client'

import { useEffect } from 'react'
import TitleCard from '@/components/TitleCard'
import { usePosters } from '@/lib/usePosters'
import type { GridItem } from '@/components/PosterGrid'

/** One shelf: a row of title cards that scrolls sideways. Film posters load in one batch. */
export default function PosterRow({ items, postersOn, label }: { items: GridItem[]; postersOn: boolean; label: string }) {
  const { posters, requestPosters } = usePosters(postersOn)
  const keys = items.flatMap(i => i.posterKey ? [i.posterKey] : []).join('\n')
  useEffect(() => { if (keys) requestPosters(keys.split('\n')) }, [keys, requestPosters])
  return (
    <ul className="poster-row" aria-label={label}>
      {items.map(i => (
        <li key={i.href}>
          <TitleCard href={i.href} title={i.title} sub={i.sub}
            poster={i.posterKey ? (postersOn ? posters[i.posterKey] : null) : i.poster ?? null} />
        </li>
      ))}
    </ul>
  )
}

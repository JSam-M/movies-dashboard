import type { Metadata } from 'next'
import { Suspense } from 'react'
import Shell from '@/components/Shell'
import Library from '@/components/Library'
import { getFilms, getShows, showItem } from '@/lib/catalog'

export const metadata: Metadata = { title: 'Series', description: 'Every series watched, season by season, with IMDb ratings.' }

// Read at build time: a change to series.csv or series.json is a push, and a push redeploys.
export default function SeriesPage() {
  const shows = getShows()
  return (
    <Shell current="series" footerNote={`${getFilms().length} films and ${shows.length} series logged since 2019.`}>
      <Suspense><Library kind="series" items={shows.map(showItem)} postersOn /></Suspense>
    </Shell>
  )
}

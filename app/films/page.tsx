import type { Metadata } from 'next'
import { Suspense } from 'react'
import Shell from '@/components/Shell'
import Library from '@/components/Library'
import { getFilms, getShows, filmItem, postersEnabled } from '@/lib/catalog'

export const metadata: Metadata = { title: 'Films', description: 'Every film watched since 2019, with IMDb ratings. Search, filter and sort.' }

export default function FilmsPage() {
  const films = getFilms()
  return (
    <Shell current="films" footerNote={`${films.length} films and ${getShows().length} series logged since 2019.`}>
      <Suspense><Library kind="film" items={films.map(filmItem)} postersOn={postersEnabled()} /></Suspense>
    </Shell>
  )
}

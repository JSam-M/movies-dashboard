import type { Metadata } from 'next'
import { getSeries, getSeriesForClient } from '@/lib/series'
import SeriesView from '@/components/SeriesView'
import { getUniqueMovies } from '@/lib/movies'

export const metadata: Metadata = {
  title: 'Series log',
  description: 'Every series watched, with the seasons and dates.',
}

// Read at build time: a change to series.csv or series.json is a push, and a push redeploys.
export default function SeriesPage() {
  const { updatedAt } = getSeries()
  const viewings = getSeriesForClient()
  return <SeriesView viewings={viewings} updatedAt={updatedAt} filmCount={getUniqueMovies().length} />
}

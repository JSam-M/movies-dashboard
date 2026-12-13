import type { Metadata } from 'next'
import { getSeries } from '@/lib/series'
import SeriesView from '@/components/SeriesView'

export const metadata: Metadata = {
  title: 'Series',
  description: 'Every series watched, with the seasons and dates.',
}

// Read at build time: a change to series.csv or series.json is a push, and a push redeploys.
export default function SeriesPage() {
  const { viewings, updatedAt } = getSeries()
  return <SeriesView viewings={viewings} updatedAt={updatedAt} />
}

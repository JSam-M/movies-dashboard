import type { Metadata } from 'next'
import { Suspense } from 'react'
import Shell from '@/components/Shell'
import StatsView from '@/components/StatsView'
import { getStatsData, ratingsUpdatedAt } from '@/lib/catalog'

export const metadata: Metadata = { title: 'Stats', description: 'Films and series watched, year by year: how much, what kind, and the best rated.' }

export default function StatsPage() {
  const { filmViews, seriesViews, filmCount, seriesCount } = getStatsData()
  return (
    <Shell current="stats" footerNote={`${filmCount} films and ${seriesCount} series logged since 2019.`}>
      <Suspense><StatsView filmViews={filmViews} seriesViews={seriesViews} ratingsUpdated={ratingsUpdatedAt()} /></Suspense>
    </Shell>
  )
}

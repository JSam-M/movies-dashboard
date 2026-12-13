import { NextResponse } from 'next/server'
import { getMovies, getUniqueMovies, getStats, ratingsUpdatedAt } from '@/lib/movies'
import { postersEnabled } from '@/lib/tmdb'
import { getSeriesForClient } from '@/lib/series'

export const dynamic = 'force-static'
export const revalidate = 3600

export async function GET() {
  const all     = getMovies()
  const unique  = getUniqueMovies()
  const stats   = getStats(unique, all)
  return NextResponse.json({ movies: unique, allEntries: all, stats, posters: postersEnabled(), ratingsUpdated: ratingsUpdatedAt(), series: getSeriesForClient() })
}

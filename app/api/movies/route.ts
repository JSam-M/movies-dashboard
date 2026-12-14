import { NextResponse } from 'next/server'
import { getUniqueMovies } from '@/lib/movies'
import { getSeries } from '@/lib/series'

export const dynamic = 'force-static'
export const revalidate = 3600

// For the chat: what's on the list, with no watch dates (the site never shows when anything was watched).
export async function GET() {
  const movies = getUniqueMovies().map(({ date: _date, location: _location, ...m }) => m) // eslint-disable-line @typescript-eslint/no-unused-vars
  const series = Array.from(new Set(getSeries().viewings.map(v => v.name))).map(name => ({ name }))
  return NextResponse.json({ movies, series })
}

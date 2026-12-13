import { NextResponse } from 'next/server'
import { getUniqueMovies } from '@/lib/movies'
import { findPoster, findPosterById, postersEnabled } from '@/lib/tmdb'

// Must run per request: the answer depends on the query string. Caching comes from
// fetch revalidation (30 days) in lib/tmdb.ts and the Cache-Control header below.
export const dynamic = 'force-dynamic'

// GET /api/posters?f=Premam|2015&f=Inside%20Job|2010
// Only films that are on the list are looked up, so this can't be used as an open TMDb proxy.
export async function GET(req: Request) {
  if (!postersEnabled()) return NextResponse.json({ posters: {} })

  const wanted = new URL(req.url).searchParams.getAll('f').slice(0, 20)
  const onList = new Map(getUniqueMovies().map(m => [`${m.name}|${m.releaseYear}`, m]))

  let failed = false
  const entries = await Promise.all(wanted.filter(k => onList.has(k)).map(async key => {
    const sep = key.lastIndexOf('|')
    const name = key.slice(0, sep)
    const year = parseInt(key.slice(sep + 1)) || undefined
    try {
      // Prefer the exact film the ratings job matched; fall back to a search by name.
      const m = onList.get(key)
      return [key, m?.tmdbId ? await findPosterById(m.tmdbId, m.tmdbType) : await findPoster(name, year)] as const
    } catch {
      failed = true
      return [key, null] as const
    }
  }))

  return NextResponse.json(
    { posters: Object.fromEntries(entries) },
    { headers: { 'Cache-Control': failed ? 'no-store' : 'public, s-maxage=86400, stale-while-revalidate=604800' } },
  )
}

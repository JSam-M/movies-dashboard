import { NextResponse } from 'next/server'
import { getFilm, getShow } from '@/lib/catalog'
import { postersEnabled, watchProviders } from '@/lib/tmdb'

// Per request: the answer depends on the visitor's country. TMDB answers are cached a day in lib/tmdb.ts.
export const dynamic = 'force-dynamic'

// GET /api/where?film=<slug> or ?series=<slug>
// Only titles on the list are looked up. The country comes from Vercel's geo header (country only,
// never stored); ?country=XX overrides it, and without either it falls back to the UK.
export async function GET(req: Request) {
  if (!postersEnabled()) return NextResponse.json({ enabled: false })
  const url = new URL(req.url)
  const film = url.searchParams.get('film')
  const series = url.searchParams.get('series')
  const tmdb = film ? getFilm(film)?.tmdb : series ? getShow(series)?.tmdb : null
  if (!tmdb) return NextResponse.json({ enabled: false }, { status: 404 })

  const asked = url.searchParams.get('country')?.toUpperCase()
  const country = asked && /^[A-Z]{2}$/.test(asked) ? asked : req.headers.get('x-vercel-ip-country')?.toUpperCase() || 'GB'
  try {
    const options = await watchProviders(tmdb.id, tmdb.type, country)
    // Private: the CDN must not hand one country's answer to a visitor from another.
    return NextResponse.json({ enabled: true, country, ...options }, { headers: { 'Cache-Control': 'private, max-age=3600' } })
  } catch {
    return NextResponse.json({ enabled: false }, { headers: { 'Cache-Control': 'no-store' } })
  }
}

// Server-only TMDb poster lookup.
// Set TMDB_API_KEY on the host: either a v3 API key or a v4 read access token (starts "eyJ").

const API = 'https://api.themoviedb.org/3'
const MONTH = 60 * 60 * 24 * 30

export const IMAGE_BASE = 'https://image.tmdb.org/t/p'

export function postersEnabled(): boolean {
  return !!process.env.TMDB_API_KEY
}

async function search(name: string, year?: number): Promise<string | null> {
  const key = process.env.TMDB_API_KEY
  if (!key) return null
  const isToken = key.startsWith('eyJ')
  const params = new URLSearchParams({ query: name, include_adult: 'false' })
  if (year) params.set('primary_release_year', String(year))
  if (!isToken) params.set('api_key', key)

  const res = await fetch(`${API}/search/movie?${params}`, {
    headers: isToken ? { Authorization: `Bearer ${key}`, accept: 'application/json' } : { accept: 'application/json' },
    next: { revalidate: MONTH },
  })
  if (!res.ok) throw new Error(`TMDb ${res.status}`)
  const data = await res.json() as { results?: { poster_path: string | null; title: string }[] }
  const hit = data.results?.find(r => r.poster_path)
  return hit?.poster_path ?? null
}

/** Poster for a known TMDB id: the film the ratings job matched (or the owner pinned). */
export async function findPosterById(id: number, type: 'movie' | 'tv' = 'movie'): Promise<string | null> {
  const key = process.env.TMDB_API_KEY
  if (!key) return null
  const isToken = key.startsWith('eyJ')
  const params = new URLSearchParams()
  if (!isToken) params.set('api_key', key)
  const res = await fetch(`${API}/${type}/${id}?${params}`, {
    headers: isToken ? { Authorization: `Bearer ${key}`, accept: 'application/json' } : { accept: 'application/json' },
    next: { revalidate: MONTH },
  })
  if (!res.ok) throw new Error(`TMDb ${res.status}`)
  const data = await res.json() as { poster_path?: string | null }
  return data.poster_path ?? null
}

/** Poster path such as "/abc123.jpg", or null when TMDb has none. */
export async function findPoster(name: string, year?: number): Promise<string | null> {
  const exact = await search(name, year)
  if (exact || !year) return exact
  // Regional releases are often dated a year apart on TMDb; retry without the year.
  return search(name)
}

export interface Provider { name: string; logo: string | null }
export interface WatchOptions { link: string | null; stream: Provider[]; free: Provider[]; rent: Provider[]; buy: Provider[] }

interface RawProvider { provider_id: number; provider_name: string; logo_path: string | null; display_priority: number }
type RawCountry = { link?: string } & Partial<Record<'flatrate' | 'free' | 'ads' | 'rent' | 'buy', RawProvider[]>>

/**
 * Where a title can be watched in one country (data from JustWatch, through TMDB; credit it where shown).
 * One TMDB call per title covers every country and is cached for a day.
 */
export async function watchProviders(id: number, type: 'movie' | 'tv', country: string): Promise<WatchOptions | null> {
  const key = process.env.TMDB_API_KEY
  if (!key) return null
  const isToken = key.startsWith('eyJ')
  const params = new URLSearchParams()
  if (!isToken) params.set('api_key', key)
  const res = await fetch(`${API}/${type}/${id}/watch/providers?${params}`, {
    headers: isToken ? { Authorization: `Bearer ${key}`, accept: 'application/json' } : { accept: 'application/json' },
    next: { revalidate: 60 * 60 * 24 },
  })
  if (!res.ok) throw new Error(`TMDb ${res.status}`)
  const data = await res.json() as { results?: Record<string, RawCountry> }
  const c = data.results?.[country] ?? {}
  const list = (...groups: (RawProvider[] | undefined)[]) => {
    const seen = new Set<number>()
    const all = groups.flatMap(g => g ?? []).sort((a, b) => a.display_priority - b.display_priority)
      .filter(p => !seen.has(p.provider_id) && seen.add(p.provider_id))
    // A service's ad-supported plan ("Amazon Prime Video with Ads", "Netflix Standard with Ads") is the same
    // app and link as the service: show it only when the service itself isn't listed, as "Name (with ads)".
    const full = new Set(all.filter(p => !adPlan(p.provider_name)).map(p => p.provider_name.toLowerCase()))
    const names = new Set<string>()
    return all.flatMap(p => {
      const base = adPlan(p.provider_name)
      const name = base ? `${base} (with ads)` : p.provider_name
      if (base && full.has(base.toLowerCase())) return []
      if (names.has(name)) return []
      names.add(name)
      return [{ name, logo: p.logo_path }]
    }).slice(0, 6)
  }
  return { link: c.link ?? null, stream: list(c.flatrate), free: list(c.free, c.ads), rent: list(c.rent), buy: list(c.buy) }
}

/** The service behind an ad-supported plan ("Netflix Standard with Ads" → "Netflix"), or null if it isn't one. */
function adPlan(name: string): string | null {
  const m = name.match(/^(.*?)\s+(?:standard\s+|basic\s+)?with\s+ads$/i)
  return m ? m[1] : null
}

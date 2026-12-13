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

// Small TMDB client shared by the ratings job and the match checker.
// The key may be a v3 API key or a v4 read access token (starts "eyJ").

const BASE = process.env.TMDB_API_BASE || 'https://api.themoviedb.org/3'   // override only for testing

export function tmdbClient(rawKey) {
  const key = rawKey?.trim()
  if (!key) throw new Error('TMDB_API_KEY is not set.')
  const isToken = key.startsWith('eyJ')

  async function get(pathname, params = {}) {
    const q = new URLSearchParams(params)
    if (!isToken) q.set('api_key', key)
    for (let attempt = 0; ; attempt++) {
      const res = await fetch(`${BASE}${pathname}?${q}`, {
        headers: isToken ? { Authorization: `Bearer ${key}`, accept: 'application/json' } : { accept: 'application/json' },
      })
      if (res.status === 429 && attempt < 5) { await new Promise(r => setTimeout(r, 1000 * (attempt + 1))); continue }
      if (res.status === 401) throw Object.assign(new Error('TMDB rejected the API key (401).'), { fatal: true })
      if (!res.ok) throw new Error(`TMDB ${res.status} for ${pathname}`)
      return res.json()
    }
  }

  /** TMDB id for an IMDb id, or null. */
  async function idForImdb(imdbId) {
    const r = await get(`/find/${imdbId}`, { external_source: 'imdb_id' })
    return r.movie_results?.[0]?.id ?? null
  }

  /** The facts the site shows about a film, from TMDB. */
  async function details(tmdbId) {
    const d = await get(`/movie/${tmdbId}`, { append_to_response: 'credits' })
    const directors = (d.credits?.crew ?? []).filter(c => c.job === 'Director').map(c => c.name)
    return {
      tmdbId: d.id,
      imdbId: d.imdb_id || null,
      title: d.title,
      originalTitle: d.original_title,
      releaseDate: d.release_date || '',
      year: parseInt((d.release_date || '').slice(0, 4)) || 0,
      language: languageName(d.original_language),
      runtime: d.runtime || 0,
      genre: (d.genres ?? []).map(g => g.name).join(', '),
      director: directors.join(', '),
      overview: d.overview || '',
      posterPath: d.poster_path || null,
      tmdbScore: d.vote_average || null,
      votes: d.vote_count || 0,
    }
  }

  return { get, idForImdb, details }
}

const names = new Intl.DisplayNames(['en'], { type: 'language' })
export function languageName(code) {
  if (!code) return ''
  if (code === 'cn') return 'Cantonese'
  try { return names.of(code) ?? code } catch { return code }
}

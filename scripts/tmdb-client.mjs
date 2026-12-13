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

  /** TMDB entry for an IMDb id: a film, or a series (some anthologies are listed as one), or null. */
  async function findImdb(imdbId) {
    const r = await get(`/find/${imdbId}`, { external_source: 'imdb_id' })
    const m = r.movie_results?.[0]
    if (m) return { id: m.id, type: 'movie', score: m.vote_average || null }
    const t = r.tv_results?.[0]
    return t ? { id: t.id, type: 'tv', score: t.vote_average || null } : null
  }

  /** TMDB film id for an IMDb id, or null. */
  async function idForImdb(imdbId) {
    const hit = await findImdb(imdbId)
    return hit?.type === 'movie' ? hit.id : null
  }

  /** The facts the site shows about a film (or a series), from TMDB. */
  async function details(tmdbId, type = 'movie') {
    if (type === 'tv') return seriesDetails(tmdbId)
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

  async function seriesDetails(tmdbId) {
    const d = await get(`/tv/${tmdbId}`, { append_to_response: 'credits,external_ids' })
    const creators = (d.created_by ?? []).map(c => c.name)
    const directors = creators.length ? creators : (d.credits?.crew ?? []).filter(c => c.job === 'Director').map(c => c.name)
    const perEpisode = d.episode_run_time?.[0] || d.last_episode_to_air?.runtime || 0
    return {
      tmdbId: d.id,
      type: 'tv',
      imdbId: d.external_ids?.imdb_id || null,
      title: d.name,
      originalTitle: d.original_name,
      releaseDate: d.first_air_date || '',
      year: parseInt((d.first_air_date || '').slice(0, 4)) || 0,
      language: languageName(d.original_language),
      runtime: perEpisode * (d.number_of_episodes || 1),
      genre: (d.genres ?? []).map(g => g.name).join(', '),
      director: directors.join(', '),
      overview: d.overview || '',
      posterPath: d.poster_path || null,
      tmdbScore: d.vote_average || null,
      votes: d.vote_count || 0,
    }
  }

  return { get, findImdb, idForImdb, details }
}

const names = new Intl.DisplayNames(['en'], { type: 'language' })
export function languageName(code) {
  if (!code) return ''
  if (code === 'cn') return 'Cantonese'
  try { return names.of(code) ?? code } catch { return code }
}

/**
 * A pin from data/imdb-ids.json: "tt…", or { "imdb": "tt…", "details": false } to take only the
 * rating from that IMDb entry and keep the film's own details (e.g. one part of a film IMDb lists whole).
 */
export function parsePin(v) {
  if (typeof v === 'string') return { imdb: v, details: true }
  return { imdb: v?.imdb, details: v?.details !== false }
}

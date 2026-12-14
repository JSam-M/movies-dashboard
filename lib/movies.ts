import fs from 'fs'
import path from 'path'
import Papa from 'papaparse'
import { imdbGenres } from '@/lib/format'

export interface Movie {
  no: number
  date: string
  name: string
  language: string
  year: number
  good: string
  timesWatched: number
  location: string
  director: string
  runtime: string
  genre: string
  /** IMDb rating from public/ratings.json; where IMDb has none, TMDB's current score (then the CSV's) stands in. 0 means no score anywhere. */
  tmdbRating: number
  ratingSource: 'imdb' | 'tmdb'
  /** The film's TMDB id when the ratings job has matched it; posters use it. */
  tmdbId?: number
  /** TMDB tags it with Christmas keywords (for Home's December shelf). */
  holiday?: boolean
  /** 'tv' when that TMDB entry is a series (an anthology IMDb lists as one). */
  tmdbType?: 'movie' | 'tv'
  releaseYear: number
  overview: string
  apiStatus: string
  runtimeMins: number
}

function parseRuntime(val: string): number {
  if (!val) return 0
  const n = parseInt(val)
  return isNaN(n) ? 0 : n
}

let cachedMovies: Movie[] | null = null

/** IMDb's details through OMDb: the main source for a film's details, over the CSV's TMDB ones. */
interface OmdbDetails { overview?: string; genre?: string; director?: string; runtime?: number }
interface RatingMeta { year?: number; overview?: string; genre?: string; director?: string; runtime?: number }
interface RatingsFile {
  updatedAt?: string
  films?: Record<string, { tmdbId?: number | null; tmdbType?: 'movie' | 'tv'; imdb?: number | null; tmdb?: number | null; votes?: number | null; meta?: RatingMeta; omdb?: OmdbDetails; holiday?: boolean }>
}
let cachedRatings: RatingsFile | null = null

/** IMDb ratings written weekly by scripts/update-ratings.mjs. Empty if the file isn't there yet. */
function getRatings(): RatingsFile {
  if (cachedRatings) return cachedRatings
  try {
    cachedRatings = JSON.parse(fs.readFileSync(path.join(process.cwd(), 'public', 'ratings.json'), 'utf-8'))
  } catch {
    cachedRatings = {}
  }
  return cachedRatings!
}

/** The date the IMDb ratings were last refreshed (YYYY-MM-DD), or null if they come only from the CSV. */
export function ratingsUpdatedAt(): string | null {
  return getRatings().updatedAt ?? null
}

export function getMovies(): Movie[] {
  if (cachedMovies) return cachedMovies

  const filePath = path.join(process.cwd(), 'public', 'movies.csv')
  const csv = fs.readFileSync(filePath, 'utf-8')

  const result = Papa.parse(csv, { header: true, skipEmptyLines: true })

  cachedMovies = (result.data as Record<string, string>[]).map(row => ({
    no:           parseInt(row['No.']) || 0,
    date:         row['Date'] || '',
    name:         row['Name'] || '',
    language:     row['Language'] || '',
    year:         parseInt(row['Year']) || 0,
    good:         row['Good?'] || '',
    timesWatched: parseFloat(row["N'th time of watching"]) || 1,
    location:     row['Location'] || '',
    director:     row['Director'] || '',
    runtime:      row['Runtime'] || '',
    genre:        row['Genre'] || '',
    tmdbRating:   parseFloat(row['TMDb_Rating']) || 0,
    ratingSource: 'tmdb' as const,
    releaseYear:  parseInt(row['Release_Year']) || 0,
    overview:     row['Overview'] || '',
    apiStatus:    row['API_Status'] || '',
    runtimeMins:  parseRuntime(row['Runtime']),
  }))

  // Lay IMDb ratings over the CSV's scores, keyed the same way as getUniqueMovies.
  // Where IMDb has no rating, TMDB's current score from the same file stands in,
  // then the CSV's own score. The site labels every rating IMDb (the owner's choice).
  const fresh = getRatings().films ?? {}
  for (const m of cachedMovies) {
    const r = fresh[`${m.name}|${m.releaseYear}`]
    if (!r) continue
    if (r.imdb && r.imdb > 0) { m.tmdbRating = r.imdb; m.ratingSource = 'imdb' }
    else if (r.tmdb && r.tmdb > 0) m.tmdbRating = r.tmdb
    if (r.tmdbId) { m.tmdbId = r.tmdbId; m.tmdbType = r.tmdbType ?? 'movie' }
    if (r.holiday) m.holiday = true
    // A pinned film (data/imdb-ids.json) brings its own facts, replacing the CSV's wrong match.
    const meta = r.meta
    if (meta) {
      if (meta.year)     m.releaseYear = meta.year
      if (meta.overview) m.overview = meta.overview
      if (meta.genre)    m.genre = meta.genre
      if (meta.director) m.director = meta.director
      if (meta.runtime)  { m.runtime = `${meta.runtime} min`; m.runtimeMins = meta.runtime }
    }
    // IMDb's details (through OMDb) come first; the CSV's and the pin's TMDB details are the backup.
    const o = r.omdb
    if (o) {
      if (o.overview) m.overview = o.overview
      if (o.genre)    m.genre = o.genre
      if (o.director) m.director = o.director
      if (o.runtime)  { m.runtime = `${o.runtime} min`; m.runtimeMins = o.runtime }
    }
  }
  // One genre vocabulary (IMDb's) whichever source a film's details came from.
  for (const m of cachedMovies) m.genre = imdbGenres(m.genre)

  // One film logged under two names ("Care of Kancharapalem" and "C/o Kancharapalem") is one film:
  // rows that matched the same TMDB entry all take the most recently logged name (the CSV is newest first).
  const canonical = new Map<string, { name: string; releaseYear: number }>()
  for (const m of cachedMovies) {
    if (!m.tmdbId) continue
    const key = `${m.tmdbType ?? 'movie'}:${m.tmdbId}`
    const first = canonical.get(key)
    if (!first) canonical.set(key, { name: m.name, releaseYear: m.releaseYear })
    else { m.name = first.name; m.releaseYear = first.releaseYear }
  }

  return cachedMovies
}

export function getUniqueMovies(): Movie[] {
  const movies = getMovies()
  const seen = new Map<string, Movie>()
  // CSV is newest-first, so first occurrence = most recent watch.
  // Key includes release year so same-titled remakes stay separate entries.
  for (const m of movies) {
    const key = `${m.name}|${m.releaseYear}`
    if (!seen.has(key)) seen.set(key, m)
    else {
      const existing = seen.get(key)!
      if (m.timesWatched > existing.timesWatched)
        seen.set(key, { ...existing, timesWatched: m.timesWatched })
    }
  }
  return Array.from(seen.values())
}

export function getStats(movies: Movie[], allEntries: Movie[]) {
  const names = new Set(movies.map(m => m.name))
  const entries = allEntries.filter(m => names.has(m.name))

  const totalHours = entries.reduce((s, m) => s + m.runtimeMins, 0) / 60
  const avgRating  = movies.filter(m => m.tmdbRating > 0)
                           .reduce((s, m, _, a) => s + m.tmdbRating / a.length, 0)

  const genreCount: Record<string, number> = {}
  movies.forEach(m => {
    m.genre.split(',').forEach(g => {
      const t = g.trim()
      if (t) genreCount[t] = (genreCount[t] || 0) + 1
    })
  })

  const langCount: Record<string, number> = {}
  movies.forEach(m => { langCount[m.language] = (langCount[m.language] || 0) + 1 })

  const yearCount: Record<number, number> = {}
  entries.forEach(m => {
    const y = parseInt(m.date.split('/')[2]) + 2000
    if (!isNaN(y)) yearCount[y] = (yearCount[y] || 0) + 1
  })

  const dirCount: Record<string, number> = {}
  movies.forEach(m => {
    m.director.split(',').forEach(d => {
      const t = d.trim()
      if (t && t !== 'N/A') dirCount[t] = (dirCount[t] || 0) + 1
    })
  })

  return {
    total: movies.length,
    totalEntries: entries.length,
    totalHours: Math.round(totalHours),
    totalDays: +(totalHours / 24).toFixed(1),
    avgRating: +avgRating.toFixed(1),
    rewatched: movies.filter(m => m.timesWatched >= 2).length,
    languages: Object.keys(langCount).length,
    genreCount,
    langCount,
    yearCount,
    dirCount,
  }
}

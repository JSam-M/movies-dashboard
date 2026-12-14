// The site's one view of the data: every film and every series as a title with its viewings.
// Server-only (reads the CSVs through lib/movies and lib/series). Pages pass slim pieces to the browser.

import fs from 'fs'
import path from 'path'
import { getMovies, getUniqueMovies, ratingsUpdatedAt } from '@/lib/movies'
import { getSeries } from '@/lib/series'
import { postersEnabled } from '@/lib/tmdb'
import { filmSlug, seriesSlug } from '@/lib/slug'
import { imdbGenres, isoFromLog, listOf, toMonth, withRomCom } from '@/lib/format'
import { viewingKey } from '@/lib/seriesFormat'

export interface Film {
  kind: 'film'
  slug: string
  name: string
  releaseYear: number
  language: string
  genre: string
  director: string
  runtime: string
  runtimeMins: number
  rating: number
  /** Times watched in all, from the log's "N'th time" column (counts watches before the log began). */
  times: number
  overview: string
  /** Logged watch dates, newest first (yyyy-mm-dd). */
  watched: string[]
  /** Key for /api/posters. */
  posterKey: string
  /** The TMDB entry the ratings job matched, for where-to-watch. */
  tmdb: TmdbRef | null
  /** On Home's December holiday shelf: TMDB's Christmas keywords, or data/holiday-films.json. */
  holiday: boolean
}

export interface TmdbRef { id: number; type: 'movie' | 'tv' }

export interface ShowViewing {
  no: number
  started: string | null
  finished: string | null
  year: number | null
  inProgress: boolean
  seasons: number[]
  seasonsLogged: string
  episodes: number
  minutes: number
  timesWatched: number
}

export interface Show {
  kind: 'series'
  slug: string
  name: string
  firstAired: string | null
  lastAired: string | null
  ended: boolean
  language: string
  genre: string
  creators: string
  network: string
  rating: number
  times: number
  overview: string
  posterPath: string | null
  tmdb: TmdbRef | null
  seasonCount: number
  episodeRuntime: number | null
  /** Oldest first. */
  viewings: ShowViewing[]
}

/** One card or row in the Films and Series libraries: the same shape for both. */
export interface LibItem {
  kind: 'film' | 'series'
  slug: string
  title: string
  year: number
  language: string
  genres: string[]
  people: string
  rating: number
  times: number
  /** Latest watch, yyyy-mm ('' if undated). Never the day: this goes to the browser. */
  last: string
  /** Years with a viewing, for the "Watched in" filter. */
  years: number[]
  /** Film runtime or series seasons, in words. */
  length: string
  /** Series: the poster path. Films: undefined (looked up by posterKey). */
  poster?: string | null
  posterKey?: string
}

let films: Film[] | null = null
let shows: Show[] | null = null

/** data/holiday-films.json: films added to or taken off the holiday shelf by hand ("Name|Release year"). */
function readHolidayList() {
  try {
    const raw = JSON.parse(fs.readFileSync(path.join(process.cwd(), 'data', 'holiday-films.json'), 'utf8'))
    return { add: new Set<string>(raw.add ?? []), remove: new Set<string>(raw.remove ?? []) }
  } catch { return { add: new Set<string>(), remove: new Set<string>() } }
}

/** Films for Home's "For the holidays" shelf, best rated first. */
export function getHolidayFilms(): Film[] {
  return getFilms().filter(f => f.holiday).sort((a, b) => b.rating - a.rating)
}

export function getFilms(): Film[] {
  if (films) return films
  const holidayList = readHolidayList()
  const entries = getMovies()
  const dates = new Map<string, string[]>()
  for (const e of entries) {
    const key = `${e.name}|${e.releaseYear}`
    const d = isoFromLog(e.date)
    if (d) dates.set(key, [...(dates.get(key) ?? []), d])
  }
  const list = getUniqueMovies().map(m => {
    const key = `${m.name}|${m.releaseYear}`
    const watched = [...new Set(dates.get(key) ?? [])].sort().reverse()
    return {
      kind: 'film' as const,
      slug: filmSlug(m.name, m.releaseYear),
      name: m.name, releaseYear: m.releaseYear, language: m.language, genre: withRomCom(m.genre),
      director: m.director === 'N/A' ? '' : m.director, runtime: m.runtime, runtimeMins: m.runtimeMins,
      rating: m.tmdbRating, times: Math.max(m.timesWatched, watched.length, 1),
      overview: m.overview, watched, posterKey: key,
      tmdb: m.tmdbId ? { id: m.tmdbId, type: m.tmdbType ?? 'movie' } : null,
      holiday: holidayList.remove.has(key) ? false : !!m.holiday || holidayList.add.has(key),
    }
  })
  // The same film logged under two spellings ("American Beauty" and "American Beauty ") is one title.
  const bySlug = new Map<string, Film>()
  for (const f of list) {
    const prev = bySlug.get(f.slug)
    if (!prev) { bySlug.set(f.slug, f); continue }
    prev.watched = [...new Set([...prev.watched, ...f.watched])].sort().reverse()
    prev.times = Math.max(prev.times, f.times, prev.watched.length)
    prev.tmdb ??= f.tmdb
    prev.holiday ||= f.holiday
  }
  films = [...bySlug.values()]
  return films
}

export function getShows(): Show[] {
  if (shows) return shows
  const byName = new Map<string, Show>()
  for (const v of getSeries().viewings) {
    const s = v.show
    let show = byName.get(v.name)
    if (!show) {
      show = {
        kind: 'series', slug: seriesSlug(v.name), name: v.name,
        firstAired: s.firstAired ?? null, lastAired: s.lastAired ?? null, ended: !!s.ended,
        language: s.language ?? '', genre: withRomCom(imdbGenres(s.omdb?.genre || s.genre || ''), s.imdbGenre), creators: s.omdb?.creators || s.creators || '', network: s.network ?? '',
        rating: v.rating, times: 0, overview: s.omdb?.overview || s.overview || '', posterPath: s.posterPath ?? null, tmdb: s.tmdbId ? { id: s.tmdbId, type: 'tv' } : null,
        seasonCount: s.seasons?.length ?? 0, episodeRuntime: s.omdb?.episodeRuntime ?? s.episodeRuntime ?? null, viewings: [],
      }
      byName.set(v.name, show)
    }
    show.times = Math.max(show.times, v.timesWatched)
    show.viewings.push({
      no: v.no, started: v.started, finished: v.finished, year: v.year, inProgress: v.inProgress,
      seasons: v.seasons, seasonsLogged: v.seasonsLogged, episodes: v.episodes, minutes: v.minutes, timesWatched: v.timesWatched,
    })
  }
  shows = [...byName.values()]
  shows.forEach(s => s.viewings.sort((a, b) => viewingKey(a).localeCompare(viewingKey(b)) || a.no - b.no))
  return shows
}

export const getFilm = (slug: string) => getFilms().find(f => f.slug === slug)
export const getShow = (slug: string) => getShows().find(s => s.slug === slug)
export { postersEnabled, ratingsUpdatedAt }

export const showLast = (s: Show) => {
  const dated = s.viewings.map(v => v.finished ?? v.started).filter(Boolean) as string[]
  return dated.sort().reverse()[0] ?? ''
}

export function filmItem(f: Film): LibItem {
  return {
    kind: 'film', slug: f.slug, title: f.name, year: f.releaseYear, language: f.language,
    genres: listOf(f.genre), people: f.director, rating: f.rating, times: f.times,
    last: toMonth(f.watched[0]), years: [...new Set(f.watched.map(d => +d.slice(0, 4)))],
    length: f.runtimeMins ? `${f.runtimeMins} min` : '', posterKey: f.posterKey,
  }
}

export function showItem(s: Show): LibItem {
  return {
    kind: 'series', slug: s.slug, title: s.name, year: parseInt(s.firstAired ?? '') || 0, language: s.language,
    genres: listOf(s.genre), people: s.creators, rating: s.rating, times: s.times,
    last: toMonth(showLast(s)), years: [...new Set(s.viewings.map(v => v.year).filter((y): y is number => !!y))],
    length: s.seasonCount ? `${s.seasonCount} ${s.seasonCount === 1 ? 'season' : 'seasons'}` : '', poster: s.posterPath,
  }
}

/** What was watched lately, films and series together, newest first: one entry per title. `date` is yyyy-mm. */
export interface RecentEntry { item: LibItem; date: string; note: string }

export function getRecent(count: number): RecentEntry[] {
  const events: RecentEntry[] = []
  for (const f of getFilms()) for (const d of f.watched.slice(0, 1)) events.push({ item: filmItem(f), date: d, note: 'Film' })
  for (const s of getShows()) {
    const v = [...s.viewings].reverse().find(x => x.finished || x.started)
    if (!v) continue
    const seasons = v.seasons.length === 1 ? `season ${v.seasons[0]}` : v.seasons.length > 1 ? `${v.seasons.length} seasons` : ''
    events.push({
      item: showItem(s), date: (v.finished ?? v.started)!,
      note: v.inProgress ? `Series, watching now${seasons ? ` (${seasons})` : ''}` : `Series${seasons ? `, ${seasons}` : ''}`,
    })
  }
  return events.sort((a, b) => b.date.localeCompare(a.date)).slice(0, count).map(e => ({ ...e, date: toMonth(e.date) }))
}

/** Slim records for the stats page: one per film viewing, one per series viewing. Dates are yyyy-mm. */
export interface FilmView { slug: string; name: string; date: string; mins: number; times: number; language: string; genres: string[]; directors: string[]; rating: number }
export interface SeriesView { slug: string; name: string; date: string | null; year: number | null; inProgress: boolean; seasons: number; episodes: number; mins: number; language: string; genres: string[]; network: string; rating: number }

export function getStatsData() {
  const filmViews: FilmView[] = []
  for (const f of getFilms()) for (const d of f.watched) filmViews.push({
    slug: f.slug, name: f.name, date: toMonth(d), mins: f.runtimeMins, times: f.times, language: f.language,
    genres: listOf(f.genre), directors: listOf(f.director), rating: f.rating,
  })
  const seriesViews: SeriesView[] = []
  for (const s of getShows()) for (const v of s.viewings) seriesViews.push({
    slug: s.slug, name: s.name, date: toMonth(v.finished ?? v.started) || null, year: v.year, inProgress: v.inProgress,
    seasons: v.seasons.length, episodes: v.episodes, mins: v.minutes, language: s.language,
    genres: listOf(s.genre), network: s.network, rating: s.rating,
  })
  return { filmViews, seriesViews, filmCount: getFilms().length, seriesCount: getShows().length }
}

/** A row of titles on the home page, for someone looking for something to watch. */
export interface Shelf { id: string; title: string; note: string; items: LibItem[]; all?: string }

export function getShelves(): Shelf[] {
  const films = getFilms(), shows = getShows()
  const byRating = <T extends { rating: number }>(a: T, b: T) => b.rating - a.rating
  const fi = (list: Film[]) => list.map(filmItem)
  const shelves: Shelf[] = [
    {
      id: 'again', title: 'Watched again and again', note: 'The films I keep going back to.',
      items: fi([...films].filter(f => f.times >= 3).sort((a, b) => b.times - a.times || byRating(a, b)).slice(0, 12)),
      all: '/films?sort=times',
    },
    {
      id: 'best', title: 'Highest rated films', note: 'The best-rated films on the list, by IMDb.',
      items: fi([...films].filter(f => f.rating >= 8).sort(byRating).slice(0, 12)),
      all: '/films?sort=rating&rating=8',
    },
    {
      id: 'series', title: 'Series worth starting', note: 'The best-rated series on the list.',
      items: [...shows].filter(s => s.rating > 0).sort(byRating).slice(0, 12).map(showItem),
      all: '/series?sort=rating',
    },
    {
      id: 'short', title: 'Short and great', note: 'Under 100 minutes, rated 7.5 or higher.',
      items: fi([...films].filter(f => f.runtimeMins > 0 && f.runtimeMins < 100 && f.rating >= 7.5).sort(byRating).slice(0, 12)),
    },
    {
      id: 'limited', title: 'One season and done', note: 'Series with a single season. A weekend each.',
      items: [...shows].filter(s => s.seasonCount === 1 && s.rating > 0).sort(byRating).slice(0, 12).map(showItem),
    },
  ]
  // The best of the main languages other than English.
  const langs = new Map<string, number>()
  films.forEach(f => f.language && f.language !== 'English' && langs.set(f.language, (langs.get(f.language) ?? 0) + 1))
  for (const [lang] of [...langs.entries()].sort((a, b) => b[1] - a[1]).slice(0, 4)) {
    shelves.push({
      id: `lang-${lang.toLowerCase()}`, title: `Best in ${lang}`, note: `The highest-rated ${lang} films on the list.`,
      items: fi(films.filter(f => f.language === lang && f.rating > 0).sort(byRating).slice(0, 12)),
      all: `/films?sort=rating&lang=${encodeURIComponent(lang)}`,
    })
  }
  return shelves.filter(s => s.items.length >= 4)
}

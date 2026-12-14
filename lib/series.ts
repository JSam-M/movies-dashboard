// Series: public/series.csv is the log (what was watched, when);
// public/series.json holds each show's details, filled in by scripts/update-series.mjs.

import fs from 'fs'
import path from 'path'
import Papa from 'papaparse'

export interface SeriesSeason { n: number; episodes: number; aired: string | null; minutes?: number }

export interface SeriesShow {
  tmdbId?: number
  imdbId?: string | null
  title?: string
  firstAired?: string | null
  lastAired?: string | null
  ended?: boolean
  seasons?: SeriesSeason[]
  episodeRuntime?: number | null
  genre?: string
  /** IMDb's details through OMDb: the site prefers these to TMDB's. */
  omdb?: { overview?: string; genre?: string; creators?: string; episodeRuntime?: number }
  /** Older runs saved only IMDb's genres. */
  imdbGenre?: string
  creators?: string
  network?: string
  language?: string
  overview?: string
  posterPath?: string | null
  imdb?: number | null
  tmdb?: number | null
  /** Set instead of `seasons` in what the browser gets. */
  seasonCount?: number
}

export interface SeriesViewing {
  no: number
  name: string
  /** As logged: "4", "1-5", or "" for the whole show as it stood. */
  seasonsLogged: string
  /** Seasons this viewing covered: as logged, else worked out from air dates. Empty when unknown. */
  seasons: number[]
  started: string | null    // yyyy-mm-dd
  finished: string | null
  /** Year watched, for viewings without dates. Null for the earliest, undated ones. */
  year: number | null
  /** Started but no finish date logged. */
  inProgress: boolean
  timesWatched: number
  episodes: number
  minutes: number
  /** The displayed rating: IMDb, else TMDB's score as the stand-in (labelled IMDb, like the films). */
  rating: number
  show: SeriesShow
}

// Rows with no dates were logged before the first dated one.
const UNDATED_CUTOFF = '2020-06-17'

const isoDate = (s?: string) => {
  const m = (s || '').trim().match(/^(\d{1,2})\/(\d{1,2})\/(\d{2})$/)
  return m ? `20${m[3]}-${m[2].padStart(2, '0')}-${m[1].padStart(2, '0')}` : null
}

/** "4" → [4], "1-5" → [1..5], "1, 3" → [1, 3]. */
function parseSeasons(s: string): number[] {
  const out: number[] = []
  for (const part of s.split(',')) {
    const m = part.trim().match(/^(\d+)\s*[-–]\s*(\d+)$/)
    if (m) for (let n = +m[1]; n <= +m[2]; n++) out.push(n)
    else if (/^\d+$/.test(part.trim())) out.push(+part.trim())
  }
  return out
}

function read(file: string) {
  const p = path.join(process.cwd(), 'public', file)
  return fs.existsSync(p) ? fs.readFileSync(p, 'utf8') : null
}

export function getSeries(): { viewings: SeriesViewing[]; updatedAt: string | null } {
  const csv = read('series.csv')
  if (!csv) return { viewings: [], updatedAt: null }
  let shows: Record<string, SeriesShow> = {}
  let updatedAt: string | null = null
  try {
    const j = JSON.parse(read('series.json') ?? '{}')
    shows = j.shows ?? {}
    updatedAt = j.updatedAt ?? null
  } catch { /* details not fetched yet: the log still shows */ }

  const rows = Papa.parse<Record<string, string>>(csv, { header: true, skipEmptyLines: true }).data
  const counted = new Map<string, Set<number>>()   // seasons already covered by earlier viewings, per show
  const viewings: SeriesViewing[] = []

  rows.forEach((r, i) => {
    const name = (r['Name'] || '').trim()
    if (!name) return
    const show = shows[name] ?? {}
    const started = isoDate(r['Started'])
    const finished = isoDate(r['Finished'])
    const dated = finished ?? started
    const year = parseInt(r['Year']) || (dated ? parseInt(dated.slice(0, 4)) : 0) || null
    const timesWatched = parseInt(r["N'th time of watching"]) || 1
    const inProgress = !!started && !finished
    const seasonsLogged = (r['Seasons'] || '').trim()
    const all = show.seasons ?? []
    const seen = counted.get(name) ?? new Set<number>()

    let seasons = parseSeasons(seasonsLogged)
    if (!seasons.length && !inProgress && all.length) {
      // The whole show as it stood then; a later viewing of the same show covers only seasons it hadn't before.
      const cutoff = finished ?? (r['Year'] ? `${r['Year']}-12-31` : UNDATED_CUTOFF)
      seasons = all.filter(s => s.aired && s.aired <= cutoff).map(s => s.n)
      if (timesWatched < 2) seasons = seasons.filter(n => !seen.has(n))
    }
    if (!inProgress) { seasons.forEach(n => seen.add(n)); counted.set(name, seen) }

    const episodes = seasons.reduce((sum, n) => sum + (all.find(s => s.n === n)?.episodes ?? 0), 0)
    const minutes = seasons.reduce((sum, n) => {
      const s = all.find(x => x.n === n)
      return sum + (s?.minutes ?? (s?.episodes ?? 0) * (show.episodeRuntime ?? 0))
    }, 0)
    viewings.push({
      no: parseInt(r['No.']) || i + 1, name, seasonsLogged, seasons, started, finished,
      year, inProgress, timesWatched, episodes,
      minutes,
      rating: show.imdb && show.imdb > 0 ? show.imdb : show.tmdb && show.tmdb > 0 ? show.tmdb : 0,
      show,
    })
  })
  return { viewings, updatedAt }
}

/** For the browser: the log without each show's per-season breakdown (already summed into each viewing). */
export function getSeriesForClient(): SeriesViewing[] {
  return getSeries().viewings.map(v => {
    const { seasons: _omit, ...show } = v.show   // eslint-disable-line @typescript-eslint/no-unused-vars
    return { ...v, show: { ...show, seasonCount: v.show.seasons?.length ?? 0 } }
  })
}

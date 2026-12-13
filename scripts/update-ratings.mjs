#!/usr/bin/env node
// Refreshes every film's IMDb rating into public/ratings.json.
//
//   1. TMDB finds each film's IMDb id. This happens once per film: ids are
//      stored, so later runs make no TMDB calls except for newly added films.
//   2. OMDb returns the current IMDb rating for that id. One call per film,
//      so ~900 a run, inside OMDb's free 1,000 a day.
//
// movies.csv belongs to the external updater and is never touched here;
// lib/movies.ts lays these ratings over the CSV's TMDb_Rating column.
//
// Usage: TMDB_API_KEY=... OMDB_API_KEY=... node scripts/update-ratings.mjs
// The TMDB key may be a v3 API key or a v4 read access token (starts "eyJ").

import fs from 'node:fs'
import path from 'node:path'
import Papa from 'papaparse'

// The *_BASE overrides exist only for testing against a local fake.
const TMDB = process.env.TMDB_API_BASE || 'https://api.themoviedb.org/3'
const OMDB = process.env.OMDB_API_BASE || 'https://www.omdbapi.com/'
const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..')
const CSV = path.join(ROOT, 'public', 'movies.csv')
const OUT = path.join(ROOT, 'public', 'ratings.json')
const CONCURRENCY = 6

// Trim: a space pasted into a GitHub secret is easy to miss and breaks the key.
const tmdbKey = process.env.TMDB_API_KEY?.trim()
const omdbKey = process.env.OMDB_API_KEY?.trim()
if (!tmdbKey || !omdbKey) { console.error('Set both TMDB_API_KEY and OMDB_API_KEY.'); process.exit(1) }
const isToken = tmdbKey.startsWith('eyJ')

const sleep = ms => new Promise(r => setTimeout(r, ms))
const fatal = msg => Object.assign(new Error(msg), { fatal: true })

async function tmdb(pathname, params = {}) {
  const q = new URLSearchParams(params)
  if (!isToken) q.set('api_key', tmdbKey)
  for (let attempt = 0; ; attempt++) {
    const res = await fetch(`${TMDB}${pathname}?${q}`, {
      headers: isToken ? { Authorization: `Bearer ${tmdbKey}`, accept: 'application/json' } : { accept: 'application/json' },
    })
    if (res.status === 429 && attempt < 5) { await sleep(1000 * (attempt + 1)); continue }
    if (res.status === 401) throw fatal('TMDB rejected the API key (401).')
    if (!res.ok) throw new Error(`TMDB ${res.status} for ${pathname}`)
    return res.json()
  }
}

let omdbStopped = ''   // set once OMDb says the daily limit is used up
async function omdb(params) {
  if (omdbStopped) throw new Error(omdbStopped)
  const q = new URLSearchParams({ ...params, apikey: omdbKey })
  const res = await fetch(`${OMDB}?${q}`, { headers: { accept: 'application/json' } })
  const body = await res.json().catch(() => ({}))
  if (/invalid api key/i.test(body.Error || ''))
    throw fatal(`OMDb rejected the API key ("${body.Error}"). New keys only work after clicking the activation link OMDb emails you.`)
  if (/limit reached/i.test(body.Error || '')) { omdbStopped = 'OMDb daily request limit reached'; throw new Error(omdbStopped) }
  if (!res.ok) throw new Error(`OMDb ${res.status}`)
  return body
}

/** TMDB id for the film: a same-year match whose score is closest to the CSV's (which came from TMDB). */
async function findTmdbId(name, year, csvRating) {
  const pick = results => {
    if (!results?.length) return null
    const near = results.filter(r => Number((r.release_date || '').slice(0, 4)) === year)
    const pool = near.length ? near : results
    if (!csvRating) return pool[0].id
    return [...pool].sort((a, b) => Math.abs(a.vote_average - csvRating) - Math.abs(b.vote_average - csvRating))[0].id
  }
  if (year) {
    const id = pick((await tmdb('/search/movie', { query: name, primary_release_year: String(year), include_adult: 'false' })).results)
    if (id) return id
  }
  // Regional releases are often dated a year apart on TMDB; retry without the year, top few only.
  return pick((await tmdb('/search/movie', { query: name, include_adult: 'false' })).results?.slice(0, 5))
}

/** IMDb id via TMDB, or null when TMDB has the film but no IMDb link. */
async function findImdbId(f) {
  const tmdbId = await findTmdbId(f.name, f.year, f.csvRating)
  if (!tmdbId) return { tmdbId: null, imdbId: null }
  const d = await tmdb(`/movie/${tmdbId}`)
  return { tmdbId, imdbId: d.imdb_id || null }
}

const parseNum = s => { const n = parseFloat(String(s ?? '').replace(/,/g, '')); return Number.isFinite(n) ? n : null }

// ---- Films on the list, keyed exactly as lib/movies.ts keys them ----
const rows = Papa.parse(fs.readFileSync(CSV, 'utf8'), { header: true, skipEmptyLines: true }).data
const films = new Map()
for (const r of rows) {
  const name = r['Name'] || ''
  const year = parseInt(r['Release_Year']) || 0
  if (!name.trim()) continue
  const k = `${name}|${year}`
  if (!films.has(k)) films.set(k, { name: name.trim(), year, csvRating: parseFloat(r['TMDb_Rating']) || 0 })
}

const previous = fs.existsSync(OUT) ? JSON.parse(fs.readFileSync(OUT, 'utf8')).films ?? {} : {}
const next = {}
const tally = { rated: 0, changed: 0, noImdbRating: 0, notFound: 0, failed: 0, kept: 0 }

const queue = [...films.entries()]
async function worker() {
  while (queue.length) {
    const [k, f] = queue.shift()
    const before = previous[k] ?? {}
    try {
      let { tmdbId, imdbId } = before
      if (!imdbId) ({ tmdbId, imdbId } = await findImdbId(f))

      // No IMDb link on TMDB: fall back to OMDb's own title search, exact year only.
      const o = imdbId
        ? await omdb({ i: imdbId })
        : (f.year ? await omdb({ t: f.name, y: String(f.year), type: 'movie' }) : { Response: 'False' })
      if (o.Response !== 'True') { tally.notFound++; if (tmdbId || imdbId) next[k] = { tmdbId: tmdbId ?? null, imdbId: imdbId ?? null }; continue }

      imdbId = imdbId || o.imdbID
      const rating = parseNum(o.imdbRating)
      const entry = { tmdbId: tmdbId ?? null, imdbId, imdb: rating, votes: parseNum(o.imdbVotes) }
      next[k] = entry
      if (rating == null) tally.noImdbRating++; else tally.rated++
      if (before.imdb !== entry.imdb) tally.changed++
    } catch (e) {
      if (e.fatal) { console.error(e.message); process.exit(1) }
      if (previous[k]) { next[k] = previous[k]; tally.kept++ }   // keep the last good rating
      else tally.failed++
      if (!/limit reached/.test(e.message)) console.warn(`  ${k}: ${e.message}`)
    }
  }
}
await Promise.all(Array.from({ length: CONCURRENCY }, worker))

console.log(
  `${films.size} films: ${tally.rated} rated on IMDb (${tally.changed} new or changed), ` +
  `${tally.noImdbRating} on IMDb without a rating yet, ${tally.notFound} not found, ` +
  `${tally.kept} kept from last run after an error, ${tally.failed} failed.`,
)
if (omdbStopped) console.warn(`${omdbStopped}; films not reached keep their last rating and refresh next run.`)
if (tally.failed + tally.kept > films.size * 0.5 && !omdbStopped) {
  console.error('More than half the lookups failed, so the file was not written.')
  process.exit(1)
}

const sorted = Object.fromEntries(Object.keys(next).sort().map(k => [k, next[k]]))
if (JSON.stringify(sorted) !== JSON.stringify(previous)) {
  fs.writeFileSync(OUT, JSON.stringify({ updatedAt: new Date().toISOString().slice(0, 10), films: sorted }, null, 1) + '\n')
  console.log(`Wrote ${path.relative(ROOT, OUT)}.`)
} else {
  console.log('No rating changed; file left as it was.')
}

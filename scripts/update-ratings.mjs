#!/usr/bin/env node
// Refreshes every film's TMDB score into public/tmdb-ratings.json.
// movies.csv belongs to the external updater, so it is never touched here;
// lib/movies.ts lays these scores over the CSV's TMDb_Rating column.
//
// Usage: TMDB_API_KEY=... node scripts/update-ratings.mjs
// The key may be a v3 API key or a v4 read access token (starts "eyJ").

import fs from 'node:fs'
import path from 'node:path'
import Papa from 'papaparse'

const API = process.env.TMDB_API_BASE || 'https://api.themoviedb.org/3'   // override only for testing
const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..')
const CSV = path.join(ROOT, 'public', 'movies.csv')
const OUT = path.join(ROOT, 'public', 'tmdb-ratings.json')
const CONCURRENCY = 8

const key = process.env.TMDB_API_KEY
if (!key) { console.error('TMDB_API_KEY is not set.'); process.exit(1) }
const isToken = key.startsWith('eyJ')

async function tmdb(pathname, params = {}) {
  const q = new URLSearchParams(params)
  if (!isToken) q.set('api_key', key)
  for (let attempt = 0; ; attempt++) {
    const res = await fetch(`${API}${pathname}?${q}`, {
      headers: isToken ? { Authorization: `Bearer ${key}`, accept: 'application/json' } : { accept: 'application/json' },
    })
    if (res.status === 429 && attempt < 5) { await new Promise(r => setTimeout(r, 1000 * (attempt + 1))); continue }
    if (res.status === 401) throw Object.assign(new Error('TMDB rejected the API key (401).'), { fatal: true })
    if (!res.ok) throw new Error(`TMDB ${res.status} for ${pathname}`)
    return res.json()
  }
}

/** Find the film's TMDB id. Prefer a same-year match whose score is closest to the one already in the CSV. */
async function findId(name, year, csvRating) {
  const pick = results => {
    if (!results?.length) return null
    const near = results.filter(r => Number((r.release_date || '').slice(0, 4)) === year)
    const pool = near.length ? near : results
    if (!csvRating) return pool[0].id
    return [...pool].sort((a, b) => Math.abs(a.vote_average - csvRating) - Math.abs(b.vote_average - csvRating))[0].id
  }
  if (year) {
    const exact = await tmdb('/search/movie', { query: name, primary_release_year: String(year), include_adult: 'false' })
    const id = pick(exact.results)
    if (id) return id
  }
  // Regional releases are often dated a year apart on TMDB; retry without the year, keeping only the top few.
  const loose = await tmdb('/search/movie', { query: name, include_adult: 'false' })
  return pick(loose.results?.slice(0, 5))
}

const rows = Papa.parse(fs.readFileSync(CSV, 'utf8'), { header: true, skipEmptyLines: true }).data
const films = new Map()
for (const r of rows) {
  const name = r['Name'] || ''
  const year = parseInt(r['Release_Year']) || 0
  if (!name.trim()) continue
  const k = `${name}|${year}`   // must match the key lib/movies.ts builds
  if (!films.has(k)) films.set(k, { name: name.trim(), year, csvRating: parseFloat(r['TMDb_Rating']) || 0 })
}

const previous = fs.existsSync(OUT) ? JSON.parse(fs.readFileSync(OUT, 'utf8')).films ?? {} : {}
const next = {}
let updated = 0, unchanged = 0, failed = 0, notFound = 0

const queue = [...films.entries()]
async function worker() {
  while (queue.length) {
    const [k, f] = queue.shift()
    const before = previous[k]
    try {
      const id = before?.id ?? await findId(f.name, f.year, f.csvRating)
      if (!id) { notFound++; continue }
      const d = await tmdb(`/movie/${id}`)
      const rating = Math.round((d.vote_average ?? 0) * 1000) / 1000
      next[k] = { id, rating, votes: d.vote_count ?? 0 }
      if (before && before.rating === rating) unchanged++; else updated++
    } catch (e) {
      if (e.fatal) { console.error(e.message); process.exit(1) }
      failed++
      if (before) next[k] = before       // keep the last good score rather than dropping it
      console.warn(`  ${k}: ${e.message}`)
    }
  }
}
await Promise.all(Array.from({ length: CONCURRENCY }, worker))

console.log(`${films.size} films: ${updated} new or changed, ${unchanged} unchanged, ${notFound} not on TMDB, ${failed} failed.`)
if (failed > films.size * 0.2) {
  console.error('More than a fifth of lookups failed, so the file was not written.')
  process.exit(1)
}

const sorted = Object.fromEntries(Object.keys(next).sort().map(k => [k, next[k]]))
const changed = JSON.stringify(sorted) !== JSON.stringify(previous)
if (changed) {
  fs.writeFileSync(OUT, JSON.stringify({ updatedAt: new Date().toISOString().slice(0, 10), films: sorted }, null, 1) + '\n')
  console.log(`Wrote ${path.relative(ROOT, OUT)}.`)
} else {
  console.log('No score changed; file left as it was.')
}

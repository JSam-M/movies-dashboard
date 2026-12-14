#!/usr/bin/env node
// Fills in each series on public/series.csv: details and poster from TMDB,
// the IMDb rating from OMDb. Writes public/series.json (keyed by the CSV's
// Name) and data/series-report.md, a list of matches worth a second look.
//
// series.csv holds only what was watched and when. A show is matched once
// and stored; later runs only look up shows that are new, or whose IMDb_ID
// column changed. With REFRESH=1 (the weekly run) every show is refreshed:
// new seasons, current ratings.
//
// Matching: TMDB's series search by name, keeping shows that had started
// airing by the time they were watched, then the most-voted exact title.
// When that picks the wrong show, put the right IMDb id (tt…) in the row's
// IMDb_ID column; it always wins.
//
// Usage: TMDB_API_KEY=... OMDB_API_KEY=... [REFRESH=1] node scripts/update-series.mjs

import fs from 'node:fs'
import path from 'node:path'
import Papa from 'papaparse'
import { tmdbClient, languageName } from './tmdb-client.mjs'

const OMDB = process.env.OMDB_API_BASE || 'https://www.omdbapi.com/'   // override only for testing
const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..')
const CSV = path.join(ROOT, 'public', 'series.csv')
const OUT = path.join(ROOT, 'public', 'series.json')
const REPORT = path.join(ROOT, 'data', 'series-report.md')
const REFRESH = process.env.REFRESH === '1' || process.env.REFRESH === 'true'
// Rows with no dates were logged before the first dated one (17 June 2020).
const UNDATED_CUTOFF = '2020-06-17'

const tmdbKey = process.env.TMDB_API_KEY?.trim()
const omdbKey = process.env.OMDB_API_KEY?.trim()
if (!tmdbKey || !omdbKey) { console.error('Set both TMDB_API_KEY and OMDB_API_KEY.'); process.exit(1) }
const tmdb = tmdbClient(tmdbKey)

let omdbStopped = ''
async function omdb(params) {
  if (omdbStopped) return { Response: 'Pending' }
  const q = new URLSearchParams({ ...params, apikey: omdbKey })
  const res = await fetch(`${OMDB}?${q}`, { headers: { accept: 'application/json' } })
  const body = await res.json().catch(() => ({}))
  if (/invalid api key/i.test(body.Error || '')) {
    console.error(`OMDb rejected the API key ("${body.Error}").`); process.exit(1)
  }
  if (/limit reached/i.test(body.Error || '')) { omdbStopped = 'OMDb daily request limit reached'; return { Response: 'Pending' } }
  if (!res.ok) throw new Error(`OMDb ${res.status}`)
  return body
}

const isoDate = s => {   // dd/mm/yy → yyyy-mm-dd
  const m = (s || '').trim().match(/^(\d{1,2})\/(\d{1,2})\/(\d{2})$/)
  return m ? `20${m[3]}-${m[2].padStart(2, '0')}-${m[1].padStart(2, '0')}` : ''
}
const norm = s => (s || '').toLowerCase().replace(/\(.*?\)/g, '').replace(/&/g, 'and').replace(/[^a-z0-9]/g, '')
const num = s => { const n = parseFloat(String(s ?? '').replace(/,/g, '')); return Number.isFinite(n) ? n : null }

// ---- Shows on the list ----
const rows = Papa.parse(fs.readFileSync(CSV, 'utf8'), { header: true, skipEmptyLines: true }).data
const shows = new Map()   // Name → { name, pin, cutoff }
const bad = []
for (const r of rows) {
  const name = (r['Name'] || '').trim()
  if (!name) continue
  for (const col of ['Started', 'Finished']) if (r[col]?.trim() && !isoDate(r[col])) bad.push(`${name}: ${col} "${r[col]}" is not dd/mm/yy`)
  const pin = (r['IMDb_ID'] || '').trim()
  if (pin && !/^tt\d+$/.test(pin)) bad.push(`${name}: IMDb_ID "${pin}" is not an IMDb id (tt followed by digits)`)
  // The earliest the show was watched: candidates must have started airing by then.
  const when = isoDate(r['Started']) || isoDate(r['Finished']) || (r['Year'] ? `${r['Year']}-12-31` : UNDATED_CUTOFF)
  const s = shows.get(name) ?? { name, pin: '', cutoff: when }
  if (pin) s.pin = pin
  if (when < s.cutoff) s.cutoff = when
  shows.set(name, s)
}
if (bad.length) { console.error('Fix these rows in series.csv:\n  ' + bad.join('\n  ')); process.exit(1) }

/** The TMDB series for a show: pinned IMDb id, else a search. */
async function match(s) {
  if (s.pin) {
    const hit = await tmdb.findImdb(s.pin)
    return { id: hit?.type === 'tv' ? hit.id : null, how: 'pinned' }
  }
  const query = s.name.replace(/\s*\((US|UK)\)\s*$/i, '')
  const results = (await tmdb.get('/search/tv', { query, include_adult: 'false' })).results ?? []
  const aired = results.filter(r => r.first_air_date && r.first_air_date <= s.cutoff)
  const exact = aired.filter(r => norm(r.name) === norm(query) || norm(r.original_name) === norm(query))
  const pool = exact.length ? exact : aired.slice(0, 3)
  const best = [...pool].sort((a, b) => (b.vote_count ?? 0) - (a.vote_count ?? 0))[0] ?? results[0]
  return { id: best?.id ?? null, how: exact.length ? 'title match' : best ? 'closest search result' : 'not found' }
}

async function details(id) {
  const d = await tmdb.get(`/tv/${id}`, { append_to_response: 'external_ids' })
  // Each season's real running time, from its episodes (a finale can run twice as long as the rest).
  const seasons = []
  const lengths = []
  for (const x of (d.seasons ?? []).filter(x => x.season_number > 0 && x.episode_count > 0)) {
    let mins = []
    try { mins = ((await tmdb.get(`/tv/${id}/season/${x.season_number}`)).episodes ?? []).map(e => e.runtime).filter(m => m > 0) } catch {}
    lengths.push(...mins)
    seasons.push({ n: x.season_number, episodes: x.episode_count, aired: x.air_date || null, mins })
  }
  const sorted = [...lengths].sort((a, b) => a - b)
  const typical = sorted.length ? sorted[Math.floor(sorted.length / 2)] : (d.episode_run_time?.[0] || null)
  // Episodes TMDB has no runtime for count at the show's typical length.
  for (const x of seasons) { x.minutes = x.mins.reduce((a, b) => a + b, 0) + Math.max(0, x.episodes - x.mins.length) * (typical ?? 0); delete x.mins }
  return {
    tmdbId: d.id,
    imdbId: d.external_ids?.imdb_id || null,
    title: d.name,
    firstAired: d.first_air_date || null,
    lastAired: d.last_air_date || null,
    ended: ['Ended', 'Canceled'].includes(d.status),
    seasons,
    episodeRuntime: typical,
    genre: (d.genres ?? []).map(g => g.name).join(', '),
    creators: (d.created_by ?? []).map(c => c.name).join(', '),
    network: d.networks?.[0]?.name ?? '',
    language: languageName(d.original_language),
    overview: d.overview || '',
    posterPath: d.poster_path || null,
    tmdb: d.vote_average || null,
  }
}

const previous = fs.existsSync(OUT) ? JSON.parse(fs.readFileSync(OUT, 'utf8')).shows ?? {} : {}
const next = {}
const notFound = []
const tally = { looked: 0, kept: 0, failed: 0, pending: 0 }

for (const s of shows.values()) {
  const before = previous[s.name]
  const pinChanged = s.pin && before?.imdbId !== s.pin
  if (before && !REFRESH && !pinChanged && !before.imdbPending) { next[s.name] = before; tally.kept++; continue }
  try {
    tally.looked++
    // Keep a stored match unless the pin changed: a refresh updates it, it doesn't re-search.
    const { id, how } = before?.tmdbId && !pinChanged ? { id: before.tmdbId, how: before.matchedBy } : await match(s)
    let entry = { matchedBy: how }
    if (id) entry = { ...entry, ...(await details(id)) }
    if (s.pin) entry.imdbId = s.pin
    if (!id && !s.pin) { notFound.push(s.name); tally.failed++; continue }
    // Kept with the entry, so the report still lists it on runs that don't look the show up again.
    if (entry.firstAired && entry.firstAired > s.cutoff) entry.check = 'first aired after it was watched'
    else if (how !== 'pinned' && entry.title && norm(entry.title) !== norm(s.name.replace(/\s*\((US|UK)\)\s*$/i, ''))) entry.check = 'title differs'

    const o = entry.imdbId ? await omdb({ i: entry.imdbId }) : { Response: 'False' }
    if (o.Response === 'Pending') {
      entry.imdb = before?.imdb ?? null; entry.votes = before?.votes ?? null
      // OMDb is out of requests: keep everything the last run got from it.
      if (before?.omdb) entry.omdb = before.omdb
      if (before?.imdbGenre) entry.imdbGenre = before.imdbGenre
      if (before?.imdbTitle) entry.imdbTitle = before.imdbTitle
      if (entry.imdb == null) { entry.imdbPending = true; tally.pending++ }
    } else {
      entry.imdb = o.Response === 'True' ? num(o.imdbRating) : null
      entry.votes = o.Response === 'True' ? num(o.imdbVotes) : null
      if (o.Response === 'True') entry.imdbTitle = `${o.Title} (${o.Year})`
      // IMDb's own details (through OMDb, same call) are the site's main source; TMDB's are the backup.
      // TMDB still gives the seasons, episodes and network, which OMDb doesn't have.
      if (o.Response === 'True') {
        const text = v => (v && v !== 'N/A' ? v : undefined)
        const omdbDetails = { overview: text(o.Plot), genre: text(o.Genre), creators: text(o.Writer), episodeRuntime: parseInt(o.Runtime) || undefined }
        if (Object.values(omdbDetails).some(Boolean)) entry.omdb = omdbDetails
      }
      if (!entry.title && o.Response === 'True') {   // pinned, but TMDB doesn't know it: OMDb's details stand in
        const text = v => (v && v !== 'N/A' ? v : '')
        Object.assign(entry, { title: o.Title, overview: text(o.Plot), genre: text(o.Genre), creators: text(o.Writer), language: text(o.Language).split(',')[0], episodeRuntime: parseInt(o.Runtime) || null, seasons: [] })
      }
    }
    next[s.name] = entry
  } catch (e) {
    if (e.fatal) { console.error(e.message); process.exit(1) }
    console.warn(`  ${s.name}: ${e.message}`)
    if (before) { next[s.name] = before; tally.kept++ } else tally.failed++
  }
}

console.log(`${shows.size} series: ${tally.looked} looked up, ${tally.kept} kept as stored, ${tally.pending} awaiting an IMDb rating, ${tally.failed} not matched.`)
if (omdbStopped) console.warn(`${omdbStopped}; ratings fill in on the next run.`)
if (tally.failed > shows.size * 0.5) { console.error('More than half the shows failed, so nothing was written.'); process.exit(1) }

const sorted = Object.fromEntries(Object.keys(next).sort().map(k => [k, next[k]]))
if (JSON.stringify(sorted) !== JSON.stringify(previous)) {
  fs.writeFileSync(OUT, JSON.stringify({ updatedAt: new Date().toISOString().slice(0, 10), shows: sorted }, null, 1) + '\n')
  console.log(`Wrote ${path.relative(ROOT, OUT)}.`)
} else console.log('Nothing changed.')

// The report lists every show, so a wrong match is easy to spot.
const report = [
  ...notFound.map(n => `| ${n} | no match on TMDB |`),
  ...Object.entries(sorted).filter(([, e]) => e.check).map(([n, e]) => `| ${n} | matched ${e.title} (${e.firstAired?.slice(0, 4) ?? '?'}): ${e.check} |`),
]
const all = Object.entries(sorted).map(([n, e]) => `| ${n} | ${e.title ?? '?'} | ${e.firstAired?.slice(0, 4) ?? ''}${e.lastAired && e.lastAired.slice(0, 4) !== e.firstAired?.slice(0, 4) ? '–' + e.lastAired.slice(0, 4) : ''} | ${e.imdbId ?? ''} | ${e.matchedBy ?? ''} |`)
fs.writeFileSync(REPORT, [
  '# Series matches',
  '',
  'Written by scripts/update-series.mjs. Fix a wrong match by putting the show\'s IMDb id in the IMDb_ID column of public/series.csv.',
  '',
  '## Worth a look',
  '',
  report.length ? '| Series | What happened |\n|---|---|\n' + report.join('\n') : 'Nothing flagged.',
  '',
  '## Every match',
  '',
  '| On the list | Matched to | Aired | IMDb | How |',
  '|---|---|---|---|---|',
  ...all,
  '',
].join('\n'))

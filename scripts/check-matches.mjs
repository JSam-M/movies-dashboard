#!/usr/bin/env node
// Checks every film's TMDB/IMDb match against what was logged by hand
// (language, release year, the date it was watched) and, where they disagree,
// suggests the film that fits. Writes data/match-report.md and .json.
// Nothing is changed: fixes go into data/imdb-ids.json.
//
// Usage: TMDB_API_KEY=... node scripts/check-matches.mjs

import fs from 'node:fs'
import path from 'node:path'
import Papa from 'papaparse'
import { parsePin, tmdbClient } from './tmdb-client.mjs'

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..')
const read = (...p) => fs.readFileSync(path.join(ROOT, ...p), 'utf8')
const exists = (...p) => fs.existsSync(path.join(ROOT, ...p))
const DAY = 864e5
const SLACK = 30 * DAY   // regional release dates on TMDB can trail the day it reached cinemas

let tmdb
try { tmdb = tmdbClient(process.env.TMDB_API_KEY) } catch (e) { console.error(e.message); process.exit(1) }

const ratings = exists('public', 'ratings.json') ? JSON.parse(read('public', 'ratings.json')).films ?? {} : {}
const pins = exists('data', 'imdb-ids.json')
  ? Object.fromEntries(Object.entries(JSON.parse(read('data', 'imdb-ids.json'))).filter(([k]) => !k.startsWith('_')).map(([k, v]) => [k, parsePin(v)]))
  : {}

// ---- What was logged by hand, per film ----
const parseDate = s => { const [d, m, y] = (s || '').split('/').map(Number); return d && m ? new Date(Date.UTC(2000 + y, m - 1, d)) : null }
const normLang = s => (s || '').trim().toLowerCase().replace(/^hindi$/i, 'hindi')
const films = new Map()
for (const r of Papa.parse(read('public', 'movies.csv'), { header: true, skipEmptyLines: true }).data) {
  const name = r['Name'] || ''
  if (!name.trim()) continue
  const k = `${name}|${parseInt(r['Release_Year']) || 0}`
  const watched = parseDate(r['Date'])
  const f = films.get(k) ?? { key: k, name: name.trim(), language: (r['Language'] || '').trim(), userYear: 0, firstWatch: null }
  if (!f.userYear && parseInt(r['Year'])) f.userYear = parseInt(r['Year'])
  if (watched && (!f.firstWatch || watched < f.firstWatch)) f.firstWatch = watched
  films.set(k, f)
}

// ---- How well a TMDB film fits what was logged ----
const norm = s => (s || '').toLowerCase().normalize('NFKD').replace(/[^\p{L}\p{N}]+/gu, ' ').trim()
function problems(f, d) {
  const out = []
  if (d.releaseDate && f.firstWatch && new Date(d.releaseDate) - f.firstWatch > SLACK)
    out.push(`released ${d.releaseDate}, after it was watched (${f.firstWatch.toISOString().slice(0, 10)})`)
  if (d.runtime > 0 && d.runtime < 40) out.push(`only ${d.runtime} min long`)
  if (f.userYear && d.year && Math.abs(d.year - f.userYear) > 1) out.push(`from ${d.year}, logged as ${f.userYear}`)
  if (f.language && d.language && normLang(d.language) !== normLang(f.language)) out.push(`in ${d.language}, logged as ${f.language}`)
  return out
}
function score(f, d) {
  let s = 0
  if (!d.releaseDate || !f.firstWatch || new Date(d.releaseDate) - f.firstWatch <= SLACK) s += 4
  if (f.language && normLang(d.language) === normLang(f.language)) s += 3
  if (f.userYear && d.year) s += Math.abs(d.year - f.userYear) <= 1 ? 3 + (d.year === f.userYear ? 1 : 0) : 0
  if (d.runtime >= 60) s += 2
  if (norm(d.title) === norm(f.name) || norm(d.originalTitle) === norm(f.name)) s += 1
  s += Math.min(2, Math.log10(d.votes + 1) / 2)
  return Math.round(s * 10) / 10
}

async function candidates(f) {
  const seen = new Set(), out = []
  const queries = [{ query: f.name }]
  // Narrow by the logged year, else by the year it was watched and the one before.
  const years = f.userYear ? [f.userYear] : f.firstWatch ? [f.firstWatch.getUTCFullYear(), f.firstWatch.getUTCFullYear() - 1] : []
  for (const y of years.reverse()) queries.unshift({ query: f.name, year: String(y) })
  for (const q of queries) {
    const r = await tmdb.get('/search/movie', { ...q, include_adult: 'false' })
    for (const hit of (r.results ?? []).slice(0, 8)) {
      if (seen.has(hit.id)) continue
      seen.add(hit.id)
      const d = await tmdb.details(hit.id)
      out.push({ ...d, score: score(f, d), problems: problems(f, d) })
    }
  }
  return out.sort((a, b) => b.score - a.score)
}

// ---- Check every film ----
const report = []
const queue = [...films.values()]
let checked = 0
async function worker() {
  while (queue.length) {
    const f = queue.shift()
    const r = ratings[f.key] ?? {}
    try {
      let tmdbId = null, type = 'movie', source = 'automatic match'
      const pin = pins[f.key]
      if (pin) {
        source = 'pinned'
        if (pin.details) { const hit = await tmdb.findImdb(pin.imdb); tmdbId = hit?.id ?? null; type = hit?.type ?? 'movie' }
        else tmdbId = r.tmdbId ?? null   // rating-only pin: the film keeps its own entry
      }
      else if (r.tmdbId) { tmdbId = r.tmdbId; type = r.tmdbType ?? 'movie' }
      else if (r.imdbId) tmdbId = await tmdb.idForImdb(r.imdbId)

      const current = tmdbId ? await tmdb.details(tmdbId, type) : null
      const issues = current ? problems(f, current) : ['no match found']
      checked++
      if (!issues.length) continue
      // Language alone is a weak sign (a dubbed version is logged in the language heard).
      const strong = !current || issues.some(i => !i.startsWith('in '))

      const cands = await candidates(f)
      const curScore = current ? score(f, current) : 0
      const best = cands.find(c => c.tmdbId !== current?.tmdbId && c.imdbId)
      const better = best && best.score >= curScore + 3 && best.problems.length < issues.length
      report.push({
        key: f.key, name: f.name, pinned: source === 'pinned',
        logged: { language: f.language, year: f.userYear || null, firstWatched: f.firstWatch?.toISOString().slice(0, 10) ?? null },
        current: current && { ...pick(current), imdbId: current.imdbId || r.imdbId || null, score: curScore },
        issues, strong,
        suggestion: better ? { ...pick(best), score: best.score, problems: best.problems } : null,
        alternatives: cands.filter(c => c !== best).slice(0, 3).map(c => ({ ...pick(c), score: c.score })),
      })
    } catch (e) {
      if (e.fatal) { console.error(e.message); process.exit(1) }
      report.push({ key: f.key, name: f.name, error: e.message })
    }
  }
}
function pick(d) {
  return { tmdbId: d.tmdbId, imdbId: d.imdbId, title: d.title, year: d.year, language: d.language, runtime: d.runtime, director: d.director }
}
await Promise.all(Array.from({ length: 6 }, worker))

report.sort((a, b) => (b.strong === true) - (a.strong === true) || a.key.localeCompare(b.key))
const strongCount = report.filter(r => r.strong).length
fs.writeFileSync(path.join(ROOT, 'data', 'match-report.json'), JSON.stringify({ checkedAt: new Date().toISOString().slice(0, 10), films: films.size, flagged: report }, null, 1) + '\n')

const cell = s => String(s ?? '').replace(/\|/g, '/')
const film = r => `${cell(r.name)} (${r.key.slice(r.key.lastIndexOf('|') + 1)})`
const show = d => d ? `${cell(d.title)} (${d.year || '?'}, ${d.language || '?'}, ${d.runtime || '?'} min, ${cell(d.director) || '?'}) ${d.imdbId || 'no IMDb id'}` : 'none'
const md = [
  `# Film match check`,
  ``,
  `${films.size} films checked on ${new Date().toISOString().slice(0, 10)}. ${report.length} don't fit what was logged; ${strongCount} of them clearly. ` +
  `Fix one by adding \`"Name|Release year": "tt…"\` to data/imdb-ids.json.`,
  ``,
  `| Film | Logged | Matched to | Problem | Suggested |`,
  `|---|---|---|---|---|`,
  ...report.map(r => r.error
    ? `| ${film(r)} | | | lookup failed: ${cell(r.error)} | |`
    : `| ${film(r)}${r.pinned ? ' (pinned)' : ''} | ${r.logged.language}, ${r.logged.year ?? 'no year'}, watched ${r.logged.firstWatched ?? '?'} | ${show(r.current)} | ${cell(r.issues.join('; '))} | ${show(r.suggestion)} |`),
  ``,
].join('\n')
fs.writeFileSync(path.join(ROOT, 'data', 'match-report.md'), md)
console.log(`${films.size} films, ${checked} checked: ${report.length} flagged (${strongCount} clearly wrong). Wrote data/match-report.md.`)

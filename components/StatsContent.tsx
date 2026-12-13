'use client'

import type { Movie } from '@/lib/movies'
import React from 'react'
import {
  BarChart, Bar, LabelList, XAxis, YAxis, Tooltip, ResponsiveContainer,
  LineChart, Line, CartesianGrid
} from 'recharts'
import FilmDialog, { filmMeta } from '@/components/FilmDialog'
import Poster from '@/components/Poster'
import { Section, Panel, RankBars, MARK, MARK_2, AXIS, tt } from '@/components/Report'
import RecentStrip, { latestWatched } from '@/components/RecentStrip'
import SeriesDialog, { hours as seriesHours } from '@/components/SeriesDialog'
import type { SeriesViewing } from '@/lib/series'
import { usePosters, useLazyPosters, posterKey } from '@/lib/usePosters'

interface Props {
  movies: Movie[]
  allEntries: Movie[]
  watchYears: number[]
  postersOn?: boolean
  ratingsUpdated?: string | null
  /** Series matching the filters, for the ledger's link down to the series section. */
  seriesCount?: number
  /** Series viewings matching the filters: their hours join the total, and they appear in Last watched. */
  series?: SeriesViewing[]
  allSeries?: SeriesViewing[]
}

const MONTHS = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
const monthLabel = (period: string) => { const [y, m] = period.split('-'); return `${MONTHS[+m - 1]} ${y}` }

type SortCol = 'name'|'releaseYear'|'tmdbRating'|'timesWatched'|'genre'|'director'|'runtime'|'language'
const COLS: { key: SortCol; label: string; num?: boolean }[] = [
  { key: 'name', label: 'Film' }, { key: 'releaseYear', label: 'Year', num: true },
  { key: 'tmdbRating', label: 'Rating', num: true }, { key: 'timesWatched', label: 'Watched', num: true },
  { key: 'genre', label: 'Genre' }, { key: 'director', label: 'Director' },
  { key: 'runtime', label: 'Runtime', num: true }, { key: 'language', label: 'Language' },
]

type PosterStore = { posters: Record<string, string | null>; requestPosters: (keys: string[]) => void }

function CatalogueSection({ movies, postersOn, store }: { movies: Movie[]; postersOn: boolean; store: PosterStore }) {
  const [sortCol, setSortCol] = React.useState<SortCol>('tmdbRating')
  const [sortDir, setSortDir] = React.useState<'asc'|'desc'>('desc')
  const [selectedMovie, setSelectedMovie] = React.useState<Movie|null>(null)

  const handleSort = (col: SortCol) => {
    if (sortCol === col) setSortDir(d => d === 'desc' ? 'asc' : 'desc')
    else { setSortCol(col); setSortDir(col === 'name' || col === 'genre' || col === 'director' || col === 'language' ? 'asc' : 'desc') }
  }

  const sorted = [...movies].sort((a, b) => {
    const va = a[sortCol], vb = b[sortCol]
    const cmp = typeof va === 'string' ? String(va).localeCompare(String(vb)) : (Number(va) - Number(vb))
    return sortDir === 'asc' ? cmp : -cmp
  })

  const cell: React.CSSProperties = { padding: 'var(--s-3)', color: 'var(--text-muted)', verticalAlign: postersOn ? 'middle' : 'baseline' }
  const { posters, requestPosters } = store
  const sectionRef = React.useRef<HTMLDivElement>(null)
  useLazyPosters(sectionRef, postersOn, requestPosters, [sortCol, sortDir, movies])

  return (
    <Section title="The full catalogue" id="section-catalogue"
      intro="Every film on the list. Sort by any column; choose a title for its synopsis.">
      {selectedMovie && <FilmDialog movie={selectedMovie} onClose={() => setSelectedMovie(null)} postersOn={postersOn}
        posterPath={posters[posterKey(selectedMovie)]} />}

      <div ref={sectionRef}>
      {sorted.length === 0 && <p style={{ color: 'var(--text-muted)' }}>No films match the current filters.</p>}

      {sorted.length > 0 && (
        <div className="hidden md:block overflow-x-auto">
          <table style={{ width: '100%', borderCollapse: 'collapse' }}>
            <caption className="sr-only">Catalogue of {sorted.length} films, sorted by {COLS.find(c => c.key === sortCol)?.label.toLowerCase()}</caption>
            <thead>
              <tr style={{ borderBottom: '1px solid var(--text)' }}>
                {postersOn && <th scope="col" style={{ width: 'calc(40px + var(--s-3) * 2)', padding: 0 }}><span className="sr-only">Poster</span></th>}
                {COLS.map(c => (
                  <th key={c.key} scope="col" aria-sort={sortCol === c.key ? (sortDir === 'asc' ? 'ascending' : 'descending') : 'none'}
                    style={{ textAlign: 'left', padding: 0, fontWeight: 600, fontSize: 'var(--step--1)', whiteSpace: 'nowrap' }}>
                    <button type="button" onClick={() => handleSort(c.key)} className="row-btn"
                      style={{ minHeight: '44px', padding: '0 var(--s-3)', color: sortCol === c.key ? 'var(--text)' : 'var(--text-muted)', fontWeight: 600 }}>
                      {c.label}
                      <span aria-hidden="true" style={{ marginLeft: '4px', visibility: sortCol === c.key ? 'visible' : 'hidden' }}>{sortDir === 'asc' ? '↑' : '↓'}</span>
                    </button>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {sorted.map(m => (
                <tr key={m.name} className="row-btn" style={{ borderTop: '1px solid var(--line)' }} onClick={() => setSelectedMovie(m)}
                  data-poster-key={postersOn ? posterKey(m) : undefined}>
                  {postersOn && <td style={{ ...cell, paddingRight: 0 }}><Poster path={posters[posterKey(m)]} title={m.name} width={40} /></td>}
                  <td style={{ ...cell, color: 'var(--text)' }}>
                    <button type="button" className="font-display" onClick={e => { e.stopPropagation(); setSelectedMovie(m) }}
                      style={{ background: 'none', border: 0, color: 'inherit', fontSize: 'var(--step-1)', textAlign: 'left', minHeight: '32px' }}>
                      {m.name}
                    </button>
                  </td>
                  <td style={cell} className="num">{m.releaseYear}</td>
                  <td style={{ ...cell, color: 'var(--text)' }} className="num">{m.tmdbRating > 0 ? m.tmdbRating.toFixed(1) : '–'}</td>
                  <td style={cell} className="num">{m.timesWatched}</td>
                  <td style={cell}>{m.genre.split(',').slice(0,2).map(g => g.trim()).join(', ')}</td>
                  <td style={cell}>{m.director.split(',')[0].trim()}</td>
                  <td style={cell} className="num">{m.runtime}</td>
                  <td style={cell}>{m.language}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <ul className="ledger md:hidden">
        {sorted.map(m => (
          <li key={m.name} data-poster-key={postersOn ? posterKey(m) : undefined}>
            <button type="button" onClick={() => setSelectedMovie(m)}
              className={`row-btn grid gap-x-3 ${postersOn ? 'items-center grid-cols-[40px_3rem_1fr]' : 'items-baseline grid-cols-[3rem_1fr]'}`}
              style={{ padding: postersOn ? 'var(--s-3) 0' : 'var(--s-4) 0' }}>
              {postersOn && <Poster path={posters[posterKey(m)]} title={m.name} width={40} />}
              <span className="font-display num" style={{ fontSize: 'var(--step-2)', lineHeight: 1 }}>
                <span className="sr-only">IMDb </span>{m.tmdbRating > 0 ? m.tmdbRating.toFixed(1) : '–'}
              </span>
              <span className="min-w-0">
                <span className="block font-display" style={{ fontSize: 'var(--step-1)' }}>{m.name}</span>
                <span className="block num" style={{ fontSize: 'var(--step--1)', color: 'var(--text-muted)' }}>
                  {filmMeta(m, true)}{m.timesWatched >= 2 && `. Watched ${m.timesWatched} times`}
                </span>
              </span>
            </button>
          </li>
        ))}
      </ul>
      </div>
    </Section>
  )
}

export default function StatsContent({ movies, allEntries, watchYears, postersOn = false, ratingsUpdated = null, seriesCount = 0, series = [], allSeries = [] }: Props) {
  const store = usePosters(postersOn)
  const recent = latestWatched(movies, series, 6) // films arrive newest first
  const recentKeys = recent.flatMap(r => r.kind === 'film' ? [posterKey(r.m)] : []).join('\n')
  const { requestPosters } = store
  React.useEffect(() => { if (recentKeys) requestPosters(recentKeys.split('\n')) }, [recentKeys, requestPosters])
  const [recentPick, setRecentPick] = React.useState<Movie | null>(null)
  const [recentSeries, setRecentSeries] = React.useState<SeriesViewing | null>(null)
  const names = new Set(movies.map(m => m.name))
  let entries = allEntries.filter(e => names.has(e.name))
  if (watchYears.length > 0) {
    entries = entries.filter(e => {
      const y = parseInt('20' + e.date.split('/')[2])
      return watchYears.includes(y)
    })
  }

  const parseRuntime = (v: string) => { const n = parseInt(v); return isNaN(n) ? 0 : n }
  const entriesWithMins = entries.map(e => ({ ...e, runtimeMins: parseRuntime(e.runtime) }))

  const totalMins  = entriesWithMins.reduce((s, e) => s + e.runtimeMins, 0)
  const totalHours = Math.round(totalMins / 60)
  // The headline counts series too (finished viewings, filtered like the films).
  const seriesMins = series.filter(v => !v.inProgress).reduce((s, v) => s + v.minutes, 0)
  const screenHours = Math.round((totalMins + seriesMins) / 60)
  const screenDays = Math.round((totalMins + seriesMins) / 1440)
  const avgRating  = movies.filter(m => m.tmdbRating > 0).length > 0
    ? (movies.filter(m => m.tmdbRating > 0).reduce((s,m) => s + m.tmdbRating, 0) / movies.filter(m => m.tmdbRating > 0).length).toFixed(1)
    : '0'
  const rewatched  = movies.filter(m => m.timesWatched >= 2)
  const highRated  = movies.filter(m => m.tmdbRating >= 7.5).length
  const pctHighRated = movies.length > 0 ? Math.round(highRated / movies.length * 100) : 0

  const yearCount: Record<number,number> = {}
  entries.forEach(e => {
    const y = parseInt('20' + e.date.split('/')[2])
    if (!isNaN(y)) yearCount[y] = (yearCount[y]||0)+1
  })
  const peakEntry = Object.entries(yearCount).sort((a,b)=>+b[1]-+a[1])[0]
  const peakYear  = peakEntry ? peakEntry[0] : 'None'
  const peakYearCount = peakEntry ? Number(peakEntry[1]) : 0

  const dirCount: Record<string,number> = {}
  movies.forEach(m => m.director.split(',').forEach(d => {
    const t = d.trim(); if (t && t !== 'N/A') dirCount[t] = (dirCount[t]||0)+1
  }))
  const topDir    = Object.entries(dirCount).sort((a,b)=>b[1]-a[1])[0]
  const topDirStr = topDir ? topDir[0] : 'None'
  const topDirCount = topDir ? topDir[1] : 0

  const monthData: Record<string,{movies:number,hours:number}> = {}
  entriesWithMins.forEach((e) => {
    const [d,mo,y] = e.date.split('/')
    if (d&&mo&&y) {
      const k = `20${y}-${mo.padStart(2,'0')}`
      monthData[k] = monthData[k]||{movies:0,hours:0}
      monthData[k].movies++
      monthData[k].hours += (e.runtimeMins||0)/60
    }
  })
  const timelineData = Object.entries(monthData).sort((a,b)=>a[0].localeCompare(b[0]))
    .map(([k,v]) => ({ period: k, films: v.movies, hours: Math.round(v.hours) }))

  // Films and series per year, stacked. A series counts in the year it was finished (or started, if still going).
  const seriesYear: Record<string, number> = {}
  series.forEach(v => { if (v.year) seriesYear[v.year] = (seriesYear[v.year] || 0) + 1 })
  const annualData = [...new Set([...Object.keys(yearCount), ...Object.keys(seriesYear)])].sort((a,b)=>+a-+b)
    .map(y => ({ year: y, films: yearCount[+y] || 0, series: seriesYear[y] || 0, total: (yearCount[+y] || 0) + (seriesYear[y] || 0) }))
  const hasSeriesYears = Object.keys(seriesYear).length > 0

  const langAll = Object.entries(movies.reduce((a,m)=>{a[m.language]=(a[m.language]||0)+1;return a},{} as Record<string,number>))
    .sort((a,b)=>b[1]-a[1]).map(([name,value])=>({name,value}))
  const langOther = langAll.slice(8).reduce((t, l) => t + l.value, 0)
  const langData = langOther > 0 ? [...langAll.slice(0, 8), { name: `${langAll.length - 8} other languages`, value: langOther }] : langAll

  const gc: Record<string,number> = {}
  movies.forEach(m => m.genre.split(',').forEach(g=>{const t=g.trim();if(t)gc[t]=(gc[t]||0)+1}))
  const genreData = Object.entries(gc).sort((a,b)=>b[1]-a[1]).slice(0,8).map(([name,value])=>({name,value}))

  const dirData = Object.entries(dirCount).sort((a,b)=>b[1]-a[1]).slice(0,12)
    .map(([name,value])=>({name,value}))

  const ratingBuckets: Record<string,number> = {'<5':0,'5–6':0,'6–7':0,'7–8':0,'8–9':0,'9–10':0}
  movies.filter(m=>m.tmdbRating>0).forEach(m => {
    if (m.tmdbRating < 5) ratingBuckets['<5']++
    else if (m.tmdbRating < 6) ratingBuckets['5–6']++
    else if (m.tmdbRating < 7) ratingBuckets['6–7']++
    else if (m.tmdbRating < 8) ratingBuckets['7–8']++
    else if (m.tmdbRating < 9) ratingBuckets['8–9']++
    else ratingBuckets['9–10']++
  })
  const ratingData = Object.entries(ratingBuckets).map(([name,value])=>({name,value}))

  const yearWatchCount: Record<string, number> = {}
  if (watchYears.length > 0) {
    entries.forEach(e => { yearWatchCount[e.name] = (yearWatchCount[e.name] || 0) + 1 })
  }

  const topRewatched = [...(watchYears.length > 0 ? rewatched.filter(m => (yearWatchCount[m.name] || 0) > 0) : rewatched)]
    .sort((a, b) => watchYears.length > 0
      ? (yearWatchCount[b.name] || 0) - (yearWatchCount[a.name] || 0)
      : b.timesWatched - a.timesWatched)
    .slice(0, 8)
    .map(m => ({
      name: m.name,
      fullName: m.name,
      times: watchYears.length > 0 ? (yearWatchCount[m.name] || 0) : m.timesWatched,
      allTime: m.timesWatched,
      isYearFiltered: watchYears.length > 0,
      rating: m.tmdbRating,
    }))

  const unrated = movies.filter(m => !(m.tmdbRating > 0)).length
  const refreshed = ratingsUpdated ? new Date(ratingsUpdated).toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric' }) : null
  const ratingsIntro = `IMDb ratings for the films on the list, not my own.` +
    (refreshed ? ` Refreshed weekly, last on ${refreshed}.` : '') +
    (unrated > 0 ? ` ${unrated} ${unrated === 1 ? "film has" : "films have"} no rating yet.` : '')
  const lead = [
    { value: movies.length.toLocaleString(), label: 'films on the list', href: '#section-catalogue' },
    { value: entries.length.toLocaleString(), label: 'film viewings, counting rewatches', href: '#section-trends' },
    { value: screenHours.toLocaleString(), label: seriesMins
        ? `hours in front of a screen, about ${screenDays} days: ${totalHours.toLocaleString()} on films, ${seriesHours(seriesMins).toLocaleString()} on series`
        : `hours in front of a screen, about ${screenDays} days`, href: seriesMins ? '#section-series' : '#section-trends' },
  ]
  const ledger = [
    { label: 'Average IMDb rating', value: avgRating, href: '#section-quality' },
    { label: 'Rated 7.5 or higher', value: `${pctHighRated}% (${highRated} films)`, href: '#section-quality' },
    { label: 'Watched more than once', value: `${rewatched.length} films`, href: '#section-rewatched' },
    { label: 'Most-watched director', value: topDir ? `${topDirStr}, ${topDirCount} films` : 'None', href: '#section-directors' },
    { label: 'Busiest year', value: peakEntry ? `${peakYear}, ${peakYearCount} viewings` : 'None', href: '#section-trends' },
    ...(seriesCount ? [{ label: 'Series watched', value: `${seriesCount} series`, href: '#section-series' }] : []),
  ]
  const januaryTicks = timelineData.map(d => d.period).filter(p => p.endsWith('-01'))

  return (
    <div>
      <header>
        <h1 className="font-display" style={{ fontSize: 'clamp(2.75rem, 7vw, 5rem)', lineHeight: 1 }}>My viewing stats</h1>
        <p className="measure" style={{ fontSize: 'var(--step-1)', color: 'var(--text-muted)', marginTop: 'var(--s-3)' }}>
          What the log says about how I watch: when, what, and how often I go back.
          {watchYears.length > 0 && <> Showing viewings from <span className="num">{[...watchYears].sort().join(', ')}</span>.</>}
        </p>
      </header>

      <section id="section-overview" aria-label="At a glance" className="grid grid-cols-1 lg:grid-cols-12 gap-x-12 gap-y-8" style={{ marginTop: 'var(--s-7)' }}>
        <div className="lg:col-span-7">
        <ul className="grid sm:grid-cols-3 gap-6">
          {lead.map(f => (
            <li key={f.label}>
              <a href={f.href} className="block no-underline" style={{ color: 'inherit' }}>
                <span className="block font-display num" style={{ fontSize: 'clamp(3rem, 6vw, 4.5rem)', lineHeight: 1 }}>{f.value}</span>
                <span className="block" style={{ color: 'var(--text-muted)', marginTop: 'var(--s-2)' }}>{f.label}</span>
              </a>
            </li>
          ))}
        </ul>
        <RecentStrip postersOn={postersOn}
          items={recent.map(r => r.kind === 'film'
            ? { key: `f-${posterKey(r.m)}`, title: r.m.name, poster: store.posters[posterKey(r.m)], onSelect: () => setRecentPick(r.m) }
            : { key: `s-${r.v.name}`, title: r.v.name, poster: r.v.show.posterPath ?? null, onSelect: () => setRecentSeries(r.v) })}
          style={{ marginTop: 'var(--s-7)' }} />
        </div>
        <dl className="lg:col-span-5 ledger" style={{ borderTop: '1px solid var(--text)' }}>
          {ledger.map(r => (
            <div key={r.label} className="flex items-baseline justify-between gap-4" style={{ padding: 'var(--s-3) 0' }}>
              <dt style={{ color: 'var(--text-muted)', whiteSpace: 'nowrap' }}>{r.label}</dt>
              <dd className="num text-right"><a href={r.href} className="link">{r.value}</a></dd>
            </div>
          ))}
        </dl>
      </section>

      {recentSeries && <SeriesDialog v={recentSeries} all={allSeries} onClose={() => setRecentSeries(null)} />}
      {recentPick && <FilmDialog movie={recentPick} onClose={() => setRecentPick(null)} postersOn={postersOn}
        posterPath={store.posters[posterKey(recentPick)]} />}

      <Section title="Viewing over time" id="section-trends">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          <Panel title="Films per month" className="lg:col-span-8">
            <ResponsiveContainer width="100%" height={240}>
              <LineChart data={timelineData} margin={{ left: -16, right: 8, top: 8, bottom: 0 }}>
                <CartesianGrid vertical={false} stroke="var(--line)" />
                <XAxis dataKey="period" {...AXIS} ticks={januaryTicks} tickFormatter={(p: string) => p.slice(0, 4)} />
                <YAxis {...AXIS} allowDecimals={false} width={48} />
                <Tooltip {...tt} labelFormatter={(p: string) => monthLabel(p)} cursor={{ stroke: 'var(--field-line)' }} />
                <Line type="monotone" dataKey="films" name="Films" stroke={MARK} strokeWidth={2} dot={false} activeDot={{ r: 4, fill: MARK, stroke: 'var(--surface)', strokeWidth: 2 }} />
              </LineChart>
            </ResponsiveContainer>
          </Panel>
          <Panel title={hasSeriesYears ? 'Films and series per year' : 'Viewings per year'} className="lg:col-span-4">
            <ResponsiveContainer width="100%" height={240}>
              <BarChart data={annualData} margin={{ left: -16, right: 8, top: 20, bottom: 0 }}>
                <XAxis dataKey="year" {...AXIS} tickFormatter={(y: string) => `’${String(y).slice(2)}`} />
                <YAxis {...AXIS} allowDecimals={false} width={48} hide />
                <Tooltip {...tt} />
                {hasSeriesYears ? <>
                  <Bar dataKey="films" name="Films" stackId="y" fill={MARK} />
                  <Bar dataKey="series" name="Series" stackId="y" fill={MARK_2} radius={[4,4,0,0]}>
                    <LabelList dataKey="total" position="top" fontSize={13} fill="var(--text)" />
                  </Bar>
                </> : <Bar dataKey="films" name="Viewings" radius={[4,4,0,0]} fill={MARK} label={{ position: 'top', fontSize: 13 }} />}
              </BarChart>
            </ResponsiveContainer>
            {hasSeriesYears && (
              <p className="flex gap-4" style={{ fontSize: 'var(--step--1)', color: 'var(--text-muted)', marginTop: 'var(--s-2)' }}>
                <span><span aria-hidden="true" style={{ display: 'inline-block', width: 10, height: 10, background: MARK, marginRight: 6 }} />Films</span>
                <span><span aria-hidden="true" style={{ display: 'inline-block', width: 10, height: 10, background: MARK_2, marginRight: 6 }} />Series</span>
              </p>
            )}
          </Panel>
        </div>
      </Section>

      <Section title="Language and genre" id="section-composition">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <Panel title="Films by language"><RankBars data={langData} note="Films by language" /></Panel>
          <Panel title="Most common genres"><RankBars data={genreData} note="Films by genre" /></Panel>
        </div>
      </Section>

      <Section title="Ratings" id="section-quality" intro={ratingsIntro}>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <Panel title="Films by IMDb rating">
            <div className="flex-1" style={{ minHeight: 220 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={ratingData} margin={{ left: -16, right: 8, top: 20, bottom: 0 }}>
                <XAxis dataKey="name" {...AXIS} />
                <YAxis {...AXIS} hide />
                <Tooltip {...tt} />
                <Bar dataKey="value" name="Films" radius={[4,4,0,0]} fill={MARK} label={{ position: 'top', fontSize: 13 }} />
              </BarChart>
            </ResponsiveContainer>
            </div>
          </Panel>
          <Panel title="Highest rated">
            <ol className="ledger">
              {[...movies].sort((a,b)=>b.tmdbRating-a.tmdbRating).slice(0,5).map((m,i)=>(
                <li key={m.name} className="grid items-baseline gap-3" style={{ gridTemplateColumns: '1.5rem 1fr auto', padding: 'var(--s-3) 0' }}>
                  <span className="num" style={{ color: 'var(--text-muted)' }}>{i+1}</span>
                  <span className="min-w-0">
                    <span className="block font-display truncate" style={{ fontSize: 'var(--step-1)' }}>{m.name}</span>
                    <span className="block num" style={{ fontSize: 'var(--step--1)', color: 'var(--text-muted)' }}>{m.releaseYear}, {m.genre.split(',')[0].trim()}</span>
                  </span>
                  <span className="font-display num" style={{ fontSize: 'var(--step-2)' }}>{m.tmdbRating.toFixed(1)}</span>
                </li>
              ))}
            </ol>
          </Panel>
        </div>
      </Section>

      <Section title="Directors I keep coming back to" id="section-directors">
        <Panel title="Films per director, top 12"><RankBars data={dirData} note="Films per director" /></Panel>
      </Section>

      {topRewatched.length > 0 && (
        <Section title="Most rewatched" id="section-rewatched"
          intro={watchYears.length > 0 ? 'Viewings in the selected years, with the all-time count beside it.' : undefined}>
          <Panel title="Times watched">
            <RankBars unit="times" note="Times watched"
              data={topRewatched.map(r => ({ name: r.fullName, value: r.times, note: r.isYearFiltered ? `(${r.allTime} all time)` : undefined }))} />
          </Panel>
        </Section>
      )}

      <CatalogueSection movies={movies} postersOn={postersOn} store={store} />
    </div>
  )
}

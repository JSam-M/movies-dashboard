'use client'

import { useState, useEffect, useRef, useMemo } from 'react'
import { track } from '@/lib/track'
import type { Movie } from '@/lib/movies'
import ChatPanel from '@/components/ChatPanel'
import MultiSelect from '@/components/MultiSelect'
import AboutModal from '@/components/AboutModal'
import ScrollJump from '@/components/ScrollJump'
import SiteNav from '@/components/SiteNav'
import SiteFooter from '@/components/SiteFooter'
import FilmDialog, { filmMeta } from '@/components/FilmDialog'
import Poster from '@/components/Poster'
import RecentStrip, { latestWatched } from '@/components/RecentStrip'
import { usePosters, useLazyPosters, posterKey } from '@/lib/usePosters'
import Link from 'next/link'
import type { SeriesViewing } from '@/lib/series'
import SeriesDialog, { sortKey as seriesSortKey, seasonsLabel } from '@/components/SeriesDialog'

type SortKey = 'rating' | 'rewatched' | 'date'
type Kind = 'all' | 'films' | 'series'
/** One collection row: a film, or a series (its latest viewing stands for the show). */
type Row = { kind: 'film'; m: Movie } | { kind: 'series'; v: SeriesViewing; times: number }
const KIND_LABELS: Record<Kind, string> = { all: 'Everything', films: 'Films', series: 'Series' }
type SortDir = 'desc' | 'asc'

function getDailySeed(): number {
  const d = new Date()
  return d.getFullYear() * 10000 + (d.getMonth() + 1) * 100 + d.getDate()
}

function seededRng(seed: number) {
  let s = seed >>> 0
  return () => {
    s = (Math.imul(1664525, s) + 1013904223) >>> 0
    return s / 0xFFFFFFFF
  }
}

function getDailyChips(movies: Movie[], series: SeriesViewing[] = []): string[] {
  const rand = Math.random.bind(Math)
  const pick = <T,>(arr: T[]): T => arr[Math.floor(rand() * arr.length)]

  // Top directors (≥4 films)
  const directorCounts: Record<string, number> = {}
  movies.forEach(m => m.director.split(',').forEach(d => {
    const name = d.trim(); if (name) directorCounts[name] = (directorCounts[name] || 0) + 1
  }))
  const topDirectors = Object.entries(directorCounts).filter(([,c]) => c >= 4).map(([d]) => d)

  // Languages with enough films
  const langCounts: Record<string, number> = {}
  movies.forEach(m => { if (m.language) langCounts[m.language] = (langCounts[m.language] || 0) + 1 })
  const topLangs = Object.entries(langCounts).filter(([,c]) => c >= 10).map(([l]) => l)

  // Genres
  const genreCounts: Record<string, number> = {}
  movies.forEach(m => m.genre.split(',').forEach(g => {
    const name = g.trim(); if (name) genreCounts[name] = (genreCounts[name] || 0) + 1
  }))
  const topGenres = Object.entries(genreCounts).filter(([,c]) => c >= 8).map(([g]) => g)

  // Highly-rated films for "I loved X" chip
  const gems = movies.filter(m => m.tmdbRating >= 8.0)

  const moodPool = [
    'Something feel-good', 'Under 2 hours', 'Hidden gems',
    'Watch with family', 'A slow-burn thriller', 'Something thought-provoking',
    'A great one-liner film', 'Best of the decade',
  ]

  const chips: string[] = []
  if (topDirectors.length) chips.push(`Films by ${pick(topDirectors)}`)
  if (topLangs.length)     chips.push(`Best ${pick(topLangs)} films`)
  if (gems.length)         chips.push(`I loved ${pick(gems).name}. What else would I like?`)
  if (topGenres.length)    chips.push(`Best ${pick(topGenres)} films`)

  // Two of the six are about series, when there are any.
  const shows = Array.from(new Map(series.map(v => [v.name, v])).values())
  const seriesChips: string[] = []
  if (shows.length) {
    const loved = shows.filter(v => v.rating >= 8.3 && v.name.length >= 4)
    const seriesGenres = Array.from(new Set(shows.flatMap(v => (v.show.genre ?? '').split(',').map(g => g.trim()))))
      .filter(g => g && !g.includes('&') && shows.filter(v => (v.show.genre ?? '').includes(g)).length >= 5)
    const pool = [
      'A series to binge',
      'A miniseries I can finish in a weekend',
      loved.length ? `I loved ${pick(loved).name}. What else would I like?` : '',
      seriesGenres.length ? `Best ${pick(seriesGenres).toLowerCase()} series` : '',
    ].filter(Boolean).sort(() => rand() - 0.5)
    seriesChips.push(...pool.slice(0, 2))
  }
  const filmChips = chips.slice(0, 4 - Math.max(0, seriesChips.length - 2))

  // Fill remaining slots from mood pool (no duplicates)
  const shuffledMood = [...moodPool].sort(() => rand() - 0.5)
  const out = [...filmChips.slice(0, 3), ...seriesChips]
  shuffledMood.forEach(m => { if (out.length < 6) out.push(m) })
  return out.slice(0, 6)
}

function getDailyPicks(movies: Movie[]): Movie[] {
  const today = new Date()
  const seed  = today.getFullYear() * 10000 + (today.getMonth() + 1) * 100 + today.getDate()
  const eligible = movies.filter(m => m.tmdbRating >= 7.0)

  // Seeded hash using the full film name so every film gets a unique, day-varying position
  function filmHash(name: string): number {
    let h = seed
    for (let i = 0; i < name.length; i++) {
      h = Math.imul(h ^ name.charCodeAt(i), 2654435761)
      h ^= h >>> 16
    }
    return (h >>> 0)
  }

  const shuffled = [...eligible].sort((a, b) => filmHash(a.name) - filmHash(b.name))
  return shuffled.slice(0, 6)
}


const SORT_LABELS: Record<SortKey, string> = { rating: 'Rating', rewatched: 'Times watched', date: 'Release year' }

export default function DiscoverPage() {
  const [allMovies,    setAllMovies]    = useState<Movie[]>([])
  const [filtered,     setFiltered]     = useState<Row[]>([])
  const [series,       setSeries]       = useState<SeriesViewing[]>([])
  const [kind,         setKind]         = useState<Kind>('all')
  const [selectedSeries, setSelectedSeries] = useState<SeriesViewing|null>(null)
  const [loading,      setLoading]      = useState(true)
  const [loadError,    setLoadError]    = useState(false)
  const [chatOpen,     setChatOpen]     = useState(false)
  const [aboutOpen,    setAboutOpen]    = useState(false)
  const [aiQuery,      setAiQuery]      = useState('')
  const [initialMsg,   setInitialMsg]   = useState('')
  const [search,       setSearch]       = useState('')
  const [genres,       setGenres]       = useState<string[]>([])
  const [languages,    setLanguages]    = useState<string[]>([])
  const [showRewatched,setShowRewatched]= useState(false)
  const [sortKey,      setSortKey]      = useState<SortKey>('rating')
  const [sortDir,      setSortDir]      = useState<SortDir>('desc')
  const [stats,        setStats]        = useState<Record<string,unknown>>({})
  const [selectedMovie,setSelectedMovie]= useState<Movie|null>(null)
  const [dailyPicks,   setDailyPicks]   = useState<Movie[]>([])
  const [quickPrompts, setQuickPrompts] = useState<string[]>([])
  const [postersOn,    setPostersOn]    = useState(false)
  const aiInputRef = useRef<HTMLInputElement>(null)

  useEffect(() => { track('page_view', '/') }, [])

  useEffect(() => {
    fetch('/api/movies')
      .then(r => { if (!r.ok) throw new Error(String(r.status)); return r.json() })
      .then(({ movies, stats: s, posters: p, series: sv }) => {
        setAllMovies(movies); setStats(s); setPostersOn(!!p); setSeries(sv ?? [])
        setDailyPicks(getDailyPicks(movies))
        setQuickPrompts(getDailyChips(movies, sv ?? []))
        setLoading(false)
      })
      .catch(() => { setLoadError(true); setLoading(false) })
  }, [])

  // One poster store for the hero strip, picks, list rows and the dialog.
  const { posters, requestPosters } = usePosters(postersOn)
  const recent = useMemo(() => latestWatched(allMovies, series, 5), [allMovies, series])
  useEffect(() => {
    requestPosters([...recent.flatMap(r => r.kind === 'film' ? [r.m] : []), ...dailyPicks].map(posterKey))
  }, [requestPosters, dailyPicks, recent])

  // List rows ask for their posters as they come within about a screen of view.
  const listRef = useRef<HTMLUListElement>(null)
  useLazyPosters(listRef, postersOn, requestPosters, [filtered])

  // One row per show, from its latest viewing.
  const seriesShows = useMemo(() => {
    const byName = new Map<string, { v: SeriesViewing; times: number }>()
    for (const v of [...series].sort((a, b) => seriesSortKey(a).localeCompare(seriesSortKey(b)))) {
      const prev = byName.get(v.name)
      byName.set(v.name, { v, times: Math.max(prev?.times ?? 0, v.timesWatched) })
    }
    return [...byName.values()]
  }, [series])

  useEffect(() => {
    const q = search.toLowerCase()
    const rows: Row[] = [
      ...(kind === 'series' ? [] : allMovies.map(m => ({ kind: 'film' as const, m }))),
      ...(kind === 'films' ? [] : seriesShows.map(({ v, times }) => ({ kind: 'series' as const, v, times }))),
    ].filter(r => {
      const [name, people, genre, language, times] = r.kind === 'film'
        ? [r.m.name, r.m.director, r.m.genre, r.m.language, r.m.timesWatched]
        : [r.v.name, r.v.show.creators ?? '', r.v.show.genre ?? '', r.v.show.language ?? '', r.times]
      if (q && !name.toLowerCase().includes(q) && !people.toLowerCase().includes(q)) return false
      if (genres.length && !genres.some(g => genre.includes(g))) return false
      if (languages.length && !languages.includes(language)) return false
      if (showRewatched && times < 2) return false
      return true
    })
    const val = (r: Row) => {
      if (sortKey === 'rating')    return r.kind === 'film' ? r.m.tmdbRating : r.v.rating
      if (sortKey === 'rewatched') return r.kind === 'film' ? r.m.timesWatched : r.times
      return r.kind === 'film' ? r.m.releaseYear : parseInt(r.v.show.firstAired ?? '') || 0
    }
    rows.sort((a, b) => sortDir === 'desc' ? val(b) - val(a) : val(a) - val(b))
    setFiltered(rows)
  }, [search, genres, languages, showRewatched, sortKey, sortDir, allMovies, seriesShows, kind])

  const openChat = (msg = '') => { setInitialMsg(msg); setChatOpen(true) }

  const handleAiSearch = (e?: React.FormEvent) => {
    e?.preventDefault()
    if (!aiQuery.trim()) { aiInputRef.current?.focus(); return }
    openChat(aiQuery.trim()); setAiQuery('')
  }

  const handleSort = (key: SortKey) => {
    if (sortKey === key) setSortDir(d => d === 'desc' ? 'asc' : 'desc')
    else { setSortKey(key); setSortDir('desc') }
  }

  const clearFilters = () => { setSearch(''); setGenres([]); setLanguages([]); setShowRewatched(false); setKind('all') }
  const hasFilters = !!search || genres.length > 0 || languages.length > 0 || showRewatched || kind !== 'all'

  const allGenreOpts = Array.from(new Set([...allMovies.map(m => m.genre), ...seriesShows.map(s => s.v.show.genre ?? '')].flatMap(g => g.split(',').map(x => x.trim()).filter(Boolean)))).sort()
  const allLangOpts  = Array.from(new Set([...allMovies.map(m => m.language), ...seriesShows.map(s => s.v.show.language ?? '')].filter(Boolean))).sort()
  const totalRows = (kind === 'series' ? 0 : allMovies.length) + (kind === 'films' ? 0 : seriesShows.length)
  const countLabel = (films: number, shows: number) =>
    [kind !== 'series' && `${films} ${films === 1 ? 'film' : 'films'}`, kind !== 'films' && `${shows} series`].filter(Boolean).join(' and ')
  const total = (stats.total as number) || allMovies.length

  if (loading || loadError) return (
    <div className="min-h-screen flex items-center justify-center px-4" role="status">
      {loadError ? (
        <div className="text-center">
          <p className="font-display" style={{ fontSize: 'var(--step-3)' }}>The collection didn&apos;t load.</p>
          <p style={{ color: 'var(--text-muted)', marginTop: 'var(--s-2)' }}>Check your connection, then try again.</p>
          <button className="btn" style={{ marginTop: 'var(--s-5)' }} onClick={() => location.reload()}>Reload the page</button>
        </div>
      ) : (
        <p className="font-display" style={{ fontSize: 'var(--step-2)', color: 'var(--text-muted)' }}>Loading the collection…</p>
      )}
    </div>
  )

  const [featured, ...restPicks] = dailyPicks

  return (
    <div className="min-h-screen flex flex-col">
      <SiteNav current="home" onAbout={() => setAboutOpen(true)} />

      <main className="flex-1">
        {/* HERO */}
        <section className="max-w-[1200px] mx-auto px-4 sm:px-8" style={{ paddingTop: 'var(--s-8)', paddingBottom: 'var(--s-8)' }}>
          <h1 className="font-display" style={{ fontSize: 'var(--step-display)', lineHeight: 0.95, letterSpacing: '-0.01em' }}>
            A life on <em>screen</em>
          </h1>
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-x-8" style={{ marginTop: 'var(--s-6)' }}>
            <p className="lg:col-span-5 measure num" style={{ fontSize: 'var(--step-1)', lineHeight: 1.5, color: 'var(--text-muted)' }}>
              {total} films{seriesShows.length > 0 && <> and {seriesShows.length} series</>} watched since 2019, each one logged. Ask for tonight&apos;s pick and the answer comes only from this list.
            </p>

            <form onSubmit={handleAiSearch} className="lg:col-span-7 lg:row-span-2" style={{ marginTop: 'var(--s-5)' }} role="search" aria-label="Ask for a recommendation">
              <label htmlFor="ask" className="label">What are you in the mood for?</label>
              <div className="flex gap-2">
                <input id="ask" ref={aiInputRef} value={aiQuery} onChange={e => setAiQuery(e.target.value)}
                  className="field" type="text" enterKeyHint="send" autoComplete="off"
                  placeholder="e.g. a slow-burn thriller" />
                <button type="submit" className="btn btn-primary flex-shrink-0">Ask</button>
              </div>
              {quickPrompts.length > 0 && (
                <div style={{ marginTop: 'var(--s-4)' }}>
                  <p id="try-these" style={{ fontSize: 'var(--step--1)', color: 'var(--text-muted)', marginBottom: 'var(--s-2)' }}>Or start with one of these</p>
                  <ul className="flex flex-wrap" style={{ gap: 'var(--s-2)' }} aria-labelledby="try-these">
                    {quickPrompts.map(q => (
                      <li key={q}>
                        <button type="button" className="btn" style={{ fontSize: 'var(--step--1)', fontWeight: 400, whiteSpace: 'normal', textAlign: 'left', paddingBlock: 'var(--s-2)' }} onClick={() => openChat(q)}>{q}</button>
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </form>

            <RecentStrip postersOn={postersOn}
              items={recent.map(r => r.kind === 'film'
                ? { key: `f-${posterKey(r.m)}`, title: r.m.name, poster: posters[posterKey(r.m)], onSelect: () => setSelectedMovie(r.m) }
                : { key: `s-${r.v.name}`, title: r.v.name, poster: r.v.show.posterPath ?? null, onSelect: () => setSelectedSeries(r.v) })}
              className="lg:col-span-5 lg:col-start-1 lg:row-start-2 lg:self-end"
              style={{ marginTop: 'var(--s-7)' }} />
          </div>
        </section>

        {/* TODAY'S PICKS */}
        {featured && (
          <section aria-labelledby="picks-heading" style={{ background: 'var(--surface)' }}>
            <div className="max-w-[1200px] mx-auto px-4 sm:px-8" style={{ paddingTop: 'var(--s-8)', paddingBottom: 'var(--s-8)' }}>
              <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1" style={{ marginBottom: 'var(--s-6)' }}>
                <h2 id="picks-heading" className="font-display" style={{ fontSize: 'var(--step-4)', lineHeight: 1.1 }}>Today&apos;s picks</h2>
                <p style={{ color: 'var(--text-muted)' }}>Six films rated 7 or higher, drawn fresh each day.</p>
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-12 gap-x-12 gap-y-8">
                <button type="button" onClick={() => setSelectedMovie(featured)}
                  className="feature-btn lg:col-span-7 self-start flex flex-col sm:flex-row gap-x-8 gap-y-5">
                  {postersOn && <Poster path={posters[posterKey(featured)]} title={featured.name} width={200} eager />}
                  <span className="block min-w-0">
                  <span className="block num" style={{ color: 'var(--text-muted)' }}>
                    {featured.genre.split(',')[0].trim()}, rated {featured.tmdbRating.toFixed(1)}
                  </span>
                  <span className="block font-display" style={{ fontSize: 'clamp(2.25rem, 5vw, 3.5rem)', lineHeight: 1.02, marginTop: 'var(--s-2)' }}>
                    {featured.name}
                  </span>
                  <span className="block num" style={{ marginTop: 'var(--s-3)', color: 'var(--text-muted)' }}>
                    {filmMeta(featured, true)}{featured.timesWatched >= 2 && `. Watched ${featured.timesWatched} times`}
                  </span>
                  <span className="block measure" style={{ marginTop: 'var(--s-4)', fontSize: 'var(--step-1)', lineHeight: 1.5 }}>
                    {featured.overview}
                  </span>
                  <span className="link inline-block" style={{ marginTop: 'var(--s-4)' }}>Read more about this film</span>
                  </span>
                </button>

                <ul className="lg:col-span-5 ledger" aria-label="More picks for today">
                  {restPicks.map(m => (
                    <li key={m.name}>
                      <button type="button" onClick={() => setSelectedMovie(m)}
                        className={`row-btn flex ${postersOn ? 'items-center' : 'items-baseline'} justify-between gap-4`}
                        style={{ padding: postersOn ? 'var(--s-3) 0' : 'var(--s-4) 0' }}>
                        {postersOn && <Poster path={posters[posterKey(m)]} title={m.name} width={56} />}
                        <span className="min-w-0 flex-1">
                          <span className="block font-display" style={{ fontSize: 'var(--step-2)', lineHeight: 1.15 }}>{m.name}</span>
                          <span className="block num" style={{ fontSize: 'var(--step--1)', color: 'var(--text-muted)', marginTop: 'var(--s-1)' }}>
                            {filmMeta(m)}{m.timesWatched >= 2 && `. Watched ${m.timesWatched} times`}
                          </span>
                        </span>
                        <span className="font-display num flex-shrink-0" style={{ fontSize: 'var(--step-2)' }} aria-label={`IMDb ${m.tmdbRating.toFixed(1)}`}>
                          {m.tmdbRating.toFixed(1)}
                        </span>
                      </button>
                    </li>
                  ))}
                </ul>
              </div>
            </div>
          </section>
        )}

        {/* COLLECTION */}
        <section aria-labelledby="collection-heading" className="max-w-[1200px] mx-auto px-4 sm:px-8" style={{ paddingTop: 'var(--s-8)' }}>
          <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1" style={{ marginBottom: 'var(--s-5)' }}>
            <h2 id="collection-heading" className="font-display" style={{ fontSize: 'var(--step-4)', lineHeight: 1.1 }}>The collection</h2>
            <p className="num" style={{ color: 'var(--text-muted)' }} aria-live="polite">
              {filtered.length === totalRows
                ? countLabel(allMovies.length, seriesShows.length)
                : `${filtered.length} of ${countLabel(allMovies.length, seriesShows.length)}`}
            </p>
          </div>

          <div className="grid gap-4 md:grid-cols-12" style={{ marginBottom: 'var(--s-6)', position: 'relative', zIndex: 20 }}>
            <div className="md:col-span-6">
              <label htmlFor="collection-search" className="label">Search titles, directors and creators</label>
              <input id="collection-search" type="search" value={search} onChange={e => setSearch(e.target.value)}
                className="field" autoComplete="off" placeholder="e.g. Nolan, or Premam" />
            </div>
            <div className="md:col-span-3"><MultiSelect label="Genre" options={allGenreOpts} selected={genres} onChange={setGenres} placeholder="Any genre" /></div>
            <div className="md:col-span-3"><MultiSelect label="Language" options={allLangOpts} selected={languages} onChange={setLanguages} placeholder="Any language" /></div>

            <div className="md:col-span-12 flex flex-wrap items-end gap-x-6 gap-y-3">
              <div role="group" aria-labelledby="kind-label">
                <p id="kind-label" className="label">Show</p>
                <div className="flex flex-wrap gap-2">
                  {(['all', 'films', 'series'] as Kind[]).map(k => (
                    <button key={k} type="button" className="btn" aria-pressed={kind === k} onClick={() => setKind(k)}>{KIND_LABELS[k]}</button>
                  ))}
                </div>
              </div>
              <div role="group" aria-labelledby="sort-label">
                <p id="sort-label" className="label">Sort by</p>
                <div className="flex flex-wrap gap-2">
                  {(['rating','rewatched','date'] as SortKey[]).map(k => (
                    <button key={k} type="button" className="btn" aria-pressed={sortKey === k} onClick={() => handleSort(k)}>
                      {SORT_LABELS[k]}
                      {sortKey === k && <><span aria-hidden="true">{sortDir === 'desc' ? '↓' : '↑'}</span><span className="sr-only">, {sortDir === 'desc' ? 'highest first' : 'lowest first'}</span></>}
                    </button>
                  ))}
                </div>
              </div>
              <button type="button" className="btn" aria-pressed={showRewatched} onClick={() => setShowRewatched(v => !v)}>
                Rewatched only
              </button>
              {hasFilters && <button type="button" className="btn btn-quiet" onClick={clearFilters}>Clear filters</button>}
            </div>
          </div>

          {filtered.length === 0 ? (
            <div style={{ padding: 'var(--s-8) 0' }}>
              <p className="font-display" style={{ fontSize: 'var(--step-3)' }}>Nothing on the list matches that.</p>
              <p style={{ color: 'var(--text-muted)', marginTop: 'var(--s-2)' }}>Try fewer filters, or ask for a recommendation instead.</p>
              <button type="button" className="btn" style={{ marginTop: 'var(--s-5)' }} onClick={clearFilters}>Clear filters</button>
            </div>
          ) : (
            <>
              <div className="hidden md:grid num" aria-hidden="true"
                style={{ gridTemplateColumns: postersOn ? '40px 4rem 1fr 5rem 8rem 9rem 5.5rem' : '4rem 1fr 5rem 8rem 9rem 5.5rem', gap: 'var(--s-4)', padding: '0 var(--s-3) var(--s-2)', fontSize: 'var(--step--1)', color: 'var(--text-muted)', borderBottom: '1px solid var(--text)' }}>
                {postersOn && <span />}<span>Rating</span><span>{kind === 'series' ? 'Series' : kind === 'films' ? 'Film' : 'Title'}</span><span>Year</span><span>Language</span><span>Genre</span><span>{kind === 'series' ? 'Length' : 'Runtime'}</span>
              </div>
              <ul className="ledger" ref={listRef}>
                {filtered.slice(0, 60).map(r => r.kind === 'film' ? (() => { const m = r.m; return (
                  <li key={`f-${m.name}|${m.releaseYear}`} data-poster-key={postersOn ? posterKey(m) : undefined}>
                    <button type="button" onClick={() => setSelectedMovie(m)}
                      className={postersOn
                        ? 'row-btn grid items-center grid-cols-[40px_3rem_1fr] md:grid-cols-[40px_4rem_1fr_5rem_8rem_9rem_5.5rem] gap-x-4'
                        : 'row-btn grid items-baseline grid-cols-[3rem_1fr] md:grid-cols-[4rem_1fr_5rem_8rem_9rem_5.5rem] gap-x-4'}
                      style={{ padding: postersOn ? 'var(--s-3)' : 'var(--s-4) var(--s-3)' }}>
                      {postersOn && <Poster path={posters[posterKey(m)]} title={m.name} width={40} />}
                      <span className="font-display num" style={{ fontSize: 'var(--step-2)', lineHeight: 1 }}>
                        <span className="sr-only">IMDb </span>{m.tmdbRating > 0 ? m.tmdbRating.toFixed(1) : '–'}
                      </span>
                      <span className="min-w-0">
                        <span className="block font-display truncate" style={{ fontSize: 'var(--step-1)' }}>{m.name}</span>
                        <span className="block truncate num" style={{ fontSize: 'var(--step--1)', color: 'var(--text-muted)', marginTop: '2px' }}>
                          <span className="md:hidden">{m.releaseYear}, {m.language}, </span>
                          {m.director.split(',')[0].trim()}
                          {m.timesWatched >= 2 && `. Watched ${m.timesWatched} times`}
                        </span>
                      </span>
                      <span className="hidden md:block num" style={{ color: 'var(--text-muted)' }}>{m.releaseYear}</span>
                      <span className="hidden md:block truncate" style={{ color: 'var(--text-muted)' }}>{m.language}</span>
                      <span className="hidden md:block truncate" style={{ color: 'var(--text-muted)' }}>{m.genre.split(',')[0].trim()}</span>
                      <span className="hidden md:block num" style={{ color: 'var(--text-muted)' }}>{m.runtime}</span>
                    </button>
                  </li>
                ) })() : (() => { const v = r.v; const sh = v.show; const year = sh.firstAired?.slice(0, 4) ?? ''; const n = sh.seasonCount ?? 0; return (
                  <li key={`s-${v.name}`}>
                    <button type="button" onClick={() => setSelectedSeries(v)}
                      className={postersOn
                        ? 'row-btn grid items-center grid-cols-[40px_3rem_1fr] md:grid-cols-[40px_4rem_1fr_5rem_8rem_9rem_5.5rem] gap-x-4'
                        : 'row-btn grid items-baseline grid-cols-[3rem_1fr] md:grid-cols-[4rem_1fr_5rem_8rem_9rem_5.5rem] gap-x-4'}
                      style={{ padding: postersOn ? 'var(--s-3)' : 'var(--s-4) var(--s-3)' }}>
                      {postersOn && <Poster path={sh.posterPath ?? null} title={v.name} width={40} />}
                      <span className="font-display num" style={{ fontSize: 'var(--step-2)', lineHeight: 1 }}>
                        <span className="sr-only">IMDb </span>{v.rating > 0 ? v.rating.toFixed(1) : '–'}
                      </span>
                      <span className="min-w-0">
                        <span className="block font-display truncate" style={{ fontSize: 'var(--step-1)' }}>{v.name}</span>
                        <span className="block truncate num" style={{ fontSize: 'var(--step--1)', color: 'var(--text-muted)', marginTop: '2px' }}>
                          Series<span className="md:hidden">{year && `, ${year}`}{sh.language && `, ${sh.language}`}</span>
                          {sh.creators ? `. ${sh.creators.split(',')[0].trim()}` : seasonsLabel(v) ? `. ${seasonsLabel(v)}` : ''}
                          {r.times >= 2 && `. Watched ${r.times} times`}
                        </span>
                      </span>
                      <span className="hidden md:block num" style={{ color: 'var(--text-muted)' }}>{year}</span>
                      <span className="hidden md:block truncate" style={{ color: 'var(--text-muted)' }}>{sh.language}</span>
                      <span className="hidden md:block truncate" style={{ color: 'var(--text-muted)' }}>{(sh.genre ?? '').split(',')[0].trim()}</span>
                      <span className="hidden md:block num" style={{ color: 'var(--text-muted)' }}>{n ? `${n} ${n === 1 ? 'season' : 'seasons'}` : ''}</span>
                    </button>
                  </li>
                ) })())}
              </ul>
              {filtered.length > 60 && (
                <p className="num" style={{ marginTop: 'var(--s-5)', color: 'var(--text-muted)' }}>
                  Showing the first 60 of {filtered.length}. Narrow it with the search or filters, or see{' '}
                  {kind === 'series'
                    ? <Link href="/series" className="link">the full series log</Link>
                    : <><Link href="/stats#section-catalogue" className="link">every film in the catalogue</Link>{kind === 'all' && <> and <Link href="/series" className="link">the series log</Link></>}</>}.
                </p>
              )}
            </>
          )}
        </section>
      </main>

      <SiteFooter note={`${total} films${seriesShows.length ? ` and ${seriesShows.length} series` : ''} logged since 2019.`} />

      {!chatOpen && (
        <button type="button" onClick={() => openChat()} className="btn fixed z-50"
          style={{ right: 'var(--s-4)', bottom: 'var(--s-5)', background: 'var(--text)', color: 'var(--bg)', borderColor: 'var(--text)', boxShadow: '0 4px 12px rgb(0 0 0 / 0.18)' }}>
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" aria-hidden="true">
            <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>
          </svg>
          Ask what to watch
        </button>
      )}

      <ScrollJump />
      {selectedMovie && (
        <FilmDialog movie={selectedMovie} onClose={() => setSelectedMovie(null)} postersOn={postersOn}
          posterPath={posters[posterKey(selectedMovie)]} />
      )}
      {selectedSeries && <SeriesDialog v={selectedSeries} all={series} onClose={() => setSelectedSeries(null)} />}
      {aboutOpen && <AboutModal onClose={() => setAboutOpen(false)} />}
      {chatOpen && <ChatPanel movies={allMovies} seriesCount={seriesShows.length} initialMessage={initialMsg} onClose={() => { setChatOpen(false); setInitialMsg('') }} />}
    </div>
  )
}

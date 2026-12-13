'use client'

import { useState, useEffect, useCallback, useRef } from 'react'
import { track } from '@/lib/track'
import type { Movie } from '@/lib/movies'
import ChatPanel from '@/components/ChatPanel'
import StatsContent from '@/components/StatsContent'
import MultiSelect from '@/components/MultiSelect'
import ScrollJump from '@/components/ScrollJump'
import AboutModal from '@/components/AboutModal'
import SiteNav from '@/components/SiteNav'
import SiteFooter from '@/components/SiteFooter'
import SeriesStats from '@/components/SeriesStats'
import type { SeriesViewing } from '@/lib/series'

export default function StatsPage() {
  const [allMovies,   setAllMovies]   = useState<Movie[]>([])
  const [allEntries,  setAllEntries]  = useState<Movie[]>([])
  const [filtered,    setFiltered]    = useState<Movie[]>([])
  const [loading,     setLoading]     = useState(true)
  const [chatOpen,    setChatOpen]    = useState(false)
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [aboutOpen,   setAboutOpen]   = useState(false)
  const [postersOn,   setPostersOn]   = useState(false)
  const [ratingsUpdated, setRatingsUpdated] = useState<string | null>(null)
  const [series, setSeries] = useState<SeriesViewing[]>([])

  // Film multi-select
  const [filmQuery,    setFilmQuery]    = useState('')
  const [selectedFilms,setSelectedFilms]= useState<string[]>([])
  const [filmDropOpen, setFilmDropOpen] = useState(false)
  const filmRef = useRef<HTMLDivElement>(null)

  const [selLanguages,  setSelLanguages]  = useState<string[]>([])
  const [selGenres,     setSelGenres]     = useState<string[]>([])
  const [selDirectors,  setSelDirectors]  = useState<string[]>([])
  const [minRating,     setMinRating]     = useState(0)
  const [watchYears,    setWatchYears]    = useState<number[]>([])
  const [rewatchFilter, setRewatchFilter] = useState('All')

  useEffect(() => { track('page_view', '/stats') }, [])

  useEffect(() => {
    fetch('/api/movies')
      .then(r => r.json())
      .then(({ movies, allEntries: ae, posters: p, ratingsUpdated: ru, series: sv }) => {
        setPostersOn(!!p); setRatingsUpdated(ru ?? null); setSeries(sv ?? [])
        setAllMovies(movies); setAllEntries(ae)
        setFiltered(movies); setLoading(false)
      })
  }, [])

  useEffect(() => {
    if (typeof window === 'undefined' || loading) return
    const hash = window.location.hash
    if (!hash) return
    const timer = setTimeout(() => {
      const el = document.querySelector(hash)
      if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' })
    }, 800)
    return () => clearTimeout(timer)
  }, [loading])

  useEffect(() => {
    const handler = (e: MouseEvent) => {
      if (filmRef.current && !filmRef.current.contains(e.target as Node)) setFilmDropOpen(false)
    }
    document.addEventListener('mousedown', handler)
    return () => document.removeEventListener('mousedown', handler)
  }, [])

  const applyFilters = useCallback(() => {
    let f = [...allMovies]
    if (selectedFilms.length)  f = f.filter(m => selectedFilms.includes(m.name))
    if (selLanguages.length)   f = f.filter(m => selLanguages.includes(m.language))
    if (selGenres.length)      f = f.filter(m => selGenres.some(g => m.genre.includes(g)))
    if (selDirectors.length)   f = f.filter(m => selDirectors.some(d => m.director.includes(d)))
    if (minRating > 0)         f = f.filter(m => m.tmdbRating >= minRating)
    if (watchYears.length > 0) {
      const names = new Set(allEntries.filter(e => {
        const y = parseInt('20' + e.date.split('/')[2])
        return watchYears.includes(y)
      }).map(e => e.name))
      f = f.filter(m => names.has(m.name))
    }
    if (rewatchFilter === 'Rewatched')   f = f.filter(m => m.timesWatched >= 2)
    if (rewatchFilter === 'First watch') f = f.filter(m => m.timesWatched <= 1)
    setFiltered(f)
  }, [allMovies, allEntries, selectedFilms, selLanguages, selGenres, selDirectors, minRating, watchYears, rewatchFilter])

  useEffect(() => { applyFilters() }, [applyFilters])

  // The same filters, applied to the series log (film and director picks don't apply to shows).
  const filteredSeries = series.filter(v =>
    (!watchYears.length || (v.year != null && watchYears.includes(v.year))) &&
    (!selLanguages.length || selLanguages.includes(v.show.language ?? '')) &&
    (!selGenres.length || selGenres.some(g => (v.show.genre ?? '').includes(g))) &&
    (minRating <= 0 || v.rating >= minRating))
  const seriesCount = new Set(series.map(v => v.name)).size

  const languages = Array.from(new Set(allMovies.map(m => m.language))).sort()
  const genres    = Array.from(new Set(allMovies.flatMap(m => m.genre.split(',').map(g => g.trim()).filter(Boolean)))).sort()
  const directors = Array.from(new Set(allMovies.flatMap(m => m.director.split(',').map(d => d.trim()).filter(d => d && d !== 'N/A')))).sort()
  const allYears  = Array.from(new Set(allEntries.map(e => parseInt('20' + e.date.split('/')[2])).filter(y => !isNaN(y)))).sort()

  const filmSuggestions = filmQuery.trim().length >= 1
    ? allMovies.filter(m =>
        m.name.toLowerCase().includes(filmQuery.toLowerCase()) &&
        !selectedFilms.includes(m.name)
      ).slice(0, 10)
    : []

  const activeFilters = [selectedFilms.length>0, selLanguages.length>0, selGenres.length>0, selDirectors.length>0, minRating>0, watchYears.length>0, rewatchFilter!=='All'].filter(Boolean).length

  const resetFilters = () => {
    setSelectedFilms([]); setFilmQuery('')
    setSelLanguages([]); setSelGenres([])
    setSelDirectors([]); setMinRating(0); setWatchYears([]); setRewatchFilter('All')
  }

  const toggleYear = (y: number) =>
    setWatchYears(prev => prev.includes(y) ? prev.filter(x => x !== y) : [...prev, y])

  if (loading) return (
    <div className="min-h-screen flex items-center justify-center" role="status">
      <p className="font-display" style={{ fontSize: 'var(--step-2)', color: 'var(--text-muted)' }}>Counting what I&apos;ve watched…</p>
    </div>
  )

  const filtersButton = (
    <button type="button" onClick={() => setSidebarOpen(!sidebarOpen)} className="btn"
      aria-expanded={sidebarOpen} aria-controls="stats-filters"
      aria-label={activeFilters > 0 ? `Filters, ${activeFilters} active` : 'Filters'}
      style={{ marginLeft: 'var(--s-1)', padding: '0 var(--s-2)' }}>
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" aria-hidden="true">
        <polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3"/>
      </svg>
      <span className="hidden sm:inline">Filters</span>{activeFilters > 0 && <span className="num" aria-hidden="true">{activeFilters}</span>}
    </button>
  )

  return (
    <div className="min-h-screen flex flex-col">
      <div className="sticky top-0 z-40">
        <SiteNav current="stats" onAbout={() => setAboutOpen(true)}>{filtersButton}</SiteNav>

        <div id="stats-filters" style={{
          display: 'grid',
          gridTemplateRows: sidebarOpen ? '1fr' : '0fr',
          transition: 'grid-template-rows var(--t-reveal) var(--ease)',
          background: 'var(--surface)',
          boxShadow: sidebarOpen ? '0 1px 0 var(--line), 0 8px 16px rgb(0 0 0 / 0.08)' : 'none',
        }} {...(!sidebarOpen ? { inert: '' } as Record<string, string> : {})}>
          <div style={{ overflow: sidebarOpen ? 'visible' : 'hidden', minHeight: 0 }}>
            <div className="max-w-[1200px] mx-auto px-4 sm:px-8" style={{ paddingTop: 'var(--s-5)', paddingBottom: 'var(--s-5)', display: 'grid', gap: 'var(--s-5)' }}>

              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
                <div ref={filmRef} style={{ position: 'relative' }}>
                  <label htmlFor="film-filter" className="label">Film</label>
                  {selectedFilms.length > 0 && (
                    <ul className="flex flex-wrap" style={{ gap: 'var(--s-1)', marginBottom: 'var(--s-2)' }} aria-label="Selected films">
                      {selectedFilms.map(f => (
                        <li key={f}>
                          <button type="button" className="btn" aria-label={`Remove ${f}`}
                            style={{ minHeight: '36px', padding: '0 var(--s-3)', fontSize: 'var(--step--1)', background: 'var(--text)', color: 'var(--bg)', borderColor: 'var(--text)' }}
                            onClick={() => setSelectedFilms(prev => prev.filter(x => x !== f))}>
                            {f} <span aria-hidden="true">×</span>
                          </button>
                        </li>
                      ))}
                    </ul>
                  )}
                  <input id="film-filter" className="field" autoComplete="off"
                    value={filmQuery}
                    onChange={e => { setFilmQuery(e.target.value); setFilmDropOpen(true) }}
                    onFocus={() => setFilmDropOpen(true)}
                    placeholder="Type a title"
                  />
                  {filmDropOpen && filmSuggestions.length > 0 && (
                    <ul className="dialog animate-fade-in" role="listbox" aria-label="Matching films"
                      style={{ position: 'absolute', left: 0, right: 0, top: 'calc(100% + 4px)', zIndex: 200, maxHeight: '264px', overflowY: 'auto', padding: 'var(--s-1)' }}>
                      {filmSuggestions.map(m => (
                        <li key={m.name} role="option" aria-selected={false}>
                          <button type="button" className="row-btn" style={{ minHeight: '44px', padding: 'var(--s-2) var(--s-3)', borderRadius: 'var(--r-s)' }}
                            onClick={() => { setSelectedFilms(prev => [...prev, m.name]); setFilmQuery(''); setFilmDropOpen(false) }}>
                            <span className="font-display" style={{ fontSize: 'var(--step-1)' }}>{m.name}</span>{' '}
                            <span className="num" style={{ fontSize: 'var(--step--1)', color: 'var(--text-muted)' }}>{m.releaseYear}, {m.language}</span>
                          </button>
                        </li>
                      ))}
                    </ul>
                  )}
                </div>

                <MultiSelect label="Language" options={languages} selected={selLanguages} onChange={setSelLanguages} placeholder="Any language" />
                <MultiSelect label="Genre" options={genres} selected={selGenres} onChange={setSelGenres} placeholder="Any genre" />
                <MultiSelect label="Director" options={directors} selected={selDirectors} onChange={setSelDirectors} placeholder="Any director" />
              </div>

              <div className="flex flex-wrap items-end gap-x-8 gap-y-4">
                <div style={{ minWidth: '180px', flex: '1 1 180px' }}>
                  <label htmlFor="min-rating" className="label">Minimum IMDb rating: <span className="num">{minRating.toFixed(1)}</span></label>
                  <input id="min-rating" type="range" min="0" max="10" step="0.5" value={minRating}
                    onChange={e => setMinRating(parseFloat(e.target.value))}
                    className="w-full" style={{ accentColor: 'var(--text)', height: '44px' }} />
                </div>

                <div role="group" aria-labelledby="year-label" style={{ flex: '2 1 240px' }}>
                  <p id="year-label" className="label">Year watched</p>
                  <div className="flex flex-wrap gap-2">
                    {allYears.map(y => (
                      <button key={y} type="button" onClick={() => toggleYear(y)} className="btn num" aria-pressed={watchYears.includes(y)}
                        style={{ padding: '0 var(--s-3)' }}>
                        {y}
                      </button>
                    ))}
                  </div>
                </div>

                <div role="group" aria-labelledby="rewatch-label">
                  <p id="rewatch-label" className="label">Show</p>
                  <div className="flex gap-2">
                    {['All','Rewatched','First watch'].map(opt => (
                      <button key={opt} type="button" onClick={() => setRewatchFilter(opt)} className="btn" aria-pressed={rewatchFilter === opt}>
                        {opt === 'All' ? 'All films' : opt}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="flex items-center gap-3 ml-auto">
                  <p className="num" aria-live="polite">
                    <strong style={{ fontWeight: 600 }}>{filtered.length}</strong> <span style={{ color: 'var(--text-muted)' }}>of {allMovies.length} films</span>
                  </p>
                  {activeFilters > 0 && (
                    <button type="button" onClick={resetFilters} className="btn btn-quiet">Clear all</button>
                  )}
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>

      <main className="flex-1">
        <div className="max-w-[1200px] mx-auto px-4 sm:px-8" style={{ paddingTop: 'var(--s-8)' }}>
          <StatsContent movies={filtered} allEntries={allEntries} watchYears={watchYears} postersOn={postersOn} ratingsUpdated={ratingsUpdated}
            seriesCount={new Set(filteredSeries.map(v => v.name)).size} series={filteredSeries} allSeries={series} />
          {series.length > 0 && <SeriesStats viewings={filteredSeries} all={series} />}
        </div>
      </main>

      <SiteFooter note={`${allMovies.length} films${seriesCount ? ` and ${seriesCount} series` : ''} logged since 2019.`} />

      {chatOpen && <ChatPanel movies={allMovies} seriesCount={seriesCount} onClose={() => setChatOpen(false)} />}
      {aboutOpen && <AboutModal onClose={() => setAboutOpen(false)} />}
      <ScrollJump />

      {!chatOpen && (
        <button type="button" onClick={() => setChatOpen(true)} className="btn fixed z-50"
          style={{ right: 'var(--s-4)', bottom: 'var(--s-5)', background: 'var(--text)', color: 'var(--bg)', borderColor: 'var(--text)', boxShadow: '0 4px 12px rgb(0 0 0 / 0.18)' }}>
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" aria-hidden="true">
            <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>
          </svg>
          Ask what to watch
        </button>
      )}
    </div>
  )
}

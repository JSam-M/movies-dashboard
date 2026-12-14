'use client'

import { useEffect, useMemo, useRef, useState } from 'react'
import Link from 'next/link'
import { useRouter } from 'next/navigation'
import { usePageParams } from '@/lib/usePageParams'
import type { LibItem } from '@/lib/catalog'
import MultiSelect from '@/components/MultiSelect'
import Poster from '@/components/Poster'
import TitleCard from '@/components/TitleCard'
import { usePosters, useLazyPosters } from '@/lib/usePosters'
import { genresToShow, monthLabel } from '@/lib/format'

type Sort = 'last' | 'rating' | 'year' | 'title' | 'times'
const SORTS: { key: Sort; label: string }[] = [
  { key: 'rating', label: 'IMDb rating' },
  { key: 'last', label: 'Recently watched' },
  { key: 'year', label: 'Release year' },
  { key: 'title', label: 'Title' },
  { key: 'times', label: 'Times watched' },
]
const RATINGS = [0, 6, 7, 8]
const PAGE = 48

interface Props {
  kind: 'film' | 'series'
  items: LibItem[]
  postersOn: boolean
}

/** The Films and Series pages: one layout, one set of controls, kept in the address so Back returns to the same view. */
export default function Library({ kind, items, postersOn }: Props) {
  const router = useRouter()
  const { pathname, params } = usePageParams()
  const noun = kind === 'film' ? 'films' : 'series'
  const base = kind === 'film' ? '/films' : '/series'

  const q = params.get('q') ?? ''
  const genres = params.get('genre')?.split('|').filter(Boolean) ?? []
  const languages = params.get('lang')?.split('|').filter(Boolean) ?? []
  const minRating = Number(params.get('rating')) || 0
  const watchedIn = Number(params.get('year')) || 0
  const sort = (SORTS.some(s => s.key === params.get('sort')) ? params.get('sort') : 'rating') as Sort
  const view = params.get('view') === 'posters' ? 'grid' : 'list'

  // Typing updates the list at once; the address catches up after a pause.
  const [search, setSearch] = useState(q)
  const [filtersOpen, setFiltersOpen] = useState(false)
  useEffect(() => setSearch(q), [q])
  const set = (patch: Record<string, string | number | string[] | null>) => {
    const next = new URLSearchParams(params.toString())
    for (const [k, v] of Object.entries(patch)) {
      const val = Array.isArray(v) ? v.join('|') : v == null ? '' : String(v)
      if (!val || val === '0' || (k === 'sort' && val === 'rating') || (k === 'view' && val === 'list')) next.delete(k)
      else next.set(k, val)
    }
    const qs = next.toString()
    router.replace(qs ? `${pathname}?${qs}` : pathname, { scroll: false })
  }
  useEffect(() => {
    if (search === q) return
    const t = setTimeout(() => set({ q: search }), 300)
    return () => clearTimeout(t)
  }, [search]) // eslint-disable-line react-hooks/exhaustive-deps

  const genreOpts = useMemo(() => [...new Set(items.flatMap(i => i.genres))].sort(), [items])
  const langOpts = useMemo(() => [...new Set(items.map(i => i.language).filter(Boolean))].sort(), [items])
  const yearOpts = useMemo(() => [...new Set(items.flatMap(i => i.years))].sort((a, b) => b - a), [items])

  const shown = useMemo(() => {
    const needle = search.trim().toLowerCase()
    const list = items.filter(i =>
      (!needle || i.title.toLowerCase().includes(needle) || i.people.toLowerCase().includes(needle)) &&
      (!genres.length || genres.some(g => i.genres.includes(g))) &&
      (!languages.length || languages.includes(i.language)) &&
      (!minRating || i.rating >= minRating) &&
      (!watchedIn || i.years.includes(watchedIn)))
    const by: Record<Sort, (a: LibItem, b: LibItem) => number> = {
      last: (a, b) => b.last.localeCompare(a.last) || b.rating - a.rating,
      rating: (a, b) => b.rating - a.rating || b.times - a.times,
      year: (a, b) => b.year - a.year || a.title.localeCompare(b.title),
      title: (a, b) => a.title.localeCompare(b.title),
      times: (a, b) => b.times - a.times || b.rating - a.rating,
    }
    return list.sort(by[sort])
  }, [items, search, genres.join('|'), languages.join('|'), minRating, watchedIn, sort]) // eslint-disable-line react-hooks/exhaustive-deps

  // Show a page at a time; more load as the end comes into view.
  const [limit, setLimit] = useState(PAGE)
  useEffect(() => setLimit(PAGE), [shown])
  const more = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const el = more.current
    if (!el) return
    const io = new IntersectionObserver(e => { if (e[0].isIntersecting) setLimit(l => l + PAGE) }, { rootMargin: '800px 0px' })
    io.observe(el)
    return () => io.disconnect()
  }, [shown, limit])

  const { posters, requestPosters } = usePosters(postersOn && kind === 'film')
  const listRef = useRef<HTMLDivElement>(null)
  useLazyPosters(listRef, postersOn && kind === 'film', requestPosters, [shown, limit, view])
  const posterOf = (i: LibItem) => i.kind === 'series' ? i.poster ?? null : postersOn ? posters[i.posterKey!] : null

  const filtered = !!(search || genres.length || languages.length || minRating || watchedIn)
  const clear = () => { setSearch(''); set({ q: null, genre: null, lang: null, rating: null, year: null }) }
  const visible = shown.slice(0, limit)
  const href = (i: LibItem) => `${base}/${i.slug}`
  const sub = (i: LibItem) => [i.year || '', i.rating > 0 ? `IMDb ${i.rating.toFixed(1)}` : ''].filter(Boolean).join(', ')

  return (
    <div className="max-w-[1200px] mx-auto px-4 sm:px-8" style={{ paddingTop: 'var(--s-8)' }}>
      <header className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-2">
        <h1 className="font-display" style={{ fontSize: 'clamp(2.75rem, 7vw, 5rem)', lineHeight: 1 }}>{kind === 'film' ? 'Films' : 'Series'}</h1>
        <p className="num" style={{ color: 'var(--text-muted)' }} aria-live="polite">
          {filtered ? `${shown.length} of ${items.length} ${noun}` : `${items.length} ${noun}`}
        </p>
      </header>

      <div className="grid gap-4 md:grid-cols-12" style={{ marginTop: 'var(--s-6)', position: 'relative', zIndex: 20 }}>
        <div className="md:col-span-6">
          <label htmlFor="lib-search" className="label">Search {kind === 'film' ? 'titles and directors' : 'titles and creators'}</label>
          <input id="lib-search" type="search" value={search} onChange={e => setSearch(e.target.value)}
            className="field" autoComplete="off" placeholder={kind === 'film' ? 'e.g. Nolan, or Premam' : 'e.g. Dark, or Vince Gilligan'} />
        </div>
        <div id="lib-filters" className={`${filtersOpen ? 'grid' : 'hidden'} md:contents gap-4`}>
        <div className="md:col-span-3"><MultiSelect label="Genre" options={genreOpts} selected={genres} onChange={v => set({ genre: v })} placeholder="Any genre" /></div>
        <div className="md:col-span-3"><MultiSelect label="Language" options={langOpts} selected={languages} onChange={v => set({ lang: v })} placeholder="Any language" /></div>
        </div>

        <div className="md:col-span-12 flex flex-wrap items-end gap-x-4 gap-y-3">
          <button type="button" className="btn md:hidden" aria-expanded={filtersOpen} aria-controls="lib-filters lib-filters-2" onClick={() => setFiltersOpen(o => !o)}>
            {filtersOpen ? 'Hide filters' : 'Filters'}{!filtersOpen && filtered && <span className="num" style={{ color: 'var(--text-muted)' }}>(on)</span>}
          </button>
          <div id="lib-filters-2" className={`${filtersOpen ? 'flex' : 'hidden'} md:contents flex-wrap items-end gap-x-4 gap-y-3 w-full md:w-auto`}>
          <div>
            <label htmlFor="lib-rating" className="label">IMDb rating</label>
            <select id="lib-rating" className="field" value={minRating} onChange={e => set({ rating: e.target.value })}>
              {RATINGS.map(r => <option key={r} value={r}>{r ? `${r} or higher` : 'Any rating'}</option>)}
            </select>
          </div>
          <div>
            <label htmlFor="lib-year" className="label">Watched in</label>
            <select id="lib-year" className="field" value={watchedIn} onChange={e => set({ year: e.target.value })}>
              <option value={0}>Any year</option>
              {yearOpts.map(y => <option key={y} value={y}>{y}</option>)}
            </select>
          </div>
          </div>
          <div>
            <label htmlFor="lib-sort" className="label">Sort by</label>
            <select id="lib-sort" className="field" value={sort} onChange={e => set({ sort: e.target.value })}>
              {SORTS.map(s => <option key={s.key} value={s.key}>{s.label}</option>)}
            </select>
          </div>
          <div role="group" aria-label="Layout" className="flex gap-2">
            <button type="button" className="btn" aria-pressed={view === 'list'} onClick={() => set({ view: 'list' })}>List</button>
            <button type="button" className="btn" aria-pressed={view === 'grid'} onClick={() => set({ view: 'posters' })}>Posters</button>
          </div>
          {filtered && <button type="button" className="btn btn-quiet" onClick={clear}>Clear filters</button>}
        </div>
      </div>

      <div ref={listRef} style={{ marginTop: 'var(--s-7)' }}>
        {shown.length === 0 ? (
          <div style={{ padding: 'var(--s-7) 0' }}>
            <p className="font-display" style={{ fontSize: 'var(--step-3)' }}>No {noun} match that.</p>
            <p style={{ color: 'var(--text-muted)', marginTop: 'var(--s-2)' }}>Try fewer filters.</p>
            <button type="button" className="btn" style={{ marginTop: 'var(--s-5)' }} onClick={clear}>Clear filters</button>
          </div>
        ) : view === 'grid' ? (
          <ul className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6 gap-x-4 gap-y-7">
            {visible.map((i, n) => (
              <li key={i.slug} data-poster-key={i.posterKey}>
                <TitleCard href={href(i)} title={i.title} sub={sub(i)} poster={posterOf(i)} eager={n < 6} />
              </li>
            ))}
          </ul>
        ) : (
          <ul className="ledger" style={{ borderTop: '1px solid var(--text)' }}>
            {visible.map(i => (
              <li key={i.slug} data-poster-key={i.posterKey}>
                <Link href={href(i)} className="row-btn grid items-center grid-cols-[40px_3rem_1fr] md:grid-cols-[40px_4rem_1fr_9rem_8rem_8rem] gap-x-4 no-underline"
                  style={{ padding: 'var(--s-3)', color: 'inherit' }}>
                  <Poster path={posterOf(i)} title={i.title} width={40} />
                  <span className="font-display num" style={{ fontSize: 'var(--step-2)', lineHeight: 1 }}>
                    <span className="sr-only">IMDb </span>{i.rating > 0 ? i.rating.toFixed(1) : '–'}
                  </span>
                  <span className="min-w-0">
                    <span className="block font-display truncate" style={{ fontSize: 'var(--step-1)' }}>{i.title}</span>
                    <span className="block truncate num" style={{ fontSize: 'var(--step--1)', color: 'var(--text-muted)', marginTop: 2 }}>
                      {[i.year || '', i.language, i.people.split(',')[0].trim(), i.times >= 2 ? `watched ${i.times} times` : ''].filter(Boolean).join(', ')}
                    </span>
                  </span>
                  <span className="hidden md:block truncate" style={{ color: 'var(--text-muted)' }}>{genresToShow(i.genres).slice(0, 2).join(', ')}</span>
                  <span className="hidden md:block num" style={{ color: 'var(--text-muted)' }}>{i.length}</span>
                  <span className="hidden md:block num" style={{ color: 'var(--text-muted)' }}>{i.last ? monthLabel(i.last, { short: true }) : ''}</span>
                </Link>
              </li>
            ))}
          </ul>
        )}
        {limit < shown.length && (
          <div ref={more} style={{ marginTop: 'var(--s-7)' }}>
            <button type="button" className="btn" onClick={() => setLimit(l => l + PAGE)}>
              Show more <span className="num" style={{ color: 'var(--text-muted)' }}>({shown.length - limit} to go)</span>
            </button>
          </div>
        )}
      </div>
    </div>
  )
}

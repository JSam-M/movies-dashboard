'use client'

import { useEffect, useMemo, useRef, useState } from 'react'
import type { SeriesViewing } from '@/lib/series'
import { track } from '@/lib/track'
import SiteNav from '@/components/SiteNav'
import SiteFooter from '@/components/SiteFooter'
import AboutModal from '@/components/AboutModal'
import ScrollJump from '@/components/ScrollJump'
import Poster from '@/components/Poster'

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
const day = (iso: string, withYear = true) => {
  const [y, m, d] = iso.split('-').map(Number)
  return `${d} ${MONTHS[m - 1]}${withYear ? ` ${y}` : ''}`
}

/** When it was watched, in words. */
export function watchedLabel(v: SeriesViewing): string {
  const { started: s, finished: f } = v
  if (s && f) {
    if (s === f) return day(f)
    return s.slice(0, 4) === f.slice(0, 4) ? `${day(s, false)} to ${day(f)}` : `${day(s)} to ${day(f)}`
  }
  if (s) return `Started ${day(s)}`
  if (f) return `Finished ${day(f)}`
  return v.year ? String(v.year) : 'Before June 2020'
}

/** "Season 4", "Seasons 1–5", or "" when it isn't known. */
export function seasonsLabel(v: SeriesViewing): string {
  const s = [...v.seasons].sort((a, b) => a - b)
  if (!s.length) return v.seasonsLogged ? `Season ${v.seasonsLogged}` : ''
  if (s.length === 1) return `Season ${s[0]}`
  const run = s.every((n, i) => i === 0 || n === s[i - 1] + 1)
  return run ? `Seasons ${s[0]}–${s[s.length - 1]}` : `Seasons ${s.join(', ')}`
}

function aired(v: SeriesViewing): string {
  const a = v.show.firstAired?.slice(0, 4)
  const b = v.show.lastAired?.slice(0, 4)
  if (!a) return ''
  if (!v.show.ended) return `${a} to now`
  return b && b !== a ? `${a}–${b}` : a
}

const hours = (mins: number) => Math.round(mins / 60)
const sortKey = (v: SeriesViewing) => v.finished ?? v.started ?? (v.year ? `${v.year}-00` : '0000')

interface Props { viewings: SeriesViewing[]; updatedAt: string | null }

export default function SeriesView({ viewings, updatedAt }: Props) {
  const [aboutOpen, setAboutOpen] = useState(false)
  const [open, setOpen] = useState<SeriesViewing | null>(null)
  useEffect(() => { track('page_view', '/series') }, [])

  const newestFirst = useMemo(() => [...viewings].sort((a, b) => sortKey(b).localeCompare(sortKey(a)) || b.no - a.no), [viewings])

  const shows = new Set(viewings.map(v => v.name))
  const done = viewings.filter(v => !v.inProgress)
  const seasons = done.reduce((s, v) => s + v.seasons.length, 0)
  const episodes = done.reduce((s, v) => s + v.episodes, 0)
  const totalHours = hours(done.reduce((s, v) => s + v.minutes, 0))

  // One row per show for the ledger.
  const byShow = new Map<string, SeriesViewing>()
  viewings.forEach(v => byShow.set(v.name, v))
  const rated = [...byShow.values()].filter(v => v.rating > 0)
  const avg = rated.length ? (rated.reduce((s, v) => s + v.rating, 0) / rated.length).toFixed(1) : '–'
  const best = [...rated].sort((a, b) => b.rating - a.rating)[0]
  const longest = [...done].sort((a, b) => b.minutes - a.minutes)[0]
  const perYear = new Map<number, number>()
  viewings.forEach(v => v.year && perYear.set(v.year, (perYear.get(v.year) ?? 0) + 1))
  const [busyYear, busyCount] = [...perYear.entries()].sort((a, b) => b[1] - a[1] || b[0] - a[0])[0] ?? []

  const ledger = [
    { label: 'Average IMDb rating', value: avg },
    best && { label: 'Highest rated', value: `${best.name}, ${best.rating.toFixed(1)}` },
    longest?.minutes > 0 && { label: 'Longest watch', value: `${longest.name}, about ${hours(longest.minutes)} hours` },
    busyYear && { label: 'Busiest year', value: `${busyYear}, ${busyCount} series` },
  ].filter(Boolean) as { label: string; value: string }[]

  const recent: SeriesViewing[] = []
  for (const v of newestFirst) {
    if (recent.length === 6) break
    if ((v.finished || v.started) && !recent.some(r => r.name === v.name)) recent.push(v)
  }

  const groups = new Map<string, SeriesViewing[]>()
  newestFirst.forEach(v => {
    const g = v.year ? String(v.year) : 'Earlier'
    groups.set(g, [...(groups.get(g) ?? []), v])
  })

  const refreshed = updatedAt ? new Date(updatedAt).toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric' }) : null

  return (
    <div className="min-h-screen flex flex-col">
      <SiteNav current="series" onAbout={() => setAboutOpen(true)} />

      <main className="flex-1">
        <div className="max-w-[1200px] mx-auto px-4 sm:px-8" style={{ paddingTop: 'var(--s-8)' }}>
          <header>
            <h1 className="font-display" style={{ fontSize: 'clamp(2.75rem, 7vw, 5rem)', lineHeight: 1 }}>Series</h1>
            <p className="measure num" style={{ fontSize: 'var(--step-1)', color: 'var(--text-muted)', marginTop: 'var(--s-3)' }}>
              Every series watched, logged like the films: when I started, when I finished, and which seasons.
            </p>
          </header>

          <section aria-label="At a glance" className="grid grid-cols-1 lg:grid-cols-12 gap-x-12 gap-y-8" style={{ marginTop: 'var(--s-7)' }}>
            <div className="lg:col-span-7">
              <ul className="grid grid-cols-2 sm:grid-cols-4 gap-6">
                {[
                  { value: shows.size, label: 'series' },
                  { value: seasons, label: 'seasons finished' },
                  { value: episodes, label: 'episodes' },
                  { value: totalHours, label: 'hours, roughly' },
                ].map(f => (
                  <li key={f.label}>
                    <span className="block font-display num" style={{ fontSize: 'clamp(2.5rem, 3.6vw, 3rem)', lineHeight: 1 }}>{f.value.toLocaleString()}</span>
                    <span className="block" style={{ color: 'var(--text-muted)', marginTop: 'var(--s-2)' }}>{f.label}</span>
                  </li>
                ))}
              </ul>

              {recent.length > 0 && (
                <div style={{ marginTop: 'var(--s-7)' }}>
                  <h2 id="recent-heading" style={{ fontSize: 'var(--step--1)', fontWeight: 600, color: 'var(--text-muted)', marginBottom: 'var(--s-3)' }}>Last watched</h2>
                  <ul aria-labelledby="recent-heading" className="grid" style={{ gridTemplateColumns: `repeat(${recent.length}, minmax(0, 1fr))`, gap: 'var(--s-3)' }}>
                    {recent.map(v => (
                      <li key={v.no} className="min-w-0">
                        <button type="button" onClick={() => setOpen(v)} className="feature-btn block w-full text-left">
                          <span className="block" style={{ aspectRatio: '2 / 3' }}>
                            <Poster path={v.show.posterPath ?? null} title={v.name} width={96} fluid />
                          </span>
                          <span className="recent-title block truncate" style={{ fontSize: 'var(--step--1)', marginTop: 'var(--s-2)' }}>{v.name}</span>
                        </button>
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>

            <div className="lg:col-span-5">
              <dl className="ledger" style={{ borderTop: '1px solid var(--text)' }}>
                {ledger.map(r => (
                  <div key={r.label} className="flex items-baseline justify-between gap-4" style={{ padding: 'var(--s-3) 0' }}>
                    <dt style={{ color: 'var(--text-muted)' }}>{r.label}</dt>
                    <dd className="num text-right">{r.value}</dd>
                  </div>
                ))}
              </dl>
              <p style={{ fontSize: 'var(--step--1)', color: 'var(--text-muted)', marginTop: 'var(--s-4)' }}>
                Seasons, episodes and hours count finished viewings only, at each show&apos;s usual episode length.
                IMDb ratings{refreshed ? ` refreshed weekly, last on ${refreshed}` : ' refresh weekly'}.
              </p>
            </div>
          </section>

          <section aria-labelledby="log-heading" style={{ marginTop: 'var(--s-9)' }}>
            <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1" style={{ marginBottom: 'var(--s-5)' }}>
              <h2 id="log-heading" className="font-display" style={{ fontSize: 'var(--step-4)', lineHeight: 1.1 }}>The log</h2>
              <p className="num" style={{ color: 'var(--text-muted)' }}>{viewings.length} entries, newest first</p>
            </div>

            {[...groups.entries()].map(([g, list]) => (
              <section key={g} aria-labelledby={`year-${g}`} style={{ marginBottom: 'var(--s-7)' }}>
                <h3 id={`year-${g}`} className="font-display num" style={{ fontSize: 'var(--step-3)', lineHeight: 1.1, paddingBottom: 'var(--s-2)', borderBottom: '1px solid var(--text)' }}>
                  {g === 'Earlier' ? 'Before June 2020' : g}
                </h3>
                <ul className="ledger">
                  {list.map(v => (
                    <li key={v.no}>
                      <button type="button" onClick={() => setOpen(v)}
                        className="row-btn grid items-center grid-cols-[40px_3rem_1fr] md:grid-cols-[40px_4rem_1fr_11rem_14rem] gap-x-4"
                        style={{ padding: 'var(--s-3)' }}>
                        <Poster path={v.show.posterPath ?? null} title={v.name} width={40} />
                        <span className="font-display num" style={{ fontSize: 'var(--step-2)', lineHeight: 1 }}>
                          <span className="sr-only">IMDb </span>{v.rating > 0 ? v.rating.toFixed(1) : '–'}
                        </span>
                        <span className="min-w-0">
                          <span className="block font-display truncate" style={{ fontSize: 'var(--step-1)' }}>{v.name}</span>
                          <span className="block truncate num" style={{ fontSize: 'var(--step--1)', color: 'var(--text-muted)', marginTop: '2px' }}>
                            {[seasonsLabel(v), v.timesWatched >= 2 && `watched ${v.timesWatched} times`, v.show.genre?.split(',')[0]].filter(Boolean).join(', ')}
                            <span className="md:hidden">{g !== 'Earlier' && `. ${watchedLabel(v)}`}</span>
                          </span>
                        </span>
                        <span className="hidden md:block num" style={{ color: 'var(--text-muted)' }}>
                          {v.episodes > 0 ? `${v.episodes} episodes${v.minutes ? `, ${hours(v.minutes)}h` : ''}` : v.inProgress ? 'In progress' : ''}
                        </span>
                        <span className="hidden md:block num truncate" style={{ color: 'var(--text-muted)' }}>{g === 'Earlier' ? '' : watchedLabel(v)}</span>
                      </button>
                    </li>
                  ))}
                </ul>
              </section>
            ))}
          </section>
        </div>
      </main>

      <SiteFooter note={`${shows.size} series logged alongside the films.`} />
      <ScrollJump />
      {open && <SeriesDialog v={open} all={viewings} onClose={() => setOpen(null)} />}
      {aboutOpen && <AboutModal onClose={() => setAboutOpen(false)} />}
    </div>
  )
}

function SeriesDialog({ v, all, onClose }: { v: SeriesViewing; all: SeriesViewing[]; onClose: () => void }) {
  const closeRef = useRef<HTMLButtonElement>(null)
  const onCloseRef = useRef(onClose)
  onCloseRef.current = onClose

  useEffect(() => {
    const previous = document.activeElement as HTMLElement | null
    closeRef.current?.focus()
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onCloseRef.current()
    document.addEventListener('keydown', onKey)
    document.body.style.overflow = 'hidden'
    return () => {
      document.removeEventListener('keydown', onKey)
      document.body.style.overflow = ''
      previous?.focus?.()
    }
  }, [])

  const s = v.show
  const viewingsOfShow = all.filter(x => x.name === v.name).sort((a, b) => sortKey(a).localeCompare(sortKey(b)))
  const totalSeasons = s.seasons?.length ?? 0
  const facts = [aired(v), s.network, s.language, totalSeasons ? `${totalSeasons} ${totalSeasons === 1 ? 'season' : 'seasons'}` : ''].filter(Boolean).join(', ')
  const genres = (s.genre ?? '').split(',').map(g => g.trim()).filter(Boolean)

  return (
    <div className="dialog-scrim fixed inset-0 z-[100] flex items-end sm:items-center justify-center p-4 sm:p-8 animate-fade-in" onClick={onClose}>
      <div role="dialog" aria-modal="true" aria-labelledby="series-dialog-title"
        className="dialog relative w-full animate-fade-up overflow-y-auto"
        style={{ maxWidth: '34rem', maxHeight: 'calc(100dvh - 32px)', padding: 'var(--s-6)' }}
        onClick={e => e.stopPropagation()}>
        <button ref={closeRef} onClick={onClose} className="icon-btn absolute" style={{ top: 'var(--s-2)', right: 'var(--s-2)' }} aria-label="Close">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" aria-hidden="true">
            <line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/>
          </svg>
        </button>

        <div className="flex flex-col sm:flex-row sm:items-end gap-x-6 gap-y-4">
          <Poster path={s.posterPath ?? null} title={v.name} width={128} eager />
          <div className="min-w-0">
            <h2 id="series-dialog-title" className="font-display pr-10" style={{ fontSize: 'var(--step-4)', lineHeight: 1.05 }}>{v.name}</h2>
            <p className="num" style={{ marginTop: 'var(--s-3)', color: 'var(--text-muted)' }}>
              {facts}
              {s.creators && <>. Created by <span style={{ color: 'var(--text)' }}>{s.creators.split(',').slice(0, 2).join(' and ')}</span></>}
            </p>
          </div>
        </div>

        <dl className="flex gap-8" style={{ marginTop: 'var(--s-5)' }}>
          <div>
            <dt style={{ fontSize: 'var(--step--1)', color: 'var(--text-muted)' }}>IMDb rating</dt>
            <dd className="font-display num" style={{ fontSize: 'var(--step-5)', lineHeight: 1 }}>{v.rating > 0 ? v.rating.toFixed(1) : 'Not rated yet'}</dd>
          </div>
          {s.episodeRuntime ? (
            <div>
              <dt style={{ fontSize: 'var(--step--1)', color: 'var(--text-muted)' }}>Episode length</dt>
              <dd className="font-display num" style={{ fontSize: 'var(--step-5)', lineHeight: 1 }}>{s.episodeRuntime}<span style={{ fontSize: 'var(--step-1)' }}> min</span></dd>
            </div>
          ) : null}
        </dl>

        <p className="measure" style={{ marginTop: 'var(--s-5)', fontSize: 'var(--step-1)', lineHeight: 1.5 }}>
          {s.overview || 'No synopsis on file for this one yet.'}
        </p>

        <h3 style={{ marginTop: 'var(--s-5)', fontSize: 'var(--step--1)', fontWeight: 600, color: 'var(--text-muted)' }}>
          {viewingsOfShow.length > 1 ? 'Watched' : 'When I watched it'}
        </h3>
        <ul className="ledger num" style={{ marginTop: 'var(--s-2)' }}>
          {viewingsOfShow.map(x => (
            <li key={x.no} className="flex justify-between gap-4" style={{ padding: 'var(--s-2) 0' }}>
              <span>{watchedLabel(x)}</span>
              <span style={{ color: 'var(--text-muted)' }} className="text-right">
                {[seasonsLabel(x), x.episodes ? `${x.episodes} episodes` : ''].filter(Boolean).join(', ')}
              </span>
            </li>
          ))}
        </ul>

        {genres.length > 0 && (
          <p style={{ marginTop: 'var(--s-4)', fontSize: 'var(--step--1)', color: 'var(--text-muted)' }}>
            Filed under {genres.slice(0, 3).join(', ').toLowerCase()}.
          </p>
        )}
      </div>
    </div>
  )
}

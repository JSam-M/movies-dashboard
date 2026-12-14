'use client'

import { useMemo } from 'react'
import Link from 'next/link'
import { usePathname, useRouter, useSearchParams } from 'next/navigation'
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer } from 'recharts'
import type { FilmView, SeriesView } from '@/lib/catalog'
import { Section, Panel, RankBars, MARK, AXIS, tt } from '@/components/Report'
import { MONTHS_SHORT, hours } from '@/lib/format'

interface Props {
  filmViews: FilmView[]
  seriesViews: SeriesView[]
  ratingsUpdated: string | null
}

type Ranked = { name: string; value: number }
const top = (counts: Map<string, number>, n = 8): Ranked[] =>
  [...counts.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])).slice(0, n).map(([name, value]) => ({ name, value }))
const tally = <T,>(list: T[], keys: (x: T) => string[]) => {
  const m = new Map<string, number>()
  list.forEach(x => keys(x).forEach(k => k && m.set(k, (m.get(k) ?? 0) + 1)))
  return m
}
/** One entry per title, keeping the first seen. */
const distinct = <T extends { slug: string }>(list: T[]) => [...new Map(list.map(x => [x.slug, x])).values()]

function Figures({ items }: { items: { value: string | number; label: string }[] }) {
  return (
    <ul className="grid grid-cols-2 sm:grid-cols-4 gap-6">
      {items.map(f => (
        <li key={f.label}>
          <span className="block font-display num" style={{ fontSize: 'clamp(2.5rem, 5vw, 4rem)', lineHeight: 1 }}>{typeof f.value === 'number' ? f.value.toLocaleString() : f.value}</span>
          <span className="block" style={{ color: 'var(--text-muted)', marginTop: 'var(--s-2)' }}>{f.label}</span>
        </li>
      ))}
    </ul>
  )
}

function CountChart({ data, unit }: { data: { label: string; value: number }[]; unit: string }) {
  return (
    <ResponsiveContainer width="100%" height={240}>
      <BarChart data={data} margin={{ left: -16, right: 8, top: 20, bottom: 0 }}>
        <XAxis dataKey="label" {...AXIS} interval={0} />
        <YAxis {...AXIS} hide allowDecimals={false} />
        <Tooltip {...tt} />
        <Bar dataKey="value" name={unit} radius={[4, 4, 0, 0]} fill={MARK} label={{ position: 'top', fontSize: 13 }} />
      </BarChart>
    </ResponsiveContainer>
  )
}

function TopRated({ list, base }: { list: { slug: string; name: string; rating: number }[]; base: string }) {
  if (!list.length) return <p style={{ color: 'var(--text-muted)' }}>Nothing rated yet.</p>
  return (
    <ol className="ledger">
      {list.map((x, i) => (
        <li key={x.slug}>
          <Link href={`${base}/${x.slug}`} className="row-btn grid items-baseline gap-3 no-underline" style={{ gridTemplateColumns: '1.5rem 1fr auto', padding: 'var(--s-2) 0', color: 'inherit' }}>
            <span className="num" style={{ color: 'var(--text-muted)' }}>{i + 1}</span>
            <span className="truncate">{x.name}</span>
            <span className="num"><span className="sr-only">IMDb </span>{x.rating.toFixed(1)}</span>
          </Link>
        </li>
      ))}
    </ol>
  )
}

/** Counts per year (all time) or per month (one year). */
function perPeriod(dates: (string | null)[], year: number | null, years: number[]) {
  if (year) {
    const counts = Array(12).fill(0)
    dates.forEach(d => { if (d && +d.slice(0, 4) === year) counts[+d.slice(5, 7) - 1]++ })
    return counts.map((value, i) => ({ label: MONTHS_SHORT[i], value }))
  }
  const counts = new Map(years.map(y => [y, 0]))
  dates.forEach(d => { if (d && counts.has(+d.slice(0, 4))) counts.set(+d.slice(0, 4), counts.get(+d.slice(0, 4))! + 1) })
  return [...counts.entries()].sort((a, b) => a[0] - b[0]).map(([y, value]) => ({ label: `’${String(y).slice(2)}`, value }))
}

export default function StatsView({ filmViews, seriesViews, ratingsUpdated }: Props) {
  const router = useRouter()
  const pathname = usePathname()
  const params = useSearchParams()

  const years = useMemo(() => [...new Set([
    ...filmViews.map(v => +v.date.slice(0, 4)),
    ...seriesViews.map(v => v.year).filter((y): y is number => !!y),
  ])].sort((a, b) => b - a), [filmViews, seriesViews])
  const picked = Number(params.get('year'))
  const year = years.includes(picked) ? picked : null
  const pick = (y: number | null) => router.replace(y ? `${pathname}?year=${y}` : pathname, { scroll: false })

  // Films in the period
  const fv = year ? filmViews.filter(v => +v.date.slice(0, 4) === year) : filmViews
  const films = distinct(fv)
  const filmMins = fv.reduce((n, v) => n + v.mins, 0)
  const ratedFilms = films.filter(f => f.rating > 0)
  const filmAvg = ratedFilms.length ? (ratedFilms.reduce((n, f) => n + f.rating, 0) / ratedFilms.length).toFixed(1) : '–'
  const topDirector = top(tally(films, f => f.directors), 1)[0]
  const rewatchedHere = year ? fv.length - films.length : 0

  // Series in the period (a viewing belongs to the year it was finished, or started if still going)
  const sv = year ? seriesViews.filter(v => v.year === year) : seriesViews
  const shows = distinct(sv)
  const done = sv.filter(v => !v.inProgress)
  const seriesMins = done.reduce((n, v) => n + v.mins, 0)
  const undated = seriesViews.filter(v => !v.year).length

  const filmChart = perPeriod(fv.map(v => v.date), year, [...years].reverse())
  const seriesChart = perPeriod(sv.map(v => v.date ?? (v.year ? `${v.year}-00-00` : null)), year, [...years].reverse())
  const busiest = (data: { label: string; value: number }[]) => [...data].sort((a, b) => b.value - a.value)[0]
  const filmPeak = busiest(filmChart), seriesPeak = busiest(seriesChart)
  const periodWord = year ? 'month' : 'year'
  const peakName = (label: string) => year ? label : `20${label.slice(1)}`

  const refreshed = ratingsUpdated ? new Date(ratingsUpdated).toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric' }) : null

  return (
    <div className="max-w-[1200px] mx-auto px-4 sm:px-8" style={{ paddingTop: 'var(--s-8)' }}>
      <header>
        <h1 className="font-display" style={{ fontSize: 'clamp(2.75rem, 7vw, 5rem)', lineHeight: 1 }}>{year ? <>{year} <em>in review</em></> : 'Stats'}</h1>
        <p className="measure num" style={{ fontSize: 'var(--step-1)', color: 'var(--text-muted)', marginTop: 'var(--s-3)' }}>
          {hours(filmMins + seriesMins).toLocaleString()} hours in front of a screen {year ? `in ${year}` : 'since 2019'}: {hours(filmMins).toLocaleString()} on films, {hours(seriesMins).toLocaleString()} on series.
        </p>
        <div role="group" aria-label="Period" className="flex flex-wrap gap-2" style={{ marginTop: 'var(--s-5)' }}>
          <button type="button" className="btn" aria-pressed={!year} onClick={() => pick(null)}>All time</button>
          {years.map(y => <button key={y} type="button" className="btn num" aria-pressed={year === y} onClick={() => pick(y)}>{y}</button>)}
        </div>
      </header>

      <Section title="Films" id="films">
        <Figures items={[
          { value: films.length, label: year ? 'films watched' : 'films on the list' },
          { value: fv.length, label: 'viewings, counting rewatches' },
          { value: hours(filmMins), label: 'hours' },
          { value: filmAvg, label: 'average IMDb rating' },
        ]} />
        <p className="measure" style={{ color: 'var(--text-muted)', marginTop: 'var(--s-5)' }}>
          {filmPeak?.value ? `Busiest ${periodWord}: ${peakName(filmPeak.label)}, with ${filmPeak.value} viewings. ` : ''}
          {topDirector && topDirector.value > 1 ? `Most-watched director: ${topDirector.name}, ${topDirector.value} films. ` : ''}
          {rewatchedHere > 0 ? `${rewatchedHere} of the viewings were rewatches.` : ''}
        </p>
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6" style={{ marginTop: 'var(--s-6)' }}>
          <Panel title={`Films per ${periodWord}`} className="lg:col-span-7"><CountChart data={filmChart} unit="Viewings" /></Panel>
          <Panel title="Highest rated" className="lg:col-span-5">
            <TopRated base="/films" list={[...ratedFilms].sort((a, b) => b.rating - a.rating).slice(0, 8)} />
          </Panel>
          <Panel title="Languages" className="lg:col-span-6"><RankBars data={top(tally(films, f => [f.language]))} note="Films by language" /></Panel>
          <Panel title="Genres" className="lg:col-span-6"><RankBars data={top(tally(films, f => f.genres))} note="Films by genre" /></Panel>
        </div>
        <p style={{ marginTop: 'var(--s-4)', fontSize: 'var(--step--1)', color: 'var(--text-muted)' }}>
          Ratings are IMDb&apos;s, not mine{refreshed ? `, refreshed weekly (last on ${refreshed})` : ''}. <Link href="/films" className="link">Browse every film</Link>.
        </p>
      </Section>

      <Section title="Series" id="series">
        {sv.length === 0 ? <p style={{ color: 'var(--text-muted)' }}>No series logged in {year}.</p> : <>
          <Figures items={[
            { value: shows.length, label: 'series' },
            { value: done.reduce((n, v) => n + v.seasons, 0), label: 'seasons finished' },
            { value: done.reduce((n, v) => n + v.episodes, 0), label: 'episodes' },
            { value: hours(seriesMins), label: 'hours, roughly' },
          ]} />
          <p className="measure" style={{ color: 'var(--text-muted)', marginTop: 'var(--s-5)' }}>
            {seriesPeak?.value ? `Busiest ${periodWord}: ${peakName(seriesPeak.label)}, with ${seriesPeak.value} series. ` : ''}
            Seasons, episodes and hours count finished viewings, at each show&apos;s usual episode length.
          </p>
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6" style={{ marginTop: 'var(--s-6)' }}>
            <Panel title={`Series per ${periodWord}`} className="lg:col-span-7">
              <CountChart data={seriesChart} unit="Series" />
              {!year && undated > 0 && (
                <p style={{ fontSize: 'var(--step--1)', color: 'var(--text-muted)', marginTop: 'var(--s-3)' }}>
                  {undated} series watched before June 2020 have no dates, so they aren&apos;t in this chart.
                </p>
              )}
            </Panel>
            <Panel title="Highest rated" className="lg:col-span-5">
              <TopRated base="/series" list={[...shows].filter(s => s.rating > 0).sort((a, b) => b.rating - a.rating).slice(0, 8)} />
            </Panel>
            <Panel title="Genres" className="lg:col-span-6"><RankBars data={top(tally(shows, s => s.genres))} unit="series" note="Series by genre" /></Panel>
            <Panel title="Where they aired" className="lg:col-span-6"><RankBars data={top(tally(shows, s => [s.network]))} unit="series" note="Series by network" /></Panel>
          </div>
          <p style={{ marginTop: 'var(--s-4)', fontSize: 'var(--step--1)', color: 'var(--text-muted)' }}>
            <Link href="/series" className="link">Browse every series</Link>.
          </p>
        </>}
      </Section>
    </div>
  )
}

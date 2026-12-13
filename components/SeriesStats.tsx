'use client'

import { useState } from 'react'
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid } from 'recharts'
import type { SeriesViewing } from '@/lib/series'
import { Section, Panel, RankBars, MARK, AXIS, tt } from '@/components/Report'
import SeriesDialog, { hours, sortKey } from '@/components/SeriesDialog'
import Link from 'next/link'

interface Props {
  /** Already filtered by the stats page's filters. */
  viewings: SeriesViewing[]
  /** Every viewing, for each show's watch history in the dialog. */
  all: SeriesViewing[]
}

/** The series half of the stats page: the same questions as for films, asked of the series log. */
export default function SeriesStats({ viewings, all }: Props) {
  const [open, setOpen] = useState<SeriesViewing | null>(null)

  const done = viewings.filter(v => !v.inProgress)
  const shows = new Map<string, SeriesViewing>()
  ;[...viewings].sort((a, b) => sortKey(a).localeCompare(sortKey(b))).forEach(v => shows.set(v.name, v))
  const list = [...shows.values()]

  const lead = [
    { value: list.length, label: 'series' },
    { value: done.reduce((s, v) => s + v.seasons.length, 0), label: 'seasons finished' },
    { value: done.reduce((s, v) => s + v.episodes, 0), label: 'episodes' },
    { value: hours(done.reduce((s, v) => s + v.minutes, 0)), label: 'hours, roughly' },
  ]

  const perYear = new Map<number, number>()
  viewings.forEach(v => v.year && perYear.set(v.year, (perYear.get(v.year) ?? 0) + 1))
  const yearData = [...perYear.entries()].sort((a, b) => a[0] - b[0]).map(([year, n]) => ({ year: String(year), series: n }))

  const count = (key: (v: SeriesViewing) => string[]) => {
    const m = new Map<string, number>()
    list.forEach(v => key(v).forEach(k => k && m.set(k, (m.get(k) ?? 0) + 1)))
    return [...m.entries()].sort((a, b) => b[1] - a[1]).slice(0, 8).map(([name, value]) => ({ name, value }))
  }
  const genreData = count(v => (v.show.genre ?? '').split(',').map(g => g.trim()))
  const networkData = count(v => [v.show.network ?? ''])
  const top = [...list].filter(v => v.rating > 0).sort((a, b) => b.rating - a.rating).slice(0, 8)

  if (viewings.length === 0) return (
    <Section title="Series" id="section-series">
      <p style={{ color: 'var(--text-muted)' }}>No series match the current filters.</p>
    </Section>
  )

  return (
    <Section title="Series" id="section-series"
      intro="The shows, counted the same way: seasons, episodes and hours count finished viewings only.">
      <ul className="grid grid-cols-2 sm:grid-cols-4 gap-6">
        {lead.map(f => (
          <li key={f.label}>
            <span className="block font-display num" style={{ fontSize: 'clamp(2.5rem, 4vw, 3.5rem)', lineHeight: 1 }}>{f.value.toLocaleString()}</span>
            <span className="block" style={{ color: 'var(--text-muted)', marginTop: 'var(--s-2)' }}>{f.label}</span>
          </li>
        ))}
      </ul>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6" style={{ marginTop: 'var(--s-7)' }}>
        <Panel title="Series per year" className="lg:col-span-7">
          <ResponsiveContainer width="100%" height={240}>
            <BarChart data={yearData} margin={{ left: -16, right: 8, top: 8, bottom: 0 }}>
              <CartesianGrid vertical={false} stroke="var(--line)" />
              <XAxis dataKey="year" {...AXIS} />
              <YAxis {...AXIS} allowDecimals={false} width={48} />
              <Tooltip {...tt} />
              <Bar dataKey="series" name="Series" fill={MARK} radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
          <p style={{ fontSize: 'var(--step--1)', color: 'var(--text-muted)', marginTop: 'var(--s-3)' }}>
            Series logged before June 2020 had no dates, so they aren&apos;t in this chart.
          </p>
        </Panel>
        <Panel title="Highest rated" className="lg:col-span-5">
          <ol className="ledger">
            {top.map(v => (
              <li key={v.name}>
                <button type="button" onClick={() => setOpen(v)} className="row-btn flex items-baseline justify-between gap-4" style={{ padding: 'var(--s-2) 0' }}>
                  <span className="truncate">{v.name}</span>
                  <span className="num"><span className="sr-only">IMDb </span>{v.rating.toFixed(1)}</span>
                </button>
              </li>
            ))}
          </ol>
        </Panel>
        <Panel title="Most common genres" className="lg:col-span-6"><RankBars data={genreData} unit="series" note="Series by genre" empty="No series match." /></Panel>
        <Panel title="Where they aired" className="lg:col-span-6"><RankBars data={networkData} unit="series" note="Series by network" empty="No series match." /></Panel>
      </div>

      <p style={{ marginTop: 'var(--s-5)' }}><Link href="/series" className="link">See the full series log</Link></p>
      {open && <SeriesDialog v={open} all={all} onClose={() => setOpen(null)} />}
    </Section>
  )
}

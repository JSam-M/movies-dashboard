'use client'

import React from 'react'

/* Shared building blocks for the stats and analytics pages. */

// One neutral mark colour for every single-series chart; text stays in text tokens.
export const MARK = 'var(--chart)'
/** Second series in a stacked chart: a lighter ink, still 3:1 on the surface. */
export const MARK_2 = 'var(--chart-2)'
export const AXIS = { axisLine: false, tickLine: false, tick: { fontSize: 13 } } as const

export const tt = {
  contentStyle: {
    background: 'var(--surface)', border: '1px solid var(--line)',
    borderRadius: 'var(--r-s)', boxShadow: '0 4px 12px rgb(0 0 0 / 0.12)',
    fontFamily: 'var(--font-text)', fontSize: '14px', color: 'var(--text)',
  },
  labelStyle: { color: 'var(--text)', fontWeight: 600 },
  itemStyle: { color: 'var(--text)' },
  cursor: { fill: 'var(--sunk)' },
}

export function Section({ title, intro, children, id }: { title: string; intro?: string; children: React.ReactNode; id?: string }) {
  return (
    <section id={id} aria-labelledby={id ? `${id}-h` : undefined} style={{ marginTop: 'var(--s-9)', scrollMarginTop: '96px' }}>
      <h2 id={id ? `${id}-h` : undefined} className="font-display" style={{ fontSize: 'var(--step-4)', lineHeight: 1.1 }}>{title}</h2>
      {intro && <p className="measure" style={{ color: 'var(--text-muted)', marginTop: 'var(--s-2)' }}>{intro}</p>}
      <div style={{ marginTop: 'var(--s-5)' }}>{children}</div>
    </section>
  )
}

export function Panel({ title, children, className = '' }: { title: string; children: React.ReactNode; className?: string }) {
  return (
    <div className={`panel flex flex-col ${className}`} style={{ padding: 'var(--s-5)' }}>
      <h3 style={{ fontSize: 'var(--step-0)', fontWeight: 600, marginBottom: 'var(--s-4)' }}>{title}</h3>
      {children}
    </div>
  )
}

/** Ranked horizontal bars in plain HTML: label, bar, value. Readable at any width. */
export function RankBars({ data, unit = 'films', note, empty = 'No films match the current filters.' }: { data: { name: string; value: number; note?: string }[]; unit?: string; note?: string; empty?: string }) {
  const max = Math.max(1, ...data.map(d => d.value))
  if (data.length === 0) return <p style={{ color: 'var(--text-muted)' }}>{empty}</p>
  return (
    <ul style={{ display: 'grid', gap: 'var(--s-2)' }} aria-label={note}>
      {data.map(d => (
        <li key={d.name} className="grid items-center gap-3" style={{ gridTemplateColumns: 'minmax(7rem, 38%) 1fr auto' }}>
          <span className="truncate" title={d.name}>{d.name}</span>
          <span aria-hidden="true" style={{ height: '16px', background: 'var(--sunk)', borderRadius: '0 4px 4px 0' }}>
            <span style={{ display: 'block', height: '100%', width: `${(d.value / max) * 100}%`, background: MARK, borderRadius: '0 4px 4px 0', transition: 'width var(--t-reveal) var(--ease)' }} />
          </span>
          <span className="num" style={{ minWidth: '2.5rem', textAlign: 'right' }}>
            {d.value.toLocaleString()}<span className="sr-only"> {unit}</span>
            {d.note && <span style={{ color: 'var(--text-muted)', fontSize: 'var(--step--1)' }}> {d.note}</span>}
          </span>
        </li>
      ))}
    </ul>
  )
}


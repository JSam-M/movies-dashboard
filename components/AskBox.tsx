'use client'

import { useEffect, useRef, useState } from 'react'
import { useAsk } from '@/components/Shell'

const STARTERS = [
  'Something feel-good for tonight',
  'A slow-burn thriller',
  'A series to binge',
  'A miniseries I can finish in a weekend',
  'Hidden gems with high ratings',
  'Something to watch with family',
  'The best Malayalam films on the list',
  'A great Tamil thriller',
  'Under two hours and brilliant',
  'Something thought-provoking',
]

/** The home page's first thing: ask for a pick, answered only from the list. */
export default function AskBox({ films, series }: { films: number; series: number }) {
  const ask = useAsk()
  const [q, setQ] = useState('')
  const input = useRef<HTMLInputElement>(null)
  // Picked in the browser so they change each visit without upsetting the server render.
  const [starters, setStarters] = useState(STARTERS.slice(0, 4))
  useEffect(() => { setStarters([...STARTERS].sort(() => Math.random() - 0.5).slice(0, 4)) }, [])

  const submit = (e: React.FormEvent) => {
    e.preventDefault()
    if (!q.trim()) { input.current?.focus(); return }
    ask(q.trim()); setQ('')
  }

  return (
    <section aria-labelledby="ask-h" style={{ paddingTop: 'var(--s-8)' }}>
      <h1 id="ask-h" className="font-display" style={{ fontSize: 'var(--step-display)', lineHeight: 0.95, letterSpacing: '-0.01em' }}>
        What should I <em>watch?</em>
      </h1>
      <p className="measure num" style={{ fontSize: 'var(--step-1)', lineHeight: 1.5, color: 'var(--text-muted)', marginTop: 'var(--s-4)' }}>
        Ask for a mood, a language, or something like a film you loved. The answer comes only from the {films} films and {series} series I&apos;ve watched since 2019.
      </p>
      <form onSubmit={submit} role="search" aria-label="Ask for a recommendation" style={{ marginTop: 'var(--s-6)', maxWidth: '44rem' }}>
        <label htmlFor="ask" className="sr-only">What are you in the mood for?</label>
        <div className="flex gap-2">
          <input id="ask" ref={input} value={q} onChange={e => setQ(e.target.value)}
            className="field" type="text" enterKeyHint="send" autoComplete="off"
            placeholder="e.g. I loved Premam" style={{ minHeight: 56, fontSize: 'var(--step-1)' }} />
          <button type="submit" className="btn btn-primary flex-shrink-0" style={{ minHeight: 56, paddingInline: 'var(--s-6)' }}>Ask</button>
        </div>
        <ul className="flex flex-wrap" style={{ gap: 'var(--s-2)', marginTop: 'var(--s-4)' }} aria-label="Or start with one of these">
          {starters.map(s => (
            <li key={s}>
              <button type="button" className="btn" onClick={() => ask(s)}
                style={{ fontSize: 'var(--step--1)', fontWeight: 400, whiteSpace: 'normal', textAlign: 'left', paddingBlock: 'var(--s-2)', minHeight: 44 }}>{s}</button>
            </li>
          ))}
        </ul>
      </form>
    </section>
  )
}

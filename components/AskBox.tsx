'use client'

import { useEffect, useRef, useState } from 'react'
import { useAsk } from '@/components/ChatProvider'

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

/** The home page's ask form: answered only from the list, in the chat. */
export default function AskBox({ className = '', style }: { className?: string; style?: React.CSSProperties }) {
  const ask = useAsk()
  const [q, setQ] = useState('')
  const input = useRef<HTMLInputElement>(null)
  // Picked in the browser so they change each visit without upsetting the server render.
  const [starters, setStarters] = useState<string[]>([])
  useEffect(() => { setStarters([...STARTERS].sort(() => Math.random() - 0.5).slice(0, 5)) }, [])

  const submit = (e: React.FormEvent) => {
    e.preventDefault()
    if (!q.trim()) { input.current?.focus(); return }
    ask(q.trim()); setQ('')
  }

  return (
    <form onSubmit={submit} className={className} style={style} role="search" aria-label="Ask for a recommendation">
      <label htmlFor="ask" className="label">What are you in the mood for?</label>
      <div className="flex gap-2">
        <input id="ask" ref={input} value={q} onChange={e => setQ(e.target.value)}
          className="field" type="text" enterKeyHint="send" autoComplete="off" placeholder="e.g. a slow-burn thriller" />
        <button type="submit" className="btn btn-primary flex-shrink-0">Ask</button>
      </div>
      <div style={{ marginTop: 'var(--s-4)', minHeight: 100 }}>
        <p id="try-these" style={{ fontSize: 'var(--step--1)', color: 'var(--text-muted)', marginBottom: 'var(--s-2)' }}>Or start with one of these</p>
        <ul className="flex flex-wrap" style={{ gap: 'var(--s-2)' }} aria-labelledby="try-these">
          {starters.map(s => (
            <li key={s}>
              <button type="button" className="btn" onClick={() => ask(s)}
                style={{ fontSize: 'var(--step--1)', fontWeight: 400, whiteSpace: 'normal', textAlign: 'left', paddingBlock: 'var(--s-2)' }}>{s}</button>
            </li>
          ))}
        </ul>
      </div>
    </form>
  )
}

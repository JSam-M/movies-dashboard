'use client'

import { useState, useEffect, useRef } from 'react'

interface Props { onClose: () => void }

function FeedbackForm() {
  const [text, setText]     = useState('')
  const [status, setStatus] = useState<'idle'|'sending'|'done'|'error'>('idle')

  const submit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!text.trim() || status === 'sending') return
    setStatus('sending')
    try {
      const res = await fetch('/api/feedback', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ body: text.trim() }),
      })
      if (res.ok) { setText(''); setStatus('done') }
      else setStatus('error')
    } catch {
      setStatus('error')
    }
  }

  if (status === 'done') return (
    <div role="status">
      <p style={{ fontWeight: 600 }}>Thanks, that&apos;s been sent.</p>
      <button type="button" className="link" style={{ background: 'none', border: 0, font: 'inherit', marginTop: 'var(--s-2)', minHeight: '44px' }}
        onClick={() => setStatus('idle')}>Send another note</button>
    </div>
  )

  return (
    <form onSubmit={submit} noValidate>
      <label htmlFor="feedback" className="label">Share feedback</label>
      <textarea id="feedback" value={text} onChange={e => { setText(e.target.value); if (status === 'error') setStatus('idle') }}
        rows={3} className="field" style={{ resize: 'vertical' }}
        placeholder="A film or series that's missing, a bug, anything"
        aria-describedby={status === 'error' ? 'feedback-error' : undefined}
        aria-invalid={status === 'error' || undefined} />
      {status === 'error' && (
        <p id="feedback-error" role="alert" style={{ color: 'var(--danger)', fontSize: 'var(--step--1)', marginTop: 'var(--s-2)' }}>
          Error: your note didn&apos;t send. It&apos;s still here, so try again in a moment.
        </p>
      )}
      <button type="submit" className="btn" disabled={!text.trim() || status === 'sending'}
        style={{ marginTop: 'var(--s-3)', minWidth: '9rem' }}>
        {status === 'sending' ? 'Sending…' : 'Send feedback'}
      </button>
    </form>
  )
}

export default function AboutModal({ onClose }: Props) {
  const closeRef = useRef<HTMLButtonElement>(null)
  const onCloseRef = useRef(onClose)
  onCloseRef.current = onClose

  useEffect(() => {
    const previous = document.activeElement as HTMLElement | null
    closeRef.current?.focus()
    const handler = (e: KeyboardEvent) => e.key === 'Escape' && onCloseRef.current()
    document.addEventListener('keydown', handler)
    document.body.style.overflow = 'hidden'
    return () => {
      document.removeEventListener('keydown', handler)
      document.body.style.overflow = ''
      previous?.focus?.()
    }
  }, [])

  return (
    <div className="dialog-scrim fixed inset-0 z-[150] flex items-end sm:items-center justify-center p-4 sm:p-8 animate-fade-in" onClick={onClose}>
      <div role="dialog" aria-modal="true" aria-labelledby="about-title"
        className="dialog relative w-full animate-fade-up overflow-y-auto"
        style={{ maxWidth: '36rem', maxHeight: 'calc(100dvh - 32px)', padding: 'var(--s-7) var(--s-6) var(--s-6)' }}
        onClick={e => e.stopPropagation()}>
        <button ref={closeRef} type="button" onClick={onClose} className="icon-btn absolute" style={{ top: 'var(--s-2)', right: 'var(--s-2)' }} aria-label="Close">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" aria-hidden="true">
            <line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/>
          </svg>
        </button>

        <h2 id="about-title" className="font-display" style={{ fontSize: 'var(--step-4)', lineHeight: 1.05 }}>Why this exists</h2>

        <div className="measure" style={{ marginTop: 'var(--s-5)', fontSize: 'var(--step-1)', lineHeight: 1.55, display: 'grid', gap: 'var(--s-4)' }}>
          <p>
            I watch a lot of films. When people find out, the first thing they ask is, <em>&ldquo;can you share your list?&rdquo;</em> For years that list lived in a spreadsheet, with a second sheet for series. This is the spreadsheet, given a proper home.
          </p>
          <p>
            The second thing people ask is <em>&ldquo;what should I watch tonight?&rdquo;</em> The AI on this page knows every film and series here and can match your mood, your language, your taste. It only recommends what I&apos;ve actually watched.
          </p>
          <p>
            And the third reason: I was curious about my own habits. The stats page is just for me.
          </p>
        </div>

        <h3 className="font-display" style={{ fontSize: 'var(--step-2)', marginTop: 'var(--s-7)' }}>Privacy</h3>
        <p className="measure" style={{ marginTop: 'var(--s-2)', color: 'var(--text-muted)' }}>
          This site keeps lightweight, anonymous visit stats (pages viewed, device type and country) tied to a
          random ID that resets when you close your browser. No IP addresses are stored and no cookies are used.
          Chat messages are processed by Anthropic&apos;s Claude API to generate recommendations. Feedback you share
          below is posted as a public GitHub issue, so please don&apos;t include personal details.
        </p>

        <h3 className="font-display" style={{ fontSize: 'var(--step-2)', marginTop: 'var(--s-6)' }}>Credits</h3>
        <p className="measure" style={{ marginTop: 'var(--s-2)', color: 'var(--text-muted)' }}>
          Ratings are from IMDb. Synopses and posters come from{' '}
          <a href="https://www.themoviedb.org" className="link" target="_blank" rel="noopener noreferrer">The Movie Database (TMDB)</a>.
          This site uses the TMDB API but is not endorsed or certified by TMDB.
          Where-to-watch information is from{' '}
          <a href="https://www.justwatch.com" className="link" target="_blank" rel="noopener noreferrer">JustWatch</a>, through TMDB, for the
          country your connection is in; the country is not stored.
        </p>

        <div style={{ marginTop: 'var(--s-6)' }}>
          <FeedbackForm />
        </div>
      </div>
    </div>
  )
}

'use client'

import { useState, useRef, useEffect, useMemo } from 'react'
import Link from 'next/link'
import { filmHref, seriesHref } from '@/lib/slug'
import type { Movie } from '@/lib/movies'
import { heuristicRecommend } from '@/lib/heuristic'
import { track } from '@/lib/track'

interface DisambigOption { name: string; year: number; language: string }
interface Message { role: 'user' | 'assistant'; content: string; disambiguate?: DisambigOption[] }
interface Props { onClose: () => void; initialMessage?: string }

const QUICK_PROMPTS = [
  'I loved Parasite. What should I watch?',
  'The best Tamil films on the list',
  'Something feel-good for tonight',
  'A series to binge',
  'Hidden gems with high ratings',
  'Great films to watch with family',
]

/** Bold titles in a reply link to their pages when they're on the list. */
function formatMessage(text: string, links: Map<string, string>) {
  const parts = text.split(/(\*\*[^*]+\*\*)/g)
  return parts.map((p, i) => {
    if (p.startsWith('**') && p.endsWith('**')) {
      const title = p.slice(2, -2)
      const href = links.get(title.replace(/\s*\(\d{4}\)\s*$/, '').trim().toLowerCase())
      const strong = <strong className="font-display" style={{ fontWeight: 400, fontSize: '1.125em' }}>{title}</strong>
      return href ? <Link key={i} href={href} className="link">{strong}</Link> : <span key={i}>{strong}</span>
    }
    return <span key={i}>{p}</span>
  })
}

export default function ChatPanel({ onClose, initialMessage }: Props) {
  // The list, for the instant fallback answer and for linking titles in replies.
  const [movies, setMovies] = useState<Movie[]>([])
  const [seriesNames, setSeriesNames] = useState<string[]>([])
  const [listReady, setListReady] = useState(false)
  useEffect(() => {
    fetch('/api/movies').then(r => r.json()).then(({ movies: m, series }) => {
      setMovies(m ?? [])
      setSeriesNames(Array.from(new Set(((series ?? []) as { name: string }[]).map(v => v.name))))
    }).catch(() => {}).finally(() => setListReady(true))
  }, [])
  const links = useMemo(() => {
    const map = new Map<string, string>()
    seriesNames.forEach(n => map.set(n.toLowerCase(), seriesHref(n)))
    movies.forEach(m => { if (!map.has(m.name.toLowerCase())) map.set(m.name.toLowerCase(), filmHref(m.name, m.releaseYear)) })
    return map
  }, [movies, seriesNames])
  const pool = movies.length ? `${movies.length} films${seriesNames.length ? ` and ${seriesNames.length} series` : ''}` : 'everything on the list'
  const [messages, setMessages] = useState<Message[]>([
    {
      role: 'assistant',
      content: "Name a film or series you loved, a mood, a language or a genre, and I'll suggest something from the list.",
    },
  ])
  const [input, setInput]     = useState('')
  const [loading, setLoading] = useState(false)
  const bottomRef             = useRef<HTMLDivElement>(null)
  const inputRef              = useRef<HTMLInputElement>(null)

  useEffect(() => {
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    bottomRef.current?.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth' })
  }, [messages, loading])
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    document.addEventListener('keydown', onKey)
    return () => document.removeEventListener('keydown', onKey)
  }, [onClose])
  useEffect(() => { inputRef.current?.focus() }, [])
  useEffect(() => { track('chat_open') }, [])
  useEffect(() => {
    // Wait for the list, so the instant fallback answer has something to draw on.
    if (initialMessage && listReady && messages.length === 1) send(initialMessage)
  }, [initialMessage, listReady]) // eslint-disable-line react-hooks/exhaustive-deps

  const send = async (text?: string) => {
    const content = text || input.trim()
    if (!content || loading) return
    setInput('')

    track('chat_query')
    const userMsg: Message = { role: 'user', content }
    const newMessages = [...messages, userMsg]
    setMessages(newMessages)
    setLoading(true)

    try {
      // Try heuristic first (free, instant)
      const hResult = heuristicRecommend(content, movies)
      const needsApi = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ messages: newMessages.map(m => ({ role: m.role, content: m.content })) }),
      }).then(r => r.json())

      if (needsApi.disambiguate) {
        setMessages(prev => [...prev, { role: 'assistant', content: 'Did you mean:', disambiguate: needsApi.disambiguate }])
      } else if (needsApi.useHeuristic) {
        setMessages(prev => [...prev, { role: 'assistant', content: hResult }])
      } else if (needsApi.error === 'overloaded') {
        setMessages(prev => [...prev, { role: 'assistant', content: hResult }])
      } else {
        setMessages(prev => [...prev, { role: 'assistant', content: needsApi.message || 'That request didn\'t go through. Try asking again.' }])
      }
    } catch {
      // Network error — fall back to heuristic
      const fallback = heuristicRecommend(content, movies)
      setMessages(prev => [...prev, { role: 'assistant', content: fallback }])
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-end justify-end sm:p-6">
      <div className="dialog-scrim absolute inset-0 animate-fade-in" onClick={onClose} aria-hidden="true" />
      <div role="dialog" aria-modal="true" aria-labelledby="chat-title"
        className="dialog relative flex flex-col overflow-hidden w-full sm:w-[440px] animate-fade-up max-sm:rounded-b-none"
        style={{ height: 'min(85dvh, 700px)' }}>

        <div className="flex items-center gap-3" style={{ padding: 'var(--s-3) var(--s-2) var(--s-3) var(--s-5)', boxShadow: '0 1px 0 var(--line)' }}>
          <div className="min-w-0">
            <h2 id="chat-title" className="font-display" style={{ fontSize: 'var(--step-2)', lineHeight: 1.1 }}>Ask what to watch</h2>
            <p className="num" style={{ fontSize: 'var(--step--1)', color: 'var(--text-muted)' }}>{pool} to choose from</p>
          </div>
          <button type="button" onClick={onClose} className="icon-btn ml-auto" aria-label="Close">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" aria-hidden="true">
              <line x1="18" y1="6" x2="6" y2="18" /><line x1="6" y1="6" x2="18" y2="18" />
            </svg>
          </button>
        </div>

        <div className="flex-1 overflow-y-auto" style={{ padding: 'var(--s-5)' }} aria-live="polite">
          <div className="flex flex-col" style={{ gap: 'var(--s-5)' }}>
          {messages.map((m, i) => (
            <div key={i} className={m.role === 'user' ? 'self-end max-w-[85%]' : 'self-start max-w-full'}>
              <p className="sr-only">{m.role === 'user' ? 'You said:' : 'Reply:'}</p>
              {m.disambiguate ? (
                <div>
                  <p style={{ marginBottom: 'var(--s-3)' }}>Which one did you mean?</p>
                  <ul className="flex flex-col" style={{ gap: 'var(--s-2)' }}>
                    {m.disambiguate.map(opt => (
                      <li key={opt.name}>
                        <button type="button" className="btn w-full" style={{ justifyContent: 'space-between', fontWeight: 400 }}
                          onClick={() => send(`I liked "${opt.name}". Recommend similar films from the catalogue.`)}>
                          <span className="font-display" style={{ fontSize: 'var(--step-1)' }}>{opt.name}</span>
                          <span className="num" style={{ fontSize: 'var(--step--1)', color: 'var(--text-muted)' }}>{opt.year}, {opt.language}</span>
                        </button>
                      </li>
                    ))}
                    <li>
                      <button type="button" className="btn btn-quiet" onClick={() => inputRef.current?.focus()}>None of these</button>
                    </li>
                  </ul>
                </div>
              ) : (
                <div style={{
                  whiteSpace: 'pre-wrap', lineHeight: 1.5,
                  ...(m.role === 'user'
                    ? { background: 'var(--sunk)', padding: 'var(--s-3) var(--s-4)', borderRadius: 'var(--r-m)' }
                    : {}),
                }}>
                  {formatMessage(m.content, links)}
                </div>
              )}
            </div>
          ))}
          {loading && (
            <p role="status" style={{ color: 'var(--text-muted)' }}>Looking through the list…</p>
          )}
          {messages.length === 1 && (
            <div>
              <p id="chat-starters" style={{ fontSize: 'var(--step--1)', color: 'var(--text-muted)', marginBottom: 'var(--s-2)' }}>Or start with one of these</p>
              <ul className="flex flex-wrap" style={{ gap: 'var(--s-2)' }} aria-labelledby="chat-starters">
                {QUICK_PROMPTS.map(q => (
                  <li key={q}>
                    <button type="button" onClick={() => send(q)} className="btn" style={{ fontSize: 'var(--step--1)', fontWeight: 400, whiteSpace: 'normal', textAlign: 'left', paddingTop: 'var(--s-2)', paddingBottom: 'var(--s-2)' }}>
                      {q}
                    </button>
                  </li>
                ))}
              </ul>
            </div>
          )}
          <div ref={bottomRef} />
          </div>
        </div>

        <form onSubmit={e => { e.preventDefault(); send() }} style={{ padding: 'var(--s-3) var(--s-4) var(--s-4)', boxShadow: '0 -1px 0 var(--line)' }}>
          <label htmlFor="chat-input" className="sr-only">Your message</label>
          <div className="flex gap-2">
            <input
              id="chat-input"
              ref={inputRef}
              value={input}
              onChange={e => setInput(e.target.value)}
              className="field"
              autoComplete="off"
              enterKeyHint="send"
              placeholder="e.g. I loved Premam"
            />
            <button type="submit" disabled={!input.trim() || loading} className="btn btn-primary flex-shrink-0" style={{ minWidth: '6.5rem' }}>
              {loading ? 'Asking…' : 'Send'}
            </button>
          </div>
          <p style={{ fontSize: 'var(--step--1)', color: 'var(--text-muted)', marginTop: 'var(--s-2)' }}>
            Suggestions come only from films and series on this list.
          </p>
        </form>
      </div>
    </div>
  )
}

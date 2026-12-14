'use client'

import { useEffect, useState } from 'react'

interface Provider { name: string; logo: string | null; href?: string | null }
interface Answer {
  enabled: boolean
  country?: string
  link?: string | null
  stream?: Provider[]; free?: Provider[]; rent?: Provider[]; buy?: Provider[]
}

// Bump when /api/where's answer changes shape or content rules, so browsers don't reuse a saved older answer.
const VERSION = 2
const LOGO_BASE = 'https://image.tmdb.org/t/p/w92'
// Country names that read better with "the" in front.
const WITH_THE: Record<string, string> = { GB: 'the UK', US: 'the US', AE: 'the UAE', NL: 'the Netherlands', PH: 'the Philippines', CZ: 'the Czech Republic' }

function countryName(code: string) {
  if (WITH_THE[code]) return WITH_THE[code]
  try { return new Intl.DisplayNames(['en'], { type: 'region' }).of(code) ?? code } catch { return code }
}

const same = (a: Provider[], b: Provider[]) => a.length === b.length && a.every((p, i) => p.name === b[i].name)

/**
 * Where a title can be watched in the visitor's country (from their connection, country only).
 * Data from JustWatch via TMDB, which asks for the JustWatch credit shown under the list.
 */
export default function WhereToWatch({ kind, slug }: { kind: 'film' | 'series'; slug: string }) {
  const [answer, setAnswer] = useState<Answer | null>(null)

  useEffect(() => {
    let live = true
    setAnswer(null)
    fetch(`/api/where?${kind}=${encodeURIComponent(slug)}&v=${VERSION}`)
      .then(r => r.ok ? r.json() : { enabled: false })
      .then((a: Answer) => { if (live) setAnswer(a) })
      .catch(() => { if (live) setAnswer({ enabled: false }) })
    return () => { live = false }
  }, [kind, slug])

  if (!answer?.enabled || !answer.country) return null
  const where = countryName(answer.country)
  const { stream = [], free = [], rent = [], buy = [] } = answer
  const rows: [string, Provider[]][] = [['Stream', stream], ['Free', free]]
  if (rent.length && same(rent, buy)) rows.push(['Rent or buy', rent])
  else rows.push(['Rent', rent], ['Buy', buy])
  const shown = rows.filter(([, list]) => list.length > 0)

  return (
    <section aria-label={`Where to watch in ${where}`} style={{ marginTop: 'var(--s-6)' }}>
      <h2 style={{ fontSize: 'var(--step-0)', fontWeight: 600 }}>Where to watch in {where}</h2>
      {shown.length > 0 ? (
        <dl className="grid grid-cols-[auto_1fr] items-baseline gap-x-5 gap-y-3" style={{ marginTop: 'var(--s-3)' }}>
          {shown.map(([label, list]) => (
            <div key={label} className="contents">
              <dt style={{ color: 'var(--text-muted)' }}>{label}</dt>
              <dd className="flex flex-wrap gap-x-4 gap-y-2">
                {list.map(p => {
                  const inner = <>
                    {p.logo && <img src={`${LOGO_BASE}${p.logo}`} alt="" width={24} height={24} loading="lazy"
                      style={{ width: 24, height: 24, borderRadius: 'var(--r-s)', flex: 'none' }} />}
                    <span>{p.name}</span>
                  </>
                  return p.href ? (
                    <a key={p.name} href={p.href} target="_blank" rel="noopener noreferrer" className="provider-link inline-flex items-center gap-2"
                      aria-label={`${p.name}, opens in a new tab`}>{inner}</a>
                  ) : <span key={p.name} className="inline-flex items-center gap-2">{inner}</span>
                })}
              </dd>
            </div>
          ))}
        </dl>
      ) : (
        <p style={{ marginTop: 'var(--s-2)', color: 'var(--text-muted)' }}>Not available to stream, rent or buy here right now.</p>
      )}
      <p style={{ marginTop: 'var(--s-3)', fontSize: 'var(--step--1)', color: 'var(--text-muted)' }}>
        Streaming information from JustWatch.
        {answer.link && <> <a href={answer.link} className="link" target="_blank" rel="noopener noreferrer">See every option</a></>}
      </p>
    </section>
  )
}

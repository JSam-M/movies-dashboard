'use client'

import { useState, useEffect } from 'react'
import {
  ComposedChart, BarChart, Bar, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid,
} from 'recharts'
import AboutModal from '@/components/AboutModal'
import SiteNav from '@/components/SiteNav'
import SiteFooter from '@/components/SiteFooter'
import { Section, Panel, RankBars, MARK, AXIS, tt } from '@/components/Report'

interface AnalyticsData {
  warnings?: string[]
  totalViews: number
  uniqueVisitors: number
  returningVisitors: number
  chatOpens: number
  chatQueries: number
  dailyViews: { date: string; count: number }[]
  monthlyViews: { month: string; count: number }[]
  topPages: { path: string; count: number }[]
  last7: number
  prev7: number
  last30: number
  prev30: number
  dayHourHeatmap: { day: number; hour: number; count: number }[]
  peakDay: { date: string; count: number }
  avgDailyViews: number
  deviceBreakdown: { type: string; count: number }[]
  topCountries: { country: string; count: number }[]
  topReferrers: { source: string; count: number }[]
  sessionStats: { totalSessions: number; avgPages: number; bounceRate: number; avgSessionDuration: number }
  streaks: { current: number; longest: number; activeDaysThisMonth: number }
  newVsReturning: { week: string; new: number; returning: number }[]
  chatTrend: { week: string; opens: number; queries: number }[]
}

function fmtDate(s: string) {
  const parts = s.split('-').map(Number)
  if (parts.length !== 3) return s
  const [, m, d] = parts
  return `${['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][m-1]} ${d}`
}
function fmtDateLong(s: string) {
  const parts = s.split('-').map(Number)
  if (parts.length !== 3) return s
  const [y, m, d] = parts
  return `${['January','February','March','April','May','June','July','August','September','October','November','December'][m-1]} ${d}, ${y}`
}
function fmtHour(h: number) {
  if (h === 0) return '12am'
  if (h === 12) return '12pm'
  return h < 12 ? `${h}am` : `${h-12}pm`
}
function fmtMonth(s: string) {
  const [y, m] = s.split('-').map(Number)
  return `${['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][m-1]} '${String(y).slice(2)}`
}
function fmtWeek(s: string) {
  const parts = s.split('-').map(Number)
  if (parts.length !== 3) return s
  const [, m, d] = parts
  return `${['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][m-1]} ${d}`
}
function fmtDuration(s: number) {
  if (s < 60) return `${s}s`
  const m = Math.floor(s / 60), sec = s % 60
  return sec > 0 ? `${m}m ${sec}s` : `${m}m`
}

const SECOND = 'var(--field-line)'   // the one secondary series colour, always named in a legend

function countryName(code: string) {
  try { return new Intl.DisplayNames(['en'], { type: 'region' }).of(code.toUpperCase()) ?? code }
  catch { return code }
}

/** "Up 12% on the previous 7 days", in words rather than red/green arrows. */
function change(current: number, prev: number, span: string) {
  if (prev === 0) return current > 0 ? `No visits in the ${span} before` : `No change on the ${span} before`
  const pct = Math.round((current - prev) / prev * 100)
  if (pct === 0) return `Same as the ${span} before`
  return `${pct > 0 ? 'Up' : 'Down'} ${Math.abs(pct)}% on the ${span} before`
}

function Legend({ items }: { items: { label: string; swatch: React.ReactNode }[] }) {
  return (
    <ul className="flex flex-wrap" style={{ gap: 'var(--s-4)', fontSize: 'var(--step--1)', color: 'var(--text-muted)', marginBottom: 'var(--s-3)' }}>
      {items.map(i => <li key={i.label} className="flex items-center" style={{ gap: 'var(--s-2)' }}>{i.swatch}{i.label}</li>)}
    </ul>
  )
}
const box = (c: string) => <span aria-hidden="true" style={{ width: 12, height: 12, borderRadius: 2, background: c, display: 'inline-block' }} />
const rule = (c: string) => <span aria-hidden="true" style={{ width: 20, height: 2, background: c, display: 'inline-block' }} />

function Empty({ children = 'Nothing recorded yet.' }: { children?: React.ReactNode }) {
  return <p style={{ color: 'var(--text-muted)' }}>{children}</p>
}

function DayHourHeatmap({ data }: { data: { day: number; hour: number; count: number }[] }) {
  const max = Math.max(...data.map(d => d.count), 1)
  const DOW = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat']
  const cols = '3rem repeat(24, minmax(0, 1fr))'
  return (
    <div style={{ overflowX: 'auto' }}>
      <div style={{ minWidth: '640px', fontSize: 'var(--step--1)', color: 'var(--text-muted)' }} role="img"
        aria-label="Page views by day of week and hour of day, UTC. Darker cells had more views.">
        <div className="grid" style={{ gridTemplateColumns: cols, gap: '2px', marginBottom: 'var(--s-1)' }}>
          <span />
          {Array.from({ length: 24 }, (_, h) => (
            <span key={h} className="num" style={{ whiteSpace: 'nowrap' }}>{h % 6 === 0 ? fmtHour(h) : ''}</span>
          ))}
        </div>
        {DOW.map((label, day) => {
          const row = data.filter(d => d.day === day).sort((a, b) => a.hour - b.hour)
          return (
            <div key={day} className="grid" style={{ gridTemplateColumns: cols, gap: '2px', marginBottom: '2px' }}>
              <span className="flex items-center">{label}</span>
              {row.map(d => (
                <span key={d.hour} title={`${label} ${fmtHour(d.hour)}: ${d.count} views`}
                  style={{ height: 24, borderRadius: 2, background: d.count === 0 ? 'var(--sunk)' : MARK, opacity: d.count === 0 ? 1 : 0.15 + (d.count / max) * 0.85 }} />
              ))}
            </div>
          )
        })}
        <div className="flex items-center justify-end" style={{ gap: 'var(--s-2)', marginTop: 'var(--s-3)' }}>
          <span>Fewer</span>
          {[0.15, 0.4, 0.65, 1].map(o => <span key={o} aria-hidden="true" style={{ width: 14, height: 14, borderRadius: 2, background: MARK, opacity: o }} />)}
          <span>More</span>
        </div>
      </div>
    </div>
  )
}

export default function AnalyticsPage() {
  const [password, setPassword]   = useState('')
  const [authed, setAuthed]       = useState(false)
  const [error, setError]         = useState('')
  const [data, setData]           = useState<AnalyticsData | null>(null)
  const [loading, setLoading]     = useState(false)
  const [checkingSaved, setCheckingSaved] = useState(true)
  const [aboutOpen, setAboutOpen] = useState(false)

  useEffect(() => {
    const saved = sessionStorage.getItem('analytics_pw')
    if (saved) tryFetch(saved).finally(() => setCheckingSaved(false))
    else setCheckingSaved(false)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  async function tryFetch(pw: string) {
    setLoading(true); setError('')
    try {
      const res = await fetch('/api/analytics', { headers: { 'x-analytics-password': pw } })
      if (res.status === 401) { setError('That password is not right.'); sessionStorage.removeItem('analytics_pw'); return }
      const json = await res.json().catch(() => ({}))
      if (!res.ok) { setError(json.error || `The analytics request failed (${res.status}).`); return }
      sessionStorage.setItem('analytics_pw', pw)
      setData(json); setAuthed(true)
    } catch {
      setError('Could not reach the server. Check your connection and try again.')
    } finally {
      setLoading(false)
    }
  }

  const shell = (children: React.ReactNode) => (
    <div className="min-h-screen flex flex-col">
      <SiteNav onAbout={() => setAboutOpen(true)} />
      <main className="flex-1">
        <div className="max-w-[1200px] mx-auto px-4 sm:px-8" style={{ paddingTop: 'var(--s-8)' }}>{children}</div>
      </main>
      <SiteFooter note="Site analytics, private to the owner." />
      {aboutOpen && <AboutModal onClose={() => setAboutOpen(false)} />}
    </div>
  )

  if (checkingSaved) return (
    <div className="min-h-screen flex items-center justify-center" role="status">
      <p className="font-display" style={{ fontSize: 'var(--step-2)', color: 'var(--text-muted)' }}>Counting the visits…</p>
    </div>
  )

  if (!authed || !data) return shell(
    <div style={{ paddingBottom: 'var(--s-8)' }}>
      <h1 className="font-display" style={{ fontSize: 'clamp(2.75rem, 7vw, 5rem)', lineHeight: 1 }}>Analytics</h1>
      <p className="measure" style={{ fontSize: 'var(--step-1)', color: 'var(--text-muted)', marginTop: 'var(--s-3)' }}>
        Who visits the site and what they do there. Private to the owner.
      </p>
      <form onSubmit={e => { e.preventDefault(); tryFetch(password) }} style={{ marginTop: 'var(--s-7)', maxWidth: '24rem' }}>
        <label htmlFor="analytics-pw" className="label">Password</label>
        <input id="analytics-pw" type="password" value={password} onChange={e => setPassword(e.target.value)}
          className="field" autoComplete="current-password" autoFocus
          aria-invalid={error ? true : undefined} aria-describedby={error ? 'analytics-error' : undefined} />
        {error && <p id="analytics-error" role="alert" style={{ color: 'var(--danger)', marginTop: 'var(--s-2)' }}>{error}</p>}
        <button type="submit" className="btn btn-primary" disabled={loading} style={{ marginTop: 'var(--s-4)' }}>
          {loading ? 'Checking…' : 'Open analytics'}
        </button>
      </form>
    </div>
  )

  const returnRate = data.uniqueVisitors > 0 ? Math.round(data.returningVisitors / data.uniqueVisitors * 100) : 0
  const chatRate   = data.totalViews > 0 ? (data.chatOpens / data.totalViews * 100).toFixed(1) : '0'
  const qps        = data.chatOpens > 0 ? (data.chatQueries / data.chatOpens).toFixed(1) : '0'
  const hasPeak    = data.peakDay.count > 0 && data.peakDay.date !== '—'

  const withRolling = data.dailyViews.map((d, i) => {
    const w = data.dailyViews.slice(Math.max(0, i - 6), i + 1)
    return { ...d, avg: Math.round(w.reduce((s, x) => s + x.count, 0) / w.length * 10) / 10 }
  })
  const tickEvery = Math.max(1, Math.floor(withRolling.length / 6))

  const lead = [
    { value: data.totalViews.toLocaleString(), label: 'page views, all time', href: '#section-traffic' },
    { value: data.uniqueVisitors.toLocaleString(), label: `visitors, ${returnRate}% of them came back`, href: '#section-audience' },
    { value: data.chatQueries.toLocaleString(), label: 'questions asked in chat', href: '#section-chat' },
  ]
  const ledger = [
    { label: 'Last 7 days', value: `${data.last7.toLocaleString()} views`, sub: change(data.last7, data.prev7, '7 days') },
    { label: 'Last 30 days', value: `${data.last30.toLocaleString()} views`, sub: change(data.last30, data.prev30, '30 days') },
    { label: 'Visits', value: `${data.sessionStats.totalSessions.toLocaleString()}, ${data.sessionStats.avgPages} pages each` },
    { label: 'Left after one page', value: `${data.sessionStats.bounceRate}%` },
    ...(data.sessionStats.avgSessionDuration > 0 ? [{ label: 'Average visit', value: fmtDuration(data.sessionStats.avgSessionDuration) }] : []),
    { label: 'Busiest day', value: hasPeak ? `${fmtDateLong(data.peakDay.date)}, ${data.peakDay.count} views` : 'None yet' },
  ]
  const deviceTotal = data.deviceBreakdown.reduce((s, d) => s + d.count, 0) || 1

  return shell(
    <>
      <header>
        <h1 className="font-display" style={{ fontSize: 'clamp(2.75rem, 7vw, 5rem)', lineHeight: 1 }}>Analytics</h1>
        <p className="measure" style={{ fontSize: 'var(--step-1)', color: 'var(--text-muted)', marginTop: 'var(--s-3)' }}>
          Who visits the site and what they do there. Times are in UTC.
        </p>
      </header>

      {data.warnings && data.warnings.length > 0 && (
        <div role="alert" style={{ border: '1px solid var(--danger)', borderRadius: 'var(--r-m)', padding: 'var(--s-4)', marginTop: 'var(--s-6)' }}>
          <p style={{ fontWeight: 600 }}>These numbers may be wrong</p>
          {data.warnings.map(w => <p key={w} className="measure" style={{ marginTop: 'var(--s-1)' }}>{w}</p>)}
        </div>
      )}

      <section aria-label="At a glance" className="grid grid-cols-1 lg:grid-cols-12 gap-x-12 gap-y-8" style={{ marginTop: 'var(--s-7)' }}>
        <ul className="lg:col-span-7 grid sm:grid-cols-3 gap-6 content-start">
          {lead.map(f => (
            <li key={f.label}>
              <a href={f.href} className="block no-underline" style={{ color: 'inherit' }}>
                <span className="block font-display num" style={{ fontSize: 'clamp(3rem, 6vw, 4.5rem)', lineHeight: 1 }}>{f.value}</span>
                <span className="block" style={{ color: 'var(--text-muted)', marginTop: 'var(--s-2)' }}>{f.label}</span>
              </a>
            </li>
          ))}
        </ul>
        <dl className="lg:col-span-5 ledger" style={{ borderTop: '1px solid var(--text)' }}>
          {ledger.map(r => (
            <div key={r.label} className="flex items-baseline justify-between gap-4" style={{ padding: 'var(--s-3) 0' }}>
              <dt style={{ color: 'var(--text-muted)' }}>{r.label}</dt>
              <dd className="num text-right">
                {r.value}
                {'sub' in r && r.sub && <span className="block" style={{ fontSize: 'var(--step--1)', color: 'var(--text-muted)' }}>{r.sub}</span>}
              </dd>
            </div>
          ))}
        </dl>
      </section>

      <Section title="Traffic" id="section-traffic">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          <Panel title={`Views per day, last ${withRolling.length} days`} className="lg:col-span-8">
            {withRolling.length === 0 ? <Empty /> : <>
              <Legend items={[{ label: 'Views that day', swatch: box(SECOND) }, { label: '7-day average', swatch: rule('var(--text)') }]} />
              <ResponsiveContainer width="100%" height={240}>
                <ComposedChart data={withRolling} margin={{ left: 0, right: 8, top: 8, bottom: 0 }}>
                  <CartesianGrid vertical={false} stroke="var(--line)" />
                  <XAxis dataKey="date" {...AXIS} interval={tickEvery} tickFormatter={fmtDate} />
                  <YAxis {...AXIS} allowDecimals={false} width={44} />
                  <Tooltip {...tt} labelFormatter={fmtDateLong} formatter={(v: number, n: string) => [v, n === 'count' ? 'Views' : '7-day average']} />
                  <Bar dataKey="count" name="count" fill={SECOND} radius={[2, 2, 0, 0]} />
                  <Line type="monotone" dataKey="avg" name="avg" stroke="var(--text)" strokeWidth={2} dot={false} />
                </ComposedChart>
              </ResponsiveContainer>
            </>}
          </Panel>
          <Panel title="Views per month" className="lg:col-span-4">
            {data.monthlyViews.length === 0 ? <Empty /> : (
              <div className="flex-1" style={{ minHeight: 240 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={data.monthlyViews} margin={{ left: 0, right: 8, top: 8, bottom: 0 }}>
                    <CartesianGrid vertical={false} stroke="var(--line)" />
                    <XAxis dataKey="month" {...AXIS} tickFormatter={fmtMonth} interval="preserveStartEnd" />
                    <YAxis {...AXIS} allowDecimals={false} width={44} />
                    <Tooltip {...tt} labelFormatter={fmtMonth} formatter={(v: number) => [v, 'Views']} />
                    <Bar dataKey="count" name="Views" fill={MARK} radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}
          </Panel>
        </div>
      </Section>

      <Section title="Who visits" id="section-audience">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <Panel title="New and returning visitors per week">
            {data.newVsReturning.length === 0 ? <Empty /> : <>
              <Legend items={[{ label: 'New', swatch: box(MARK) }, { label: 'Returning', swatch: box(SECOND) }]} />
              <div className="flex-1" style={{ minHeight: 200 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={data.newVsReturning} margin={{ left: 0, right: 8, top: 8, bottom: 0 }}>
                    <CartesianGrid vertical={false} stroke="var(--line)" />
                    <XAxis dataKey="week" {...AXIS} tickFormatter={fmtWeek} interval="preserveStartEnd" />
                    <YAxis {...AXIS} allowDecimals={false} width={44} />
                    <Tooltip {...tt} labelFormatter={(w: string) => `Week of ${fmtWeek(w)}`} formatter={(v: number, n: string) => [v, n === 'new' ? 'New' : 'Returning']} />
                    <Bar dataKey="new" name="new" stackId="a" fill={MARK} stroke="var(--surface)" strokeWidth={1} />
                    <Bar dataKey="returning" name="returning" stackId="a" fill={SECOND} stroke="var(--surface)" strokeWidth={1} radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </>}
          </Panel>
          <Panel title="Devices">
            <RankBars unit="views" note="Views by device" empty="Nothing recorded yet."
              data={data.deviceBreakdown.filter(d => d.type !== 'unknown' || data.deviceBreakdown.length === 1).map(d => ({
                name: d.type.charAt(0).toUpperCase() + d.type.slice(1), value: d.count, note: `(${Math.round(d.count / deviceTotal * 100)}%)`,
              }))} />
          </Panel>
          <Panel title="Countries">
            <RankBars unit="views" note="Views by country" empty="Nothing recorded yet."
              data={data.topCountries.map(c => ({ name: countryName(c.country), value: c.count }))} />
          </Panel>
          <Panel title="Where they came from">
            <RankBars unit="views" note="Views by referring site" empty="Nothing recorded yet."
              data={data.topReferrers.map(r => ({ name: r.source, value: r.count }))} />
            <p style={{ fontSize: 'var(--step--1)', color: 'var(--text-muted)', marginTop: 'var(--s-4)' }}>
              Direct means the visit had no referring site.
            </p>
          </Panel>
        </div>
      </Section>

      <Section title="When they visit" id="section-when" intro="Views by day of the week and hour of the day. Darker cells had more views.">
        <Panel title="Views by day and hour, UTC"><DayHourHeatmap data={data.dayHourHeatmap} /></Panel>
      </Section>

      <Section title="Chat" id="section-chat">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <Panel title="From page view to question">
            <RankBars unit="" note="Chat funnel" empty="Nothing recorded yet."
              data={[
                { name: 'Page views', value: data.totalViews },
                { name: 'Chat opened', value: data.chatOpens, note: `(${chatRate}%)` },
                { name: 'Questions asked', value: data.chatQueries },
              ]} />
            <p style={{ color: 'var(--text-muted)', marginTop: 'var(--s-4)' }}>
              <span className="num">{qps}</span> questions per chat opened.
            </p>
          </Panel>
          <Panel title="Chats per week">
            {data.chatTrend.length === 0 ? <Empty /> : <>
              <Legend items={[{ label: 'Chats opened', swatch: box(SECOND) }, { label: 'Questions asked', swatch: box(MARK) }]} />
              <div className="flex-1" style={{ minHeight: 200 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={data.chatTrend} margin={{ left: 0, right: 8, top: 8, bottom: 0 }}>
                    <CartesianGrid vertical={false} stroke="var(--line)" />
                    <XAxis dataKey="week" {...AXIS} tickFormatter={fmtWeek} interval="preserveStartEnd" />
                    <YAxis {...AXIS} allowDecimals={false} width={44} />
                    <Tooltip {...tt} labelFormatter={(w: string) => `Week of ${fmtWeek(w)}`} formatter={(v: number, n: string) => [v, n === 'opens' ? 'Chats opened' : 'Questions asked']} />
                    <Bar dataKey="opens" name="opens" fill={SECOND} radius={[2, 2, 0, 0]} />
                    <Bar dataKey="queries" name="queries" fill={MARK} radius={[2, 2, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </>}
          </Panel>
        </div>
      </Section>

      <Section title="Pages" id="section-pages">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <Panel title="Most viewed pages">
            <RankBars unit="views" note="Views by page" empty="Nothing recorded yet."
              data={data.topPages.map(p => ({ name: p.path, value: p.count, note: data.totalViews > 0 ? `(${Math.round(p.count / data.totalViews * 100)}%)` : undefined }))} />
          </Panel>
          <Panel title="Streaks">
            <dl className="ledger">
              {[
                ['Days in a row with visits, now', data.streaks.current],
                ['Longest run of days with visits', data.streaks.longest],
                ['Days with visits this month', data.streaks.activeDaysThisMonth],
              ].map(([k, v]) => (
                <div key={k} className="flex items-baseline justify-between gap-4" style={{ padding: 'var(--s-3) 0' }}>
                  <dt style={{ color: 'var(--text-muted)' }}>{k}</dt>
                  <dd className="num">{v}</dd>
                </div>
              ))}
            </dl>
          </Panel>
        </div>
      </Section>
    </>
  )
}

import Link from 'next/link'
import Shell from '@/components/Shell'
import PosterGrid from '@/components/PosterGrid'
import { getFilms, getShows, getRecent, getStatsData, postersEnabled } from '@/lib/catalog'
import { dayLabel, hours } from '@/lib/format'

// Read at build time: a new log entry is a push, and a push redeploys.
export default function Home() {
  const films = getFilms(), shows = getShows()
  const recent = getRecent(12)
  const { filmViews, seriesViews } = getStatsData()
  const screenHours = hours(filmViews.reduce((n, v) => n + v.mins, 0) + seriesViews.filter(v => !v.inProgress).reduce((n, v) => n + v.mins, 0))
  const thisYear = new Date().getFullYear()

  const doors = [
    { href: '/films', title: 'Films', line: `All ${films.length}, with ratings. Search, filter and sort.` },
    { href: '/series', title: 'Series', line: `All ${shows.length}, season by season.` },
    { href: '/stats', title: 'Stats', line: `${thisYear} in review, and every year since 2019.` },
  ]

  return (
    <Shell footerNote={`${films.length} films and ${shows.length} series logged since 2019.`}>
      <div className="max-w-[1200px] mx-auto px-4 sm:px-8">
        <header style={{ paddingTop: 'var(--s-8)' }}>
          <h1 className="font-display" style={{ fontSize: 'var(--step-display)', lineHeight: 0.95, letterSpacing: '-0.01em' }}>
            A life on <em>screen</em>
          </h1>
          <p className="measure num" style={{ fontSize: 'var(--step-1)', lineHeight: 1.5, color: 'var(--text-muted)', marginTop: 'var(--s-5)' }}>
            {films.length} films and {shows.length} series since 2019, about {screenHours.toLocaleString()} hours in all, every one logged.
          </p>
        </header>

        <section aria-labelledby="lately-h" style={{ marginTop: 'var(--s-8)' }}>
          <h2 id="lately-h" className="font-display" style={{ fontSize: 'var(--step-4)', lineHeight: 1.1, marginBottom: 'var(--s-5)' }}>Lately</h2>
          <PosterGrid postersOn={postersEnabled()} items={recent.map(r => ({
            href: `/${r.item.kind === 'film' ? 'films' : 'series'}/${r.item.slug}`,
            title: r.item.title, poster: r.item.poster, posterKey: r.item.posterKey,
            sub: `${r.note}, ${dayLabel(r.date, { year: !r.date.startsWith(String(thisYear)) })}`,
          }))} />
        </section>

        <nav aria-label="Browse" className="grid grid-cols-1 md:grid-cols-3 gap-4" style={{ marginTop: 'var(--s-9)' }}>
          {doors.map(d => (
            <Link key={d.href} href={d.href} className="door panel block no-underline" style={{ padding: 'var(--s-6)', color: 'inherit' }}>
              <span className="door-title block font-display" style={{ fontSize: 'var(--step-4)', lineHeight: 1.1 }}>
                {d.title} <span aria-hidden="true">→</span>
              </span>
              <span className="block num" style={{ color: 'var(--text-muted)', marginTop: 'var(--s-2)' }}>{d.line}</span>
            </Link>
          ))}
        </nav>
      </div>
    </Shell>
  )
}

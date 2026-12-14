import Link from 'next/link'
import Shell from '@/components/Shell'
import AskBox from '@/components/AskBox'
import RecentStrip from '@/components/RecentStrip'
import TodaysPicks, { type Pick } from '@/components/TodaysPicks'
import TitleRows from '@/components/TitleRows'
import HolidayShelf from '@/components/HolidayShelf'
import Snow from '@/components/Snow'
import { getFilms, getHolidayFilms, getShows, getRecent, getShelves, postersEnabled, type LibItem, type Film, type Show } from '@/lib/catalog'
import { listOf } from '@/lib/format'
import { airedLabel } from '@/lib/seriesFormat'

const href = (i: { kind: 'film' | 'series'; slug: string }) => `/${i.kind === 'film' ? 'films' : 'series'}/${i.slug}`
const clip = (s: string, n = 280) => s.length > n ? `${s.slice(0, s.lastIndexOf(' ', n))}…` : s

const filmMeta = (f: Film) =>
  [f.releaseYear || '', listOf(f.director)[0], f.language, f.runtimeMins ? `${f.runtimeMins} min` : ''].filter(Boolean).join(', ') +
  (f.times >= 2 ? `. Watched ${f.times} times` : '')
const showMeta = (s: Show) =>
  [airedLabel(s), s.network, s.seasonCount ? `${s.seasonCount} ${s.seasonCount === 1 ? 'season' : 'seasons'}` : ''].filter(Boolean).join(', ')
const itemMeta = (i: LibItem) =>
  [i.year || '', i.people.split(',')[0].trim(), i.language, i.length].filter(Boolean).join(', ') +
  (i.times >= 2 ? `. Watched ${i.times} times` : '')

// Read at build time: a new log entry is a push, and a push redeploys.
export default function Home() {
  const films = getFilms(), shows = getShows()
  const postersOn = postersEnabled()
  const recent = getRecent(5)
  const shelves = getShelves()
  const shelf = (id: string) => shelves.find(s => s.id === id)
  const columns = ['again', 'series', 'short'].map(shelf).filter(Boolean) as NonNullable<ReturnType<typeof shelf>>[]
  const languages = shelves.filter(s => s.id.startsWith('lang-'))
  const holiday = getHolidayFilms().map(f => ({ href: href(f), title: f.name, sub: [f.releaseYear || '', f.rating > 0 ? `IMDb ${f.rating.toFixed(1)}` : ''].filter(Boolean).join(', '), posterKey: f.posterKey }))

  const pool: Pick[] = [
    ...films.filter(f => f.rating >= 7.5 && f.overview).map(f => ({
      href: href(f), title: f.name, kind: 'film' as const, genre: listOf(f.genre)[0] ?? 'Film', rating: f.rating,
      meta: filmMeta(f), overview: clip(f.overview), posterKey: f.posterKey,
    })),
    ...shows.filter(s => s.rating >= 7.5 && s.overview).map(s => ({
      href: href(s), title: s.name, kind: 'series' as const, genre: listOf(s.genre)[0] ?? 'Series', rating: s.rating,
      meta: showMeta(s), overview: clip(s.overview), poster: s.posterPath,
    })),
  ]

  return (
    <Shell askInPage footerNote={`${films.length} films and ${shows.length} series logged since 2019.`}>
      {/* HERO */}
      <section className="relative">
      <Snow />
      <div className="relative max-w-[1200px] mx-auto px-4 sm:px-8" style={{ paddingTop: 'var(--s-8)', paddingBottom: 'var(--s-8)' }}>
        <h1 className="font-display" style={{ fontSize: 'var(--step-display)', lineHeight: 0.95, letterSpacing: '-0.01em' }}>
          A life on <em>screen</em>
        </h1>
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-x-8" style={{ marginTop: 'var(--s-6)' }}>
          <p className="lg:col-span-5 measure num" style={{ fontSize: 'var(--step-1)', lineHeight: 1.5, color: 'var(--text-muted)' }}>
            {films.length} films and {shows.length} series watched since 2019, each one logged. Ask for tonight&apos;s pick and the answer comes only from this list.
          </p>
          <AskBox className="lg:col-span-7 lg:row-span-2" style={{ marginTop: 'var(--s-5)' }} />
          <RecentStrip postersOn={postersOn} className="lg:col-span-5 lg:col-start-1 lg:row-start-2 lg:self-end" style={{ marginTop: 'var(--s-7)' }}
            items={recent.map(r => ({ href: href(r.item), title: r.item.title, poster: r.item.poster, posterKey: r.item.posterKey }))} />
        </div>
      </div>
      </section>

      {/* DECEMBER TO 6 JANUARY ONLY */}
      <HolidayShelf items={holiday} postersOn={postersOn} />

      {/* TODAY'S PICKS */}
      <section aria-labelledby="picks-heading" style={{ background: 'var(--surface)' }}>
        <div className="max-w-[1200px] mx-auto px-4 sm:px-8" style={{ paddingTop: 'var(--s-8)', paddingBottom: 'var(--s-8)' }}>
          <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1" style={{ marginBottom: 'var(--s-6)' }}>
            <h2 id="picks-heading" className="font-display" style={{ fontSize: 'var(--step-4)', lineHeight: 1.1 }}>Today&apos;s picks</h2>
            <p style={{ color: 'var(--text-muted)' }}>Five films and a series rated 7.5 or higher, drawn fresh each day.</p>
          </div>
          <TodaysPicks pool={pool} postersOn={postersOn} />
        </div>
      </section>

      {/* BROWSE */}
      <section aria-labelledby="browse-heading" className="max-w-[1200px] mx-auto px-4 sm:px-8" style={{ paddingTop: 'var(--s-8)' }}>
        <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1" style={{ marginBottom: 'var(--s-6)' }}>
          <h2 id="browse-heading" className="font-display" style={{ fontSize: 'var(--step-4)', lineHeight: 1.1 }}>Where to start</h2>
          <p className="num" style={{ color: 'var(--text-muted)' }}>
            Or browse <Link href="/films" className="link">every film</Link> and <Link href="/series" className="link">every series</Link>.
          </p>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-x-10 gap-y-10">
          {columns.map(s => (
            <div key={s.id}>
              <h3 className="font-display" style={{ fontSize: 'var(--step-2)', lineHeight: 1.15 }}>{s.title}</h3>
              <p style={{ color: 'var(--text-muted)', marginTop: 'var(--s-1)', marginBottom: 'var(--s-3)' }}>{s.note}</p>
              <div style={{ borderTop: '1px solid var(--text)' }}>
                <TitleRows size="small" label={s.title} postersOn={postersOn}
                  items={s.items.slice(0, 5).map(i => ({ href: href(i), title: i.title, meta: itemMeta(i), rating: i.rating, poster: i.poster, posterKey: i.posterKey }))} />
              </div>
              {s.all && <p style={{ marginTop: 'var(--s-3)' }}><Link href={s.all} className="link">See all</Link></p>}
            </div>
          ))}
        </div>
        {languages.length > 0 && (
          <p className="measure" style={{ marginTop: 'var(--s-8)', fontSize: 'var(--step-1)' }}>
            The best in{' '}
            {languages.map((l, n) => (
              <span key={l.id}>
                {n > 0 && (n === languages.length - 1 ? ' and ' : ', ')}
                <Link href={l.all!} className="link">{l.title.replace('Best in ', '')}</Link>
              </span>
            ))}.
          </p>
        )}
      </section>
    </Shell>
  )
}

import Link from 'next/link'
import Shell from '@/components/Shell'
import AskBox from '@/components/AskBox'
import PosterRow from '@/components/PosterRow'
import { getFilms, getShows, getRecent, getShelves, postersEnabled, type LibItem } from '@/lib/catalog'
import { monthLabel } from '@/lib/format'

const href = (i: LibItem) => `/${i.kind === 'film' ? 'films' : 'series'}/${i.slug}`
const sub = (i: LibItem) => [i.year || '', i.rating > 0 ? `IMDb ${i.rating.toFixed(1)}` : '', i.times >= 3 && i.kind === 'film' ? `watched ${i.times} times` : ''].filter(Boolean).join(', ')

function Shelf({ id, title, note, all, children }: { id: string; title: string; note: string; all?: string; children: React.ReactNode }) {
  return (
    <section aria-labelledby={`${id}-h`} style={{ marginTop: 'var(--s-8)' }}>
      <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1" style={{ marginBottom: 'var(--s-4)' }}>
        <div>
          <h2 id={`${id}-h`} className="font-display" style={{ fontSize: 'var(--step-3)', lineHeight: 1.1 }}>{title}</h2>
          <p style={{ color: 'var(--text-muted)', marginTop: 'var(--s-1)' }}>{note}</p>
        </div>
        {all && <Link href={all} className="link" style={{ display: 'inline-flex', alignItems: 'center', minHeight: 44 }}>See all</Link>}
      </div>
      {children}
    </section>
  )
}

// Read at build time: a new log entry is a push, and a push redeploys.
export default function Home() {
  const films = getFilms(), shows = getShows()
  const postersOn = postersEnabled()
  const thisYear = String(new Date().getFullYear())
  const recent = getRecent(12)

  return (
    <Shell askInPage footerNote={`${films.length} films and ${shows.length} series logged since 2019.`}>
      <div className="max-w-[1200px] mx-auto px-4 sm:px-8">
        <AskBox films={films.length} series={shows.length} />

        <p style={{ marginTop: 'var(--s-8)', color: 'var(--text-muted)' }} className="measure">
          Or browse. Every title here is one I&apos;ve watched; ratings are IMDb&apos;s.
        </p>
        {getShelves().map(s => (
          <Shelf key={s.id} id={s.id} title={s.title} note={s.note} all={s.all}>
            <PosterRow label={s.title} postersOn={postersOn}
              items={s.items.map(i => ({ href: href(i), title: i.title, sub: sub(i), poster: i.poster, posterKey: i.posterKey }))} />
          </Shelf>
        ))}

        <Shelf id="recent" title="Just watched" note="The latest additions, films and series." all="/films">
          <PosterRow label="Just watched" postersOn={postersOn} items={recent.map(r => ({
            href: href(r.item), title: r.item.title, poster: r.item.poster, posterKey: r.item.posterKey,
            sub: `${r.note}, ${monthLabel(r.date, { short: true, year: !r.date.startsWith(thisYear) })}`,
          }))} />
        </Shelf>
      </div>
    </Shell>
  )
}

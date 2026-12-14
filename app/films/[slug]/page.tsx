import type { Metadata } from 'next'
import { notFound } from 'next/navigation'
import Shell from '@/components/Shell'
import TitleHeader from '@/components/TitleHeader'
import FilmPoster from '@/components/FilmPoster'
import TitleRows from '@/components/TitleRows'
import AskMore from '@/components/AskMore'
import { getFilm, getFilms, getShows, postersEnabled, type Film } from '@/lib/catalog'
import { monthLabel, listOf } from '@/lib/format'

export const dynamicParams = false
export const generateStaticParams = () => getFilms().map(f => ({ slug: f.slug }))

export function generateMetadata({ params }: { params: { slug: string } }): Metadata {
  const f = getFilm(params.slug)
  return f ? { title: `${f.name} (${f.releaseYear})`, description: f.overview.slice(0, 160) } : {}
}

/** Watch dates as months (newest first) with how many times in each. The day is never shown. */
function byMonth(dates: string[]): [string, number][] {
  const m = new Map<string, number>()
  dates.forEach(d => m.set(d.slice(0, 7), (m.get(d.slice(0, 7)) ?? 0) + 1))
  return [...m.entries()]
}

/** Films by the same director first, then the best-rated in the same language and genre. */
function related(f: Film): Film[] {
  const dirs = listOf(f.director), genres = listOf(f.genre)
  const others = getFilms().filter(x => x.slug !== f.slug)
  const byDir = others.filter(x => listOf(x.director).some(d => dirs.includes(d))).sort((a, b) => b.rating - a.rating)
  const alike = others.filter(x => !byDir.includes(x) && x.language === f.language && listOf(x.genre).some(g => genres.includes(g)))
    .sort((a, b) => b.rating - a.rating)
  return [...byDir, ...alike].slice(0, 6)
}

export default function FilmPage({ params }: { params: { slug: string } }) {
  const f = getFilm(params.slug)
  if (!f) notFound()
  const postersOn = postersEnabled()
  const director = listOf(f.director)
  const more = related(f)
  const unlogged = f.times - f.watched.length

  return (
    <Shell current="films" footerNote={`${getFilms().length} films and ${getShows().length} series logged since 2019.`}>
      <article className="max-w-[1200px] mx-auto px-4 sm:px-8" style={{ paddingTop: 'var(--s-6)' }}>
        <TitleHeader
          back={{ href: '/films', label: 'All films' }}
          poster={<FilmPoster posterKey={f.posterKey} title={f.name} width={220} postersOn={postersOn} />}
          title={f.name}
          facts={<>
            {[f.releaseYear || '', f.language, f.runtimeMins ? `${f.runtimeMins} min` : ''].filter(Boolean).join(', ')}
            {director.length > 0 && <>. Directed by <span style={{ color: 'var(--text)' }}>{director.slice(0, 2).join(' and ')}</span></>}
          </>}
          figures={[
            { label: 'IMDb rating', value: f.rating > 0 ? f.rating.toFixed(1) : 'Not rated' },
            { label: 'Times watched', value: f.times },
          ]}
          overview={f.overview}
          genres={listOf(f.genre)}
          action={<AskMore title={f.name} />}
        />

        {more.length > 0 && (
          <section aria-labelledby="more-h" style={{ marginTop: 'var(--s-9)' }}>
            <h2 id="more-h" className="font-display" style={{ fontSize: 'var(--step-4)', lineHeight: 1.1 }}>More like it on the list</h2>
            <div className="measure" style={{ marginTop: 'var(--s-4)', borderTop: '1px solid var(--text)', maxWidth: '48rem' }}>
              <TitleRows postersOn={postersOn} items={more.map(x => ({
                href: `/films/${x.slug}`, title: x.name, posterKey: x.posterKey, rating: x.rating,
                meta: [x.releaseYear || '', listOf(x.director)[0], x.language, x.runtimeMins ? `${x.runtimeMins} min` : ''].filter(Boolean).join(', '),
              }))} />
            </div>
          </section>
        )}
        <section aria-labelledby="watched-h" style={{ marginTop: 'var(--s-9)' }}>
          <h2 id="watched-h" className="font-display" style={{ fontSize: 'var(--step-4)', lineHeight: 1.1 }}>When I watched it</h2>
          <ul className="ledger num measure" style={{ marginTop: 'var(--s-4)', borderTop: '1px solid var(--text)' }}>
            {byMonth(f.watched).map(([m, n]) => (
              <li key={m} style={{ padding: 'var(--s-3) 0' }}>{monthLabel(m)}{n > 1 && <span style={{ color: 'var(--text-muted)' }}>, {n === 2 ? 'twice' : `${n} times`}</span>}</li>
            ))}
            {unlogged > 0 && (
              <li style={{ padding: 'var(--s-3) 0', color: 'var(--text-muted)' }}>
                {unlogged === 1 ? 'Once more' : `${unlogged} more times`} before the log began
              </li>
            )}
          </ul>
        </section>

      </article>
    </Shell>
  )
}

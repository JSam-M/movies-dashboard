import type { Metadata } from 'next'
import { notFound } from 'next/navigation'
import Shell from '@/components/Shell'
import TitleHeader from '@/components/TitleHeader'
import Poster from '@/components/Poster'
import TitleRows from '@/components/TitleRows'
import AskMore from '@/components/AskMore'
import { getShow, getShows, getFilms, type Show } from '@/lib/catalog'
import { hours, listOf } from '@/lib/format'
import { airedLabel, seasonsLabel, watchedLabel } from '@/lib/seriesFormat'

export const dynamicParams = false
export const generateStaticParams = () => getShows().map(s => ({ slug: s.slug }))

export function generateMetadata({ params }: { params: { slug: string } }): Metadata {
  const s = getShow(params.slug)
  return s ? { title: s.name, description: s.overview.slice(0, 160) } : {}
}

/** The best-rated series sharing a genre. */
function related(s: Show): Show[] {
  const genres = listOf(s.genre)
  return getShows().filter(x => x.slug !== s.slug && listOf(x.genre).some(g => genres.includes(g)))
    .sort((a, b) => b.rating - a.rating).slice(0, 6)
}

export default function ShowPage({ params }: { params: { slug: string } }) {
  const s = getShow(params.slug)
  if (!s) notFound()
  const done = s.viewings.filter(v => !v.inProgress)
  const episodes = done.reduce((n, v) => n + v.episodes, 0)
  const mins = done.reduce((n, v) => n + v.minutes, 0)
  const more = related(s)
  const creators = listOf(s.creators)

  return (
    <Shell current="series" footerNote={`${getFilms().length} films and ${getShows().length} series logged since 2019.`}>
      <article className="max-w-[1200px] mx-auto px-4 sm:px-8" style={{ paddingTop: 'var(--s-6)' }}>
        <TitleHeader
          back={{ href: '/series', label: 'All series' }}
          poster={<Poster path={s.posterPath} title={s.name} width={220} eager fluid />}
          title={s.name}
          facts={<>
            {[airedLabel(s), s.network, s.language, s.seasonCount ? `${s.seasonCount} ${s.seasonCount === 1 ? 'season' : 'seasons'}` : ''].filter(Boolean).join(', ')}
            {creators.length > 0 && <>. Created by <span style={{ color: 'var(--text)' }}>{creators.slice(0, 2).join(' and ')}</span></>}
          </>}
          figures={[
            { label: 'IMDb rating', value: s.rating > 0 ? s.rating.toFixed(1) : 'Not rated' },
            ...(s.episodeRuntime ? [{ label: 'Episode length', value: <>{s.episodeRuntime}<span style={{ fontSize: 'var(--step-1)' }}> min</span></> }] : []),
            ...(s.times >= 2 ? [{ label: 'Times watched', value: s.times }] : []),
          ]}
          overview={s.overview}
          genres={listOf(s.genre)}
          action={<AskMore title={s.name} />}
        />

        {more.length > 0 && (
          <section aria-labelledby="more-h" style={{ marginTop: 'var(--s-9)' }}>
            <h2 id="more-h" className="font-display" style={{ fontSize: 'var(--step-4)', lineHeight: 1.1 }}>More like it on the list</h2>
            <div className="measure" style={{ marginTop: 'var(--s-4)', borderTop: '1px solid var(--text)', maxWidth: '48rem' }}>
              <TitleRows postersOn={false} items={more.map(x => ({
                href: `/series/${x.slug}`, title: x.name, poster: x.posterPath, rating: x.rating,
                meta: [airedLabel(x), x.network, x.seasonCount ? `${x.seasonCount} ${x.seasonCount === 1 ? 'season' : 'seasons'}` : ''].filter(Boolean).join(', '),
              }))} />
            </div>
          </section>
        )}
        <section aria-labelledby="watched-h" style={{ marginTop: 'var(--s-9)' }}>
          <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1">
            <h2 id="watched-h" className="font-display" style={{ fontSize: 'var(--step-4)', lineHeight: 1.1 }}>When I watched it</h2>
            {episodes > 0 && <p className="num" style={{ color: 'var(--text-muted)' }}>{episodes} episodes, about {hours(mins)} hours</p>}
          </div>
          <ul className="ledger num" style={{ marginTop: 'var(--s-4)', borderTop: '1px solid var(--text)' }}>
            {[...s.viewings].reverse().map(v => (
              <li key={v.no} className="flex flex-wrap justify-between gap-x-6 gap-y-1" style={{ padding: 'var(--s-3) 0' }}>
                <span>{watchedLabel(v)}</span>
                <span style={{ color: 'var(--text-muted)' }}>
                  {[seasonsLabel(v), v.episodes ? `${v.episodes} episodes` : '', v.timesWatched >= 2 ? `watch number ${v.timesWatched}` : ''].filter(Boolean).join(', ')}
                </span>
              </li>
            ))}
          </ul>
        </section>

      </article>
    </Shell>
  )
}

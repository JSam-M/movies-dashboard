import type { Metadata } from 'next'
import { notFound } from 'next/navigation'
import Shell from '@/components/Shell'
import FilmDetail from '@/components/FilmDetail'
import { getFilm, getFilms, getShows } from '@/lib/catalog'

export const dynamicParams = false
export const generateStaticParams = () => getFilms().map(f => ({ slug: f.slug }))

export function generateMetadata({ params }: { params: { slug: string } }): Metadata {
  const f = getFilm(params.slug)
  return f ? { title: `${f.name} (${f.releaseYear})`, description: f.overview.slice(0, 160) } : {}
}

export default function FilmPage({ params }: { params: { slug: string } }) {
  if (!getFilm(params.slug)) notFound()
  return (
    <Shell current="films" footerNote={`${getFilms().length} films and ${getShows().length} series logged since 2019.`}>
      <article className="max-w-[1200px] mx-auto px-4 sm:px-8" style={{ paddingTop: 'var(--s-6)' }}>
        <FilmDetail slug={params.slug} />
      </article>
    </Shell>
  )
}

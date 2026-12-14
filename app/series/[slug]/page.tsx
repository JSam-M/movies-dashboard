import type { Metadata } from 'next'
import { notFound } from 'next/navigation'
import Shell from '@/components/Shell'
import SeriesDetail from '@/components/SeriesDetail'
import { getShow, getShows, getFilms } from '@/lib/catalog'

export const dynamicParams = false
export const generateStaticParams = () => getShows().map(s => ({ slug: s.slug }))

export function generateMetadata({ params }: { params: { slug: string } }): Metadata {
  const s = getShow(params.slug)
  return s ? { title: s.name, description: s.overview.slice(0, 160) } : {}
}

export default function ShowPage({ params }: { params: { slug: string } }) {
  if (!getShow(params.slug)) notFound()
  return (
    <Shell current="series" footerNote={`${getFilms().length} films and ${getShows().length} series logged since 2019.`}>
      <article className="max-w-[1200px] mx-auto px-4 sm:px-8" style={{ paddingTop: 'var(--s-6)' }}>
        <SeriesDetail slug={params.slug} />
      </article>
    </Shell>
  )
}

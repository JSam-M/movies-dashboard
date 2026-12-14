import TitleModal from '@/components/TitleModal'
import SeriesDetail from '@/components/SeriesDetail'
import { getShow, getShows } from '@/lib/catalog'

// A series opened from anywhere on the site, shown over that page.
export const dynamicParams = false
export const generateStaticParams = () => getShows().map(s => ({ slug: s.slug }))

export default function SeriesModal({ params }: { params: { slug: string } }) {
  const s = getShow(params.slug)
  if (!s) return null
  return <TitleModal href={`/series/${s.slug}`} title={s.name}><SeriesDetail slug={s.slug} modal /></TitleModal>
}

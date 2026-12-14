import TitleModal from '@/components/TitleModal'
import FilmDetail from '@/components/FilmDetail'
import { getFilm, getFilms } from '@/lib/catalog'

// A film opened from anywhere on the site, shown over that page.
export const dynamicParams = false
export const generateStaticParams = () => getFilms().map(f => ({ slug: f.slug }))

export default function FilmModal({ params }: { params: { slug: string } }) {
  const f = getFilm(params.slug)
  if (!f) return null
  return <TitleModal href={`/films/${f.slug}`} title={f.name}><FilmDetail slug={f.slug} modal /></TitleModal>
}

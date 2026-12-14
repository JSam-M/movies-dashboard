'use client'

import Link from 'next/link'
import Poster from '@/components/Poster'

interface Props {
  href: string
  title: string
  /** One line under the title, e.g. "2015, IMDb 8.1". */
  sub?: string
  /** Poster path; undefined while loading, null for none. */
  poster: string | null | undefined
  eager?: boolean
}

/** A poster with its title under it, linking to the title's page. */
export default function TitleCard({ href, title, sub, poster, eager }: Props) {
  return (
    <Link href={href} className="title-card block no-underline" style={{ color: 'inherit' }}>
      <span className="block" style={{ aspectRatio: '2 / 3' }}>
        <Poster path={poster} title={title} width={180} fluid eager={eager} />
      </span>
      <span className="title-card-name block font-display line-clamp-2" style={{ fontSize: 'var(--step-1)', lineHeight: 1.2, marginTop: 'var(--s-2)' }}>{title}</span>
      {sub && <span className="block num" style={{ fontSize: 'var(--step--1)', color: 'var(--text-muted)', marginTop: 2 }}>{sub}</span>}
    </Link>
  )
}

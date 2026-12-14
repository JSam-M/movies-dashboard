import Link from 'next/link'
import { genresToShow } from '@/lib/format'

interface Props {
  /** Left out in the pop-up, which has its own close button. */
  back?: { href: string; label: string }
  poster: React.ReactNode
  title: string
  facts: React.ReactNode
  figures: { label: string; value: React.ReactNode }[]
  overview: string
  genres: string[]
  action?: React.ReactNode
  /** Below the action, so it can load in without moving anything above it. */
  after?: React.ReactNode
}

/** The top of a film or series page: the same layout for both. */
export default function TitleHeader({ back, poster, title, facts, figures, overview, genres, action, after }: Props) {
  return (
    <>
      {back && <p><Link href={back.href} className="link" style={{ display: 'inline-flex', alignItems: 'center', minHeight: 44 }}>
        <span aria-hidden="true" style={{ marginRight: 6 }}>←</span>{back.label}
      </Link></p>}
      <div className="grid grid-cols-1 sm:grid-cols-[auto_1fr] gap-x-10 gap-y-6" style={{ marginTop: back ? 'var(--s-4)' : 0 }}>
        <div style={{ width: 'clamp(140px, 42vw, 220px)' }}>{poster}</div>
        <div className="min-w-0">
          <h1 className="font-display" style={{ fontSize: 'clamp(2.5rem, 6vw, 4.5rem)', lineHeight: 1.02 }}>{title}</h1>
          <p className="num" style={{ marginTop: 'var(--s-3)', color: 'var(--text-muted)', fontSize: 'var(--step-1)' }}>{facts}</p>
          <dl className="flex flex-wrap gap-x-10 gap-y-4" style={{ marginTop: 'var(--s-6)' }}>
            {figures.map(f => (
              <div key={f.label}>
                <dt style={{ fontSize: 'var(--step--1)', color: 'var(--text-muted)' }}>{f.label}</dt>
                <dd className="font-display num" style={{ fontSize: 'var(--step-5)', lineHeight: 1 }}>{f.value}</dd>
              </div>
            ))}
          </dl>
          <p className="measure" style={{ marginTop: 'var(--s-6)', fontSize: 'var(--step-1)', lineHeight: 1.55 }}>
            {overview || 'No synopsis on file for this one yet.'}
          </p>
          {genres.length > 0 && (
            <p style={{ marginTop: 'var(--s-4)', color: 'var(--text-muted)' }}>Filed under {genresToShow(genres).slice(0, 3).join(', ').toLowerCase()}.</p>
          )}
          {action && <div style={{ marginTop: 'var(--s-6)' }}>{action}</div>}
          {after}
        </div>
      </div>
    </>
  )
}

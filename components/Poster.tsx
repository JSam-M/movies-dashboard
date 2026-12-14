'use client'

import { useState } from 'react'

const IMAGE_BASE = 'https://image.tmdb.org/t/p'
const WIDTHS = [92, 154, 185, 342, 500, 780] as const

interface Props {
  /** TMDb poster path, null when TMDb has none, undefined while loading. */
  path: string | null | undefined
  title: string
  /** Rendered width in CSS px; height follows the 2:3 poster ratio. */
  width: number
  eager?: boolean
  /** Fill the parent's width (keeping 2:3); `width` then only guides image size. */
  fluid?: boolean
}

/** One treatment for every poster: 2:3, small radius, hairline edge, no shadow. */
export default function Poster({ path, title, width, eager, fluid }: Props) {
  const [broken, setBroken] = useState(false)
  const height = Math.round(width * 1.5)
  const frame: React.CSSProperties = {
    width: fluid ? '100%' : width, height: fluid ? 'auto' : height, aspectRatio: '2 / 3', flexShrink: 0, borderRadius: 'var(--r-s)', overflow: 'hidden',
    background: 'var(--sunk)', boxShadow: 'inset 0 0 0 1px var(--line)',
  }

  // Loading: hold the space so nothing shifts when the image arrives.
  if (path === undefined) return <span aria-hidden="true" style={{ ...frame, display: 'block' }} />

  // No poster on TMDb: the large slot becomes a type-only card; small slots stay blank.
  if (path === null || broken) {
    if (width <= 120) return <span aria-hidden="true" style={{ ...frame, display: 'block' }} />
    return (
      <span aria-hidden="true" className="font-display" style={{
        ...frame, display: 'flex', alignItems: 'flex-end', padding: 'var(--s-4)',
        fontSize: fluid ? 'var(--step-2)' : 'var(--step-3)', lineHeight: 1.1, color: 'var(--text-muted)', overflowWrap: 'break-word', hyphens: 'auto',
      }}>
        {title}
      </span>
    )
  }

  const srcSet = WIDTHS.map(w => `${IMAGE_BASE}/w${w}${path} ${w}w`).join(', ')
  return (
    <img
      src={`${IMAGE_BASE}/w${WIDTHS.find(w => w >= width * 2) ?? 500}${path}`}
      srcSet={srcSet}
      sizes={`${width}px`}
      width={width}
      height={height}
      alt=""
      loading={eager ? 'eager' : 'lazy'}
      decoding="async"
      onError={() => setBroken(true)}
      style={{ ...frame, display: 'block', objectFit: 'cover' }}
    />
  )
}

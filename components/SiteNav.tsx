'use client'

import Link from 'next/link'
import { useRouter } from 'next/navigation'
import ThemeToggle from '@/components/ThemeToggle'

interface Props {
  current?: 'home' | 'series' | 'stats'
  onAbout: () => void
  children?: React.ReactNode   // page-specific action, e.g. the Filters toggle
}

export default function SiteNav({ current, onAbout, children }: Props) {
  const router = useRouter()
  return (
    <header className="sticky top-0 z-40" style={{ background: 'var(--bg)', boxShadow: '0 1px 0 var(--line)' }}>
      <div className="max-w-[1200px] mx-auto px-4 sm:px-8 h-16 flex items-center justify-between gap-4 relative">
        {/* Owner's hidden shortcut to the internal analytics page */}
        <div aria-hidden="true" onDoubleClick={() => router.push('/analytics')}
          style={{ position: 'absolute', left: '50%', transform: 'translateX(-50%)', width: '25%', height: '100%', zIndex: 0 }} />

        <Link href="/" className="font-display relative z-[1] no-underline" style={{ fontSize: 'clamp(var(--step-1), 4vw, var(--step-2))', color: 'var(--text)', lineHeight: 1, whiteSpace: 'nowrap' }}
          aria-label="Film Collection, home">
          Film Collection
        </Link>

        <nav aria-label="Main" className="flex items-center relative z-[1]">
          <Link href="/" className="nav-link hidden sm:inline-flex" aria-current={current === 'home' ? 'page' : undefined}>Collection</Link>
          <Link href="/series" className="nav-link" aria-current={current === 'series' ? 'page' : undefined}>Series</Link>
          <Link href="/stats" className="nav-link" aria-current={current === 'stats' ? 'page' : undefined}>Stats</Link>
          <button type="button" onClick={onAbout} className="nav-link">About</button>
          {children}
          <ThemeToggle />
        </nav>
      </div>
    </header>
  )
}

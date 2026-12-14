'use client'

import Link from 'next/link'
import { useRouter } from 'next/navigation'
import ThemeToggle from '@/components/ThemeToggle'

export type NavKey = 'films' | 'series' | 'stats'

const LINKS: { href: string; label: string; key: NavKey }[] = [
  { href: '/films', label: 'Films', key: 'films' },
  { href: '/series', label: 'Series', key: 'series' },
  { href: '/stats', label: 'Stats', key: 'stats' },
]

/** The site name goes home; three short links fit even a 320px phone. */
export default function SiteNav({ current, children }: { current?: NavKey; children?: React.ReactNode }) {
  const router = useRouter()
  return (
    <header className="site-nav sticky top-0 z-40" style={{ background: 'var(--bg)', boxShadow: '0 1px 0 var(--line)' }}>
      <div className="max-w-[1200px] mx-auto px-4 sm:px-8 h-16 flex items-center justify-between gap-2 sm:gap-4 relative">
        {/* Owner's hidden shortcut to the internal analytics page */}
        <div aria-hidden="true" onDoubleClick={() => router.push('/analytics')}
          style={{ position: 'absolute', left: '50%', transform: 'translateX(-50%)', width: '25%', height: '100%', zIndex: 0 }} />

        <Link href="/" className="site-brand font-display relative z-[1] no-underline" style={{ fontSize: 'clamp(1rem, 4.6vw, var(--step-2))', color: 'var(--text)', lineHeight: 1 }}
          aria-label="Films & Series, home">
          Films&nbsp;&amp; Series
        </Link>

        <nav aria-label="Main" className="flex items-center relative z-[1]">
          {LINKS.map(l => (
            <Link key={l.key} href={l.href} className="nav-link" aria-current={current === l.key ? 'page' : undefined}>{l.label}</Link>
          ))}
          {children}
          <ThemeToggle />
        </nav>
      </div>
    </header>
  )
}

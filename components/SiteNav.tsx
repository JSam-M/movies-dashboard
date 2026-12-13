'use client'

import Link from 'next/link'
import { useEffect, useState } from 'react'
import { useRouter } from 'next/navigation'
import ThemeToggle from '@/components/ThemeToggle'

interface Props {
  current?: 'home' | 'series' | 'stats'
  onAbout: () => void
  children?: React.ReactNode   // page-specific action, e.g. the Filters toggle
}

export default function SiteNav({ current, onAbout, children }: Props) {
  const router = useRouter()
  // On phones the links fold into a Menu button so the bar (plus Filters on stats) fits.
  const [menuOpen, setMenuOpen] = useState(false)
  useEffect(() => {
    if (!menuOpen) return
    const close = (e: KeyboardEvent) => e.key === 'Escape' && setMenuOpen(false)
    window.addEventListener('keydown', close)
    return () => window.removeEventListener('keydown', close)
  }, [menuOpen])
  const links = [
    { href: '/', label: 'Collection', key: 'home' },
    { href: '/series', label: 'Series log', key: 'series' },
    { href: '/stats', label: 'Stats', key: 'stats' },
  ] as const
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
          {links.map(l => (
            <Link key={l.key} href={l.href} className="nav-link hidden sm:inline-flex" aria-current={current === l.key ? 'page' : undefined}>{l.label}</Link>
          ))}
          <button type="button" onClick={onAbout} className="nav-link hidden sm:inline-flex">About</button>
          <button type="button" className="nav-link sm:hidden" aria-expanded={menuOpen} aria-controls="phone-menu"
            onClick={() => setMenuOpen(o => !o)}>{menuOpen ? 'Close' : 'Menu'}</button>
          {children}
          <ThemeToggle />
        </nav>
      </div>
      {menuOpen && (
        <nav id="phone-menu" aria-label="Main menu" className="sm:hidden" style={{ background: 'var(--bg)', boxShadow: '0 1px 0 var(--line)' }}>
          <ul className="ledger px-4" style={{ paddingBottom: 'var(--s-2)' }}>
            {links.map(l => (
              <li key={l.key}>
                <Link href={l.href} onClick={() => setMenuOpen(false)} aria-current={current === l.key ? 'page' : undefined}
                  className="flex items-center no-underline" style={{ minHeight: 48, color: 'var(--text)', fontWeight: current === l.key ? 600 : 400 }}>
                  {l.label}
                </Link>
              </li>
            ))}
            <li>
              <button type="button" onClick={() => { setMenuOpen(false); onAbout() }}
                className="flex items-center w-full text-left" style={{ minHeight: 48, color: 'var(--text)', background: 'transparent', border: 0, font: 'inherit' }}>
                About
              </button>
            </li>
          </ul>
        </nav>
      )}
    </header>
  )
}

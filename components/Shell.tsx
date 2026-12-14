'use client'

import { useEffect, useState } from 'react'
import { usePathname } from 'next/navigation'
import { track } from '@/lib/track'
import SiteNav, { type NavKey } from '@/components/SiteNav'
import SiteFooter from '@/components/SiteFooter'
import AboutModal from '@/components/AboutModal'
import { useAsk, useChatOpen } from '@/components/ChatProvider'
import ScrollJump from '@/components/ScrollJump'

/** Pages import useAsk from here or from ChatProvider. */
export { useAsk }

interface Props {
  current?: NavKey
  /** The footer's line, e.g. "882 films and 102 series logged since 2019." */
  footerNote: string
  children: React.ReactNode
  /** The page has its own ask box (home), so the floating button stays away. */
  askInPage?: boolean
}

/** Every page's frame: the nav, the footer, About, and the one way into the chat. */
export default function Shell({ current, footerNote, children, askInPage = false }: Props) {
  const [aboutOpen, setAboutOpen] = useState(false)
  const ask = useAsk()
  const chatOpen = useChatOpen()
  const pathname = usePathname()
  useEffect(() => { track('page_view', pathname) }, [pathname])

  return (
    <div className="min-h-screen flex flex-col">
      <SiteNav current={current} />
      <main className="flex-1">{children}</main>
      <SiteFooter note={footerNote} onAbout={() => setAboutOpen(true)} />

      {!chatOpen && !askInPage && (
        <button type="button" onClick={() => ask()} className="btn fixed z-50"
          style={{ right: 'var(--s-4)', bottom: 'var(--s-5)', background: 'var(--text)', color: 'var(--bg)', borderColor: 'var(--text)', boxShadow: '0 4px 12px rgb(0 0 0 / 0.18)' }}>
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" aria-hidden="true">
            <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>
          </svg>
          Ask what to watch
        </button>
      )}
      <ScrollJump />
      {aboutOpen && <AboutModal onClose={() => setAboutOpen(false)} />}
    </div>
  )
}

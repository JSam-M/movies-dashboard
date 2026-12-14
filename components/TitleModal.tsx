'use client'

import { createContext, useContext, useEffect, useRef } from 'react'
import { usePathname, useRouter } from 'next/navigation'

const InModal = createContext(false)
export const useInModal = () => useContext(InModal)

/**
 * A film or series opened from a list: shown over the page you were on, at the title's own address.
 * Back, Escape, the close button or a click outside close it and leave the page underneath as it was.
 * Opening the address directly (or refreshing) shows the full page instead.
 */
export default function TitleModal({ href, title, children }: { href: string; title: string; children: React.ReactNode }) {
  const router = useRouter()
  const pathname = usePathname()
  const closeRef = useRef<HTMLButtonElement>(null)
  const panelRef = useRef<HTMLDivElement>(null)
  // The slot keeps its last content after a move elsewhere; only show while the address is this title's.
  const showing = pathname === href

  useEffect(() => {
    if (!showing) return
    const previous = document.activeElement as HTMLElement | null
    closeRef.current?.focus({ preventScroll: true })
    panelRef.current?.scrollTo(0, 0)
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') router.back() }
    document.addEventListener('keydown', onKey)
    const overflow = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    return () => {
      document.removeEventListener('keydown', onKey)
      document.body.style.overflow = overflow
      previous?.focus?.({ preventScroll: true })
    }
  }, [showing, href, router])

  if (!showing) return null
  return (
    <div className="dialog-scrim fixed inset-0 z-[100] flex items-end sm:items-center justify-center sm:p-6 animate-fade-in" onClick={() => router.back()}>
      <div ref={panelRef} role="dialog" aria-modal="true" aria-label={title}
        className="dialog relative w-full animate-fade-up overflow-y-auto max-sm:rounded-b-none"
        style={{ maxWidth: '64rem', maxHeight: 'calc(100dvh - 48px)', padding: 'var(--s-7) var(--s-6) var(--s-8)' }}
        onClick={e => e.stopPropagation()}>
        <button ref={closeRef} type="button" onClick={() => router.back()} className="icon-btn absolute" style={{ top: 'var(--s-2)', right: 'var(--s-2)' }} aria-label="Close">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" aria-hidden="true">
            <line x1="18" y1="6" x2="6" y2="18" /><line x1="6" y1="6" x2="18" y2="18" />
          </svg>
        </button>
        <InModal.Provider value={true}>{children}</InModal.Provider>
      </div>
    </div>
  )
}

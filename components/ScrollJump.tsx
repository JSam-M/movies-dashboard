'use client'

import { useState, useEffect, useRef } from 'react'

export default function ScrollJump() {
  const [visible,   setVisible]   = useState(false)
  const [goingDown, setGoingDown] = useState(true)
  const lastY    = useRef(0)
  const debounce = useRef<ReturnType<typeof setTimeout> | null>(null)

  useEffect(() => {
    const onScroll = () => {
      const y         = window.scrollY
      const maxScroll = document.documentElement.scrollHeight - window.innerHeight
      setVisible(y > 200)

      if (y !== lastY.current) {
        const down = y > lastY.current
        lastY.current = y

        if (debounce.current) clearTimeout(debounce.current)
        debounce.current = setTimeout(() => {
          const atBottom = maxScroll > 0 && y >= maxScroll - 50
          const atTop    = y <= 0
          if (atBottom)   setGoingDown(false)
          else if (atTop) setGoingDown(true)
          else            setGoingDown(down)
        }, 150)
      }
    }
    window.addEventListener('scroll', onScroll, { passive: true })
    return () => {
      window.removeEventListener('scroll', onScroll)
      if (debounce.current) clearTimeout(debounce.current)
    }
  }, [])

  const jump = () => {
    const behavior: ScrollBehavior = window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth'
    window.scrollTo({ top: goingDown ? document.body.scrollHeight : 0, behavior })
  }

  if (!visible) return null

  return (
    <button
      type="button"
      onClick={jump}
      className="icon-btn fixed z-50 animate-fade-in"
      style={{ left: 'var(--s-4)', bottom: 'var(--s-5)', background: 'var(--surface)', color: 'var(--text)', boxShadow: '0 0 0 1px var(--line), 0 4px 12px rgb(0 0 0 / 0.12)' }}
      aria-label={goingDown ? 'Jump to bottom of page' : 'Back to top'}
    >
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" aria-hidden="true"
        style={{ transform: goingDown ? 'none' : 'rotate(180deg)', transition: 'transform var(--t-fast) var(--ease)' }}>
        <path d="M12 5v14M5 12l7 7 7-7"/>
      </svg>
    </button>
  )
}

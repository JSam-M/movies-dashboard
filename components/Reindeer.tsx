'use client'

import { useEffect, useRef, useState } from 'react'

type Mode = 'still' | 'walk' | 'look' | 'hop'

/**
 * A cheerful reindeer in the page's ink that walks along the rule above Home's holiday shelf, now and then
 * stopping for a couple of little hops or to look up at the snow, and turning at the ends. `moving` false (the visitor stopped the snow, or their device asks for
 * less motion) leaves it standing. It only moves while on screen.
 */
export default function Reindeer({ moving }: { moving: boolean }) {
  const track = useRef<HTMLDivElement>(null)
  const deer = useRef<HTMLDivElement>(null)
  const [mode, setMode] = useState<Mode>('still')
  const [facing, setFacing] = useState<1 | -1>(-1)

  useEffect(() => {
    const el = track.current, d = deer.current
    if (!el || !d) return
    const width = () => Math.max(0, el.clientWidth - d.clientWidth)
    // Starts at the right end, facing left; keeps its place when it stops.
    let x = width() - 24, dir: 1 | -1 = -1
    const place = () => { d.style.transform = `translateX(${x}px)` }
    place()
    if (!moving) { setMode('still'); return }

    const speed = el.clientWidth < 600 ? 22 : 38   // px a second
    let mode: Mode = 'walk', until = 0, nextStop = 0, raf = 0, last = 0, visible = true
    const now = () => performance.now()
    const walkFor = () => 6000 + Math.random() * 9000
    const set = (m: Mode, ms: number) => { mode = m; until = now() + ms; setMode(m) }
    set('walk', 0); nextStop = now() + walkFor()

    const tick = (t: number) => {
      const dt = last ? Math.min(0.05, (t - last) / 1000) : 0
      last = t
      if (mode === 'walk') {
        x += dir * speed * dt
        const max = width()
        if (x <= 0 || x >= max) {
          x = Math.min(max, Math.max(0, x))
          dir = dir === 1 ? -1 : 1
          setFacing(dir)
          set('look', 1800)   // looks up at the snow before heading back
        } else if (t > nextStop) {
          if (Math.random() < 0.5) set('hop', 1300)   // two little hops (see .reindeer-hop)
          else set('look', 2500 + Math.random() * 1500)
        }
        place()
      } else if (t > until) { set('walk', 0); nextStop = t + walkFor() }
      raf = visible ? requestAnimationFrame(tick) : 0
    }
    const io = new IntersectionObserver(([e]) => {
      visible = e.isIntersecting
      if (visible && !raf) { last = 0; raf = requestAnimationFrame(tick) }
    })
    io.observe(el)
    raf = requestAnimationFrame(tick)
    return () => { cancelAnimationFrame(raf); io.disconnect() }
  }, [moving])

  return (
    <div ref={track} aria-hidden="true" className="absolute left-0 right-0 pointer-events-none" style={{ bottom: '100%', marginBottom: -1 }}>
      <div ref={deer} className={`reindeer w-14 md:w-[84px] reindeer-${mode}`} style={{ willChange: 'transform' }}>
        <svg viewBox="0 0 160 126" focusable="false" style={{ display: 'block', width: '100%', overflow: 'visible', color: 'var(--text)', transform: facing === 1 ? undefined : 'scaleX(-1)' }}>
          <g className="reindeer-body" fill="currentColor">
            {/* legs hang from the hips, so they can swing */}
            <g transform="translate(56 82)"><path className="leg leg-a" d="M0 0 L-4 20 L-1 41" /></g>
            <g transform="translate(103 80)"><path className="leg leg-b" d="M0 0 L1 21 L0 43" /></g>
            <path d="M38 60 C40 52 52 50 66 51 C82 52 96 50 106 47 C110 56 113 66 114 74 C113 78 112 81 110 82 C106 86 100 86 95 85 C85 86 70 86 60 85 C52 87 44 84 41 78 C36 72 35 66 38 60 Z" />
            {/* tail up */}
            <path d="M39 58 C35 52 31 50 29 52 C31 56 35 59 39 61 Z" />
            <g transform="translate(49 82)"><path className="leg leg-b" d="M0 0 L-4 20 L-1 41" /></g>
            <g transform="translate(97 80)"><path className="leg leg-a" d="M0 0 L1 21 L0 43" /></g>
            {/* neck and head, held high; they tilt up together to look at the snow */}
            <g className="reindeer-neck">
              <path d="M96 50 C108 42 114 34 118 26 L128 35 C125 44 120 54 112 66 C106 70 99 62 96 50 Z" />
              <path d="M116 28 C118 22 124 19 130 21 L145 27 C149 29 149 33 145 35 L133 37 C129 38 126 40 124 42 C119 38 116 33 116 28 Z" />
              <path d="M121 23 C118 16 113 12 109 12 C110 17 114 22 119 26 Z" />
              <g fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round">
                <path d="M123 21 C119 11 113 4 103 0 M115 8 C110 7 105 9 101 12 M109 3 C108 -2 110 -5 113 -6" />
                <path d="M127 20 C129 11 135 4 143 1 M133 9 C137 6 139 2 139 -3 M138 4 C142 4 146 6 149 9 M128 17 C132 17 135 19 137 23" />
              </g>
              {/* a smiling, closed eye */}
              <path d="M128 26.5 C129.5 24.5 132.5 24.5 134 26.5" fill="none" stroke="var(--bg)" strokeWidth="1.4" strokeLinecap="round" />
            </g>
          </g>
        </svg>
      </div>
    </div>
  )
}

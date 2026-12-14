'use client'

import { useEffect, useRef, useState } from 'react'

type Mode = 'still' | 'walk' | 'graze'

/**
 * A reindeer in the page's ink that walks along the rule above Home's holiday shelf, now and then stopping to
 * lower its head, and turning at the ends. `moving` false (the visitor stopped the snow, or their device asks for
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
          set('graze', 1800)   // a moment at the end before turning back
        } else if (t > nextStop) set('graze', 2500 + Math.random() * 2000)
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
            <path d="M38 60 C34 57 31 59 32 63 C35 63 37 62 38 61 Z" />
            <g transform="translate(49 82)"><path className="leg leg-b" d="M0 0 L-4 20 L-1 41" /></g>
            <g transform="translate(97 80)"><path className="leg leg-a" d="M0 0 L1 21 L0 43" /></g>
            {/* neck and head lower together when it grazes */}
            <g className="reindeer-neck">
              <path d="M98 50 C108 44 115 38 120 31 L129 41 C125 50 120 62 114 74 C107 70 100 62 98 50 Z" />
              <path d="M118 34 C120 29 126 26 131 28 L146 38 C149 40 149 44 146 45 L134 46 C130 47 127 48 125 50 C121 46 118 40 118 34 Z" />
              <path d="M124 30 C119 26 114 27 112 31 C116 32 121 32 124 31 Z" />
              <g fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round">
                <path d="M124 28 C120 18 114 10 104 6 M116 15 C111 14 106 16 102 19 M110 9 C109 4 111 1 114 0" />
                <path d="M128 27 C130 18 136 11 144 8 M134 16 C138 13 140 9 140 4 M139 11 C143 11 147 13 150 16 M129 24 C133 24 136 26 138 30" />
              </g>
              <circle cx="133" cy="33" r="1.3" fill="var(--bg)" />
            </g>
          </g>
        </svg>
      </div>
    </div>
  )
}

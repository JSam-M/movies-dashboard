'use client'

import { useEffect, useRef } from 'react'
import { useHolidaySeason, useSnow } from '@/lib/holidaySeason'

interface Flake { x: number; y: number; r: number; speed: number; sway: number; phase: number; alpha: number }

/**
 * A light snowfall behind the whole page (December to early January only). Flakes are drawn in the
 * page's own ink, faintly, so it stays ink and paper in both themes. Off for reduced motion, or by the visitor.
 */
export default function Snow() {
  const season = useHolidaySeason()
  const [on] = useSnow()
  const ref = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    if (!season || !on) return
    const canvas = ref.current
    const ctx = canvas?.getContext('2d')
    if (!canvas || !ctx) return
    let w = 0, h = 0, frame = 0, raf = 0
    let ink = '0, 0, 0'
    let flakes: Flake[] = []
    const make = (top = false): Flake => ({
      x: Math.random() * w, y: top ? -5 : Math.random() * h, r: 1 + Math.random() * 2.2,
      speed: 0.25 + Math.random() * 0.6, sway: 0.3 + Math.random() * 0.7, phase: Math.random() * Math.PI * 2,
      alpha: 0.12 + Math.random() * 0.25,
    })
    const readInk = () => {
      const c = getComputedStyle(document.documentElement).getPropertyValue('--text').trim()
      const hex = c.match(/^#([0-9a-f]{6})$/i)
      if (hex) { const n = parseInt(hex[1], 16); ink = `${n >> 16}, ${(n >> 8) & 255}, ${n & 255}` }
    }
    const size = () => {
      const dpr = window.devicePixelRatio || 1
      w = canvas.clientWidth; h = canvas.clientHeight
      canvas.width = w * dpr; canvas.height = h * dpr
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      const count = Math.min(90, Math.round((w * h) / 9000))
      flakes = Array.from({ length: count }, () => make())
    }
    const draw = () => {
      if (frame++ % 60 === 0) readInk()
      ctx.clearRect(0, 0, w, h)
      for (const f of flakes) {
        f.y += f.speed
        f.phase += 0.01
        f.x += Math.sin(f.phase) * f.sway * 0.3
        if (f.y > h + 5) Object.assign(f, make(true))
        ctx.beginPath()
        ctx.arc(f.x, f.y, f.r, 0, Math.PI * 2)
        ctx.fillStyle = `rgba(${ink}, ${f.alpha})`
        ctx.fill()
      }
      raf = requestAnimationFrame(draw)
    }
    readInk(); size(); draw()
    const ro = new ResizeObserver(size)
    ro.observe(canvas)
    return () => { cancelAnimationFrame(raf); ro.disconnect() }
  }, [season, on])

  if (!season || !on) return null
  // Fixed behind the whole page (z-index -1, above only the page's own background): it falls all the way down
  // as you scroll, and posters, buttons and shaded bands sit in front of it.
  return <canvas ref={ref} aria-hidden="true" className="fixed inset-0 w-full h-full pointer-events-none" style={{ zIndex: -1 }} />
}

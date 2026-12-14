'use client'

import { useEffect, useRef } from 'react'
import { useHolidaySeason, useSnow } from '@/lib/holidaySeason'

interface Flake { x: number; y: number; r: number; speed: number; sway: number; phase: number; alpha: number
  /** About one in eight is a sparkle in a muted red or green that twinkles; the rest are ink dots. */
  sparkle: 'red' | 'green' | null; twinkle: number; spin: number }

/**
 * A light snowfall, with the odd twinkling red or green sparkle, behind the whole page (December to early January only). Flakes are drawn in the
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
    let ink = '0, 0, 0', red = '214, 40, 57', green = '22, 150, 82'
    let flakes: Flake[] = []
    const make = (top = false): Flake => ({
      x: Math.random() * w, y: top ? -5 : Math.random() * h, r: 1 + Math.random() * 2.2,
      speed: 0.25 + Math.random() * 0.6, sway: 0.3 + Math.random() * 0.7, phase: Math.random() * Math.PI * 2,
      alpha: 0.55 + Math.random() * 0.35,
      sparkle: Math.random() < 0.13 ? (Math.random() < 0.5 ? 'red' : 'green') : null,
      twinkle: Math.random() * Math.PI * 2, spin: Math.random() * Math.PI,
    })
    const rgb = (token: string, fallback: string) => {
      const hex = getComputedStyle(document.documentElement).getPropertyValue(token).trim().match(/^#([0-9a-f]{6})$/i)
      if (!hex) return fallback
      const n = parseInt(hex[1], 16)
      return `${n >> 16}, ${(n >> 8) & 255}, ${n & 255}`
    }
    // Re-read now and then, so a switch between light and dark is picked up.
    const readInk = () => { ink = rgb('--text', ink); red = rgb('--holiday-red', red); green = rgb('--holiday-green', green) }
    // A four-pointed sparkle: long thin points, small waist.
    const star = (x: number, y: number, size: number, turn: number) => {
      ctx.beginPath()
      for (let i = 0; i < 8; i++) {
        const a = turn + (i * Math.PI) / 4
        const r = i % 2 === 0 ? size : size * 0.28
        ctx.lineTo(x + Math.cos(a) * r, y + Math.sin(a) * r)
      }
      ctx.closePath()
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
      const dark = document.documentElement.classList.contains('dark')
      // White snow: on the pale light theme a faint ink shadow lets white flakes read as white.
      ctx.shadowColor = dark ? 'rgba(255, 255, 255, 0.5)' : `rgba(${ink}, 0.6)`
      ctx.shadowBlur = dark ? 4 : 5
      for (const f of flakes) {
        f.y += f.speed
        f.phase += 0.01
        f.x += Math.sin(f.phase) * f.sway * 0.3
        f.twinkle += f.sparkle ? 0.035 : 0.025
        if (f.y > h + 5) Object.assign(f, make(true))
        if (f.sparkle) continue
        const shine = Math.max(0, Math.sin(f.twinkle)) ** 4 // mostly soft, now and then a bright peak
        ctx.beginPath()
        ctx.arc(f.x, f.y, dark ? f.r : f.r + 0.6, 0, Math.PI * 2)
        ctx.fillStyle = `rgba(255, 255, 255, ${Math.min(1, f.alpha + 0.4 * shine)})`
        ctx.fill()
        // A glint: as a flake peaks it catches the light as a small white star.
        if (shine > 0.55) {
          star(f.x, f.y, (f.r + 3.5) * shine, f.spin + f.phase)
          ctx.fillStyle = `rgba(255, 255, 255, ${shine})`
          ctx.fill()
        }
      }
      // Red and green glitter, each with a glow of its own colour.
      ctx.shadowBlur = 8
      for (const f of flakes) {
        if (!f.sparkle) continue
        const glow = 0.3 + 0.7 * Math.max(0, Math.sin(f.twinkle)) ** 2
        const c = f.sparkle === 'red' ? red : green
        ctx.shadowColor = `rgba(${c}, ${0.8 * glow})`
        star(f.x, f.y, (f.r + 4) * (0.8 + 0.5 * glow), f.spin)
        ctx.fillStyle = `rgba(${c}, ${0.55 + 0.45 * glow})`
        ctx.fill()
      }
      ctx.shadowBlur = 0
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

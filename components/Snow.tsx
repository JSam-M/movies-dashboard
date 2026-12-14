'use client'

import { useEffect, useRef } from 'react'
import { useHolidaySeason, useSnow } from '@/lib/holidaySeason'

interface Flake { x: number; y: number; r: number; speed: number; sway: number; phase: number; alpha: number
  /** About one in eight is a red or green sparkle; the rest are white flakes. Any of them can glint. */
  sparkle: 'red' | 'green' | null; twinkle: number; spin: number
  /** Frames into a quick glint (0 when not glinting). */
  flash: number }

/**
 * A light white snowfall that sparkles, with red and green glitter, behind the whole page (December to early January only).
 * Off for reduced motion, or by the visitor.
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
      twinkle: Math.random() * Math.PI * 2, spin: Math.random() * Math.PI, flash: 0,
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
    const star = (x: number, y: number, size: number, turn: number, waist = 0.28) => {
      ctx.beginPath()
      for (let i = 0; i < 8; i++) {
        const a = turn + (i * Math.PI) / 4
        const r = i % 2 === 0 ? size : size * waist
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
    // A glint is a quick flash: about a quarter of a second, a few at a time across the page.
    const FLASH = 16
    const glint = (f: Flake) => {
      if (f.flash === 0 && Math.random() < 0.004) f.flash = 1
      if (f.flash === 0) return 0
      const e = Math.sin((Math.PI * f.flash) / FLASH)
      f.flash = f.flash >= FLASH ? 0 : f.flash + 1
      return e
    }
    // An eight-pointed twinkle: long thin rays, with shorter ones between.
    const twinkleStar = (x: number, y: number, size: number, turn: number) => {
      star(x, y, size, turn, 0.12); ctx.fill()
      star(x, y, size * 0.5, turn + Math.PI / 4, 0.2); ctx.fill()
    }
    // Glows are small soft discs drawn once per colour and stamped, not the canvas's shadowBlur:
    // shadowBlur left green smears behind moving sparkles on some phones (iOS Safari).
    const sprites = new Map<string, HTMLCanvasElement>()
    const glowSprite = (c: string) => {
      let sp = sprites.get(c)
      if (!sp) {
        sp = document.createElement('canvas'); sp.width = sp.height = 64
        const g = sp.getContext('2d')!
        const fill = g.createRadialGradient(32, 32, 0, 32, 32, 32)
        fill.addColorStop(0, `rgba(${c}, 0.7)`); fill.addColorStop(0.4, `rgba(${c}, 0.25)`); fill.addColorStop(1, `rgba(${c}, 0)`)
        g.fillStyle = fill; g.fillRect(0, 0, 64, 64)
        sprites.set(c, sp)
      }
      return sp
    }
    const glow = (c: string, x: number, y: number, radius: number, alpha: number) => {
      ctx.globalAlpha = Math.min(1, alpha)
      ctx.drawImage(glowSprite(c), x - radius, y - radius, radius * 2, radius * 2)
      ctx.globalAlpha = 1
    }
    const draw = () => {
      if (frame++ % 60 === 0) readInk()
      ctx.setTransform(1, 0, 0, 1, 0, 0)
      ctx.clearRect(0, 0, canvas.width, canvas.height)
      const dpr = window.devicePixelRatio || 1
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      const dark = document.documentElement.classList.contains('dark')
      for (const f of flakes) {
        f.y += f.speed
        f.phase += 0.01
        f.x += Math.sin(f.phase) * f.sway * 0.3
        f.twinkle += 0.09
        if (f.y > h + 5) Object.assign(f, make(true))
        const e = glint(f)
        if (f.sparkle) {
          // Red and green glitter: pulses quickly, with a glow of its own colour, and flares on a glint.
          const c = f.sparkle === 'red' ? red : green
          const pulse = 0.35 + 0.65 * Math.max(0, Math.sin(f.twinkle)) ** 2
          const lit = Math.max(pulse, e)
          glow(c, f.x, f.y, (f.r + 6) * (1 + lit), 0.4 + 0.5 * lit)
          ctx.fillStyle = `rgba(${c}, ${0.6 + 0.4 * lit})`
          if (e > 0) twinkleStar(f.x, f.y, (f.r + 5) * (1 + 1.2 * e), f.spin)
          else { star(f.x, f.y, (f.r + 4) * (0.75 + 0.45 * pulse), f.spin); ctx.fill() }
          continue
        }
        // White snow. On the pale light theme a thin ink rim lets white flakes read as white.
        const r = dark ? f.r : f.r + 0.6
        if (dark) glow('255, 255, 255', f.x, f.y, r * 2.5 + 12 * e, 0.35 + 0.6 * e)
        else {
          ctx.beginPath(); ctx.arc(f.x, f.y, r + 0.8, 0, Math.PI * 2)
          ctx.fillStyle = `rgba(${ink}, 0.22)`; ctx.fill()
        }
        ctx.beginPath()
        ctx.arc(f.x, f.y, r, 0, Math.PI * 2)
        ctx.fillStyle = `rgba(255, 255, 255, ${Math.min(1, f.alpha + 0.4 * e)})`
        ctx.fill()
        if (e > 0) {
          const size = (f.r + 8) * e
          if (!dark) {
            // A slightly larger ink star behind keeps the white flash visible against the paper.
            ctx.fillStyle = `rgba(${ink}, ${0.45 * e})`
            twinkleStar(f.x, f.y, size + 1.2, f.spin)
          }
          ctx.fillStyle = `rgba(255, 255, 255, ${e})`
          twinkleStar(f.x, f.y, size, f.spin)
        }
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

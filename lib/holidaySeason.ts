'use client'

import { useEffect, useState } from 'react'

/** 1 December to 6 January, in the visitor's own time zone. */
export function inHolidaySeason(d = new Date()) {
  return d.getMonth() === 11 || (d.getMonth() === 0 && d.getDate() <= 6)
}

/**
 * Whether the holiday touches (shelf, snow) show. Decided in the browser, so the static pages need no
 * redeploy when December starts. `?season=holiday` previews them any time; `?season=off` hides them.
 */
export function useHolidaySeason() {
  const [on, setOn] = useState(false)
  useEffect(() => {
    const asked = new URLSearchParams(window.location.search).get('season')
    setOn(asked === 'holiday' || (asked !== 'off' && inHolidaySeason()))
  }, [])
  return on
}

const KEY = 'snow'
const EVENT = 'snowchange'

/** The visitor's snow setting: on unless they turned it off here, or their device asks for less motion. */
export function useSnow(): [boolean, (on: boolean) => void] {
  const [on, setOn] = useState(false)
  useEffect(() => {
    const read = () => {
      const saved = localStorage.getItem(KEY)
      setOn(saved ? saved === 'on' : !window.matchMedia('(prefers-reduced-motion: reduce)').matches)
    }
    read()
    window.addEventListener(EVENT, read)
    return () => window.removeEventListener(EVENT, read)
  }, [])
  const set = (v: boolean) => { localStorage.setItem(KEY, v ? 'on' : 'off'); window.dispatchEvent(new Event(EVENT)) }
  return [on, set]
}

// Wording for series viewings. Browser-safe (no fs).
import type { SeriesViewing } from '@/lib/series'
import { dayLabel } from '@/lib/format'

/** When it was watched, in words. */
export function watchedLabel(v: Pick<SeriesViewing, 'started' | 'finished' | 'year'>): string {
  const { started: s, finished: f } = v
  if (s && f) {
    if (s === f) return dayLabel(f)
    return s.slice(0, 4) === f.slice(0, 4) ? `${dayLabel(s, { year: false })} to ${dayLabel(f)}` : `${dayLabel(s)} to ${dayLabel(f)}`
  }
  if (s) return `Started ${dayLabel(s)}, still watching`
  if (f) return `Finished ${dayLabel(f)}`
  return v.year ? String(v.year) : 'Before June 2020'
}

/** "Season 4", "Seasons 1–5", or "" when it isn't known. */
export function seasonsLabel(v: Pick<SeriesViewing, 'seasons' | 'seasonsLogged'>): string {
  const s = [...v.seasons].sort((a, b) => a - b)
  if (!s.length) return v.seasonsLogged ? `Season ${v.seasonsLogged}` : ''
  if (s.length === 1) return `Season ${s[0]}`
  const run = s.every((n, i) => i === 0 || n === s[i - 1] + 1)
  return run ? `Seasons ${s[0]}–${s[s.length - 1]}` : `Seasons ${s.join(', ')}`
}

/** "2016 to now", "2008–2013", "2019". */
export function airedLabel(show: { firstAired?: string | null; lastAired?: string | null; ended?: boolean }): string {
  const a = show.firstAired?.slice(0, 4)
  const b = show.lastAired?.slice(0, 4)
  if (!a) return ''
  if (!show.ended) return `${a} to now`
  return b && b !== a ? `${a}–${b}` : a
}

/** Sort key for a viewing: its finish (or start) date, else its year. */
export const viewingKey = (v: Pick<SeriesViewing, 'started' | 'finished' | 'year'>) =>
  v.finished ?? v.started ?? (v.year ? `${v.year}-00` : '0000')

// Small formatting helpers shared by pages and components (no server-only imports).

const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December']
export const MONTHS_SHORT = MONTHS.map(m => m.slice(0, 3))

/** "dd/mm/yy" (the film log) → "yyyy-mm-dd". Empty when it doesn't parse. */
export function isoFromLog(d: string): string {
  const [dd, mm, yy] = (d || '').split('/')
  return dd && mm && yy ? `20${yy.slice(-2)}-${mm.padStart(2, '0')}-${dd.padStart(2, '0')}` : ''
}

/** "2025-12-04" → "4 Dec 2025" (or "4 December 2025" with long). */
export function dayLabel(iso: string, opts: { year?: boolean; long?: boolean } = {}): string {
  const [y, m, d] = iso.split('-').map(Number)
  if (!y || !m || !d) return ''
  const month = opts.long ? MONTHS[m - 1] : MONTHS_SHORT[m - 1]
  return `${d} ${month}${opts.year === false ? '' : ` ${y}`}`
}

export const hours = (mins: number) => Math.round(mins / 60)
export const firstOf = (list: string) => (list || '').split(',')[0].trim()
export const listOf = (list: string) => (list || '').split(',').map(s => s.trim()).filter(s => s && s !== 'N/A')

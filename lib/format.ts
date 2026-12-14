// Small formatting helpers shared by pages and components (no server-only imports).

const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December']
export const MONTHS_SHORT = MONTHS.map(m => m.slice(0, 3))

/** "dd/mm/yy" (the film log) → "yyyy-mm-dd". Empty when it doesn't parse. */
export function isoFromLog(d: string): string {
  const [dd, mm, yy] = (d || '').split('/')
  return dd && mm && yy ? `20${yy.slice(-2)}-${mm.padStart(2, '0')}-${dd.padStart(2, '0')}` : ''
}

/**
 * "2025-12" or "2025-12-04" → "December 2025" ("Dec 2025" with short).
 * The site never shows the day a title was watched: the owner's choice, for privacy.
 */
export function monthLabel(iso: string, opts: { year?: boolean; short?: boolean } = {}): string {
  const [y, m] = iso.split('-').map(Number)
  if (!y || !m) return ''
  const month = opts.short ? MONTHS_SHORT[m - 1] : MONTHS[m - 1]
  return opts.year === false ? month : `${month} ${y}`
}

/** "2025-12-04" → "2025-12": the most precise a watch date gets outside the server. */
export const toMonth = (iso: string | null | undefined) => iso ? iso.slice(0, 7) : ''

export const hours = (mins: number) => Math.round(mins / 60)
export const firstOf = (list: string) => (list || '').split(',')[0].trim()
export const listOf = (list: string) => (list || '').split(',').map(s => s.trim()).filter(s => s && s !== 'N/A')

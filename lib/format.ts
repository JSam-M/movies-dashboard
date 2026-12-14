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

/** Neither TMDB nor IMDb has a rom-com genre: a title tagged both Romance and Comedy gets this one too. */
export const ROM_COM = 'Romantic comedy'

/** The genre list with "Romantic comedy" added when the title is tagged Romance and Comedy (in either list). */
export function withRomCom(genre: string, alsoTagged = ''): string {
  const all = [...listOf(genre), ...listOf(alsoTagged)].map(g => g.toLowerCase())
  const list = listOf(genre)
  if (all.includes('romance') && all.includes('comedy') && !list.includes(ROM_COM)) list.push(ROM_COM)
  return list.join(', ')
}

/** Genres to name on a title: "Romantic comedy" stands for Romance and Comedy instead of repeating them. */
export function genresToShow(genres: string[]): string[] {
  if (!genres.includes(ROM_COM)) return genres
  return [ROM_COM, ...genres.filter(g => g !== ROM_COM && !/^(romance|comedy)$/i.test(g))]
}

// TMDB's genre names, in IMDb's words, so titles whose details fall back to TMDB use the same genres.
const TMDB_TO_IMDB: Record<string, string> = {
  'science fiction': 'Sci-Fi', 'sci-fi & fantasy': 'Sci-Fi, Fantasy', 'action & adventure': 'Action, Adventure',
  'war & politics': 'War', 'kids': 'Family', 'reality': 'Reality-TV', 'talk': 'Talk-Show', 'soap': 'Drama', 'tv movie': '',
}

/** A genre list in IMDb's vocabulary (IMDb is the main source, TMDB the backup), without repeats. */
export function imdbGenres(genre: string): string {
  const out = listOf(genre).flatMap(g => listOf(TMDB_TO_IMDB[g.toLowerCase()] ?? g))
  return [...new Set(out)].join(', ')
}

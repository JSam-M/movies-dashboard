// URL slugs for title pages. Shared by server and browser, so links built anywhere match.

export function slugify(s: string): string {
  const out = s.normalize('NFKD').replace(/[̀-ͯ]/g, '')
    .toLowerCase().replace(/&/g, ' and ').replace(/['’]/g, '')
    .replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '')
  return out || 'untitled'
}

/** Films carry their release year, so remakes with the same name get their own page. */
export const filmSlug = (name: string, releaseYear: number) => `${slugify(name)}${releaseYear ? `-${releaseYear}` : ''}`
export const seriesSlug = (name: string) => slugify(name)
export const filmHref = (name: string, releaseYear: number) => `/films/${filmSlug(name, releaseYear)}`
export const seriesHref = (name: string) => `/series/${seriesSlug(name)}`

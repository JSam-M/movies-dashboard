import { NextRequest, NextResponse } from 'next/server'
import Anthropic from '@anthropic-ai/sdk'
import { getUniqueMovies } from '@/lib/movies'
import { getSeries } from '@/lib/series'
import { rateLimit } from '@/lib/rateLimit'

const client = new Anthropic()

type Movie = ReturnType<typeof getUniqueMovies>[0]

const normalize = (s: string) => s.toLowerCase().replace(/[^a-z0-9]/g, '')

function editDist(a: string, b: string): number {
  const m = a.length, n = b.length
  const dp = Array.from({ length: m + 1 }, (_, i) =>
    Array.from({ length: n + 1 }, (_, j) => (i === 0 ? j : j === 0 ? i : 0))
  )
  for (let i = 1; i <= m; i++)
    for (let j = 1; j <= n; j++)
      dp[i][j] = a[i-1] === b[j-1] ? dp[i-1][j-1] : 1 + Math.min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])
  return dp[m][n]
}

function formatEntry(m: Movie): string {
  const genre = m.genre.split(',')[0].trim()
  const director = m.director.split(',')[0].trim()
  const rw = m.timesWatched >= 2 ? '★' : ''
  return `${m.name}|${m.releaseYear}|${m.language}|${genre}|${director}|${m.tmdbRating > 0 ? m.tmdbRating : 'unrated'}${rw}`
}

/** One line per series on the list (about 100, so all of them go in). */
function seriesCatalogue(): string {
  const shows = new Map<string, string>()
  for (const v of getSeries().viewings) {
    const s = v.show
    const years = s.firstAired ? s.firstAired.slice(0, 4) : ''
    shows.set(v.name, `${v.name}|${years}|${s.language ?? ''}|${(s.omdb?.genre || s.genre || '').split(',')[0].trim()}|${(s.omdb?.creators || s.creators || '').split(',')[0].trim()}|${v.rating > 0 ? +v.rating.toFixed(1) : 'unrated'}`)
  }
  return [...shows.values()].join('\n')
}

export async function POST(req: NextRequest) {
  try {
    const ip = req.headers.get('x-forwarded-for')?.split(',')[0].trim() || 'unknown'
    const { allowed } = rateLimit(`chat:${ip}`, { limit: 10, windowMs: 60_000 })
    if (!allowed) return NextResponse.json({ error: 'Too many requests' }, { status: 429 })

    const { messages } = await req.json()

    const lastUserMsg = [...messages].reverse().find((m: {role:string}) => m.role === 'user')
    const query = lastUserMsg?.content || ''

    const allMovies = getUniqueMovies()

    const rewrittenMessages = [...messages]

    // A series named in the question ("I loved Dark…") is taken as a series, not fuzzy-matched to a film.
    // Titles under 4 letters ("You") are skipped: they turn up inside ordinary sentences.
    const qNormEarly = normalize(query)
    const seriesNames = Array.from(new Set(getSeries().viewings.map(v => v.name)))
    const referencedSeries = seriesNames
      .filter(n => normalize(n).length >= 4 && qNormEarly.includes(normalize(n)))
      .sort((a, b) => b.length - a.length)[0] ?? null
    if (referencedSeries) {
      const idx = rewrittenMessages.map((m: {role:string}) => m.role).lastIndexOf('user')
      if (idx !== -1 && !/^I liked the series/.test(rewrittenMessages[idx].content)) {
        rewrittenMessages[idx] = { ...rewrittenMessages[idx],
          content: `${rewrittenMessages[idx].content}\n\n(I liked the series "${referencedSeries}". Recommend similar series from the SERIES list, plus a film or two from the catalogue if they fit.)` }
      }
    }

    // Detect a film title mentioned anywhere in the query
    let referencedFilm: Movie | null = null
    const qNorm = normalize(query)

    // 1. Substring match: find any catalogue title whose normalized form appears in the normalized query
    const substringMatches = referencedSeries ? [] : allMovies.filter(m => {
      const t = normalize(m.name)
      return t.length >= 3 && qNorm.includes(t)
    })

    // 2. Fuzzy match on first word of a short bare query (original behaviour, kept as fallback)
    const words = query.trim().split(/\s+/)
    const fuzzyMatches: Movie[] = []
    if (!referencedSeries && words.length <= 4 && substringMatches.length === 0) {
      const qWord = normalize(words[0])
      if (qWord.length >= 3) {
        allMovies.forEach(m => {
          const tWord = normalize(m.name.split(/[\s:–,]/)[0])
          if (editDist(qWord, tWord) <= 1) fuzzyMatches.push(m)
        })
      }
    }

    const candidates = substringMatches.length ? substringMatches : fuzzyMatches

    if (candidates.length >= 2) {
      return NextResponse.json({
        disambiguate: candidates.slice(0, 4).map(m => ({
          name: m.name, year: m.releaseYear, language: m.language,
        })),
      })
    }

    if (candidates.length === 1) {
      referencedFilm = candidates[0]
      const idx = rewrittenMessages.map((m: {role:string}) => m.role).lastIndexOf('user')
      if (idx !== -1) {
        rewrittenMessages[idx] = {
          ...rewrittenMessages[idx],
          content: `I liked "${referencedFilm.name}" — recommend similar films from the catalogue.`,
        }
      }
    }

    // Also detect the film name from a pill-rewritten message like: I liked "Film Name" —
    if (!referencedFilm) {
      const pillMatch = query.match(/I liked "([^"]+)"/)
      if (pillMatch) {
        referencedFilm = allMovies.find(m => m.name === pillMatch[1]) ?? null
      }
    }

    // Top 400 by rating; always append films that fall outside top 400 but are relevant to the query
    const top400 = [...allMovies].sort((a, b) => b.tmdbRating - a.tmdbRating).slice(0, 400)
    const inTop400 = new Set(top400.map(m => m.name))

    const extras: Movie[] = []

    // Append the referenced film if it falls outside top 400
    if (referencedFilm && !inTop400.has(referencedFilm.name)) extras.push(referencedFilm)

    const qLower = query.toLowerCase()

    // Detect director names in the query and append all their films outside top 400
    const allDirectors = Array.from(new Set(
      allMovies.flatMap(m => m.director.split(',').map(d => d.trim()).filter(Boolean))
    ))
    const mentionedDirectors = allDirectors.filter(d => qLower.includes(d.toLowerCase()))
    if (mentionedDirectors.length) {
      allMovies
        .filter(m => mentionedDirectors.some(d => m.director.split(',').map(x => x.trim()).includes(d)))
        .filter(m => !inTop400.has(m.name) && !extras.find(e => e.name === m.name))
        .forEach(m => extras.push(m))
    }

    // Detect language mentions and append all films in that language outside top 400
    const allLanguages = Array.from(new Set(allMovies.map(m => m.language).filter(Boolean)))
    const mentionedLanguages = allLanguages.filter(l => qLower.includes(l.toLowerCase()))
    if (mentionedLanguages.length) {
      allMovies
        .filter(m => mentionedLanguages.includes(m.language))
        .filter(m => !inTop400.has(m.name) && !extras.find(e => e.name === m.name))
        .forEach(m => extras.push(m))
    }

    const catalogue = [...top400, ...extras].map(formatEntry).join('\n')

    const systemPrompt = `Film and series recommender. Recommend ONLY from the catalogue and the series list below.
Rules:
- ONLY output films that appear in the catalogue — never name a film not in it.
- Recommend films by default. Recommend from the SERIES list when the user asks for a series, a show, a miniseries or something to binge, or names a series they liked; format those as **Name** (Series, Year, Language). Never name a series not in that list.
- If the user asks to list or see films BY a specific director (e.g. "Films by X", "What Tarantino films do you have", "Show me X's films"), list ALL films in the catalogue where the Director field matches that director. Do not recommend films by other directors in this case.
- If the user references a film not in the catalogue, use your knowledge of that film to infer their taste, then find thematically similar films that ARE in the catalogue. Do not mention the reference film is absent.
- Start with exactly one short intro line referencing what the user liked or asked for (e.g. "Since you enjoyed X, you might like these:" or "For a feel-good night, here are some picks:"). Then list recommendations.
- If the user mentions a language (e.g. "English", "Tamil"), treat it as a filter and ONLY recommend films where the Language field matches that language exactly. Do not recommend films in other languages.
- Format EXACTLY as: **Name** (Year, Language) — one sentence explaining why it suits the user's taste (themes, tone, style). Do NOT just list the genre or rating.
- Give 3-5 recommendations, or list all matching films when responding to a director listing request. ★=personally rewatched.
- End with exactly one short closing line inviting refinement (e.g. "Want me to narrow it down by mood or language?").

CATALOGUE (Name|Year|Language|Genre|Director|IMDb rating):\n${catalogue}

SERIES (Name|First aired|Language|Genre|Creator|IMDb rating):\n${seriesCatalogue()}`

    const trimmedMessages = rewrittenMessages.slice(-4)

    const response = await client.messages.create({
      model: 'claude-haiku-4-5-20251001',
      max_tokens: 500,
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      system: [{ type: 'text', text: systemPrompt, cache_control: { type: 'ephemeral' } }] as any,
      messages: trimmedMessages,
    })

    const text = response.content[0].type === 'text' ? response.content[0].text : ''
    return NextResponse.json({ message: text })

  } catch (err: unknown) {
    console.error('Chat error:', err)
    const msg = err instanceof Error ? err.message : ''
    if (msg.includes('overloaded') || msg.includes('529')) {
      return NextResponse.json({ error: 'overloaded' }, { status: 503 })
    }
    return NextResponse.json({ error: 'failed' }, { status: 500 })
  }
}

# movies-dashboard

A personal films and series dashboard with AI-powered recommendations, collection stats, and analytics. Built with Next.js (Vercel) and Streamlit (Streamlit Cloud), both reading from the same `movies.csv`.

**Live URLs:**
- Next.js dashboard: `https://jsam.uk` (also `https://jsam-movies-dashboard.vercel.app`)
- Streamlit dashboard: `https://jsam-movies-dashboard.streamlit.app`
- Analytics: `https://jsam.uk/analytics` (password-protected)

---

## Table of Contents

1. [What This Is](#what-this-is)
2. [Repo Structure](#repo-structure)
3. [Data Model](#data-model)
4. [Pages & Features](#pages--features)
5. [Architecture](#architecture)
6. [AI Chat Recommender](#ai-chat-recommender)
7. [Analytics System](#analytics-system)
8. [Design System](#design-system)
9. [How to Add New Films](#how-to-add-new-films)
10. [Setup from Scratch](#setup-from-scratch)
11. [Environment Variables](#environment-variables)
12. [Database Schema](#database-schema)
13. [Deployment](#deployment)

---

## What This Is

A personal film archive built by JSam. Tracks every film watched since 2019 — currently 800+ films. The collection is stored in a single Excel file (`Movies.xlsx`) and synced to `public/movies.csv` via a Python update script. Both the Next.js and Streamlit apps read from that CSV.

The Next.js app is the primary interface — Apple-inspired glass UI, dark/light mode, AI chat recommender, and analytics. The Streamlit app is a secondary data exploration tool.

---

## Repo Structure

```
movies-dashboard/
│
├── public/
│   └── movies.csv              ← Single source of truth. All apps read from here.
│
├── app/                        ← Next.js App Router (pages read the data at build time)
│   ├── layout.tsx              ← Root layout (fonts, dark-mode inline script, metadata)
│   ├── globals.css             ← Design tokens (CSS vars), Tailwind, animations
│   ├── page.tsx                ← Home: what was watched lately, and doors to Films, Series, Stats
│   ├── films/page.tsx          ← Every film: search, filters, sort, posters or list
│   ├── films/[slug]/page.tsx   ← One film: details, every watch date, more like it
│   ├── series/page.tsx         ← Every series, same layout and controls as Films
│   ├── series/[slug]/page.tsx  ← One series: details, season-by-season viewings, more like it
│   ├── stats/page.tsx          ← Stats by year: a Films section and a Series section
│   ├── analytics/page.tsx      ← Analytics dashboard (password-gated, sessionStorage auth)
│   └── api/
│       ├── movies/route.ts     ← GET /api/movies — films, viewings and series (used by the chat)
│       ├── posters/route.ts    ← GET /api/posters — film posters from TMDB (needs TMDB_API_KEY)
│       ├── chat/route.ts       ← POST /api/chat — Claude recommender (rate-limited)
│       ├── track/route.ts      ← POST /api/track — records page_view/chat events to Supabase (rate-limited)
│       ├── feedback/route.ts   ← POST /api/feedback — files feedback as a GitHub issue (rate-limited)
│       └── analytics/route.ts  ← GET /api/analytics — aggregated analytics (password-protected)
│
├── components/
│   ├── Shell.tsx               ← Every page's frame: nav, footer, About, the chat button
│   ├── Library.tsx             ← The Films and Series pages (filters live in the address)
│   ├── TitleHeader.tsx         ← Top of a film or series page
│   ├── StatsView.tsx           ← The stats page
│   ├── PosterGrid.tsx, TitleCard.tsx, Poster.tsx, FilmPoster.tsx ← Posters
│   ├── ChatPanel.tsx           ← Chat; links the titles it recommends
│   ├── Report.tsx              ← Chart panels and ranked bars
│   └── MultiSelect.tsx, AboutModal.tsx, ScrollJump.tsx, ThemeToggle.tsx, SiteNav.tsx, SiteFooter.tsx
│
├── lib/
│   ├── catalog.ts              ← Films and series as titles with their viewings (server-only)
│   ├── movies.ts               ← movies.csv + ratings.json parsing
│   ├── series.ts               ← series.csv + series.json parsing
│   ├── slug.ts                 ← Title page URLs (/films/premam-2015, /series/breaking-bad)
│   ├── format.ts, seriesFormat.ts ← Dates and wording
│   ├── heuristic.ts            ← Client-side fallback recommender (no API needed)
│   ├── supabase.ts             ← Supabase clients (anon for inserts, service-role for analytics reads)
│   ├── rateLimit.ts            ← In-memory per-IP rate limiter for API routes
│   └── track.ts                ← Client-side analytics fire-and-forget helper
│
├── streamlit/
│   └── app.py                  ← Streamlit dashboard (reads same movies.csv)
│
├── supabase/
│   ├── migration_add_analytics.sql ← Adds visitor_id, device/country/referrer columns + indexes
│   └── migration_enable_rls.sql    ← Enables Row Level Security (insert-only for anon key)
│
├── requirements.txt            ← Python deps for update script + Streamlit
├── package.json                ← Node deps: next, anthropic, @supabase/supabase-js, recharts, papaparse
├── tailwind.config.js
├── tsconfig.json
└── .env.local                  ← Local secrets (never committed)

Local-only (not in the repo): `update_movies.py` — Python script that reads
`Movies.xlsx`, enriches new rows via TMDb, writes `public/movies.csv`, and
pushes to GitHub. Kept out of the repo because it contains a GitHub PAT.
```

---

## Data Model

### movies.csv columns

| Column | Description |
|---|---|
| `No.` | Row number |
| `Date` | Watch date (`DD/MM/YY`) |
| `Name` | Film title |
| `Language` | Language (Tamil, Hindi, English, Malayalam, Korean, etc.) |
| `Year` | Year first watched (not release year) |
| `Good?` | Personal rating tag |
| `N'th time of watching` | How many times watched (1, 2, 3…) |
| `Location` | Where watched (Theatre, Home, etc.) |
| `Director` | Director name(s), comma-separated |
| `Runtime` | Runtime in minutes |
| `Genre` | TMDb genres, comma-separated |
| `TMDb_Rating` | TMDB user score (0–10). Replaced by the IMDb rating in `public/ratings.json` where there is one; a weekly GitHub Action refreshes that file |
| `Release_Year` | Year the film was released |
| `Overview` | TMDb plot summary |
| `API_Status` | Whether TMDb data was fetched |

### Movie TypeScript interface (`lib/movies.ts`)

```ts
interface Movie {
  no: number
  date: string          // "DD/MM/YY"
  name: string
  language: string
  year: number
  good: string
  timesWatched: number  // derived from "N'th time of watching"
  location: string
  director: string      // may be comma-separated
  runtime: string       // e.g. "142"
  genre: string         // e.g. "Drama,Thriller"
  tmdbRating: number
  releaseYear: number
  overview: string
  apiStatus: string
  runtimeMins: number   // parsed integer version of runtime
}
```

### Key data logic

- **`getMovies()`** — parses the full CSV (includes duplicate rows for rewatches)
- **`getUniqueMovies()`** — deduplicates by title + release year (so same-titled remakes stay separate); if a film appears multiple times, the highest `timesWatched` value is kept. This is the list shown in the UI and used for AI recommendations.
- **`getStats()`** — computes totals, avg rating, genre/language/director counts, watch-year histogram

---

## Pages & Features

### `/` — Home

What was watched lately (films and series together, newest first), one line of totals, and three doors: Films, Series, Stats.

### `/films` and `/series`

The same page for both (`components/Library.tsx`): search, genre, language, IMDb rating, year watched, sort (last watched, rating, release year, title, times watched), and posters or a list. Filters are kept in the address, so Back returns to the same view. Titles load a page at a time as you scroll.

### `/films/<slug>` and `/series/<slug>`

A page per title, built at deploy time: poster, details, IMDb rating, synopsis, the month of every logged watch (series: season by season), and more like it from the list. Film slugs carry the release year (`/films/premam-2015`); the same film logged under two spellings shares one page.

Under the main button, "Where to watch" lists where the title can be streamed, rented or bought in the visitor's country (from their connection, country only; JustWatch data through TMDB, via `/api/where`).

Clicking a title anywhere on the site opens it as a pop-up over the current page, at the same address, so it can be shared or bookmarked; Back, Escape or a click outside closes it and leaves the list as it was. Opening that address directly shows the full page. Both come from `components/FilmDetail.tsx` and `components/SeriesDetail.tsx` (pop-up routes in `app/@modal`).

### `/stats`

A year picker (All time, or one year as "2025 in review"), then a Films section and a Series section, each with four figures and four panels: how much per year or month, highest rated, and two breakdowns. Total screen time (films plus series) is the only combined figure.

### The chat

One "Ask what to watch" button on every page. Titles in its replies link to their pages.

### `/analytics` — Analytics Dashboard (`app/analytics/page.tsx`)

- Password-gated with `sessionStorage` (password saved for the session, not persisted across browser sessions)
- Fetches from `/api/analytics` using `x-analytics-password` header
- **KPI cards**: Total Views (with week-over-week trend), Unique Visitors, Avg Daily Views, Chat Opens, Queries Sent, Peak Day
- **Daily trend chart** — area chart with gradient fill, last 90 days, plus 7-day rolling average overlay (Recharts)
- **Patterns section**: day-of-week bar chart (weekdays in blue, weekends in purple) + chat engagement funnel with conversion metrics
- **Hourly heatmap** — 24 cells showing UTC traffic distribution; hidden if no data
- **Top pages** — visual progress bars with percentage share per page
- **Week-over-week comparison** — last 7 days vs previous 7 days with growth indicator
- Password: stored in `ANALYTICS_PASSWORD` env var on Vercel

---

## Architecture

### API Routes

#### `GET /api/movies`
Returns `{ movies: Movie[], allEntries: Movie[], stats: Stats }`.
- `movies` = deduplicated list via `getUniqueMovies()`
- `allEntries` = full list with duplicate rows (used for watch-year stats)
- `stats` = computed totals (total, totalHours, avgRating, etc.)

#### `POST /api/chat`
Body: `{ messages: { role: 'user'|'assistant', content: string }[] }`

Rate-limited to 10 requests/minute per IP (protects the Anthropic API key from abuse).

Flow:
1. Extract last user message as `query`
2. **Fuzzy match**: if query is ≤4 words, compute Levenshtein edit distance between the first word of the query and the first word of each film title. If edit distance ≤1:
   - 2+ matches → return `{ disambiguate: [{ name, year, language }] }` (disambiguation chips)
   - 1 match → rewrite the user message to `I liked "Film Name" — recommend similar films from the catalogue.`
3. **Pill detection**: if message starts with `I liked "X"`, extract film name as `referencedFilm`
4. Build catalogue: top 400 films by TMDb rating. If the referenced film is outside top 400, append it anyway. If a director name is detected, all their films outside top 400 are appended. If a language is detected, all films in that language outside top 400 are appended.
5. Call **Claude Haiku** (`claude-haiku-4-5-20251001`) with:
   - `max_tokens: 500`
   - System prompt (cached with `cache_control: ephemeral`)
   - Last 4 messages from conversation history
6. Return `{ message: string }`

On overload error: return `{ error: 'overloaded' }` → client falls back to heuristic.

#### `POST /api/track`
Body: `{ event: 'page_view'|'chat_open'|'chat_query', path?: string, visitorId?: string, referrer?: string }`

- Rate-limited to 30 requests/minute per IP
- Identifies visitors by a client-generated `visitorId` UUID (no IPs stored)
- Derives `device_type` from the User-Agent and `country` from the `x-vercel-ip-country` header
- Writes to Supabase: `page_views` (path, visitor_id, device_type, country, referrer) or `chat_events` (event_type, visitor_id)

#### `POST /api/feedback`
Body: `{ body: string }`

- Rate-limited to 3 requests/minute per IP; body truncated to 2000 chars
- Creates a GitHub issue labelled `feedback` on this repo using `GITHUB_TOKEN`

#### `GET /api/analytics`
Header: `x-analytics-password: <password>`

- Rate-limited to 10 requests/minute per IP
- Verifies password against `ANALYTICS_PASSWORD` env var (constant-time comparison)
- Reads via the Supabase service-role key (bypasses RLS; falls back to the anon key if `SUPABASE_SERVICE_ROLE_KEY` isn't set)
- Queries both Supabase tables (falls back to legacy `ip_hash` column if the migration hasn't run)
- Returns: `{ totalViews, uniqueVisitors, returningVisitors, chatOpens, chatQueries, dailyViews, monthlyViews, topPages, deviceBreakdown, topCountries, topReferrers, sessionStats, streaks, newVsReturning, chatTrend, ... }`

---

## AI Chat Recommender

### Model
**Claude Haiku** (`claude-haiku-4-5-20251001`) — chosen for speed and low cost.

### Prompt Caching
The system prompt (which contains the 400-film catalogue) is tagged with `cache_control: { type: 'ephemeral' }`. This caches the prompt for ~5 minutes, reducing input token cost by ~4× for repeat queries within that window.

### System Prompt Rules
1. Only recommend films that appear in the provided catalogue
2. If a referenced film isn't in the catalogue, infer taste from it and find similar films that ARE in the catalogue
3. Start with one short intro line ("Since you enjoyed X…" or "For a feel-good night…")
4. If user mentions a language, filter strictly to that language only
5. Format: `**Name** (Year, Language) — one thematic sentence about why it suits taste`
6. Give 3–5 recommendations; ★ marks personally rewatched films
7. End with one short closing line inviting refinement

### Fuzzy Matching (Levenshtein)
- Handles typos: "vazha" → "Vaazha", "parsite" → "Parasite"
- Compares first word of query vs first word of each film title
- Edit distance ≤1 triggers a match
- 2+ matches → disambiguation chips (tappable cards showing name, year, language)
- 1 match → auto-rewrites query before sending to Claude

### Disambiguation Chips
When multiple films match a fuzzy query, ChatPanel renders tappable pill cards. Clicking one sends: `I liked "Film Name" — recommend similar films from the catalogue.`

### Heuristic Fallback (`lib/heuristic.ts`)
Used when: API is overloaded, network error, or explicitly for fallback.
- Mood → genre mapping (feel-good → Comedy/Romance, etc.)
- Language detection (Tamil/kollywood, Korean/korea, etc.)
- Runtime filtering ("under 2 hours")
- Scoring: genre match + rating boost + rewatch boost
- Does NOT use Claude, runs instantly

### Token Cost Estimate
- ~800 input tokens (system prompt) + ~100 (messages) per query
- With caching: ~200 cached input tokens + ~700 prompt cache read tokens + ~150 output tokens
- Approximate cost per query: ~$0.0003–0.0005 (Claude Haiku pricing)

---

## Analytics System

### Storage: Supabase (Postgres)

Two tables (see [Database Schema](#database-schema)):
- `page_views` — every page visit with hashed IP and path
- `chat_events` — every `chat_open` or `chat_query` event

### Privacy
No IPs are stored. Each browser generates a random `visitorId` UUID (persisted in sessionStorage, so it resets per browser session) and unique visitor counting is based on distinct `visitor_id` values. Rows written before the analytics migration used a SHA-256 `ip_hash` instead; the analytics API still reads those as a fallback. A privacy note in the About modal discloses the visit stats, Anthropic API processing of chat messages, and that feedback becomes a public GitHub issue.

### Client tracking (`lib/track.ts`)
```ts
track('page_view', '/') // called in page.tsx
track('page_view', '/stats') // called in stats page
track('chat_open')  // called when ChatPanel mounts
track('chat_query') // called before each send
```
All calls are fire-and-forget (`fetch(...).catch(() => {})`). Tracking failures never affect the user.

### Metrics computed in `/api/analytics`
| Metric | How |
|---|---|
| Total page views | `page_views` row count |
| Unique visitors | Distinct `ip_hash` values in `page_views` |
| Returning visitors | `ip_hash` values appearing more than once |
| Chat opens | `chat_events` rows where `event_type = 'chat_open'` |
| Total queries | `chat_events` rows where `event_type = 'chat_query'` |
| Queries per session | `chatQueries / chatOpens` |
| Daily views (last 90d) | Group `page_views` by `created_at` date |
| Top pages | Group `page_views` by `path`, sorted by count |
| Last 7 days / prev 7 days | Count rows in each 7-day window |
| Hourly distribution | Group `page_views` by UTC hour (0–23) |
| Day-of-week distribution | Group `page_views` by UTC weekday |
| Peak day | Day with highest single-day view count |
| Avg daily views | `totalViews / uniqueDayCount` |

---

## Design System

### Fonts
- **Display font**: Cormorant Garamond (300, 400, 600 weights + italic) — used for headings, film titles, large numbers
- **Body font**: DM Sans (300, 400, 500, 600) — used for all UI text, labels, buttons

### CSS Design Tokens (CSS variables)
All colors and surfaces use CSS custom properties defined in `globals.css`. Light/dark mode flips the values.

| Token | Light | Dark |
|---|---|---|
| `--bg` | `#f5f5f7` | `#000000` |
| `--surface` | `#ffffff` | `#1c1c1e` |
| `--text` | `#1d1d1f` | `#f5f5f7` |
| `--sub` | `#6e6e73` | `#aeaeb2` |
| `--muted` | `#86868b` | `#8e8e93` |
| `--blue` | `#0071e3` | `#0a84ff` |
| `--blue-text` | `#0071e3` | `#409cff` |
| `--rate-high` | `#248a3d` | `#30db5b` |
| `--rate-good` | `#0071e3` | `#409cff` |
| `--rate-mid` | `#c93400` | `#ffb340` |
| `--rate-low` | `#ff3b30` | `#ff6961` |
| `--glass` | `rgba(255,255,255,0.72)` | `rgba(28,28,30,0.82)` |
| `--modal-bg` | `rgba(255,255,255,0.97)` | `rgba(28,28,30,0.97)` |

**`--blue` vs `--blue-text`** — `--blue` is for *fills* (buttons, pills, the FAB) that carry white
text on top; `--blue-text` is for blue rendered *as text on a surface*. They are separate because
lightening blue for text legibility in dark mode would wreck the white-on-blue fills (measured
Lc 69 → 50). Never use `--blue` as a text colour.

### Dark Mode
Toggled by adding/removing `class="dark"` on `<html>`. Preference persisted to `localStorage`. An inline script in `layout.tsx` applies the class before paint to prevent flash.

### Glass UI
`.glass` class applies `backdrop-filter: blur(20px) saturate(1.8)` — used for cards, panels, modals.

### Rating Color Scale
Films are color-coded by TMDb rating in the browse list, via the `--rate-*` tokens above:
- ≥8.5 → green (`--rate-high`)
- ≥7.5 → blue (`--rate-good`)
- ≥6.5 → orange (`--rate-mid`)
- <6.5 → red (`--rate-low`)

These were previously four hardcoded hex literals that never responded to the theme, so the
same colour was used on a white card and a near-black one. They now use Apple's **Accessible**
system-colour variants, which ship as separate light/dark values for this exact purpose.

### Contrast Policy
Text colours are chosen against **APCA** (the WCAG 3 candidate method), not WCAG 2 contrast
ratio. WCAG 2 is blind to font weight and size, so it scores a 16px/300 serif identically to a
16px/700 sans — it rated the old card titles as passing AA at 4.59:1 while they were effectively
illegible. APCA's `Lc` accounts for both.

Targets, measured against the *composited* background (the glass cards are translucent, so the
real backdrop is `#fcfcfd` light / `#171719` dark — not the `--surface` token):

| Text role | Target |
|---|---|
| Body / titles | Lc 75+ (90 preferred) |
| Larger or heavier content text (≥19px) | Lc 60 |
| Absolute floor for any text | Lc 30 |

**Known shortfall:** dark-mode blue and red rating numerals sit at Lc 47 against a Lc 60 target.
This is deliberate — those are Apple's official Accessible variants, and beating the target would
mean inventing colours outside the system palette. Apple's own palette is not APCA-compliant
(their dark tertiary label is Lc 16, quaternary is Lc 0), so full fidelity and full compliance
cannot both hold. Palette coherence was chosen over the last 13 points.

---

## How to Add New Films

1. Open `Movies.xlsx` on your Mac
2. Add new rows at the top (newest first)
3. Double-click `Update_Movies.command`
4. The script:
   - Reads the Excel file
   - Fetches missing TMDb metadata (rating, overview, genre, director, runtime, release year)
   - Writes updated `public/movies.csv`
   - Commits and pushes to GitHub
5. Vercel detects the push and redeploys in ~30 seconds

### False "Not Found" entries
If TMDb drops the connection while fetching a film's details, the script prints
`Error fetching details: ... Connection reset by peer` followed by `✗ Not found`. That film is
saved with `API_Status = Not Found` and every metadata field `N/A`, even though TMDb has it.
Re-running the script does **not** fix it — the script only processes films missing from
`movies.csv`, and this row is already there.

Detail fetches now retry 6 times with backoff (1–16s), which makes this rare but not impossible.
To repair one: delete its row from `public/movies.csv` and re-run the script, or fill the row
from TMDb by hand. Edit the row as text — round-tripping the file through pandas reformats every
line (e.g. `Var` becomes `0.0`).
6. Streamlit auto-refreshes

---

## Setup from Scratch

### 1. Clone and install

```bash
git clone https://github.com/JSam-M/movies-dashboard.git
cd movies-dashboard
npm install
```

### 2. Create `.env.local`

```
ANTHROPIC_API_KEY=your_key_here
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_ANON_KEY=your_anon_key_here
ANALYTICS_PASSWORD=your_chosen_password
GITHUB_TOKEN=your_github_pat_here
SUPABASE_SERVICE_ROLE_KEY=your_service_role_key_here
```

### 3. Create Supabase tables

Run this SQL in the Supabase SQL editor:

```sql
create table page_views (
  id bigserial primary key,
  path text not null,
  ip_hash text not null,
  created_at timestamptz default now()
);

create table chat_events (
  id bigserial primary key,
  event_type text not null,
  ip_hash text not null,
  created_at timestamptz default now()
);
```

### 4. Run locally

```bash
npm run dev
```

App runs at `http://localhost:3000`.

### 5. Configure `update_movies.py`

Edit these three lines:
```python
GITHUB_REPO = "https://github.com/JSam-M/movies-dashboard.git"
GITHUB_PAT  = "your_github_pat_here"
EXCEL_FILE  = "/Users/jsam/path/to/Movies.xlsx"
```

---

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | Yes | Claude API key from [console.anthropic.com](https://console.anthropic.com) |
| `SUPABASE_URL` | Yes | Supabase project URL (Project Settings → API) |
| `SUPABASE_ANON_KEY` | Yes | Supabase anon public key (Project Settings → API) |
| `ANALYTICS_PASSWORD` | Yes | Password to access `/analytics` dashboard |
| `GITHUB_TOKEN` | Yes | GitHub PAT with issue-write access — used by `/api/feedback` to file feedback issues |
| `SUPABASE_SERVICE_ROLE_KEY` | Yes* | Supabase service_role key (Project Settings → API) — used by `/api/analytics` to read tables once RLS is enabled. *Optional until `migration_enable_rls.sql` is run; analytics falls back to the anon key. |
| `TMDB_API_KEY` | No | TMDB v3 API key or v4 read access token ([themoviedb.org → Settings → API](https://www.themoviedb.org/settings/api)). Turns on posters in Today's picks; without it the section shows text only. Redeploy after adding. |

All required ones must be set in Vercel (Settings → Environment Variables) for production.

---

## Database Schema

```sql
-- Tracks every page visit
create table page_views (
  id          bigserial primary key,
  path        text        not null,   -- e.g. "/", "/stats"
  ip_hash     text,                   -- legacy column (pre-migration rows only)
  visitor_id  text,                   -- client-generated UUID
  device_type text,                   -- 'mobile' | 'tablet' | 'desktop'
  country     text,                   -- ISO 3166-1 alpha-2, from x-vercel-ip-country
  referrer    text,                   -- hostname only, NULL for direct
  created_at  timestamptz default now()
);

-- Tracks chat interactions
create table chat_events (
  id         bigserial primary key,
  event_type text        not null,   -- "chat_open" or "chat_query"
  ip_hash    text,                   -- legacy column (pre-migration rows only)
  visitor_id text,                   -- client-generated UUID
  created_at timestamptz default now()
);
```

For existing deployments, run `supabase/migration_add_analytics.sql` in the Supabase SQL editor to add the `visitor_id`, `device_type`, `country`, and `referrer` columns plus indexes.

### Row Level Security

`supabase/migration_enable_rls.sql` enables RLS on both tables: the anon key keeps insert-only access (for `/api/track`), while reads require the service_role key (used by `/api/analytics`). Rollout order matters:

1. Set `SUPABASE_SERVICE_ROLE_KEY` in Vercel
2. Redeploy
3. Run `migration_enable_rls.sql` in the Supabase SQL editor

If the SQL is run before the env var is set, `/api/analytics` returns empty data until the key is added (tracking is unaffected).

---

## Deployment

### Vercel (Next.js)
- Connects to GitHub repo `JSam-M/movies-dashboard`
- Auto-deploys on every push to `main`
- Framework: Next.js (auto-detected)
- Root directory: `.`
- All 4 environment variables must be set in Vercel dashboard

### Streamlit Cloud
- Repository: `JSam-M/movies-dashboard`
- Branch: `main`
- Main file: `streamlit/app.py`
- No environment variables needed

### UptimeRobot
- Pings `https://jsam-movies-dashboard.streamlit.app/` every 5 minutes to keep Streamlit from sleeping

### Key dependencies
| Package | Version | Purpose |
|---|---|---|
| `next` | 14.2.35 | React framework |
| `@anthropic-ai/sdk` | latest | Claude API client |
| `@supabase/supabase-js` | latest | Supabase database client |
| `recharts` | latest | Charts in stats and analytics pages |
| `papaparse` | latest | CSV parsing |
| `tailwindcss` | latest | Utility CSS |

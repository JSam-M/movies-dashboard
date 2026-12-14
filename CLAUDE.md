# CLAUDE.md

## Git workflow
- The owner is the only person working on this repo. Commit and push straight to `main` without asking first, and no pull requests are needed.
- Before pushing, fetch `origin/main`. If it has moved (the movie updater commits to it), merge it in rather than force-pushing.

## Things that aren't obvious from the code
- `public/movies.csv` is written by an external updater ("JSam Movie Updater" commits). Don't hand-edit it unless asked.
- `next build` needs `SUPABASE_URL`, `SUPABASE_ANON_KEY` and `SUPABASE_SERVICE_ROLE_KEY` set, or it fails collecting data for `/api/analytics`. Placeholder values are fine for local builds.
- Posters come from TMDB via `/api/posters` and only show when `TMDB_API_KEY` is set (it is in Vercel). That route must stay `force-dynamic`.
- Ratings: `public/ratings.json` holds IMDb ratings that override the CSV's `TMDb_Rating`. Where IMDb has none, the film's current TMDB score (stored in the same file) stands in, then the CSV score. The site labels every rating IMDb and never mentions TMDB or OMDb for ratings (the owner's choice); the TMDB credit in the About box stays because TMDB's API terms require it for the posters. The "Update IMDb ratings" GitHub Action (`scripts/update-ratings.mjs`) rewrites the file every Monday, and whenever `data/imdb-ids.json` changes on main: TMDB finds each IMDb id once, OMDb gives the rating. `data/imdb-ids.json` pins IMDb ids (`"Name|Release year": "tt…"`) for films the lookup gets wrong; pins always win, and a pinned film also takes its description, genre, director, runtime and year from that entry (stored as `meta`). A pin can be `{ "imdb": "tt…", "details": false }` to take only the rating (Gangs of Wasseypur Part 2 uses IMDb's whole-film entry); a pin that is a series on TMDB (Navarasa) is stored with `tmdbType: "tv"`. The "Check film matches" Action (`scripts/check-matches.mjs`) writes `data/match-report.md`, flagging matches that don't fit the logged language, year or watch date. Needs the `TMDB_API_KEY` and `OMDB_API_KEY` repository secrets. Don't hand-edit `ratings.json`.
- Deploys are on Vercel: a push to `main` redeploys jsam.uk.

- Series: `public/series.csv` is the series log (one row per viewing: Name, Seasons such as `4` or `1-5` or blank for the whole show as it stood, Started/Finished as dd/mm/yy, N'th time, Year for undated rows, optional IMDb_ID to fix a wrong match). The "Update series" Action (`scripts/update-series.mjs`) fills `public/series.json` with each show's details, poster and IMDb rating whenever the CSV changes, and refreshes everything on Tuesdays; `data/series-report.md` lists every match. Don't hand-edit `series.json`. Pages read both at build time; `/api/movies` also returns the log as `series` for the chat.

- Site structure: Home (`/`: "A life on screen" with the ask box and Last watched, Today's picks, then "Where to start" lists for someone looking for something to watch), Films (`/films`), Series (`/series`), Stats (`/stats`), and a static page per title (`/films/<name>-<year>`, `/series/<name>`, slugs from `lib/slug.ts`). Films and Series share `components/Library.tsx` and must stay identical in layout and controls. `lib/catalog.ts` is the one view of the data the pages use. Every page wraps itself in `components/Shell.tsx` (nav, footer with About, the single chat button). Stats keep films and series in separate sections; total screen time is the only combined figure.

- Privacy: never show or ship the day anything was watched. Month and year is the finest the site goes (`monthLabel`, `toMonth` in `lib/format.ts`), in rendered text and in any data sent to the browser. `/api/movies` carries no watch dates, and `middleware.ts` returns 404 for `/movies.csv` and `/series.csv`.

## Design rules
- Tokens live in `app/globals.css`. Use them, not raw hex.
- Fonts: Bodoni Moda (display) and Libre Franklin (text), self-hosted from `app/fonts` via `next/font/local` in `app/layout.tsx` (not `next/font/google`: a Google Fonts hiccup once failed a Vercel build).
- The red `--accent` marks only the one main action per screen. Everything else is ink and paper.
- No gradients, glass effects, small uppercase eyebrow labels, pill metadata or decorative colour. Keep text at 13px or larger and every text pair at WCAG AA contrast.

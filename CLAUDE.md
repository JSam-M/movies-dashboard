# CLAUDE.md

## Git workflow
- The owner is the only person working on this repo. Commit and push straight to `main` without asking first, and no pull requests are needed.
- Before pushing, fetch `origin/main`. If it has moved (the movie updater commits to it), merge it in rather than force-pushing.

## Things that aren't obvious from the code
- `public/movies.csv` is written by an external updater ("JSam Movie Updater" commits). Don't hand-edit it unless asked.
- `next build` needs `SUPABASE_URL`, `SUPABASE_ANON_KEY` and `SUPABASE_SERVICE_ROLE_KEY` set, or it fails collecting data for `/api/analytics`. Placeholder values are fine for local builds.
- Posters come from TMDB via `/api/posters` and only show when `TMDB_API_KEY` is set (it is in Vercel). That route must stay `force-dynamic`.
- Ratings are TMDB user scores, not IMDb. `public/tmdb-ratings.json` overrides the CSV's `TMDb_Rating`; the "Update TMDB ratings" GitHub Action rewrites it every Monday and needs the `TMDB_API_KEY` repository secret. Don't hand-edit it.
- Deploys are on Vercel: a push to `main` redeploys jsam.uk.

## Design rules
- Tokens live in `app/globals.css`. Use them, not raw hex.
- Fonts: Bodoni Moda (display) and Libre Franklin (text), loaded via `next/font` in `app/layout.tsx`.
- The red `--accent` marks only the one main action per screen. Everything else is ink and paper.
- No gradients, glass effects, small uppercase eyebrow labels, pill metadata or decorative colour. Keep text at 13px or larger and every text pair at WCAG AA contrast.

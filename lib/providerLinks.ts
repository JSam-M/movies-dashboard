// Where clicking a streaming service on a title takes the visitor. TMDB's API gives no direct link to a
// title on each service, so we open the service's own search for the title, which shows it at or near the
// top. Services not listed here (or not yet checked) go to TMDB's watch page for the title instead, which
// links out to each service through JustWatch.

const q = encodeURIComponent

// Matched against TMDB's provider name, first match wins. Keep the patterns specific.
const SEARCH: [RegExp, (title: string) => string][] = [
  [/^netflix/i, t => `https://www.netflix.com/search?q=${q(t)}`],
  [/^(amazon prime video|amazon video|prime video)/i, t => `https://www.primevideo.com/search?phrase=${q(t)}`],
  [/^apple tv/i, t => `https://tv.apple.com/search?term=${q(t)}`],
  [/^google play/i, t => `https://play.google.com/store/search?q=${q(t)}&c=movies`],
  [/^youtube/i, t => `https://www.youtube.com/results?search_query=${q(t)}`],
  [/^disney/i, t => `https://www.disneyplus.com/search?q=${q(t)}`],
  [/^hulu/i, t => `https://www.hulu.com/search?q=${q(t)}`],
  [/^bbc iplayer/i, t => `https://www.bbc.co.uk/iplayer/search?q=${q(t)}`],
  [/^channel ?4/i, t => `https://www.channel4.com/search?q=${q(t)}`],
  [/^mubi/i, t => `https://mubi.com/search/films?query=${q(t)}`],
  [/^crunchyroll/i, t => `https://www.crunchyroll.com/search?q=${q(t)}`],
  [/hotstar/i, t => `https://www.hotstar.com/in/explore?search_query=${q(t)}`],
  [/^zee5/i, t => `https://www.zee5.com/search?q=${q(t)}`],
  [/^tubi/i, t => `https://tubitv.com/search/${q(t)}`],
]

/** Link for one service: its search for the title, or the fallback (TMDB's watch page). */
export function providerLink(provider: string, title: string, fallback: string | null): string | null {
  const hit = SEARCH.find(([re]) => re.test(provider))
  return hit ? hit[1](title) : fallback
}

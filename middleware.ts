import { NextResponse } from 'next/server'

// The raw logs hold the exact day each title was watched. Pages read them at build time;
// nobody should be able to download them from the site.
export function middleware() {
  return new NextResponse('Not found', { status: 404 })
}

export const config = { matcher: ['/movies.csv', '/series.csv'] }

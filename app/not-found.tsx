import Link from 'next/link'

export const metadata = { title: 'Not on the list' }

export default function NotFound() {
  return (
    <main className="min-h-screen max-w-[1200px] mx-auto px-4 sm:px-8 flex flex-col justify-center" style={{ paddingBlock: 'var(--s-9)' }}>
      <p className="num" style={{ color: 'var(--text-muted)' }}>Error 404</p>
      <h1 className="font-display" style={{ fontSize: 'var(--step-display)', lineHeight: 0.95, marginTop: 'var(--s-3)' }}>
        This reel is <em>missing</em>
      </h1>
      <p className="measure" style={{ fontSize: 'var(--step-1)', color: 'var(--text-muted)', marginTop: 'var(--s-5)' }}>
        There&apos;s no page at this address. It may have moved, or the link was mistyped.
      </p>
      <div className="flex flex-wrap gap-3" style={{ marginTop: 'var(--s-6)' }}>
        <Link href="/" className="btn btn-primary no-underline">Back to the collection</Link>
        <Link href="/stats" className="btn no-underline">See the stats</Link>
      </div>
    </main>
  )
}

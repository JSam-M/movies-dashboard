import Link from 'next/link'

export default function SiteFooter({ total, note }: { total?: number; note?: string }) {
  return (
    <footer style={{ background: 'var(--sunk)', marginTop: 'var(--s-9)' }}>
      <div className="max-w-[1200px] mx-auto px-4 sm:px-8 flex flex-col sm:flex-row sm:items-end justify-between gap-6"
        style={{ paddingTop: 'var(--s-7)', paddingBottom: 'var(--s-8)' }}>
        <div>
          <p className="font-display" style={{ fontSize: 'var(--step-3)', lineHeight: 1.1 }}>Films &amp; Series</p>
          <p className="num" style={{ color: 'var(--text-muted)', marginTop: 'var(--s-2)' }}>
            {note ?? `${total} films logged since 2019.`}
          </p>
        </div>
        <nav aria-label="Footer" className="flex gap-6">
          <Link href="/" className="link">Collection</Link>
          <Link href="/series" className="link">Series log</Link>
          <Link href="/stats" className="link">Stats</Link>
        </nav>
      </div>
    </footer>
  )
}

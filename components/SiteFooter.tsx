import Link from 'next/link'

export default function SiteFooter({ note, onAbout }: { note: string; onAbout?: () => void }) {
  return (
    <footer style={{ background: 'var(--sunk)', marginTop: 'var(--s-9)' }}>
      <div className="max-w-[1200px] mx-auto px-4 sm:px-8 flex flex-col sm:flex-row sm:items-end justify-between gap-6"
        style={{ paddingTop: 'var(--s-7)', paddingBottom: 'var(--s-8)' }}>
        <div>
          <p className="font-display" style={{ fontSize: 'var(--step-3)', lineHeight: 1.1 }}>Films &amp; Series</p>
          <p className="num" style={{ color: 'var(--text-muted)', marginTop: 'var(--s-2)' }}>{note}</p>
        </div>
        <nav aria-label="Footer" className="flex flex-wrap gap-x-6 gap-y-2 items-center">
          <Link href="/films" className="link">Films</Link>
          <Link href="/series" className="link">Series</Link>
          <Link href="/stats" className="link">Stats</Link>
          {onAbout && <button type="button" onClick={onAbout} className="link" style={{ background: 'none', border: 0, padding: 0, font: 'inherit', minHeight: 44 }}>About</button>}
        </nav>
      </div>
    </footer>
  )
}

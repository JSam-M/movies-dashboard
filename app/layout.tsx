import type { Metadata, Viewport } from 'next'
import { Bodoni_Moda, Libre_Franklin } from 'next/font/google'
import './globals.css'

// Bodoni: the didone of film title cards and repertory posters.
// Libre Franklin: Franklin Gothic, the face newspapers set cinema listings in.
const display = Bodoni_Moda({
  subsets: ['latin'],
  style: ['normal', 'italic'],
  display: 'swap',
  preload: true,
  // next/font has no metric overrides for Bodoni Moda; fall back to Georgia as-is
  adjustFontFallback: false,
  fallback: ['Didot', 'Georgia', 'serif'],
  variable: '--font-bodoni',
})
const text = Libre_Franklin({
  subsets: ['latin'],
  weight: ['400', '500', '600'],
  display: 'swap',
  preload: true,
  variable: '--font-franklin',
})

export const metadata: Metadata = {
  title: { default: 'Film Collection', template: '%s — Film Collection' },
  description: 'A personal log of every film watched since 2019, with recommendations drawn only from that list.',
  icons: {
    icon: [
      { url: '/favicon.svg', type: 'image/svg+xml' },
      { url: '/favicon.png', type: 'image/png', sizes: '32x32' },
    ],
    apple: '/apple-touch-icon.png',
  },
}

export const viewport: Viewport = {
  width: 'device-width',
  initialScale: 1,
  themeColor: [
    { media: '(prefers-color-scheme: light)', color: '#f1f2f4' },
    { media: '(prefers-color-scheme: dark)',  color: '#101113' },
  ],
}

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${display.variable} ${text.variable}`} style={{ touchAction: 'manipulation' }} suppressHydrationWarning>
      <body>
        <script dangerouslySetInnerHTML={{ __html: `
          (function(){
            try {
              var s = localStorage.getItem('theme');
              var p = window.matchMedia('(prefers-color-scheme: dark)').matches;
              if (s === 'dark' || (!s && p)) document.documentElement.classList.add('dark');
            } catch(e){}
          })();
        `}} />
        {children}
      </body>
    </html>
  )
}

import type { Metadata, Viewport } from 'next'
import localFont from 'next/font/local'
import './globals.css'
import ChatProvider from '@/components/ChatProvider'

// Bodoni: the didone of film title cards and repertory posters.
// Libre Franklin: Franklin Gothic, the face newspapers set cinema listings in.
// Both are served from app/fonts (OFL, via Fontsource) rather than fetched from
// Google at build time, so a Google Fonts hiccup can't fail a deploy.
const display = localFont({
  src: [
    { path: './fonts/bodoni-moda-latin-wght-normal.woff2', weight: '400 900', style: 'normal' },
    { path: './fonts/bodoni-moda-latin-wght-italic.woff2', weight: '400 900', style: 'italic' },
  ],
  display: 'swap',
  preload: true,
  // no metric overrides for Bodoni Moda; fall back to Georgia as-is
  adjustFontFallback: false,
  fallback: ['Didot', 'Georgia', 'serif'],
  variable: '--font-bodoni',
})
const text = localFont({
  src: [{ path: './fonts/libre-franklin-latin-wght-normal.woff2', weight: '100 900', style: 'normal' }],
  display: 'swap',
  preload: true,
  fallback: ['Franklin Gothic Book', 'Helvetica Neue', 'Arial', 'sans-serif'],
  variable: '--font-franklin',
})

export const metadata: Metadata = {
  title: { default: 'Films & Series', template: '%s — Films & Series' },
  description: 'A personal log of every film and series watched since 2019, with recommendations drawn only from that list.',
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

// `modal` is the pop-up slot (app/@modal): a film or series opened from a list shows there, over the page.
export default function RootLayout({ children, modal }: { children: React.ReactNode; modal: React.ReactNode }) {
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
        <ChatProvider>
          {children}
          {modal}
        </ChatProvider>
      </body>
    </html>
  )
}

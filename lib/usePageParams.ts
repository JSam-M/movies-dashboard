'use client'

import { useRef } from 'react'
import { usePathname, useSearchParams } from 'next/navigation'

/**
 * The page's own address and search params. While a title pop-up is open over the page, the address
 * is the title's, so this keeps returning what the page had: its filters don't reset behind the pop-up.
 */
export function usePageParams() {
  const pathname = usePathname()
  const params = useSearchParams()
  const own = useRef(pathname)
  const last = useRef(params)
  if (pathname === own.current) last.current = params
  return { pathname: own.current, params: last.current }
}

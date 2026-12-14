'use client'

import { useAsk } from '@/components/Shell'

/** A title page's main action: ask the chat for more like this one. */
export default function AskMore({ title }: { title: string }) {
  const ask = useAsk()
  return (
    <button type="button" className="btn btn-primary" onClick={() => ask(`I loved ${title}. What else would I like?`)}>
      Ask for more like this
    </button>
  )
}

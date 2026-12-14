'use client'

import { useRouter } from 'next/navigation'
import { useAsk } from '@/components/ChatProvider'
import { useInModal } from '@/components/TitleModal'

/** A title's main action: ask the chat for more like this one. In the pop-up, the pop-up closes first. */
export default function AskMore({ title }: { title: string }) {
  const ask = useAsk()
  const inModal = useInModal()
  const router = useRouter()
  const go = () => {
    if (inModal) router.back()
    ask(`I loved ${title}. What else would I like?`)
  }
  return (
    <button type="button" className="btn btn-primary" onClick={go}>
      Ask for more like this
    </button>
  )
}

'use client'

import { createContext, useContext, useState } from 'react'
import ChatPanel from '@/components/ChatPanel'

interface Chat { ask: (question?: string) => void; open: boolean }
const ChatContext = createContext<Chat>({ ask: () => {}, open: false })

/** Open the chat, optionally with a question already asked. */
export const useAsk = () => useContext(ChatContext).ask
export const useChatOpen = () => useContext(ChatContext).open

/** The chat lives above every page and pop-up, so it stays open while you move around. */
export default function ChatProvider({ children }: { children: React.ReactNode }) {
  const [open, setOpen] = useState(false)
  const [question, setQuestion] = useState('')
  const ask = (q = '') => { setQuestion(q); setOpen(true) }
  return (
    <ChatContext.Provider value={{ ask, open }}>
      {children}
      {open && <ChatPanel key={question} initialMessage={question} onClose={() => { setOpen(false); setQuestion('') }} />}
    </ChatContext.Provider>
  )
}

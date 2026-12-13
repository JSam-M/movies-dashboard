'use client'

import { useState, useRef, useEffect, useId } from 'react'

interface Props {
  options: string[]
  selected: string[]
  onChange: (selected: string[]) => void
  placeholder?: string
  label: string
}

export default function MultiSelect({ options, selected, onChange, placeholder = 'Type to search', label }: Props) {
  const [query, setQuery] = useState('')
  const [open, setOpen]   = useState(false)
  const ref   = useRef<HTMLDivElement>(null)
  const id    = useId()

  useEffect(() => {
    const handler = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false)
    }
    document.addEventListener('mousedown', handler)
    return () => document.removeEventListener('mousedown', handler)
  }, [])

  const pool = options.filter(o => o !== 'All')
  const visible = (query ? pool.filter(o => o.toLowerCase().includes(query.toLowerCase())) : pool).slice(0, 20)

  const toggle = (opt: string) =>
    onChange(selected.includes(opt) ? selected.filter(s => s !== opt) : [...selected, opt])

  return (
    <div ref={ref} style={{ position: 'relative' }}
      onKeyDown={e => { if (e.key === 'Escape') setOpen(false) }}>
      <label htmlFor={`${id}-input`} className="label">{label}</label>

      {selected.length > 0 && (
        <ul className="flex flex-wrap" style={{ gap: 'var(--s-1)', marginBottom: 'var(--s-2)' }} aria-label={`Selected ${label.toLowerCase()}`}>
          {selected.map(s => (
            <li key={s}>
              <button type="button" onClick={() => toggle(s)} className="btn"
                style={{ minHeight: '36px', padding: '0 var(--s-3)', fontSize: 'var(--step--1)', background: 'var(--text)', color: 'var(--bg)', borderColor: 'var(--text)' }}
                aria-label={`Remove ${s}`}>
                {s} <span aria-hidden="true">×</span>
              </button>
            </li>
          ))}
        </ul>
      )}

      <input
        id={`${id}-input`}
        className="field"
        role="combobox"
        aria-expanded={open}
        aria-controls={`${id}-list`}
        autoComplete="off"
        placeholder={placeholder}
        value={query}
        onChange={e => { setQuery(e.target.value); setOpen(true) }}
        onFocus={() => setOpen(true)}
      />

      {open && (
        <ul id={`${id}-list`} role="listbox" aria-multiselectable="true" aria-label={label}
          className="dialog animate-fade-in"
          style={{ position: 'absolute', top: 'calc(100% + 4px)', left: 0, right: 0, zIndex: 100, maxHeight: '264px', overflowY: 'auto', padding: 'var(--s-1)' }}>
          {visible.length === 0 && (
            <li style={{ padding: 'var(--s-3)', color: 'var(--text-muted)' }}>No match for &ldquo;{query}&rdquo;</li>
          )}
          {visible.map(opt => {
            const isSelected = selected.includes(opt)
            return (
              <li key={opt} role="option" aria-selected={isSelected}>
                <button type="button" className="row-btn flex items-center justify-between"
                  style={{ minHeight: '44px', padding: '0 var(--s-3)', borderRadius: 'var(--r-s)', fontWeight: isSelected ? 600 : 400 }}
                  onClick={() => { toggle(opt); setQuery('') }}>
                  {opt}
                  {isSelected && (
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
                      <polyline points="20 6 9 17 4 12"/>
                    </svg>
                  )}
                </button>
              </li>
            )
          })}
        </ul>
      )}
    </div>
  )
}

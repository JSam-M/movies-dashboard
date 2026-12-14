/** A small reindeer in the page's ink, standing on the rule above Home's holiday shelf (December only). */
export default function Reindeer({ className = '', style }: { className?: string; style?: React.CSSProperties }) {
  return (
    <svg viewBox="0 0 160 126" aria-hidden="true" focusable="false" className={className} style={{ color: 'var(--text)', ...style }}>
      <g fill="currentColor">
        <path d="M38 60 C40 52 52 50 66 51 C82 52 96 50 106 46 C112 42 118 36 122 30 C124 27 128 26 131 28 L146 38 C149 40 149 44 146 45 L134 46 C130 47 126 50 124 54 C121 60 118 66 116 72 C115 76 113 80 110 82 C109 80 108 79 107 79 L108 100 L107 122 L104 123 L104 101 L102 84 L100 84 L100 101 L98 123 L95 123 L96 100 L95 82 C85 84 70 84 60 82 C59 90 61 96 60 100 L62 122 L59 123 L56 101 L54 88 L52 88 L50 101 L49 122 L46 123 L46 100 C44 94 40 86 40 78 C36 72 35 66 38 60 Z" />
        <path d="M38 60 C34 57 31 59 32 63 C35 63 37 62 38 61 Z" />
        <path d="M124 30 C119 26 114 27 112 31 C116 32 121 32 124 31 Z" />
      </g>
      <g fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round">
        <path d="M124 28 C120 18 114 10 104 6 M116 15 C111 14 106 16 102 19 M110 9 C109 4 111 1 114 0" />
        <path d="M128 27 C130 18 136 11 144 8 M134 16 C138 13 140 9 140 4 M139 11 C143 11 147 13 150 16 M129 24 C133 24 136 26 138 30" />
      </g>
      <circle cx="133" cy="33" r="1.3" fill="var(--bg)" />
    </svg>
  )
}

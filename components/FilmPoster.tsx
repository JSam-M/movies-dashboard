'use client'

import { useEffect } from 'react'
import Poster from '@/components/Poster'
import { usePosters } from '@/lib/usePosters'

/** One film's poster, looked up by its list key. */
export default function FilmPoster({ posterKey, title, width, postersOn }: { posterKey: string; title: string; width: number; postersOn: boolean }) {
  const { posters, requestPosters } = usePosters(postersOn)
  useEffect(() => { requestPosters([posterKey]) }, [posterKey, requestPosters])
  return <Poster path={postersOn ? posters[posterKey] : null} title={title} width={width} eager fluid />
}

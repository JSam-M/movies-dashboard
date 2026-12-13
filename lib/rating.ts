import type { Movie } from '@/lib/movies'

/** Where one film's rating came from, for labels: "IMDb" or "TMDB". */
export const ratingName = (m: Pick<Movie, 'ratingSource'>) => (m.ratingSource === 'imdb' ? 'IMDb' : 'TMDB')

/** Label for a list of films: IMDb once most of them carry an IMDb rating. */
export const listRatingName = (movies: Pick<Movie, 'ratingSource'>[]) =>
  movies.filter(m => m.ratingSource === 'imdb').length * 2 >= movies.length && movies.length > 0 ? 'IMDb' : 'TMDB'

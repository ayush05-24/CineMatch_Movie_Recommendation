"""
Command-line inference and quick evaluation helper for CineMatch v3 models.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from recommender.engine import MovieRecommenderEngine


def print_recommendations(results, show_scores: bool = False) -> None:
    if "error" in results:
        print(f"\nError: {results['error']}")
        suggestions = results.get("suggestions")
        if isinstance(suggestions, list) and suggestions:
            print("Did you mean:")
            for suggestion in suggestions[:5]:
                print(f"  - {suggestion}")
        return

    print("\n" + "=" * 96)
    print(f"Recommendations for: {results['query_movie']}")
    if results.get("corrected_from"):
        print(f"(Auto-corrected from '{results['corrected_from']}')")
    details = results.get("query_details", {})
    genres = ", ".join(details.get("genres", [])[:3]) if details.get("genres") else "N/A"
    print(
        f"Source: {details.get('production', 'N/A')} | "
        f"{details.get('rating', 'N/A')} | {genres} | latency={results.get('latency_ms', 0)} ms"
    )
    print("=" * 96)

    for item in results["recommendations"]:
        genres = ", ".join(item["genres"][:3]) if item["genres"] else "N/A"
        reasons = " · ".join(item.get("match_reasons", [])[:2])
        dirs = f" | Dir: {', '.join(item['directors'][:1])}" if item.get("directors") else ""
        score = f" | {item['match_pct']}% match" if show_scores else ""
        print(f"{item['rank']:>2}. {item['display_title']}")
        print(f"    {item['rating']} ({item['votes']} votes) | {item['release_date']}{dirs}{score}")
        print(f"    {genres} | {item['production']} | {reasons}")
        if item.get("imdb_link"):
            print(f"    {item['imdb_link']}")


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Query a trained CineMatch v3 model.")
    parser.add_argument("--model-dir", default="./training/models", help="Directory with v3 artifacts.")
    parser.add_argument("--movie", default="Inception", help="Movie title to query.")
    parser.add_argument("--mood", default="", help="Optional free-text mood/plot description.")
    parser.add_argument("--count", type=int, default=10, help="Number of recommendations.")
    parser.add_argument("--min-rating", type=float, default=None, help="Optional minimum rating.")
    parser.add_argument("--min-year", type=int, default=None, help="Optional minimum release year.")
    parser.add_argument("--max-year", type=int, default=None, help="Optional maximum release year.")
    parser.add_argument(
        "--mode",
        choices=["balanced", "hidden_gems", "critics", "pure_similarity"],
        default="balanced",
        help="Discovery ranking mode.",
    )
    parser.add_argument(
        "--genre",
        action="append",
        default=None,
        help="Optional genre filter. Repeat to provide multiple genres.",
    )
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    recommender = MovieRecommenderEngine(model_dir=args.model_dir)
    print(f"Loaded {recommender.n_movies:,} titles ({recommender.backend})")

    results = recommender.get_recommendations(
        movie_title="" if args.mood else args.movie,
        n_recommendations=args.count,
        min_year=args.min_year,
        max_year=args.max_year,
        genres=args.genre,
        min_rating=args.min_rating,
        mood_query=args.mood,
        discovery_mode=args.mode,
    )
    print_recommendations(results, show_scores=True)


if __name__ == "__main__":
    main()

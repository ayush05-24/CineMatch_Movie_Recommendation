"""
Command-line inference helpers for the trained movie recommendation model.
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
            print("Suggestions:")
            for suggestion in suggestions[:5]:
                print(f"  - {suggestion}")
        return

    print("\n" + "=" * 96)
    print(f"Recommendations for: {results['query_movie']}")
    details = results.get("query_details", {})
    genres = ", ".join(details.get("genres", [])[:3]) if details.get("genres") else "N/A"
    print(
        f"Source: {details.get('production', 'N/A')} | "
        f"{details.get('rating', 'N/A')} | {genres}"
    )
    print("=" * 96)

    for item in results["recommendations"]:
        genres = ", ".join(item["genres"][:3]) if item["genres"] else "N/A"
        score = f" | similarity {item['similarity_score']:.3f}" if show_scores else ""
        print(f"{item['rank']:>2}. {item['title']}")
        print(f"    {item['rating']} ({item['votes']} votes) | {item['release_date']}{score}")
        print(f"    {genres} | {item['production']}")
        if item.get("imdb_link"):
            print(f"    {item['imdb_link']}")


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Query a trained movie recommendation model.")
    parser.add_argument("--model-dir", default="./training/models", help="Directory with model artifacts.")
    parser.add_argument("--movie", default="Inception", help="Movie title to query.")
    parser.add_argument("--count", type=int, default=10, help="Number of recommendations to return.")
    parser.add_argument("--min-rating", type=float, default=None, help="Optional minimum rating filter.")
    parser.add_argument("--min-year", type=int, default=None, help="Optional minimum release year.")
    parser.add_argument("--max-year", type=int, default=None, help="Optional maximum release year.")
    parser.add_argument(
        "--genre",
        action="append",
        default=None,
        help="Optional genre filter. Repeat to provide multiple genres.",
    )
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    recommender = MovieRecommenderEngine(model_dir=args.model_dir, preload_gpu=True)

    print(f"Loaded backend: {recommender.backend}")
    print(f"GPU enabled: {bool(recommender.gpu_device)}")

    results = recommender.get_recommendations(
        args.movie,
        n_recommendations=args.count,
        min_year=args.min_year,
        max_year=args.max_year,
        genres=args.genre,
        min_rating=args.min_rating,
    )
    print_recommendations(results, show_scores=True)


if __name__ == "__main__":
    main()

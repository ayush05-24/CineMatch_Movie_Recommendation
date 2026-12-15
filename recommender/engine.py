"""
Backward-compatible facade wrapping the CineMatch v3 modular recommendation engine.
Used by CLI inference tools (training/infer.py) and any callers importing MovieRecommenderEngine.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from recommender.domain.models import QuerySpec
from recommender.services.registry import EngineBundle
from recommender.services.recommender_svc import RecommendationService


class MovieRecommenderEngine:
    """Thin facade preserving the v2 MovieRecommenderEngine API over v3 subsystems."""

    def __init__(self, model_dir: str | Path = "training/models", preload_gpu: bool = False):
        self.model_dir = Path(model_dir)
        self.bundle = EngineBundle(self.model_dir)
        self.service = RecommendationService(self.bundle)
        self.backend = self.bundle.backend
        self.gpu_device = None
        self.n_movies = self.bundle.store.n_movies

    def find_movie(self, title: str) -> Optional[str]:
        hit = self.bundle.search_repo.resolve_exact_or_prefix(title)
        if hit:
            return hit.display_title
        spell = self.bundle.search_repo.spellcheck(title, limit=1)
        return spell[0][0].display_title if spell else None

    def search_movies(self, query: str, n: int = 12) -> List[str]:
        res = self.service.search_movies(query, limit=n)
        return list(res["movies"])

    def get_movie_details(self, movie_title: str) -> Dict[str, object]:
        hit = self.bundle.search_repo.resolve_exact_or_prefix(movie_title)
        if not hit:
            return {"error": f"Movie '{movie_title}' not found"}
        rows = self.bundle.search_repo.fetch_rows_by_indices([hit.idx])
        return rows.get(hit.idx, {"error": f"Movie '{movie_title}' not found"})

    def get_recommendations(
        self,
        movie_title: str = "",
        n_recommendations: int = 10,
        min_year: Optional[int] = None,
        max_year: Optional[int] = None,
        genres: Optional[List[str]] = None,
        min_rating: Optional[float] = None,
        exclude_same_company: bool = False,
        mood_query: str = "",
        discovery_mode: str = "balanced",
    ) -> Dict[str, object]:
        spec = QuerySpec(
            movie_title=movie_title,
            mood_query=mood_query,
            count=n_recommendations,
            min_year=min_year,
            max_year=max_year,
            genres=list(genres or []),
            min_rating=min_rating,
            exclude_same_company=exclude_same_company,
            discovery_mode=discovery_mode,
        )
        return self.service.recommend(spec)

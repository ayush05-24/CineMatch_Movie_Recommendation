"""
Shared recommendation engine used by Django views and local inference scripts.
"""

from __future__ import annotations

import json
import logging
from difflib import get_close_matches
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.sparse import load_npz

logger = logging.getLogger(__name__)

try:
    import torch
except Exception:  # pragma: no cover - optional dependency
    torch = None


class MovieRecommenderEngine:
    """Load model artifacts and serve CineMatchs."""

    def __init__(self, model_dir: str | Path = "training/models", preload_gpu: bool = True):
        self.model_dir = Path(model_dir)
        self.metadata: Optional[pd.DataFrame] = None
        self.similarity_matrix = None
        self.embeddings: Optional[np.ndarray] = None
        self.title_to_idx: Dict[str, int] = {}
        self.config: Dict[str, object] = {}
        self.backend = "unknown"
        self.gpu_device = None
        self.gpu_embeddings = None
        self._titles: List[str] = []
        self._titles_lower: List[str] = []
        self._title_lookup: Dict[str, str] = {}
        self._vote_counts: Optional[np.ndarray] = None
        self._quality_scores: Optional[np.ndarray] = None
        self._popularity_scores: Optional[np.ndarray] = None
        self._quality_max = 1.0
        self._popularity_max = 1.0
        self._vote_log_max = 1.0
        self._load_models(preload_gpu=preload_gpu)

    def _load_models(self, preload_gpu: bool = True) -> None:
        metadata_path = self.model_dir / "movie_metadata.parquet"
        title_map_path = self.model_dir / "title_to_idx.json"
        config_path = self.model_dir / "config.json"

        missing = [path.name for path in (metadata_path, title_map_path, config_path) if not path.exists()]
        if missing:
            raise FileNotFoundError(
                f"Model directory '{self.model_dir}' is missing required files: {', '.join(missing)}"
            )

        logger.info("Loading model artifacts from %s", self.model_dir)

        self.metadata = pd.read_parquet(metadata_path)
        if "genres" in self.metadata.columns:
            self.metadata["genres"] = self.metadata["genres"].apply(self._as_list)
        if "genres_display" in self.metadata.columns:
            self.metadata["genres_display"] = self.metadata["genres_display"].apply(self._as_list)

        with open(title_map_path, "r", encoding="utf-8") as handle:
            raw_mapping = json.load(handle)
        self.title_to_idx = {title: int(idx) for title, idx in raw_mapping.items()}

        with open(config_path, "r", encoding="utf-8") as handle:
            self.config = json.load(handle)

        embeddings_path = self.model_dir / "movie_embeddings.npy"
        sparse_matrix_path = self.model_dir / "similarity_matrix.npz"
        dense_matrix_path = self.model_dir / "similarity_matrix.npy"

        if embeddings_path.exists():
            self.backend = "embeddings"
            self.embeddings = np.load(embeddings_path, allow_pickle=False).astype(np.float16, copy=False)
            if preload_gpu:
                self._maybe_init_gpu()
        elif sparse_matrix_path.exists():
            self.backend = "sparse-matrix"
            self.similarity_matrix = load_npz(sparse_matrix_path).tocsr()
        elif dense_matrix_path.exists():
            self.backend = "dense-matrix"
            self.similarity_matrix = np.load(dense_matrix_path, allow_pickle=False)
        else:
            raise FileNotFoundError(
                f"Model directory '{self.model_dir}' does not contain embeddings or similarity matrix artifacts."
            )

        self._titles = self.metadata["title"].fillna("").astype(str).tolist()
        self._titles_lower = [title.casefold() for title in self._titles]
        self._title_lookup = {}
        for title in self._titles:
            lowered = title.casefold()
            if lowered not in self._title_lookup:
                self._title_lookup[lowered] = title

        self._vote_counts = (
            pd.to_numeric(self.metadata["vote_count"], errors="coerce").fillna(0).to_numpy(dtype=np.float32)
        )
        if "quality_score" in self.metadata.columns:
            self._quality_scores = (
                pd.to_numeric(self.metadata["quality_score"], errors="coerce").fillna(0).to_numpy(dtype=np.float32)
            )
        else:
            self._quality_scores = np.zeros(len(self.metadata), dtype=np.float32)

        if "popularity" in self.metadata.columns:
            self._popularity_scores = (
                pd.to_numeric(self.metadata["popularity"], errors="coerce").fillna(0).to_numpy(dtype=np.float32)
            )
        else:
            self._popularity_scores = np.zeros(len(self.metadata), dtype=np.float32)
        self._quality_max = max(float(np.max(self._quality_scores)), 1.0)
        self._popularity_max = max(float(np.max(self._popularity_scores)), 1.0)
        self._vote_log_max = max(float(np.log1p(np.max(self._vote_counts))), 1.0)

        logger.info(
            "Loaded %s movies using %s backend%s",
            f"{len(self.metadata):,}",
            self.backend,
            " on GPU" if self.gpu_device else "",
        )

    @staticmethod
    def _as_list(value) -> List[str]:
        if isinstance(value, list):
            return value
        if isinstance(value, tuple):
            return list(value)
        if isinstance(value, np.ndarray):
            return value.tolist()
        return []

    def _maybe_init_gpu(self) -> None:
        if self.embeddings is None or torch is None:
            return

        try:
            if not torch.cuda.is_available():
                return

            device_name = torch.cuda.get_device_name(0)
            tensor = torch.from_numpy(self.embeddings)
            if tensor.dtype != torch.float32:
                tensor = tensor.float()
            self.gpu_embeddings = tensor.to("cuda", non_blocking=True)
            self.gpu_device = device_name
            logger.info("Loaded embeddings onto GPU: %s", device_name)
        except Exception as exc:  # pragma: no cover - hardware dependent
            self.gpu_embeddings = None
            self.gpu_device = None
            logger.warning("GPU acceleration unavailable, falling back to CPU: %s", exc)

    def find_movie(self, title: str, threshold: float = 0.6) -> Optional[str]:
        title = (title or "").strip()
        if not title:
            return None

        exact = self._title_lookup.get(title.casefold())
        if exact:
            return exact

        matches = get_close_matches(title, self.title_to_idx.keys(), n=1, cutoff=threshold)
        return matches[0] if matches else None

    def search_movies(self, query: str, n: int = 12, min_rating: Optional[float] = None) -> List[str]:
        query = (query or "").strip()
        if len(query) < 2:
            return []

        query_lower = query.casefold()
        results = []

        for idx, title in enumerate(self._titles):
            if not title:
                continue

            title_lower = self._titles_lower[idx]
            position = title_lower.find(query_lower)
            if position == -1:
                continue

            movie = self.metadata.iloc[idx]
            rating = float(movie["vote_average"]) if pd.notna(movie["vote_average"]) else 0.0
            if min_rating is not None and rating < min_rating:
                continue

            results.append(
                (
                    0 if position == 0 else 1,
                    position,
                    -float(self._vote_counts[idx]),
                    len(title),
                    title,
                )
            )

        results.sort()
        return [item[-1] for item in results[:n]]

    def _get_similarity_scores(self, movie_idx: int) -> np.ndarray:
        if self.backend == "embeddings":
            if self.gpu_embeddings is not None and torch is not None:
                query = self.gpu_embeddings[movie_idx]
                scores = torch.matmul(self.gpu_embeddings, query)
                return scores.detach().float().cpu().numpy()

            assert self.embeddings is not None
            query = self.embeddings[movie_idx]
            return self.embeddings @ query

        if self.backend == "sparse-matrix":
            return self.similarity_matrix.getrow(movie_idx).toarray().ravel()

        return np.asarray(self.similarity_matrix[movie_idx]).ravel()

    def _genres_for_movie(self, movie) -> List[str]:
        if "genres_display" in self.metadata.columns:
            return self._as_list(movie["genres_display"])
        return self._as_list(movie["genres"])

    @staticmethod
    def _overview_excerpt(value: object, max_chars: int = 190) -> str:
        if pd.isna(value):
            return "Overview unavailable."

        text = " ".join(str(value).split())
        if not text:
            return "Overview unavailable."
        if len(text) <= max_chars:
            return text

        shortened = text[:max_chars].rsplit(" ", 1)[0]
        return f"{shortened}..."

    def _ranking_signals(self, idx: int, movie) -> tuple[float, float, float]:
        rating_signal = 0.0
        if pd.notna(movie["vote_average"]):
            rating_signal = max(min(float(movie["vote_average"]) / 10.0, 1.0), 0.0)

        vote_signal = 0.0
        if self._vote_counts is not None:
            vote_signal = float(np.log1p(self._vote_counts[idx])) / self._vote_log_max

        popularity_signal = 0.0
        if self._popularity_scores is not None:
            popularity_signal = float(np.log1p(self._popularity_scores[idx])) / float(np.log1p(self._popularity_max))

        return rating_signal, vote_signal, popularity_signal

    @staticmethod
    def _release_year(release_date: object) -> Optional[int]:
        if pd.isna(release_date):
            return None

        value = str(release_date).strip()
        if len(value) < 4:
            return None

        year_part = value[:4]
        if not year_part.isdigit():
            return None

        return int(year_part)

    def get_movie_details(self, movie_title: str) -> Dict[str, object]:
        matched_title = self.find_movie(movie_title)
        if not matched_title:
            return {"error": f"Movie '{movie_title}' not found"}

        idx = self.title_to_idx[matched_title]
        movie = self.metadata.iloc[idx]
        overview = "" if pd.isna(movie["overview"]) else str(movie["overview"])

        return {
            "title": movie["title"],
            "release_date": movie["release_date"],
            "production": movie["primary_company"] if pd.notna(movie["primary_company"]) else "N/A",
            "genres": self._genres_for_movie(movie),
            "rating": f"{float(movie['vote_average']):.1f}/10" if pd.notna(movie["vote_average"]) else "N/A",
            "votes": f"{int(movie['vote_count']):,}" if pd.notna(movie["vote_count"]) else "0",
            "popularity": f"{float(movie['popularity']):.1f}" if pd.notna(movie["popularity"]) else "0.0",
            "overview": overview[:200] + "..." if len(overview) > 200 else overview,
            "imdb_id": movie["imdb_id"] if pd.notna(movie["imdb_id"]) else "N/A",
            "poster_url": (
                f"https://image.tmdb.org/t/p/w500{movie['poster_path']}"
                if pd.notna(movie["poster_path"]) and isinstance(movie["poster_path"], str) and movie["poster_path"].startswith("/")
                else None
            ),
        }

    def get_recommendations(
        self,
        movie_title: str,
        n_recommendations: int = 10,
        min_year: Optional[int] = None,
        max_year: Optional[int] = None,
        genres: Optional[List[str]] = None,
        min_rating: Optional[float] = None,
        exclude_same_company: bool = False,
    ) -> Dict[str, object]:
        matched_title = self.find_movie(movie_title)
        if not matched_title:
            return {
                "error": f"Movie '{movie_title}' not found",
                "suggestions": self.search_movies(movie_title, n=5),
            }

        movie_idx = self.title_to_idx[matched_title]
        source_movie = self.metadata.iloc[movie_idx]
        scores = self._get_similarity_scores(movie_idx)
        scores[movie_idx] = -np.inf

        required = max(int(n_recommendations), 1)
        total_candidates = max(len(scores) - 1, 0)
        candidate_pool = min(total_candidates, max(required * 80, 1000))
        if genres or min_year or max_year or min_rating is not None or exclude_same_company:
            candidate_pool = min(total_candidates, max(candidate_pool, 2500))

        recommendations = []
        normalized_genres = [genre.lower().replace(" ", "") for genre in genres] if genres else []
        source_company = source_movie["primary_company"] if pd.notna(source_movie["primary_company"]) else None
        source_year = self._release_year(source_movie["release_date"])

        while candidate_pool > 0:
            candidate_indices = np.argpartition(scores, -candidate_pool)[-candidate_pool:]
            candidate_indices = candidate_indices[np.argsort(scores[candidate_indices])[::-1]]

            ranked_candidates = []
            for idx in candidate_indices:
                movie = self.metadata.iloc[idx]
                candidate_year = self._release_year(movie["release_date"])

                if min_year is not None and (candidate_year is None or candidate_year < min_year):
                    continue
                if max_year is not None and (candidate_year is None or candidate_year > max_year):
                    continue
                if min_rating is not None and (
                    pd.isna(movie["vote_average"]) or float(movie["vote_average"]) < min_rating
                ):
                    continue
                if normalized_genres:
                    movie_genres = self._genres_for_movie(movie)
                    movie_genres = [genre.lower().replace(" ", "") for genre in movie_genres]
                    if not any(genre in movie_genres for genre in normalized_genres):
                        continue
                if exclude_same_company and source_company and movie["primary_company"] == source_company:
                    continue

                base_similarity = float(scores[idx])
                rating_signal, vote_signal, popularity_signal = self._ranking_signals(idx, movie)
                if source_year is not None and candidate_year is not None:
                    year_signal = max(0.0, 1.0 - min(abs(candidate_year - source_year), 40) / 40.0)
                else:
                    year_signal = 0.45
                rerank_score = (
                    base_similarity * 0.60
                    + rating_signal * 0.12
                    + vote_signal * 0.14
                    + popularity_signal * 0.06
                    + year_signal * 0.08
                )
                if source_company and movie["primary_company"] == source_company:
                    rerank_score -= 0.02
                if self._vote_counts is not None and self._vote_counts[idx] < 100:
                    rerank_score -= 0.05

                ranked_candidates.append(
                    (
                        rerank_score,
                        {
                            "title": movie["title"],
                            "production": (
                                movie["primary_company"] if pd.notna(movie["primary_company"]) else "N/A"
                            ),
                            "release_date": movie["release_date"] if pd.notna(movie["release_date"]) else "Unknown",
                            "genres": self._genres_for_movie(movie),
                            "rating": (
                                f"{float(movie['vote_average']):.1f}/10"
                                if pd.notna(movie["vote_average"])
                                else "N/A"
                            ),
                            "votes": f"{int(movie['vote_count']):,}" if pd.notna(movie["vote_count"]) else "0",
                            "similarity_score": base_similarity,
                            "description": self._overview_excerpt(movie["overview"]),
                            "tmdb_id": int(movie["id"]) if pd.notna(movie["id"]) else None,
                            "imdb_id": movie["imdb_id"] if pd.notna(movie["imdb_id"]) else None,
                            "poster_url": (
                                f"https://image.tmdb.org/t/p/w500{movie['poster_path']}"
                                if pd.notna(movie["poster_path"]) and isinstance(movie["poster_path"], str) and movie["poster_path"].startswith("/")
                                else None
                            ),
                            "google_search": (
                                f"https://www.google.com/search?q={'+'.join(str(movie['title']).split())}+movie"
                            ),
                            "imdb_link": (
                                f"https://www.imdb.com/title/{movie['imdb_id']}"
                                if pd.notna(movie["imdb_id"])
                                else None
                            ),
                        },
                    )
                )

            ranked_candidates.sort(key=lambda item: item[0], reverse=True)
            recommendations = []
            for rank, (_, payload) in enumerate(ranked_candidates[:required], start=1):
                payload["rank"] = rank
                recommendations.append(payload)

            if len(recommendations) >= required or candidate_pool >= total_candidates:
                break

            candidate_pool = min(total_candidates, candidate_pool * 2)

        return {
            "query_movie": matched_title,
            "query_details": {
                "production": (
                    source_movie["primary_company"] if pd.notna(source_movie["primary_company"]) else "N/A"
                ),
                "genres": self._genres_for_movie(source_movie),
                "rating": (
                    f"{float(source_movie['vote_average']):.1f}/10"
                    if pd.notna(source_movie["vote_average"])
                    else "N/A"
                ),
                "release_date": source_movie["release_date"],
            },
            "total_recommendations": len(recommendations),
            "recommendations": recommendations,
        }

    def get_top_rated(
        self, n: int = 10, min_votes: int = 1000, genres: Optional[List[str]] = None
    ) -> List[Dict[str, object]]:
        df = self.metadata[self.metadata["vote_count"] >= min_votes].copy()

        if genres:
            genres_lower = [genre.lower().replace(" ", "") for genre in genres]
            df = df[
                df["genres"].apply(
                    lambda value: any(
                        genre in [item.lower().replace(" ", "") for item in self._as_list(value)]
                        for genre in genres_lower
                    )
                    if self._as_list(value)
                    else False
                )
            ]

        df = df.nlargest(n, "vote_average")

        results = []
        for _, row in df.iterrows():
            results.append(
                {
                    "title": row["title"],
                    "rating": f"{float(row['vote_average']):.1f}/10",
                    "votes": f"{int(row['vote_count']):,}",
                    "release_date": row["release_date"],
                    "genres": self._genres_for_movie(row),
                    "production": row["primary_company"] if pd.notna(row["primary_company"]) else "N/A",
                }
            )

        return results

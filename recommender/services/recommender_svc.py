"""
Application service orchestrating search, spellcheck, recommendations, blending,
mood queries, and discovery shelves with caching.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Dict, List, Optional, Tuple

from django.conf import settings as django_settings
from django.core.cache import cache

from recommender.domain.models import QuerySpec, SearchHit
from recommender.services.registry import EngineBundle
from training.text_norm import normalize_text


def _safe_cache_get(key: str):
    if not django_settings.configured:
        return None
    return cache.get(key)


def _safe_cache_set(key: str, value: object, timeout: int) -> None:
    if django_settings.configured:
        cache.set(key, value, timeout=timeout)


class RecommendationService:
    """Stateless application service backed by an EngineBundle and Django cache."""

    def __init__(self, bundle: EngineBundle):
        self.bundle = bundle
        self.store = bundle.store
        self.search_repo = bundle.search_repo
        self.scorer = bundle.scorer
        self.reranker = bundle.reranker

    @staticmethod
    def _cache_key(prefix: str, payload: object) -> str:
        serialized = json.dumps(payload, sort_keys=True, default=str)
        digest = hashlib.blake2b(serialized.encode("utf-8"), digest_size=16).hexdigest()
        return f"cm:{prefix}:v3:{digest}"

    def search_movies(self, query: str, limit: int = 12) -> Dict[str, object]:
        """Autocomplete search with hybrid B-Tree + FTS5 trigram + SymDelete 'Did you mean?'."""
        clean = (query or "").strip()[:140]
        if len(clean) < 2:
            return {"movies": [], "items": [], "count": 0, "did_you_mean": None}

        key = self._cache_key("search", {"q": normalize_text(clean), "limit": limit})
        cached = _safe_cache_get(key)
        if cached is not None:
            return cached

        norm_q = normalize_text(clean)
        # Tier 1: Sub-millisecond B-Tree prefix scan
        hits = self.search_repo.search_titles(clean, limit=limit, allow_trigram=False)

        did_you_mean: Optional[Dict[str, object]] = None
        suggestions: List[Dict[str, object]] = []
        spell_hits: List[Tuple[SearchHit, int]] = []

        top_votes = hits[0].votes if hits else 0
        if (len(hits) < 3 or top_votes < 100) and len(norm_q) >= 4:
            spell_hits = self.search_repo.spellcheck(clean, limit=4)
            # Only run slower FTS5 trigram scan when neither prefix nor 1-edit spellcheck found popular hits
            if not (spell_hits and spell_hits[0][1] <= 1):
                hits = self.search_repo.search_titles(clean, limit=limit, allow_trigram=True)
                top_votes = hits[0].votes if hits else 0

            seen_ids = {h.id for h in hits}
            for s_hit, dist in spell_hits:
                if s_hit.id not in seen_ids:
                    suggestions.append({**s_hit.to_dict(), "edit_distance": dist})
                    seen_ids.add(s_hit.id)
            if suggestions:
                did_you_mean = suggestions[0]
                if not hits:
                    hits = [s_hit for s_hit, _ in spell_hits]
                elif top_votes < 100 and suggestions[0]["votes"] >= 500:
                    hits = [s_hit for s_hit, _ in spell_hits] + hits
                    hits = hits[:limit]
        elif len(hits) < limit and len(norm_q) >= 3:
            hits = self.search_repo.search_titles(clean, limit=limit, allow_trigram=True)

        response = {
            "movies": [h.display_title for h in hits],
            "items": [h.to_dict() for h in hits],
            "count": len(hits),
            "did_you_mean": did_you_mean,
            "corrections": suggestions,
        }
        _safe_cache_set(key, response, timeout=900)
        return response

    def get_discovery_home(self) -> Dict[str, object]:
        """Return spotlight backdrop films, curated shelves, and filter vocabularies."""
        key = self._cache_key("home", {"n": self.store.n_movies})
        cached = _safe_cache_get(key)
        if cached is not None:
            return cached

        shelves_data = self.search_repo.fetch_discovery_shelves()
        payload = {
            **shelves_data,
            "genres_vocab": self.store.genres_vocab,
            "languages_vocab": self.store.languages_vocab[:40],
            "total_movies": self.store.n_movies,
        }
        _safe_cache_set(key, payload, timeout=3600)
        return payload

    def get_movie_detail(self, tmdb_id: int) -> Optional[Dict[str, object]]:
        """Fetch full movie details + 6 quick recommendations."""
        movie = self.search_repo.fetch_by_tmdb_id(tmdb_id)
        if movie is None:
            return None

        spec = QuerySpec(movie_id=tmdb_id, count=6, min_rating=5.5, discovery_mode="balanced")
        rec = self.recommend(spec)
        return {
            "movie": movie,
            "similar": rec.get("recommendations", []),
        }

    def recommend(self, spec: QuerySpec) -> Dict[str, object]:
        """Execute single-seed, multi-seed blend, or free-text mood recommendations."""
        t0 = time.perf_counter()
        key = self._cache_key("rec", spec.__dict__)
        cached = _safe_cache_get(key)
        if cached is not None:
            return {**cached, "cached": True}

        corrected_from: Optional[str] = None
        did_you_mean_banner: Optional[Dict[str, object]] = None
        seed_indices: List[int] = []
        source_rows: List[Dict[str, object]] = []
        source_company_id: Optional[int] = None
        source_year: Optional[int] = None
        source_lang_id: Optional[int] = None
        lexical_text = ""

        # Case 1: Multi-seed blending
        if spec.blend_ids:
            idx_list = self.store.indices_from_tmdb_ids(spec.blend_ids)
            if not idx_list:
                return {"error": "None of the selected blend movies were found in the catalog.", "recommendations": []}
            seed_indices = idx_list
            rows_map = self.search_repo.fetch_rows_by_indices(seed_indices)
            source_rows = [rows_map[i] for i in seed_indices if i in rows_map]
            lexical_text = " ".join(
                f"{r['title']} {' '.join(r.get('keywords', [])[:4])}" for r in source_rows
            )

        # Case 2: Single movie by TMDB ID or title
        elif spec.movie_id or spec.movie_title:
            hit: Optional[SearchHit] = None
            if spec.movie_id:
                idx = self.store.idx_from_tmdb_id(spec.movie_id)
                if idx is not None:
                    rows_map = self.search_repo.fetch_rows_by_indices([idx])
                    if idx in rows_map:
                        seed_indices = [idx]
                        source_rows = [rows_map[idx]]
            else:
                hit = self.search_repo.resolve_exact_or_prefix(spec.movie_title)
                if hit is None:
                    # Try B-Tree prefix / trigram search before spellcheck
                    prefix_hits = self.search_repo.search_titles(spec.movie_title, limit=5)
                    spell_hits = self.search_repo.spellcheck(spec.movie_title, limit=5)
                    if spell_hits and spell_hits[0][1] <= 2:
                        hit = spell_hits[0][0]
                        corrected_from = spec.movie_title
                        did_you_mean_banner = hit.to_dict()
                    elif prefix_hits:
                        return {
                            "error": f"Exact match not found for '{spec.movie_title}'. Did you mean one of these?",
                            "suggestions": [h.display_title for h in prefix_hits],
                            "suggestion_items": [h.to_dict() for h in prefix_hits],
                        }
                    elif spell_hits:
                        return {
                            "error": f"No exact match found for '{spec.movie_title}'. Did you mean one of these?",
                            "suggestions": [h.display_title for h, _ in spell_hits],
                            "suggestion_items": [h.to_dict() for h, _ in spell_hits],
                        }
                    else:
                        return {
                            "error": f"Movie '{spec.movie_title}' was not found in the catalog.",
                            "suggestions": [],
                            "suggestion_items": [],
                        }

                if hit is not None:
                    seed_indices = [hit.idx]
                    rows_map = self.search_repo.fetch_rows_by_indices([hit.idx])
                    if hit.idx in rows_map:
                        source_rows = [rows_map[hit.idx]]

            if not seed_indices or not source_rows:
                return {"error": "Selected movie could not be loaded.", "suggestions": [], "suggestion_items": []}

            primary = source_rows[0]
            if int(self.store.has_semantic[seed_indices[0]]) == 0:
                return {
                    "error": f"'{primary['display_title']}' does not have enough plot or genre metadata in TMDB to compute semantic similarity.",
                    "suggestions": [],
                    "suggestion_items": [],
                }
            source_year = primary.get("year") if isinstance(primary.get("year"), int) else None
            company_name = str(primary.get("production") or "")
            if company_name and company_name != "Independent":
                source_company_id = self.store.company_id_from_name(company_name)
            source_lang_id = int(self.store.lang_ids[seed_indices[0]])
            kw_list = primary.get("keywords", [])[:5]
            lexical_text = " ".join(kw_list) if kw_list else str(primary["title"])

        # Case 3: Pure Free-Text Mood / Plot query
        elif spec.mood_query:
            lexical_text = spec.mood_query
        else:
            return {"error": "Provide a movie title, movie selection, or mood description.", "recommendations": []}

        dislike_indices = self.store.indices_from_tmdb_ids(spec.dislike_ids)
        exclude_indices = set(seed_indices) | set(dislike_indices) | set(
            self.store.indices_from_tmdb_ids(spec.exclude_ids)
        )

        query_vec = self.scorer.build_query_vector(
            seed_indices=seed_indices,
            dislike_indices=dislike_indices,
            mood_query=spec.mood_query,
        )
        if query_vec is None:
            return {
                "error": "Could not extract enough matching terms from your description. Try adding genres, themes, or plot keywords.",
                "recommendations": [],
            }

        pool_idx, pool_sims, rrf_norm = self.scorer.retrieve_candidates(
            query_vec=query_vec,
            spec=spec,
            excluded_indices=exclude_indices,
            source_company_id=source_company_id,
            lexical_query_text=lexical_text,
        )

        chosen_indices, chosen_sims = self.reranker.rerank_and_diversify(
            pool_idx=pool_idx,
            pool_sims=pool_sims,
            rrf_norm=rrf_norm,
            spec=spec,
            source_year=source_year,
            source_company_id=source_company_id,
            source_lang_id=source_lang_id,
        )

        details_map = self.search_repo.fetch_rows_by_indices(chosen_indices)
        recommendations: List[Dict[str, object]] = []
        for rank, (m_idx, sim) in enumerate(zip(chosen_indices, chosen_sims), start=1):
            item = details_map.get(m_idx)
            if not item:
                continue
            explanation = self.reranker.build_explanation(
                item, similarity=sim, source_movies=source_rows, mood_query=spec.mood_query
            )
            recommendations.append(
                {
                    **item,
                    "rank": rank,
                    "similarity_score": round(float(sim), 4),
                    "match_pct": explanation.match_pct,
                    "shared_genres": explanation.shared_genres,
                    "shared_keywords": explanation.shared_keywords,
                    "match_reasons": explanation.reasons,
                }
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        if source_rows:
            query_label = " + ".join(str(r["display_title"]) for r in source_rows)
            query_details = source_rows[0]
        else:
            query_label = spec.mood_query
            query_details = {
                "title": spec.mood_query,
                "display_title": f'Mood: "{spec.mood_query}"',
                "production": "Free-text semantic search",
                "genres": spec.genres or ["All Genres"],
                "rating": f">= {spec.min_rating:.1f}/10" if spec.min_rating else "Any",
                "release_date": "Custom Query",
            }

        result = {
            "query_movie": query_label,
            "query_details": query_details,
            "seed_movies": source_rows,
            "mood_query": spec.mood_query,
            "corrected_from": corrected_from,
            "did_you_mean": did_you_mean_banner,
            "total_recommendations": len(recommendations),
            "recommendations": recommendations,
            "latency_ms": elapsed_ms,
        }
        _safe_cache_set(key, result, timeout=3600)
        return result

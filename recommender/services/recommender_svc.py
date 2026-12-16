"""
Application service orchestrating search, spellcheck, recommendations, blending,
mood queries, and discovery shelves with caching.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import time
from typing import Dict, List, Optional, Sequence, Tuple

from django.conf import settings as django_settings
from django.core.cache import cache

from recommender.domain.models import (
    DISCOVERY_MODE_LABELS,
    QuerySpec,
    SearchHit,
    format_language_label,
)
from recommender.services.registry import EngineBundle
from training.text_norm import normalize_text


def _safe_cache_get(key: str):
    if not django_settings.configured:
        return None
    return cache.get(key)


def _safe_cache_set(key: str, value: object, timeout: int) -> None:
    if django_settings.configured:
        cache.set(key, value, timeout=timeout)


@dataclasses.dataclass
class _SeedContext:
    seed_indices: List[int]
    source_rows: List[Dict[str, object]]
    lexical_text: str = ""
    corrected_from: Optional[str] = None
    did_you_mean_banner: Optional[Dict[str, object]] = None
    source_company_id: Optional[int] = None
    source_company_ids: List[int] = dataclasses.field(default_factory=list)
    source_director_id: Optional[int] = None
    source_genre_mask: Optional[int] = None
    source_runtime: Optional[int] = None
    source_votes: Optional[int] = None
    source_year: Optional[int] = None
    source_lang_id: Optional[int] = None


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
        return f"cm:{prefix}:v31:{digest}"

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
        lang_codes = self.store.languages_vocab[:40]
        payload = {
            **shelves_data,
            "genres_vocab": self.store.genres_vocab,
            "languages_vocab": lang_codes,
            "languages_choices": [
                {"code": code, "label": format_language_label(code)} for code in lang_codes
            ],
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

    @staticmethod
    def _slice_paginated(
        base_payload: Dict[str, object],
        raw_offset: int,
        req_count: int,
        fetch_count: int,
        cached: bool = False,
    ) -> Dict[str, object]:
        full_recs = list(base_payload.get("recommendations", []))
        sliced = full_recs[raw_offset : raw_offset + req_count]
        has_pool_more = bool(base_payload.get("_has_pool_more", False))
        can_load_more = (raw_offset + len(sliced)) < 30 and (
            len(full_recs) > (raw_offset + len(sliced))
            or (len(full_recs) >= fetch_count and has_pool_more)
        )
        out = {k: v for k, v in base_payload.items() if not str(k).startswith("_")}
        out.update(
            {
                "recommendations": sliced,
                "total_recommendations": len(sliced),
                "has_more": can_load_more,
                "offset": raw_offset,
            }
        )
        if cached:
            out["cached"] = True
        return out

    @staticmethod
    def _merge_unique_field(
        source_rows: Sequence[Dict[str, object]], field: str, limit: int
    ) -> List[str]:
        """Collect unique non-empty values for a metadata list field across blended seeds."""
        merged: List[str] = []
        seen = set()
        for row in source_rows:
            for item in row.get(field, []):
                if item not in seen:
                    seen.add(item)
                    merged.append(item)
                    if len(merged) >= limit:
                        return merged
        return merged

    def _resolve_blend_context(
        self, blend_ids: Sequence[int]
    ) -> Tuple[Optional[_SeedContext], Optional[Dict[str, object]]]:
        idx_list = self.store.indices_from_tmdb_ids(blend_ids)
        if not idx_list:
            return None, {"error": "None of the selected blend movies were found in the catalog.", "recommendations": []}
        rows_map = self.search_repo.fetch_rows_by_indices(idx_list)
        source_rows = [rows_map[i] for i in idx_list if i in rows_map]
        lex_parts: List[str] = []
        merged_genres = 0
        src_votes: List[int] = []
        src_runtimes: List[int] = []
        for r in source_rows:
            idx_r = int(r["idx"])
            merged_genres |= int(self.store.genre_masks[idx_r])
            src_votes.append(int(self.store.vote_counts[idx_r]))
            if self.store.runtimes[idx_r] > 0:
                src_runtimes.append(int(self.store.runtimes[idx_r]))
            dirs = r.get("directors", [])[:1]
            kws = r.get("keywords", [])[:5]
            lex_parts.append(f"{r['title']} {' '.join(dirs)} {' '.join(kws)}")
        return _SeedContext(
            seed_indices=idx_list,
            source_rows=source_rows,
            lexical_text=" ".join(lex_parts),
            source_genre_mask=merged_genres or None,
            source_votes=max(src_votes) if src_votes else None,
            source_runtime=min(src_runtimes) if src_runtimes else None,
        ), None

    def _resolve_single_movie_context(
        self, spec: QuerySpec
    ) -> Tuple[Optional[_SeedContext], Optional[Dict[str, object]]]:
        corrected_from: Optional[str] = None
        did_you_mean_banner: Optional[Dict[str, object]] = None
        seed_indices: List[int] = []
        source_rows: List[Dict[str, object]] = []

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
                prefix_hits = self.search_repo.search_titles(spec.movie_title, limit=5)
                spell_hits = self.search_repo.spellcheck(spec.movie_title, limit=5)
                if spell_hits and spell_hits[0][1] <= 2:
                    hit = spell_hits[0][0]
                    corrected_from = spec.movie_title
                    did_you_mean_banner = hit.to_dict()
                elif prefix_hits:
                    return None, {
                        "error": f"Exact match not found for '{spec.movie_title}'. Did you mean one of these?",
                        "suggestions": [h.display_title for h in prefix_hits],
                        "suggestion_items": [h.to_dict() for h in prefix_hits],
                    }
                elif spell_hits:
                    return None, {
                        "error": f"No exact match found for '{spec.movie_title}'. Did you mean one of these?",
                        "suggestions": [h.display_title for h, _ in spell_hits],
                        "suggestion_items": [h.to_dict() for h, _ in spell_hits],
                    }
                else:
                    return None, {
                        "error": f"Movie '{spec.movie_title}' was not found in the catalog.",
                        "suggestions": [],
                        "suggestion_items": [],
                    }
            rows_map = self.search_repo.fetch_rows_by_indices([hit.idx])
            seed_indices = [hit.idx]
            if hit.idx in rows_map:
                source_rows = [rows_map[hit.idx]]

        if not seed_indices or not source_rows:
            return None, {"error": "Selected movie could not be loaded.", "suggestions": [], "suggestion_items": []}

        seed_idx = seed_indices[0]
        primary = source_rows[0]
        if int(self.store.has_semantic[seed_idx]) == 0:
            return None, {
                "error": f"'{primary['display_title']}' does not have enough plot or genre metadata in TMDB to compute semantic similarity.",
                "suggestions": [],
                "suggestion_items": [],
            }

        source_company_ids = [int(c) for c in self.store.company_ids_mat[seed_idx] if int(c) >= 0]
        d_id = int(self.store.director_ids[seed_idx])
        lexical_parts = (
            list(primary.get("keywords", [])[:10])
            + list(primary.get("directors", [])[:2])
            + list(primary.get("companies", [])[:2])
        )
        return _SeedContext(
            seed_indices=seed_indices,
            source_rows=source_rows,
            corrected_from=corrected_from,
            did_you_mean_banner=did_you_mean_banner,
            source_company_id=source_company_ids[0] if source_company_ids else None,
            source_company_ids=source_company_ids,
            source_director_id=d_id if d_id >= 0 else None,
            source_genre_mask=int(self.store.genre_masks[seed_idx]) or None,
            source_runtime=int(self.store.runtimes[seed_idx]) or None,
            source_votes=int(self.store.vote_counts[seed_idx]),
            source_year=primary.get("year") if isinstance(primary.get("year"), int) else None,
            source_lang_id=int(self.store.lang_ids[seed_idx]),
            lexical_text=" ".join(lexical_parts) if lexical_parts else str(primary["title"]),
        ), None

    def _resolve_seed_context(
        self, spec: QuerySpec
    ) -> Tuple[Optional[_SeedContext], Optional[Dict[str, object]]]:
        """Resolve blend seeds, single movie lookup/spellcheck, or free-text mood query."""
        if spec.blend_ids:
            return self._resolve_blend_context(spec.blend_ids)
        if spec.movie_id or spec.movie_title:
            return self._resolve_single_movie_context(spec)
        if spec.mood_query:
            return _SeedContext(seed_indices=[], source_rows=[], lexical_text=spec.mood_query), None
        return None, {"error": "Provide a movie title, movie selection, or mood description.", "recommendations": []}

    def _build_query_summary(
        self, spec: QuerySpec, source_rows: List[Dict[str, object]]
    ) -> Tuple[str, Dict[str, object]]:
        """Assemble header query_label and query_details card metadata."""
        if not source_rows:
            return spec.mood_query, {
                "title": spec.mood_query,
                "display_title": f'Mood: "{spec.mood_query}"',
                "production": "Mood & Plot Discovery",
                "genres": spec.genres or ["All Genres"],
                "rating": f"{spec.min_rating:.1f}+/10" if spec.min_rating else "Any Rating",
                "release_date": "All Eras",
                "overview": f'Curated semantic matches exploring "{spec.mood_query}" across {self.store.n_movies:,} catalog titles.',
            }

        query_label = " + ".join(str(r["display_title"]) for r in source_rows)
        if len(source_rows) == 1:
            return query_label, source_rows[0]

        query_details = {
            **source_rows[0],
            "display_title": query_label,
            "directors": self._merge_unique_field(source_rows, "directors", limit=3),
            "companies": self._merge_unique_field(source_rows, "companies", limit=3),
            "genres": self._merge_unique_field(source_rows, "genres", limit=4),
            "overview": " · ".join(
                f"{r['display_title']}: {r.get('description') or r.get('overview', '')}"
                for r in source_rows[:3]
            ),
        }
        return query_label, query_details

    def recommend(self, spec: QuerySpec) -> Dict[str, object]:
        """Execute single-seed, multi-seed blend, or free-text mood recommendations."""
        t0 = time.perf_counter()
        raw_offset = max(0, int(getattr(spec, "offset", 0) or 0))
        req_count = max(1, min(48, int(spec.count or 15)))
        fetch_count = min(48, raw_offset + req_count)
        # Stabilize shortlist/MMR order across initial 15 and "Show More (up to 30)" pages
        if raw_offset > 0 or (12 <= req_count <= 30):
            fetch_count = max(30, fetch_count)
        fetch_spec = dataclasses.replace(spec, count=fetch_count, offset=0)

        cache_key = self._cache_key("rec", fetch_spec.__dict__)
        cached = _safe_cache_get(cache_key)
        if cached is not None:
            return self._slice_paginated(cached, raw_offset, req_count, fetch_count, cached=True)

        ctx, error_payload = self._resolve_seed_context(spec)
        if error_payload is not None or ctx is None:
            return error_payload or {"error": "Unable to resolve query.", "recommendations": []}

        dislike_indices = self.store.indices_from_tmdb_ids(spec.dislike_ids)
        exclude_indices = set(ctx.seed_indices) | set(dislike_indices) | set(
            self.store.indices_from_tmdb_ids(spec.exclude_ids)
        )

        query_vec, seed_vectors, dislike_vector = self.scorer.build_query_components(
            seed_indices=ctx.seed_indices,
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
            spec=fetch_spec,
            excluded_indices=exclude_indices,
            source_company_id=ctx.source_company_id,
            source_company_ids=ctx.source_company_ids,
            lexical_query_text=ctx.lexical_text,
            seed_vectors=seed_vectors,
            dislike_vector=dislike_vector,
        )

        chosen_indices, chosen_sims = self.reranker.rerank_and_diversify(
            pool_idx=pool_idx,
            pool_sims=pool_sims,
            rrf_norm=rrf_norm,
            spec=fetch_spec,
            source_year=ctx.source_year,
            source_company_id=ctx.source_company_id,
            source_company_ids=ctx.source_company_ids,
            source_director_id=ctx.source_director_id,
            source_genre_mask=ctx.source_genre_mask,
            source_runtime=ctx.source_runtime,
            source_votes=ctx.source_votes,
            source_lang_id=ctx.source_lang_id,
        )

        details_map = self.search_repo.fetch_rows_by_indices(chosen_indices)
        all_recommendations: List[Dict[str, object]] = []
        for rank, (m_idx, sim) in enumerate(zip(chosen_indices, chosen_sims), start=1):
            item = details_map.get(m_idx)
            if not item:
                continue
            explanation = self.reranker.build_explanation(
                item, similarity=sim, source_movies=ctx.source_rows, mood_query=spec.mood_query
            )
            all_recommendations.append(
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
        query_label, query_details = self._build_query_summary(spec, ctx.source_rows)

        base_payload = {
            "query_movie": query_label,
            "query_details": query_details,
            "seed_movies": ctx.source_rows,
            "mood_query": spec.mood_query,
            "corrected_from": ctx.corrected_from,
            "did_you_mean": ctx.did_you_mean_banner,
            "discovery_mode_label": DISCOVERY_MODE_LABELS.get(spec.discovery_mode, "Balanced"),
            "recommendations": all_recommendations,
            "latency_ms": elapsed_ms,
            "_has_pool_more": len(pool_idx) > len(chosen_indices),
        }
        _safe_cache_set(cache_key, base_payload, timeout=3600)
        return self._slice_paginated(base_payload, raw_offset, req_count, fetch_count, cached=False)

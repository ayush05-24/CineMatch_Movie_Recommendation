"""
Stage 2-4 ranking: credibility-weighted quality blend, format/short gating,
genre/director/co-studio synergy, greedy MMR diversity, franchise anti-clumping,
and human-readable XAI match explanations.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from recommender.domain.models import MatchExplanation, QuerySpec
from recommender.repositories.catalog_store import CatalogStore


def _popcount_uint32(arr: np.ndarray) -> np.ndarray:
    """Fast vectorized bit-count over uint32 arrays for small candidate pools."""
    x = arr.astype(np.uint32, copy=True)
    x = x - ((x >> 1) & np.uint32(0x55555555))
    x = (x & np.uint32(0x33333333)) + ((x >> 2) & np.uint32(0x33333333))
    x = (x + (x >> 4)) & np.uint32(0x0F0F0F0F)
    return ((x * np.uint32(0x01010101)) >> np.uint32(24)).astype(np.float32)


class MultiStageReranker:
    """Apply credibility-aware quality reranking, format gating, MMR diversity, and XAI tags."""

    def __init__(self, store: CatalogStore):
        self.store = store

    def _compute_base_relevance(
        self,
        pool_idx: np.ndarray,
        pool_sims: np.ndarray,
        rrf_norm: np.ndarray,
        spec: QuerySpec,
        source_year: Optional[int],
        source_company_id: Optional[int],
        source_company_ids: Sequence[int],
        source_director_id: Optional[int],
        source_genre_mask: Optional[int],
        source_lang_id: Optional[int],
    ) -> np.ndarray:
        """Blend semantic similarity, credibility quality, era, genre overlap, and credit synergy."""
        bayesian = self.store.bayesian_norm[pool_idx]
        votes = self.store.vote_counts[pool_idx]
        vote_norm = self.store.vote_norm[pool_idx]
        pop_norm = self.store.popularity_norm[pool_idx]
        years = self.store.years[pool_idx]
        genre_masks = self.store.genre_masks[pool_idx]

        # Smooth log-vote credibility prevents 0-vote TMDB records from inheriting free C=6.26 quality
        cred = np.clip(
            np.log1p(votes.astype(np.float32)) / np.log1p(np.float32(250.0)), 0.0, 1.0
        )
        effective_quality = cred * bayesian + (1.0 - cred) * np.float32(0.24)

        if source_year and source_year > 0:
            valid_yr = years > 0
            year_sig = np.full(len(pool_idx), 0.45, dtype=np.float32)
            diff = np.minimum(np.abs(years[valid_yr].astype(np.int32) - source_year), 40)
            year_sig[valid_yr] = np.maximum(0.0, 1.0 - diff.astype(np.float32) / 40.0)
        else:
            year_sig = np.full(len(pool_idx), 0.5, dtype=np.float32)

        if source_genre_mask and int(source_genre_mask) > 0:
            src_u32 = np.uint32(int(source_genre_mask))
            inter = _popcount_uint32(genre_masks & src_u32)
            union = np.maximum(_popcount_uint32(genre_masks | src_u32), 1.0)
            genre_jaccard = (inter / union).astype(np.float32)
        else:
            genre_jaccard = np.zeros(len(pool_idx), dtype=np.float32)

        mode = spec.discovery_mode
        if mode == "pure_similarity":
            rel = 0.85 * pool_sims + 0.07 * genre_jaccard + 0.08 * rrf_norm
        elif mode == "critics":
            rel = (
                0.45 * pool_sims
                + 0.30 * effective_quality
                + 0.11 * vote_norm
                + 0.06 * genre_jaccard
                + 0.08 * rrf_norm
            )
        elif mode == "hidden_gems":
            gem_sweet = np.where((votes >= 45) & (votes <= 4500), 1.0, 0.25).astype(np.float32)
            rel = (
                0.55 * pool_sims
                + 0.18 * effective_quality
                + 0.12 * gem_sweet
                - 0.05 * pop_norm
                + 0.08 * genre_jaccard
                + 0.12 * rrf_norm
            )
        else:  # balanced
            rel = (
                0.58 * pool_sims
                + 0.16 * effective_quality
                + 0.08 * vote_norm
                + 0.06 * genre_jaccard
                + 0.04 * year_sig
                + 0.08 * rrf_norm
            )

        if source_director_id is not None and source_director_id >= 0:
            same_dir = self.store.director_ids[pool_idx] == source_director_id
            dir_boost = 0.045 if mode != "pure_similarity" else 0.03
            rel = np.where(same_dir, rel + dir_boost, rel)

        active_cos = [int(c) for c in source_company_ids if int(c) >= 0]
        if not active_cos and source_company_id is not None and source_company_id >= 0:
            active_cos = [int(source_company_id)]
        if active_cos and not spec.exclude_same_company and mode != "critics":
            pool_cos = self.store.company_ids_mat[pool_idx]
            same_co = np.zeros(len(pool_idx), dtype=bool)
            for cid in active_cos:
                same_co |= np.any(pool_cos == cid, axis=1)
            rel = np.where(same_co, rel + 0.025, rel)

        if source_lang_id is not None and source_lang_id > 0 and mode == "balanced":
            same_lang = self.store.lang_ids[pool_idx] == source_lang_id
            rel = np.where(same_lang, rel + 0.015, rel)

        return rel

    def _apply_compatibility_and_credibility_gates(
        self,
        pool_idx: np.ndarray,
        rel: np.ndarray,
        spec: QuerySpec,
        source_genre_mask: Optional[int],
        source_runtime: Optional[int],
        source_votes: Optional[int],
    ) -> np.ndarray:
        """Dampen incompatible formats (shorts/docs/low TV), tonal horror drift, and low-vote stubs."""
        votes = self.store.vote_counts[pool_idx]
        runtimes = self.store.runtimes[pool_idx]
        genre_masks = self.store.genre_masks[pool_idx]
        req_genres_low = {g.lower().replace(" ", "") for g in spec.genres}
        mood_low = (spec.mood_query or "").lower()
        mode = spec.discovery_mode

        wants_doc = "documentary" in req_genres_low or "documentary" in mood_low or (
            source_genre_mask is not None
            and self.store.doc_genre_bit > 0
            and bool(source_genre_mask & self.store.doc_genre_bit)
        )
        wants_tv = "tvmovie" in req_genres_low or (
            source_genre_mask is not None
            and self.store.tv_genre_bit > 0
            and bool(source_genre_mask & self.store.tv_genre_bit)
        )
        wants_short = (
            (spec.max_runtime is not None and spec.max_runtime < 55)
            or "short" in mood_low
            or (source_runtime is not None and 0 < source_runtime < 50)
        )

        if not wants_short:
            rel = np.where((runtimes > 0) & (runtimes < 50), rel - 0.28, rel)
        if not wants_doc and self.store.doc_genre_bit > 0:
            rel = np.where((genre_masks & np.uint32(self.store.doc_genre_bit)) != 0, rel - 0.30, rel)
        if not wants_tv and self.store.tv_genre_bit > 0:
            is_low_tv = ((genre_masks & np.uint32(self.store.tv_genre_bit)) != 0) & (votes < 800)
            rel = np.where(is_low_tv, rel - 0.18, rel)

        if (
            self.store.horror_genre_bit > 0
            and source_genre_mask is not None
            and not bool(source_genre_mask & self.store.horror_genre_bit)
            and "horror" not in req_genres_low
            and "horror" not in mood_low
            and mode != "pure_similarity"
        ):
            is_low_horror = ((genre_masks & np.uint32(self.store.horror_genre_bit)) != 0) & (votes < 4000)
            rel = np.where(is_low_horror, rel - 0.07, rel)

        popular_seed = source_votes is None or source_votes >= 250
        n_over_50 = int(np.count_nonzero(votes >= 50))
        if mode in ("balanced", "critics"):
            if popular_seed and n_over_50 >= min(spec.count, 15):
                rel = np.where(votes < 50, rel - 0.26, rel)
                rel = np.where(votes < 15, rel - 0.44, rel)
            else:
                rel = np.where(votes < 25, rel - 0.18, rel)
                rel = np.where(votes < 5, rel - 0.35, rel)
        elif mode == "hidden_gems":
            rel = np.where(votes < 25, rel - 0.36, rel)
        else:
            rel = np.where(votes < 5, rel - 0.22, rel)

        return rel

    def _select_mmr_diverse(
        self,
        pool_idx: np.ndarray,
        rel: np.ndarray,
        pool_sims: np.ndarray,
        spec: QuerySpec,
    ) -> Tuple[List[int], List[float]]:
        """Select top-K via greedy MMR with franchise stem and director anti-clumping caps."""
        mmr_cap = min(len(pool_idx), max(spec.count * 8, 120))
        top_order = np.argsort(rel)[::-1][:mmr_cap]
        cand_indices = pool_idx[top_order]
        cand_rel = rel[top_order]
        cand_sims = pool_sims[top_order]

        if spec.diversity <= 0.01 or len(cand_indices) <= 1:
            selected_pos = list(range(min(spec.count, len(cand_indices))))
            return (
                [int(cand_indices[p]) for p in selected_pos],
                [float(cand_sims[p]) for p in selected_pos],
            )

        rel_min = float(np.min(cand_rel))
        rel_span = max(float(np.max(cand_rel)) - rel_min, 1e-6)
        rel_norm = (cand_rel - rel_min) / rel_span

        cand_vecs = self.store.decode_vectors_batch(cand_indices)
        pair_sim = np.clip(cand_vecs @ cand_vecs.T, 0.0, 1.0)
        stems = self.store.stem_hashes[cand_indices]
        dirs = self.store.director_ids[cand_indices]

        mode = spec.discovery_mode
        lam = 1.0 - float(spec.diversity)
        selected_positions: List[int] = []
        selected_mask = np.zeros(len(cand_indices), dtype=bool)
        max_sim_to_selected = np.zeros(len(cand_indices), dtype=np.float32)
        stem_counts: Dict[int, int] = {}
        dir_counts: Dict[int, int] = {}
        max_per_franchise = 2 if mode != "pure_similarity" else spec.count
        max_per_director = 3 if (mode != "pure_similarity" and spec.count >= 8) else spec.count

        for _ in range(min(spec.count, len(cand_indices))):
            if not selected_positions:
                best_pos = 0
            else:
                mmr_scores = lam * rel_norm - (1.0 - lam) * max_sim_to_selected
                mmr_scores[selected_mask] = -1e9
                for pos in range(len(cand_indices)):
                    if not selected_mask[pos]:
                        if stem_counts.get(int(stems[pos]), 0) >= max_per_franchise:
                            mmr_scores[pos] -= 0.35
                        d_id = int(dirs[pos])
                        if d_id >= 0 and dir_counts.get(d_id, 0) >= max_per_director:
                            mmr_scores[pos] -= 0.14
                best_pos = int(np.argmax(mmr_scores))

            selected_positions.append(best_pos)
            selected_mask[best_pos] = True
            sh = int(stems[best_pos])
            stem_counts[sh] = stem_counts.get(sh, 0) + 1
            d_sel = int(dirs[best_pos])
            if d_sel >= 0:
                dir_counts[d_sel] = dir_counts.get(d_sel, 0) + 1
            np.maximum(max_sim_to_selected, pair_sim[:, best_pos], out=max_sim_to_selected)

        return (
            [int(cand_indices[p]) for p in selected_positions],
            [float(cand_sims[p]) for p in selected_positions],
        )

    def rerank_and_diversify(
        self,
        pool_idx: np.ndarray,
        pool_sims: np.ndarray,
        rrf_norm: np.ndarray,
        spec: QuerySpec,
        source_year: Optional[int] = None,
        source_company_id: Optional[int] = None,
        source_company_ids: Sequence[int] = (),
        source_director_id: Optional[int] = None,
        source_genre_mask: Optional[int] = None,
        source_runtime: Optional[int] = None,
        source_votes: Optional[int] = None,
        source_lang_id: Optional[int] = None,
    ) -> Tuple[List[int], List[float]]:
        """Score candidates with credibility/format guards, then select top-K via MMR."""
        if len(pool_idx) == 0:
            return [], []

        rel = self._compute_base_relevance(
            pool_idx=pool_idx,
            pool_sims=pool_sims,
            rrf_norm=rrf_norm,
            spec=spec,
            source_year=source_year,
            source_company_id=source_company_id,
            source_company_ids=source_company_ids,
            source_director_id=source_director_id,
            source_genre_mask=source_genre_mask,
            source_lang_id=source_lang_id,
        )
        rel = self._apply_compatibility_and_credibility_gates(
            pool_idx=pool_idx,
            rel=rel,
            spec=spec,
            source_genre_mask=source_genre_mask,
            source_runtime=source_runtime,
            source_votes=source_votes,
        )
        return self._select_mmr_diverse(pool_idx, rel, pool_sims, spec)

    @staticmethod
    def build_explanation(
        candidate: Dict[str, object],
        similarity: float,
        source_movies: Sequence[Dict[str, object]] = (),
        mood_query: str = "",
    ) -> MatchExplanation:
        """Generate accurate, transparent XAI reason tags for why a film surfaced."""
        # Map BGE/SVD cosine similarity smoothly to an intuitive 0-99 match percentage
        raw_sim = max(0.05, min(0.99, float(similarity)))
        match_pct = int(round(raw_sim * 100))

        src_genres = set()
        src_keywords = set()
        src_years: List[int] = []
        src_companies = set()
        src_directors = set()
        src_cast = set()

        for src in source_movies:
            src_genres.update(g for g in src.get("genres", []) if isinstance(g, str))
            src_keywords.update(k.lower() for k in src.get("keywords", []) if isinstance(k, str))
            if src.get("year"):
                src_years.append(int(src["year"]))
            for co in src.get("companies", []) or [src.get("production")]:
                if isinstance(co, str) and co and co != "Independent":
                    src_companies.add(co)
            src_directors.update(d for d in src.get("directors", []) if isinstance(d, str))
            src_cast.update(c for c in src.get("cast", []) if isinstance(c, str))

        cand_genres = [g for g in candidate.get("genres", []) if isinstance(g, str)]
        shared_genres = [g for g in cand_genres if g in src_genres][:3]

        cand_keywords = [k for k in candidate.get("keywords", []) if isinstance(k, str)]
        shared_keywords = [k for k in cand_keywords if k.lower() in src_keywords][:3]

        cand_directors = [d for d in candidate.get("directors", []) if isinstance(d, str)]
        shared_dirs = [d for d in cand_directors if d in src_directors]

        cand_cast = [c for c in candidate.get("cast", []) if isinstance(c, str)]
        shared_cast = [c for c in cand_cast if c in src_cast]

        cand_companies = [c for c in (candidate.get("companies", []) or [candidate.get("production")]) if isinstance(c, str)]
        shared_cos = [c for c in cand_companies if c in src_companies]

        reasons: List[str] = []
        if shared_dirs:
            reasons.append(f"Director: {shared_dirs[0]}")
        elif shared_cast:
            reasons.append(f"Cast: {shared_cast[0]}")

        if shared_genres:
            reasons.append(f"Shared: {', '.join(shared_genres[:2])}")
        if shared_keywords:
            pretty_themes = [k.strip().title() for k in shared_keywords[:2] if k.strip()]
            if pretty_themes:
                reasons.append(f"Themes: {', '.join(pretty_themes)}")
        elif mood_query:
            reasons.append("Plot & Vibe Alignment")

        if shared_cos and len(reasons) < 3:
            reasons.append(f"Studio: {shared_cos[0]}")

        if float(candidate.get("rating_num") or 0) >= 7.8 and int(candidate.get("votes_num") or 0) >= 1500:
            reasons.append("Critically Acclaimed")
        elif 40 <= int(candidate.get("votes_num") or 0) <= 3500 and float(candidate.get("rating_num") or 0) >= 7.2:
            reasons.append("Hidden Gem")
        elif candidate.get("year") and src_years:
            avg_yr = sum(src_years) / len(src_years)
            if abs(int(candidate["year"]) - avg_yr) <= 6 and (shared_keywords or shared_dirs):
                reasons.append("Same Era")

        if not reasons:
            reasons.append("Close Tonal & Narrative Fit")

        return MatchExplanation(
            match_pct=match_pct,
            shared_genres=shared_genres,
            shared_keywords=shared_keywords,
            reasons=reasons[:3],
        )

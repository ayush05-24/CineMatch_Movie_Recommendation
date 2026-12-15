"""
Stage 2-4 ranking: vectorized Bayesian quality blend, greedy MMR diversity,
franchise anti-clumping, and human-readable XAI match explanations.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from recommender.domain.models import MatchExplanation, QuerySpec
from recommender.repositories.catalog_store import CatalogStore


class MultiStageReranker:
    """Apply quality-aware reranking, MMR diversity, and XAI explanation generation."""

    def __init__(self, store: CatalogStore):
        self.store = store

    def rerank_and_diversify(
        self,
        pool_idx: np.ndarray,
        pool_sims: np.ndarray,
        rrf_norm: np.ndarray,
        spec: QuerySpec,
        source_year: Optional[int] = None,
        source_company_id: Optional[int] = None,
        source_lang_id: Optional[int] = None,
    ) -> Tuple[List[int], List[float]]:
        """Score candidates per discovery mode, then select top-K via MMR + anti-clumping."""
        if len(pool_idx) == 0:
            return [], []

        bayesian = self.store.bayesian_norm[pool_idx]
        votes = self.store.vote_counts[pool_idx]
        vote_norm = self.store.vote_norm[pool_idx]
        pop_norm = self.store.popularity_norm[pool_idx]
        years = self.store.years[pool_idx]

        if source_year and source_year > 0:
            valid_yr = years > 0
            year_sig = np.full(len(pool_idx), 0.45, dtype=np.float32)
            diff = np.minimum(np.abs(years[valid_yr].astype(np.int32) - source_year), 40)
            year_sig[valid_yr] = np.maximum(0.0, 1.0 - diff.astype(np.float32) / 40.0)
        else:
            year_sig = np.full(len(pool_idx), 0.5, dtype=np.float32)

        mode = spec.discovery_mode
        if mode == "pure_similarity":
            rel = 0.90 * pool_sims + 0.10 * rrf_norm
        elif mode == "critics":
            rel = (
                0.45 * pool_sims
                + 0.30 * bayesian
                + 0.13 * vote_norm
                + 0.06 * year_sig
                + 0.06 * rrf_norm
            )
        elif mode == "hidden_gems":
            # Favor strong similarity & high rating with moderate vote counts (50..4,500)
            gem_sweet = np.where((votes >= 40) & (votes <= 4500), 1.0, 0.25).astype(np.float32)
            rel = (
                0.56 * pool_sims
                + 0.18 * bayesian
                + 0.14 * gem_sweet
                - 0.06 * pop_norm
                + 0.12 * rrf_norm
            )
        else:  # balanced
            rel = (
                0.56 * pool_sims
                + 0.14 * bayesian
                + 0.10 * vote_norm
                + 0.06 * pop_norm
                + 0.06 * year_sig
                + 0.08 * rrf_norm
            )

        if source_company_id is not None and source_company_id >= 0 and mode != "pure_similarity":
            same_co = self.store.company_ids[pool_idx] == source_company_id
            rel = np.where(same_co, rel - 0.025, rel)

        if source_lang_id is not None and source_lang_id > 0 and mode == "balanced":
            same_lang = self.store.lang_ids[pool_idx] == source_lang_id
            rel = np.where(same_lang, rel + 0.015, rel)

        if mode not in ("pure_similarity", "hidden_gems"):
            rel = np.where(votes < 40, rel - 0.08, rel)
        elif mode == "hidden_gems":
            rel = np.where(votes < 20, rel - 0.12, rel)

        # Narrow to top M_mmr candidates for fast greedy MMR + franchise anti-clumping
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

        # Normalized relevance [0, 1] for stable MMR balancing
        rel_min = float(np.min(cand_rel))
        rel_span = max(float(np.max(cand_rel)) - rel_min, 1e-6)
        rel_norm = (cand_rel - rel_min) / rel_span

        cand_vecs = np.stack([self.store.decode_vector(int(i)) for i in cand_indices], axis=0)
        pair_sim = np.clip(cand_vecs @ cand_vecs.T, 0.0, 1.0)
        stems = self.store.stem_hashes[cand_indices]

        lam = 1.0 - float(spec.diversity)  # higher diversity -> lower lam
        selected_positions: List[int] = []
        selected_mask = np.zeros(len(cand_indices), dtype=bool)
        max_sim_to_selected = np.zeros(len(cand_indices), dtype=np.float32)
        stem_counts: Dict[int, int] = {}
        max_per_franchise = 2 if mode != "pure_similarity" else spec.count

        for _ in range(min(spec.count, len(cand_indices))):
            if not selected_positions:
                best_pos = 0
            else:
                mmr_scores = lam * rel_norm - (1.0 - lam) * max_sim_to_selected
                mmr_scores[selected_mask] = -1e9
                for pos in range(len(cand_indices)):
                    if not selected_mask[pos] and stem_counts.get(int(stems[pos]), 0) >= max_per_franchise:
                        mmr_scores[pos] -= 0.35
                best_pos = int(np.argmax(mmr_scores))

            selected_positions.append(best_pos)
            selected_mask[best_pos] = True
            sh = int(stems[best_pos])
            stem_counts[sh] = stem_counts.get(sh, 0) + 1
            np.maximum(max_sim_to_selected, pair_sim[:, best_pos], out=max_sim_to_selected)

        return (
            [int(cand_indices[p]) for p in selected_positions],
            [float(cand_sims[p]) for p in selected_positions],
        )

    @staticmethod
    def build_explanation(
        candidate: Dict[str, object],
        similarity: float,
        source_movies: Sequence[Dict[str, object]] = (),
        mood_query: str = "",
    ) -> MatchExplanation:
        """Generate user-friendly XAI reason tags explaining why a film surfaced."""
        match_pct = int(round(max(0.05, min(0.99, float(similarity))) * 100))

        src_genres = set()
        src_keywords = set()
        src_years: List[int] = []
        src_companies = set()

        for src in source_movies:
            src_genres.update(g for g in src.get("genres", []) if isinstance(g, str))
            src_keywords.update(k.lower() for k in src.get("keywords", []) if isinstance(k, str))
            if src.get("year"):
                src_years.append(int(src["year"]))
            co = str(src.get("production") or "")
            if co and co != "Independent":
                src_companies.add(co)

        cand_genres = [g for g in candidate.get("genres", []) if isinstance(g, str)]
        shared_genres = [g for g in cand_genres if g in src_genres][:3]

        cand_keywords = [k for k in candidate.get("keywords", []) if isinstance(k, str)]
        shared_keywords = [k for k in cand_keywords if k.lower() in src_keywords][:3]

        reasons: List[str] = []
        if shared_genres:
            reasons.append(f"Shared: {', '.join(shared_genres[:2])}")
        if shared_keywords:
            reasons.append(f"Themes: {', '.join(shared_keywords[:2])}")
        elif mood_query:
            reasons.append("Plot & vibe alignment")

        cand_year = candidate.get("year")
        if cand_year and src_years:
            avg_yr = sum(src_years) / len(src_years)
            if abs(int(cand_year) - avg_yr) <= 6:
                reasons.append("Same era")
        if float(candidate.get("rating_num") or 0) >= 7.8 and int(candidate.get("votes_num") or 0) >= 1500:
            reasons.append("Critically acclaimed")
        elif 40 <= int(candidate.get("votes_num") or 0) <= 3500 and float(candidate.get("rating_num") or 0) >= 7.2:
            reasons.append("Hidden gem")
        if str(candidate.get("production") or "") in src_companies:
            reasons.append("Same studio")

        if not reasons:
            reasons.append("Close narrative & tonal profile")

        return MatchExplanation(
            match_pct=match_pct,
            shared_genres=shared_genres,
            shared_keywords=shared_keywords,
            reasons=reasons[:3],
        )

"""
Multi-generator vector + lexical RRF candidate retrieval:
  - Tier-1: Exhaustive chunked INT8 cosine scan over the 60k Credible Cinema Core (0% IVF miss)
  - Tier-2: IVF cluster probing + PQ LUT scoring across the 1.22M long-tail catalog
  - Dual-Affinity Multi-Seed scoring (prevents centroid collapse onto generic genre hubs)
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from recommender.domain.models import QuerySpec
from recommender.repositories.catalog_store import CatalogStore
from recommender.repositories.sqlite_search import SqliteSearchRepository


class HybridScorer:
    """Retrieve and score top candidate movie indices with bounded RAM & zero core misses."""

    def __init__(self, store: CatalogStore, search_repo: SqliteSearchRepository):
        self.store = store
        self.search_repo = search_repo

    def build_query_components(
        self,
        seed_indices: Sequence[int] = (),
        dislike_indices: Sequence[int] = (),
        mood_query: str = "",
    ) -> Tuple[Optional[np.ndarray], List[np.ndarray], Optional[np.ndarray]]:
        """Return (aggregate_query_vec, individual_seed_vecs, dislike_centroid_vec)."""
        seed_vecs = [self.store.decode_vector(int(i)) for i in seed_indices]
        parts: List[np.ndarray] = []

        if seed_vecs:
            parts.append(np.mean(np.stack(seed_vecs, axis=0), axis=0))

        if mood_query:
            mood_vec = self.store.encode_mood_query(mood_query)
            if mood_vec is not None:
                parts.append(mood_vec * (0.65 if seed_vecs else 1.0))

        if not parts:
            return None, [], None

        vec = np.sum(parts, axis=0).astype(np.float32)

        dislike_vec: Optional[np.ndarray] = None
        if dislike_indices:
            dis_vecs = np.stack([self.store.decode_vector(int(i)) for i in dislike_indices], axis=0)
            dislike_vec = np.mean(dis_vecs, axis=0).astype(np.float32)
            dis_norm = float(np.linalg.norm(dislike_vec))
            if dis_norm > 1e-12:
                dislike_vec = (dislike_vec / dis_norm).astype(np.float32)
                vec = vec - 0.35 * dislike_vec
            else:
                dislike_vec = None

        norm = float(np.linalg.norm(vec))
        if norm <= 1e-12:
            return None, seed_vecs, dislike_vec
        return (vec / norm).astype(np.float32), seed_vecs, dislike_vec

    def build_query_vector(
        self,
        seed_indices: Sequence[int] = (),
        dislike_indices: Sequence[int] = (),
        mood_query: str = "",
    ) -> Optional[np.ndarray]:
        """Backward-compatible single-vector query builder."""
        agg_vec, _, _ = self.build_query_components(
            seed_indices=seed_indices, dislike_indices=dislike_indices, mood_query=mood_query
        )
        return agg_vec

    def _pq_score_indices(self, lut: np.ndarray, cand_idx: np.ndarray) -> np.ndarray:
        """Compute PQ Asymmetric Distance inner-product scores for candidate indices."""
        if len(cand_idx) == 0:
            return np.empty(0, dtype=np.float32)
        codes_sub = np.asarray(self.store.pq_codes[cand_idx], dtype=np.intp)
        scores = np.zeros(len(cand_idx), dtype=np.float32)
        for m in range(self.store.pq_subspaces):
            scores += lut[m, codes_sub[:, m]]
        return scores

    def _core_int8_score_chunked(
        self, query_vec: np.ndarray, core_idx: np.ndarray, chunk_size: int = 16384
    ) -> np.ndarray:
        """Compute exact INT8 cosine scores in bounded-RAM chunks for Tier-1 core indices."""
        n_core = len(core_idx)
        if n_core == 0 or self.store.core_embeddings_int8 is None:
            return np.empty(0, dtype=np.float32)
        scores = np.empty(n_core, dtype=np.float32)
        inv_127 = np.float32(1.0 / 127.0)
        for s in range(0, n_core, chunk_size):
            e = min(s + chunk_size, n_core)
            sl = core_idx[s:e]
            block = np.asarray(self.store.core_embeddings_int8[sl], dtype=np.float32)
            block *= inv_127
            scores[s:e] = block @ query_vec
        return scores

    def retrieve_candidates(
        self,
        query_vec: np.ndarray,
        spec: QuerySpec,
        excluded_indices: Iterable[int] = (),
        source_company_id: Optional[int] = None,
        source_company_ids: Sequence[int] = (),
        lexical_query_text: str = "",
        seed_vectors: Sequence[np.ndarray] = (),
        dislike_vector: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Return (candidate_indices, cosine_similarities, normalized_rrf_bonus).
        Combines exhaustive exact INT8 Tier-1 scoring on credible films with IVF-PQ tail probing
        and dual-affinity multi-seed fusion.
        """
        valid_mask = self.store.build_filter_mask(
            spec,
            excluded_indices=excluded_indices,
            source_company_id=source_company_id,
            source_company_ids=source_company_ids,
        )
        n_valid = int(np.count_nonzero(valid_mask))
        if n_valid == 0:
            empty_i = np.empty(0, dtype=np.int32)
            empty_f = np.empty(0, dtype=np.float32)
            return empty_i, empty_f, empty_f

        lut = np.einsum(
            "mcd,md->mc",
            self.store.pq_codebooks,
            query_vec.reshape(self.store.pq_subspaces, self.store.pq_subdim),
        ).astype(np.float32)

        # Lexical BM25 retrieval for Reciprocal Rank Fusion (RRF)
        bm25_idx: List[int] = []
        if lexical_query_text:
            raw_bm25 = self.search_repo.lexical_bm25_candidates(lexical_query_text, limit=180)
            bm25_idx = [i for i in raw_bm25 if 0 <= i < self.store.n_movies and bool(valid_mask[i])]

        pool_k = min(n_valid, max(spec.count * 40, 650))
        core_n = self.store.core_int8_n

        if self.store.core_embeddings_int8 is not None and core_n > 0:
            # Tier 1: Exhaustive zero-miss INT8 scoring across all credible films meeting filters
            core_idx = np.flatnonzero(valid_mask[:core_n]).astype(np.int32)
            core_scores = self._core_int8_score_chunked(query_vec, core_idx)

            # Tier 2: IVF-PQ + BM25 candidates from the long tail (>= core_n)
            tail_chunks: List[np.ndarray] = []
            centroid_sims = self.store.ivf_centroids @ query_vec
            n_clusters = len(self.store.ivf_centroids)
            n_probe = min(n_clusters, max(24, min(48, max(24, n_clusters // 22))))
            top_clusters = np.argpartition(centroid_sims, -n_probe)[-n_probe:]
            for cid in top_clusters:
                s = int(self.store.ivf_offsets[cid])
                e = int(self.store.ivf_offsets[cid + 1])
                if e > s:
                    sl = self.store.ivf_indices[s:e]
                    tail_sl = sl[sl >= core_n]
                    if len(tail_sl):
                        tail_chunks.append(tail_sl)

            if tail_chunks:
                gathered_tail = np.concatenate(tail_chunks)
                tail_cand = gathered_tail[valid_mask[gathered_tail]].astype(np.int32)
            else:
                tail_cand = np.empty(0, dtype=np.int32)

            if bm25_idx:
                bm25_arr = np.asarray([i for i in bm25_idx if i >= core_n], dtype=np.int32)
                if len(bm25_arr):
                    extra = bm25_arr[~np.isin(bm25_arr, tail_cand)]
                    if len(extra):
                        tail_cand = np.concatenate([tail_cand, extra])

            # Keep tail candidates if few core matches passed strict filters, or top tail matches for hidden gems
            if len(core_idx) < spec.count * 3 and len(tail_cand) < spec.count * 3:
                tail_cand = np.flatnonzero(valid_mask[core_n:]).astype(np.int32) + np.int32(core_n)

            tail_scores = self._pq_score_indices(lut, tail_cand)
            core_keep = min(len(core_idx), max(spec.count * 32, 500))
            tail_keep = min(len(tail_cand), max(150, pool_k - core_keep))

            if len(core_idx) > core_keep:
                top_c = np.argpartition(core_scores, -core_keep)[-core_keep:]
                core_idx = core_idx[top_c]
                core_scores = core_scores[top_c]

            if len(tail_cand) > tail_keep:
                top_t = np.argpartition(tail_scores, -tail_keep)[-tail_keep:]
                tail_cand = tail_cand[top_t]
                tail_scores = tail_scores[top_t]

            pool_idx = np.concatenate([core_idx, tail_cand]).astype(np.int32, copy=False)
            pool_sims = np.concatenate([core_scores, tail_scores]).astype(np.float32, copy=False)

            # Force-include any BM25 hits inside core that didn't surface in top core_keep (very rare)
            if bm25_idx:
                bm25_missing = [i for i in bm25_idx if not np.any(pool_idx == i)]
                if bm25_missing:
                    miss_arr = np.asarray(bm25_missing[:80], dtype=np.int32)
                    miss_vecs = self.store.decode_vectors_batch(miss_arr)
                    miss_sims = (miss_vecs @ query_vec).astype(np.float32)
                    pool_idx = np.concatenate([pool_idx, miss_arr])
                    pool_sims = np.concatenate([pool_sims, miss_sims])
        else:
            # Fallback path when no separate Tier-1 core exists (e.g., compact smoke tests)
            if n_valid <= 90_000:
                cand_idx = np.flatnonzero(valid_mask).astype(np.int32)
                pq_scores = self._pq_score_indices(lut, cand_idx)
            else:
                centroid_sims = self.store.ivf_centroids @ query_vec
                n_clusters = len(self.store.ivf_centroids)
                n_probe = min(n_clusters, max(24, min(48, max(24, n_clusters // 22))))
                top_clusters = np.argpartition(centroid_sims, -n_probe)[-n_probe:]
                chunks = [
                    self.store.ivf_indices[int(self.store.ivf_offsets[cid]) : int(self.store.ivf_offsets[cid + 1])]
                    for cid in top_clusters
                    if int(self.store.ivf_offsets[cid + 1]) > int(self.store.ivf_offsets[cid])
                ]
                gathered = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int32)
                if bm25_idx:
                    bm25_arr = np.asarray(bm25_idx, dtype=np.int32)
                    extra = bm25_arr[~np.isin(bm25_arr, gathered)]
                    if len(extra):
                        gathered = np.concatenate([gathered, extra])
                cand_idx = gathered[valid_mask[gathered]].astype(np.int32)
                if len(cand_idx) < spec.count * 4:
                    cand_idx = np.flatnonzero(valid_mask).astype(np.int32)
                pq_scores = self._pq_score_indices(lut, cand_idx)

            if len(cand_idx) > pool_k:
                top_pos = np.argpartition(pq_scores, -pool_k)[-pool_k:]
                pool_idx = cand_idx[top_pos]
                pool_sims = pq_scores[top_pos]
            else:
                pool_idx = cand_idx
                pool_sims = pq_scores

            if self.store.embeddings_int8 is not None and len(pool_idx) > 0:
                int8_slice = np.asarray(self.store.embeddings_int8[pool_idx], dtype=np.float32) / 127.0
                pool_sims = (int8_slice @ query_vec).astype(np.float32)

        # Dual-Affinity scoring for Multi-Seed Blends (requires matching ALL seeds, not just genre midpoint)
        if len(seed_vectors) >= 2 and len(pool_idx) > 0:
            cand_vecs = self.store.decode_vectors_batch(pool_idx)
            seed_mat = np.stack(seed_vectors, axis=0).astype(np.float32)
            per_seed_sims = cand_vecs @ seed_mat.T
            dual_sims = 0.55 * np.mean(per_seed_sims, axis=1) + 0.45 * np.min(per_seed_sims, axis=1)
            if dislike_vector is not None:
                dual_sims = dual_sims - 0.28 * np.maximum(0.0, cand_vecs @ dislike_vector)
            pool_sims = dual_sims.astype(np.float32)

        # Compute RRF fusion score combining dense similarity rank + BM25 lexical rank
        dense_order = np.argsort(pool_sims)[::-1]
        rrf_scores = np.zeros(len(pool_idx), dtype=np.float32)
        idx_to_pos: Dict[int, int] = {}
        for rank_0, pos in enumerate(dense_order):
            rrf_scores[pos] += 1.0 / (60.0 + float(rank_0 + 1))
            idx_to_pos[int(pool_idx[pos])] = int(pos)

        for rank_0, m_idx in enumerate(bm25_idx):
            pos = idx_to_pos.get(m_idx)
            if pos is not None:
                rrf_scores[pos] += 1.0 / (60.0 + float(rank_0 + 1))

        rrf_max = max(float(np.max(rrf_scores)) if len(rrf_scores) else 0.0, 1e-6)
        rrf_norm = (rrf_scores / rrf_max).astype(np.float32)
        return pool_idx, np.clip(pool_sims, -1.0, 1.0).astype(np.float32), rrf_norm

"""
Multi-generator vector + lexical RRF candidate retrieval (PQ + IVF + optional INT8 rescore).
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from recommender.domain.models import QuerySpec
from recommender.repositories.catalog_store import CatalogStore
from recommender.repositories.sqlite_search import SqliteSearchRepository


class HybridScorer:
    """Retrieve and score top candidate movie indices in < 25 ms."""

    def __init__(self, store: CatalogStore, search_repo: SqliteSearchRepository):
        self.store = store
        self.search_repo = search_repo

    def build_query_vector(
        self,
        seed_indices: Sequence[int] = (),
        dislike_indices: Sequence[int] = (),
        mood_query: str = "",
    ) -> Optional[np.ndarray]:
        """Build a normalized float32 query embedding from seed movies, dislikes, or mood text."""
        parts: List[np.ndarray] = []

        if seed_indices:
            seed_vecs = np.stack([self.store.decode_vector(int(i)) for i in seed_indices], axis=0)
            mean_seed = np.mean(seed_vecs, axis=0)
            parts.append(mean_seed)

        if mood_query:
            mood_vec = self.store.encode_mood_query(mood_query)
            if mood_vec is not None:
                parts.append(mood_vec * (0.65 if seed_indices else 1.0))

        if not parts:
            return None

        vec = np.sum(parts, axis=0).astype(np.float32)

        if dislike_indices:
            dis_vecs = np.stack([self.store.decode_vector(int(i)) for i in dislike_indices], axis=0)
            vec = vec - 0.35 * np.mean(dis_vecs, axis=0)

        norm = float(np.linalg.norm(vec))
        if norm <= 1e-12:
            return None
        return (vec / norm).astype(np.float32)

    def _pq_score_indices(self, lut: np.ndarray, cand_idx: np.ndarray) -> np.ndarray:
        """Compute PQ Asymmetric Distance inner-product scores for candidate indices."""
        if len(cand_idx) == 0:
            return np.empty(0, dtype=np.float32)
        codes_sub = np.asarray(self.store.pq_codes[cand_idx], dtype=np.intp)
        scores = np.zeros(len(cand_idx), dtype=np.float32)
        for m in range(self.store.pq_subspaces):
            scores += lut[m, codes_sub[:, m]]
        return scores

    def retrieve_candidates(
        self,
        query_vec: np.ndarray,
        spec: QuerySpec,
        excluded_indices: Iterable[int] = (),
        source_company_id: Optional[int] = None,
        lexical_query_text: str = "",
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Return (candidate_indices, cosine_similarities, normalized_rrf_bonus).
        Uses full masked PQ scoring when <=120k items match filters, or IVF cluster probing + RRF for broad 1.22M scans.
        """
        valid_mask = self.store.build_filter_mask(
            spec, excluded_indices=excluded_indices, source_company_id=source_company_id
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
            raw_bm25 = self.search_repo.lexical_bm25_candidates(lexical_query_text, limit=150)
            bm25_idx = [i for i in raw_bm25 if 0 <= i < self.store.n_movies and bool(valid_mask[i])]

        if n_valid <= 90_000:
            cand_idx = np.flatnonzero(valid_mask).astype(np.int32)
            pq_scores = self._pq_score_indices(lut, cand_idx)
        else:
            # Probe top IVF clusters for broad 1.22M retrieval
            centroid_sims = self.store.ivf_centroids @ query_vec
            n_clusters = len(self.store.ivf_centroids)
            n_probe = min(n_clusters, max(24, min(42, max(24, n_clusters // 24))))
            top_clusters = np.argpartition(centroid_sims, -n_probe)[-n_probe:]

            chunks: List[np.ndarray] = []
            for cid in top_clusters:
                s = int(self.store.ivf_offsets[cid])
                e = int(self.store.ivf_offsets[cid + 1])
                if e > s:
                    chunks.append(self.store.ivf_indices[s:e])

            gathered = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int32)
            if bm25_idx:
                bm25_arr = np.asarray(bm25_idx, dtype=np.int32)
                extra = bm25_arr[~np.isin(bm25_arr, gathered)]
                if len(extra):
                    gathered = np.concatenate([gathered, extra])

            cand_idx = gathered[valid_mask[gathered]].astype(np.int32)
            if len(cand_idx) < spec.count * 4:
                # Fallback if filters happen to miss top IVF probes
                cand_idx = np.flatnonzero(valid_mask).astype(np.int32)
            pq_scores = self._pq_score_indices(lut, cand_idx)

        pool_k = min(len(cand_idx), max(spec.count * 35, 500))
        if len(cand_idx) > pool_k:
            top_pos = np.argpartition(pq_scores, -pool_k)[-pool_k:]
            pool_idx = cand_idx[top_pos]
            pool_sims = pq_scores[top_pos]
        else:
            pool_idx = cand_idx
            pool_sims = pq_scores

        # Optional exact INT8 rescore when embeddings_int8.npy is present
        if self.store.embeddings_int8 is not None and len(pool_idx) > 0:
            int8_slice = np.asarray(self.store.embeddings_int8[pool_idx], dtype=np.float32) / 127.0
            pool_sims = (int8_slice @ query_vec).astype(np.float32)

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

"""
Columnar NumPy catalog store and mmap-backed vector artifacts.
Designed to hold 1.22M+ movie filter arrays in ~25 MB and PQ codes in ~74 MB.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set

import numpy as np

from recommender.domain.models import QuerySpec
from training.text_norm import hash_delete_key, tokenize_query

logger = logging.getLogger(__name__)


class CatalogStore:
    """Thread-safe read-only store over vectorized catalog arrays and PQ/IVF indices."""

    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        self._mood_lock = threading.Lock()
        self._mood_loaded = False
        self._mood_vocab: Dict[str, int] = {}
        self._mood_idf: Optional[np.ndarray] = None
        self._mood_stop_words: Set[str] = set()
        self._mood_ngram_max: int = 2
        self._mood_sublinear: bool = True
        self._mood_svd_components: Optional[np.ndarray] = None

        config_path = self.model_dir / "config.json"
        arrays_path = self.model_dir / "catalog_arrays.npz"
        pq_codes_path = self.model_dir / "pq_codes.npy"
        pq_books_path = self.model_dir / "pq_codebooks.npy"
        ivf_centroids_path = self.model_dir / "ivf_centroids.npy"
        ivf_indices_path = self.model_dir / "ivf_indices.npy"
        ivf_offsets_path = self.model_dir / "ivf_offsets.npy"

        required = (
            config_path,
            arrays_path,
            pq_codes_path,
            pq_books_path,
            ivf_centroids_path,
            ivf_indices_path,
            ivf_offsets_path,
        )
        missing = [p.name for p in required if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"Model directory '{self.model_dir}' is missing v3 artifacts: {', '.join(missing)}"
            )

        self.config: Dict[str, object] = json.loads(config_path.read_text(encoding="utf-8"))
        self.n_movies = int(self.config["n_movies"])
        self.genres_vocab: List[str] = list(self.config.get("genres_vocab", []))
        self.languages_vocab: List[str] = list(self.config.get("languages_vocab", []))
        self.genre_to_bit: Dict[str, int] = {
            g.lower().replace(" ", ""): (1 << idx) for idx, g in enumerate(self.genres_vocab)
        }
        self.lang_to_id: Dict[str, int] = {l.lower(): idx + 1 for idx, l in enumerate(self.languages_vocab)}

        with np.load(arrays_path, allow_pickle=False) as arrays:
            self.ids = np.array(arrays["id"], dtype=np.int64, copy=True)
            self.vote_counts = np.array(arrays["vote_count"], dtype=np.int32, copy=True)
            self.vote_averages = np.array(arrays["vote_average"], dtype=np.float32, copy=True)
            self.bayesian_scores = np.array(arrays["bayesian_score"], dtype=np.float32, copy=True)
            self.popularity = np.array(arrays["popularity"], dtype=np.float32, copy=True)
            self.years = np.array(arrays["year"], dtype=np.int16, copy=True)
            self.decades = np.array(arrays["decade"], dtype=np.int16, copy=True)
            self.runtimes = np.array(arrays["runtime"], dtype=np.uint16, copy=True)
            self.genre_masks = np.array(arrays["genre_mask"], dtype=np.uint32, copy=True)
            self.lang_ids = np.array(arrays["lang_id"], dtype=np.uint16, copy=True)
            self.company_ids = np.array(arrays["company_id"], dtype=np.int32, copy=True)
            if "company_ids" in arrays.files:
                self.company_ids_mat = np.array(arrays["company_ids"], dtype=np.int32, copy=True)
            else:
                self.company_ids_mat = self.company_ids[:, None]
            if "director_id" in arrays.files:
                self.director_ids = np.array(arrays["director_id"], dtype=np.int32, copy=True)
            else:
                self.director_ids = np.full(self.n_movies, -1, dtype=np.int32)
            self.has_semantic = np.array(arrays["has_semantic"], dtype=np.uint8, copy=True)
            self.stem_hashes = np.array(arrays["stem_hash"], dtype=np.int64, copy=True)

        self.doc_genre_bit = int(self.genre_to_bit.get("documentary", 0))
        self.tv_genre_bit = int(self.genre_to_bit.get("tvmovie", 0))
        self.anim_genre_bit = int(self.genre_to_bit.get("animation", 0))
        self.horror_genre_bit = int(self.genre_to_bit.get("horror", 0))

        # Compact O(log N) TMDB id -> row idx lookup (~14.6 MB for 1.22M vs ~85 MB Python dict)
        self._id_sort_order = np.argsort(self.ids).astype(np.uint32, copy=False)
        self._ids_sorted = self.ids[self._id_sort_order]

        # Precompute normalized scalar signals for Stage-2 reranking (release temp logs immediately)
        self.bayesian_norm = np.clip(self.bayesian_scores / 10.0, 0.0, 1.0).astype(np.float32)
        pop_log = np.log1p(np.maximum(self.popularity, 0.0))
        pop_max = max(float(np.max(pop_log)), 1.0)
        self.popularity_norm = (pop_log / pop_max).astype(np.float32)
        del pop_log

        vote_log = np.log1p(np.maximum(self.vote_counts.astype(np.float32), 0.0))
        vote_max = max(float(np.max(vote_log)), 1.0)
        self.vote_norm = (vote_log / vote_max).astype(np.float32)
        del vote_log

        # Memory-map large PQ tables (>4 MB) to eliminate ~78 MB permanent private heap RSS on 512 MB hosts
        mmap_pq = "r" if pq_codes_path.stat().st_size > 4 * 1024 * 1024 else None
        self.pq_codes = np.load(pq_codes_path, allow_pickle=False, mmap_mode=mmap_pq)
        self.pq_codebooks = np.load(pq_books_path, allow_pickle=False).astype(np.float32, copy=False)
        self.pq_subspaces, _, self.pq_subdim = self.pq_codebooks.shape
        self.embedding_dim = self.pq_subspaces * self.pq_subdim

        self.ivf_centroids = np.load(ivf_centroids_path, allow_pickle=False).astype(np.float32, copy=False)
        self.ivf_indices = np.load(ivf_indices_path, allow_pickle=False)
        self.ivf_offsets = np.load(ivf_offsets_path, allow_pickle=False)

        int8_path = self.model_dir / "embeddings_int8.npy"
        self.embeddings_int8 = (
            np.load(int8_path, allow_pickle=False, mmap_mode="r") if int8_path.exists() else None
        )
        core_int8_path = self.model_dir / "core_embeddings_int8.npy"
        self.core_embeddings_int8 = (
            np.load(core_int8_path, allow_pickle=False, mmap_mode="r")
            if core_int8_path.exists()
            else None
        )
        self.core_int8_n = (
            int(len(self.core_embeddings_int8)) if self.core_embeddings_int8 is not None else 0
        )

        logger.info(
            "CatalogStore loaded %s titles (%s semantic, dim=%s, pq_M=%s, ivf_K=%s, core_int8=%s, int8=%s)",
            f"{self.n_movies:,}",
            f"{int(self.has_semantic.sum()):,}",
            self.embedding_dim,
            self.pq_subspaces,
            len(self.ivf_centroids),
            self.core_int8_n,
            self.embeddings_int8 is not None,
        )

    def idx_from_tmdb_id(self, tmdb_id: int) -> Optional[int]:
        pos = int(np.searchsorted(self._ids_sorted, tmdb_id))
        if pos < len(self._ids_sorted) and int(self._ids_sorted[pos]) == tmdb_id:
            return int(self._id_sort_order[pos])
        return None

    def indices_from_tmdb_ids(self, tmdb_ids: Sequence[int]) -> List[int]:
        out: List[int] = []
        for mid in tmdb_ids:
            idx = self.idx_from_tmdb_id(int(mid))
            if idx is not None:
                out.append(idx)
        return out

    def decode_vector(self, idx: int) -> np.ndarray:
        """Reconstruct a normalized float32 embedding for one movie."""
        if self.embeddings_int8 is not None:
            vec = np.asarray(self.embeddings_int8[idx], dtype=np.float32) / 127.0
        elif self.core_embeddings_int8 is not None and 0 <= idx < self.core_int8_n:
            vec = np.asarray(self.core_embeddings_int8[idx], dtype=np.float32) / 127.0
        else:
            codes = self.pq_codes[idx]
            subvecs = self.pq_codebooks[np.arange(self.pq_subspaces), codes]
            vec = subvecs.reshape(-1).astype(np.float32, copy=False)

        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec = vec / norm
        return vec

    def decode_vectors_batch(self, indices: np.ndarray) -> np.ndarray:
        """Reconstruct normalized float32 vectors for a batch of indices cleanly."""
        if len(indices) == 0:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        if self.embeddings_int8 is not None:
            mat = np.asarray(self.embeddings_int8[indices], dtype=np.float32) / 127.0
        elif self.core_embeddings_int8 is not None and bool(np.all(indices < self.core_int8_n)):
            mat = np.asarray(self.core_embeddings_int8[indices], dtype=np.float32) / 127.0
        else:
            mat = np.stack([self.decode_vector(int(i)) for i in indices], axis=0)
        norms = np.clip(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12, None)
        return (mat / norms).astype(np.float32, copy=False)

    def encode_mood_query(self, mood_text: str) -> Optional[np.ndarray]:
        """Project arbitrary free-text mood/plot input into the normalized SVD embedding space."""
        tokens = tokenize_query(mood_text, max_tokens=100)
        if not tokens:
            return None

        self._ensure_mood_weights()
        if not self._mood_vocab or self._mood_idf is None or self._mood_svd_components is None:
            return None

        filtered = [t for t in tokens if t not in self._mood_stop_words]
        if not filtered:
            filtered = tokens

        ngrams: List[str] = list(filtered)
        if self._mood_ngram_max >= 2 and len(filtered) > 1:
            ngrams.extend(f"{filtered[i]} {filtered[i + 1]}" for i in range(len(filtered) - 1))

        counts: Dict[int, int] = {}
        for gram in ngrams:
            col = self._mood_vocab.get(gram)
            if col is not None:
                counts[col] = counts.get(col, 0) + 1

        if not counts:
            return None

        cols = np.fromiter(counts.keys(), dtype=np.int32)
        tfs = np.fromiter(counts.values(), dtype=np.float32)
        if self._mood_sublinear:
            tfs = 1.0 + np.log(tfs)
        weights = tfs * self._mood_idf[cols]
        w_norm = float(np.linalg.norm(weights))
        if w_norm > 1e-12:
            weights = weights / w_norm

        # Project sparse active columns through SVD components (float16 -> float32)
        selected_comp = self._mood_svd_components[:, cols].astype(np.float32)
        vec = selected_comp @ weights
        v_norm = float(np.linalg.norm(vec))
        if v_norm <= 1e-12:
            return None
        return (vec / v_norm).astype(np.float32)

    def _ensure_mood_weights(self) -> None:
        if self._mood_loaded:
            return
        with self._mood_lock:
            if self._mood_loaded:
                return
            vocab_path = self.model_dir / "mood_tfidf_vocab.json"
            proj_path = self.model_dir / "mood_proj.npz"
            svd_path = proj_path if proj_path.exists() else (self.model_dir / "mood_svd.npz")
            if vocab_path.exists() and svd_path.exists():
                payload = json.loads(vocab_path.read_text(encoding="utf-8"))
                self._mood_vocab = {k: int(v) for k, v in payload.get("vocab", {}).items()}
                self._mood_idf = np.asarray(payload.get("idf", []), dtype=np.float32)
                self._mood_stop_words = set(payload.get("stop_words", []))
                ngram_range = payload.get("ngram_range", [1, 2])
                self._mood_ngram_max = int(ngram_range[1]) if len(ngram_range) >= 2 else 1
                self._mood_sublinear = bool(payload.get("sublinear_tf", True))
                with np.load(svd_path, allow_pickle=False) as svd_npz:
                    self._mood_svd_components = np.array(svd_npz["components"], dtype=np.float16, copy=True)
            self._mood_loaded = True

    def build_filter_mask(
        self,
        spec: QuerySpec,
        excluded_indices: Iterable[int] = (),
        source_company_id: Optional[int] = None,
        source_company_ids: Sequence[int] = (),
    ) -> np.ndarray:
        """Compute vectorized boolean eligibility mask across all N movies in < 2 ms."""
        mask = self.has_semantic == 1

        if spec.min_year is not None:
            mask &= self.years >= spec.min_year
        if spec.max_year is not None:
            mask &= (self.years > 0) & (self.years <= spec.max_year)
        if spec.min_rating is not None:
            mask &= self.vote_averages >= np.float32(spec.min_rating)
        if spec.min_runtime is not None:
            mask &= self.runtimes >= spec.min_runtime
        if spec.max_runtime is not None:
            mask &= (self.runtimes > 0) & (self.runtimes <= spec.max_runtime)

        if spec.language:
            lid = self.lang_to_id.get(spec.language.lower())
            if lid is not None:
                mask &= self.lang_ids == lid
            else:
                mask[:] = False

        if spec.genres:
            target_bits = 0
            for genre in spec.genres:
                target_bits |= self.genre_to_bit.get(genre.lower().replace(" ", ""), 0)
            if target_bits:
                mask &= (self.genre_masks & np.uint32(target_bits)) != 0
            else:
                mask[:] = False

        if spec.exclude_same_company:
            exclude_cos = [int(c) for c in source_company_ids if int(c) >= 0]
            if not exclude_cos and source_company_id is not None and source_company_id >= 0:
                exclude_cos = [int(source_company_id)]
            for cid in exclude_cos:
                mask &= ~np.any(self.company_ids_mat == cid, axis=1)

        for ex_idx in excluded_indices:
            if 0 <= ex_idx < self.n_movies:
                mask[ex_idx] = False

        return mask

    @staticmethod
    def company_id_from_name(name: str) -> int:
        if not name:
            return -1
        return hash_delete_key(name.casefold()) & 0x7FFFFFFF

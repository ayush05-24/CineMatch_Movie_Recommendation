"""
Scalable, pickle-free CineMatch training pipeline for the full TMDB dataset.

Builds:
  - catalog_arrays.npz    : Columnar NumPy filter & scoring arrays (years, ratings, bitmasks, etc.)
  - pq_codes.npy          : Product Quantized uint8 codes (fits 1.22M movies in ~74 MB)
  - pq_codebooks.npy      : PQ subspace centroids (float32)
  - ivf_centroids.npy     : Coarse IVF cluster centroids (float32)
  - ivf_indices.npy       : Contiguous cluster-ordered movie row indices (int32)
  - ivf_offsets.npy       : Cluster offset boundaries (int32)
  - mood_tfidf_vocab.json : Safe JSON vocabulary + IDF weights for free-text mood search
  - mood_svd.npz          : Safe float16 SVD components for free-text mood projection
  - search.db             : Disk-backed SQLite B-Tree + FTS5 trigram/BM25 + int64-hashed SymDelete
  - config.json           : Model metadata, vocabularies, Bayesian constants
  - manifest.json         : SHA-256 checksums for integrity verification
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import tempfile
import time
import warnings
from ast import literal_eval
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from nltk.stem.snowball import SnowballStemmer
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    from training.text_norm import (
        compact_alnum,
        generate_sym_deletes,
        hash_delete_key,
        normalize_text,
        strip_leading_article,
        tokenize_query,
    )
except ImportError:  # pragma: no cover - direct script execution
    from text_norm import (  # type: ignore
        compact_alnum,
        generate_sym_deletes,
        hash_delete_key,
        normalize_text,
        strip_leading_article,
        tokenize_query,
    )

warnings.filterwarnings("ignore", category=FutureWarning)

try:
    import torch
    import torch.nn.functional as torch_functional
except Exception:  # pragma: no cover - optional dependency
    torch = None
    torch_functional = None


PROFILE_DEFAULTS = {
    "smoke": {
        "min_votes": 500,
        "max_movies": 2000,
        "n_components": 128,
        "pq_subspaces": 32,
        "ivf_clusters": 32,
        "sym_top_n": 2000,
        "save_int8": True,
    },
    "medium": {
        "min_votes": 50,
        "max_movies": None,
        "n_components": 256,
        "pq_subspaces": 64,
        "ivf_clusters": 256,
        "sym_top_n": 25000,
        "save_int8": True,
    },
    "full": {
        "min_votes": 0,
        "max_movies": None,
        "n_components": 384,
        "pq_subspaces": 64,
        "ivf_clusters": 1024,
        "sym_top_n": 50000,
        "save_int8": False,
    },
}


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest in 4 MB streaming chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(4 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


class MovieRecommenderTrainer:
    """Train pickle-free hybrid vector + SQLite search artifacts."""

    def __init__(
        self,
        output_dir: str | Path = "./training/models",
        n_components: int = 384,
        pq_subspaces: int = 64,
        ivf_clusters: int = 1024,
        sym_top_n: int = 50000,
        use_gpu: bool = True,
        save_int8: bool = False,
    ):
        if n_components % pq_subspaces != 0:
            raise ValueError(
                f"n_components ({n_components}) must be divisible by pq_subspaces ({pq_subspaces})"
            )
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.n_components = int(n_components)
        self.pq_subspaces = int(pq_subspaces)
        self.ivf_clusters = int(ivf_clusters)
        self.sym_top_n = int(sym_top_n)
        self.use_gpu = use_gpu
        self.save_int8 = save_int8
        self.stemmer = SnowballStemmer("english")
        self.gpu_used = False
        self.gpu_device: Optional[str] = None

    @staticmethod
    def parse_list_field(value: object, key: str = "name") -> List[str]:
        """Parse comma-separated strings or JSON-like lists of dicts into clean strings."""
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return []
        text = str(value).strip()
        if not text or text == "[]" or text.lower() == "nan":
            return []

        if text.startswith("["):
            try:
                parsed = literal_eval(text)
                if isinstance(parsed, list):
                    out: List[str] = []
                    for item in parsed:
                        if isinstance(item, dict) and key in item and item[key]:
                            out.append(str(item[key]).strip())
                        elif isinstance(item, str) and item.strip():
                            out.append(item.strip())
                    return out
            except Exception:
                pass

        return [part.strip() for part in text.split(",") if part.strip()]

    @staticmethod
    def _extract_year(value: object) -> int:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return 0
        s = str(value).strip()
        if len(s) >= 4 and s[:4].isdigit():
            yr = int(s[:4])
            if 1870 <= yr <= 2035:
                return yr
        return 0

    @staticmethod
    def _runtime_bucket(runtime: int) -> str:
        if runtime <= 0:
            return ""
        if runtime < 60:
            return "dur_shortfilm"
        if runtime < 95:
            return "dur_tight"
        if runtime <= 135:
            return "dur_standard"
        return "dur_epic"

    @staticmethod
    def _budget_bucket(budget: int) -> str:
        if budget <= 0:
            return ""
        if budget < 2_000_000:
            return "scale_micro"
        if budget < 20_000_000:
            return "scale_indie"
        if budget < 80_000_000:
            return "scale_mid"
        return "scale_blockbuster"

    @staticmethod
    def _title_stem_hash(title: str) -> int:
        """Hash normalized title stem (without sequel numbers/subtitles) for anti-clumping."""
        base = str(title).split(":")[0].split("-")[0]
        norm = normalize_text(base)
        tokens = [t for t in norm.split() if not t.isdigit() and t not in ("the", "a", "an", "part")]
        stem = " ".join(tokens[:3]) or norm
        return hash_delete_key(stem)

    def load_data(self, data_path: str | Path) -> pd.DataFrame:
        path = Path(data_path)
        if path.is_file():
            csv_path = path
        else:
            csv_path = path / "data" / "TMDB_movie_dataset_v11.csv"
            if not csv_path.exists():
                csv_path = path / "TMDB_movie_dataset_v11.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Dataset not found: {csv_path}")

        print(f"Loading TMDB dataset from {csv_path} ...")
        usecols = [
            "id",
            "title",
            "original_title",
            "vote_average",
            "vote_count",
            "status",
            "release_date",
            "revenue",
            "runtime",
            "adult",
            "backdrop_path",
            "budget",
            "homepage",
            "imdb_id",
            "original_language",
            "overview",
            "popularity",
            "poster_path",
            "tagline",
            "genres",
            "production_companies",
            "production_countries",
            "spoken_languages",
            "keywords",
        ]
        df = pd.read_csv(csv_path, usecols=usecols, low_memory=False)
        print(f"Loaded {len(df):,} raw rows")
        return df

    def clean_and_prepare(
        self,
        df: pd.DataFrame,
        min_votes: int = 0,
        include_adult: bool = False,
        max_movies: Optional[int] = None,
    ) -> Tuple[pd.DataFrame, float, float]:
        print("Cleaning, deduplicating by TMDB ID, enforcing SafeSearch, and computing Bayesian scores...")

        df = df[df["status"].fillna("") == "Released"].copy()
        df = df[df["title"].notna()].copy()
        df["title"] = df["title"].astype(str).str.strip()
        df = df[df["title"].str.len() > 0].copy()

        if not include_adult and "adult" in df.columns:
            adult_mask = df["adult"].fillna(False).astype(bool)
            excluded_adult = int(adult_mask.sum())
            df = df[~adult_mask].copy()
            print(f"Filtered out {excluded_adult:,} adult titles (SafeSearch default)")

        df["id"] = pd.to_numeric(df["id"], errors="coerce").fillna(-1).astype(np.int64)
        df = df[df["id"] > 0].copy()

        df["vote_count"] = pd.to_numeric(df["vote_count"], errors="coerce").fillna(0).clip(lower=0).astype(np.int32)
        df["vote_average"] = (
            pd.to_numeric(df["vote_average"], errors="coerce").fillna(0.0).clip(0.0, 10.0).astype(np.float32)
        )
        df["popularity"] = (
            pd.to_numeric(df["popularity"], errors="coerce").fillna(0.0).clip(lower=0.0).astype(np.float32)
        )
        df["runtime"] = (
            pd.to_numeric(df["runtime"], errors="coerce").fillna(0).clip(0, 65000).astype(np.uint16)
        )
        df["budget"] = pd.to_numeric(df["budget"], errors="coerce").fillna(0).clip(lower=0).astype(np.int64)
        df["revenue"] = pd.to_numeric(df["revenue"], errors="coerce").fillna(0).clip(lower=0).astype(np.int64)

        # Deduplicate strictly by TMDB id, keeping the highest-voted record
        df = df.sort_values(["vote_count", "popularity"], ascending=[False, False])
        df = df.drop_duplicates(subset=["id"], keep="first")

        if min_votes > 0:
            df = df[df["vote_count"] >= min_votes].copy()

        # IMDb-style Bayesian rating constant C (global mean across titles with >=20 votes)
        trusted_votes = df[df["vote_count"] >= 20]["vote_average"]
        bayesian_c = float(trusted_votes.mean()) if len(trusted_votes) else 6.0
        bayesian_m = 100.0
        v = df["vote_count"].to_numpy(dtype=np.float32)
        r = df["vote_average"].to_numpy(dtype=np.float32)
        bayesian = (v / (v + bayesian_m)) * r + (bayesian_m / (v + bayesian_m)) * bayesian_c
        df["bayesian_score"] = bayesian.astype(np.float32)

        # Sort deterministically by popularity / Bayesian impact so common films sit at lowest indices
        sort_score = df["bayesian_score"].to_numpy(dtype=np.float32) * np.log1p(v + 1.0)
        df["_sort_score"] = sort_score
        df = df.sort_values(["_sort_score", "vote_count", "id"], ascending=[False, False, True]).drop(
            columns=["_sort_score"]
        )

        if max_movies is not None and len(df) > max_movies:
            df = df.head(max_movies).copy()

        df = df.reset_index(drop=True)

        # Disambiguate colliding titles cleanly using release year while preserving raw title
        years = [self._extract_year(val) for val in df["release_date"].tolist()]
        df["year"] = np.array(years, dtype=np.int16)
        df["decade"] = (df["year"] // 10 * 10).astype(np.int16)

        title_cf_counts = Counter(t.casefold() for t in df["title"].tolist())
        display_titles: List[str] = []
        seen_display: Counter = Counter()
        for raw_title, yr in zip(df["title"].tolist(), years):
            if title_cf_counts[raw_title.casefold()] > 1 and yr > 0:
                candidate = f"{raw_title} ({yr})"
            else:
                candidate = raw_title
            seen_display[candidate.casefold()] += 1
            if seen_display[candidate.casefold()] > 1 and yr > 0 and f"({yr})" not in candidate:
                candidate = f"{raw_title} ({yr})"
            display_titles.append(candidate)
        df["display_title"] = display_titles

        print(f"Prepared {len(df):,} clean Released non-adult titles (Bayesian C={bayesian_c:.3f}, m={bayesian_m:.0f})")
        return df, bayesian_c, bayesian_m

    def build_soups_and_vocab(self, df: pd.DataFrame) -> Tuple[List[str], np.ndarray, List[str], List[str], Dict[str, int]]:
        """Build weighted semantic soups, parsed lists, and bitmask/vocabulary encodings."""
        print("Engineering semantic features from all metadata columns...")

        n = len(df)
        soups: List[str] = [""] * n
        has_semantic = np.zeros(n, dtype=np.uint8)

        genres_parsed: List[List[str]] = []
        keywords_parsed: List[List[str]] = []
        companies_primary: List[str] = []
        spoken_langs_parsed: List[List[str]] = []

        genre_counter: Counter = Counter()
        lang_counter: Counter = Counter()
        company_counter: Counter = Counter()

        raw_genres = df["genres"].tolist()
        raw_keywords = df["keywords"].tolist()
        raw_companies = df["production_companies"].tolist()
        raw_countries = df["production_countries"].tolist()
        raw_spoken = df["spoken_languages"].tolist()
        raw_overview = df["overview"].tolist()
        raw_tagline = df["tagline"].tolist()
        raw_orig_lang = df["original_language"].tolist()
        years = df["year"].tolist()
        runtimes = df["runtime"].tolist()
        budgets = df["budget"].tolist()

        stem_cache: Dict[str, str] = {}

        def stem_word(tok: str) -> str:
            cached = stem_cache.get(tok)
            if cached is None:
                cached = self.stemmer.stem(tok)
                stem_cache[tok] = cached
            return cached

        for i in range(n):
            g_list = self.parse_list_field(raw_genres[i])
            k_list = self.parse_list_field(raw_keywords[i])[:15]
            c_list = self.parse_list_field(raw_companies[i])
            ctry_list = self.parse_list_field(raw_countries[i])[:2]
            sp_list = self.parse_list_field(raw_spoken[i])[:4]

            genres_parsed.append(g_list)
            keywords_parsed.append(k_list)
            primary_co = c_list[0] if c_list else ""
            companies_primary.append(primary_co)
            spoken_langs_parsed.append(sp_list)

            for g in g_list:
                genre_counter[g] += 1
            lang_code = str(raw_orig_lang[i]).strip().lower() if pd.notna(raw_orig_lang[i]) else ""
            if lang_code:
                lang_counter[lang_code] += 1
            if primary_co:
                company_counter[primary_co] += 1

            ov_tokens = tokenize_query(raw_overview[i], max_tokens=75) if pd.notna(raw_overview[i]) else []
            tg_tokens = tokenize_query(raw_tagline[i], max_tokens=20) if pd.notna(raw_tagline[i]) else []

            kw_tokens = [stem_word(k.lower().replace(" ", "")) for k in k_list if k]
            genre_tokens = [g.lower().replace(" ", "") for g in g_list if g]

            if not (ov_tokens or genre_tokens or kw_tokens or tg_tokens):
                continue

            parts: List[str] = []
            if kw_tokens:
                parts.extend(kw_tokens * 3)
            if genre_tokens:
                parts.extend(genre_tokens * 3)
            if ov_tokens:
                parts.extend(ov_tokens)
            if tg_tokens:
                parts.extend(tg_tokens * 2)
            if primary_co:
                parts.append(primary_co.lower().replace(" ", ""))
            for ctry in ctry_list:
                parts.append(ctry.lower().replace(" ", ""))
            if lang_code:
                parts.append(f"lang_{lang_code}")
            yr = int(years[i])
            if yr > 0:
                parts.append(f"decade_{(yr // 10) * 10}")
            rt_tok = self._runtime_bucket(int(runtimes[i]))
            if rt_tok:
                parts.append(rt_tok)
            bg_tok = self._budget_bucket(int(budgets[i]))
            if bg_tok:
                parts.append(bg_tok)

            soup_str = " ".join(parts)
            if len(soup_str) >= 8:
                soups[i] = soup_str
                has_semantic[i] = 1

        # Top <=32 genres fit into a single uint32 bitmask for O(1) vectorized filtering
        genres_vocab = [g for g, _ in genre_counter.most_common(32)]
        genre_to_bit = {g: (1 << idx) for idx, g in enumerate(genres_vocab)}
        genre_masks = np.zeros(n, dtype=np.uint32)
        for i, g_list in enumerate(genres_parsed):
            mask = 0
            for g in g_list:
                bit = genre_to_bit.get(g)
                if bit:
                    mask |= bit
            genre_masks[i] = mask

        languages_vocab = [l for l, _ in lang_counter.most_common(512)]
        lang_to_id = {l: idx + 1 for idx, l in enumerate(languages_vocab)}  # 0 reserved for unknown
        lang_ids = np.zeros(n, dtype=np.uint16)
        for i, raw_l in enumerate(raw_orig_lang):
            lc = str(raw_l).strip().lower() if pd.notna(raw_l) else ""
            lang_ids[i] = lang_to_id.get(lc, 0)

        company_ids = np.array(
            [hash_delete_key(co.casefold()) & 0x7FFFFFFF if co else -1 for co in companies_primary],
            dtype=np.int32,
        )

        df["_genres_list"] = genres_parsed
        df["_keywords_list"] = keywords_parsed
        df["_primary_company"] = companies_primary
        df["_spoken_list"] = spoken_langs_parsed
        df["has_semantic"] = has_semantic
        df["_genre_mask"] = genre_masks
        df["_lang_id"] = lang_ids
        df["_company_id"] = company_ids

        print(f"Semantic-enabled titles: {int(has_semantic.sum()):,} / {n:,} ({has_semantic.mean()*100:.1f}%)")
        return soups, has_semantic, genres_vocab, languages_vocab, genre_to_bit

    def vectorize_and_compress(
        self,
        soups: List[str],
        has_semantic: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, TfidfVectorizer, TruncatedSVD]:
        """Compute TF-IDF + batched TruncatedSVD embeddings, IVF clusters, and PQ codes."""
        n = len(soups)
        sem_indices = np.flatnonzero(has_semantic == 1)
        n_sem = len(sem_indices)
        if n_sem < 10:
            raise RuntimeError(f"Too few semantic titles ({n_sem}) to build recommender vectors.")

        max_features = 10000 if n_sem < 10000 else (18000 if n_sem < 50000 else 30000)
        print(f"Fitting TF-IDF (max_features={max_features:,}) on {n_sem:,} semantic films...")

        sem_soups = [soups[idx] for idx in sem_indices]
        tfidf = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.75,
            stop_words="english",
            max_features=max_features,
            sublinear_tf=True,
            dtype=np.float32,
        )
        tfidf_matrix = tfidf.fit_transform(sem_soups)
        print(f"TF-IDF matrix shape: {tfidf_matrix.shape}")

        actual_components = min(self.n_components, tfidf_matrix.shape[0] - 1, tfidf_matrix.shape[1] - 1)
        # Ensure divisibility by pq_subspaces
        actual_components = max(self.pq_subspaces, (actual_components // self.pq_subspaces) * self.pq_subspaces)
        print(f"Fitting TruncatedSVD with {actual_components} components...")
        svd = TruncatedSVD(n_components=actual_components, random_state=42, algorithm="randomized", n_iter=7)
        svd.fit(tfidf_matrix)
        print(f"Explained variance ratio: {float(svd.explained_variance_ratio_.sum()):.3f}")

        # Project and L2-normalize in bounded batches via temporary disk memmap to avoid RAM spikes
        with tempfile.TemporaryDirectory(dir=self.output_dir) as tmpdir:
            emb_mmap_path = Path(tmpdir) / "sem_emb_f32.dat"
            sem_emb = np.memmap(emb_mmap_path, dtype=np.float32, mode="w+", shape=(n_sem, actual_components))
            try:
                use_cuda = bool(self.use_gpu and torch is not None and torch.cuda.is_available())
                if use_cuda:
                    self.gpu_device = torch.cuda.get_device_name(0)
                    self.gpu_used = True
                    print(f"Projecting & normalizing batches using GPU: {self.gpu_device}")

                batch_size = 50000
                for start in range(0, n_sem, batch_size):
                    end = min(start + batch_size, n_sem)
                    dense_batch = svd.transform(tfidf_matrix[start:end]).astype(np.float32)
                    if use_cuda:
                        try:
                            tensor = torch.from_numpy(dense_batch).to("cuda", non_blocking=True)
                            tensor = torch_functional.normalize(tensor, p=2, dim=1)
                            sem_emb[start:end] = tensor.detach().cpu().numpy()
                            continue
                        except Exception:
                            use_cuda = False
                            self.gpu_used = False
                            self.gpu_device = None
                    norms = np.linalg.norm(dense_batch, axis=1, keepdims=True)
                    norms = np.clip(norms, 1e-12, None)
                    sem_emb[start:end] = dense_batch / norms
                sem_emb.flush()

                # Fit IVF coarse clusters on semantic vectors
                n_clusters = min(self.ivf_clusters, max(8, n_sem // 16))
                print(f"Fitting IVF coarse quantizer ({n_clusters} clusters)...")
                sample_n = min(100000, n_sem)
                rng = np.random.default_rng(42)
                sample_idx = np.sort(rng.choice(n_sem, size=sample_n, replace=False)) if n_sem > sample_n else np.arange(n_sem)
                sample_vecs = np.asarray(sem_emb[sample_idx], dtype=np.float32)

                ivf_km = MiniBatchKMeans(
                    n_clusters=n_clusters, batch_size=4096, n_init=1, max_iter=25, random_state=42
                )
                ivf_km.fit(sample_vecs)
                ivf_centroids = ivf_km.cluster_centers_.astype(np.float32)
                c_norms = np.clip(np.linalg.norm(ivf_centroids, axis=1, keepdims=True), 1e-12, None)
                ivf_centroids /= c_norms

                # Assign every semantic movie to nearest IVF centroid in batches
                cluster_assignments = np.empty(n_sem, dtype=np.int32)
                centroids_t = ivf_centroids.T
                for start in range(0, n_sem, batch_size):
                    end = min(start + batch_size, n_sem)
                    sims = np.asarray(sem_emb[start:end], dtype=np.float32) @ centroids_t
                    cluster_assignments[start:end] = np.argmax(sims, axis=1).astype(np.int32)

                order_in_sem = np.argsort(cluster_assignments, kind="stable")
                sorted_clusters = cluster_assignments[order_in_sem]
                ivf_indices = sem_indices[order_in_sem].astype(np.int32)
                counts = np.bincount(sorted_clusters, minlength=n_clusters)
                ivf_offsets = np.zeros(n_clusters + 1, dtype=np.int32)
                np.cumsum(counts, out=ivf_offsets[1:])

                # Fit Product Quantizer (PQ) subspaces
                m_sub = self.pq_subspaces
                subdim = actual_components // m_sub
                print(f"Fitting Product Quantizer (M={m_sub}, subdim={subdim}, k=256)...")
                pq_sample_n = min(40000, n_sem)
                pq_sample = np.asarray(sem_emb[:pq_sample_n], dtype=np.float32)
                pq_codebooks = np.empty((m_sub, 256, subdim), dtype=np.float32)
                for m in range(m_sub):
                    s_col, e_col = m * subdim, (m + 1) * subdim
                    km = MiniBatchKMeans(n_clusters=256, batch_size=2048, n_init=1, max_iter=25, random_state=42 + m)
                    km.fit(pq_sample[:, s_col:e_col])
                    pq_codebooks[m] = km.cluster_centers_.astype(np.float32)

                pq_codes = np.zeros((n, m_sub), dtype=np.uint8)
                for start in range(0, n_sem, batch_size):
                    end = min(start + batch_size, n_sem)
                    batch_vecs = np.asarray(sem_emb[start:end], dtype=np.float32)
                    global_idx = sem_indices[start:end]
                    for m in range(m_sub):
                        s_col, e_col = m * subdim, (m + 1) * subdim
                        sub = batch_vecs[:, s_col:e_col]  # (B, subdim)
                        cb = pq_codebooks[m]  # (256, subdim)
                        # Nearest centroid via squared L2 = ||x||^2 + ||c||^2 - 2 x.c
                        cb_norm2 = np.sum(cb * cb, axis=1)
                        dists = cb_norm2[None, :] - 2.0 * (sub @ cb.T)
                        pq_codes[global_idx, m] = np.argmin(dists, axis=1).astype(np.uint8)

                if self.save_int8:
                    int8_path = self.output_dir / "embeddings_int8.npy"
                    int8_arr = np.lib.format.open_memmap(
                        int8_path, mode="w+", dtype=np.int8, shape=(n, actual_components)
                    )
                    try:
                        int8_arr[:] = 0
                        for start in range(0, n_sem, batch_size):
                            end = min(start + batch_size, n_sem)
                            batch_vecs = np.asarray(sem_emb[start:end], dtype=np.float32)
                            q_batch = np.clip(np.round(batch_vecs * 127.0), -127, 127).astype(np.int8)
                            int8_arr[sem_indices[start:end]] = q_batch
                        int8_arr.flush()
                    finally:
                        if getattr(int8_arr, "_mmap", None) is not None:
                            int8_arr._mmap.close()
                        del int8_arr
                    print(f"Saved optional embeddings_int8.npy ({int8_path.stat().st_size / 1024**2:.1f} MB)")
            finally:
                if getattr(sem_emb, "_mmap", None) is not None:
                    sem_emb._mmap.close()
                del sem_emb

        return pq_codes, pq_codebooks, ivf_centroids, ivf_indices, ivf_offsets, sem_indices, tfidf, svd

    def save_search_db(self, df: pd.DataFrame) -> None:
        """Build disk-backed SQLite DB with B-Tree prefix, FTS5 trigram, BM25 lexical, and int64 SymDelete."""
        db_path = self.output_dir / "search.db"
        if db_path.exists():
            db_path.unlink()

        t0 = time.perf_counter()
        print(f"Building SQLite search & detail store at {db_path} ...")
        con = sqlite3.connect(str(db_path))
        try:
            con.executescript(
                """
                PRAGMA journal_mode = OFF;
                PRAGMA synchronous = OFF;
                PRAGMA temp_store = MEMORY;
                PRAGMA cache_size = -65536;

                CREATE TABLE movies (
                    idx INTEGER PRIMARY KEY,
                    id INTEGER UNIQUE NOT NULL,
                    title TEXT NOT NULL,
                    original_title TEXT NOT NULL,
                    display_title TEXT NOT NULL,
                    title_norm TEXT NOT NULL,
                    orig_norm TEXT NOT NULL,
                    year INTEGER NOT NULL,
                    vote_count INTEGER NOT NULL,
                    vote_average REAL NOT NULL,
                    bayesian_score REAL NOT NULL,
                    runtime INTEGER NOT NULL,
                    original_language TEXT NOT NULL,
                    poster_path TEXT NOT NULL,
                    backdrop_path TEXT NOT NULL,
                    imdb_id TEXT NOT NULL,
                    homepage TEXT NOT NULL,
                    primary_company TEXT NOT NULL,
                    genres_json TEXT NOT NULL,
                    keywords_json TEXT NOT NULL,
                    spoken_languages_json TEXT NOT NULL,
                    budget INTEGER NOT NULL,
                    revenue INTEGER NOT NULL,
                    tagline TEXT NOT NULL,
                    overview TEXT NOT NULL,
                    keywords_text TEXT NOT NULL
                );
                """
            )

            n = len(df)
            titles = df["title"].astype(str).tolist()
            orig_titles = df["original_title"].fillna("").astype(str).tolist()
            disp_titles = df["display_title"].astype(str).tolist()
            ids = df["id"].tolist()
            years = df["year"].tolist()
            votes = df["vote_count"].tolist()
            ratings = df["vote_average"].tolist()
            bayesian = df["bayesian_score"].tolist()
            runtimes = df["runtime"].tolist()
            langs = df["original_language"].fillna("").astype(str).tolist()
            posters = df["poster_path"].fillna("").astype(str).tolist()
            backdrops = df["backdrop_path"].fillna("").astype(str).tolist()
            imdbs = df["imdb_id"].fillna("").astype(str).tolist()
            homepages = df["homepage"].fillna("").astype(str).tolist()
            companies = df["_primary_company"].tolist()
            genres_list = df["_genres_list"].tolist()
            keywords_list = df["_keywords_list"].tolist()
            spoken_list = df["_spoken_list"].tolist()
            budgets = df["budget"].tolist()
            revenues = df["revenue"].tolist()
            taglines = df["tagline"].fillna("").astype(str).tolist()
            overviews = df["overview"].fillna("").astype(str).tolist()

            batch_rows = []
            sym_phrases = []
            sym_edges = []
            seen_sym_phrases = set()
            sym_limit = min(self.sym_top_n, n)

            for idx in range(n):
                t_raw = titles[idx]
                o_raw = orig_titles[idx]
                t_norm = normalize_text(t_raw)
                o_norm = normalize_text(o_raw) if o_raw and o_raw != t_raw else ""
                kw_items = keywords_list[idx]
                kw_text = " ".join(kw_items)

                batch_rows.append(
                    (
                        idx,
                        int(ids[idx]),
                        t_raw,
                        o_raw,
                        disp_titles[idx],
                        t_norm,
                        o_norm,
                        int(years[idx]),
                        int(votes[idx]),
                        round(float(ratings[idx]), 3),
                        round(float(bayesian[idx]), 4),
                        int(runtimes[idx]),
                        langs[idx],
                        posters[idx],
                        backdrops[idx],
                        imdbs[idx],
                        homepages[idx],
                        companies[idx],
                        json.dumps(genres_list[idx], ensure_ascii=False),
                        json.dumps(kw_items, ensure_ascii=False),
                        json.dumps(spoken_list[idx], ensure_ascii=False),
                        int(budgets[idx]),
                        int(revenues[idx]),
                        taglines[idx],
                        overviews[idx],
                        kw_text,
                    )
                )

                # Index top-voted films into disk-backed int64-hashed SymDelete for "Did you mean?"
                if idx < sym_limit and t_norm:
                    variants = [t_norm, strip_leading_article(t_norm), compact_alnum(t_norm)]
                    if o_norm:
                        variants.append(o_norm)
                    for variant in variants:
                        if len(variant) >= 3 and variant not in seen_sym_phrases:
                            seen_sym_phrases.add(variant)
                            pid = len(sym_phrases)
                            sym_phrases.append((pid, variant, idx, int(votes[idx])))
                            for del_key in generate_sym_deletes(variant, prefix_len=11, max_distance=2):
                                sym_edges.append((hash_delete_key(del_key), pid))

                if len(batch_rows) >= 25000:
                    con.executemany(
                        "INSERT INTO movies VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        batch_rows,
                    )
                    batch_rows.clear()

            if batch_rows:
                con.executemany(
                    "INSERT INTO movies VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    batch_rows,
                )

            print("Creating B-Tree indexes, FTS5 trigram, BM25 lexical FTS, and SymDelete tables...")
            con.executescript(
                """
                CREATE INDEX idx_movies_title_norm ON movies(title_norm, vote_count DESC);
                CREATE INDEX idx_movies_orig_norm ON movies(orig_norm, vote_count DESC) WHERE orig_norm != '';
                CREATE INDEX idx_movies_votes ON movies(vote_count DESC);

                CREATE VIRTUAL TABLE movies_fts USING fts5(
                    display_title, title_norm, orig_norm,
                    content='movies', content_rowid='idx',
                    tokenize='trigram'
                );
                INSERT INTO movies_fts(movies_fts) VALUES('rebuild');

                CREATE VIRTUAL TABLE movies_lexical_fts USING fts5(
                    title, genres_json, keywords_text, tagline,
                    content='movies', content_rowid='idx',
                    tokenize='unicode61 remove_diacritics 2'
                );
                INSERT INTO movies_lexical_fts(movies_lexical_fts) VALUES('rebuild');

                CREATE TABLE sym_phrases (
                    pid INTEGER PRIMARY KEY,
                    phrase TEXT NOT NULL,
                    movie_idx INTEGER NOT NULL,
                    votes INTEGER NOT NULL
                );
                CREATE TABLE symdel (
                    dhash INTEGER NOT NULL,
                    pid INTEGER NOT NULL
                );
                """
            )
            con.executemany("INSERT INTO sym_phrases VALUES (?,?,?,?)", sym_phrases)
            for start in range(0, len(sym_edges), 100000):
                con.executemany("INSERT INTO symdel VALUES (?,?)", sym_edges[start : start + 100000])
            con.execute("CREATE INDEX idx_symdel_dhash ON symdel(dhash);")
            con.commit()
        finally:
            con.close()

        print(
            f"Built search.db in {time.perf_counter() - t0:.2f}s | "
            f"size={db_path.stat().st_size / 1024**2:.1f} MB"
        )

    def save_artifacts(
        self,
        df: pd.DataFrame,
        pq_codes: np.ndarray,
        pq_codebooks: np.ndarray,
        ivf_centroids: np.ndarray,
        ivf_indices: np.ndarray,
        ivf_offsets: np.ndarray,
        tfidf: TfidfVectorizer,
        svd: TruncatedSVD,
        genres_vocab: List[str],
        languages_vocab: List[str],
        bayesian_c: float,
        bayesian_m: float,
        dataset_name: str,
        profile_name: str,
    ) -> None:
        print(f"Saving pickle-free artifacts to {self.output_dir} ...")

        np.save(self.output_dir / "pq_codes.npy", pq_codes)
        np.save(self.output_dir / "pq_codebooks.npy", pq_codebooks)
        np.save(self.output_dir / "ivf_centroids.npy", ivf_centroids)
        np.save(self.output_dir / "ivf_indices.npy", ivf_indices)
        np.save(self.output_dir / "ivf_offsets.npy", ivf_offsets)

        stem_hashes = np.array(
            [self._title_stem_hash(t) for t in df["title"].astype(str).tolist()],
            dtype=np.int64,
        )
        np.savez_compressed(
            self.output_dir / "catalog_arrays.npz",
            id=df["id"].to_numpy(dtype=np.int64),
            vote_count=df["vote_count"].to_numpy(dtype=np.int32),
            vote_average=df["vote_average"].to_numpy(dtype=np.float32),
            bayesian_score=df["bayesian_score"].to_numpy(dtype=np.float32),
            popularity=df["popularity"].to_numpy(dtype=np.float32),
            year=df["year"].to_numpy(dtype=np.int16),
            decade=df["decade"].to_numpy(dtype=np.int16),
            runtime=df["runtime"].to_numpy(dtype=np.uint16),
            genre_mask=df["_genre_mask"].to_numpy(dtype=np.uint32),
            lang_id=df["_lang_id"].to_numpy(dtype=np.uint16),
            company_id=df["_company_id"].to_numpy(dtype=np.int32),
            has_semantic=df["has_semantic"].to_numpy(dtype=np.uint8),
            stem_hash=stem_hashes,
        )

        # Safe JSON/NumPy weights for Free-Text Mood/Plot Search (zero pickle)
        vocab_payload = {
            "ngram_range": list(tfidf.ngram_range),
            "sublinear_tf": bool(tfidf.sublinear_tf),
            "stop_words": sorted(list(tfidf.get_stop_words() or [])),
            "vocab": {term: int(idx) for term, idx in tfidf.vocabulary_.items()},
            "idf": [round(float(val), 6) for val in tfidf.idf_.tolist()],
        }
        with open(self.output_dir / "mood_tfidf_vocab.json", "w", encoding="utf-8") as handle:
            json.dump(vocab_payload, handle, separators=(",", ":"))

        np.savez_compressed(
            self.output_dir / "mood_svd.npz",
            components=svd.components_.astype(np.float16),
        )

        self.save_search_db(df)

        config = {
            "schema_version": 3,
            "profile": profile_name,
            "dataset": dataset_name,
            "n_movies": int(len(df)),
            "n_semantic_movies": int(df["has_semantic"].sum()),
            "embedding_dim": int(svd.n_components),
            "pq_subspaces": int(pq_codes.shape[1]),
            "pq_centroids": 256,
            "ivf_clusters": int(len(ivf_centroids)),
            "has_int8_embeddings": bool(self.save_int8 and (self.output_dir / "embeddings_int8.npy").exists()),
            "bayesian_c": round(bayesian_c, 4),
            "bayesian_m": round(bayesian_m, 2),
            "genres_vocab": genres_vocab,
            "languages_vocab": languages_vocab,
            "adult_filtered": True,
            "gpu_used": self.gpu_used,
            "gpu_device": self.gpu_device,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        with open(self.output_dir / "config.json", "w", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2)

        # Manifest with SHA-256 checksums for every artifact
        files_manifest = {}
        total_bytes = 0
        for item in sorted(self.output_dir.iterdir()):
            if item.is_file() and item.name != "manifest.json":
                size = item.stat().st_size
                total_bytes += size
                files_manifest[item.name] = {
                    "size_bytes": size,
                    "sha256": sha256_file(item),
                }

        manifest = {
            "schema_version": 3,
            "profile": profile_name,
            "n_movies": int(len(df)),
            "total_size_bytes": total_bytes,
            "files": files_manifest,
        }
        with open(self.output_dir / "manifest.json", "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2)

        print(f"Saved complete bundle: {total_bytes / 1024**2:.1f} MB across {len(files_manifest)} files.")

    def train(
        self,
        data_path: str | Path,
        min_votes: int = 0,
        max_movies: Optional[int] = None,
        include_adult: bool = False,
        profile_name: str = "custom",
    ) -> pd.DataFrame:
        t_start = time.perf_counter()
        print("=" * 80)
        print(f"CineMatch v3 Pickle-Free Training Pipeline (profile={profile_name})")
        print("=" * 80)

        raw_df = self.load_data(data_path)
        df, bayesian_c, bayesian_m = self.clean_and_prepare(
            raw_df, min_votes=min_votes, include_adult=include_adult, max_movies=max_movies
        )
        del raw_df

        soups, has_semantic, genres_vocab, languages_vocab, _ = self.build_soups_and_vocab(df)
        pq_codes, pq_codebooks, ivf_centroids, ivf_indices, ivf_offsets, _, tfidf, svd = (
            self.vectorize_and_compress(soups, has_semantic)
        )
        self.save_artifacts(
            df=df,
            pq_codes=pq_codes,
            pq_codebooks=pq_codebooks,
            ivf_centroids=ivf_centroids,
            ivf_indices=ivf_indices,
            ivf_offsets=ivf_offsets,
            tfidf=tfidf,
            svd=svd,
            genres_vocab=genres_vocab,
            languages_vocab=languages_vocab,
            bayesian_c=bayesian_c,
            bayesian_m=bayesian_m,
            dataset_name=Path(data_path).name,
            profile_name=profile_name,
        )

        print(f"Training completed in {time.perf_counter() - t_start:.1f}s")
        return df


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the CineMatch v3 recommender catalog.")
    parser.add_argument("--data", required=True, help="Path to TMDB CSV file or folder.")
    parser.add_argument("--output-dir", default="./training/models", help="Destination artifact folder.")
    parser.add_argument(
        "--profile",
        choices=["smoke", "medium", "full"],
        default="full",
        help="Preset catalog configuration.",
    )
    parser.add_argument("--min-votes", type=int, default=None, help="Override minimum vote_count.")
    parser.add_argument("--max-movies", type=int, default=None, help="Override max catalog rows.")
    parser.add_argument("--n-components", type=int, default=None, help="Override SVD embedding dims.")
    parser.add_argument("--pq-subspaces", type=int, default=None, help="Override PQ subspace count.")
    parser.add_argument("--ivf-clusters", type=int, default=None, help="Override IVF cluster count.")
    parser.add_argument("--save-int8", action="store_true", help="Also emit embeddings_int8.npy.")
    parser.add_argument("--no-int8", action="store_true", help="Skip embeddings_int8.npy.")
    parser.add_argument("--include-adult", action="store_true", help="Include adult=True entries.")
    parser.add_argument("--disable-gpu", action="store_true", help="Disable CUDA acceleration.")
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    preset = PROFILE_DEFAULTS[args.profile]

    min_votes = preset["min_votes"] if args.min_votes is None else args.min_votes
    max_movies = preset["max_movies"] if args.max_movies is None else args.max_movies
    n_components = preset["n_components"] if args.n_components is None else args.n_components
    pq_subspaces = preset["pq_subspaces"] if args.pq_subspaces is None else args.pq_subspaces
    ivf_clusters = preset["ivf_clusters"] if args.ivf_clusters is None else args.ivf_clusters
    save_int8 = preset["save_int8"]
    if args.save_int8:
        save_int8 = True
    if args.no_int8:
        save_int8 = False

    trainer = MovieRecommenderTrainer(
        output_dir=args.output_dir,
        n_components=n_components,
        pq_subspaces=pq_subspaces,
        ivf_clusters=ivf_clusters,
        sym_top_n=preset["sym_top_n"],
        use_gpu=not args.disable_gpu,
        save_int8=save_int8,
    )
    trainer.train(
        data_path=args.data,
        min_votes=min_votes,
        max_movies=max_movies,
        include_adult=args.include_adult,
        profile_name=args.profile,
    )


if __name__ == "__main__":
    main()

"""
Scalable, pickle-free CineMatch v3.1 training pipeline for the full TMDB dataset.

Upgrades over v3.0:
  - Neural semantic backbone (BAAI/bge-small-en-v1.5, 384-d) executed offline on GPU
    over clean natural-language film prompts (zero genre self-bigram hijack)
  - IMDb public TSV Directors & Top-4 Cast enrichment via imdb_id join (~99.6% coverage)
  - All top-3 production companies preserved (captures Syncopy, Studio Ghibli, A24, etc.)
  - Credibility-sampled IVF-1024 + PQ-64 codebooks (prevents 751k 0-vote stubs from
    distorting IVF clusters or PQ quantization)
  - Tier-1 exact INT8 Core (core_embeddings_int8.npy for top 60,000 credible films,
    ~23 MB mmap-backed for 0% IVF misses across major cinema)
  - Distilled pure-NumPy Mood Ridge Projector (mood_proj.npz) trained directly into the
    384-d Transformer semantic space for zero-PyTorch runtime inference

Builds:
  - catalog_arrays.npz     : Columnar NumPy filter, company_ids, director_id & scoring arrays
  - core_embeddings_int8.npy: Exact int8 mmap vectors for top-K credible canon
  - pq_codes.npy           : Product Quantized uint8 codes across all 1.22M titles
  - pq_codebooks.npy       : PQ subspace centroids (float32)
  - ivf_centroids.npy      : Coarse IVF cluster centroids (float32)
  - ivf_indices.npy        : Contiguous cluster-ordered movie row indices (int32)
  - ivf_offsets.npy        : Cluster offset boundaries (int32)
  - mood_tfidf_vocab.json  : Clean unstemmed JSON vocabulary + IDF weights for mood queries
  - mood_proj.npz          : Safe float16 distilled/SVD mood projection matrix
  - search.db              : Disk-backed SQLite B-Tree + FTS5 trigram/BM25 + int64 SymDelete
  - config.json            : Model metadata, vocabularies, Bayesian constants
  - manifest.json          : SHA-256 checksums for integrity verification
"""

from __future__ import annotations

import argparse
import hashlib
import json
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
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

try:
    from training.fetch_imdb_credits import load_credits_lookup
    from training.text_norm import (
        compact_alnum,
        generate_sym_deletes,
        hash_delete_key,
        normalize_text,
        strip_leading_article,
        tokenize_query,
    )
except ImportError:  # pragma: no cover - direct script execution
    from fetch_imdb_credits import load_credits_lookup  # type: ignore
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


DEFAULT_BGE_MODEL = "BAAI/bge-small-en-v1.5"

# Generic TMDB production/release meta-tags that create false bridges between unrelated films
META_KEYWORD_STOPLIST = {
    "aftercreditsstinger",
    "duringcreditsstinger",
    "woman director",
    "based on novel or book",
    "based on play or musical",
    "based on true story",
    "independent film",
    "3d",
    "imax",
    "remake",
    "sequel",
    "prequel",
    "reboot",
    "short film",
    "feature film",
    "tv special",
}

LANG_NAME_MAP = {
    "en": "english",
    "fr": "french",
    "es": "spanish",
    "de": "german",
    "ja": "japanese",
    "zh": "chinese",
    "cn": "cantonese",
    "ko": "korean",
    "hi": "hindi",
    "it": "italian",
    "pt": "portuguese",
    "ru": "russian",
    "ar": "arabic",
    "sv": "swedish",
    "da": "danish",
    "no": "norwegian",
    "fi": "finnish",
    "nl": "dutch",
    "pl": "polish",
    "tr": "turkish",
    "th": "thai",
    "id": "indonesian",
    "ta": "tamil",
    "te": "telugu",
    "ml": "malayalam",
    "bn": "bengali",
    "fa": "persian",
    "he": "hebrew",
    "uk": "ukrainian",
    "el": "greek",
    "cs": "czech",
    "hu": "hungarian",
    "ro": "romanian",
    "vi": "vietnamese",
}

PROFILE_DEFAULTS = {
    "smoke": {
        "min_votes": 500,
        "max_movies": 2000,
        "n_components": 128,
        "pq_subspaces": 32,
        "ivf_clusters": 32,
        "sym_top_n": 2000,
        "save_int8": True,
        "core_int8_n": 2000,
        "encoder": "svd",
        "bge_direct_max": 0,
    },
    "medium": {
        "min_votes": 50,
        "max_movies": None,
        "n_components": 384,
        "pq_subspaces": 64,
        "ivf_clusters": 256,
        "sym_top_n": 28000,
        "save_int8": True,
        "core_int8_n": 30000,
        "encoder": "bge",
        "bge_direct_max": 0,
    },
    "full": {
        "min_votes": 0,
        "max_movies": None,
        "n_components": 384,
        "pq_subspaces": 64,
        "ivf_clusters": 1024,
        "sym_top_n": 60000,
        "save_int8": False,
        "core_int8_n": 60000,
        "encoder": "bge",
        "bge_direct_max": 0,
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
    """Train pickle-free v3.1 neural + hybrid SQLite search artifacts."""

    def __init__(
        self,
        output_dir: str | Path = "./training/models",
        n_components: int = 384,
        pq_subspaces: int = 64,
        ivf_clusters: int = 1024,
        sym_top_n: int = 60000,
        use_gpu: bool = True,
        save_int8: bool = False,
        core_int8_n: int = 60000,
        encoder: str = "bge",
        encoder_model: str = DEFAULT_BGE_MODEL,
        bge_direct_max: int = 0,
        credits_db: Optional[str | Path] = None,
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
        self.core_int8_n = int(core_int8_n)
        self.encoder = encoder
        self.encoder_model = encoder_model
        self.bge_direct_max = int(bge_direct_max)
        self.credits_db = Path(credits_db) if credits_db else None
        self.gpu_used = False
        self.gpu_device: Optional[str] = None
        self.has_imdb_credits = False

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
    def _title_stem_hash(title: str) -> int:
        """Hash normalized title stem (without sequel numbers/subtitles) for anti-clumping."""
        base = str(title).split(":")[0].split("-")[0]
        norm = normalize_text(base)
        tokens = [t for t in norm.split() if not t.isdigit() and t not in ("the", "a", "an", "part")]
        stem = " ".join(tokens[:3]) or norm
        return hash_delete_key(stem)

    @staticmethod
    def _clean_keywords(raw_kw: List[str]) -> List[str]:
        """Strip boilerplate meta-tags while preserving real thematic keywords."""
        clean: List[str] = []
        seen = set()
        for kw in raw_kw:
            k_str = str(kw).strip()
            k_low = k_str.casefold()
            if not k_str or k_low in META_KEYWORD_STOPLIST or k_low in seen:
                continue
            seen.add(k_low)
            clean.append(k_str)
            if len(clean) >= 15:
                break
        return clean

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

        # Sort deterministically by credibility-weighted impact so core films occupy idx 0..core_n-1
        cred_mult = np.where(v >= 20.0, 1.0, np.where(v > 0.0, 0.35, 0.05)).astype(np.float32)
        sort_score = df["bayesian_score"].to_numpy(dtype=np.float32) * np.log1p(v + 1.0) * cred_mult
        df["_sort_score"] = sort_score
        df = df.sort_values(["_sort_score", "vote_count", "id"], ascending=[False, False, True]).drop(
            columns=["_sort_score"]
        )

        if max_movies is not None and len(df) > max_movies:
            df = df.head(max_movies).copy()

        df = df.reset_index(drop=True)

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

    def build_features_and_prompts(
        self, df: pd.DataFrame
    ) -> Tuple[List[str], List[str], np.ndarray, List[str], List[str], np.ndarray, np.ndarray]:
        """
        Build clean natural-language prompts (for BGE transformer encoding), unstemmed
        lexical documents (for distilled mood projection), IMDb credit links, and NumPy masks.
        """
        print("Engineering v3.1 clean semantic prompts, co-studios, and IMDb director/cast links...")
        credits_lookup: Dict[str, tuple[list[str], list[str]]] = {}
        if self.credits_db and self.credits_db.exists():
            credits_lookup = load_credits_lookup(self.credits_db)
            self.has_imdb_credits = len(credits_lookup) > 0
            print(f"Loaded {len(credits_lookup):,} IMDb credit entries from {self.credits_db}")

        n = len(df)
        neural_prompts: List[str] = [""] * n
        mood_docs: List[str] = [""] * n
        has_semantic = np.zeros(n, dtype=np.uint8)

        genres_parsed: List[List[str]] = []
        keywords_parsed: List[List[str]] = []
        companies_list_all: List[List[str]] = []
        companies_primary: List[str] = []
        directors_all: List[List[str]] = []
        cast_all: List[List[str]] = []
        spoken_langs_parsed: List[List[str]] = []

        genre_counter: Counter = Counter()
        lang_counter: Counter = Counter()

        raw_titles = df["title"].tolist()
        raw_genres = df["genres"].tolist()
        raw_keywords = df["keywords"].tolist()
        raw_companies = df["production_companies"].tolist()
        raw_countries = df["production_countries"].tolist()
        raw_spoken = df["spoken_languages"].tolist()
        raw_overview = df["overview"].tolist()
        raw_tagline = df["tagline"].tolist()
        raw_orig_lang = df["original_language"].tolist()
        raw_imdb = df["imdb_id"].fillna("").astype(str).tolist()
        years = df["year"].tolist()

        for i in range(n):
            g_list = self.parse_list_field(raw_genres[i])
            k_list = self._clean_keywords(self.parse_list_field(raw_keywords[i]))
            c_list = self.parse_list_field(raw_companies[i])[:4]
            ctry_list = self.parse_list_field(raw_countries[i])[:2]
            sp_list = self.parse_list_field(raw_spoken[i])[:4]

            tconst = raw_imdb[i].strip()
            dirs, cast = credits_lookup.get(tconst, ([], [])) if tconst else ([], [])

            genres_parsed.append(g_list)
            keywords_parsed.append(k_list)
            companies_list_all.append(c_list)
            companies_primary.append(c_list[0] if c_list else "")
            directors_all.append(dirs)
            cast_all.append(cast)
            spoken_langs_parsed.append(sp_list)

            for g in g_list:
                genre_counter[g] += 1
            lang_code = str(raw_orig_lang[i]).strip().lower() if pd.notna(raw_orig_lang[i]) else ""
            if lang_code:
                lang_counter[lang_code] += 1

            ov_str = str(raw_overview[i]).strip() if pd.notna(raw_overview[i]) else ""
            if ov_str.lower() == "nan":
                ov_str = ""
            tg_str = str(raw_tagline[i]).strip() if pd.notna(raw_tagline[i]) else ""
            if tg_str.lower() == "nan":
                tg_str = ""

            if not (ov_str or g_list or k_list or tg_str or dirs):
                continue

            # Rich natural-language film representation WITHOUT genre repetition hijack
            segs: List[str] = []
            title_s = str(raw_titles[i]).strip()
            yr = int(years[i])
            segs.append(f"{title_s} ({yr})." if yr > 0 else f"{title_s}.")
            if tg_str:
                segs.append(tg_str.rstrip(".") + ".")
            if ov_str:
                segs.append(ov_str[:480])
            if k_list:
                segs.append("Themes: " + ", ".join(k_list[:12]) + ".")
            if dirs:
                segs.append("Directed by " + ", ".join(dirs[:2]) + ".")
            if cast:
                segs.append("Starring " + ", ".join(cast[:4]) + ".")
            if g_list:
                segs.append("Genres: " + ", ".join(g_list[:4]) + ".")
            if c_list:
                segs.append("Studios: " + ", ".join(c_list[:3]) + ".")
            lang_full = LANG_NAME_MAP.get(lang_code, "")
            if lang_full and lang_full != "english":
                segs.append(f"Language: {lang_full}.")
            elif ctry_list:
                segs.append(f"Country: {ctry_list[0]}.")

            prompt = " ".join(segs).strip()
            if len(prompt) >= 12:
                neural_prompts[i] = prompt
                has_semantic[i] = 1

                # Unstemmed lexical bag for fast distilled Mood Ridge projection
                mood_parts: List[str] = [title_s]
                if dirs:
                    mood_parts.append(" ".join(dirs[:2]) * 1)
                if cast:
                    mood_parts.append(" ".join(cast[:3]))
                if c_list:
                    mood_parts.append(" ".join(c_list[:3]))
                if g_list:
                    extra_g = list(g_list)
                    if "Animation" in g_list and lang_code == "ja":
                        extra_g.append("anime")
                    mood_parts.append(" ".join(extra_g))
                if k_list:
                    mood_parts.append(" ".join(k_list))
                if tg_str:
                    mood_parts.append(tg_str)
                if ov_str:
                    mood_parts.append(ov_str[:420])
                if lang_full:
                    mood_parts.append(lang_full)
                if yr > 0:
                    mood_parts.append(f"{(yr // 10) * 10}s")
                mood_docs[i] = " ".join(tokenize_query(" ".join(mood_parts), max_tokens=160))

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
        lang_to_id = {l: idx + 1 for idx, l in enumerate(languages_vocab)}
        lang_ids = np.zeros(n, dtype=np.uint16)
        for i, raw_l in enumerate(raw_orig_lang):
            lc = str(raw_l).strip().lower() if pd.notna(raw_l) else ""
            lang_ids[i] = lang_to_id.get(lc, 0)

        # Primary company ID (compat) + Top-3 company IDs matrix (N, 3) for Syncopy/Ghibli/A24 matching
        company_ids_mat = np.full((n, 3), -1, dtype=np.int32)
        for i, c_list in enumerate(companies_list_all):
            for j, co in enumerate(c_list[:3]):
                company_ids_mat[i, j] = hash_delete_key(co.casefold()) & 0x7FFFFFFF
        company_ids = company_ids_mat[:, 0].copy()

        director_ids = np.array(
            [hash_delete_key(d_list[0].casefold()) & 0x7FFFFFFF if d_list else -1 for d_list in directors_all],
            dtype=np.int32,
        )

        df["_genres_list"] = genres_parsed
        df["_keywords_list"] = keywords_parsed
        df["_companies_list"] = companies_list_all
        df["_primary_company"] = companies_primary
        df["_directors_list"] = directors_all
        df["_cast_list"] = cast_all
        df["_spoken_list"] = spoken_langs_parsed
        df["has_semantic"] = has_semantic
        df["_genre_mask"] = genre_masks
        df["_lang_id"] = lang_ids
        df["_company_id"] = company_ids

        print(
            f"Semantic-enabled titles: {int(has_semantic.sum()):,} / {n:,} "
            f"({has_semantic.mean()*100:.1f}%) | Credited directors: {int((director_ids >= 0).sum()):,}"
        )
        return neural_prompts, mood_docs, has_semantic, genres_vocab, languages_vocab, company_ids_mat, director_ids

    def _encode_bge_batches(self, prompts: List[str], sem_emb: np.memmap, target_positions: np.ndarray) -> None:
        """Encode prompts through BAAI/bge-small-en-v1.5 on CUDA GPU with length-sorted batching."""
        from transformers import AutoModel, AutoTokenizer

        device = "cuda" if (self.use_gpu and torch is not None and torch.cuda.is_available()) else "cpu"
        print(f"Loading transformer encoder '{self.encoder_model}' on {device.upper()} ...")
        tokenizer = AutoTokenizer.from_pretrained(self.encoder_model)
        model = AutoModel.from_pretrained(self.encoder_model)
        if device == "cuda":
            self.gpu_used = True
            self.gpu_device = torch.cuda.get_device_name(0)
            model = model.to("cuda").half()
        model.eval()

        # Length-sort indices to minimize padding overhead on GPU (~2x faster!)
        lens = np.array([len(prompts[p]) for p in target_positions], dtype=np.int32)
        len_order = np.argsort(lens)
        sorted_pos = target_positions[len_order]

        total = len(sorted_pos)
        batch_size = 256 if device == "cuda" else 64
        t0 = time.perf_counter()
        last_report = t0

        with torch.no_grad():
            for start in range(0, total, batch_size):
                end = min(start + batch_size, total)
                batch_pos = sorted_pos[start:end]
                batch_texts = [prompts[int(p)] for p in batch_pos]
                enc = tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=160,
                    return_tensors="pt",
                )
                if device == "cuda":
                    enc = {k: v.to("cuda", non_blocking=True) for k, v in enc.items()}
                outputs = model(**enc)
                # BGE uses [CLS] token pooling + L2 normalization
                cls_vec = outputs.last_hidden_state[:, 0]
                cls_vec = torch_functional.normalize(cls_vec.float(), p=2, dim=1)
                sem_emb[batch_pos] = cls_vec.detach().cpu().numpy().astype(np.float32)

                now = time.perf_counter()
                if now - last_report >= 15.0 or end == total:
                    rate = end / max(now - t0, 1e-6)
                    eta = (total - end) / max(rate, 1.0)
                    print(
                        f"  BGE encoded {end:,}/{total:,} ({end*100/total:.1f}%) | "
                        f"{rate:.0f} docs/s | ETA {eta:.0f}s"
                    )
                    last_report = now

    def _fit_mood_projector(
        self,
        mood_docs: List[str],
        sem_indices: np.ndarray,
        sem_emb: np.memmap,
        vote_counts: np.ndarray,
    ) -> Tuple[TfidfVectorizer, np.ndarray]:
        """
        Distill a lightweight clean-token Ridge projection (mood_tfidf -> 384-d BGE space)
        so free-text mood queries on CPU run in <2 ms using pure NumPy without PyTorch.
        """
        # Train mood projector strictly on credible well-described films (avoid 0-vote noise)
        sem_votes = vote_counts[sem_indices]
        credible_pos = np.flatnonzero(sem_votes >= 10)
        if len(credible_pos) < 500:
            credible_pos = np.arange(min(len(sem_indices), 80000))
        elif len(credible_pos) > 80000:
            credible_pos = credible_pos[:80000]

        fit_docs = [mood_docs[int(sem_indices[p])] for p in credible_pos]
        fit_targets = np.asarray(sem_emb[credible_pos], dtype=np.float32)

        max_feat = 10000 if len(fit_docs) < 10000 else 36000
        print(f"Distilling mood projector (max_features={max_feat:,}) from {len(fit_docs):,} movies...")
        tfidf = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.65,
            stop_words="english",
            max_features=max_feat,
            sublinear_tf=True,
            dtype=np.float32,
        )
        X_csr = tfidf.fit_transform(fit_docs)
        alpha = 1.2

        if self.use_gpu and torch is not None and torch.cuda.is_available():
            try:
                t_cg = time.perf_counter()
                X_t = X_csr.tocsc().T.tocsr()
                X_gpu = torch.sparse_csr_tensor(
                    torch.from_numpy(X_csr.indptr.astype(np.int64)),
                    torch.from_numpy(X_csr.indices.astype(np.int64)),
                    torch.from_numpy(X_csr.data.astype(np.float32)),
                    size=X_csr.shape,
                    device="cuda",
                )
                XT_gpu = torch.sparse_csr_tensor(
                    torch.from_numpy(X_t.indptr.astype(np.int64)),
                    torch.from_numpy(X_t.indices.astype(np.int64)),
                    torch.from_numpy(X_t.data.astype(np.float32)),
                    size=X_t.shape,
                    device="cuda",
                )
                Y_gpu = torch.from_numpy(fit_targets).to("cuda")
                B = torch.sparse.mm(XT_gpu, Y_gpu)
                W = torch.zeros_like(B)
                R = B.clone()
                P = R.clone()
                rz = (R * R).sum(dim=0)
                for _ in range(32):
                    XP = torch.sparse.mm(X_gpu, P)
                    Ap = torch.sparse.mm(XT_gpu, XP) + alpha * P
                    denom = (P * Ap).sum(dim=0) + 1e-12
                    step = rz / denom
                    W += P * step
                    R -= Ap * step
                    rz_new = (R * R).sum(dim=0)
                    if float(rz_new.max()) < 1e-7:
                        break
                    P = R + P * (rz_new / (rz + 1e-12))
                    rz = rz_new
                proj = W.T.cpu().numpy().astype(np.float16)
                del X_gpu, XT_gpu, Y_gpu, B, W, R, P, XP, Ap
                torch.cuda.empty_cache()
                print(f"Distilled mood projector on CUDA via CG in {time.perf_counter() - t_cg:.2f}s")
                return tfidf, proj
            except Exception as exc:
                print(f"CUDA CG fallback to CPU Ridge ({exc})")

        ridge = Ridge(alpha=alpha, solver="lsqr", tol=1e-3, max_iter=200)
        ridge.fit(X_csr, fit_targets)
        # ridge.coef_ has shape (n_components, n_vocab) — exact linear projection matrix!
        proj = ridge.coef_.astype(np.float16)
        return tfidf, proj

    def vectorize_and_compress(
        self,
        df: pd.DataFrame,
        neural_prompts: List[str],
        mood_docs: List[str],
        has_semantic: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, TfidfVectorizer, np.ndarray]:
        """Encode semantic titles (BGE or SVD fallback), fit credible IVF/PQ, and distill mood projector."""
        n = len(df)
        sem_indices = np.flatnonzero(has_semantic == 1)
        n_sem = len(sem_indices)
        if n_sem < 10:
            raise RuntimeError(f"Too few semantic titles ({n_sem}) to build recommender vectors.")

        vote_counts = df["vote_count"].to_numpy(dtype=np.int32)
        sem_votes = vote_counts[sem_indices]

        with tempfile.TemporaryDirectory(dir=self.output_dir) as tmpdir:
            emb_mmap_path = Path(tmpdir) / "sem_emb_f32.dat"

            if self.encoder == "bge":
                actual_components = 384
                sem_emb = np.memmap(emb_mmap_path, dtype=np.float32, mode="w+", shape=(n_sem, actual_components))
                try:
                    sem_prompts = [neural_prompts[int(idx)] for idx in sem_indices]
                    if self.bge_direct_max > 0 and n_sem > self.bge_direct_max:
                        direct_n = min(self.bge_direct_max, n_sem)
                        self._encode_bge_batches(sem_prompts, sem_emb, np.arange(direct_n))
                        tfidf, proj_f16 = self._fit_mood_projector(
                            mood_docs, sem_indices[:direct_n], sem_emb, vote_counts
                        )
                        proj_f32 = proj_f16.astype(np.float32).T
                        print(f"Projecting remaining {n_sem - direct_n:,} tail films via distilled vocab...")
                        tail_docs = [mood_docs[int(idx)] for idx in sem_indices[direct_n:]]
                        for s_off in range(0, len(tail_docs), 50000):
                            e_off = min(s_off + 50000, len(tail_docs))
                            X_tail = tfidf.transform(tail_docs[s_off:e_off])
                            dense = (X_tail @ proj_f32).astype(np.float32)
                            norms = np.clip(np.linalg.norm(dense, axis=1, keepdims=True), 1e-12, None)
                            sem_emb[direct_n + s_off : direct_n + e_off] = dense / norms
                    else:
                        self._encode_bge_batches(sem_prompts, sem_emb, np.arange(n_sem))
                        sem_emb.flush()
                        tfidf, proj_f16 = self._fit_mood_projector(mood_docs, sem_indices, sem_emb, vote_counts)
                except Exception:
                    if getattr(sem_emb, "_mmap", None) is not None:
                        sem_emb._mmap.close()
                    del sem_emb
                    raise
            else:
                # Lightweight SVD path (used strictly for fast CI models_smoke generation)
                sem_texts = [mood_docs[int(idx)] or neural_prompts[int(idx)] for idx in sem_indices]
                max_features = 10000 if n_sem < 10000 else 28000
                tfidf = TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.70,
                    stop_words="english",
                    max_features=max_features,
                    sublinear_tf=True,
                    dtype=np.float32,
                )
                tfidf_matrix = tfidf.fit_transform(sem_texts)
                actual_components = min(self.n_components, tfidf_matrix.shape[0] - 1, tfidf_matrix.shape[1] - 1)
                actual_components = max(
                    self.pq_subspaces, (actual_components // self.pq_subspaces) * self.pq_subspaces
                )
                print(f"Fitting TruncatedSVD with {actual_components} components...")
                svd = TruncatedSVD(n_components=actual_components, random_state=42, algorithm="randomized", n_iter=7)
                svd.fit(tfidf_matrix)
                proj_f16 = svd.components_.astype(np.float16)

                sem_emb = np.memmap(emb_mmap_path, dtype=np.float32, mode="w+", shape=(n_sem, actual_components))
                for start in range(0, n_sem, 50000):
                    end = min(start + 50000, n_sem)
                    dense = svd.transform(tfidf_matrix[start:end]).astype(np.float32)
                    norms = np.clip(np.linalg.norm(dense, axis=1, keepdims=True), 1e-12, None)
                    sem_emb[start:end] = dense / norms

            try:
                sem_emb.flush()

                # Fit IVF-1024 and PQ-64 on CREDIBLE films (avoid 0-vote noise corrupting quantizers)
                credible_sample_mask = sem_votes >= 15
                credible_pos = np.flatnonzero(credible_sample_mask)
                if len(credible_pos) < 5000:
                    credible_pos = np.arange(min(n_sem, 80000))

                sample_n = min(100000, len(credible_pos))
                rng = np.random.default_rng(42)
                sample_pos = (
                    np.sort(rng.choice(credible_pos, size=sample_n, replace=False))
                    if len(credible_pos) > sample_n
                    else credible_pos
                )
                sample_vecs = np.asarray(sem_emb[sample_pos], dtype=np.float32)

                n_clusters = min(self.ivf_clusters, max(8, n_sem // 16))
                print(f"Fitting credibility-sampled IVF coarse quantizer ({n_clusters} clusters on {sample_n:,} films)...")
                ivf_km = MiniBatchKMeans(
                    n_clusters=n_clusters, batch_size=4096, n_init=2, max_iter=35, random_state=42
                )
                ivf_km.fit(sample_vecs)
                ivf_centroids = ivf_km.cluster_centers_.astype(np.float32)
                ivf_centroids /= np.clip(np.linalg.norm(ivf_centroids, axis=1, keepdims=True), 1e-12, None)

                cluster_assignments = np.empty(n_sem, dtype=np.int32)
                centroids_t = ivf_centroids.T
                batch_size = 50000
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

                m_sub = self.pq_subspaces
                subdim = actual_components // m_sub
                print(f"Fitting credibility-sampled Product Quantizer (M={m_sub}, subdim={subdim}, k=256)...")
                pq_sample_n = min(50000, len(sample_vecs))
                pq_sample = sample_vecs[:pq_sample_n]
                pq_codebooks = np.empty((m_sub, 256, subdim), dtype=np.float32)
                for m in range(m_sub):
                    s_col, e_col = m * subdim, (m + 1) * subdim
                    km = MiniBatchKMeans(n_clusters=256, batch_size=2048, n_init=2, max_iter=30, random_state=42 + m)
                    km.fit(pq_sample[:, s_col:e_col])
                    pq_codebooks[m] = km.cluster_centers_.astype(np.float32)

                pq_codes = np.zeros((n, m_sub), dtype=np.uint8)
                for start in range(0, n_sem, batch_size):
                    end = min(start + batch_size, n_sem)
                    batch_vecs = np.asarray(sem_emb[start:end], dtype=np.float32)
                    global_idx = sem_indices[start:end]
                    for m in range(m_sub):
                        s_col, e_col = m * subdim, (m + 1) * subdim
                        sub = batch_vecs[:, s_col:e_col]
                        cb = pq_codebooks[m]
                        cb_norm2 = np.sum(cb * cb, axis=1)
                        dists = cb_norm2[None, :] - 2.0 * (sub @ cb.T)
                        pq_codes[global_idx, m] = np.argmin(dists, axis=1).astype(np.uint8)

                # Save Tier-1 Exact Credible Core (top core_int8_n films indexed 0..core_n-1 -> 23 MB mmap)
                if self.core_int8_n > 0:
                    core_n = min(self.core_int8_n, n)
                    core_path = self.output_dir / "core_embeddings_int8.npy"
                    core_arr = np.lib.format.open_memmap(
                        core_path, mode="w+", dtype=np.int8, shape=(core_n, actual_components)
                    )
                    try:
                        core_arr[:] = 0
                        # Map sem_indices that fall in 0..core_n-1
                        in_core_pos = np.flatnonzero(sem_indices < core_n)
                        for s_p in range(0, len(in_core_pos), batch_size):
                            e_p = min(s_p + batch_size, len(in_core_pos))
                            pos_slice = in_core_pos[s_p:e_p]
                            vecs = np.asarray(sem_emb[pos_slice], dtype=np.float32)
                            q_vecs = np.clip(np.round(vecs * 127.0), -127, 127).astype(np.int8)
                            core_arr[sem_indices[pos_slice]] = q_vecs
                        core_arr.flush()
                    finally:
                        if getattr(core_arr, "_mmap", None) is not None:
                            core_arr._mmap.close()
                        del core_arr
                    print(
                        f"Saved Tier-1 core_embeddings_int8.npy ({core_n:,} x {actual_components}, "
                        f"{core_path.stat().st_size / 1024**2:.1f} MB)"
                    )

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
                    print(f"Saved full embeddings_int8.npy ({int8_path.stat().st_size / 1024**2:.1f} MB)")
            finally:
                if getattr(sem_emb, "_mmap", None) is not None:
                    sem_emb._mmap.close()
                del sem_emb

        return pq_codes, pq_codebooks, ivf_centroids, ivf_indices, ivf_offsets, sem_indices, tfidf, proj_f16

    def save_search_db(self, df: pd.DataFrame) -> None:
        """Build disk-backed SQLite DB with B-Tree prefix, FTS5 trigram, multi-field BM25, and SymDelete."""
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
                    companies_json TEXT NOT NULL,
                    directors_json TEXT NOT NULL,
                    cast_json TEXT NOT NULL,
                    genres_json TEXT NOT NULL,
                    keywords_json TEXT NOT NULL,
                    spoken_languages_json TEXT NOT NULL,
                    budget INTEGER NOT NULL,
                    revenue INTEGER NOT NULL,
                    tagline TEXT NOT NULL,
                    overview TEXT NOT NULL,
                    keywords_text TEXT NOT NULL,
                    credits_text TEXT NOT NULL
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
            companies_list = df["_companies_list"].tolist()
            directors_list = df["_directors_list"].tolist()
            cast_list = df["_cast_list"].tolist()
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
                d_items = directors_list[idx]
                c_items = cast_list[idx]
                co_items = companies_list[idx]
                credits_text = " ".join(d_items + c_items + co_items)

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
                        json.dumps(co_items, ensure_ascii=False),
                        json.dumps(d_items, ensure_ascii=False),
                        json.dumps(c_items, ensure_ascii=False),
                        json.dumps(genres_list[idx], ensure_ascii=False),
                        json.dumps(kw_items, ensure_ascii=False),
                        json.dumps(spoken_list[idx], ensure_ascii=False),
                        int(budgets[idx]),
                        int(revenues[idx]),
                        taglines[idx],
                        overviews[idx],
                        kw_text,
                        credits_text,
                    )
                )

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
                        "INSERT INTO movies VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        batch_rows,
                    )
                    batch_rows.clear()

            if batch_rows:
                con.executemany(
                    "INSERT INTO movies VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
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
                    title, genres_json, keywords_text, credits_text, tagline,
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
        proj_f16: np.ndarray,
        company_ids_mat: np.ndarray,
        director_ids: np.ndarray,
        genres_vocab: List[str],
        languages_vocab: List[str],
        bayesian_c: float,
        bayesian_m: float,
        dataset_name: str,
        profile_name: str,
    ) -> None:
        print(f"Saving pickle-free v3.1 artifacts to {self.output_dir} ...")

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
            company_ids=company_ids_mat.astype(np.int32, copy=False),
            director_id=director_ids.astype(np.int32, copy=False),
            has_semantic=df["has_semantic"].to_numpy(dtype=np.uint8),
            stem_hash=stem_hashes,
        )

        vocab_payload = {
            "ngram_range": list(tfidf.ngram_range),
            "sublinear_tf": bool(tfidf.sublinear_tf),
            "stop_words": sorted(list(tfidf.get_stop_words() or [])),
            "vocab": {term: int(idx) for term, idx in tfidf.vocabulary_.items()},
            "idf": [round(float(val), 6) for val in tfidf.idf_.tolist()],
        }
        with open(self.output_dir / "mood_tfidf_vocab.json", "w", encoding="utf-8", newline="\n") as handle:
            json.dump(vocab_payload, handle, separators=(",", ":"))

        np.savez_compressed(
            self.output_dir / "mood_proj.npz",
            components=proj_f16.astype(np.float16),
        )
        # Keep mood_svd.npz removed when upgrading a folder to avoid stale artifacts
        old_svd = self.output_dir / "mood_svd.npz"
        if old_svd.exists():
            old_svd.unlink()

        self.save_search_db(df)

        core_path = self.output_dir / "core_embeddings_int8.npy"
        core_n = int(min(self.core_int8_n, len(df))) if core_path.exists() else 0

        config = {
            "schema_version": 4,
            "profile": profile_name,
            "dataset": dataset_name,
            "encoder": self.encoder,
            "encoder_model": self.encoder_model if self.encoder == "bge" else "TruncatedSVD",
            "n_movies": int(len(df)),
            "n_semantic_movies": int(df["has_semantic"].sum()),
            "embedding_dim": int(proj_f16.shape[0]),
            "pq_subspaces": int(pq_codes.shape[1]),
            "pq_centroids": 256,
            "ivf_clusters": int(len(ivf_centroids)),
            "has_int8_embeddings": bool(self.save_int8 and (self.output_dir / "embeddings_int8.npy").exists()),
            "core_int8_n": core_n,
            "has_imdb_credits": self.has_imdb_credits,
            "bayesian_c": round(bayesian_c, 4),
            "bayesian_m": round(bayesian_m, 2),
            "genres_vocab": genres_vocab,
            "languages_vocab": languages_vocab,
            "adult_filtered": True,
            "gpu_used": self.gpu_used,
            "gpu_device": self.gpu_device,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        with open(self.output_dir / "config.json", "w", encoding="utf-8", newline="\n") as handle:
            json.dump(config, handle, indent=2)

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
            "schema_version": 4,
            "profile": profile_name,
            "n_movies": int(len(df)),
            "total_size_bytes": total_bytes,
            "files": files_manifest,
        }
        with open(self.output_dir / "manifest.json", "w", encoding="utf-8", newline="\n") as handle:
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
        print(f"CineMatch v3.1 Training Pipeline (profile={profile_name}, encoder={self.encoder})")
        print("=" * 80)

        raw_df = self.load_data(data_path)
        df, bayesian_c, bayesian_m = self.clean_and_prepare(
            raw_df, min_votes=min_votes, include_adult=include_adult, max_movies=max_movies
        )
        del raw_df

        neural_prompts, mood_docs, has_semantic, genres_vocab, languages_vocab, company_ids_mat, director_ids = (
            self.build_features_and_prompts(df)
        )
        pq_codes, pq_codebooks, ivf_centroids, ivf_indices, ivf_offsets, _, tfidf, proj_f16 = (
            self.vectorize_and_compress(df, neural_prompts, mood_docs, has_semantic)
        )
        del neural_prompts, mood_docs
        self.save_artifacts(
            df=df,
            pq_codes=pq_codes,
            pq_codebooks=pq_codebooks,
            ivf_centroids=ivf_centroids,
            ivf_indices=ivf_indices,
            ivf_offsets=ivf_offsets,
            tfidf=tfidf,
            proj_f16=proj_f16,
            company_ids_mat=company_ids_mat,
            director_ids=director_ids,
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
    parser = argparse.ArgumentParser(description="Train the CineMatch v3.1 recommender catalog.")
    parser.add_argument("--data", required=True, help="Path to TMDB CSV file or folder.")
    parser.add_argument("--output-dir", default="./training/models", help="Destination artifact folder.")
    parser.add_argument(
        "--profile",
        choices=["smoke", "medium", "full"],
        default="full",
        help="Preset catalog configuration.",
    )
    parser.add_argument("--encoder", choices=["bge", "svd"], default=None, help="Embedding backbone.")
    parser.add_argument("--encoder-model", default=DEFAULT_BGE_MODEL, help="HuggingFace model ID for bge encoder.")
    parser.add_argument("--credits-db", default="./data/imdb/imdb_credits.sqlite", help="Optional IMDb credits SQLite path.")
    parser.add_argument("--core-int8-n", type=int, default=None, help="Exact mmap INT8 core row count.")
    parser.add_argument("--bge-direct-max", type=int, default=None, help="Cap direct BGE rows (0 = all semantic).")
    parser.add_argument("--min-votes", type=int, default=None, help="Override minimum vote_count.")
    parser.add_argument("--max-movies", type=int, default=None, help="Override max catalog rows.")
    parser.add_argument("--n-components", type=int, default=None, help="Override embedding dims.")
    parser.add_argument("--pq-subspaces", type=int, default=None, help="Override PQ subspace count.")
    parser.add_argument("--ivf-clusters", type=int, default=None, help="Override IVF cluster count.")
    parser.add_argument("--save-int8", action="store_true", help="Also emit full embeddings_int8.npy.")
    parser.add_argument("--no-int8", action="store_true", help="Skip full embeddings_int8.npy.")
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
    core_int8_n = preset["core_int8_n"] if args.core_int8_n is None else args.core_int8_n
    encoder = preset["encoder"] if args.encoder is None else args.encoder
    bge_direct_max = preset["bge_direct_max"] if args.bge_direct_max is None else args.bge_direct_max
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
        core_int8_n=core_int8_n,
        encoder=encoder,
        encoder_model=args.encoder_model,
        bge_direct_max=bge_direct_max,
        credits_db=args.credits_db,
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

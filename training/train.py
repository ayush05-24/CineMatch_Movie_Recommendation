"""
Scalable CineMatch training pipeline for the TMDB dataset.
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import warnings
from ast import literal_eval
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from nltk.stem.snowball import SnowballStemmer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

warnings.filterwarnings("ignore")

try:
    import torch
    import torch.nn.functional as torch_functional
except Exception:  # pragma: no cover - optional dependency
    torch = None
    torch_functional = None


class MovieRecommenderTrainer:
    """Train TF-IDF + SVD movie embeddings and save artifacts for inference."""

    def __init__(
        self,
        output_dir: str | Path = "./training/models",
        use_dimensionality_reduction: bool = True,
        n_components: int = 256,
        use_gpu: bool = True,
        embedding_dtype: str = "float16",
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.use_svd = use_dimensionality_reduction
        self.n_components = n_components
        self.use_gpu = use_gpu
        self.embedding_dtype = embedding_dtype
        self.stemmer = SnowballStemmer("english")
        self.gpu_used = False
        self.gpu_device = None

    @staticmethod
    def _tokenize_text(value: object, max_words: int) -> list[str]:
        if pd.isna(value):
            return []

        text = str(value).lower()
        tokens = re.findall(r"[a-z0-9']+", text)
        return tokens[:max_words]

    @staticmethod
    def _language_token(value: object) -> list[str]:
        if pd.isna(value):
            return []

        token = str(value).strip().lower()
        if not token:
            return []

        return [f"lang_{token}"]

    @staticmethod
    def _decade_token(value: object) -> list[str]:
        if pd.isna(value):
            return []

        text = str(value).strip()
        year = text[:4]
        if not year.isdigit():
            return []

        decade = int(year) // 10 * 10
        return [f"decade_{decade}"]

    def load_data(self, data_path: str | Path) -> pd.DataFrame:
        print("Loading dataset...")

        path = Path(data_path)
        if path.is_file():
            csv_path = path
        else:
            csv_path = path / "data" / "TMDB_movie_dataset_v11.csv"
            if not csv_path.exists():
                csv_path = path / "TMDB_movie_dataset_v11.csv"

        if not csv_path.exists():
            raise FileNotFoundError(f"Dataset not found: {csv_path}")

        df = pd.read_csv(csv_path, low_memory=False)
        print(f"Loaded {len(df):,} rows from {csv_path}")
        return df

    @staticmethod
    def parse_json_column(value, key: str = "name"):
        if pd.isna(value) or value == "" or value == "[]":
            return []

        try:
            parsed = literal_eval(value) if isinstance(value, str) else value
            if isinstance(parsed, list):
                return [item[key] for item in parsed if isinstance(item, dict) and key in item]
            return []
        except Exception:
            if isinstance(value, str):
                return [item.strip() for item in value.split(",") if item.strip()]
            return []

    def clean_and_engineer_features(
        self, df: pd.DataFrame, quality_threshold: str = "low"
    ) -> pd.DataFrame:
        print("Cleaning data and engineering features...")

        thresholds = {"low": 5, "medium": 50, "high": 500}
        min_votes = thresholds.get(quality_threshold, 5)

        df = df[df["status"].fillna("") == "Released"].copy()
        df = df[df["vote_count"].fillna(0) >= min_votes].copy()
        print(f"Released titles with {min_votes}+ votes: {len(df):,}")

        df["genres"] = df["genres"].apply(lambda value: self.parse_json_column(value, "name"))
        df["genres_display"] = df["genres"].apply(lambda values: list(values))
        df["keywords"] = df["keywords"].apply(lambda value: self.parse_json_column(value, "name"))
        df["companies"] = df["production_companies"].apply(
            lambda value: self.parse_json_column(value, "name")
        )
        df["countries"] = df["production_countries"].apply(
            lambda value: self.parse_json_column(value, "name")
        )

        df["primary_company"] = df["companies"].apply(lambda value: value[0] if value else None)
        df["overview_tokens"] = df["overview"].apply(lambda value: self._tokenize_text(value, 70))
        df["tagline_tokens"] = df["tagline"].apply(lambda value: self._tokenize_text(value, 18))
        df["language_token"] = df["original_language"].apply(self._language_token)
        df["decade_token"] = df["release_date"].apply(self._decade_token)

        df["keywords"] = df["keywords"].apply(
            lambda values: [
                self.stemmer.stem(keyword.lower().replace(" ", ""))
                for keyword in values[:15]
            ]
        )
        df["keywords_weighted"] = df["keywords"].apply(lambda values: values * 3)
        df["genres"] = df["genres"].apply(
            lambda values: [genre.lower().replace(" ", "") for genre in values]
        )
        df["genres_weighted"] = df["genres"].apply(lambda values: values * 3)
        df["tagline_weighted"] = df["tagline_tokens"].apply(lambda values: values * 2)
        df["companies_clean"] = df["companies"].apply(
            lambda values: [company.lower().replace(" ", "") for company in values[:1]]
        )
        df["countries_clean"] = df["countries"].apply(
            lambda values: [country.lower().replace(" ", "") for country in values[:1]]
        )

        df["soup"] = (
            df["keywords_weighted"]
            + df["genres_weighted"]
            + df["overview_tokens"]
            + df["tagline_weighted"]
            + df["companies_clean"]
            + df["countries_clean"]
            + df["language_token"]
            + df["decade_token"]
        )
        df["soup"] = df["soup"].apply(lambda value: " ".join(value) if value else "")

        df = df[df["soup"].str.len() > 20].copy()
        df = df.dropna(subset=["title"]).drop_duplicates(subset=["title"], keep="first")
        df["quality_score"] = pd.to_numeric(df["vote_average"], errors="coerce").fillna(0) * np.log1p(
            pd.to_numeric(df["vote_count"], errors="coerce").fillna(0)
        )
        df = df.sort_values("quality_score", ascending=False).reset_index(drop=True)

        print(f"Prepared {len(df):,} titles for vectorization")
        return df

    def build_tfidf_matrix(self, df: pd.DataFrame) -> Tuple[object, TfidfVectorizer]:
        print("Building TF-IDF matrix...")

        n_movies = len(df)
        if n_movies < 10000:
            max_features = 10000
        elif n_movies < 50000:
            max_features = 18000
        else:
            max_features = 30000

        tfidf = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.75,
            stop_words="english",
            max_features=max_features,
            sublinear_tf=True,
        )

        tfidf_matrix = tfidf.fit_transform(df["soup"])
        print(f"TF-IDF matrix shape: {tfidf_matrix.shape}")
        return tfidf_matrix, tfidf

    def build_embeddings(self, tfidf_matrix) -> Tuple[np.ndarray, Optional[TruncatedSVD]]:
        print("Building normalized movie embeddings...")

        svd_model = None
        if self.use_svd and min(tfidf_matrix.shape) > 2:
            n_components = min(self.n_components, tfidf_matrix.shape[0] - 1, tfidf_matrix.shape[1] - 1)
            print(f"Applying TruncatedSVD with {n_components} components...")
            svd_model = TruncatedSVD(n_components=n_components, random_state=42, algorithm="randomized", n_iter=8)
            embeddings = svd_model.fit_transform(tfidf_matrix).astype(np.float32)
            explained = float(svd_model.explained_variance_ratio_.sum())
            print(f"Explained variance ratio: {explained:.3f}")
        else:
            print("Skipping dimensionality reduction and converting sparse matrix to dense array")
            embeddings = tfidf_matrix.astype(np.float32).toarray()

        if self.use_gpu and torch is not None and torch.cuda.is_available():
            try:
                self.gpu_device = torch.cuda.get_device_name(0)
                print(f"Normalizing embeddings on GPU: {self.gpu_device}")
                tensor = torch.from_numpy(embeddings).to("cuda", non_blocking=True)
                tensor = torch_functional.normalize(tensor, p=2, dim=1)
                if self.embedding_dtype == "float16":
                    tensor = tensor.half()
                embeddings = tensor.detach().cpu().numpy()
                self.gpu_used = True
            except Exception as exc:  # pragma: no cover - hardware dependent
                print(f"GPU normalization unavailable, falling back to CPU: {exc}")
                embeddings = self._normalize_embeddings_cpu(embeddings)
        else:
            embeddings = self._normalize_embeddings_cpu(embeddings)

        print(f"Final embedding matrix shape: {embeddings.shape}, dtype={embeddings.dtype}")
        return embeddings, svd_model

    def _normalize_embeddings_cpu(self, embeddings: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.clip(norms, 1e-12, None)
        normalized = embeddings / norms
        if self.embedding_dtype == "float16":
            normalized = normalized.astype(np.float16)
        else:
            normalized = normalized.astype(np.float32)
        return normalized

    def save_model(
        self,
        df: pd.DataFrame,
        embeddings: np.ndarray,
        tfidf_vectorizer: TfidfVectorizer,
        svd_model: Optional[TruncatedSVD],
        dataset_path: str | Path,
        quality_threshold: str,
        max_movies: Optional[int],
    ) -> None:
        print(f"Saving model artifacts to {self.output_dir}...")

        metadata_columns = [
            "id",
            "title",
            "release_date",
            "primary_company",
            "genres",
            "genres_display",
            "vote_average",
            "vote_count",
            "popularity",
            "quality_score",
            "overview",
            "imdb_id",
            "poster_path",
        ]
        metadata_df = df[metadata_columns].copy()
        metadata_df.to_parquet(self.output_dir / "movie_metadata.parquet", compression="gzip", index=False)

        np.save(self.output_dir / "movie_embeddings.npy", embeddings)

        title_to_idx = pd.Series(df.index, index=df["title"]).to_dict()
        with open(self.output_dir / "title_to_idx.json", "w", encoding="utf-8") as handle:
            json.dump(title_to_idx, handle)

        with open(self.output_dir / "tfidf_vectorizer.pkl", "wb") as handle:
            pickle.dump(tfidf_vectorizer, handle)

        if svd_model is not None:
            with open(self.output_dir / "svd_model.pkl", "wb") as handle:
                pickle.dump(svd_model, handle)

        config = {
            "dataset": Path(dataset_path).name,
            "n_movies": int(len(df)),
            "quality_threshold": quality_threshold,
            "max_movies": max_movies,
            "use_svd": self.use_svd,
            "n_components": int(svd_model.n_components) if svd_model is not None else None,
            "similarity_backend": "embeddings",
            "embedding_shape": list(embeddings.shape),
            "embedding_dtype": str(embeddings.dtype),
            "ranking_strategy": "quality-aware blended reranking",
            "gpu_used": self.gpu_used,
            "gpu_device": self.gpu_device,
        }
        with open(self.output_dir / "config.json", "w", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2)

        total_size_mb = sum(
            file_path.stat().st_size for file_path in self.output_dir.iterdir() if file_path.is_file()
        ) / 1024**2
        print(f"Saved model size: {total_size_mb:.1f} MB")

    def train(
        self,
        data_path: str | Path,
        quality_threshold: str = "low",
        max_movies: Optional[int] = None,
    ) -> Tuple[pd.DataFrame, np.ndarray]:
        print("=" * 80)
        print("CineMatch Model Training")
        print("=" * 80)

        df = self.load_data(data_path)
        df = self.clean_and_engineer_features(df, quality_threshold=quality_threshold)

        if max_movies is not None and len(df) > max_movies:
            df = df.head(max_movies).copy()
            print(f"Trimmed dataset to top {max_movies:,} titles")

        tfidf_matrix, tfidf_vectorizer = self.build_tfidf_matrix(df)
        embeddings, svd_model = self.build_embeddings(tfidf_matrix)
        self.save_model(
            df=df,
            embeddings=embeddings,
            tfidf_vectorizer=tfidf_vectorizer,
            svd_model=svd_model,
            dataset_path=data_path,
            quality_threshold=quality_threshold,
            max_movies=max_movies,
        )

        print("=" * 80)
        print("Training completed successfully")
        print("=" * 80)
        return df, embeddings


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the CineMatch model.")
    parser.add_argument("--data", required=True, help="Path to the CSV file or folder containing it.")
    parser.add_argument(
        "--output-dir",
        default="./training/models",
        help="Directory where trained artifacts will be written.",
    )
    parser.add_argument(
        "--quality-threshold",
        default="low",
        choices=["low", "medium", "high"],
        help="Minimum vote-count quality tier to include.",
    )
    parser.add_argument(
        "--max-movies",
        type=int,
        default=None,
        help="Optional cap after quality sorting. Omit to keep all qualifying titles.",
    )
    parser.add_argument(
        "--n-components",
        type=int,
        default=384,
        help="Number of SVD components to keep.",
    )
    parser.add_argument(
        "--disable-gpu",
        action="store_true",
        help="Disable optional GPU normalization even if CUDA is available.",
    )
    return parser


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()

    trainer = MovieRecommenderTrainer(
        output_dir=args.output_dir,
        use_dimensionality_reduction=True,
        n_components=args.n_components,
        use_gpu=not args.disable_gpu,
        embedding_dtype="float16",
    )

    df, embeddings = trainer.train(
        data_path=args.data,
        quality_threshold=args.quality_threshold,
        max_movies=args.max_movies,
    )

    print(f"Movies in model: {len(df):,}")
    print(f"Embedding matrix: {embeddings.shape}")
    print(f"GPU used: {trainer.gpu_used}")


if __name__ == "__main__":
    main()

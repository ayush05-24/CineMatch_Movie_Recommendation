"""
Thread-safe model registry managing background loading, resolution, and health status.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Dict, Optional

from django.conf import settings

from recommender.ranking.reranker import MultiStageReranker
from recommender.ranking.scorer import HybridScorer
from recommender.repositories.catalog_store import CatalogStore
from recommender.repositories.sqlite_search import SqliteSearchRepository

logger = logging.getLogger(__name__)

_REQUIRED_ARTIFACTS = (
    "config.json",
    "catalog_arrays.npz",
    "pq_codes.npy",
    "pq_codebooks.npy",
    "ivf_centroids.npy",
    "ivf_indices.npy",
    "ivf_offsets.npy",
    "search.db",
)


class EngineBundle:
    """Immutable container holding loaded repositories, scorer, and reranker."""

    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self.store = CatalogStore(model_dir)
        self.search_repo = SqliteSearchRepository(model_dir / "search.db")
        self.scorer = HybridScorer(self.store, self.search_repo)
        self.reranker = MultiStageReranker(self.store)
        self.backend = (
            "pq+int8-mmap" if self.store.embeddings_int8 is not None else "ivf-pq"
        )


class EngineRegistry:
    """Thread-safe singleton coordinator for background engine initialization."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._bundle: Optional[EngineBundle] = None
        self._loading: bool = False
        self._progress: int = 0
        self._error: Optional[str] = None
        self._thread: Optional[threading.Thread] = None

    @staticmethod
    def _artifacts_ready(directory: Path) -> bool:
        return directory.is_dir() and all((directory / name).exists() for name in _REQUIRED_ARTIFACTS)

    @classmethod
    def resolve_model_dir(cls) -> Path:
        configured = Path(getattr(settings, "MODEL_DIR", os.environ.get("MODEL_DIR", "training/models")))
        base_dir = Path(settings.BASE_DIR)
        candidates = [
            configured,
            base_dir / "training" / "models",
            base_dir / "training" / "models_smoke",
        ]
        for candidate in candidates:
            if cls._artifacts_ready(candidate):
                return candidate
        return configured

    def start_loading(self) -> None:
        with self._lock:
            if self._bundle is not None or self._loading:
                return
            if self._thread is not None and self._thread.is_alive():
                return
            self._loading = True
            self._progress = 10
            self._error = None
            self._thread = threading.Thread(target=self._load_worker, daemon=True, name="cinematch-loader")
            self._thread.start()

    def _load_worker(self) -> None:
        try:
            model_dir = self.resolve_model_dir()
            logger.info("Loading CineMatch v3 bundle from %s", model_dir)
            with self._lock:
                self._progress = 35
            bundle = EngineBundle(model_dir)
            with self._lock:
                self._bundle = bundle
                self._progress = 100
                self._loading = False
                self._error = None
            logger.info(
                "CineMatch engine ready: %s titles via %s backend",
                f"{bundle.store.n_movies:,}",
                bundle.backend,
            )
        except Exception as exc:
            logger.exception("Failed to initialize CineMatch engine: %s", exc)
            with self._lock:
                self._bundle = None
                self._loading = False
                self._progress = 0
                self._error = str(exc)

    def get_bundle(self, blocking: bool = False) -> Optional[EngineBundle]:
        with self._lock:
            if self._bundle is not None:
                return self._bundle
            self.start_loading()
            thread = self._thread
        if blocking and thread is not None:
            thread.join(timeout=30.0)
            with self._lock:
                return self._bundle
        return None

    def reset_for_tests(self) -> None:
        """Reset registry state cleanly during isolated unit tests."""
        with self._lock:
            self._bundle = None
            self._loading = False
            self._progress = 0
            self._error = None
            self._thread = None

    def status_snapshot(self, include_details: bool = False) -> Dict[str, object]:
        self.start_loading()
        with self._lock:
            if self._error:
                payload: Dict[str, object] = {
                    "loaded": False,
                    "progress": 0,
                    "status": "error",
                }
                if include_details:
                    payload["error"] = self._error
                return payload

            if self._bundle is not None:
                payload = {
                    "loaded": True,
                    "progress": 100,
                    "status": "ready",
                    "movies_loaded": self._bundle.store.n_movies,
                    "semantic_movies": int(self._bundle.store.has_semantic.sum()),
                    "backend": self._bundle.backend,
                    "gpu_enabled": False,
                }
                if include_details:
                    payload["model_dir"] = str(self._bundle.model_dir)
                return payload

            if self._loading:
                return {
                    "loaded": False,
                    "progress": self._progress,
                    "status": "loading",
                }

            return {
                "loaded": False,
                "progress": 0,
                "status": "initializing",
            }


_DEFAULT_REGISTRY = EngineRegistry()


def get_registry() -> EngineRegistry:
    return _DEFAULT_REGISTRY

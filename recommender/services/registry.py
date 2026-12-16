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
        encoder = str(self.store.config.get("encoder") or "svd")
        if self.store.embeddings_int8 is not None:
            self.backend = f"{encoder}+int8-mmap"
        elif self.store.core_embeddings_int8 is not None:
            self.backend = f"{encoder}+core-int8+pq-mmap"
        else:
            self.backend = f"{encoder}+ivf-pq"


class EngineRegistry:
    """Thread-safe, fork-safe singleton coordinator for engine initialization."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._ready_event = threading.Event()
        self._owner_pid: int = os.getpid()
        self._bundle: Optional[EngineBundle] = None
        self._loading: bool = False
        self._progress: int = 0
        self._error: Optional[str] = None
        self._thread: Optional[threading.Thread] = None

    def _on_fork_child(self) -> None:
        """
        POSIX fork() clones memory without copying background threads.
        Reset locks, events, and any in-flight parent loading state in the child process.
        """
        self._lock = threading.RLock()
        self._ready_event = threading.Event()
        self._owner_pid = os.getpid()
        if self._bundle is not None:
            # Drop inherited sqlite threading.local handles in child worker; keep read-only arrays.
            self._bundle.search_repo._local = threading.local()
            self._loading = False
            self._progress = 100
            self._error = None
            self._thread = None
            self._ready_event.set()
        else:
            self._loading = False
            self._progress = 0
            self._error = None
            self._thread = None

    def _ensure_same_process(self) -> None:
        if os.getpid() != self._owner_pid:
            self._on_fork_child()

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
        self._ensure_same_process()
        with self._lock:
            if self._bundle is not None:
                return
            # Only treat _loading as active when the loader thread is genuinely alive in this PID
            if self._loading and self._thread is not None and self._thread.is_alive():
                return
            if self._error is not None:
                return
            self._loading = True
            self._progress = 10
            self._error = None
            self._ready_event.clear()
            self._thread = threading.Thread(target=self._load_worker, daemon=True, name="cinematch-loader")
            self._thread.start()

    def _load_worker(self) -> None:
        try:
            model_dir = self.resolve_model_dir()
            logger.info("Loading CineMatch catalog bundle from %s (pid=%s)", model_dir, os.getpid())
            with self._lock:
                self._progress = 35
            bundle = EngineBundle(model_dir)
            with self._lock:
                self._bundle = bundle
                self._progress = 100
                self._loading = False
                self._error = None
                self._ready_event.set()
            logger.info(
                "CineMatch engine ready: %s titles via %s backend (pid=%s)",
                f"{bundle.store.n_movies:,}",
                bundle.backend,
                os.getpid(),
            )
        except Exception as exc:
            logger.exception("Failed to initialize CineMatch engine: %s", exc)
            with self._lock:
                self._bundle = None
                self._loading = False
                self._progress = 0
                self._error = str(exc)
                self._ready_event.set()

    def get_bundle(self, blocking: bool = False, timeout: float = 30.0) -> Optional[EngineBundle]:
        self._ensure_same_process()
        with self._lock:
            if self._bundle is not None:
                return self._bundle
            self.start_loading()
            thread = self._thread
        if blocking and thread is not None:
            thread.join(timeout=timeout)
            with self._lock:
                return self._bundle
        return None

    def wait_until_ready(self, timeout: float = 4.0) -> bool:
        """Start loading if needed and wait briefly for ready/error completion."""
        self._ensure_same_process()
        with self._lock:
            if self._bundle is not None or self._error is not None:
                return self._bundle is not None
        self.start_loading()
        self._ready_event.wait(timeout=timeout)
        with self._lock:
            return self._bundle is not None

    def reset_for_tests(self) -> None:
        """Reset registry state cleanly during isolated unit tests."""
        with self._lock:
            self._owner_pid = os.getpid()
            self._bundle = None
            self._loading = False
            self._progress = 0
            self._error = None
            self._thread = None
            self._ready_event.clear()

    def status_snapshot(self, include_details: bool = False) -> Dict[str, object]:
        self._ensure_same_process()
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
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_DEFAULT_REGISTRY._on_fork_child)


def get_registry() -> EngineRegistry:
    return _DEFAULT_REGISTRY

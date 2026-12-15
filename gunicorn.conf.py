"""
Gunicorn production configuration for CineMatch.
Keeps the master process lightweight (preload_app=False) and preloads the
recommendation catalog exclusively inside booted worker processes after os.fork().
"""

from __future__ import annotations

import os

# Keep OpenBLAS/OMP single-threaded before NumPy initializes inside workers
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

preload_app = False
workers = 1
threads = 4
timeout = 120
accesslog = "-"
errorlog = "-"
loglevel = "info"


def post_worker_init(worker) -> None:
    """Start background model loading strictly inside each live worker after fork()."""
    from recommender.services.registry import get_registry

    get_registry().start_loading()

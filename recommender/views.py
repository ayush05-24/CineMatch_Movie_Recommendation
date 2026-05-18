"""
Django views for the CineMatch: AI-Powered Movie Recommender.
"""

import logging
import os
import threading
from pathlib import Path

from django.conf import settings
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_http_methods

from .engine import MovieRecommenderEngine

logger = logging.getLogger(__name__)

_RECOMMENDER = None
_MODEL_LOADING = False
_MODEL_LOAD_PROGRESS = 0
_LOADING_THREAD = None
_LOAD_ERROR = None


def _artifact_ready(directory: Path) -> bool:
    required = [
        directory / "movie_metadata.parquet",
        directory / "title_to_idx.json",
        directory / "config.json",
    ]
    optional = [
        directory / "movie_embeddings.npy",
        directory / "similarity_matrix.npz",
        directory / "similarity_matrix.npy",
    ]
    return all(path.exists() for path in required) and any(path.exists() for path in optional)


def _resolve_model_dir() -> Path:
    configured = Path(getattr(settings, "MODEL_DIR", os.environ.get("MODEL_DIR", "training/models")))
    candidates = [
        configured,
        Path(settings.BASE_DIR) / "training" / "models",
        Path(settings.BASE_DIR) / "models",
        Path(settings.BASE_DIR) / "static",
    ]

    for candidate in candidates:
        if _artifact_ready(candidate):
            return candidate

    return configured


def _load_model_in_background() -> None:
    global _RECOMMENDER, _MODEL_LOADING, _MODEL_LOAD_PROGRESS, _LOAD_ERROR

    _MODEL_LOADING = True
    _MODEL_LOAD_PROGRESS = 10
    _LOAD_ERROR = None

    model_dir = _resolve_model_dir()

    try:
        logger.info("Loading recommender model from %s", model_dir)
        _MODEL_LOAD_PROGRESS = 35
        _RECOMMENDER = MovieRecommenderEngine(model_dir=model_dir, preload_gpu=True)
        _MODEL_LOAD_PROGRESS = 100
        _MODEL_LOADING = False
        logger.info("Model loaded successfully")
    except Exception as exc:
        _MODEL_LOADING = False
        _MODEL_LOAD_PROGRESS = 0
        _LOAD_ERROR = str(exc)
        logger.exception("Failed to load recommender model: %s", exc)


def _start_model_loading() -> None:
    global _LOADING_THREAD, _RECOMMENDER, _MODEL_LOADING

    if _RECOMMENDER is None and not _MODEL_LOADING:
        if _LOADING_THREAD is None or not _LOADING_THREAD.is_alive():
            _LOADING_THREAD = threading.Thread(target=_load_model_in_background, daemon=True)
            _LOADING_THREAD.start()


def _get_recommender():
    if _RECOMMENDER is None:
        _start_model_loading()
        if _LOAD_ERROR:
            raise RuntimeError(_LOAD_ERROR)
        return None

    return _RECOMMENDER


@require_http_methods(["GET", "POST"])
def main(request):
    _start_model_loading()
    recommender = _get_recommender()

    total_movies = len(recommender.metadata) if recommender is not None else 0

    if request.method == "GET":
        return render(
            request,
            "recommender/index.html",
            {
                "total_movies": total_movies,
                "model_status": "ready" if recommender is not None else "loading",
            },
        )

    if recommender is None:
        return render(
            request,
            "recommender/index.html",
            {
                "total_movies": total_movies,
                "model_status": "loading",
                "input_movie_name": request.POST.get("movie_name", "").strip(),
                "error_message": "The model is still loading. Please wait a moment and try again.",
            },
        )

    movie_name = request.POST.get("movie_name", "").strip()
    if not movie_name:
        return render(
            request,
            "recommender/index.html",
            {
                "total_movies": total_movies,
                "model_status": "ready",
                "error_message": "Enter a movie title to get recommendations.",
            },
        )

    result = recommender.get_recommendations(movie_name, n_recommendations=15, min_rating=6.0)
    if "error" in result:
        return render(
            request,
            "recommender/index.html",
            {
                "total_movies": total_movies,
                "model_status": "ready",
                "input_movie_name": movie_name,
                "error_message": result["error"],
                "suggestions": result.get("suggestions", []),
            },
        )

    return render(
        request,
        "recommender/result.html",
        {
            "input_movie_name": result["query_movie"],
            "source_movie": result["query_details"],
            "recommended_movies": result["recommendations"],
            "total_recommendations": len(result["recommendations"]),
        },
    )


@require_http_methods(["GET"])
def search_movies(request):
    query = request.GET.get("q", "").strip()
    if len(query) < 2:
        return JsonResponse({"movies": [], "count": 0})

    try:
        recommender = _get_recommender()
        if recommender is None:
            return JsonResponse({"movies": [], "count": 0, "loading": True})

        matching_movies = recommender.search_movies(query, n=12)
        return JsonResponse({"movies": matching_movies, "count": len(matching_movies)})
    except Exception as exc:
        logger.exception("Search failed: %s", exc)
        return JsonResponse({"error": "Search failed"}, status=500)


@require_http_methods(["GET"])
def model_status(request):
    global _RECOMMENDER, _MODEL_LOADING, _MODEL_LOAD_PROGRESS, _LOAD_ERROR

    _start_model_loading()

    if _LOAD_ERROR:
        return JsonResponse({"loaded": False, "progress": 0, "status": "error", "error": _LOAD_ERROR})

    if _RECOMMENDER is not None:
        return JsonResponse(
            {
                "loaded": True,
                "progress": 100,
                "status": "ready",
                "movies_loaded": len(_RECOMMENDER.metadata),
                "backend": _RECOMMENDER.backend,
                "gpu_enabled": bool(_RECOMMENDER.gpu_device),
            }
        )

    if _MODEL_LOADING:
        return JsonResponse({"loaded": False, "progress": _MODEL_LOAD_PROGRESS, "status": "loading"})

    return JsonResponse({"loaded": False, "progress": 0, "status": "initializing"})


@require_http_methods(["GET"])
def health_check(request):
    try:
        recommender = _get_recommender()
        if recommender is None:
            return JsonResponse(
                {
                    "status": "loading",
                    "model_loaded": False,
                    "progress": _MODEL_LOAD_PROGRESS,
                },
                status=503,
            )

        return JsonResponse(
            {
                "status": "healthy",
                "movies_loaded": len(recommender.metadata),
                "model_dir": str(recommender.model_dir),
                "model_loaded": True,
                "backend": recommender.backend,
                "gpu_enabled": bool(recommender.gpu_device),
            }
        )
    except Exception as exc:
        logger.exception("Health check failed: %s", exc)
        return JsonResponse({"status": "unhealthy", "error": str(exc)}, status=503)

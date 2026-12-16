"""
Web views and backward-compatible API endpoints for CineMatch.
"""

from __future__ import annotations

import logging
import random
from typing import Dict, Optional

from django.conf import settings
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_http_methods

from recommender.domain.filters import parse_query_spec
from recommender.domain.models import DISCOVERY_MODE_LABELS
from recommender.services.recommender_svc import RecommendationService
from recommender.services.registry import get_registry

logger = logging.getLogger(__name__)


def _extract_params(request, source) -> Dict[str, object]:
    """Merge single-value QueryDict items with multi-value fields like genres."""
    params: Dict[str, object] = source.dict()
    genres_multi = source.getlist("genres") or source.getlist("genre")
    if genres_multi:
        params["genres"] = genres_multi
    return params


def _home_context(bundle, extra: Optional[Dict[str, object]] = None) -> Dict[str, object]:
    ctx: Dict[str, object] = {
        "model_status": "ready" if bundle is not None else "loading",
        "total_movies": bundle.store.n_movies if bundle is not None else 0,
        "total_movies_display": f"{bundle.store.n_movies:,}" if bundle is not None else "1.2M+",
        "spotlights": [],
        "shelves": [],
        "genres_vocab": [],
        "languages_vocab": [],
        "languages_choices": [],
    }
    if bundle is not None:
        svc = RecommendationService(bundle)
        home = svc.get_discovery_home()
        spotlights = list(home.get("spotlights", []))
        if len(spotlights) > 1:
            start = random.randrange(len(spotlights))
            spotlights = spotlights[start:] + spotlights[:start]
        ctx.update({**home, "spotlights": spotlights})
    if extra:
        ctx.update(extra)
    return ctx


def _render_recommendations(request, params: Dict[str, object], bundle):
    if bundle is None:
        snap = get_registry().status_snapshot(include_details=False)
        msg = (
            "The recommendation catalog could not be initialized. Please check server logs."
            if snap.get("status") == "error"
            else "The movie catalog is warming up. Please try again in a moment."
        )
        return render(
            request,
            "recommender/index.html",
            _home_context(
                None,
                {
                    "model_status": snap.get("status", "loading"),
                    "input_movie_name": str(params.get("movie_name") or params.get("movie") or ""),
                    "error_message": msg,
                },
            ),
        )

    spec = parse_query_spec(params)
    if not (spec.movie_title or spec.movie_id or spec.blend_ids or spec.mood_query):
        return render(
            request,
            "recommender/index.html",
            _home_context(
                bundle,
                {"error_message": "Enter a movie title, blend selection, or mood description."},
            ),
        )

    svc = RecommendationService(bundle)
    result = svc.recommend(spec)

    if "error" in result and not result.get("recommendations"):
        return render(
            request,
            "recommender/index.html",
            _home_context(
                bundle,
                {
                    "input_movie_name": spec.movie_title,
                    "input_mood": spec.mood_query,
                    "error_message": result["error"],
                    "suggestions": result.get("suggestions", []),
                    "suggestion_items": result.get("suggestion_items", []),
                },
            ),
        )

    home = svc.get_discovery_home()
    seed_movies = result.get("seed_movies", [])
    mood_q = result.get("mood_query", "")
    query_kind = "mood" if mood_q else ("blend" if len(seed_movies) > 1 else "film")
    query_ctx = {
        "label": result["query_movie"],
        "url": request.get_full_path(),
        "kind": query_kind,
        "movie_id": spec.movie_id,
        "movie": spec.movie_title,
        "mood": spec.mood_query,
        "blend_ids": ",".join(str(x) for x in spec.blend_ids),
        "mode": spec.discovery_mode,
        "genres": ",".join(spec.genres),
        "min_rating": spec.min_rating,
        "min_year": spec.min_year,
        "max_year": spec.max_year,
        "max_runtime": spec.max_runtime,
        "language": spec.language or "",
        "exclude_same_company": spec.exclude_same_company,
        "exclude_ids": ",".join(str(x) for x in spec.exclude_ids),
        "dislike_ids": ",".join(str(x) for x in spec.dislike_ids),
        "shown_count": int(result["total_recommendations"]),
        "can_load_more": bool(result.get("has_more", False)),
    }
    return render(
        request,
        "recommender/result.html",
        {
            "input_movie_name": result["query_movie"],
            "source_movie": result["query_details"],
            "seed_movies": seed_movies,
            "mood_query": mood_q,
            "corrected_from": result.get("corrected_from"),
            "did_you_mean": result.get("did_you_mean"),
            "recommended_movies": result["recommendations"],
            "total_recommendations": result["total_recommendations"],
            "can_load_more": bool(result.get("has_more", False)),
            "latency_ms": result.get("latency_ms", 0),
            "active_spec": spec,
            "discovery_mode_label": result.get(
                "discovery_mode_label",
                DISCOVERY_MODE_LABELS.get(spec.discovery_mode, "Balanced"),
            ),
            "genres_vocab": home.get("genres_vocab", []),
            "languages_vocab": home.get("languages_vocab", []),
            "languages_choices": home.get("languages_choices", []),
            "results_query_context": query_ctx,
        },
    )


@require_http_methods(["GET", "POST"])
def main(request):
    registry = get_registry()
    bundle = registry.get_bundle(blocking=False)

    if request.method == "GET":
        snap = registry.status_snapshot(include_details=False)
        extra = {"model_status": snap.get("status", "loading")}
        if snap.get("status") == "error":
            extra["error_message"] = "The movie catalog failed to load. Please retry shortly."
        return render(request, "recommender/index.html", _home_context(bundle, extra))

    params = _extract_params(request, request.POST)
    return _render_recommendations(request, params, bundle)


@require_http_methods(["GET"])
def recommendations_view(request):
    """Shareable GET results endpoint supporting filters, blends, and mood queries."""
    registry = get_registry()
    bundle = registry.get_bundle(blocking=False)
    params = _extract_params(request, request.GET)
    if not any(params.get(k) for k in ("movie", "movie_name", "movie_id", "blend_ids", "mood", "vibe")):
        return render(request, "recommender/index.html", _home_context(bundle))
    return _render_recommendations(request, params, bundle)


@require_http_methods(["GET"])
def movie_detail_view(request, tmdb_id: int):
    """Dedicated shareable movie details & similar-films page."""
    registry = get_registry()
    bundle = registry.get_bundle(blocking=False)
    if bundle is None:
        return render(
            request,
            "recommender/index.html",
            _home_context(None, {"error_message": "Catalog is warming up. Please retry shortly."}),
            status=503,
        )
    svc = RecommendationService(bundle)
    detail = svc.get_movie_detail(tmdb_id)
    if detail is None:
        return custom_404(request, Exception("Movie not found"))
    return render(
        request,
        "recommender/detail.html",
        {
            "movie": detail["movie"],
            "similar_movies": detail["similar"],
        },
    )


@require_http_methods(["GET"])
def search_movies(request):
    query = str(request.GET.get("q", "")).strip()[:140]
    if len(query) < 2:
        return JsonResponse({"movies": [], "items": [], "count": 0, "did_you_mean": None})

    try:
        bundle = get_registry().get_bundle(blocking=False)
        if bundle is None:
            return JsonResponse({"movies": [], "items": [], "count": 0, "loading": True, "did_you_mean": None})
        svc = RecommendationService(bundle)
        return JsonResponse(svc.search_movies(query, limit=12))
    except Exception as exc:
        logger.exception("Search endpoint failed: %s", exc)
        return JsonResponse({"error": "Search temporarily unavailable"}, status=500)


@require_http_methods(["GET"])
def model_status(request):
    snap = get_registry().status_snapshot(include_details=settings.DEBUG)
    return JsonResponse(snap)


@require_http_methods(["GET"])
def health_check(request):
    registry = get_registry()
    snap = registry.status_snapshot(include_details=settings.DEBUG)
    if not snap.get("loaded") and snap.get("status") in ("loading", "initializing"):
        registry.wait_until_ready(timeout=4.0)
        snap = registry.status_snapshot(include_details=settings.DEBUG)

    if not snap.get("loaded"):
        status_label = "unhealthy" if snap.get("status") == "error" else "loading"
        payload = {
            "status": status_label,
            "model_loaded": False,
            "progress": snap.get("progress", 0),
        }
        if settings.DEBUG and "error" in snap:
            payload["error"] = snap["error"]
        return JsonResponse(payload, status=503)

    payload = {
        "status": "healthy",
        "movies_loaded": snap.get("movies_loaded", 0),
        "semantic_movies": snap.get("semantic_movies", 0),
        "model_loaded": True,
        "backend": snap.get("backend", "ivf-pq"),
        "gpu_enabled": False,
    }
    if settings.DEBUG and "model_dir" in snap:
        payload["model_dir"] = snap["model_dir"]
    return JsonResponse(payload)


def custom_404(request, exception=None):
    return render(
        request,
        "recommender/error.html",
        {
            "status_code": 404,
            "error_title": "Reel Not Found",
            "error_message": "The requested page or film record does not exist in our catalog.",
        },
        status=404,
    )


def custom_500(request):
    return render(
        request,
        "recommender/error.html",
        {
            "status_code": 500,
            "error_title": "Projection Interrupted",
            "error_message": "An unexpected server error occurred. Please try again in a moment.",
        },
        status=500,
    )

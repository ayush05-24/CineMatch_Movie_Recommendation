"""
Versioned, rate-throttled REST API v1 endpoints for CineMatch.
"""

from __future__ import annotations

from rest_framework import status
from rest_framework.response import Response
from rest_framework.views import APIView

from recommender.api.serializers import RecommendationQuerySerializer
from recommender.domain.filters import parse_query_spec
from recommender.services.recommender_svc import RecommendationService
from recommender.services.registry import get_registry


def _ready_service_or_503():
    registry = get_registry()
    bundle = registry.get_bundle(blocking=False)
    if bundle is None:
        snap = registry.status_snapshot(include_details=False)
        return None, Response(
            {
                "error": "Recommendation catalog is warming up. Retry shortly.",
                "model_status": snap,
            },
            status=status.HTTP_503_SERVICE_UNAVAILABLE,
        )
    return RecommendationService(bundle), None


class SearchAPIView(APIView):
    throttle_scope = "search"

    def get(self, request):
        query = str(request.query_params.get("q", "")).strip()[:140]
        try:
            limit = max(1, min(25, int(request.query_params.get("limit", 12))))
        except (TypeError, ValueError):
            limit = 12

        if len(query) < 2:
            return Response({"movies": [], "items": [], "count": 0, "did_you_mean": None})

        registry = get_registry()
        bundle = registry.get_bundle(blocking=False)
        if bundle is None:
            return Response({"movies": [], "items": [], "count": 0, "loading": True, "did_you_mean": None})

        svc = RecommendationService(bundle)
        return Response(svc.search_movies(query, limit=limit))


class RecommendAPIView(APIView):
    throttle_scope = "recommend"

    def _handle(self, params: dict):
        svc, err_resp = _ready_service_or_503()
        if err_resp is not None:
            return err_resp

        serializer = RecommendationQuerySerializer(data=params)
        if not serializer.is_valid():
            return Response(
                {"error": "Invalid query parameters", "details": serializer.errors},
                status=status.HTTP_400_BAD_REQUEST,
            )

        spec = parse_query_spec(params)
        result = svc.recommend(spec)
        if "error" in result and not result.get("recommendations"):
            return Response(result, status=status.HTTP_404_NOT_FOUND)
        return Response(result)

    def get(self, request):
        return self._handle(request.query_params.dict())

    def post(self, request):
        data = request.data if isinstance(request.data, dict) else {}
        return self._handle(data)


class MovieDetailAPIView(APIView):
    throttle_scope = "anon"

    def get(self, request, tmdb_id: int):
        svc, err_resp = _ready_service_or_503()
        if err_resp is not None:
            return err_resp
        detail = svc.get_movie_detail(tmdb_id)
        if detail is None:
            return Response({"error": "Movie not found"}, status=status.HTTP_404_NOT_FOUND)
        return Response(detail)


class DiscoveryHomeAPIView(APIView):
    throttle_scope = "anon"

    def get(self, request):
        svc, err_resp = _ready_service_or_503()
        if err_resp is not None:
            return err_resp
        return Response(svc.get_discovery_home())


class TasteRecommendationsAPIView(APIView):
    throttle_scope = "recommend"

    def _compute(self, params: dict):
        svc, err_resp = _ready_service_or_503()
        if err_resp is not None:
            return err_resp
        spec = parse_query_spec(params)
        if not spec.blend_ids and not spec.mood_query:
            return Response({"recommendations": [], "total_recommendations": 0})
        return Response(svc.recommend(spec))

    def get(self, request):
        return self._compute(request.query_params.dict())

    def post(self, request):
        data = request.data if isinstance(request.data, dict) else {}
        return self._compute(data)

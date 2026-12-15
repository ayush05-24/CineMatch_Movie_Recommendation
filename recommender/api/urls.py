"""
URL routing for CineMatch REST API v1.
"""

from django.urls import path

from .views import (
    DiscoveryHomeAPIView,
    MovieDetailAPIView,
    RecommendAPIView,
    SearchAPIView,
    TasteRecommendationsAPIView,
)

urlpatterns = [
    path("search/", SearchAPIView.as_view(), name="api_v1_search"),
    path("recommendations/", RecommendAPIView.as_view(), name="api_v1_recommendations"),
    path("movies/<int:tmdb_id>/", MovieDetailAPIView.as_view(), name="api_v1_movie_detail"),
    path("discover/", DiscoveryHomeAPIView.as_view(), name="api_v1_discover"),
    path("taste-recommendations/", TasteRecommendationsAPIView.as_view(), name="api_v1_taste"),
]

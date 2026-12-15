"""
URL configuration for CineMatch web views and API endpoints.
"""

from django.urls import include, path

from . import views

app_name = "recommender"

urlpatterns = [
    path("", views.main, name="main"),
    path("recommendations/", views.recommendations_view, name="recommendations"),
    path("movies/<int:tmdb_id>/", views.movie_detail_view, name="movie_detail"),
    # Backward-compatible API endpoints
    path("api/search/", views.search_movies, name="search_movies"),
    path("api/model-status/", views.model_status, name="model_status"),
    path("api/health/", views.health_check, name="health_check"),
    # Versioned DRF API v1
    path("api/v1/", include("recommender.api.urls")),
]

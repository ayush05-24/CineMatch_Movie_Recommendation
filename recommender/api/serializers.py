"""
DRF input validation serializers for CineMatch /api/v1/ endpoints.
"""

from __future__ import annotations

from rest_framework import serializers

from recommender.domain.models import VALID_DISCOVERY_MODES


class RecommendationQuerySerializer(serializers.Serializer):
    movie = serializers.CharField(required=False, allow_blank=True, max_length=140)
    movie_name = serializers.CharField(required=False, allow_blank=True, max_length=140)
    movie_id = serializers.IntegerField(required=False, min_value=1, max_value=100_000_000)
    blend_ids = serializers.CharField(required=False, allow_blank=True, max_length=200)
    mood = serializers.CharField(required=False, allow_blank=True, max_length=320)
    count = serializers.IntegerField(required=False, min_value=1, max_value=48, default=15)
    offset = serializers.IntegerField(required=False, min_value=0, max_value=30, default=0)
    min_year = serializers.IntegerField(required=False, min_value=1880, max_value=2035)
    max_year = serializers.IntegerField(required=False, min_value=1880, max_value=2035)
    min_rating = serializers.FloatField(required=False, min_value=0.0, max_value=10.0)
    min_runtime = serializers.IntegerField(required=False, min_value=1, max_value=600)
    max_runtime = serializers.IntegerField(required=False, min_value=1, max_value=600)
    genres = serializers.CharField(required=False, allow_blank=True, max_length=200)
    language = serializers.RegexField(regex=r"^[a-zA-Z]{2,5}$", required=False, allow_blank=True)
    exclude_same_company = serializers.BooleanField(required=False, default=False)
    exclude_ids = serializers.CharField(required=False, allow_blank=True, max_length=2500)
    dislike_ids = serializers.CharField(required=False, allow_blank=True, max_length=1200)
    mode = serializers.ChoiceField(choices=VALID_DISCOVERY_MODES, required=False, default="balanced")
    diversity = serializers.FloatField(required=False, min_value=0.0, max_value=0.85)

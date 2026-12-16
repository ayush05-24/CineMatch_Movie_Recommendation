"""
Comprehensive unit, integration, API, and security test suite for CineMatch v3.
Runs against the compact tracked smoke bundle (training/models_smoke) by default.
"""

from __future__ import annotations

import json
import os
import sys
import tarfile
import tempfile
import threading
from pathlib import Path
from unittest.mock import patch

from django.conf import settings
from django.core.cache import cache
from django.test import Client, TestCase, override_settings

from recommender.domain.filters import (
    build_google_search_url,
    parse_query_spec,
    sanitize_homepage_url,
    sanitize_imdb_url,
    sanitize_poster_path,
)
from recommender.domain.models import QuerySpec
from recommender.services.recommender_svc import RecommendationService
from recommender.services.registry import EngineBundle, get_registry
from training.fetch_catalog import _safe_extract_tar, verify_directory_manifest
from training.text_norm import (
    damerau_levenshtein,
    generate_sym_deletes,
    normalize_text,
    strip_leading_article,
)

SMOKE_DIR = Path(settings.BASE_DIR) / "training" / "models_smoke"


class TextNormalizationTests(TestCase):
    def test_unicode_punctuation_and_roman_numerals(self):
        self.assertEqual(normalize_text("Amélie"), "amelie")
        self.assertEqual(normalize_text("WALL·E"), "wall e")
        self.assertEqual(normalize_text("Spider-Man: Part II"), "spider man part 2")
        self.assertEqual(strip_leading_article("the dark knight"), "dark knight")

    def test_damerau_levenshtein_transposition(self):
        self.assertEqual(damerau_levenshtein("inception", "inceptoin"), 1)
        self.assertEqual(damerau_levenshtein("gladiator", "gladiatr"), 1)
        self.assertGreater(damerau_levenshtein("inception", "titanic", max_distance=2), 2)

    def test_sym_deletes_cover_single_deletion(self):
        deletes = generate_sym_deletes("inception", prefix_len=11, max_distance=2)
        self.assertIn("incepton", deletes)
        self.assertIn("inceptn", deletes)


class FilterAndSanitizationTests(TestCase):
    def test_poster_and_external_url_sanitization(self):
        self.assertEqual(
            sanitize_poster_path("/abc123_XYZ.jpg", "w500"),
            "https://image.tmdb.org/t/p/w500/abc123_XYZ.jpg",
        )
        # Block CSS/HTML injection payloads
        self.assertIsNone(sanitize_poster_path("/bad');background:url(evil)", "w500"))
        self.assertIsNone(sanitize_poster_path("javascript:alert(1)", "w500"))
        self.assertIsNone(sanitize_imdb_url("javascript:alert(1)"))
        self.assertEqual(sanitize_imdb_url("tt1375666"), "https://www.imdb.com/title/tt1375666/")
        self.assertIsNone(sanitize_homepage_url("javascript:alert(1)"))
        self.assertEqual(sanitize_homepage_url("https://example.com/film"), "https://example.com/film")

    def test_google_search_url_encodes_special_chars(self):
        url = build_google_search_url("Fast & Furious 6?", 2013)
        self.assertIn("Fast+%26+Furious+6%3F+2013+film", url)

    def test_query_spec_clamping_and_bounds(self):
        spec = parse_query_spec(
            {
                "movie": "Inception",
                "count": "999",
                "min_year": "2020",
                "max_year": "2000",
                "min_rating": "14.5",
                "mode": "invalid_mode",
                "language": "invalid!lang",
            }
        )
        self.assertEqual(spec.count, 48)
        self.assertEqual((spec.min_year, spec.max_year), (2000, 2020))
        self.assertEqual(spec.min_rating, 10.0)
        self.assertEqual(spec.discovery_mode, "balanced")
        self.assertIsNone(spec.language)


class ArtifactVerificationAndTarSafetyTests(TestCase):
    def test_smoke_manifest_is_valid(self):
        self.assertTrue(verify_directory_manifest(SMOKE_DIR))

    def test_tar_slip_is_blocked(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            tar_path = tmp / "evil.tar.gz"
            payload = tmp / "payload.txt"
            payload.write_text("bad", encoding="utf-8")
            with tarfile.open(tar_path, "w:gz") as archive:
                archive.add(payload, arcname="../../evil.txt")
            dest = tmp / "out"
            dest.mkdir()
            with self.assertRaises(ValueError):
                _safe_extract_tar(tar_path, dest)


class EngineAndRankingTests(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.bundle = EngineBundle(SMOKE_DIR)
        cls.svc = RecommendationService(cls.bundle)

    def setUp(self):
        cache.clear()

    def test_remakes_and_classics_preserved(self):
        hits = self.bundle.search_repo.search_titles("Beauty and the Beast", limit=10)
        years = {h.year for h in hits if h.title == "Beauty and the Beast"}
        self.assertIn(1991, years)
        self.assertIn(2017, years)

    def test_spellcheck_did_you_mean(self):
        res = self.svc.search_movies("incepton", limit=5)
        self.assertIsNotNone(res.get("did_you_mean"))
        self.assertEqual(res["did_you_mean"]["title"], "Inception")

        res_shaw = self.svc.search_movies("shawshnk redemption", limit=5)
        self.assertIsNotNone(res_shaw.get("did_you_mean"))
        self.assertEqual(res_shaw["did_you_mean"]["title"], "The Shawshank Redemption")

    def test_single_seed_recommendations_with_xai_and_filters(self):
        spec = QuerySpec(
            movie_title="Inception",
            count=8,
            min_rating=6.5,
            min_year=2000,
            genres=["Science Fiction"],
        )
        out = self.svc.recommend(spec)
        recs = out["recommendations"]
        self.assertGreater(len(recs), 0)
        self.assertLessEqual(len(recs), 8)
        for item in recs:
            self.assertGreaterEqual(item["rating_num"], 6.5)
            self.assertGreaterEqual(item["year"], 2000)
            self.assertIn("Science Fiction", item["genres"])
            self.assertTrue(item["match_reasons"])
            self.assertGreater(item["match_pct"], 0)

    def test_multi_seed_blend_and_dislike_exclusion(self):
        inc = self.bundle.search_repo.resolve_exact_or_prefix("Inception")
        inter = self.bundle.search_repo.resolve_exact_or_prefix("Interstellar")
        dark = self.bundle.search_repo.resolve_exact_or_prefix("The Dark Knight")
        self.assertIsNotNone(inc)
        self.assertIsNotNone(inter)
        self.assertIsNotNone(dark)

        spec = QuerySpec(
            blend_ids=[inc.id, inter.id],
            exclude_ids=[dark.id],
            dislike_ids=[dark.id],
            count=6,
        )
        out = self.svc.recommend(spec)
        returned_ids = {r["id"] for r in out["recommendations"]}
        self.assertNotIn(inc.id, returned_ids)
        self.assertNotIn(inter.id, returned_ids)
        self.assertNotIn(dark.id, returned_ids)

    def test_free_text_mood_search(self):
        spec = QuerySpec(mood_query="dream heist space exploration", count=5)
        out = self.svc.recommend(spec)
        self.assertEqual(len(out["recommendations"]), 5)


@override_settings(MODEL_DIR=str(SMOKE_DIR))
class WebAndAPIEndpointTests(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        reg = get_registry()
        reg.reset_for_tests()
        reg.get_bundle(blocking=True)

    def setUp(self):
        cache.clear()
        self.client = Client(HTTP_HOST="localhost")

    def test_homepage_and_security_headers(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("Content-Security-Policy", resp.headers)
        self.assertNotIn("unsafe-inline", resp.headers["Content-Security-Policy"])
        self.assertEqual(resp.headers.get("X-Frame-Options"), "DENY")
        self.assertEqual(resp.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertIn("Permissions-Policy", resp.headers)

    def test_shareable_get_recommendations_and_post_compat(self):
        get_resp = self.client.get("/recommendations/?movie=Inception&count=6")
        self.assertEqual(get_resp.status_code, 200)
        self.assertContains(get_resp, "Inception")
        self.assertContains(get_resp, "More Like This")

        post_resp = self.client.post("/", {"movie_name": "Inception"})
        self.assertEqual(post_resp.status_code, 200)
        self.assertContains(post_resp, "Inception")

    def test_movie_detail_page_and_404(self):
        resp = self.client.get("/movies/27205/")
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "Inception")

        missing = self.client.get("/movies/999999999/")
        self.assertEqual(missing.status_code, 404)

    def test_legacy_and_v1_api_endpoints(self):
        health = self.client.get("/api/health/")
        self.assertEqual(health.status_code, 200)
        self.assertTrue(health.json()["model_loaded"])

        search = self.client.get("/api/search/?q=incepton")
        self.assertEqual(search.status_code, 200)
        self.assertEqual(search.json()["did_you_mean"]["title"], "Inception")

        v1_rec = self.client.get("/api/v1/recommendations/?movie=Inception&count=4&mode=hidden_gems")
        self.assertEqual(v1_rec.status_code, 200)
        self.assertEqual(len(v1_rec.json()["recommendations"]), 4)

        v1_bad = self.client.get("/api/v1/recommendations/?movie=Inception&count=999")
        self.assertEqual(v1_bad.status_code, 400)

        v1_taste = self.client.get("/api/v1/taste-recommendations/?blend_ids=27205&count=4")
        self.assertEqual(v1_taste.status_code, 200)
        self.assertEqual(len(v1_taste.json()["recommendations"]), 4)

    def test_health_does_not_leak_internal_error_in_prod(self):
        reg = get_registry()
        with override_settings(DEBUG=False), patch.object(
            reg, "status_snapshot", return_value={"loaded": False, "progress": 0, "status": "error"}
        ):
            resp = self.client.get("/api/health/")
            self.assertEqual(resp.status_code, 503)
            data = json.loads(resp.content)
            self.assertEqual(data["status"], "unhealthy")
            self.assertNotIn("error", data)

    def test_custom_404_and_empty_post_validation(self):
        missing_page = self.client.get("/this-route-does-not-exist/")
        self.assertEqual(missing_page.status_code, 404)
        self.assertContains(missing_page, "Reel Not Found", status_code=404)

        empty_post = self.client.post("/", {"movie_name": ""})
        self.assertEqual(empty_post.status_code, 200)
        self.assertContains(empty_post, "Enter a movie title")

    def test_engine_registry_thread_safety(self):
        reg = get_registry()
        reg.reset_for_tests()
        results = []
        errors = []

        def worker():
            try:
                results.append(reg.get_bundle(blocking=True))
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15)

        self.assertEqual(errors, [])
        self.assertEqual(len(results), 6)
        first_id = id(results[0])
        self.assertTrue(all(r is not None and id(r) == first_id for r in results))

    def test_api_v1_rate_limiting_triggers_429(self):
        from rest_framework.throttling import ScopedRateThrottle

        with patch.object(ScopedRateThrottle, "get_rate", return_value="2/min"):
            r1 = self.client.get("/api/v1/search/?q=inc")
            r2 = self.client.get("/api/v1/search/?q=ava")
            r3 = self.client.get("/api/v1/search/?q=dun")
            self.assertEqual(r1.status_code, 200)
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(r3.status_code, 429)

    def test_fork_child_resets_inherited_loading_state(self):
        reg = get_registry()
        reg.reset_for_tests()
        # Simulate memory inherited across os.fork() while parent thread was mid-load
        reg._owner_pid = os.getpid() + 100000
        reg._loading = True
        reg._progress = 35
        reg._thread = None
        reg._bundle = None

        bundle = reg.get_bundle(blocking=True)
        self.assertIsNotNone(bundle)
        snap = reg.status_snapshot()
        self.assertTrue(snap["loaded"])
        self.assertEqual(snap["status"], "ready")

        # Also test direct _on_fork_child() with an existing bundle (drops thread-local sqlite handle)
        reg._on_fork_child()
        self.assertEqual(reg._owner_pid, os.getpid())
        self.assertTrue(reg.status_snapshot()["loaded"])

    def test_health_check_waits_for_loading_bundle(self):
        reg = get_registry()
        reg.reset_for_tests()
        resp = self.client.get("/api/health/")
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(resp.json()["model_loaded"])

    def test_app_ready_skips_preload_under_gunicorn(self):
        from django.apps import apps

        app_cfg = apps.get_app_config("recommender")
        with patch.object(sys, "argv", ["gunicorn", "movie_recommendation.wsgi:application"]), patch(
            "recommender.services.registry.get_registry"
        ) as mock_get_reg:
            app_cfg.ready()
            mock_get_reg.assert_not_called()

    def test_directors_cast_and_co_studios_in_detail_and_api(self):
        detail = self.client.get("/movies/27205/")
        self.assertEqual(detail.status_code, 200)
        self.assertContains(detail, "Christopher Nolan")
        self.assertContains(detail, "Leonardo DiCaprio")

        api_detail = self.client.get("/api/v1/movies/27205/").json()["movie"]
        self.assertIn("Christopher Nolan", api_detail["directors"])
        self.assertIn("Leonardo DiCaprio", api_detail["cast"])
        self.assertIn("Syncopy", api_detail["companies"])

    def test_dual_affinity_blend_and_format_credibility_gating(self):
        reg = get_registry()
        bundle = reg.get_bundle(blocking=True)
        svc = RecommendationService(bundle)
        # Dual-affinity multi-seed query exercises per_seed matrix + reranker credibility gates
        res = svc.recommend(QuerySpec(blend_ids=[27205, 157336], count=5))
        self.assertEqual(len(res["recommendations"]), 5)
        for rec in res["recommendations"]:
            self.assertNotIn("Documentary", rec["genres"])

    def test_pagination_offset_and_ui_overhaul_contracts(self):
        page1 = self.client.get("/api/v1/recommendations/?movie_id=27205&count=15&offset=0").json()
        page2 = self.client.get("/api/v1/recommendations/?movie_id=27205&count=15&offset=15").json()
        self.assertEqual(len(page1["recommendations"]), 15)
        self.assertEqual(len(page2["recommendations"]), 15)
        self.assertTrue(page1["has_more"])
        self.assertFalse(page2["has_more"])
        ids1 = {m["id"] for m in page1["recommendations"]}
        ids2 = {m["id"] for m in page2["recommendations"]}
        self.assertTrue(ids1.isdisjoint(ids2))
        self.assertEqual([m["rank"] for m in page2["recommendations"][:3]], [16, 17, 18])

        html_resp = self.client.get("/recommendations/?movie_id=27205&mode=hidden_gems")
        self.assertEqual(html_resp.status_code, 200)
        self.assertContains(html_resp, "Hidden Gems")
        self.assertNotContains(html_resp, "Hidden_Gems")
        self.assertNotContains(html_resp, "computed in")
        self.assertNotContains(html_resp, "poster-badge")
        self.assertNotContains(html_resp, "xai-pill")
        self.assertContains(html_resp, "source-hero__overview")
        self.assertContains(html_resp, "Show More Recommendations")
        self.assertContains(html_resp, "results-query-context")

        home_resp = self.client.get("/")
        self.assertEqual(home_resp.status_code, 200)
        self.assertContains(home_resp, "spotlight-pool")
        self.assertContains(home_resp, "Surprise Me")
        self.assertNotContains(home_resp, "JetBrains Mono")
        self.assertNotContains(home_resp, "poster-badge")

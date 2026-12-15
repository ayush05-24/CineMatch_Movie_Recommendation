"""
AppConfig for CineMatch recommender. Preloads model on WSGI server boot without blocking management commands.
"""

from __future__ import annotations

import sys

from django.apps import AppConfig


class RecommenderConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "recommender"

    def ready(self) -> None:
        # Skip eager background preload for offline CLI management commands
        skip_cmds = {"makemigrations", "migrate", "collectstatic", "check", "shell", "test"}
        if any(cmd in sys.argv for cmd in skip_cmds):
            return
        from recommender.services.registry import get_registry

        get_registry().start_loading()

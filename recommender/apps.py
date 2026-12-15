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
        # Skip eager background preload for CLI commands and Gunicorn master pre-fork import.
        # Under Gunicorn, post_worker_init in gunicorn.conf.py (or first worker request)
        # triggers loading strictly inside the live child worker after os.fork().
        skip_cmds = {"makemigrations", "migrate", "collectstatic", "check", "shell", "test"}
        argv_lower = [str(arg).lower() for arg in sys.argv]
        if any(cmd in argv_lower for cmd in skip_cmds):
            return
        if any("gunicorn" in arg for arg in argv_lower):
            return
        from recommender.services.registry import get_registry

        get_registry().start_loading()

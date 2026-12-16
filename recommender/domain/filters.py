"""
Strict input validation, URL sanitization, and SafeSearch helpers.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Optional
from urllib.parse import quote_plus

from .models import QuerySpec, VALID_DISCOVERY_MODES

_POSTER_PATH_RE = re.compile(r"^/[A-Za-z0-9._-]+$")
_IMDB_ID_RE = re.compile(r"^tt\d{4,12}$")
_SAFE_URL_RE = re.compile(r"^https?://[^\s<>\"']+$", re.IGNORECASE)
_LANG_RE = re.compile(r"^[a-z]{2,5}$")


def sanitize_poster_path(poster_path: object, size: str = "w500") -> Optional[str]:
    """Build a safe TMDB poster/backdrop URL only when the path strictly matches TMDB filename syntax."""
    if not poster_path:
        return None
    raw = str(poster_path).strip()
    if not _POSTER_PATH_RE.match(raw):
        return None
    allowed_sizes = {"w92", "w154", "w185", "w342", "w500", "w780", "w1280", "original"}
    safe_size = size if size in allowed_sizes else "w500"
    return f"https://image.tmdb.org/t/p/{safe_size}{raw}"


def sanitize_imdb_url(imdb_id: object) -> Optional[str]:
    if not imdb_id:
        return None
    raw = str(imdb_id).strip()
    if not _IMDB_ID_RE.match(raw):
        return None
    return f"https://www.imdb.com/title/{raw}/"


def sanitize_homepage_url(url: object) -> Optional[str]:
    if not url:
        return None
    raw = str(url).strip()
    if not _SAFE_URL_RE.match(raw):
        return None
    return raw


def build_google_search_url(title: str, year: int = 0) -> str:
    query = f"{title} {year} film" if year and year > 0 else f"{title} movie"
    return f"https://www.google.com/search?q={quote_plus(query)}"


def _parse_int(value: object, min_val: int, max_val: int) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return max(min_val, min(max_val, parsed))


def _parse_float(value: object, min_val: float, max_val: float) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if parsed != parsed:  # NaN guard
        return None
    return max(min_val, min(max_val, parsed))


def _parse_id_list(values: object, limit: int = 200) -> List[int]:
    if values is None:
        return []
    if isinstance(values, str):
        raw_items = [item.strip() for item in values.split(",") if item.strip()]
    elif isinstance(values, Iterable):
        raw_items = list(values)
    else:
        return []

    clean: List[int] = []
    seen = set()
    for item in raw_items:
        try:
            num = int(item)
        except (TypeError, ValueError):
            continue
        if num > 0 and num not in seen:
            seen.add(num)
            clean.append(num)
            if len(clean) >= limit:
                break
    return clean


def parse_query_spec(params: dict) -> QuerySpec:
    """Parse and clamp untrusted query/POST/JSON parameters into a validated QuerySpec."""
    movie_title = str(params.get("movie_name") or params.get("movie") or "").strip()[:140]
    mood_query = str(params.get("mood") or params.get("vibe") or "").strip()[:320]
    movie_id = _parse_int(params.get("movie_id") or params.get("id"), 1, 100_000_000)

    blend_ids = _parse_id_list(params.get("blend_ids") or params.get("seed_ids"), limit=5)
    exclude_ids = _parse_id_list(params.get("exclude_ids"), limit=300)
    dislike_ids = _parse_id_list(params.get("dislike_ids"), limit=100)

    count = _parse_int(params.get("count") or params.get("limit"), 1, 48) or 15
    offset = _parse_int(params.get("offset"), 0, 30) or 0
    min_year = _parse_int(params.get("min_year"), 1880, 2035)
    max_year = _parse_int(params.get("max_year"), 1880, 2035)
    if min_year and max_year and min_year > max_year:
        min_year, max_year = max_year, min_year

    min_rating = _parse_float(params.get("min_rating"), 0.0, 10.0)
    min_runtime = _parse_int(params.get("min_runtime"), 1, 600)
    max_runtime = _parse_int(params.get("max_runtime"), 1, 600)
    if min_runtime and max_runtime and min_runtime > max_runtime:
        min_runtime, max_runtime = max_runtime, min_runtime

    raw_genres = params.get("genres") if "genres" in params else params.get("genre")
    genres: List[str] = []
    if isinstance(raw_genres, str):
        genres = [g.strip()[:40] for g in raw_genres.split(",") if g.strip()][:8]
    elif isinstance(raw_genres, Iterable):
        genres = [str(g).strip()[:40] for g in raw_genres if str(g).strip()][:8]

    raw_lang = str(params.get("language") or params.get("lang") or "").strip().lower()
    language = raw_lang if _LANG_RE.match(raw_lang) else None

    raw_exclude_co = params.get("exclude_same_company")
    exclude_same_company = str(raw_exclude_co).lower() in ("1", "true", "yes", "on")

    raw_mode = str(params.get("mode") or params.get("discovery_mode") or "balanced").strip().lower()
    discovery_mode = raw_mode if raw_mode in VALID_DISCOVERY_MODES else "balanced"

    diversity = _parse_float(params.get("diversity"), 0.0, 0.85)
    if diversity is None:
        diversity = 0.25 if discovery_mode != "pure_similarity" else 0.05

    return QuerySpec(
        movie_title=movie_title,
        movie_id=movie_id,
        blend_ids=blend_ids,
        mood_query=mood_query,
        count=count,
        offset=offset,
        min_year=min_year,
        max_year=max_year,
        min_rating=min_rating,
        min_runtime=min_runtime,
        max_runtime=max_runtime,
        genres=genres,
        language=language,
        exclude_same_company=exclude_same_company,
        exclude_ids=exclude_ids,
        dislike_ids=dislike_ids,
        discovery_mode=discovery_mode,
        diversity=diversity,
    )

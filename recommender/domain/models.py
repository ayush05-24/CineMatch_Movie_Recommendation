"""
Domain data transfer objects and filter specifications for CineMatch.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


VALID_DISCOVERY_MODES = ("balanced", "hidden_gems", "critics", "pure_similarity")

DISCOVERY_MODE_LABELS = {
    "balanced": "Balanced",
    "hidden_gems": "Hidden Gems",
    "critics": "Critically Acclaimed",
    "pure_similarity": "Pure Semantic Match",
}

LANGUAGE_NAMES = {
    "en": "English",
    "ja": "Japanese",
    "fr": "French",
    "ko": "Korean",
    "es": "Spanish",
    "de": "German",
    "it": "Italian",
    "zh": "Chinese",
    "cn": "Cantonese",
    "hi": "Hindi",
    "pt": "Portuguese",
    "ru": "Russian",
    "sv": "Swedish",
    "da": "Danish",
    "no": "Norwegian",
    "fi": "Finnish",
    "nl": "Dutch",
    "pl": "Polish",
    "tr": "Turkish",
    "ar": "Arabic",
    "th": "Thai",
    "id": "Indonesian",
    "ta": "Tamil",
    "te": "Telugu",
    "ml": "Malayalam",
    "fa": "Persian",
    "he": "Hebrew",
    "cs": "Czech",
    "el": "Greek",
    "hu": "Hungarian",
    "ro": "Romanian",
}


def format_language_label(code: object) -> str:
    """Return human-readable language name with clean uppercase fallback."""
    clean = str(code or "").strip().lower()
    if not clean:
        return "Not Specified"
    return LANGUAGE_NAMES.get(clean, clean.upper())


@dataclass(frozen=True)
class QuerySpec:
    """Validated query parameters for recommendations, blending, or mood search."""

    movie_title: str = ""
    movie_id: Optional[int] = None
    blend_ids: List[int] = field(default_factory=list)
    mood_query: str = ""
    count: int = 15
    offset: int = 0
    min_year: Optional[int] = None
    max_year: Optional[int] = None
    min_rating: Optional[float] = None
    min_runtime: Optional[int] = None
    max_runtime: Optional[int] = None
    genres: List[str] = field(default_factory=list)
    language: Optional[str] = None
    exclude_same_company: bool = False
    exclude_ids: List[int] = field(default_factory=list)
    dislike_ids: List[int] = field(default_factory=list)
    discovery_mode: str = "balanced"
    diversity: float = 0.25


@dataclass
class MatchExplanation:
    """Human-readable explanation for why a movie was recommended."""

    match_pct: int
    shared_genres: List[str]
    shared_keywords: List[str]
    reasons: List[str]


@dataclass
class SearchHit:
    """Autocomplete or title search item."""

    id: int
    idx: int
    title: str
    display_title: str
    year: int
    rating: float
    votes: int
    runtime: int
    poster_url: Optional[str]
    genres: List[str]

    def to_dict(self) -> Dict[str, object]:
        return {
            "id": self.id,
            "title": self.title,
            "display_title": self.display_title,
            "year": self.year if self.year > 0 else None,
            "rating": round(self.rating, 1),
            "votes": self.votes,
            "runtime": self.runtime if self.runtime > 0 else None,
            "poster_url": self.poster_url,
            "genres": self.genres[:3],
        }

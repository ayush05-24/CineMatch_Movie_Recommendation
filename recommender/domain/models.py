"""
Domain data transfer objects and filter specifications for CineMatch.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


VALID_DISCOVERY_MODES = ("balanced", "hidden_gems", "critics", "pure_similarity")


@dataclass(frozen=True)
class QuerySpec:
    """Validated query parameters for recommendations, blending, or mood search."""

    movie_title: str = ""
    movie_id: Optional[int] = None
    blend_ids: List[int] = field(default_factory=list)
    mood_query: str = ""
    count: int = 15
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

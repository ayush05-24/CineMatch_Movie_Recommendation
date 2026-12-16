"""
Read-only, thread-local SQLite search, SymDelete spellcheck, BM25 lexical, and detail repository.
Queries disk-backed B-Tree / FTS5 indexes with near-zero Python heap overhead.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from recommender.domain.filters import (
    build_google_search_url,
    sanitize_homepage_url,
    sanitize_imdb_url,
    sanitize_poster_path,
)
from recommender.domain.models import SearchHit, format_language_label
from training.text_norm import (
    compact_alnum,
    damerau_levenshtein,
    generate_sym_deletes,
    hash_delete_key,
    normalize_text,
    strip_leading_article,
    tokenize_query,
)

logger = logging.getLogger(__name__)


def _escape_fts_phrase(text: str) -> str:
    cleaned = text.replace('"', ' ').strip()
    return f'"{cleaned}"'


class SqliteSearchRepository:
    """Thread-safe read-only query interface over search.db."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(f"SQLite search index not found: {self.db_path}")
        self._local = threading.local()
        con = sqlite3.connect(f"{self.db_path.resolve().as_uri()}?mode=ro", uri=True)
        try:
            self._movie_cols = {
                str(r[1]) for r in con.execute("PRAGMA table_info(movies)").fetchall()
            }
            self._fts_cols = {
                str(r[1]) for r in con.execute("PRAGMA table_info(movies_lexical_fts)").fetchall()
            }
        finally:
            con.close()

    def _conn(self) -> sqlite3.Connection:
        con = getattr(self._local, "con", None)
        if con is None:
            uri = f"{self.db_path.resolve().as_uri()}?mode=ro"
            con = sqlite3.connect(uri, uri=True, check_same_thread=False)
            con.row_factory = sqlite3.Row
            con.executescript(
                """
                PRAGMA temp_store = MEMORY;
                PRAGMA mmap_size = 268435456;
                PRAGMA query_only = ON;
                """
            )
            self._local.con = con
        return con

    @staticmethod
    def _row_to_hit(row: sqlite3.Row) -> SearchHit:
        try:
            genres = json.loads(row["genres_json"])
        except (ValueError, TypeError):
            logger.debug("Malformed genres_json for movie %s", row["id"], exc_info=True)
            genres = []
        return SearchHit(
            id=int(row["id"]),
            idx=int(row["idx"]),
            title=str(row["title"]),
            display_title=str(row["display_title"]),
            year=int(row["year"]),
            rating=float(row["vote_average"]),
            votes=int(row["vote_count"]),
            runtime=int(row["runtime"]),
            poster_url=sanitize_poster_path(row["poster_path"], size="w154"),
            genres=genres,
        )

    def resolve_exact_or_prefix(self, title: str) -> Optional[SearchHit]:
        """Resolve an exact title (normalized or disambiguated display_title) quickly."""
        raw = (title or "").strip()
        if not raw:
            return None
        con = self._conn()

        # 1. Exact case-insensitive match on display_title or title
        row = con.execute(
            """
            SELECT idx, id, title, display_title, year, vote_average, vote_count, runtime, poster_path, genres_json
            FROM movies
            WHERE display_title = ? COLLATE NOCASE OR title = ? COLLATE NOCASE
            ORDER BY vote_count DESC
            LIMIT 1
            """,
            (raw, raw),
        ).fetchone()
        if row is not None:
            return self._row_to_hit(row)

        # 2. Normalized exact match (handles accents, punctuation, Roman numerals)
        norm = normalize_text(raw)
        if not norm:
            return None
        row = con.execute(
            """
            SELECT idx, id, title, display_title, year, vote_average, vote_count, runtime, poster_path, genres_json
            FROM movies
            WHERE title_norm = ?
            ORDER BY vote_count DESC
            LIMIT 1
            """,
            (norm,),
        ).fetchone()
        if row is not None:
            return self._row_to_hit(row)

        row = con.execute(
            """
            SELECT idx, id, title, display_title, year, vote_average, vote_count, runtime, poster_path, genres_json
            FROM movies
            WHERE orig_norm != '' AND orig_norm = ?
            ORDER BY vote_count DESC
            LIMIT 1
            """,
            (norm,),
        ).fetchone()
        return self._row_to_hit(row) if row is not None else None

    def search_titles(self, query: str, limit: int = 12, allow_trigram: bool = True) -> List[SearchHit]:
        """Fast 2-tier title search: B-Tree prefix -> FTS5 trigram substring."""
        norm = normalize_text(query)
        if len(norm) < 2:
            return []

        con = self._conn()
        seen_idx: set[int] = set()
        hits: List[SearchHit] = []

        # Tier 1: B-Tree prefix range scan (sub-millisecond even at 1.22M rows)
        upper = norm + "\uffff"
        prefix_rows = con.execute(
            """
            SELECT idx, id, title, display_title, year, vote_average, vote_count, runtime, poster_path, genres_json
            FROM movies
            WHERE title_norm >= ? AND title_norm < ?
            ORDER BY vote_count DESC
            LIMIT ?
            """,
            (norm, upper, limit),
        ).fetchall()

        for row in prefix_rows:
            idx = int(row["idx"])
            if idx not in seen_idx:
                seen_idx.add(idx)
                hits.append(self._row_to_hit(row))

        # Check original_title prefix using partial index predicate orig_norm != ''
        if len(hits) < limit:
            orig_rows = con.execute(
                """
                SELECT idx, id, title, display_title, year, vote_average, vote_count, runtime, poster_path, genres_json
                FROM movies
                WHERE orig_norm != '' AND orig_norm >= ? AND orig_norm < ?
                ORDER BY vote_count DESC
                LIMIT ?
                """,
                (norm, upper, limit - len(hits)),
            ).fetchall()
            for row in orig_rows:
                idx = int(row["idx"])
                if idx not in seen_idx:
                    seen_idx.add(idx)
                    hits.append(self._row_to_hit(row))

        # Tier 2: FTS5 trigram substring match scoped to title_norm (>= 3 chars)
        if allow_trigram and len(hits) < limit and len(norm) >= 3:
            fts_query = _escape_fts_phrase(norm)
            try:
                fts_rows = con.execute(
                    """
                    SELECT m.idx, m.id, m.title, m.display_title, m.year, m.vote_average,
                           m.vote_count, m.runtime, m.poster_path, m.genres_json
                    FROM (
                        SELECT rowid FROM movies_fts WHERE movies_fts MATCH ? LIMIT 80
                    ) f
                    JOIN movies m ON m.idx = f.rowid
                    ORDER BY m.vote_count DESC
                    LIMIT ?
                    """,
                    (f"title_norm : {fts_query}", limit * 2),
                ).fetchall()
                for row in fts_rows:
                    idx = int(row["idx"])
                    if idx not in seen_idx:
                        seen_idx.add(idx)
                        hits.append(self._row_to_hit(row))
                        if len(hits) >= limit:
                            break
            except sqlite3.OperationalError:
                pass

        return hits[:limit]

    def spellcheck(self, query: str, limit: int = 3) -> List[Tuple[SearchHit, int]]:
        """Disk-backed SymDelete + Damerau-Levenshtein 'Did you mean?' lookup (< 2 ms)."""
        norm = normalize_text(query)
        if len(norm) < 3:
            return []

        con = self._conn()
        variants = [norm, strip_leading_article(norm), compact_alnum(norm)]
        del_hashes: set[int] = set()
        for var in variants:
            if len(var) >= 3:
                for del_key in generate_sym_deletes(var, prefix_len=11, max_distance=2):
                    del_hashes.add(hash_delete_key(del_key))

        if not del_hashes:
            return []

        hash_list = list(del_hashes)[:256]
        placeholders = ",".join("?" * len(hash_list))
        rows = con.execute(
            f"""
            SELECT DISTINCT p.phrase, p.movie_idx, p.votes
            FROM symdel s
            JOIN sym_phrases p ON p.pid = s.pid
            WHERE s.dhash IN ({placeholders})
            ORDER BY p.votes DESC
            LIMIT 120
            """,
            hash_list,
        ).fetchall()

        if not rows:
            return []

        max_dist = max(2, min(4, len(norm) // 5 + 1))
        best_by_idx: Dict[int, Tuple[int, int]] = {}
        for row in rows:
            phrase = str(row["phrase"])
            m_idx = int(row["movie_idx"])
            votes = int(row["votes"])
            dist = min(
                damerau_levenshtein(norm, phrase, max_distance=max_dist),
                damerau_levenshtein(strip_leading_article(norm), phrase, max_distance=max_dist),
            )
            if dist <= max_dist:
                prev = best_by_idx.get(m_idx)
                if prev is None or dist < prev[0] or (dist == prev[0] and votes > prev[1]):
                    best_by_idx[m_idx] = (dist, votes)

        if not best_by_idx:
            return []

        ranked = sorted(best_by_idx.items(), key=lambda kv: (kv[1][0], -kv[1][1]))[:limit]
        idx_list = [kv[0] for kv in ranked]
        dist_map = {kv[0]: kv[1][0] for kv in ranked}

        ph = ",".join("?" * len(idx_list))
        movie_rows = con.execute(
            f"""
            SELECT idx, id, title, display_title, year, vote_average, vote_count, runtime, poster_path, genres_json
            FROM movies
            WHERE idx IN ({ph})
            """,
            idx_list,
        ).fetchall()
        row_map = {int(r["idx"]): self._row_to_hit(r) for r in movie_rows}
        return [(row_map[i], dist_map[i]) for i in idx_list if i in row_map]

    def lexical_bm25_candidates(self, text: str, limit: int = 150) -> List[int]:
        """Fetch top BM25 lexical candidates scoped to keywords, credits & title for fast RRF fusion."""
        stopwords = {
            "the", "and", "for", "with", "from", "this", "that", "into", "over",
            "about", "under", "after", "before", "film", "movie", "story", "part",
            "are", "you", "who", "how", "what", "not", "but", "his", "her", "their",
        }
        tokens = tokenize_query(text, max_tokens=24)
        unique_tokens = [
            t for t in dict.fromkeys(tokens) if len(t) >= 3 and t not in stopwords
        ][:8]
        if not unique_tokens:
            return []

        if "credits_text" in self._fts_cols:
            match_expr = " OR ".join(
                f'keywords_text : "{tok}" OR credits_text : "{tok}" OR title : "{tok}"'
                for tok in unique_tokens
            )
        else:
            match_expr = " OR ".join(
                f'keywords_text : "{tok}" OR title : "{tok}"' for tok in unique_tokens
            )
        con = self._conn()
        try:
            rows = con.execute(
                """
                SELECT rowid
                FROM movies_lexical_fts
                WHERE movies_lexical_fts MATCH ?
                ORDER BY bm25(movies_lexical_fts)
                LIMIT ?
                """,
                (match_expr, limit),
            ).fetchall()
            return [int(r["rowid"]) for r in rows]
        except sqlite3.OperationalError:
            return []

    def fetch_rows_by_indices(self, indices: Sequence[int]) -> Dict[int, Dict[str, object]]:
        """Fetch full movie details for a small set of indices (preserving O(K) DB overhead)."""
        if not indices:
            return {}
        unique_idx = list(dict.fromkeys(int(i) for i in indices))
        placeholders = ",".join("?" * len(unique_idx))
        con = self._conn()
        rows = con.execute(
            f"""
            SELECT *
            FROM movies
            WHERE idx IN ({placeholders})
            """,
            unique_idx,
        ).fetchall()
        return {int(r["idx"]): self._hydrate_row(r) for r in rows}

    def fetch_by_tmdb_id(self, tmdb_id: int) -> Optional[Dict[str, object]]:
        con = self._conn()
        row = con.execute("SELECT * FROM movies WHERE id = ? LIMIT 1", (int(tmdb_id),)).fetchone()
        return self._hydrate_row(row) if row is not None else None

    def fetch_discovery_shelves(self) -> Dict[str, object]:
        """Build real catalog spotlight & curated discovery shelves for the homepage."""
        con = self._conn()
        spotlight_row = con.execute(
            """
            SELECT * FROM movies
            WHERE backdrop_path != '' AND poster_path != '' AND vote_count >= 5000 AND vote_average >= 7.8
            ORDER BY (bayesian_score * vote_count) DESC
            LIMIT 12
            """
        ).fetchall()

        essential_rows = con.execute(
            """
            SELECT * FROM movies
            WHERE poster_path != '' AND vote_count >= 5000
            ORDER BY bayesian_score DESC, vote_count DESC
            LIMIT 16
            """
        ).fetchall()

        hidden_gem_rows = con.execute(
            """
            SELECT * FROM movies
            WHERE poster_path != '' AND vote_count BETWEEN 150 AND 2500 AND vote_average >= 7.4
            ORDER BY bayesian_score DESC, vote_count DESC
            LIMIT 16
            """
        ).fetchall()

        world_cinema_rows = con.execute(
            """
            SELECT * FROM movies
            WHERE poster_path != '' AND original_language != 'en' AND vote_count >= 800 AND vote_average >= 7.3
            ORDER BY bayesian_score DESC, vote_count DESC
            LIMIT 16
            """
        ).fetchall()

        tight_picks_rows = con.execute(
            """
            SELECT * FROM movies
            WHERE poster_path != '' AND runtime BETWEEN 65 AND 95 AND vote_count >= 800 AND vote_average >= 7.0
            ORDER BY bayesian_score DESC, vote_count DESC
            LIMIT 16
            """
        ).fetchall()

        # Fallback for smaller smoke catalogs where thresholds are high
        if not essential_rows:
            essential_rows = con.execute(
                "SELECT * FROM movies ORDER BY vote_count DESC LIMIT 16"
            ).fetchall()
        if not spotlight_row:
            spotlight_row = essential_rows[:3]

        return {
            "spotlights": [self._hydrate_row(r) for r in spotlight_row],
            "shelves": [
                {
                    "id": "essential",
                    "title": "Essential Cinema",
                    "subtitle": "Critically enduring films with massive audience consensus",
                    "items": [self._hydrate_row(r) for r in essential_rows],
                },
                {
                    "id": "hidden-gems",
                    "title": "Hidden Gems",
                    "subtitle": "High-rated discoveries outside the mainstream blockbuster circuit",
                    "items": [self._hydrate_row(r) for r in hidden_gem_rows],
                },
                {
                    "id": "world-cinema",
                    "title": "World Cinema",
                    "subtitle": "Acclaimed international storytelling beyond English-language releases",
                    "items": [self._hydrate_row(r) for r in world_cinema_rows],
                },
                {
                    "id": "tight-picks",
                    "title": "Under 95 Minutes",
                    "subtitle": "Focused features you can finish tonight",
                    "items": [self._hydrate_row(r) for r in tight_picks_rows],
                },
            ],
        }

    @staticmethod
    def _parse_json_list(row: sqlite3.Row, col: str) -> List[str]:
        try:
            if col in row.keys():
                val = json.loads(row[col])
                return [str(x) for x in val if x] if isinstance(val, list) else []
        except (ValueError, TypeError):
            logger.debug("Malformed JSON list in column %s", col, exc_info=True)
        return []

    @classmethod
    def _hydrate_row(cls, row: sqlite3.Row) -> Dict[str, object]:
        genres = cls._parse_json_list(row, "genres_json")
        keywords = cls._parse_json_list(row, "keywords_json")
        spoken = cls._parse_json_list(row, "spoken_languages_json")
        directors = cls._parse_json_list(row, "directors_json")
        cast = cls._parse_json_list(row, "cast_json")
        companies = cls._parse_json_list(row, "companies_json")
        primary_co = str(row["primary_company"] or "")
        if not companies and primary_co:
            companies = [primary_co]

        overview = str(row["overview"] or "").strip()
        excerpt = overview[:195].rsplit(" ", 1)[0] + "..." if len(overview) > 195 else (overview or "Synopsis unavailable.")
        year = int(row["year"])
        title = str(row["title"])
        imdb_id = str(row["imdb_id"] or "").strip()

        return {
            "idx": int(row["idx"]),
            "id": int(row["id"]),
            "tmdb_id": int(row["id"]),
            "title": title,
            "original_title": str(row["original_title"] or ""),
            "display_title": str(row["display_title"]),
            "year": year if year > 0 else None,
            "release_date": str(year) if year > 0 else "Unknown",
            "runtime": int(row["runtime"]) if int(row["runtime"]) > 0 else None,
            "language": str(row["original_language"] or "").upper() or "N/A",
            "language_label": format_language_label(row["original_language"]),
            "spoken_languages": spoken,
            "production": primary_co or "Independent",
            "companies": companies,
            "directors": directors,
            "cast": cast,
            "genres": genres,
            "keywords": keywords,
            "rating_num": round(float(row["vote_average"]), 1),
            "rating": f"{float(row['vote_average']):.1f}/10" if float(row["vote_average"]) > 0 else "N/A",
            "bayesian_rating": round(float(row["bayesian_score"]), 2),
            "votes_num": int(row["vote_count"]),
            "votes": f"{int(row['vote_count']):,}",
            "budget": int(row["budget"]),
            "revenue": int(row["revenue"]),
            "tagline": str(row["tagline"] or ""),
            "overview": overview or "Synopsis unavailable.",
            "description": excerpt,
            "poster_url": sanitize_poster_path(row["poster_path"], size="w500"),
            "poster_thumb": sanitize_poster_path(row["poster_path"], size="w185"),
            "backdrop_url": sanitize_poster_path(row["backdrop_path"], size="w1280"),
            "imdb_id": imdb_id or None,
            "imdb_link": sanitize_imdb_url(imdb_id),
            "homepage": sanitize_homepage_url(row["homepage"]),
            "google_search": build_google_search_url(title, year),
        }

"""
Shared Unicode, punctuation, Roman-numeral, and spell-correction text helpers.
Used by both offline index builders (training/) and online search (recommender/).
"""

from __future__ import annotations

import hashlib
import re
import struct
import unicodedata
from typing import Dict, Iterable, List, Set

LANGUAGE_NAMES: Dict[str, str] = {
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
    "bn": "Bengali",
    "fa": "Persian",
    "he": "Hebrew",
    "uk": "Ukrainian",
    "el": "Greek",
    "cs": "Czech",
    "hu": "Hungarian",
    "ro": "Romanian",
    "vi": "Vietnamese",
}

_ROMAN_MAP = {
    "ii": "2",
    "iii": "3",
    "iv": "4",
    "vi": "6",
    "vii": "7",
    "viii": "8",
    "ix": "9",
    "xi": "11",
    "xii": "12",
}

_NON_ALNUM_RE = re.compile(r"[^\w\s]+", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")
_LEADING_ARTICLE_RE = re.compile(r"^(?:the|a|an)\s+", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-z0-9']+")


def normalize_text(value: object) -> str:
    """Fold Unicode accents, punctuation, and common Roman numerals for matching."""
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""

    # Decompose accented Latin characters while keeping non-Latin scripts (CJK, Cyrillic, etc.)
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    lowered = stripped.casefold()
    cleaned = _NON_ALNUM_RE.sub(" ", lowered).replace("_", " ")
    tokens = _WHITESPACE_RE.sub(" ", cleaned).strip().split()
    if not tokens:
        return ""

    normalized_tokens = [_ROMAN_MAP.get(tok, tok) for tok in tokens]
    return " ".join(normalized_tokens)


def strip_leading_article(normalized_text: str) -> str:
    """Strip leading English articles (the/a/an) if more text remains."""
    stripped = _LEADING_ARTICLE_RE.sub("", normalized_text).strip()
    return stripped if len(stripped) >= 2 else normalized_text


def compact_alnum(normalized_text: str) -> str:
    """Remove spaces for glued-word queries such as 'spiderman' -> 'spider man'."""
    return normalized_text.replace(" ", "")


def tokenize_query(value: object, max_tokens: int = 80) -> List[str]:
    """Extract lowercase alphanumeric tokens for free-text TF-IDF projection."""
    if value is None:
        return []
    decomposed = unicodedata.normalize("NFKD", str(value))
    ascii_folded = "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()
    return _TOKEN_RE.findall(ascii_folded)[:max_tokens]


def generate_sym_deletes(phrase: str, prefix_len: int = 11, max_distance: int = 2) -> Set[str]:
    """Generate Symmetric Delete keys over the bounded phrase prefix."""
    bounded = phrase[:prefix_len]
    if not bounded:
        return set()

    results: Set[str] = {bounded}
    frontier: Set[str] = {bounded}
    for _ in range(max_distance):
        next_frontier: Set[str] = set()
        for word in frontier:
            if len(word) > 2:
                for idx in range(len(word)):
                    next_frontier.add(word[:idx] + word[idx + 1 :])
        results.update(next_frontier)
        frontier = next_frontier
    return results


def hash_delete_key(key: str) -> int:
    """Stable signed 64-bit integer hash for compact SQLite B-Tree indexing."""
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return struct.unpack("<q", digest)[0]


def damerau_levenshtein(a: str, b: str, max_distance: int | None = None) -> int:
    """Compute Optimal String Alignment (Damerau-Levenshtein) edit distance."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if max_distance is not None and abs(la - lb) > max_distance:
        return max_distance + 1
    if la == 0:
        return lb
    if lb == 0:
        return la

    dp = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        dp[i][0] = i
    for j in range(lb + 1):
        dp[0][j] = j

    for i in range(1, la + 1):
        row_min = lb + 1
        ai = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            val = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
            if i > 1 and j > 1 and ai == b[j - 2] and a[i - 2] == b[j - 1]:
                transposition = dp[i - 2][j - 2] + cost
                if transposition < val:
                    val = transposition
            dp[i][j] = val
            if val < row_min:
                row_min = val
        if max_distance is not None and row_min > max_distance:
            return max_distance + 1

    return dp[la][lb]


def iter_title_variants(title: str, original_title: str = "") -> Iterable[str]:
    """Yield unique normalized variants of title and original_title for search indexing."""
    seen: Set[str] = set()
    for raw in (title, original_title):
        norm = normalize_text(raw)
        if not norm:
            continue
        for candidate in (norm, strip_leading_article(norm)):
            if candidate and candidate not in seen:
                seen.add(candidate)
                yield candidate

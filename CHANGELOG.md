# Changelog

All notable changes to CineMatch are documented in this file.

## [3.0.0] - 2026-12-15

### Added
- **Full 1.22M TMDB Catalog Pipeline (`training/train.py`):**
  - Scales from `113,152` to `1,217,864` clean Released non-adult titles (`1,075,678` semantic vectors) using **IVF (`1,024` clusters) + Product Quantization (`PQ M=64`, `74.3 MB`)** and columnar NumPy filter arrays (`catalog_arrays.npz`).
  - SafeSearch enforcement (`adult == False`), removing `139,317` adult CSV rows (`688` previously leaked into the active model).
  - TMDB ID deduplication and `(Year)` disambiguation preserving classic originals and remakes (*Beauty and the Beast (1991)*, *The Lion King (2019)*, *RoboCop (1987)*).
  - Utilized previously ignored dataset columns: `runtime`, `original_title`, `backdrop_path`, `spoken_languages`, `original_language`, `budget`, `revenue`, `homepage`, `tagline`, and `keywords`.
- **Disk-Backed Sub-Millisecond Search & Spellcheck (`search.db`):**
  - SQLite B-Tree prefix scans (`0.54 ms` P50), FTS5 `trigram` substring search, BM25 keyword index, and `int64`-hashed SymDelete + Damerau-Levenshtein `"Did you mean?"` typo recovery (`1.27 ms` P50).
  - Shared Unicode accent, punctuation, and Roman-numeral normalization (`training/text_norm.py`).
- **Industry-Grade Hybrid Ranking & Features:**
  - Dense PQ + Scoped BM25 **Reciprocal Rank Fusion (RRF)**, IMDb Bayesian rating, **Maximal Marginal Relevance (MMR)** diversity, franchise `stem_hash` anti-clumping, and **XAI Match Reason** badges.
  - Pickle-free **Free-Text Mood/Plot Search** (`mood_tfidf_vocab.json` + `mood_svd.npz`), **Multi-Film Blender** (2–5 seeds), interactive **Steering Chips**, slide-over **Detail Modal** & `/movies/<tmdb_id>/`, shareable `GET /recommendations/`, and `localStorage` **My List** watchlist & session taste shelf.
- **Versioned REST API (`/api/v1/`) & Release Distribution:**
  - Added DRF `/api/v1/search/`, `/api/v1/recommendations/`, `/api/v1/movies/<id>/`, `/api/v1/discover/`, `/api/v1/taste-recommendations/` with input serializers and rate throttling.
  - Added `training/fetch_catalog.py` for SHA-256 verified GitHub Release catalog packaging & Render build-time fetching (`render.yaml`).
- **Testing, CI & Security Documentation:**
  - Added 21 automated tests in `recommender/tests.py`, offline evaluation harness (`training/evaluate.py`), GitHub Actions CI (`.github/workflows/ci.yml`), `SECURITY.md`, and `.env.example`.

### Changed
- **SOLID Backend Refactor:** Replaced monolithic `recommender/engine.py` and unlocked global state in `recommender/views.py` with `domain/`, `repositories/`, `ranking/`, and thread-safe `services/registry.py` (`EngineRegistry` with `RLock`).
- **Netflix-Inspired Dark Cinema UI:** Redesigned `base.html`, `index.html`, `result.html`, `detail.html`, `error.html`, `static/css/app.css`, and `static/js/app.js` with a widescreen `16:9` spotlight hero, horizontal discovery rails, upgraded `2:3` poster cards, keyboard-accessible combobox, and non-reloading warmup status.
- **Asset Optimization:** Reduced `static/logo1.png` from `7.16 MB` to `69 KB` and `static/logo.ico` from `242 KB` to `766 B`.

### Security
- Eliminated Python `pickle` deserialization at runtime (`allow_pickle=False` + SHA-256 `manifest.json` + TarSlip-safe extraction).
- Fixed DOM XSS sink in `static/js/app.js` (`innerHTML` -> `textContent`), removed inline `style`/`onclick` handlers, validated `poster_path`/`imdb_id`/`homepage`, and URL-encoded `google_search` links.
- Hardened `movie_recommendation/settings.py`: `DEBUG` defaults to `False`, fail-closed `SECRET_KEY` check, `SECURE_PROXY_SSL_HEADER`, HSTS + preload, strict `Content-Security-Policy` & `Permissions-Policy` middleware (`movie_recommendation/middleware.py`), sanitized health/error payloads, and DRF rate limiting.

### Removed
- Removed unused `static/header1.png` (`6.97 MB`), accidentally committed `recommender/Project.code-workspace`, unused `fastparquet` from `requirements.txt`, and legacy `.pkl` artifacts from Git tracking.

---

## [2.0.0] - 2024-12-05
- Initial TF-IDF + SVD `float16` embedding refactor and background model loading for `113,152` movies.

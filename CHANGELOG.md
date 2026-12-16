# Changelog

All notable changes to CineMatch are documented in this file.

## [3.2.1] - 2026-12-16

### Changed & Cleaned
- **Codebase Modularity & Memory Hygiene:**
  - Dropped unused raw NumPy copies (`bayesian_scores`, `popularity`, `decades`, duplicate 1D `company_ids`, `anim_genre_bit`) and dead `company_id_from_name()` from `CatalogStore` (`recommender/repositories/catalog_store.py`), saving ~`22 MB` of runtime heap on the `1.22M` catalog.
  - Deduplicated canonical `LANGUAGE_NAMES` (`training/text_norm.py`) and streaming `sha256_file` (`training/fetch_catalog.py`) across runtime and offline training modules, and cleaned silent exception handlers (`recommender/repositories/sqlite_search.py`), unused imports (`training/evaluate.py`, `training/fetch_catalog.py`), unused `HybridScorer.build_query_vector`, dead `recommender/admin.py`, unused `static/logo1.png` + `.brand__img`/`.star-accent` CSS rules, and redundant static URL mount (`movie_recommendation/urls.py`).
  - Decomposed `HybridScorer.retrieve_candidates`, `MultiStageReranker.rerank_and_diversify`, `RecommendationService.recommend`, and `MovieRecommenderTrainer.vectorize_and_compress` into single-purpose helpers without altering `schema_version: 4` catalog artifacts.
  - Aligned CLI flag documentation (`README.md`, `docs/TRAINING_GUIDE.md`, `docs/PROJECT_GUIDE.md`) with `training/train.py` (`--credits-db`, `--encoder bge|svd`, `--core-int8-n`).

---

## [3.2.0] - 2026-12-16

### Changed & Added
- **Streaming-Grade UX & Visual Redesign:**
  - Switched typography from `Plus Jakarta Sans` + `JetBrains Mono` to **`Inter`** (tabular numerals across scores/years/votes) and **`Instrument Serif`** (italic cinema quotes), removing developer monospace styling across movie cards and discovery rails.
  - Upgraded the homepage hero to a **centered search console** beneath a **12-film rotating Catalog Spotlight** (dual-layer crossfading backdrops with prev/next controls) and rotating cinema headlines + iconic quotes.
  - Added a seed **`2:3` poster frame**, **full seed synopsis/tagline**, and brighter ambient backdrop to the results header while removing user-facing `computed in X ms` latency noise.
  - Moved `% Match`, `#Rank`, and `★ Rating` off `2:3` posters into a dedicated card score header (leaving poster artwork 100% unobstructed), replaced green highlighted boxes with restrained neutral `.reason-tag` chips, added **inline `Read More` / `Show Less` full-synopsis toggles** directly on every card, and standardized word casing (`Hidden Gems`, `Pure Semantic Match`, full language names, Title-cased theme tags).
- **`Show More` Pagination (Up to 30 Films) & Repeat-Visit UX:**
  - Added prefix-consistent `offset` pagination (`offset=0&count=15` -> `offset=15&count=15` up to 30 films) across `QuerySpec`, `RecommendationQuerySerializer`, `RecommendationService`, and the **Show More Recommendations** button.
  - Added **`Surprise Me`** roulette, **`Jump Back In`** (`localStorage` recent explorations strip), **1-click Tonight's Vibes** shortcuts, `/` search keyboard shortcut, non-intrusive toast notifications, `.gitattributes` LF manifest hardening (`c2648c2`), and grew automated tests in `recommender/tests.py` to `27`.

---

## [3.1.0] - 2026-12-15

### Added
- **Offline Neural Semantic Embeddings & IMDb Credits (`training/train.py`, `training/fetch_imdb_credits.py`):**
  - Upgraded full-catalog semantic vectors from TF-IDF+SVD to GPU-encoded `BAAI/bge-small-en-v1.5` (`384-d`) across `1,106,788` films (`1,217,864` total Released non-adult titles, `schema_version: 4`).
  - Added offline IMDb public TSV enrichment pipeline (`data/imdb/imdb_credits.sqlite`, `607,488` film records), hydrating `595,921` directors and top-3 lead cast into `search.db` and `2,000/2,000` in `training/models_smoke`.
  - Retained up to 3 production companies per film (`company_ids_mat`), preserving co-studios such as *Syncopy*, *Pixar*, and *Marvel Studios*.
- **Tier-1 Exact Core, Credibility-Sampled IVF-PQ & Distilled Mood Projector:**
  - Exported a `60,000 x 384` `mmap` INT8 core (`core_embeddings_int8.npy`, `22.0 MB`) for zero IVF cluster misses across popular cinema, backed by credibility-weighted `IVF-1024 + PQ-64` (`74.3 MB`) on the long tail.
  - Added a CUDA Conjugate Gradient Ridge **Mood Projector** (`mood_proj.npz`, `24.3 MB`) mapping sparse TF-IDF/character mood queries directly into BGE-small space in pure NumPy (zero PyTorch in production).
- **Credibility, Format & Dual-Affinity Ranking Upgrades:**
  - Removed genre self-bigrams and meta-keyword soup pollution (`META_KEYWORD_STOPLIST`).
  - Implemented dual-affinity multi-seed scoring (`0.55 * mean + 0.45 * min`), log-vote credibility damping, dynamic `>= 50` vote floor, short-film / Documentary / TV-Movie format guards, unrequested low-vote Horror harmony guard, per-director cap (`max_per_director=3`), and IMDb director/cast/co-studio XAI badges.
  - Added a **Golden Relevance Suite** (`9/9` HitRate@10, `0/90` low-vote leakage, `0/90` format mismatches) in `training/evaluate.py` and grew `recommender/tests.py` to `26` automated tests.
- **Release & Media Refresh (`v3.1.0-catalog`):**
  - Published `cinematch-catalog-v3.1.tar.gz` (`732.7 MB`, SHA-256 verified) on GitHub Releases and split training-only dependencies into `requirements-train.txt`.
  - Replaced outdated v1/v2 documentation screenshots, generated v3.1 `Architecture.png` (`145.7 KB`) and `assets/demo.gif` (`0.78 MB`), and updated all project guides.

### Fixed
- **Render Gunicorn Pre-Fork 503 Timeout (`gunicorn.conf.py`, `render.yaml`, `Procfile`):**
  - Replaced pre-fork daemon thread preload and unconstrained OpenBLAS arenas (`497.3 MB` memory spike + dead worker threads across `os.fork()`) with `OPENBLAS_NUM_THREADS=1` / `OMP_NUM_THREADS=1` and `post_worker_init` loading inside each forked worker (`166.6 MB` WS / `154.2 MB` commit on boot).

---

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

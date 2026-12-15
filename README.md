<div align="center">
  <img src="./assets/images-for-readme/Logo.png" alt="CineMatch Logo" width="120" />

  # CineMatch: Cinema Discovery & Recommendation Engine
  **A production-hardened, scalable film discovery platform serving 1,217,864+ TMDB movies with sub-millisecond autocomplete, typo recovery, mood search, and hybrid vector ranking.**

  <p align="center">
    <a href="https://github.com/ayush05-24/CineMatch_Movie_Recommendation/stargazers"><img src="https://img.shields.io/github/stars/ayush05-24/CineMatch_Movie_Recommendation?style=for-the-badge&color=e50914&logo=github" alt="Stars" /></a>
    <a href="https://github.com/ayush05-24/CineMatch_Movie_Recommendation/network/members"><img src="https://img.shields.io/github/forks/ayush05-24/CineMatch_Movie_Recommendation?style=for-the-badge&color=e50914&logo=github" alt="Forks" /></a>
    <a href="https://github.com/ayush05-24/CineMatch_Movie_Recommendation/issues"><img src="https://img.shields.io/github/issues/ayush05-24/CineMatch_Movie_Recommendation?style=for-the-badge&color=e50914&logo=github" alt="Issues" /></a>
    <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge&color=007EC6" alt="License" /></a>
    <a href="https://www.djangoproject.com/"><img src="https://img.shields.io/badge/Django-6.0.4-092E20?style=for-the-badge&logo=django" alt="Django" /></a>
    <a href="https://scikit-learn.org/"><img src="https://img.shields.io/badge/scikit--learn-1.8-F7931E?style=for-the-badge&logo=scikit-learn" alt="Scikit-Learn" /></a>
  </p>
</div>

---

## Overview

**CineMatch v3** transforms the full **1.4M-row TMDB movie dataset** into an industry-grade discovery engine capable of running smoothly inside a **512 MB RAM PaaS container** (such as Render's Free Tier) while delivering sub-millisecond autocomplete and fast hybrid recommendations across **1,217,864 clean Released non-adult titles** (`1,075,678` semantic vectors).

Instead of loading giant `n x n` similarity matrices or unsafe `pickle` blobs into Python RAM, CineMatch uses:
1. **IVF + Product Quantization (`PQ M=64`)**: Compresses `384`-dimensional SVD embeddings for `1.22M` titles into `74.3 MB` (`~255 MB` steady process RSS), paired with `1,024` IVF coarse clusters and vectorized NumPy bitwise/numeric filtering.
2. **Disk-Backed SQLite Search & Spellcheck (`search.db`)**: Combines B-Tree prefix scans (`0.54 ms` P50), FTS5 `trigram` substring indexing, BM25 lexical fusion, and an `int64`-hashed **SymDelete + Damerau-Levenshtein** `"Did you mean?"` engine (`1.27 ms` P50).
3. **Hybrid Multi-Stage Ranking & Explainability**: Fuses Dense PQ Vectors + Scoped BM25 Lexical scores via **Reciprocal Rank Fusion (RRF)**, IMDb Bayesian quality weighting, **Maximal Marginal Relevance (MMR)** diversity, franchise anti-clumping, and human-readable **XAI match reasons**.
4. **Netflix-Inspired Screening Room UI**: Full-bleed `16:9` widescreen backdrop spotlight, `2:3` poster cards, **By Film / Blend Films / By Mood or Plot** search console, live session **My List** watchlist & taste shelf, steering chips, and shareable `GET` URLs.

---

## Key Features

### Discovery & Recommendation Engine
- **Full 1.22M Catalog Coverage:** `1,217,864` clean Released non-adult films (`139,317` adult titles filtered out by SafeSearch default) with TMDB ID routing and `(Year)` remake disambiguation (*Beauty and the Beast (1991)* vs *(2017)*, *RoboCop (1987)* vs *(2014)*).
- **Sub-Millisecond Autocomplete & `"Did You Mean?"`:** Handles typos (`incepton` -> *Inception*), transpositions (`avengres` -> *The Avengers*), article omissions (`shawshnk redemption` -> *The Shawshank Redemption*), accented/international titles (`Amélie`, `WALL·E`), and original titles.
- **Three Search Modes:**
  - **By Film:** Instant poster-thumbnail combobox + similarity & XAI match reasoning.
  - **Blend 2–5 Films:** Combines normalized embeddings of multiple favorite films.
  - **By Mood or Plot:** Projects natural-language prompts (e.g., *"rainy 90s neo-noir detective thriller"*) into the 384-d SVD space using pickle-free JSON/NumPy weights.
- **Interactive Steering & Filters:** Filter by genre (`uint32` bitmask), release year range, runtime, language, minimum rating, studio exclusion, and discovery presets (*Balanced*, *Hidden Gems*, *Critically Acclaimed*, *Pure Match*).
- **Zero-Auth Personalization:** Client-side `localStorage` **My List** watchlist drawer, `"Hide"` negative feedback steering (`dislike_ids`), `"Picked For Your Session"` dynamic rail, and JSON export.

### Engineering & Security
- **SOLID Modular Monolith:** Clean separation across `domain/`, `repositories/`, `search/`, `ranking/`, `services/`, `api/` (DRF v1), and `web/` views.
- **Zero `pickle` Deserialization:** All runtime and mood-projection artifacts use `allow_pickle=False` NumPy, JSON, and SQLite verified via SHA-256 checksums in `manifest.json`.
- **OWASP-Hardened:** Fail-closed `DEBUG=False` / `SECRET_KEY` validation, strict `Content-Security-Policy` (no `'unsafe-inline'`), `Permissions-Policy`, `SECURE_PROXY_SSL_HEADER`, HSTS + preload, DRF rate throttling, sanitized error responses, and XSS-safe DOM manipulation.

---

## Measured Benchmarks (Full `1,217,864`-Movie Catalog)

| Metric | Measured Result |
|---|---|
| **Catalog Size** | `1,217,864` Released non-adult films (`1,075,678` semantic) |
| **Engine Cold Boot** | `256.9 ms` (`~133.4 MB` initial RSS; `~255.3 MB` steady RSS) |
| **Autocomplete Latency (P50 / Max)** | `0.54 ms` / `2.11 ms` |
| **Spellcheck `"Did You Mean?"` (P50 / Accuracy)** | `1.27 ms` / `7/7` (`100%` canonical suite) |
| **Recommendations + RRF + MMR (P50 / Max)** | `123.95 ms` / `232.25 ms` |
| **Homepage Discovery Shelves (Cold)** | `24.0 ms` |
| **Automated Test Suite** | `21/21` passing (`0.357s` against `models_smoke`) |

---

## Architecture & Folder Structure

```text
Movie-Recommendation-System/
├── .github/workflows/ci.yml      # GitHub Actions CI (checks, tests, collectstatic)
├── movie_recommendation/         # Django core settings, URLs, CSP/security middleware
├── recommender/
│   ├── domain/                   # QuerySpec, SearchHit, strict URL/input sanitization
│   ├── repositories/             # CatalogStore (NumPy/PQ/IVF) & SqliteSearchRepository (FTS5/SymDelete)
│   ├── ranking/                  # HybridScorer (PQ+IVF+BM25 RRF) & MultiStageReranker (Bayesian+MMR+XAI)
│   ├── services/                 # Thread-safe EngineRegistry & RecommendationService (caching)
│   ├── api/                      # DRF /api/v1/ serializers, throttled APIViews, URLs
│   ├── templates/recommender/    # Cinema dark UI (base, index, result, detail, error)
│   ├── views.py                  # SSR views (/, /recommendations/, /movies/<id>/, legacy API)
│   └── tests.py                  # Unit, integration, API, rate-limit, and security tests
├── static/                       # Optimized icons (<70 KB), CSS, CSP-safe vanilla JS
├── training/
│   ├── text_norm.py              # Shared Unicode, Roman numeral, Damerau-Levenshtein & SymDelete helpers
│   ├── train.py                  # Pickle-free pipeline (smoke / medium / full profiles)
│   ├── fetch_catalog.py          # GitHub Release fetcher, TarSlip-safe extractor, SHA-256 verifier
│   ├── evaluate.py               # Offline latency, remake, spellcheck & diversity benchmark harness
│   ├── infer.py                  # CLI inference utility
│   └── models_smoke/             # Compact 2,000-movie v3 bundle tracked in Git for CI & tests
├── render.yaml                   # Render blueprint (auto-fetches Release bundle in buildCommand)
├── Procfile                      # Gunicorn 1-worker 4-thread config
├── SECURITY.md                   # Security policy & controls overview
└── requirements.txt              # Pinned runtime dependencies
```

---

## Local Setup & Running

### 1. Install Dependencies
Requires Python `3.11+` (`3.13.9` tested).

```powershell
git clone https://github.com/ayush05-24/CineMatch_Movie_Recommendation.git
cd CineMatch_Movie_Recommendation
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

### 2. Provision the Catalog Model
- **Quick local test (already tracked in Git):** Set `MODEL_DIR=./training/models_smoke` in `.env` (or leave unset if you build/fetch `training/models`).
- **Full `1.22M` catalog from TMDB CSV:** Place `TMDB_movie_dataset_v11.csv` inside `./data/` and run:
  ```powershell
  python training\train.py --data .\data\TMDB_movie_dataset_v11.csv --output-dir .\training\models --profile full
  ```
- **Or fetch a packaged GitHub Release bundle:**
  ```powershell
  python training\fetch_catalog.py fetch --target-dir .\training\models --bundle-url "<RELEASE_TAR_GZ_URL>"
  ```

### 3. Run Server, CLI, Evaluation & Tests
```powershell
# Migrate & start local dev server (ensure DEBUG=True in .env for local HTTP)
python manage.py migrate
python manage.py runserver

# CLI recommendation & mood query
python training\infer.py --model-dir .\training\models --movie "Inception" --count 5
python training\infer.py --model-dir .\training\models --mood "dream heist space travel" --count 5

# Run automated test suite & offline benchmark
python manage.py test --verbosity=2
python training\evaluate.py --model-dir .\training\models
```

---

## GitHub + Render Deployment (Method A — Release Bundle)

GitHub enforces a strict `100 MB` limit on standard Git pushes, while Render Free Tier provides `512 MB` RAM and `16 GB` build disk. CineMatch handles the full `1.22M` catalog cleanly via **GitHub Releases**:

1. Build and package the full catalog locally:
   ```powershell
   python training\fetch_catalog.py package --model-dir .\training\models --output .\dist\cinematch-catalog-v3.tar.gz
   ```
2. Publish `dist/cinematch-catalog-v3.tar.gz` as a Release asset tagged `v3.0.0-catalog` on GitHub (`https://github.com/ayush05-24/CineMatch_Movie_Recommendation/releases`).
3. Deploy via [render.yaml](render.yaml). During `buildCommand`, `training/fetch_catalog.py fetch` automatically downloads the Release tarball, verifies SHA-256 checksums (`CATALOG_BUNDLE_SHA256` + `manifest.json`), and unpacks it into `./training/models` (falling back cleanly to `./training/models_smoke` if no Release URL is reachable).

---

## API Reference

### Versioned REST API (`/api/v1/`, DRF + Rate Throttled)
| Endpoint | Method | Description |
|---|---|---|
| `/api/v1/search/?q={query}&limit=12` | `GET` | Autocomplete items (poster thumb, year, rating) + `"did_you_mean"` corrections |
| `/api/v1/recommendations/` | `GET`, `POST` | Full query params: `movie`, `movie_id`, `blend_ids`, `mood`, `min_year`, `max_year`, `min_rating`, `min_runtime`, `max_runtime`, `genres`, `language`, `exclude_same_company`, `exclude_ids`, `dislike_ids`, `mode`, `diversity`, `count` |
| `/api/v1/movies/{tmdb_id}/` | `GET` | Hydrated movie metadata + top 6 similar films |
| `/api/v1/discover/` | `GET` | Spotlight backdrops, curated shelves, and filter vocabularies |
| `/api/v1/taste-recommendations/` | `GET`, `POST` | Session recommendations computed from Watchlist `blend_ids` & `dislike_ids` |

### Backward-Compatible Endpoints
- `GET /api/health/` — Readiness status (`200` healthy / `503` warming up or error)
- `GET /api/model-status/` — Background loader progress (`0–100`)
- `GET /api/search/?q={query}` — Legacy `"movies"` title array plus enriched `"items"` and `"did_you_mean"`

---

## Documentation & License

- [Documentation Index](docs/README.md) · [Project Guide](docs/PROJECT_GUIDE.md) · [Workflow](docs/PROJECT_WORKFLOW.md) · [Training Guide](docs/TRAINING_GUIDE.md) · [Security Policy](SECURITY.md) · [Changelog](CHANGELOG.md)
- Distributed under the MIT License ([LICENSE](LICENSE)).

**Author:** Ayush Ranjan · [GitHub](https://github.com/ayush05-24) · [LinkedIn](https://www.linkedin.com/in/ayush-ranjan-839858253) · `ayushranjan014@gmail.com`

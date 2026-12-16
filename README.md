<div align="center">
  <img src="./assets/images-for-readme/Logo.png" alt="CineMatch Logo" width="120" />

  # CineMatch: AI-Powered Movie Recommender
  **A scalable, neural-semantic content recommendation engine engineered for production environments.**

  <p align="center">
    <a href="https://github.com/ayush05-24/CineMatch_Movie_Recommendation/stargazers"><img src="https://img.shields.io/github/stars/ayush05-24/CineMatch_Movie_Recommendation?style=for-the-badge&color=007EC6&logo=github" alt="Stars" /></a>
    <a href="https://github.com/ayush05-24/CineMatch_Movie_Recommendation/network/members"><img src="https://img.shields.io/github/forks/ayush05-24/CineMatch_Movie_Recommendation?style=for-the-badge&color=007EC6&logo=github" alt="Forks" /></a>
    <a href="https://github.com/ayush05-24/CineMatch_Movie_Recommendation/issues"><img src="https://img.shields.io/github/issues/ayush05-24/CineMatch_Movie_Recommendation?style=for-the-badge&color=007EC6&logo=github" alt="Issues" /></a>
    <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge&color=007EC6" alt="License" /></a>
    <a href="https://www.djangoproject.com/"><img src="https://img.shields.io/badge/Django-6.0.4-092E20?style=for-the-badge&logo=django" alt="Django" /></a>
    <a href="https://huggingface.co/BAAI/bge-small-en-v1.5"><img src="https://img.shields.io/badge/Embeddings-BGE--small--384d-E50914?style=for-the-badge" alt="BGE Embeddings" /></a>
    <a href="https://scikit-learn.org/"><img src="https://img.shields.io/badge/scikit--learn-1.8.0-F7931E?style=for-the-badge&logo=scikit-learn" alt="Scikit-Learn" /></a>
  </p>
</div>

---

## 3. Overview

**CineMatch** is a production-grade neural-semantic movie recommendation system built to solve both the **scalability bottleneck** and **lexical relevance traps** of traditional TF-IDF / `n x n` similarity matrices across the full **1.4M-row TMDB dataset**.

CineMatch v3.1 pairs **offline GPU-encoded `BAAI/bge-small-en-v1.5` (384-d) Transformer embeddings** and **IMDb public director/cast credits** (`595,921` credited directors) with a **pickle-free mmap + SQLite serving engine** covering **1,217,864 clean Released non-adult titles** (`1,106,788` neural vectors). A **Tier-1 exact INT8 core (`60,000` top films, `22.0 MB` mmap)** eliminates cluster misses on popular cinema, while **Tier-2 credibility-sampled `IVF-1024 + PQ-64` (`74.3 MB`)**, a **CUDA-distilled pure-NumPy Mood Projector** (`0` PyTorch at runtime), and a **disk-backed SQLite B-Tree + FTS5 + `int64` SymDelete** engine deliver `0.5 ms` autocomplete and `164 ms` P50 recommendations well inside Render's `512 MB` RAM limit (`~154–222 MB` commit memory).

### Real-World Use Cases
- **Streaming Platforms**: Neural-semantic, mood-based, and dual-affinity multi-seed recommendations enriched with director, lead cast, and studio context.
- **Entertainment Portals**: Sub-millisecond typo-tolerant autocomplete across `1.22M+` international and classic films (`Title (Year)` disambiguated), searchable by title, director, actor, or plot.
- **Data & Systems Engineering**: A practical blueprint for distilling Transformer embeddings, Tier-1/Tier-2 ANN search, credibility/format gating, MMR diversity, and XAI explainability into a `512 MB` RAM cloud container.

---

## 4. Live Demo

- **Deployment Blueprint**: Automated Render Blueprint ([render.yaml](render.yaml)) fetching pre-verified `v3.1.0-catalog` artifacts at build time
- **Demo Walkthrough**:

  ![Demo Video Preview](assets/demo.gif)
- **API Endpoints**: `http://localhost:8000/api/health/` & `http://localhost:8000/api/v1/discover/` (Local)

---

## 5. Screenshots / Preview

<div align="center">
  <img src="./assets/images-for-readme/Header.png" alt="CineMatch Dark Screening Room Hero Preview" width="100%" style="border-radius: 8px; margin-bottom: 15px;" />
  <p><i>Streaming-grade hero featuring a rotating 12-film Catalog Spotlight backdrop, rotating cinema quotes, centered multi-mode search console, Surprise Me roulette, and Tonight's Vibes shortcuts.</i></p>
</div>

<details>
<summary><b>Click to view more screenshots (Autocomplete, Results, Detail Modal & Mood Search)</b></summary>
<br>

### Typo-Tolerant Autocomplete & `"Did You Mean?"`
<img src="./assets/images-for-readme/autocomplete.png" alt="Autocomplete and Did You Mean Preview" width="100%" style="border-radius: 8px; margin-bottom: 15px;" />

### Hybrid Recommendations & XAI Match Badges
<img src="./assets/images-for-readme/results.png" alt="Results Page Preview with Director, Genre, Theme & Studio Badges" width="100%" style="border-radius: 8px; margin-bottom: 15px;" />

### Film Details Modal (IMDb Director & Lead Cast Credits)
<img src="./assets/images-for-readme/detail.png" alt="Film Details Modal showing Director and Cast Credits" width="100%" style="border-radius: 8px; margin-bottom: 15px;" />

### Natural-Language Mood & Plot Discovery
<img src="./assets/images-for-readme/mood.png" alt="Natural-Language Mood Search Results" width="100%" style="border-radius: 8px; margin-bottom: 15px;" />

</details>

---

## 6. Features

### Core Features
- **Sub-Millisecond Autocomplete & `"Did You Mean?"`**: Disk-backed SQLite B-Tree prefix (`0.50 ms` P50), FTS5 trigram substring, and `int64`-hashed SymDelete + Damerau-Levenshtein spellcheck (`1.00 ms` P50, `7/7` suite hits) resolve typos (`incepton`), transpositions (`avengres`), missing articles (`shawshnk redemption`), accents (`Amélie`, `WALL·E`), international `original_title`s, and director/cast credits across `1,217,864` titles.
- **Three Discovery Modes**: Search **By Film**, **Blend 2–5 Films** using Dual-Affinity bridge scoring (`0.55 × mean + 0.45 × min`), or explore **By Mood or Plot** via a **CUDA-distilled pure-NumPy Ridge Mood Projector** (`mood_tfidf_vocab.json` + `mood_proj.npz`, zero PyTorch needed at runtime).
- **IMDb Credits & Multi-Studio Enrichment**: Joins `607,488` IMDb public TSV records offline to populate `595,921` directors and lead cast alongside top-3 production companies (preserving co-studios like *Syncopy*, *Pixar*, and *Marvel Studios*).
- **Tier-1 Exact Core + Tier-2 IVF-PQ + Credibility/Format Ranking**: Combines an exact memory-mapped INT8 core (`60,000` top films, zero IVF misses) with credibility-sampled `IVF-1024 + PQ-64` and scoped BM25 RRF; suppresses low-vote `0`-vote stub/short/documentary/TV-movie mismatches (`9/9` Golden Relevance HitRate@10, `0/90` low-vote leakage), enforces **MMR** diversity (`0.3515` avg ILD), caps same-director repetition (`<= 3`), and explains every card with director, cast, studio, and theme XAI badges.

### Advanced Features
- **Streaming-Grade Cinema UI & Rotating Spotlight**: `Inter` + `Instrument Serif` typography (zero monospace clutter), 12-film crossfading hero spotlight with manual prev/next controls, rotating cinema quotes, centered search console, **seed poster + full synopsis header**, clean unobstructed `2:3` posters (with `#Rank · Match % · ★ Rating` in card headers), neutral editorial match chips, inline **`Read More` full-description toggles**, **`Show More` pagination up to 30 films**, collapsible filters, Film Details Modal, and shareable `/recommendations/` + `/movies/<tmdb_id>/` links.
- **High-Retention Session Personalization**: **Surprise Me** roulette, **Jump Back In** recent search history, 1-click **Tonight's Vibes**, `localStorage` **My List** drawer, `"Hide"` negative feedback steering, dynamic `"Picked For Your Session"` rail, `/` keyboard shortcut, toast feedback, and JSON export.
- **Fork-Safe Gunicorn Startup**: `gunicorn.conf.py` pre-initializes OpenBLAS thread limits (`OPENBLAS_NUM_THREADS=1`) and loads the engine inside `post_worker_init` after fork, preventing worker-thread loss and memory ballooning on Render.

### Developer Features
- **SOLID Modular Architecture**: Separated into `domain/`, `repositories/`, `ranking/`, `services/`, `api/` (DRF v1), and `web/` views with zero `pickle` deserialization (`allow_pickle=False` + SHA-256 `manifest.json`).
- **Offline Evaluation & CI Harness**: `training/evaluate.py` benchmarks latency, remake preservation (`6/6`), spellcheck hit-rate (`7/7`), Golden Relevance (`9/9`), and Intra-List Diversity; GitHub Actions CI verifies manifest checksums, deploy checks, `27` automated tests, and `collectstatic`.

---

## 7. Tech Stack

| Category | Technology |
|---|---|
| **Frontend** | HTML5, Vanilla CSS3 (Netflix Dark Screening Room), Vanilla JS (CSP-safe, zero build step) |
| **Backend** | Python 3.11+ (`3.13.9` tested), Django 6.0.4, Django REST Framework 3.16.1, Gunicorn 23.0 |
| **Offline Neural ML** | `BAAI/bge-small-en-v1.5` (`transformers`, PyTorch CUDA), CUDA Conjugate Gradient Ridge Mood Distiller, IMDb Public TSV Credits |
| **Runtime Inference** | NumPy 2.3.5 (`mmap` Tier-1 INT8 core + `IVF-1024`/`PQ-64` + Distilled `mood_proj.npz`), Scikit-Learn 1.8, Pandas (zero PyTorch in prod) |
| **Data Storage** | SQLite 3 (Django sessions + `search.db` B-Tree / FTS5 / SymDelete / IMDb credits), `.npz` & `.npy` (`allow_pickle=False`) |
| **Tools & Security** | NLTK (Snowball Stemming), WhiteNoise (Brotli), `django-cors-headers`, `django-redis` (optional), `python-decouple` |

---

## 8. Architecture

CineMatch uses a **SOLID modular monolith** separating heavy GPU neural encoding offline from a fast, zero-PyTorch, `mmap`-backed Django/DRF runtime.

<div align="center">
  <img src="./assets/images-for-readme/Architecture.png" alt="CineMatch v3.1 System Architecture Diagram" width="100%" style="border-radius: 8px; margin-bottom: 15px;" />
  <p><i>End-to-end v3.1 pipeline: Offline BGE-small GPU encoding + IMDb enrichment &rarr; SHA-256 pickle-free bundle &rarr; Fork-safe Gunicorn / Django runtime.</i></p>
</div>

### System Flow
1. **Offline Data & IMDb Enrichment**: `training/fetch_imdb_credits.py` builds `data/imdb/imdb_credits.sqlite` (`607,488` titles), and `training/train.py` joins directors/lead cast onto the `1.41M`-row TMDB CSV (`adult=False`, `status=Released`), deduplicating `1,217,864` titles while preserving remakes with `(Year)`.
2. **Neural Encoding & Quantization**: Encodes `1,106,788` films with `BAAI/bge-small-en-v1.5` (384-d on GPU), exports a **`60,000`-title Tier-1 exact INT8 core (`22.0 MB` mmap)**, trains credibility-sampled **`IVF-1024 + PQ-64` (`74.3 MB` mmap)** on the tail, distills sparse mood queries into `mood_proj.npz` via CUDA Conjugate Gradient, and compiles `search.db` + `manifest.json` (`schema_version: 4`).
3. **Fork-Safe Boot (`gunicorn.conf.py`)**: Pins single-thread BLAS before fork and initializes `EngineRegistry` inside `post_worker_init` (`~304 ms` boot, `166.6 MB` WS / `154.2 MB` commit memory).
4. **Search & Typo Recovery**: `/api/v1/search/` runs SQLite B-Tree prefix (`0.50 ms` P50) + `int64` SymDelete `"Did you mean?"` (`1.00 ms` P50) + FTS5 trigram substring & IMDb credit matches.
5. **Two-Tier Hybrid Ranking & XAI**: `/recommendations/` applies `uint32` genre/format masks -> Tier-1 exact INT8 scan + Tier-2 IVF-PQ LUT + scoped BM25 RRF (with dual-affinity blend aggregation) -> log-vote credibility damping, documentary/short/TV-movie gating, MMR (`0.3515` ILD), per-director caps, and director/cast/studio XAI pills (`164.09 ms` P50 across 1.22M).

```mermaid
graph TD
    A["TMDB CSV (1.41M) + IMDb Credits (607K)"] -->|ID Dedup, SafeSearch & Enrich| B("BAAI/bge-small-en-v1.5 384-d + CUDA Ridge Distiller")
    B -->|Tier-1 INT8 Core 60K + IVF-1024 PQ-64| C[("core_embeddings_int8, pq_codes & mood_proj.npz")]
    A -->|B-Tree, FTS5, Credits & SymDelete| D[("Disk-Backed search.db")]

    C -.->|"GitHub Release v3.1.0 + mmap + post_worker_init"| E["Gunicorn + Django/DRF Monolith"]
    D -.->|"Zero-Heap Page Cache Lookups"| E
    E -->|"B-Tree / SymDelete / FTS5"| F["Autocomplete & Did You Mean?"]
    E -->|"Bitmask + Exact Core/PQ + Credibility & Format Gating + MMR"| G["Top-K Recommendations + XAI"]
    G -->|Render| H["Netflix-Inspired Cinema UI"]
```

---

## 9. Folder Structure

```text
CineMatch/
├── .github/workflows/ci.yml      # GitHub Actions CI (deploy check, tests, collectstatic)
├── docs/                         # Technical, workflow, creation, and training guides
├── movie_recommendation/         # Django settings, URLs, WSGI/ASGI, CSP & security middleware
├── recommender/                  # SOLID Django App
│   ├── api/                      # DRF /api/v1/ serializers, throttled views, URLs
│   ├── domain/                   # QuerySpec, SearchHit, strict URL/input sanitization
│   ├── ranking/                  # HybridScorer (IVF-PQ + BM25 RRF) & MultiStageReranker (MMR + XAI)
│   ├── repositories/             # CatalogStore (NumPy/PQ) & SqliteSearchRepository (FTS5/SymDelete)
│   ├── services/                 # Thread-safe EngineRegistry & RecommendationService
│   ├── templates/recommender/    # base.html, index.html, result.html, detail.html, error.html
│   ├── engine.py                 # Backward-compatible facade for CLI inference
│   ├── tests.py                  # 27 automated unit, integration, API, and security tests
│   └── views.py                  # Shareable SSR routes & legacy API endpoints
├── static/                       # Optimized icons (<71 KB), CSS, and CSP-safe vanilla JS
├── training/                     # Pickle-Free ML Pipeline & Verification
│   ├── train.py                  # Multi-profile neural trainer (BGE-small + CUDA CG + IVF-PQ)
│   ├── fetch_imdb_credits.py     # Offline IMDb public TSV -> SQLite director/cast builder
│   ├── text_norm.py              # Unicode, Roman-numeral, Damerau-Levenshtein & SymDelete helpers
│   ├── fetch_catalog.py          # GitHub Release fetcher, TarSlip guard, SHA-256 verifier
│   ├── evaluate.py               # Offline latency, remake, spellcheck, Golden Relevance & ILD suite
│   ├── infer.py                  # CLI inference tool
│   └── models_smoke/             # Compact 2,000-movie v3.1 bundle tracked for CI & tests
├── data/                         # TMDB CSV & IMDb credits SQLite (Ignored in Git)
├── .env.example                  # Sample environment configuration
├── SECURITY.md                   # Security policy & implemented OWASP controls
├── render.yaml                   # Render blueprint (Release auto-fetch & pre-fork BLAS cap)
├── gunicorn.conf.py              # Gunicorn post_worker_init loader & thread-safe Render config
├── Procfile                      # Gunicorn web entry point using gunicorn.conf.py
├── manage.py                     # Django entry point
├── requirements.txt              # Lightweight runtime pip dependencies (no PyTorch)
└── requirements-train.txt        # Offline GPU training & media dependencies (PyTorch/BGE/Pillow)
```

---

## 10. Installation

Ensure you have Python 3.11+ installed.

```bash
# 1. Clone the repository
git clone https://github.com/ayush05-24/CineMatch_Movie_Recommendation.git
cd CineMatch_Movie_Recommendation

# 2. Create and activate virtual environment
python -m venv venv
# Windows:
.\venv\Scripts\Activate.ps1
# macOS/Linux:
source venv/bin/activate

# 3. Install dependencies & configure local .env
pip install -r requirements.txt
cp .env.example .env

# 4a. Option A (Recommended): Fetch & SHA-256 verify the pre-built 1.22M v3.1 catalog
python training/fetch_catalog.py fetch --target-dir ./training/models --bundle-url "https://github.com/ayush05-24/CineMatch_Movie_Recommendation/releases/download/v3.1.0-catalog/cinematch-catalog-v3.1.tar.gz" --bundle-sha256 "4502fedd40d25335f8e5a4a0a4f0e282aaf82f28a430926b606c49df91d570ea"

# 4b. Option B: Or install training deps, build IMDb credits, and train locally on GPU
pip install -r requirements-train.txt
python training/fetch_imdb_credits.py --output-db ./data/imdb/imdb_credits.sqlite
python training/train.py --data ./data/TMDB_movie_dataset_v11.csv --imdb-credits-db ./data/imdb/imdb_credits.sqlite --output-dir ./training/models --profile full --save-mood-proj

# 5. Run migrations & start server
python manage.py migrate
python manage.py runserver
```

---

## 11. Environment Variables

Copy `.env.example` to `.env`. By default, `DEBUG` fails closed to `False` if unset, so set `DEBUG=True` for local HTTP development:

```env
DEBUG=True
SECRET_KEY=your_django_secret_key
MODEL_DIR=./training/models
ALLOWED_HOSTS=127.0.0.1,localhost
# Optional GitHub Release bundle for Render / fresh environments:
CATALOG_BUNDLE_URL=https://github.com/ayush05-24/CineMatch_Movie_Recommendation/releases/download/v3.1.0-catalog/cinematch-catalog-v3.1.tar.gz
CATALOG_BUNDLE_SHA256=4502fedd40d25335f8e5a4a0a4f0e282aaf82f28a430926b606c49df91d570ea
OPENBLAS_NUM_THREADS=1
OMP_NUM_THREADS=1
# Optional Redis cache URL for multi-worker scaling:
# REDIS_URL=redis://localhost:6379/0
```

---

## 12. Running The Project

### Development
```bash
python manage.py runserver
```
### ML CLI Inference & Evaluation Testing
Test recommendations, mood queries, or run the full benchmark directly from the terminal:
```bash
python training/infer.py --model-dir ./training/models --movie "Interstellar" --count 5
python training/infer.py --model-dir ./training/models --mood "dream heist space travel" --count 5
python training/evaluate.py --model-dir ./training/models
```

---

## 13. API Documentation

| Endpoint | Method | Description | Response |
|---|---|---|---|
| `/api/health/` | `GET` | Checks if the server is up and catalog is ready. | `{"status": "healthy", "model_loaded": true, "movies_loaded": 1217864}` |
| `/api/model-status/` | `GET` | Tracks background loader progress (`0–100`). | `{"status": "ready", "progress": 100, "loaded": true}` |
| `/api/search/?q={query}` | `GET` | Backward-compatible autocomplete + `"did_you_mean"`. | `{"movies": [...], "items": [...], "did_you_mean": {...}}` |
| `/api/v1/search/?q={query}` | `GET` | Throttled rich autocomplete (`poster_url`, `year`, `rating`, `did_you_mean`). | `{"items": [...], "did_you_mean": {...}, "corrections": [...]}` |
| `/api/v1/recommendations/` | `GET`, `POST` | Recommendations by `movie`, `movie_id`, `blend_ids`, or `mood` with filters & XAI. | `{"query_movie": "...", "recommendations": [...], "latency_ms": 164.1}` |
| `/api/v1/movies/{tmdb_id}/` | `GET` | Hydrated movie metadata (IMDb `directors`, `cast`, `companies`) + top 6 similar titles. | `{"movie": {...}, "similar": [...]}` |
| `/api/v1/discover/` | `GET` | Spotlight backdrops, curated shelves, and filter vocabularies. | `{"spotlights": [...], "shelves": [...], "genres_vocab": [...]}` |
| `/api/v1/taste-recommendations/` | `GET`, `POST` | Dynamic recommendations from Watchlist `blend_ids` & `dislike_ids`. | `{"recommendations": [...]}` |

---

## 14. Authentication & Security

This project operates as a hardened public-facing cinema discovery portal (see [SECURITY.md](SECURITY.md)):
- **No Auth Required**: Stateless anonymous exploration paired with client-side `localStorage` Watchlist & session taste profiles.
- **OWASP & Supply-Chain Hardening**: Fail-closed `DEBUG=False` & `SECRET_KEY` validation, `SECURE_PROXY_SSL_HEADER`, HSTS + preload, strict `Content-Security-Policy` (no `'unsafe-inline'`), `Permissions-Policy`, DOM XSS elimination (`textContent`), URL/regex sanitization, DRF rate throttling (`120/min` anon, `90/min` search, `45/min` recommend), SafeSearch (`adult=False`), zero runtime `pickle` loading, and SHA-256 + TarSlip verification.

---

## 15. Database Design

CineMatch uses a specialized four-part storage design:
1. **SQLite / PostgreSQL (`db.sqlite3`)**: Used by Django for framework sessions and relational state.
2. **Tier-1 Exact INT8 Core (`core_embeddings_int8.npy`, `22.0 MB` mmap)**: Keeps the `60,000` highest-credibility films exact inside OS page cache for zero IVF miss rate on core titles.
3. **Tier-2 Columnar & Quantized Store (`catalog_arrays.npz` `23.5 MB` + `pq_codes.npy` `74.3 MB` + `mood_proj.npz` `24.3 MB`)**: Holds `uint32` genre/format bitmasks, director/co-studio IDs, 64-subspace PQ codes for `1,106,788` neural vectors, and distilled pure-NumPy mood projection weights.
4. **Disk-Backed Search & Credits Store (`search.db`, `1292.0 MB`)**: Read-only SQLite with B-Tree prefix indexes, FTS5 `trigram` + `unicode61` BM25 tables (covering titles, keywords, overviews, studios, IMDb directors & lead cast), `int64` SymDelete spellcheck, and hydrated movie metadata queried strictly by `PRIMARY KEY`.

---

## 16. Performance Optimizations

- **Tier-1 Exact `60k` Core + `IVF-1024 / PQ M=64` + Pre-Fork BLAS Cap**: Compresses 384-d `BAAI/bge-small-en-v1.5` vectors across `1.11M` films while keeping single-process WSGI memory at `166.6 MB` WS (`154.2 MB` commit) on boot and `295.7 MB` WS (`221.6 MB` commit) after mood projection—fitting comfortably in Render's `512 MB` Free Tier, with `gunicorn.conf.py` eliminating pre-fork OpenBLAS arena bloat and thread loss.
- **Vectorized Bitmasks, Scoped RRF & Credibility Gating**: Replaces slow `pandas.iloc` loops with `uint32` genre/format bitmasks and two-tier scoring (`164.09 ms` P50 recommendations across `1.22M` titles; `9/9` Golden Relevance HitRate@10 with `0/90` low-vote leakage and `0/90` format mismatches).
- **Zero-PyTorch Mood Projection**: Distills sparse word/char TF-IDF (`mood_tfidf_vocab.json`) into 384-d BGE space offline via CUDA Conjugate Gradient (`mood_proj.npz`), enabling neural-quality free-text mood search in pure NumPy.
- **Disk-Backed Prefix + SymDelete Search**: SQLite B-Tree prefix (`0.50 ms` P50) and `int64` SymDelete spellcheck (`1.00 ms` P50, `7/7` suite hits) run with near-zero Python heap overhead.
- **Static & Media Asset Optimization**: Shrunk `static/logo1.png` (`7.16 MB` -> `69 KB`), `assets/demo.gif` (`1.60 MB` -> `0.90 MB`), and documentation screenshots (`Header.png` `6.6 MB` -> `482 KB`, `Architecture.png` `6.8 MB` -> `146 KB`).

---

## 17. Deployment

This project is optimized for deployment on **Render**, **Railway**, or **Heroku** using **GitHub Releases** for the full `1.22M` catalog:

1. Build and package the release archive locally via `python training/fetch_catalog.py package --model-dir ./training/models --output ./dist/cinematch-catalog-v3.1.tar.gz`, and publish it to GitHub Releases (`v3.1.0-catalog`).
2. `render.yaml` sets `OPENBLAS_NUM_THREADS=1` / `OMP_NUM_THREADS=1`, downloads and SHA-256 verifies `cinematch-catalog-v3.1.tar.gz` into `./training/models` during `buildCommand` (falling back safely to `./training/models_smoke` if unreachable), and boots via `gunicorn -c gunicorn.conf.py movie_recommendation.wsgi:application`.
3. `gunicorn.conf.py` (`workers=1`, `threads=4`) initializes the catalog in `post_worker_init` so Render's `/api/health/` probe succeeds cleanly without pre-fork thread freezes.

---

## 18. Testing

CineMatch includes **27 automated tests** (`recommender/tests.py`), an offline evaluation & Golden Relevance harness (`training/evaluate.py`), and a GitHub Actions CI workflow (`.github/workflows/ci.yml`) covering:
- Unicode/Roman-numeral normalization, Damerau-Levenshtein & SymDelete spellcheck (`7/7` suite hits)
- Remake preservation (`6/6`), IMDb director/cast & co-studio enrichment, Dual-Affinity multi-seed blending, format/credibility gating (`9/9` Golden Relevance HitRate@10), and mood search
- CSP/HSTS/XSS/TarSlip security boundaries, DRF validation, `429` throttling, and `EngineRegistry` thread safety

Run checks and tests via:
```bash
python manage.py check --deploy
python manage.py test --verbosity=2
python training/evaluate.py --model-dir ./training/models
```

---

## 19. Roadmap

- [x] Full `1.22M` TMDB catalog coverage with SafeSearch & `(Year)` remake preservation
- [x] Offline GPU `BAAI/bge-small-en-v1.5` 384-d embeddings + IMDb director/cast enrichment
- [x] Tier-1 exact `60k` INT8 core, credibility-sampled `IVF-1024 + PQ-64`, & CUDA-distilled pure-NumPy Mood Projector
- [x] Disk-backed SQLite B-Tree/FTS5/SymDelete `"Did you mean?"` & Dual-Affinity / Format-Gated MMR reranking
- [x] Netflix-inspired dark screening-room UI, Detail Modal credits, Watchlist drawer & DRF `/api/v1/` API
- [x] GitHub Releases (`v3.1.0-catalog`) + Render fork-safe `gunicorn.conf.py` deployment & GitHub Actions CI
- [ ] Integrate Collaborative Filtering (User/Item ALS hybrid blend)
- [ ] Add User Accounts with managed PostgreSQL Watchlists & Ratings
- [ ] Optional live TMDB API trailer & streaming provider enrichment

---

## 20. Contributing

Contributions are what make the open source community such an amazing place to learn, inspire, and create. Any contributions you make are **greatly appreciated**.

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 21. License

Distributed under the MIT License. See `LICENSE` for more information.

---

## 22. Contact

**Ayush Ranjan**  
- **GitHub**: [@ayush05-24](https://github.com/ayush05-24)
- **LinkedIn**: [Ayush Ranjan](https://www.linkedin.com/in/ayush-ranjan-839858253)
- **Email**: ayushranjan014@gmail.com
---

> **Note**: For deep dives into the ML architecture, check the [Training Guide](docs/TRAINING_GUIDE.md) and [Project Workflow](docs/PROJECT_WORKFLOW.md).

<div align="center">
  <img src="./assets/images-for-readme/Logo.png" alt="CineMatch Logo" width="120" />

  # CineMatch: AI-Powered Movie Recommender
  **A scalable, ML-driven content recommendation engine engineered for production environments.**

  <p align="center">
    <a href="https://github.com/ayush05-24/CineMatch_Movie_Recommendation/stargazers"><img src="https://img.shields.io/github/stars/ayush05-24/CineMatch_Movie_Recommendation?style=for-the-badge&color=007EC6&logo=github" alt="Stars" /></a>
    <a href="https://github.com/ayush05-24/CineMatch_Movie_Recommendation/network/members"><img src="https://img.shields.io/github/forks/ayush05-24/CineMatch_Movie_Recommendation?style=for-the-badge&color=007EC6&logo=github" alt="Forks" /></a>
    <a href="https://github.com/ayush05-24/CineMatch_Movie_Recommendation/issues"><img src="https://img.shields.io/github/issues/ayush05-24/CineMatch_Movie_Recommendation?style=for-the-badge&color=007EC6&logo=github" alt="Issues" /></a>
    <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge&color=007EC6" alt="License" /></a>
    <a href="https://www.djangoproject.com/"><img src="https://img.shields.io/badge/Django-6.0.4-092E20?style=for-the-badge&logo=django" alt="Django" /></a>
    <a href="https://scikit-learn.org/"><img src="https://img.shields.io/badge/scikit--learn-1.8.0-F7931E?style=for-the-badge&logo=scikit-learn" alt="Scikit-Learn" /></a>
  </p>
</div>

---

## 3. Overview

**CineMatch** is an enterprise-grade movie recommendation system built to solve the scalability bottleneck of traditional `n x n` similarity matrices across the full **1.4M-row TMDB dataset**. As catalogs exceed one million titles, brute-force floating-point similarity matrices and row-by-row DataFrame scans cause Out-Of-Memory (OOM) failures and multi-second latency.

CineMatch solves this with a **pickle-free hybrid embedding & search pipeline** serving **1,217,864 clean Released non-adult titles** (`1,075,678` semantic vectors) inside a `~255 MB` runtime footprint. We combine TF-IDF + 384-d TruncatedSVD, **IVF (`1,024` clusters) + Product Quantization (`PQ M=64`)**, vectorized NumPy `uint32` genre bitmasks, and a disk-backed **SQLite B-Tree + FTS5 trigram/BM25 + SymDelete** search engine—powering a Netflix-inspired dark cinema interface built on a clean SOLID Django + DRF modular monolith.

### Real-World Use Cases
- **Streaming Platforms**: Content-based, mood-based, and multi-seed hybrid recommendations for VOD services.
- **Entertainment Portals**: Sub-millisecond typo-tolerant discovery across `1.22M+` international and classic films (`Title (Year)` disambiguated).
- **Data Engineering**: A production blueprint for scaling vector search, Reciprocal Rank Fusion (RRF), MMR diversity, and explainability within strict `512 MB` RAM cloud limits.

---

## 4. Live Demo

- **Live URL**: 
- **Demo Video**:

  ![Demo Video Preview](assets/demo.gif)
- **API Documentation**: `http://localhost:8000/api/health/` & `http://localhost:8000/api/v1/discover/` (Local)

---

## 5. Screenshots / Preview

<div align="center">
  <img src="./assets/images-for-readme/Header.png" alt="Desktop UI Preview" width="100%" style="border-radius: 8px; margin-bottom: 15px;" />
  <p><i>Netflix-inspired dark screening-room hero with widescreen TMDB backdrop spotlight, multi-mode search console, and curated poster shelves.</i></p>
</div>

<details>
<summary><b>Click to view more screenshots</b></summary>
<br>

### Autocomplete Dropdown
<img src="./assets/images-for-readme/autocomplete.png" alt="Autocomplete Preview" width="100%" style="border-radius: 8px; margin-bottom: 15px;" />

### Results Page
<img src="./assets/images-for-readme/results.png" alt="Results Page Preview" width="100%" style="border-radius: 8px; margin-bottom: 15px;" />

</details>

---

## 6. Features

### Core Features
- **Sub-Millisecond Autocomplete & `"Did You Mean?"`**: Disk-backed SQLite B-Tree prefix (`0.54 ms` P50), FTS5 trigram substring, and `int64`-hashed SymDelete + Damerau-Levenshtein spellcheck (`1.27 ms` P50) resolve typos (`incepton`), transpositions (`avengres`), missing articles (`shawshnk redemption`), accents (`Amélie`, `WALL·E`), and international `original_title`s across `1,217,864` titles.
- **Three Discovery Modes**: Search **By Film**, **Blend 2–5 Films** into a combined taste vector, or explore **By Mood or Plot** via natural-language free-text projection (`mood_tfidf_vocab.json` + `mood_svd.npz`).
- **Full-Catalog Remake & SafeSearch Integrity**: Deduplicates strictly by TMDB `id` with `(Year)` disambiguation (preserving classics like *Beauty and the Beast (1991)* & *RoboCop (1987)*) and filters out `139,317` adult entries by default.
- **Hybrid Ranking, MMR & Explainability (XAI)**: Fuses Dense IVF-PQ vectors with scoped keyword BM25 via **Reciprocal Rank Fusion (RRF)**, IMDb Bayesian rating weighting, **Maximal Marginal Relevance (MMR)** diversity, franchise anti-clumping, and human-readable match reasons on every `2:3` poster card.

### Advanced Features
- **Netflix-Inspired Cinema UI & Interactive Steering**: Full-bleed `16:9` backdrop spotlight, horizontal discovery shelves (*Essential Cinema*, *Hidden Gems*, *World Cinema*, *Under 95 Minutes*), collapsible filter drawer (genre, year, runtime, language, rating, mode), one-click steering chips, slide-over Detail Modal, and shareable `GET /recommendations/` + `/movies/<tmdb_id>/` routes.
- **Zero-Auth Session Personalization**: Client-side `localStorage` **My List** watchlist drawer, `"Hide"` negative feedback steering (`dislike_ids`), dynamic `"Picked For Your Session"` rail, and JSON export.
- **Thread-Safe Background Warmup**: `EngineRegistry` (`RLock`) loads artifacts asynchronously without blocking server boot or triggering jarring page reloads.

### Developer Features
- **SOLID Modular Architecture**: Separated into `domain/`, `repositories/`, `ranking/`, `services/`, `api/` (DRF v1), and `web/` views with zero `pickle` deserialization (`allow_pickle=False` + SHA-256 `manifest.json`).
- **Offline Evaluation & CI Harness**: `training/evaluate.py` benchmarks latency, remake preservation, spellcheck hit-rate, and Intra-List Diversity; GitHub Actions CI verifies checks, 21 automated tests, and `collectstatic`.

---

## 7. Tech Stack

| Category | Technology |
|---|---|
| **Frontend** | HTML5, Vanilla CSS3 (Netflix Dark Screening Room), Vanilla JS (CSP-safe, zero build step) |
| **Backend** | Python 3.11+ (`3.13.9` tested), Django 6.0.4, Django REST Framework 3.16.1, Gunicorn |
| **Machine Learning** | Scikit-Learn 1.8 (TF-IDF, TruncatedSVD, IVF, PQ), NumPy 2.3.5, Pandas, PyTorch (Optional training GPU) |
| **Data Storage** | SQLite 3 (Django sessions + `search.db` B-Tree / FTS5 / SymDelete), `.npz` & `.npy` (`allow_pickle=False`) |
| **Tools & Security** | NLTK (Snowball Stemming), WhiteNoise (Brotli), `django-cors-headers`, `django-redis` (optional), `python-decouple` |

---

## 8. Architecture

CineMatch uses a **SOLID modular monolith** pairing an offline pickle-free ML pipeline with a stateless Django/DRF web tier.

### System Flow
1. **Data Ingestion & Cleaning**: `training/train.py` reads the `1.41M`-row TMDB CSV, filters `adult=False` and `status=Released`, deduplicates by TMDB `id`, computes IMDb Bayesian scores, and preserves remakes with `(Year)` labels.
2. **Vector & Index Construction**: Generates 384-d `TruncatedSVD` vectors (`1,075,678` semantic titles), fits **IVF (`1,024`) + Product Quantization (`PQ M=64`, `74.3 MB`)**, exports safe JSON/NumPy mood weights, and builds disk-backed `search.db` + SHA-256 `manifest.json`.
3. **Application Boot & Caching**: Django starts cleanly; `EngineRegistry` loads columnar NumPy arrays (`~25 MB`) + PQ codes (`74.3 MB`) in `~257 ms` (`~133–255 MB` total RSS).
4. **Search & Typo Recovery**: User queries hit `/api/v1/search/` (or `/api/search/`) -> SQLite B-Tree prefix (`0.54 ms`) + `int64` SymDelete `"Did you mean?"` (`1.27 ms`) + FTS5 trigram substring.
5. **Hybrid Inference**: `/recommendations/` or `/api/v1/recommendations/` applies `uint32` genre bitmask & NumPy filters -> IVF-PQ + scoped BM25 RRF fusion -> Bayesian reranking + MMR diversity -> XAI reasons rendered in `2:3` cinema cards (`~124 ms` P50).

```mermaid
graph TD
    A["TMDB Dataset CSV (1.41M rows)"] -->|ID Dedup, SafeSearch & Soup| B("TF-IDF + 384-d TruncatedSVD")
    B -->|IVF-1024 + PQ M=64| C[("catalog_arrays.npz, pq_codes.npy & Mood Weights")]
    A -->|B-Tree, FTS5 & SymDelete| D[("Disk-Backed search.db")]

    C -.->|"GitHub Release Fetch + Thread-Safe Load"| E["Django + DRF Modular Monolith"]
    D -.->|"Zero-Heap Page Cache Lookups"| E
    E -->|"B-Tree / SymDelete / FTS5"| F["Autocomplete & Did You Mean?"]
    E -->|"Bitmask Filter + PQ + BM25 RRF + MMR"| G["Top-K Recommendations + XAI"]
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
│   ├── tests.py                  # 21 automated unit, integration, API, and security tests
│   └── views.py                  # Shareable SSR routes & legacy API endpoints
├── static/                       # Optimized icons (<70 KB), CSS, and CSP-safe vanilla JS
├── training/                     # Pickle-Free ML Pipeline & Verification
│   ├── train.py                  # Multi-profile trainer (smoke / medium / full 1.22M)
│   ├── text_norm.py              # Unicode, Roman-numeral, Damerau-Levenshtein & SymDelete helpers
│   ├── fetch_catalog.py          # GitHub Release fetcher, TarSlip guard, SHA-256 verifier
│   ├── evaluate.py               # Offline latency, remake, spellcheck & diversity benchmark
│   ├── infer.py                  # CLI inference tool
│   └── models_smoke/             # Compact 2,000-movie v3 bundle tracked for CI & tests
├── data/                         # TMDB CSV files (Ignored in Git)
├── .env.example                  # Sample environment configuration
├── SECURITY.md                   # Security policy & implemented OWASP controls
├── render.yaml                   # Render blueprint (Release auto-fetch in buildCommand)
├── Procfile                      # Gunicorn 1-worker 4-thread configuration
├── manage.py                     # Django entry point
└── requirements.txt              # Pinned pip dependencies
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

# 4a. Option A (Recommended): Fetch the pre-built 1.22M catalog from GitHub Releases
python training/fetch_catalog.py fetch --target-dir ./training/models

# 4b. Option B: Or place TMDB_movie_dataset_v11.csv inside /data and train locally
python training/train.py --data ./data/TMDB_movie_dataset_v11.csv --output-dir ./training/models --profile full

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
CATALOG_BUNDLE_URL=https://github.com/ayush05-24/CineMatch_Movie_Recommendation/releases/download/v3.0.0-catalog/cinematch-catalog-v3.tar.gz
CATALOG_BUNDLE_SHA256=94fabe44fda20d501b22cfcbac14905df4a936092bb05ff10311640c8684463a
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
| `/api/v1/recommendations/` | `GET`, `POST` | Recommendations by `movie`, `movie_id`, `blend_ids`, or `mood` with filters & XAI. | `{"query_movie": "...", "recommendations": [...], "latency_ms": 98.5}` |
| `/api/v1/movies/{tmdb_id}/` | `GET` | Hydrated movie metadata + top 6 similar titles. | `{"movie": {...}, "similar": [...]}` |
| `/api/v1/discover/` | `GET` | Spotlight backdrops, curated shelves, and filter vocabularies. | `{"spotlights": [...], "shelves": [...], "genres_vocab": [...]}` |
| `/api/v1/taste-recommendations/` | `GET`, `POST` | Dynamic recommendations from Watchlist `blend_ids` & `dislike_ids`. | `{"recommendations": [...]}` |

---

## 14. Authentication & Security

This project operates as a hardened public-facing cinema discovery portal (see [SECURITY.md](SECURITY.md)):
- **No Auth Required**: Stateless anonymous exploration paired with client-side `localStorage` Watchlist & session taste profiles.
- **OWASP & Supply-Chain Hardening**: Fail-closed `DEBUG=False` & `SECRET_KEY` validation, `SECURE_PROXY_SSL_HEADER`, HSTS + preload, strict `Content-Security-Policy` (no `'unsafe-inline'`), `Permissions-Policy`, DOM XSS elimination (`textContent`), URL/regex sanitization, DRF rate throttling (`120/min` anon, `90/min` search, `45/min` recommend), SafeSearch (`adult=False`), zero runtime `pickle` loading, and SHA-256 + TarSlip verification.

---

## 15. Database Design

CineMatch uses a specialized three-tier storage design:
1. **SQLite / PostgreSQL (`db.sqlite3`)**: Used by Django for framework sessions and future relational user/watchlist tables.
2. **Columnar NumPy & PQ Store (`catalog_arrays.npz` + `pq_codes.npy`)**: Holds filter arrays (`~25 MB`) and 64-subspace Product Quantized codes (`74.3 MB`) for `1,217,864` titles in RAM for vectorized `< 2 ms` bitmask filtering and fast IVF-PQ scoring.
3. **Disk-Backed Search & Details Store (`search.db`)**: Read-only SQLite with B-Tree prefix indexes, FTS5 `trigram` + `unicode61` BM25 tables, `int64`-hashed SymDelete spellcheck, and full movie metadata queried strictly by `PRIMARY KEY` for the final result cards (`~0 MB` Python heap).

---

## 16. Performance Optimizations

- **IVF (`1,024`) + Product Quantization (`PQ M=64`)**: Compresses 384-d vectors for `1.22M` movies into `74.3 MB`, keeping steady process RSS around `~255 MB` (down from `393.7 MB` on 113k titles) so the entire catalog fits inside Render Free Tier's `512 MB` RAM limit.
- **Vectorized Bitmasks & Scoped RRF**: Replaced row-by-row `pandas.iloc` loops (`44.9 s` strict filter worst case) with `uint32` genre bitmasks and columnar NumPy masking (`123.95 ms` P50 recommendations across `1.22M` titles).
- **Disk-Backed Prefix + SymDelete Search**: Replaced `214.5 ms` Python linear scans and `416.8 ms` `difflib` misses with SQLite B-Tree prefix (`0.54 ms` P50) and `int64` SymDelete spellcheck (`1.27 ms` P50).
- **Static Asset Diet**: Shrunk `static/logo1.png` (`7.16 MB` -> `69 KB`) and `static/logo.ico` (`242 KB` -> `766 B`), removed unused `6.97 MB` `static/header1.png`, and lazy-loaded `2:3` poster `<img>` tags.

---

## 17. Deployment

This project is optimized for deployment on **Render**, **Railway**, or **Heroku** using **GitHub Releases** for the full `1.22M` catalog:

1. Build and package the release archive locally via `python training/fetch_catalog.py package --model-dir ./training/models --output ./dist/cinematch-catalog-v3.tar.gz`, and publish it to GitHub Releases (`v3.0.0-catalog`).
2. `render.yaml` automatically downloads and SHA-256 verifies the release bundle into `./training/models` during `buildCommand` (falling back safely to the tracked `./training/models_smoke` bundle if no release asset is reachable).
3. `gunicorn` (`--workers 1 --threads 4`) and `whitenoise[brotli]` serve the app cleanly inside Render's `512 MB` Free Tier.

---

## 18. Testing

CineMatch includes **21 automated tests** (`recommender/tests.py`), an offline evaluation harness (`training/evaluate.py`), and a GitHub Actions CI workflow (`.github/workflows/ci.yml`) covering:
- Unicode/Roman-numeral normalization, Damerau-Levenshtein & SymDelete spellcheck (`7/7` suite hits)
- Remake preservation (`6/6`), XAI explanations, multi-seed blending, mood search, and bitmask filtering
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
- [x] IVF + Product Quantization (`PQ M=64`) & disk-backed SQLite FTS5/SymDelete `"Did you mean?"`
- [x] Free-Text Mood/Plot Search, Multi-Film Blender, MMR diversity & XAI match reasons
- [x] Netflix-inspired dark screening-room UI, Watchlist drawer & DRF `/api/v1/` API
- [x] GitHub Releases + Render automated deployment & GitHub Actions CI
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

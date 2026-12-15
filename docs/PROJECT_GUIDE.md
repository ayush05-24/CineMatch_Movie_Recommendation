# Project Guide

This guide explains the CineMatch v3 modular architecture, full-catalog artifact pipeline, and local/production workflows.

## Architecture Overview

CineMatch is structured as a **SOLID modular monolith** optimized to serve **1,217,864 TMDB films** inside a `512 MB` RAM container:

1. **Offline Batch Pipeline ([training/train.py](../training/train.py))**:
   Ingests `TMDB_movie_dataset_v11.csv`, filters SafeSearch (`adult == False`) and Released films, deduplicates by TMDB ID, computes Bayesian quality scores, fits TF-IDF + 384-d TruncatedSVD, builds IVF + Product Quantization (`PQ M=64`) codes, exports pickle-free mood weights (`mood_tfidf_vocab.json`, `mood_svd.npz`), and builds the disk-backed `search.db` (B-Tree, FTS5 trigram, BM25 lexical, `int64` SymDelete).
2. **Repositories & Ranking (`recommender/`)**:
   - [domain/](../recommender/domain/): `QuerySpec`, `SearchHit`, strict input clamping, URL/poster path validation.
   - [repositories/catalog_store.py](../recommender/repositories/catalog_store.py): Columnar NumPy filter arrays (`~25 MB`) and `PQ` codes (`~74 MB`).
   - [repositories/sqlite_search.py](../recommender/repositories/sqlite_search.py): Thread-local read-only SQLite B-Tree prefix, FTS5 trigram, scoped BM25 lexical search, and SymDelete `"Did you mean?"`.
   - [ranking/scorer.py](../recommender/ranking/scorer.py) & [ranking/reranker.py](../recommender/ranking/reranker.py): Hybrid IVF/PQ + BM25 RRF fusion, Bayesian blending, MMR diversity, franchise anti-clumping, and XAI explanations.
3. **Services & Web/API Layers**:
   - [services/registry.py](../recommender/services/registry.py): Thread-safe `RLock` `EngineRegistry` with non-blocking startup preload and `models_smoke` fallback.
   - [services/recommender_svc.py](../recommender/services/recommender_svc.py): Cached search, single/multi-seed recommendations, mood search, and discovery shelves.
   - [api/](../recommender/api/) & [views.py](../recommender/views.py): Rate-limited DRF `/api/v1/` endpoints alongside SSR routes (`/`, `/recommendations/`, `/movies/<id>/`) and legacy endpoints (`/api/search/`, `/api/health/`, `/api/model-status/`).

## Local Verification Workflow

```powershell
# 1. Verify smoke bundle integrity
python training\fetch_catalog.py verify --model-dir .\training\models_smoke

# 2. Run Django security & system checks
python manage.py check --deploy

# 3. Run automated unit, API, and security tests
python manage.py test --verbosity=2

# 4. Run full-catalog evaluation benchmark
python training\evaluate.py --model-dir .\training\models
```

## Model Directory Resolution

`EngineRegistry.resolve_model_dir()` checks, in order:
1. `MODEL_DIR` setting / environment variable (default `./training/models`)
2. `<BASE_DIR>/training/models`
3. `<BASE_DIR>/training/models_smoke` (committed fallback used in CI and fresh clones)

## Troubleshooting

- **Missing `.env` / `SECRET_KEY` error on startup:** `DEBUG` defaults to `False` for production safety. Copy `.env.example` to `.env` (`DEBUG=True`) for local development, or set a strong `SECRET_KEY` in production.
- **Full `1.22M` catalog not downloaded yet:** Run `python training\fetch_catalog.py fetch` with `CATALOG_BUNDLE_URL` set, or train locally from `data/TMDB_movie_dataset_v11.csv`.

# Project Guide

This guide explains the CineMatch v3.1 modular architecture, neural-distilled artifact pipeline (`schema_version: 4`), and local/production workflows.

## Architecture Overview

CineMatch is structured as a **SOLID modular monolith** optimized to serve **1,217,864 TMDB films** inside a `512 MB` RAM container (`~154–222 MB` commit / `~167–296 MB` WS):

1. **Offline Neural & IMDb Enrichment Pipeline ([training/train.py](../training/train.py), [training/fetch_imdb_credits.py](../training/fetch_imdb_credits.py))**:
   Joins offline IMDb public credits (`607,488` records) onto `TMDB_movie_dataset_v11.csv`, filters SafeSearch (`adult == False`) and Released films, deduplicates by TMDB ID, encodes `1,106,788` prompts via `BAAI/bge-small-en-v1.5` (384-d on GPU), exports a `60,000`-title Tier-1 exact INT8 core (`22.0 MB` mmap) plus credibility-sampled `IVF-1024 + PQ-64` (`74.3 MB` mmap), distills sparse mood weights (`mood_tfidf_vocab.json`, `mood_proj.npz`) via CUDA Conjugate Gradient, and builds `search.db` (B-Tree, FTS5 trigram, `credits_text` + BM25 lexical, `int64` SymDelete).
2. **Repositories & Ranking (`recommender/`)**:
   - [domain/](../recommender/domain/): `QuerySpec`, `SearchHit`, strict input clamping, URL/poster path validation.
   - [repositories/catalog_store.py](../recommender/repositories/catalog_store.py): Columnar NumPy filter arrays (`23.5 MB`), mmap Tier-1 `core_embeddings_int8.npy` (`22.0 MB`), top-3 `company_ids_mat`, `director_ids`, `horror_genre_bit`, `PQ` codes (`74.3 MB`), and distilled `mood_proj.npz` support.
   - [repositories/sqlite_search.py](../recommender/repositories/sqlite_search.py): Thread-local read-only SQLite B-Tree prefix, FTS5 trigram, scoped + credit BM25 search, IMDb `directors`/`cast`/`companies` hydration, and SymDelete `"Did you mean?"`.
   - [ranking/scorer.py](../recommender/ranking/scorer.py) & [ranking/reranker.py](../recommender/ranking/reranker.py): Tier-1 exact INT8 + Tier-2 IVF-PQ + BM25 RRF fusion, dual-affinity multi-seed scoring (`0.55*mean + 0.45*min`), log-vote credibility damping, short/Documentary/TV-Movie format gating, MMR diversity, per-director caps (`<= 3`), and director/cast/studio XAI explanations.
3. **Services & Web/API Layers**:
   - [services/registry.py](../recommender/services/registry.py) & [gunicorn.conf.py](../gunicorn.conf.py): Thread-safe `RLock` `EngineRegistry` loaded cleanly in `post_worker_init` after fork (`OPENBLAS_NUM_THREADS=1`), with `models_smoke` fallback.
   - [services/recommender_svc.py](../recommender/services/recommender_svc.py): Cached search, single/multi-seed recommendations, mood search, and discovery shelves.
   - [api/](../recommender/api/) & [views.py](../recommender/views.py): Rate-limited DRF `/api/v1/` endpoints alongside SSR routes (`/`, `/recommendations/`, `/movies/<id>/`) and legacy endpoints (`/api/search/`, `/api/health/`, `/api/model-status/`).

## Local Verification Workflow

```powershell
# 1. Verify smoke & full bundle integrity
python training\fetch_catalog.py verify --model-dir .\training\models_smoke

# 2. Run Django security & system checks
python manage.py check --deploy

# 3. Run 26 automated unit, API, and security tests
python manage.py test --verbosity=2

# 4. Run full-catalog Golden Relevance & latency benchmark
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

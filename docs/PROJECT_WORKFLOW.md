# CineMatch: Project Workflow

This document outlines the end-to-end data flow from raw TMDB CSV ingestion to live low-latency recommendations and search.

## High-Level Data Flow

```mermaid
flowchart TD
    A["TMDB CSV (1.41M) + IMDb Credits (607K)"] --> B["Clean, ID Dedup, SafeSearch & Enrich"]
    B --> C["BAAI/bge-small-en-v1.5 384-d + CUDA CG Mood Distiller"]
    C --> D["Tier-1 60K INT8 Core + IVF-1024 PQ-64 + mood_proj.npz"]
    B --> E["SQLite search.db (B-Tree, FTS5, Credits, SymDelete)"]
    D & E --> F["SHA-256 manifest.json + GitHub Release v3.1.0"]

    F -.->|"Render buildCommand / post_worker_init"| G["Gunicorn + EngineRegistry (RLock)"]
    G --> H["DRF /api/v1/ & Django Web Views"]
    H -->|"Query / Typo / Mood"| I["TitleResolver + TwoTierScorer + Credibility/Format Reranker"]
    I -->|"Top-K + Director/Cast XAI"| J["Netflix-Themed Cinema UI"]
```

## Stage Breakdown

1. **Offline Neural & IMDb Training (`training/fetch_imdb_credits.py`, `training/train.py`):**
   - Builds `imdb_credits.sqlite` (`607,488` titles), deduplicates TMDB rows by `id`, removes `139,317` adult entries, preserves classic remakes via `Title (Year)`, retains top-3 studios (`company_ids_mat`), and enriches `595,921` credited directors across `1,217,864` Released films.
   - Encodes `1,106,788` rich prompts via `BAAI/bge-small-en-v1.5` (384-d on GPU), exports a `60,000`-film Tier-1 exact INT8 mmap core (`22.0 MB`), fits credibility-sampled `IVF-1024 + PQ M=64` (`74.3 MB`), distills `mood_proj.npz` via CUDA Conjugate Gradient, and builds disk-backed `search.db`.
2. **Runtime Search & `"Did You Mean?"` (`0.50–1.00 ms` P50):**
   - Tier 1 executes a B-Tree range scan on normalized `title_norm` and `orig_norm`.
   - Tier 2/3 checks `int64`-hashed SymDelete + Damerau-Levenshtein on typo queries (`incepton` -> *Inception*, `avengres` -> *The Avengers*, `shawshnk redemption` -> *The Shawshank Redemption*, `7/7` suite hits) and falls back to FTS5 trigram & `credits_text` substring/credit search.
3. **Two-Tier Retrieval & Multi-Stage Reranking (`164.09 ms` P50 across 1.22M):**
   - Applies $O(1)$ NumPy boolean, `uint32` genre/format bitmask, and credibility pre-filtering.
   - Scores the Tier-1 `60k` core via exact mmap INT8 dot products (zero IVF misses) and the Tier-2 tail via PQ Asymmetric Distance LUTs + scoped keyword BM25 **RRF** (using dual-affinity aggregation for multi-film blends).
   - Applies log-vote credibility damping, short/Documentary/TV-Movie format guards (`9/9` Golden Relevance HitRate@10, `0/90` low-vote leakage), **MMR** diversity (`0.3515` ILD), per-director caps (`<= 3`), and director/cast/co-studio **XAI pills** from hydrated SQLite rows.

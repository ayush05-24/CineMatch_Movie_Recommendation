# CineMatch: Project Workflow

This document outlines the end-to-end data flow from raw TMDB CSV ingestion to live low-latency recommendations and search.

## High-Level Data Flow

```mermaid
flowchart TD
    A["TMDB_movie_dataset_v11.csv (1.41M rows)"] --> B["Clean, ID Dedup, SafeSearch (adult=False)"]
    B --> C["TF-IDF + Batched 384-d TruncatedSVD"]
    C --> D["IVF (1024) + PQ (M=64) + Columnar NumPy + Safe Mood Weights"]
    B --> E["SQLite search.db (B-Tree Prefix, FTS5 Trigram, BM25, SymDelete)"]
    D & E --> F["SHA-256 manifest.json + GitHub Release Bundle"]

    F -.->|"Render buildCommand / Local Load"| G["EngineRegistry (Thread-Safe RLock)"]
    G --> H["DRF /api/v1/ & Django Web Views"]
    H -->|"Query / Typo / Mood"| I["TitleResolver + HybridScorer + MultiStageReranker"]
    I -->|"Top-K + XAI Reasons"| J["Netflix-Themed Cinema UI"]
```

## Stage Breakdown

1. **Offline Training (`training/train.py`):**
   - Deduplicates by TMDB `id`, removes `139,317` adult titles, preserves classic remakes via `Title (Year)`, and computes IMDb Bayesian ratings across `1,217,864` Released films.
   - Fits TF-IDF (`30,000` terms) and 384-d `TruncatedSVD` across `1,075,678` semantic-rich films, then quantizes via IVF + `PQ M=64` (`74.3 MB`).
   - Emits pickle-free JSON/NumPy weights for mood projection and builds disk-backed `search.db`.
2. **Runtime Search & `"Did You Mean?"` (`0.5–1.3 ms` P50):**
   - Tier 1 executes a B-Tree range scan on normalized `title_norm` and `orig_norm`.
   - Tier 2/3 checks `int64`-hashed SymDelete + Damerau-Levenshtein on low-hit/typo queries (`incepton` -> *Inception*, `avengres` -> *The Avengers*, `shawshnk redemption` -> *The Shawshank Redemption*) and falls back to FTS5 trigram for mid-title substrings.
3. **Hybrid Retrieval & Multi-Stage Reranking (`~124 ms` P50 across 1.22M):**
   - Applies $O(1)$ NumPy boolean & `uint32` genre-bitmask pre-filtering.
   - Scores masked subsets or top IVF probes via PQ Asymmetric Distance LUTs, fused with scoped keyword BM25 via **Reciprocal Rank Fusion (RRF)**.
   - Reranks per discovery mode (*Balanced*, *Hidden Gems*, *Critically Acclaimed*, *Pure Match*), applies **Maximal Marginal Relevance (MMR)** + franchise anti-clumping, and generates **XAI match pills** from hydrated SQLite rows.

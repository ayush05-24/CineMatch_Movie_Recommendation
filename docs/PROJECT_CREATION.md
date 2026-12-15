# CineMatch: Project Creation & Evolution

**Author:** Ayush Ranjan

Building CineMatch was an iterative engineering journey from an academic prototype to a production-grade 1.22M-film discovery platform.

## Evolution Across Versions

1. **v1.0 — Initial Prototype:** Used a dense `n x n` cosine similarity matrix over 2,000 demo titles, which failed with Out-Of-Memory (OOM) errors as soon as the catalog expanded.
2. **v2.0 — 1D Float16 Embeddings:** Shifted to TF-IDF + 384-d `TruncatedSVD` embeddings (`113,152` movies) with `float16` storage and async background loading, avoiding full pairwise matrices.
3. **v3.0 — Full 1.22M Catalog, Hybrid Ranking & Hardened Monolith:**
   - **Full Dataset Inclusion:** Fixed ID-based deduplication, `(Year)` remake preservation, and SafeSearch (`adult=False`), scaling to **1,217,864 Released non-adult titles**.
   - **Memory & Speed Engineering:** Replaced slow per-row `pandas.iloc` loops (`44.9 s` worst case) and CPU `float16` scans with vectorized NumPy `uint32` genre bitsets, `IVF-1024 + PQ M=64` quantization (`74.3 MB`), and disk-backed SQLite B-Tree + FTS5 + `int64`-hashed SymDelete spellcheck.
   - **Zero-Pickle Security & Cinema UI:** Eliminated runtime `pickle` loading in favor of SHA-256 verified JSON/NumPy/SQLite bundles packaged for GitHub Releases + Render, added strict CSP/HSTS/throttling, and redesigned the frontend into a Netflix-inspired dark screening-room experience.
4. **v3.1 — Offline Neural Embeddings, IMDb Credits & Credibility/Format Ranking:**
   - **Diagnosing Lexical Traps & Render Pre-Fork Timeouts:** Eliminated genre self-bigram SVD dominance, `0`-vote obscure hub leakage (`OUT!`), dropped co-studios (`Syncopy`), IVF misses on iconic films, and Render `503` pre-fork BLAS memory bloat (`gunicorn.conf.py` `post_worker_init` + `OPENBLAS_NUM_THREADS=1`).
   - **Neural + IMDb Upgrade inside 512 MB RAM:** Replaced bag-of-words SVD with GPU-encoded `BAAI/bge-small-en-v1.5` (`1,106,788` 384-d vectors), joined `607,488` offline IMDb director/cast credits, added a `60,000`-title Tier-1 exact INT8 mmap core (`22.0 MB`), distilled pure-NumPy CUDA Ridge mood weights (`mood_proj.npz`), and introduced format/credibility/dual-affinity ranking (`9/9` Golden Relevance HitRate@10, `0/90` low-vote leakage, `26` automated tests).

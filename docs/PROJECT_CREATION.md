# CineMatch: Project Creation & Evolution

**Author:** Ayush Ranjan

Building CineMatch was an iterative engineering journey from an academic prototype to a production-grade 1.22M-film discovery platform.

## Evolution Across Versions

1. **v1.0 — Initial Prototype:** Used a dense `n x n` cosine similarity matrix over 2,000 demo titles, which failed with Out-Of-Memory (OOM) errors as soon as the catalog expanded.
2. **v2.0 — 1D Float16 Embeddings:** Shifted to TF-IDF + 384-d `TruncatedSVD` embeddings (`113,152` movies) with `float16` storage and async background loading, avoiding full pairwise matrices.
3. **v3.0 — Full 1.22M Catalog, Hybrid Ranking & Hardened Monolith:**
   - **Full Dataset Inclusion:** Fixed ID-based deduplication, `(Year)` remake preservation, and SafeSearch (`adult=False`), scaling to **1,217,864 Released non-adult titles** (`1,075,678` semantic vectors).
   - **Memory & Speed Engineering:** Replaced slow per-row `pandas.iloc` loops (`44.9 s` worst case) and CPU `float16` scans with vectorized NumPy `uint32` genre bitsets, `IVF-1024 + PQ M=64` quantization (`74.3 MB`), and disk-backed SQLite B-Tree + FTS5 + `int64`-hashed SymDelete spellcheck (`0.54 ms` autocomplete P50, `1.27 ms` spellcheck P50, `~255 MB` steady RSS).
   - **Zero-Pickle Security & Cinema UI:** Eliminated runtime `pickle` loading in favor of SHA-256 verified JSON/NumPy/SQLite bundles packaged for GitHub Releases + Render, added strict CSP/HSTS/throttling, and redesigned the frontend into a Netflix-inspired dark screening-room experience.

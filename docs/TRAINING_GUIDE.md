# Training & Release Packaging Guide

This guide covers training CineMatch v3.1 models (`schema_version: 4`) from `TMDB_movie_dataset_v11.csv` and offline IMDb public credits, verifying SHA-256 manifests, evaluating Golden Relevance & latency, and packaging GitHub Release bundles for Render.

## Prerequisites (Offline Training Environment)

```powershell
pip install -r requirements.txt
pip install -r requirements-train.txt   # PyTorch (CUDA recommended), transformers, huggingface_hub, Pillow
```

> Runtime web serving (`recommender/` and Render) only installs `requirements.txt` and never loads PyTorch.

## Profiles (`--profile`)

| Profile | Catalog Scope | Encoder & Quantization | Typical Use |
|---|---|---|---|
| `smoke` | `vote_count >= 500`, cap `2,000` | `128-d` SVD, `PQ M=32`, `IVF 32`, `+int8` | Committed in Git (`training/models_smoke/`) for CI & `26` unit tests (`14.8 MB`) |
| `medium` | `vote_count >= 50` (~`28k` titles) | `256-d`, `PQ M=64`, `IVF 256`, `+int8` | Fast local experiments |
| `full` | All Released non-adult (`1,217,864` titles) | `BAAI/bge-small-en-v1.5` (`384-d`), `60k` INT8 core (`22.0 MB`), `IVF 1024 + PQ M=64` (`74.3 MB`), CUDA CG `mood_proj.npz` | Production catalog hosted via GitHub Releases (`732.7 MB` `.tar.gz`) |

## Step 1: Build Offline IMDb Director & Cast Credits

```powershell
python training\fetch_imdb_credits.py --output-db .\data\imdb\imdb_credits.sqlite
```
Downloads official IMDb non-commercial TSVs (`name.basics`, `title.crew`, `title.principals`) into `data/imdb/imdb_credits.sqlite` (`68.7 MB`, `607,488` film records covering `593,106` directors and `548,499` lead cast).

## Step 2: Training Commands

### Full 1.22M Neural Catalog (GPU Recommended)
```powershell
python training\train.py `
  --data ".\data\TMDB_movie_dataset_v11.csv" `
  --imdb-credits-db ".\data\imdb\imdb_credits.sqlite" `
  --output-dir ".\training\models" `
  --profile full `
  --save-mood-proj
```

### Compact Smoke Bundle (Tests / CI)
```powershell
python training\train.py `
  --data ".\data\TMDB_movie_dataset_v11.csv" `
  --imdb-credits-db ".\data\imdb\imdb_credits.sqlite" `
  --output-dir ".\training\models_smoke" `
  --profile smoke `
  --disable-gpu
```

### Useful Flags
- `--encoder bge-small|svd`: Select neural `BAAI/bge-small-en-v1.5` (`full` default) or lightweight TF-IDF+SVD (`smoke` default).
- `--core-int8-size N`: Number of highest-credibility titles stored in exact `core_embeddings_int8.npy` mmap (`60,000` in `full`).
- `--save-mood-proj`: Fit & export CUDA Conjugate Gradient Ridge `mood_proj.npz` mapping sparse TF-IDF/character mood queries into 384-d BGE space without runtime PyTorch.
- `--imdb-credits-db PATH`: Optional path to `imdb_credits.sqlite` for director, lead cast, and credit BM25 enrichment.
- `--min-votes N` / `--max-movies N`: Override profile vote floor or Bayesian cap.
- `--include-adult`: Disable default SafeSearch filtering (`adult == False`).
- `--save-int8` / `--no-int8` & `--disable-gpu`: Control full-catalog INT8 dump and CPU fallback.

## Verification, Evaluation & Packaging

```powershell
# Verify SHA-256 manifest checksums
python training\fetch_catalog.py verify --model-dir .\training\models

# Run offline evaluation benchmark (Golden Relevance 9/9, remakes 6/6, latency P50, spellcheck 7/7, ILD)
python training\evaluate.py --model-dir .\training\models

# Package bundle for GitHub Releases (`v3.1.0-catalog`)
python training\fetch_catalog.py package --model-dir .\training\models --output .\dist\cinematch-catalog-v3.1.tar.gz
```

## GPU Acceleration Architecture

When `torch` with CUDA is installed in your local training environment, `train.py` encodes `1,106,788` prompts via `BAAI/bge-small-en-v1.5` in `fp16` on GPU and solves the sparse-to-dense Ridge mood distiller (`mood_proj.npz`) via CUDA Conjugate Gradient in under 2 seconds. Production runtime (`recommender/`) uses pure NumPy `mmap` and SQLite only—no PyTorch dependency—keeping boot commit memory at `~154 MB` (`166.6 MB` WS) inside Render's `512 MB` Free Tier.

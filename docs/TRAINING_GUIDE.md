# Training & Release Packaging Guide

This guide covers training CineMatch v3 models from `TMDB_movie_dataset_v11.csv`, verifying SHA-256 manifests, evaluating quality/latency, and packaging GitHub Release bundles for Render.

## Profiles (`--profile`)

| Profile | Catalog Scope | Embeddings / PQ | Typical Use |
|---|---|---|---|
| `smoke` | `vote_count >= 500`, cap `2,000` | `128-d`, `PQ M=32`, `IVF 32`, `+int8` | Committed in Git (`training/models_smoke/`) for CI & unit tests (`~13.6 MB`) |
| `medium` | `vote_count >= 50` (~`28k` titles) | `256-d`, `PQ M=64`, `IVF 256`, `+int8` | Fast local experiments |
| `full` | All Released non-adult (`1,217,864` titles) | `384-d`, `PQ M=64`, `IVF 1024` | Production catalog hosted via GitHub Releases (`~608.6 MB` `.tar.gz`) |

## Training Commands

### Full 1.22M Catalog
```powershell
python training\train.py `
  --data ".\data\TMDB_movie_dataset_v11.csv" `
  --output-dir ".\training\models" `
  --profile full
```

### Compact Smoke Bundle (Tests / CI)
```powershell
python training\train.py `
  --data ".\data\TMDB_movie_dataset_v11.csv" `
  --output-dir ".\training\models_smoke" `
  --profile smoke `
  --disable-gpu
```

### Useful Flags
- `--min-votes N`: Override profile minimum vote threshold.
- `--max-movies N`: Optional cap after Bayesian sorting.
- `--include-adult`: Disable default SafeSearch filtering (`adult == False`).
- `--save-int8` / `--no-int8`: Toggle optional `embeddings_int8.npy` generation.
- `--disable-gpu`: Force CPU SVD batch projection even when CUDA is installed.

## Verification, Evaluation & Packaging

```powershell
# Verify SHA-256 manifest checksums
python training\fetch_catalog.py verify --model-dir .\training\models

# Run offline evaluation benchmark (remakes, latency P50, spellcheck, ILD)
python training\evaluate.py --model-dir .\training\models

# Package bundle for GitHub Releases (Method A deployment)
python training\fetch_catalog.py package --model-dir .\training\models --output .\dist\cinematch-catalog-v3.tar.gz
```

## GPU Support (Optional Training Acceleration)

When `torch` with CUDA is installed in your local training environment, `train.py` projects and L2-normalizes SVD batches on GPU automatically. Runtime inference (`recommender/`) does **not** require PyTorch, keeping production container memory around `~133–255 MB` RSS for the full 1.22M catalog.

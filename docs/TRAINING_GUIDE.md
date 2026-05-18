# Training Guide

This guide focuses on training the recommendation model, selecting a catalog size, using GPU acceleration when available, and handling common issues.

![Training And Inference Architecture](../assets/images-for-readme/Architecture.png)

## Dataset Requirements

The trainer expects a single CSV file with TMDB-style columns. The provided workspace dataset already matches this format.

Required columns used by the trainer:

- `title`
- `genres`
- `keywords`
- `production_companies`
- `production_countries`
- `overview`
- `tagline`
- `vote_average`
- `vote_count`
- `status`
- `release_date`
- `imdb_id`
- `poster_path`
- `popularity`
- `original_language`

## What The Trainer Produces

The output model directory contains:

- `movie_metadata.parquet`
- `movie_embeddings.npy`
- `title_to_idx.json`
- `tfidf_vectorizer.pkl`
- `svd_model.pkl`
- `config.json`

The saved embeddings are the active runtime backend for this project.

## Active Broad-Catalog Training Command

```powershell
python training\train.py `
  --data "C:\path\to\TMDB_movie_dataset_v11.csv" `
  --output-dir ".\training\models" `
  --quality-threshold low `
  --n-components 384
```

### Arguments

- `--data`: CSV file path or folder containing `TMDB_movie_dataset_v11.csv`
- `--output-dir`: destination for model artifacts
- `--quality-threshold`: `low`, `medium`, or `high`
- `--max-movies`: optional cap after cleaning and sorting
- `--n-components`: SVD embedding size
- `--disable-gpu`: forces CPU normalization even if CUDA is available

## GPU Support

The trainer uses CUDA only when both of these are true:

1. `torch` is installed with CUDA support
2. `torch.cuda.is_available()` returns `True`

Install GPU support with:

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```

If GPU support is not available, the pipeline falls back to CPU automatically.

## Recommended Configurations

These counts are based on the provided workspace dataset after cleaning and duplicate removal. The exact totals can shift slightly as feature engineering changes.

| Quality tier | Vote threshold | Approximate cleaned titles | Best use |
|--------------|----------------|----------------------------|----------|
| `low` | `>= 5` | `113,152` | Broad catalog with reranked recommendations |
| `medium` | `>= 50` | `26K+` | Smaller but still strong production model |
| `high` | `>= 500` | `6K+` | Fast experiments and stricter popularity bias |

### Broad catalog

```powershell
python training\train.py `
  --data "C:\path\to\TMDB_movie_dataset_v11.csv" `
  --output-dir ".\training\models" `
  --quality-threshold low `
  --n-components 384
```

### Balanced model

```powershell
python training\train.py `
  --data "C:\path\to\TMDB_movie_dataset_v11.csv" `
  --output-dir ".\training\models_medium" `
  --quality-threshold medium `
  --n-components 320
```

### Fast smoke test

```powershell
python training\train.py `
  --data "C:\path\to\TMDB_movie_dataset_v11.csv" `
  --output-dir ".\training\models_smoke" `
  --quality-threshold high `
  --max-movies 2000 `
  --n-components 128
```

## What Changed In Feature Engineering

The current trainer improves broad-catalog quality by:

- weighting keywords and genres more heavily than before
- cleaning overview and tagline text into more consistent tokens
- adding language and release-decade hints
- reducing studio bias compared with earlier versions
- reranking final candidates with rating, vote confidence, popularity, and release-era proximity

## Inference Verification

After training:

```powershell
python training\infer.py --model-dir ".\training\models" --movie "Inception" --count 5
```

You should see:

- backend information
- whether GPU scoring is enabled
- ranked recommendations

## Troubleshooting

### Out of memory during training

Start with these options, in order:

1. Lower `--n-components` from `384` to `320` or `256`
2. Use `quality-threshold medium`
3. Add `--max-movies` for a capped run

Example:

```powershell
python training\train.py `
  --data "C:\path\to\TMDB_movie_dataset_v11.csv" `
  --output-dir ".\training\models_reduced" `
  --quality-threshold medium `
  --n-components 256 `
  --max-movies 15000
```

### Training is slower than expected

Checks:

- verify the CSV is on a local SSD
- verify the GPU package is installed if you expect GPU use
- lower the component count for quicker experiments

### GPU not used

Run:

```powershell
python -c "import torch; print(torch.cuda.is_available())"
nvidia-smi
```

If CUDA is unavailable, the trainer will still complete on CPU.

### The model trains but results still look noisy

This usually means you are looking at raw similarity without enough quality guidance. Fix it by:

1. Keeping the broad low-threshold model but using the current reranking logic
2. Raising the UI or CLI `min_rating` filter for stricter results
3. Switching to `medium` only if you explicitly want a smaller, higher-vote catalog

## Notes For This Workspace

- The current model in [training/models](/C:/Users/ayush/Desktop/Projects/Movie-Recommendation-System/training/models) was trained successfully with GPU normalization enabled.
- The active workspace model keeps the broad low-threshold catalog and uses a 384-dimensional embedding space.
- Inference now applies quality-aware reranking so the large catalog does not rely on raw similarity alone.
- The Django app reads the same embedding artifacts that the CLI uses.

# Project Guide

This guide explains how the training artifacts flow into the web app, how the broad-catalog recommendation strategy works, and how to verify the project locally.

## Architecture

![Architecture Overview](./assets/images-for-readme/Architecture.png)

The project has three main layers:

1. Training pipeline
   [training/train.py](/C:/Users/ayush/Desktop/Projects/Movie-Recommendation-System/training/train.py) loads the dataset, engineers weighted text features, builds TF-IDF vectors, reduces them with SVD, and writes the final model artifacts.

2. Shared recommendation engine
   [recommender/engine.py](/C:/Users/ayush/Desktop/Projects/Movie-Recommendation-System/recommender/engine.py) loads the saved artifacts and serves search plus recommendation queries for both the CLI tool and the Django app.

3. Django interface
   [recommender/views.py](/C:/Users/ayush/Desktop/Projects/Movie-Recommendation-System/recommender/views.py) handles background model loading, health endpoints, autocomplete, and page rendering.

## Why The Backend Uses Embeddings

The original matrix-style approach does not scale well once the catalog becomes large, because a full `n x n` similarity matrix becomes too expensive in memory and storage.

The current project uses saved movie embeddings instead:

- training writes `movie_embeddings.npy`
- the engine loads those embeddings
- each query scores the catalog in embedding space
- the final list is reranked with quality and release-era signals
- GPU acceleration is used when PyTorch with CUDA is available

This keeps the project practical for a large TMDB-derived catalog without forcing the deployed model to shrink to only a few thousand titles.

## Data Flow

### Training

1. Read `TMDB_movie_dataset_v11.csv`
2. Keep released titles above the selected vote threshold
3. Parse list-like metadata columns
4. Build the weighted text soup from genres, keywords, overview, tagline, language, decade, and light studio metadata
5. Fit TF-IDF
6. Fit Truncated SVD
7. Normalize embeddings
8. Save artifacts to `training/models`

### Runtime

1. Django starts
2. The first request triggers background model loading
3. The engine loads metadata, title mappings, config, and embeddings
4. If CUDA is available, the embeddings are uploaded to GPU memory
5. The search endpoint returns autocomplete suggestions
6. The result page requests recommendations from the shared engine
7. The final result list is reranked for quality before rendering

## Model Directory

By default the Django settings point to:

```text
training/models
```

You can override that with the `MODEL_DIR` environment variable.

## Local Development

### Install dependencies

```powershell
python -m pip install -r requirements.txt
```

Optional GPU support:

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```

### Run checks

```powershell
python manage.py check
```

### Train the active broad-catalog model

```powershell
python training\train.py `
  --data "C:\path\to\TMDB_movie_dataset_v11.csv" `
  --output-dir ".\training\models" `
  --quality-threshold low `
  --n-components 384
```

### Start the server

```powershell
python manage.py runserver
```

## Verification Workflow

### CLI inference

```powershell
python training\infer.py --model-dir ".\training\models" --movie "Inception" --count 5
```

### Health endpoint

```text
GET /api/health/
```

Expected result:

- `status` is `healthy`
- `model_loaded` is `true`
- `backend` is `embeddings`

### Search endpoint

```text
GET /api/search/?q=ince
```

Expected result:

- JSON response
- several matching titles
- `count` greater than zero

## Frontend Notes

The current frontend intentionally avoids shipping the full title list to the browser. Autocomplete uses the API instead, which keeps the page responsive even after training a larger model.

The result cards now:

- show similarity as a separate stat chip
- use the card description area for the suggested movie overview
- keep hover motion and poster treatment without relying on a dense or noisy layout

The templates are organized as:

- [recommender/templates/recommender/base.html](/C:/Users/ayush/Desktop/Projects/Movie-Recommendation-System/recommender/templates/recommender/base.html)
- [recommender/templates/recommender/index.html](/C:/Users/ayush/Desktop/Projects/Movie-Recommendation-System/recommender/templates/recommender/index.html)
- [recommender/templates/recommender/result.html](/C:/Users/ayush/Desktop/Projects/Movie-Recommendation-System/recommender/templates/recommender/result.html)
- [recommender/templates/recommender/error.html](/C:/Users/ayush/Desktop/Projects/Movie-Recommendation-System/recommender/templates/recommender/error.html)

Shared styling and behavior live in:

- [static/css/app.css](/C:/Users/ayush/Desktop/Projects/Movie-Recommendation-System/static/css/app.css)
- [static/js/app.js](/C:/Users/ayush/Desktop/Projects/Movie-Recommendation-System/static/js/app.js)

## Troubleshooting

### The server starts but recommendations are not ready immediately

The model loads in a background thread. Check:

- `GET /api/model-status/`
- `GET /api/health/`

`/api/health/` may return a loading state during cold start.

### Search suggestions are empty

The search endpoint returns an empty list while the model is still loading. Wait for `/api/model-status/` to report `loaded: true`.

### GPU is available but not used

Check all of the following:

- `nvidia-smi` shows the GPU
- `python -c "import torch; print(torch.cuda.is_available())"` returns `True`
- the model status or health output reports `gpu_enabled: true`

If any of those fail, the app will fall back to CPU.

## Operational Notes

- The current trained model in this workspace contains 113,152 cleaned titles from the provided dataset using the low threshold.
- The active model uses a 384-dimensional embedding space and quality-aware reranking.
- The app UI applies a minimum-rating filter for user-facing recommendations.
- There is no `.git` directory in the current workspace snapshot, so there is no local commit history here to remove.

# Movie Recommendation System

A Django-based movie recommendation app that trains a scalable content model from TMDB metadata and serves fast search plus recommendation results through a polished web interface.

![Project Logo](./assets/images-for-readme/Logo.png)

![Project Header](./assets/images-for-readme/Header.png)

## Overview

This project uses a broad-catalog embedding pipeline rather than a full movie-to-movie similarity matrix. The current setup is designed to keep a large usable catalog while improving recommendation quality through better feature engineering and quality-aware reranking.

During training, the system:

1. Loads TMDB metadata from a single CSV file.
2. Builds a weighted text representation from genres, keywords, overview text, tagline tokens, country, language, decade, and light production context.
3. Vectorizes that representation with TF-IDF.
4. Reduces the feature space with Truncated SVD.
5. Normalizes the final movie embeddings and saves compact artifacts for inference.

At runtime, the engine:

1. Loads the saved embeddings.
2. Finds the nearest candidates by semantic similarity.
3. Reranks them using rating, vote confidence, popularity, and release-era proximity.
4. Returns cleaner recommendation lists without shrinking the training catalog to a tiny subset.

## Current Workspace Model

The active model in [training/models](/C:/Users/ayush/Desktop/Projects/Movie-Recommendation-System/training/models) was trained from `TMDB_movie_dataset_v11.csv` with:

- `quality_threshold=low`
- `n_components=384`
- GPU normalization enabled
- quality-aware reranking enabled in inference
- 113,152 cleaned titles in the final model

## Highlights

- Django web app with search, result pages, and health endpoints
- API-backed autocomplete instead of shipping the full title list to the browser
- Broad-catalog training with improved feature engineering
- GPU-assisted normalization and scoring when CUDA-enabled PyTorch is installed
- Result cards that show overview excerpts and a separate similarity stat
- Model artifacts stored under `training/models` by default

## Quick Start

### 1. Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

Optional GPU package:

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```

### 3. Train the model

```powershell
python training\train.py `
  --data "C:\path\to\TMDB_movie_dataset_v11.csv" `
  --output-dir ".\training\models" `
  --quality-threshold low `
  --n-components 384
```

### 4. Start the app

```powershell
python manage.py runserver
```

Open [http://localhost:8000](http://localhost:8000).

## CLI Inference

```powershell
python training\infer.py --model-dir ".\training\models" --movie "Inception" --count 5
```

## Model Artifacts

After training, the default model directory contains:

- `movie_metadata.parquet`
- `movie_embeddings.npy`
- `title_to_idx.json`
- `tfidf_vectorizer.pkl`
- `svd_model.pkl`
- `config.json`

The active recommendation backend uses `movie_embeddings.npy`.

## API Endpoints

- `GET /api/search/?q=<query>`: autocomplete results
- `GET /api/model-status/`: background model loading status
- `GET /api/health/`: health and backend metadata

## Recommendation Quality Notes

The active setup keeps the broad low-threshold catalog, but the engine does not rely on raw similarity alone. It blends semantic similarity with rating, vote confidence, popularity, and gentle release-era proximity, while the web UI still applies a baseline minimum-rating filter for user-facing results.

## Project Structure

```text
Movie-Recommendation-System/
├── movie_recommendation/          Django project settings
├── recommender/                  App views, engine, templates
├── static/                       CSS, JavaScript, frontend assets
├── training/
│   ├── guide.md                  Training documentation
│   ├── infer.py                  CLI inference helper
│   ├── train.py                  Training pipeline
│   └── models/                   Trained model artifacts
├── PROJECT_GUIDE.md              Technical guide
├── README.md                     Project overview
└── requirements.txt              Python dependencies
```

## Documentation

- [PROJECT_GUIDE.md](/C:/Users/ayush/Desktop/Projects/Movie-Recommendation-System/PROJECT_GUIDE.md)
- [training/guide.md](/C:/Users/ayush/Desktop/Projects/Movie-Recommendation-System/training/guide.md)

## License

This project is licensed under the MIT License. See [LICENSE](/C:/Users/ayush/Desktop/Projects/Movie-Recommendation-System/LICENSE).

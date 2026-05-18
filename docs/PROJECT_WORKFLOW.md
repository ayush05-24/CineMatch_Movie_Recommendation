# CineMatch: Project Workflow

This document outlines the workflow and architecture of CineMatch, detailing how data flows from a raw CSV file to a polished web interface.

## System Architecture

The recommendation system consists of three primary components:

1. **Training Pipeline**: Ingests dataset, extracts features, builds TF-IDF matrix, applies SVD, and saves embeddings.
2. **Recommendation Engine**: A shared backend that loads artifacts to compute similarities and rerank results based on quality signals.
3. **Django Web Application**: The front-facing interface that exposes API endpoints, background tasks, and renders the UI.

### Workflow Diagram

```mermaid
graph TD
    A[TMDB Dataset CSV] -->|Feature Engineering| B(TF-IDF Vectorization)
    B -->|Dimensionality Reduction| C(Truncated SVD)
    C -->|Normalization & Saving| D[(Model Artifacts: Embeddings, Metadata)]
    
    D -.->|Background Loading| E[Django Web App API]
    E -->|Search Query| F{Recommendation Engine}
    F -->|Calculate Cosine Similarity| G[Raw Candidates]
    G -->|Quality Reranking| H[Final Recommendations]
    H -->|Render| I[Web UI Results]
```

> **Nano Banana Prompt (for generating a custom architectural diagram):**
> *"A sleek, modern, futuristic system architecture diagram for an AI-powered CineMatch engine called 'CineMatch'. The diagram should show a data pipeline flowing from a 'Database/CSV' icon, through a glowing 'Machine Learning / SVD' processor node, into a central 'Django Backend' server, and finally displaying on a clean 'Web UI' interface. Use neon blue and purple accents on a dark tech background, with glowing data streams connecting the nodes."*

## Data Flow Breakdown

### 1. Training Phase
- **Data Loading**: Reads `data/TMDB_movie_dataset_v11.csv`.
- **Cleaning**: Filters for released movies with a minimum number of votes.
- **Feature Engineering**: Combines genres, keywords, overview, tagline, language, and decade into a weighted "text soup".
- **Vectorization**: Uses `TfidfVectorizer` to convert text into numerical format.
- **Dimensionality Reduction**: Uses `TruncatedSVD` to reduce feature space (e.g., 384 components) to prevent memory issues with a large catalog.
- **Artifact Generation**: Saves normalized embeddings, metadata, and JSON mapping files to the `training/models` directory.

### 2. Runtime Phase (Backend)
- **Startup**: Django initializes and begins loading the 113,152 movie embeddings into memory (or GPU if available) via a background thread to ensure fast boot times.
- **Search API (`/api/search/`)**: Provides fast autocomplete results based on title matching.
- **Inference**: When a user selects a movie, the engine retrieves its embedding, calculates similarity against all other embeddings, and extracts the nearest neighbors.
- **Reranking**: The nearest neighbors are reranked using a blended score incorporating similarity, TMDB rating, popularity, and vote count to ensure high-quality recommendations instead of obscure niche matches.

### 3. Frontend Experience
- **UI Interaction**: The frontend, built with HTML/CSS/JS, makes asynchronous requests to the Django backend.
- **Display**: Results are rendered beautifully with poster images, overview snippets, and similarity scores.

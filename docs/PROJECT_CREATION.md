# CineMatch: Project Creation Journey

**Author:** Ayush Ranjan

Building CineMatch was an iterative process aimed at solving common problems found in standard recommendation engines, primarily scalability and recommendation quality.

## How It Was Created

The project started with a simple goal: build a content-based recommendation system using the TMDB dataset. 

1. **Initial Prototype**: The first version likely used a full `n x n` cosine similarity matrix. While easy to implement, it quickly failed as the dataset grew. A 100,000+ movie catalog requires massive memory just to hold the matrix.
2. **Shift to Embeddings**: To solve the memory issue, the architecture shifted to generating and storing 1D embeddings per movie (using TF-IDF + Truncated SVD). At runtime, similarity is calculated on-the-fly against the query embedding. This approach drastically reduced memory overhead and allowed the entire catalog to be used.
3. **Quality Engineering**: Early versions returned obscure or low-quality movies simply because their plot descriptions were similar. The feature engineering was overhauled to weight genres and keywords more heavily, and a post-similarity reranking algorithm was introduced to favor movies with higher ratings and popularity.
4. **Web Integration**: Django was chosen for the backend due to its robust architecture. Background loading was implemented so the web server could start instantly while the heavy embeddings loaded asynchronously.

## Problems Faced & Solutions

### 1. Out of Memory (OOM) Errors During Training
- **Problem**: Generating a TF-IDF matrix for 113,152 movies and applying SVD consumed too much RAM.
- **Solution**: Truncated SVD was implemented with randomized solvers, and the vocabulary size was capped depending on dataset size. Embeddings were also cast to `float16` to halve the memory footprint.

### 2. "Cold Start" Server Blocking
- **Problem**: Loading the `movie_embeddings.npy` file took several seconds, blocking Django from starting and serving other requests.
- **Solution**: The model loading logic was moved into a background thread. Health endpoints (`/api/health/`) were added so the frontend could show a loading state until the engine was ready.

### 3. Poor Recommendation Quality (The "Sequel Problem")
- **Problem**: A raw cosine similarity search would sometimes return completely unknown, low-rated movies just because they shared keywords.
- **Solution**: Introduced a `quality_score` metric combining `vote_average` and `vote_count` (log-scaled). The engine now reranks the top raw semantic matches using a weighted blend of similarity and quality.

## Future Improvements

- **Collaborative Filtering**: Incorporate user ratings to provide personalized recommendations (hybrid model) rather than purely content-based.
- **Deep Learning Embeddings**: Replace TF-IDF/SVD with transformer-based embeddings (like BERT or SentenceTransformers) for better semantic understanding of movie overviews.
- **User Accounts**: Allow users to log in, save favorite movies, and create watchlists.
- **Dockerization**: Containerize the entire application (Django + Redis + Nginx) for easier deployment and scaling.
- **Real-time Updates**: Implement a pipeline to fetch new movie releases from the TMDB API weekly and update the embeddings without a full retraining cycle.

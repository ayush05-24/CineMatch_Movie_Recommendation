<div align="center">
  <img src="./assets/images-for-readme/Logo.png" alt="CineMatch Logo" width="120" />

  # CineMatch: AI-Powered Movie Recommender
  **A scalable, ML-driven content recommendation engine engineered for production environments.**

  <p align="center">
    <a href="https://github.com/ayush05-24/CineMatch_Movie_Recommendation/stargazers"><img src="https://img.shields.io/github/stars/ayush05-24/CineMatch_Movie_Recommendation?style=for-the-badge&color=007EC6&logo=github" alt="Stars" /></a>
    <a href="https://github.com/ayush05-24/CineMatch_Movie_Recommendation/network/members"><img src="https://img.shields.io/github/forks/ayush05-24/CineMatch_Movie_Recommendation?style=for-the-badge&color=007EC6&logo=github" alt="Forks" /></a>
    <a href="https://github.com/ayush05-24/CineMatch_Movie_Recommendation/issues"><img src="https://img.shields.io/github/issues/ayush05-24/CineMatch_Movie_Recommendation?style=for-the-badge&color=007EC6&logo=github" alt="Issues" /></a>
    <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge&color=007EC6" alt="License" /></a>
    <a href="https://www.djangoproject.com/"><img src="https://img.shields.io/badge/Django-6.0.4-092E20?style=for-the-badge&logo=django" alt="Django" /></a>
    <a href="https://scikit-learn.org/"><img src="https://img.shields.io/badge/scikit--learn-1.7.2-F7931E?style=for-the-badge&logo=scikit-learn" alt="Scikit-Learn" /></a>
  </p>
</div>

---

## 📖 3. Overview

**CineMatch** is an enterprise-grade movie recommendation system built to solve the scalability bottleneck of traditional `n x n` similarity matrices. As movie catalogs grow into the hundreds of thousands, brute-force similarity calculations lead to Out-Of-Memory (OOM) failures and unacceptable latency. 

CineMatch solves this by engineering a **broad-catalog embedding pipeline**. We extract high-dimensional semantic features from TMDB metadata (genres, plot overviews, keywords), vectorize them via TF-IDF, compress the latent space using Truncated SVD, and perform extremely fast cosine-similarity lookups on normalized PyTorch/Numpy tensors. The result is a sub-millisecond query engine powering a sleek, interactive Django-backed web interface.

### Real-World Use Cases
- **Streaming Platforms**: Content-based recommendations for VOD services.
- **Entertainment Portals**: Discovering obscure titles related to mainstream hits.
- **Data Engineering**: A blueprint for building scalable NLP pipelines and background-loaded ML services.

---

## 🚀 4. Live Demo

- **Live URL**: 
- **Demo Video**:

  ![Demo Video Preview](assets/demo.gif)
- **API Documentation**: `http://localhost:8000/api/health/` (Local)

---

## 📸 5. Screenshots / Preview

<div align="center">
  <img src="./assets/images-for-readme/Header.png" alt="Desktop UI Preview" width="100%" style="border-radius: 8px; margin-bottom: 15px;" />
  <p><i>Modern, responsive hero section with dynamic search and auto-complete.</i></p>
</div>

<details>
<summary><b>Click to view more screenshots</b></summary>
<br>

### Autocomplete Dropdown
<img src="./assets/images-for-readme/autocomplete.png" alt="Autocomplete Preview" width="100%" style="border-radius: 8px; margin-bottom: 15px;" />

### Results Page
<img src="./assets/images-for-readme/results.png" alt="Results Page Preview" width="100%" style="border-radius: 8px; margin-bottom: 15px;" />

</details>

---

## ✨ 6. Features

### Core Features
- 🔍 **Lightning-fast Autocomplete**: API-backed search instantly resolves titles from a 113,152+ movie catalog.
- 🎯 **Semantic Recommendation Engine**: Connects movies through latent space relationships rather than generic tags.
- 📊 **Quality-Aware Reranking**: Blends cosine similarity with log-scaled vote counts and ratings to prevent highly similar but obscure/garbage titles from surfacing.

### Advanced Features
- ⚡ **Asynchronous Model Loading**: ML models load into memory via a background thread, preventing web-server blocking and ensuring zero-downtime boots.
- 📉 **SVD Dimensionality Reduction**: Compresses TF-IDF arrays into 384-dimension `float16` embeddings, reducing RAM usage by 90%.
- 🎛 **GPU Normalization Support**: Automatically detects CUDA and utilizes PyTorch for high-speed tensor normalization during training.

### Developer Features
- 🛠 **Modular ML Pipeline**: Decoupled `train.py` script makes tweaking hyperparameters trivial.
- 🩺 **Health & Status Endpoints**: Easily monitor background model loading progress via REST APIs.

---

## 🛠 7. Tech Stack

| Category | Technology |
|---|---|
| **Frontend** | HTML5, Vanilla CSS3, Vanilla JS (No build-step needed) |
| **Backend** | Python 3.11+, Django 6.0 |
| **Machine Learning** | Scikit-Learn (TF-IDF, SVD), NumPy, Pandas, PyTorch (Optional) |
| **Data Storage** | SQLite (Django), Parquet & `.npy` (Model Artifacts) |
| **Tools** | NLTK (Stemming), Whitenoise (Static files) |

---

## 🏗 8. Architecture

CineMatch is built with a separated ML Pipeline and Web Server. 

### System Flow
1. **Data Ingestion**: Raw TMDB CSV is parsed and cleaned.
2. **Feature Engineering**: NLP extracts tokens; SVD creates `movie_embeddings.npy`.
3. **Application Boot**: Django starts; Engine loads `.npy` arrays into memory asynchronously.
4. **Client Request**: User types in UI -> Autocomplete hits `/api/search/`.
5. **Inference**: User selects movie -> Engine calculates dot product against 113,152 vectors -> Reranks via quality score -> Returns JSON to Django View.

```mermaid
graph TD
    A[TMDB Dataset CSV] -->|Feature Engineering| B(TF-IDF Vectorization)
    B -->|Dimensionality Reduction| C(Truncated SVD)
    C -->|Normalization| D[(Embeddings & Parquet)]
    
    D -.->|Async Thread Load| E[Django Backend]
    E -->|REST API| F{Recommendation Engine}
    F -->|Cosine Similarity + Rerank| G[Top N Candidates]
    G -->|Render| H[Frontend UI]
```

---

## 📂 9. Folder Structure

```text
CineMatch/
├── docs/                        # Comprehensive Markdown documentation
├── movie_recommendation/        # Django Core Settings
├── recommender/                 # Django App (Views, API, ML Engine wrapper)
│   ├── templates/               # HTML Views
│   └── engine.py                # Embedding inference logic
├── static/                      # CSS/JS and Images
├── training/                    # Machine Learning Pipeline
│   ├── train.py                 # Core training script
│   ├── infer.py                 # CLI inference testing
│   └── models/                  # Generated SVD and .npy artifacts
├── data/                        # TMDB CSV files (Ignored in Git)
├── manage.py                    # Django entry point
└── requirements.txt             # Pip dependencies
```

---

## 💻 10. Installation

Ensure you have Python 3.10+ installed.

```bash
# 1. Clone the repository
git clone https://github.com/ayush05-24/CineMatch_Movie_Recommendation.git
cd CineMatch_Movie_Recommendation

# 2. Create and activate virtual environment
python -m venv venv
# Windows:
.\venv\Scripts\Activate.ps1
# macOS/Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download and place the dataset
# Ensure TMDB_movie_dataset_v11.csv is placed inside the /data directory.

# 5. Train the Model
python training\train.py --data ".\data\TMDB_movie_dataset_v11.csv" --output-dir ".\training\models" --quality-threshold low --n-components 384

# 6. Run migrations & start server
python manage.py migrate
python manage.py runserver
```

---

## ⚙️ 11. Environment Variables

Create a `.env` file in the root directory. *(Currently, the app requires minimal env setup for local dev)*

```env
DEBUG=True
SECRET_KEY=your_django_secret_key
MODEL_DIR=./training/models
ALLOWED_HOSTS=127.0.0.1,localhost
```

---

## 🚀 12. Running The Project

### Development
```bash
python manage.py runserver
```
### ML CLI Inference Testing
Test the model directly from the terminal without starting Django:
```bash
python training\infer.py --model-dir ".\training\models" --movie "Interstellar" --count 5
```

---

## 📡 13. API Documentation

| Endpoint | Method | Description | Response |
|---|---|---|---|
| `/api/health/` | `GET` | Checks if the server is up and model is loaded. | `{"status": "healthy", "model_loaded": true}` |
| `/api/model-status/` | `GET` | Tracks the background loading thread progress. | `{"status": "ready", "progress": 100}` |
| `/api/search/?q={query}` | `GET` | Autocomplete resolution for the frontend search bar. | `["Inception", "Interstellar"]` |

---

## 🔐 14. Authentication & Security

This project currently operates as a public-facing recommendation portal. 
- **No Auth Required**: Designed for anonymous data exploration.
- **Security Context**: Standard Django CSRF protection is enabled for all form submissions (search queries). API endpoints are rate-limit ready.

---

## 🗄 15. Database Design

CineMatch uses a hybrid data approach:
1. **SQLite / PostgreSQL**: Used by Django for standard relational data, session management, and future user models.
2. **Parquet & NumPy (In-Memory)**: The core 113,152 movie catalog and 384-dimensional embeddings are loaded straight into memory (RAM/GPU) bypassing standard SQL entirely. This allows for vectorized operations which are exponentially faster than SQL `JOIN`s or standard text-search for recommendation tasks.

---

## ⚡ 16. Performance Optimizations

- **Float16 Downcasting**: Model embeddings are cast to `np.float16`, reducing the memory footprint from ~350MB to ~175MB.
- **Background Threading**: Embedding artifacts are loaded via `threading.Thread` on server startup. The UI remains responsive and returns a loading skeleton until the tensor matrix is ready.
- **Sparse Matrix Factorization**: `TruncatedSVD` is used over Dense PCA to handle highly sparse TF-IDF text features efficiently.

---

## 🌍 17. Deployment

This project is optimized for deployment on platforms like **Render**, **Railway**, or **Heroku**.

1. A `render.yaml` blueprint is included for easy PaaS deployment.
2. `gunicorn` and `whitenoise` are configured in `requirements.txt` for production-grade WSGI serving and static file compression (Brotli).

---

## 🧪 18. Testing

*(Testing suite is currently under active development)*
- Unit testing for `engine.py` matrix operations.
- Endpoint validation for the search API.

Run checks via:
```bash
python manage.py check
```

---

## 🗺 19. Roadmap

- [x] SVD-based matrix reduction
- [x] Background async model loading
- [x] Quality-aware reranking metric
- [ ] Move model artifacts to AWS S3 for distributed deployment
- [ ] Integrate Collaborative Filtering (User-based)
- [ ] Dockerize application (PostgreSQL + Redis + Django)
- [ ] Add User Accounts and Watchlists

---

## 🤝 20. Contributing

Contributions are what make the open source community such an amazing place to learn, inspire, and create. Any contributions you make are **greatly appreciated**.

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 21. License

Distributed under the MIT License. See `LICENSE` for more information.

---

## 📫 22. Contact

**Ayush Ranjan**  
- **GitHub**: [@ayush05-24](https://github.com/ayushr)
- **LinkedIn**: [Ayush Ranjan](https://linkedin.com/in/ayush05-24)
- **Email**: ayushranjan014@gmail.com
---

> **Note**: For deep dives into the ML architecture, check the [Training Guide](docs/TRAINING_GUIDE.md) and [Project Workflow](docs/PROJECT_WORKFLOW.md).

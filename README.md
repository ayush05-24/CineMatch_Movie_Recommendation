# CineMatch: AI-Powered Movie Recommender

**Author:** Ayush Ranjan

A Django-based movie recommendation app that trains a scalable content model from TMDB metadata and serves fast search plus recommendation results through a polished web interface.

![Project Logo](./assets/images-for-readme/Logo.png)

![Project Header](./assets/images-for-readme/Header.png)

## Overview

This project uses a broad-catalog embedding pipeline rather than a full movie-to-movie similarity matrix. The current setup is designed to keep a large usable catalog while improving recommendation quality through better feature engineering and quality-aware reranking.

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

### 3. Train the model

```powershell
python training\train.py `
  --data ".\data\TMDB_movie_dataset_v11.csv" `
  --output-dir ".\training\models" `
  --quality-threshold low `
  --n-components 384
```

### 4. Start the app

```powershell
python manage.py runserver
```

Open [http://localhost:8000](http://localhost:8000).

## Documentation

Comprehensive documentation has been moved to the `docs/` folder:

- [Documentation Index](docs/README.md)
- [Project Workflow](docs/PROJECT_WORKFLOW.md)
- [Project Creation & Challenges](docs/PROJECT_CREATION.md)
- [Project Guide](docs/PROJECT_GUIDE.md)
- [Training Guide](docs/TRAINING_GUIDE.md)

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).


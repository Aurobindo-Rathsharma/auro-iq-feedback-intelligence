# Auro IQ — AI-Powered Customer Feedback Intelligence System

Full-stack deep learning web application that classifies customer reviews as **Positive**, **Neutral**, or **Negative**, computes sentiment confidence scores, stores predictions in SQL, visualizes analytics with Chart.js, and exposes a Django REST Framework API.

## Tech Stack
- **ML / NLP:** TensorFlow / Keras (`Embedding` + `LSTM` + `Dense` softmax), Pandas, NumPy, scikit-learn
- **Backend & API:** Python 3.12, Django, Django REST Framework
- **Database:** SQLite (default) or MySQL (via environment variables)
- **Frontend:** HTML5, CSS3, JavaScript, Bootstrap 5, Chart.js

## Project Structure
```text
feedback_intelligence/
├── config/                 # Django settings, URLs, WSGI
├── data/
│   ├── generate_dataset.py # Generates balanced labeled customer review dataset
│   ├── customer_reviews.csv
│   └── sample_upload_reviews.csv
├── feedback/               # Django app (SQL models, DRF API, dashboard views, tests)
├── ml/
│   ├── preprocess.py       # Shared text cleaning and contraction expansion
│   ├── train_model.py      # Trains & evaluates Embedding + LSTM model, saves .keras
│   └── artifacts/          # Saved sentiment_model.keras, tokenizer.json, model_metadata.json
├── static/                 # Custom CSS and dashboard Chart.js / fetch logic
├── manage.py
└── requirements.txt
```

## Quick Start

1. **Activate virtual environment:**
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. **Generate dataset & train the TensorFlow LSTM model:**
   ```powershell
   python data/generate_dataset.py
   python ml/train_model.py
   ```
3. **Run database migrations & tests:**
   ```powershell
   python manage.py migrate
   python manage.py test
   ```
4. **Start the Django server:**
   ```powershell
   python manage.py runserver
   ```
   Open `http://127.0.0.1:8000/` in your browser.

## REST API Endpoints

- `POST /api/predict/` — Classify a single review:
  ```json
  {"review_text": "Fast shipping and excellent quality!"}
  ```
- `POST /api/batch-predict/` — Classify a JSON `{"reviews": [...]}` payload or multipart `.csv` upload (`file`)
- `GET /api/history/?sentiment=Positive&q=shipping&limit=50` — Query stored SQL predictions
- `DELETE /api/history/<id>/` — Delete a record
- `GET /api/stats/` — Aggregate distribution, confidence metrics, and held-out model evaluation metrics

## Generative AI Suite Endpoints
- `POST /api/genai/summarize/` — AI Review Summarization
- `GET /api/genai/root-causes/` — AI Root Cause Analysis for negative reviews
- `POST /api/genai/generate-reply/` — Policy-grounded AI Response Generator
- `POST /api/genai/ask/` — Conversational Analytics Assistant over live SQL metrics
- `POST /api/genai/rag/` & `GET/POST /api/genai/knowledge-docs/` — RAG Knowledge Assistant over company policies in `knowledge_docs/`
- `GET /api/genai/recommendations/` — Prioritized AI Improvement Recommendations

*(Runs out of the box via the built-in Local NLP & TF-IDF RAG Engine; optionally set `GEMINI_API_KEY` to enable Google Gemini LLM generation.)*

## Optional MySQL Configuration
Set the following environment variables before running `manage.py`:
- `DB_ENGINE=mysql`
- `DB_NAME=feedback_intelligence`
- `DB_USER=<your_user>`
- `DB_PASSWORD=<your_password>`
- `DB_HOST=127.0.0.1`
- `DB_PORT=3306`

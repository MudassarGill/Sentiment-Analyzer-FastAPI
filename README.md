# Sentiment Analyzer API (FastAPI)

A machine learning project that analyzes the sentiment of text (Positive / Neutral / Negative) using a Random Forest classifier with TF-IDF features, served via a FastAPI backend.

## Project Structure

```
Sentiment-Analyzer-FastAPI/
├── Data/
│   └── Twitter_Data.csv          # Cleaned Twitter dataset
├── model/
│   ├── preprocessing.py          # Data loading, TF-IDF vectorization
│   └── train.py                  # Train & save the Random Forest model
├── src/
│   ├── __init__.py
│   ├── endpoint.py               # FastAPI app with /health and /predict routes
│   └── pydantic_model.py         # Request schema (TextInput)
├── frontend.html                 # Web UI for sentiment analysis
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the Model

This will read `Data/Twitter_Data.csv`, train a Random Forest model, and save `sentiment_model.pkl` + `vectorizer.pkl` inside `Data/`.

```bash
python model/train.py
```

### 3. Run the API Server

```bash
uvicorn src.endpoint:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at: **http://localhost:8000**

## API Endpoints

### Health Check

```
GET /health
```

**Response:**
```json
{
  "status": "ok",
  "model_version": "1.0.0",
  "message": "Sentiment Analyzer API is running"
}
```

### Predict Sentiment

```
POST /predict
```

**Request Body:**
```json
{
  "text": "I love this product, it's amazing!"
}
```

**Response:**
```json
{
  "text": "I love this product, it's amazing!",
  "predicted_category": "1",
  "confidence": 0.85,
  "class_probabilities": {"-1": 0.05, "0": 0.10, "1": 0.85}
}
```

## Interactive Docs

Once the server is running, visit:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

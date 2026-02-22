import os
import sys
import pickle
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.pydantic_model import TextInput

app = FastAPI(
    title="Sentiment Analyzer API",
    description="This API predicts the sentiment category (Positive / Neutral / Negative) of input text using Random Forest.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Resolve paths relative to the project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "Data")

with open(os.path.join(DATA_DIR, "sentiment_model.pkl"), "rb") as f:
    model = pickle.load(f)

with open(os.path.join(DATA_DIR, "vectorizer.pkl"), "rb") as f:
    vectorizer = pickle.load(f)

MODEL_VERSION = "1.0.0"


@app.get("/health")
def health_check():
    """Check API health and model status."""
    return {
        "status": "ok",
        "model_version": MODEL_VERSION,
        "message": "Sentiment Analyzer API is running"
    }


@app.post("/predict")
def predict_sentiment(data: TextInput):
    # Transform text
    text_vector = vectorizer.transform([data.text])

    # Prediction
    prediction = model.predict(text_vector)[0]

    # Confidence (probability)
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(text_vector)[0]
        classes = model.classes_
        confidence = float(np.max(probabilities))
        # Build class probability dict
        class_probabilities = {str(cls): float(prob) for cls, prob in zip(classes, probabilities)}
    else:
        confidence = 1.0
        class_probabilities = {str(prediction): 1.0}

    return {
        "text": data.text,
        "predicted_category": str(prediction),
        "confidence": confidence,
        "class_probabilities": class_probabilities
    }
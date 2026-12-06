"""ML inference, CSV parsing, and analytics aggregation services."""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from typing import IO, Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import tensorflow as tf
from django.conf import settings
from django.db.models import Avg, Count
from tensorflow.keras.preprocessing.text import tokenizer_from_json
from tensorflow.keras.utils import pad_sequences

from feedback.models import FeedbackAnalysis
from ml.preprocess import INDEX_TO_LABEL, clean_text

CANDIDATE_REVIEW_COLUMNS = (
    "review_text",
    "review",
    "feedback",
    "text",
    "comment",
    "comments",
    "message",
    "body",
)


@dataclass(frozen=True)
class PredictionResult:
    review_text: str
    cleaned_text: str
    sentiment: str
    confidence: float
    prob_negative: float
    prob_neutral: float
    prob_positive: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "review_text": self.review_text,
            "cleaned_text": self.cleaned_text,
            "sentiment": self.sentiment,
            "confidence": round(self.confidence, 4),
            "confidence_pct": round(self.confidence * 100.0, 2),
            "probabilities": {
                "Negative": round(self.prob_negative, 4),
                "Neutral": round(self.prob_neutral, 4),
                "Positive": round(self.prob_positive, 4),
            },
        }


class SentimentPredictor:
    """Thread-safe lazy singleton wrapping the saved Keras model and tokenizer."""

    _lock = threading.Lock()
    _instance: SentimentPredictor | None = None

    def __init__(self) -> None:
        if not settings.ML_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Trained Keras model not found at {settings.ML_MODEL_PATH}. "
                "Run `python ml/train_model.py` first."
            )
        if not settings.ML_TOKENIZER_PATH.exists():
            raise FileNotFoundError(
                f"Tokenizer JSON not found at {settings.ML_TOKENIZER_PATH}. "
                "Run `python ml/train_model.py` first."
            )

        self.model = tf.keras.models.load_model(settings.ML_MODEL_PATH)
        self.tokenizer = tokenizer_from_json(
            settings.ML_TOKENIZER_PATH.read_text(encoding="utf-8")
        )
        self.metadata: dict[str, Any] = {}
        if settings.ML_METADATA_PATH.exists():
            self.metadata = json.loads(
                settings.ML_METADATA_PATH.read_text(encoding="utf-8")
            )
        self.max_len = int(self.metadata.get("max_sequence_length", 48))

        raw_map = self.metadata.get("index_to_label")
        if raw_map:
            self.index_to_label = {int(k): v for k, v in raw_map.items()}
        else:
            self.index_to_label = dict(INDEX_TO_LABEL)

    @classmethod
    def get_instance(cls) -> SentimentPredictor:
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def predict_single(self, text: str) -> PredictionResult:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Review text cannot be empty.")
        cleaned = clean_text(text)
        if not cleaned:
            raise ValueError("Review text must contain meaningful words or numbers.")
        return self.predict_batch([text])[0]

    def predict_batch(self, texts: list[str]) -> list[PredictionResult]:
        if not texts:
            return []

        cleaned_pairs: list[tuple[str, str]] = []
        for raw in texts:
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError("Batch contains an empty review.")
            cleaned = clean_text(raw)
            if not cleaned:
                raise ValueError("Batch contains a review with no recognizable tokens.")
            cleaned_pairs.append((raw.strip(), cleaned))

        sequences = self.tokenizer.texts_to_sequences([c for _, c in cleaned_pairs])
        padded = pad_sequences(
            sequences,
            maxlen=self.max_len,
            padding="post",
            truncating="post",
        )
        probs_matrix = self.model.predict(padded, verbose=0)

        results: list[PredictionResult] = []
        for (raw_text, cleaned), probs in zip(cleaned_pairs, probs_matrix):
            prob_list = [float(p) for p in probs]
            pred_idx = int(np.argmax(probs))
            sentiment = self.index_to_label[pred_idx]
            confidence = float(probs[pred_idx])
            results.append(
                PredictionResult(
                    review_text=raw_text,
                    cleaned_text=cleaned,
                    sentiment=sentiment,
                    confidence=confidence,
                    prob_negative=prob_list[0],
                    prob_neutral=prob_list[1],
                    prob_positive=prob_list[2],
                )
            )
        return results


def get_model_metadata() -> dict[str, Any]:
    if settings.ML_METADATA_PATH.exists():
        return json.loads(settings.ML_METADATA_PATH.read_text(encoding="utf-8"))
    return {}


def parse_csv_reviews(file_obj: IO[bytes] | IO[str]) -> tuple[list[str], int, str]:
    """Extract non-empty customer reviews from an uploaded CSV file."""
    try:
        df = pd.read_csv(file_obj)
    except Exception as exc:
        raise ValueError(f"Could not parse CSV file: {exc}") from exc

    if df.empty:
        raise ValueError("The uploaded CSV file contains no rows.")

    lower_col_map = {str(col).strip().lower(): col for col in df.columns}
    chosen_col = None
    for candidate in CANDIDATE_REVIEW_COLUMNS:
        if candidate in lower_col_map:
            chosen_col = lower_col_map[candidate]
            break

    if chosen_col is None:
        text_cols = [col for col in df.columns if df[col].dtype == object]
        chosen_col = text_cols[0] if text_cols else df.columns[0]

    reviews: list[str] = []
    skipped = 0
    for val in df[chosen_col].tolist():
        if pd.isna(val):
            skipped += 1
            continue
        text = str(val).strip()
        if not text or not clean_text(text):
            skipped += 1
            continue
        reviews.append(text)

    if not reviews:
        raise ValueError(
            f"No valid non-empty reviews were found in column '{chosen_col}'."
        )
    return reviews, skipped, str(chosen_col)


def save_predictions(
    results: list[PredictionResult],
    source: str,
    batch_name: str = "",
) -> list[FeedbackAnalysis]:
    """Persist prediction results to SQLite/MySQL via Django ORM."""
    objects = [
        FeedbackAnalysis(
            review_text=item.review_text,
            cleaned_text=item.cleaned_text,
            sentiment=item.sentiment,
            confidence=item.confidence,
            prob_negative=item.prob_negative,
            prob_neutral=item.prob_neutral,
            prob_positive=item.prob_positive,
            source=source,
            batch_name=batch_name,
        )
        for item in results
    ]
    return FeedbackAnalysis.objects.bulk_create(objects)


def compute_dashboard_stats() -> dict[str, Any]:
    """Aggregate sentiment distribution, average confidence, and recent trends."""
    queryset = FeedbackAnalysis.objects.all()
    total = queryset.count()

    counts = {
        "Positive": 0,
        "Neutral": 0,
        "Negative": 0,
    }
    for row in queryset.values("sentiment").annotate(total=Count("id")):
        if row["sentiment"] in counts:
            counts[row["sentiment"]] = row["total"]

    avg_conf = queryset.aggregate(avg=Avg("confidence"))["avg"] or 0.0

    source_counts = {"web": 0, "csv": 0, "api": 0}
    for row in queryset.values("source").annotate(total=Count("id")):
        if row["source"] in source_counts:
            source_counts[row["source"]] = row["total"]

    percentages = {
        key: round((val / total) * 100.0, 1) if total else 0.0
        for key, val in counts.items()
    }

    avg_conf_by_sentiment = {"Positive": 0.0, "Neutral": 0.0, "Negative": 0.0}
    for row in queryset.values("sentiment").annotate(avg=Avg("confidence")):
        if row["sentiment"] in avg_conf_by_sentiment and row["avg"] is not None:
            avg_conf_by_sentiment[row["sentiment"]] = round(float(row["avg"]) * 100.0, 1)

    return {
        "total_reviews": total,
        "counts": counts,
        "percentages": percentages,
        "avg_confidence_pct": round(float(avg_conf) * 100.0, 1),
        "avg_confidence_by_sentiment": avg_conf_by_sentiment,
        "source_counts": source_counts,
        "model_metadata": get_model_metadata(),
    }

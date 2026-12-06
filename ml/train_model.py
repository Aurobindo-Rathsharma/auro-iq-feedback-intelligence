"""Train, evaluate, and export the TensorFlow Embedding + LSTM sentiment model."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from tensorflow.keras import callbacks, layers, models
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.utils import pad_sequences

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.preprocess import INDEX_TO_LABEL, LABEL_NAMES, LABEL_TO_INDEX, clean_text

DATASET_PATH = PROJECT_ROOT / "data" / "customer_reviews.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "ml" / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "sentiment_model.keras"
TOKENIZER_PATH = ARTIFACTS_DIR / "tokenizer.json"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"

MAX_VOCAB_SIZE = 5000
MAX_SEQUENCE_LENGTH = 48
EMBEDDING_DIM = 64
LSTM_UNITS = 64
BATCH_SIZE = 32
EPOCHS = 20
RANDOM_SEED = 42


def set_reproducibility(seed: int = RANDOM_SEED) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_dataset(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["review_text", "sentiment"]).copy()
    df["cleaned_text"] = df["review_text"].astype(str).map(clean_text)
    df = df[df["cleaned_text"].str.len() > 0].copy()
    df["label_id"] = df["sentiment"].map(LABEL_TO_INDEX)
    df = df.dropna(subset=["label_id"]).copy()
    df["label_id"] = df["label_id"].astype(int)
    return df


def build_lstm_model(vocab_size: int, max_len: int, num_classes: int) -> tf.keras.Model:
    model = models.Sequential(
        [
            layers.Input(shape=(max_len,), dtype="int32"),
            layers.Embedding(input_dim=vocab_size, output_dim=EMBEDDING_DIM, mask_zero=True),
            layers.SpatialDropout1D(0.2),
            layers.LSTM(LSTM_UNITS, dropout=0.2, recurrent_dropout=0.1),
            layers.Dense(32, activation="relu"),
            layers.Dropout(0.25),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="customer_sentiment_lstm",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_and_evaluate() -> dict:
    set_reproducibility()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset(DATASET_PATH)
    texts = df["cleaned_text"].tolist()
    labels = df["label_id"].to_numpy()

    # 70% train, 15% validation, 15% held-out test
    x_train, x_temp, y_train, y_temp = train_test_split(
        texts,
        labels,
        test_size=0.30,
        stratify=labels,
        random_state=RANDOM_SEED,
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=RANDOM_SEED,
    )

    tokenizer = Tokenizer(num_words=MAX_VOCAB_SIZE, oov_token="<OOV>")
    tokenizer.fit_on_texts(x_train)

    vocab_size = min(MAX_VOCAB_SIZE, len(tokenizer.word_index) + 1)

    seq_train = pad_sequences(
        tokenizer.texts_to_sequences(x_train),
        maxlen=MAX_SEQUENCE_LENGTH,
        padding="post",
        truncating="post",
    )
    seq_val = pad_sequences(
        tokenizer.texts_to_sequences(x_val),
        maxlen=MAX_SEQUENCE_LENGTH,
        padding="post",
        truncating="post",
    )
    seq_test = pad_sequences(
        tokenizer.texts_to_sequences(x_test),
        maxlen=MAX_SEQUENCE_LENGTH,
        padding="post",
        truncating="post",
    )

    model = build_lstm_model(
        vocab_size=vocab_size,
        max_len=MAX_SEQUENCE_LENGTH,
        num_classes=len(LABEL_NAMES),
    )

    early_stop = callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
    )

    history = model.fit(
        seq_train,
        y_train,
        validation_data=(seq_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stop],
        verbose=2,
    )

    # Held-out test evaluation
    test_probs = model.predict(seq_test, verbose=0)
    y_pred = np.argmax(test_probs, axis=1)

    test_accuracy = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted"))
    report_dict = classification_report(
        y_test,
        y_pred,
        target_names=LABEL_NAMES,
        output_dict=True,
        zero_division=0,
    )
    conf_matrix = confusion_matrix(y_test, y_pred).tolist()

    # Save .keras model, tokenizer JSON, and evaluation metadata
    model.save(MODEL_PATH)
    TOKENIZER_PATH.write_text(tokenizer.to_json(), encoding="utf-8")

    metadata = {
        "model_name": model.name,
        "architecture": "Embedding + SpatialDropout1D + LSTM + Dense(Softmax)",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "tensorflow_version": tf.__version__,
        "dataset_total_rows": int(len(df)),
        "split_sizes": {
            "train": int(len(x_train)),
            "validation": int(len(x_val)),
            "test": int(len(x_test)),
        },
        "vocab_size": int(vocab_size),
        "max_sequence_length": MAX_SEQUENCE_LENGTH,
        "embedding_dim": EMBEDDING_DIM,
        "lstm_units": LSTM_UNITS,
        "label_names": LABEL_NAMES,
        "index_to_label": {str(k): v for k, v in INDEX_TO_LABEL.items()},
        "epochs_trained": int(len(history.history["loss"])),
        "final_train_accuracy": float(history.history["accuracy"][-1]),
        "final_val_accuracy": float(history.history["val_accuracy"][-1]),
        "held_out_test_metrics": {
            "accuracy": round(test_accuracy, 4),
            "macro_f1": round(macro_f1, 4),
            "weighted_f1": round(weighted_f1, 4),
            "per_class": {
                label: {
                    "precision": round(float(report_dict[label]["precision"]), 4),
                    "recall": round(float(report_dict[label]["recall"]), 4),
                    "f1_score": round(float(report_dict[label]["f1-score"]), 4),
                    "support": int(report_dict[label]["support"]),
                }
                for label in LABEL_NAMES
            },
            "confusion_matrix": conf_matrix,
        },
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\n=== Held-Out Test Set Evaluation ===")
    print(f"Test Samples : {len(y_test)}")
    print(f"Accuracy     : {test_accuracy:.4f}")
    print(f"Macro F1     : {macro_f1:.4f}")
    print(f"Weighted F1  : {weighted_f1:.4f}")
    print("Confusion Matrix (rows=true [Negative, Neutral, Positive], cols=pred):")
    for idx, row in enumerate(conf_matrix):
        print(f"  {LABEL_NAMES[idx]:>8}: {row}")
    print(f"\nSaved Keras model to: {MODEL_PATH}")
    print(f"Saved tokenizer to  : {TOKENIZER_PATH}")
    print(f"Saved metadata to   : {METADATA_PATH}")
    return metadata


if __name__ == "__main__":
    train_and_evaluate()

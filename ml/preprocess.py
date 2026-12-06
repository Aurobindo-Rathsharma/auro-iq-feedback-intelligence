"""Shared text cleaning and sequence preprocessing utilities."""

from __future__ import annotations

import re

LABEL_NAMES = ["Negative", "Neutral", "Positive"]
LABEL_TO_INDEX = {label: idx for idx, label in enumerate(LABEL_NAMES)}
INDEX_TO_LABEL = {idx: label for idx, label in enumerate(LABEL_NAMES)}

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
NON_ALPHA_PATTERN = re.compile(r"[^a-z0-9'\s]")
MULTISPACE_PATTERN = re.compile(r"\s+")

CONTRACTIONS = {
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "won't": "will not",
    "wouldn't": "would not",
    "can't": "cannot",
    "couldn't": "could not",
    "shouldn't": "should not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "haven't": "have not",
    "hasn't": "has not",
    "hadn't": "had not",
    "it's": "it is",
    "i'm": "i am",
    "i've": "i have",
    "we're": "we are",
    "they're": "they are",
}


def clean_text(text: str) -> str:
    """Normalize customer review text while keeping negation words intact."""
    if not isinstance(text, str):
        return ""
    cleaned = text.strip().lower()
    cleaned = URL_PATTERN.sub(" ", cleaned)
    cleaned = HTML_TAG_PATTERN.sub(" ", cleaned)
    for contraction, expansion in CONTRACTIONS.items():
        cleaned = re.sub(rf"\b{re.escape(contraction)}\b", expansion, cleaned)
    cleaned = NON_ALPHA_PATTERN.sub(" ", cleaned)
    cleaned = cleaned.replace("'", "")
    cleaned = MULTISPACE_PATTERN.sub(" ", cleaned).strip()
    return cleaned

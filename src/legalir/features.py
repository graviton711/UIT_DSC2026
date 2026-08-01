from __future__ import annotations

from difflib import SequenceMatcher

import numpy as np

from .models import Document
from .text import extract_references, normalize_text, reference_match_score, tokenize

FEATURE_NAMES = [
    "retrieval_score",
    "reference_score",
    "token_recall",
    "token_jaccard",
    "title_recall",
    "sequence_ratio",
    "document_number_exact",
    "article_exact",
    "year_overlap",
    "log_length",
]


def pair_features(query: str, document: Document, retrieval_score: float = 0.0) -> np.ndarray:
    query_tokens = set(tokenize(query))
    document_tokens = set(tokenize(document.searchable_text))
    title_tokens = set(tokenize(document.title))
    intersection = query_tokens & document_tokens
    query_refs = extract_references(query)
    doc_refs = extract_references(document.searchable_text)
    values = [
        float(retrieval_score),
        reference_match_score(query, document.searchable_text),
        len(intersection) / max(1, len(query_tokens)),
        len(intersection) / max(1, len(query_tokens | document_tokens)),
        len(query_tokens & title_tokens) / max(1, len(query_tokens)),
        SequenceMatcher(None, normalize_text(query), normalize_text(document.title)).ratio(),
        float(bool(query_refs["numbers"]) and query_refs["numbers"] <= doc_refs["numbers"]),
        float(bool(query_refs["articles"]) and bool(query_refs["articles"] & doc_refs["articles"])),
        len(query_refs["years"] & doc_refs["years"]) / max(1, len(query_refs["years"])),
        np.log1p(len(document.content)) / 12.0,
    ]
    return np.asarray(values, dtype=np.float32)


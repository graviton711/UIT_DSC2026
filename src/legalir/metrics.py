from __future__ import annotations

import numpy as np

from .models import Question, RankedDocument


def evaluate_rankings(
    questions: list[Question],
    rankings: dict[str, list[RankedDocument] | list[str]],
    top_k: int = 5,
) -> dict[str, float]:
    """Evaluate the official Recall/Precision metrics on at most five predictions."""

    if not 1 <= top_k <= 5:
        raise ValueError("top_k đánh giá LegalIR phải nằm trong khoảng 1 đến 5")
    recalls: list[float] = []
    precisions: list[float] = []
    for question in questions:
        if not question.positive_document_ids:
            raise ValueError(f"Question {question.question_id} không có nhãn")
        rows = rankings[question.question_id]
        ranked_ids = [
            row.document_id if isinstance(row, RankedDocument) else row
            for row in rows[:top_k]
        ]
        relevant = set(question.positive_document_ids)
        predicted = set(ranked_ids)
        matches = len(relevant & predicted)
        recalls.append(matches / len(relevant))
        precisions.append(matches / len(predicted) if predicted else 0.0)
    return {
        "recall": float(np.mean(recalls)) if recalls else 0.0,
        "precision": float(np.mean(precisions)) if precisions else 0.0,
        "questions": float(len(questions)),
    }

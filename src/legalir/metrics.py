from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .models import Question, RankedDocument


def reciprocal_rank(ranked_ids: Iterable[str], positive_id: str | Iterable[str]) -> float:
    positive_ids = {positive_id} if isinstance(positive_id, str) else set(positive_id)
    for rank, document_id in enumerate(ranked_ids, start=1):
        if document_id in positive_ids:
            return 1.0 / rank
    return 0.0


def evaluate_rankings(
    questions: list[Question], rankings: dict[str, list[RankedDocument] | list[str]]
) -> dict[str, float]:
    reciprocal_ranks: list[float] = []
    recall_at_3: list[float] = []
    recall_at_10: list[float] = []
    for question in questions:
        if not question.positive_document_ids:
            raise ValueError(f"Question {question.question_id} không có nhãn")
        rows = rankings[question.question_id]
        ranked_ids = [row.document_id if isinstance(row, RankedDocument) else row for row in rows]
        rr = reciprocal_rank(ranked_ids, question.positive_document_ids)
        reciprocal_ranks.append(rr)
        positives = set(question.positive_document_ids)
        recall_at_3.append(len(positives & set(ranked_ids[:3])) / len(positives))
        recall_at_10.append(len(positives & set(ranked_ids[:10])) / len(positives))
    return {
        "mrr": float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0,
        "recall_at_3": float(np.mean(recall_at_3)) if recall_at_3 else 0.0,
        "recall_at_10": float(np.mean(recall_at_10)) if recall_at_10 else 0.0,
        "questions": float(len(questions)),
    }

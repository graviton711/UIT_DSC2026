from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from legal.chunking.passage import best_passage
from legal.retrieval.ranking import HybridRanker
from legal.utils.config import project_path
from legal.utils.io import write_jsonl
from legal.utils.models import Document, Question


def mine_training_pairs(
    config: dict[str, Any],
    documents: list[Document],
    questions: list[Question],
    negatives_per_query: int = 12,
    random_negatives: int = 2,
) -> list[dict[str, Any]]:
    retrieval_config = json.loads(json.dumps(config))
    retrieval_config["reranker"]["type"] = "none"
    pipeline = HybridRanker(
        retrieval_config,
        documents,
        cache_dir=project_path(config, "artifacts/dense_cache"),
    )
    by_id = {document.document_id: document for document in documents}
    rng = random.Random(int(config.get("seed", 2026)))
    records: list[dict[str, Any]] = []
    all_ids = list(by_id)
    for question in questions:
        positive_ids = set(question.positive_document_ids)
        if not positive_ids:
            raise ValueError(f"Question {question.question_id} không có nhãn")
        invalid = positive_ids - set(by_id)
        if invalid:
            raise ValueError(f"Nhãn {sorted(invalid)} không tồn tại trong corpus")
        ranked = pipeline.rank(question.text)
        retrieval_scores = {row.document_id: row.score for row in ranked}
        for positive_id in question.positive_document_ids:
            records.append(
                {
                    "question_id": question.question_id,
                    "query": question.text,
                    "document_id": positive_id,
                    "passage": best_passage(question.text, by_id[positive_id], max_chars=4500),
                    "label": 1,
                    "retrieval_score": retrieval_scores.get(positive_id, 0.0),
                }
            )
        negative_ids = [row.document_id for row in ranked if row.document_id not in positive_ids]
        selected = negative_ids[:negatives_per_query]
        remaining = [item for item in all_ids if item not in positive_ids and item not in selected]
        if remaining and random_negatives:
            selected.extend(rng.sample(remaining, min(random_negatives, len(remaining))))
        for negative_id in selected:
            records.append(
                {
                    "question_id": question.question_id,
                    "query": question.text,
                    "document_id": negative_id,
                    "passage": best_passage(question.text, by_id[negative_id], max_chars=4500),
                    "label": 0,
                    "retrieval_score": retrieval_scores.get(negative_id, 0.0),
                }
            )
    return records


def save_training_pairs(path: str | Path, records: list[dict[str, Any]]) -> None:
    write_jsonl(path, records)

from __future__ import annotations

import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from legal.core import (
    Document,
    HybridRanker,
    Question,
    RankedDocument,
    build_reranker,
    loads_json_strict,
    project_path,
    write_submission_files,
)


class LegalIRPipeline:
    """Task 1 facade: a configured HybridRanker plus the output settings."""

    def __init__(self, config: dict[str, Any], documents: list[Document]):
        self.config = config
        self.documents = documents
        self.hybrid = HybridRanker(
            config,
            documents,
            cache_dir=project_path(config, "artifacts/dense_cache"),
            reranker=build_reranker(config.get("reranker"), project_path(config, ".")),
        )

    def rank(self, query: str) -> list[RankedDocument]:
        return self.hybrid.rank(query)

    def predict(self, questions: list[Question]) -> dict[str, list[RankedDocument]]:
        return self.hybrid.predict(questions)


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


def rankings_to_submission(
    questions: list[Question],
    rankings: dict[str, list[RankedDocument]],
    top_k: int = 5,
) -> dict[str, dict[str, list[str]]]:
    if not 3 <= top_k <= 5:
        raise ValueError("Mỗi câu LegalIR phải trả từ 3 đến tối đa 5 document_id")
    payload: dict[str, dict[str, list[str]]] = {}
    for question in questions:
        rows = rankings[question.question_id][:top_k]
        payload[question.question_id] = {"answer": [row.document_id for row in rows]}
    return payload


def create_submission_files(
    payload: Mapping[str, dict[str, list[str]]], json_path: str | Path, zip_path: str | Path
) -> None:
    write_submission_files(payload, json_path, zip_path)


def validate_submission(
    submission_path: str | Path,
    expected_question_ids: set[str] | None = None,
    valid_document_ids: set[str] | None = None,
    minimum_documents: int = 3,
    maximum_documents: int = 5,
) -> dict[str, int]:
    if minimum_documents < 0 or maximum_documents < minimum_documents:
        raise ValueError("Giới hạn số document trong submission không hợp lệ")
    path = Path(submission_path)
    zip_members: list[str] | None = None
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path, "r") as archive:
            zip_members = archive.namelist()
            if zip_members != ["submission.json"]:
                raise ValueError(
                    f"ZIP phải chứa duy nhất submission.json ở thư mục gốc; hiện có {zip_members}"
                )
            payload = loads_json_strict(archive.read("submission.json").decode("utf-8-sig"))
    else:
        with path.open("r", encoding="utf-8-sig") as handle:
            payload = loads_json_strict(handle.read())
    if not isinstance(payload, dict):
        raise TypeError("submission.json phải là một JSON Object")
    seen_questions: set[str] = set()
    answer_lengths: list[int] = []
    for question_id, row in payload.items():
        if not isinstance(row, dict) or set(row) != {"answer"}:
            raise ValueError(f"Question {question_id} phải có đúng trường answer")
        documents = row["answer"]
        if not isinstance(question_id, str) or not question_id:
            raise ValueError("question_id phải là string không rỗng")
        if question_id in seen_questions:
            raise ValueError(f"Trùng question id: {question_id}")
        seen_questions.add(question_id)
        if not isinstance(documents, list) or len(documents) < minimum_documents:
            raise ValueError(f"Question {question_id} có ít hơn {minimum_documents} document")
        if len(documents) > maximum_documents:
            raise ValueError(
                f"Question {question_id} có {len(documents)} document, vượt giới hạn "
                f"tối đa {maximum_documents}; submission sẽ bị BTC chấm 0"
            )
        if not all(isinstance(document_id, str) for document_id in documents):
            raise ValueError(f"documents của {question_id} phải là array[string]")
        if len(documents) != len(set(documents)):
            raise ValueError(f"Question {question_id} bị trùng document_id")
        if valid_document_ids is not None:
            invalid = set(documents) - valid_document_ids
            if invalid:
                raise ValueError(f"Question {question_id} có document_id không tồn tại: {invalid}")
        answer_lengths.append(len(documents))
    if expected_question_ids is not None and seen_questions != expected_question_ids:
        missing = expected_question_ids - seen_questions
        extra = seen_questions - expected_question_ids
        raise ValueError(f"Sai tập question id; thiếu={sorted(missing)}, thừa={sorted(extra)}")
    return {
        "questions": len(payload),
        "minimum_documents": min(answer_lengths, default=0),
        "maximum_documents": max(answer_lengths, default=0),
        "zip_members": len(zip_members or []),
    }

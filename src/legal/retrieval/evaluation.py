from __future__ import annotations

import zipfile
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from legal.utils.io import loads_json_strict, write_submission_files
from legal.utils.logging import get_logger
from legal.utils.models import Question, RankedDocument


def _ranked_id(row: RankedDocument | dict | str) -> str:
    """Row có thể là RankedDocument (predict), dict (dump rankings-out) hoặc str id."""
    if isinstance(row, RankedDocument):
        return row.document_id
    if isinstance(row, dict):
        return row["document_id"]
    return row


def evaluate_rankings(
    questions: list[Question],
    rankings: dict[str, list[RankedDocument] | list[str]],
    top_k: int = 5,
) -> dict[str, float]:
    """Evaluate the official Recall/Precision metrics on at most five predictions."""

    if not 1 <= top_k <= 5:
        raise ValueError("top_k đánh giá LegalIR phải nằm trong khoảng 1 đến 5")
    logger = get_logger("retrieval.evaluation")
    logger.info("Đánh giá top_k=%d trên %d câu hỏi", top_k, len(questions))
    recalls: list[float] = []
    precisions: list[float] = []
    for question in questions:
        if not question.positive_document_ids:
            raise ValueError(f"Question {question.question_id} không có nhãn")
        rows = rankings[question.question_id]
        ranked_ids = [_ranked_id(row) for row in rows[:top_k]]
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


def rankings_top_ids(
    rankings: dict[str, list[RankedDocument] | list[str]],
    depth: int,
) -> dict[str, list[str]]:
    """Top-N document_id mỗi câu — dump nhẹ để phân tích hạng (window-depth).

    Dùng cho job đo first-stage sâu (recall@60/80/150 + hạng chính xác của
    gold ngoài-window) mà không cần lưu full scores. `depth` thường =
    max(cutoffs).
    """
    return {
        question_id: [_ranked_id(row) for row in rows[:depth]]
        for question_id, rows in rankings.items()
    }


def evaluate_candidate_recall(
    questions: list[Question],
    rankings: dict[str, list[RankedDocument] | list[str]],
    cutoffs: tuple[int, ...] = (5, 80, 250),
) -> dict[str, float]:
    """Measure retrieval candidate recall before reranking.

    Unlike the official IR metric, this diagnostic accepts cutoffs above five.
    It answers whether a later reranker could still recover the relevant
    document from the sparse candidate list.
    """

    valid_cutoffs = tuple(sorted(set(cutoffs)))
    if not valid_cutoffs or any(cutoff < 1 for cutoff in valid_cutoffs):
        raise ValueError("Candidate cutoffs phải là các số nguyên dương")
    recalls = {cutoff: [] for cutoff in valid_cutoffs}
    for question in questions:
        if not question.positive_document_ids:
            raise ValueError(f"Question {question.question_id} không có nhãn")
        rows = rankings[question.question_id]
        ranked_ids = [_ranked_id(row) for row in rows]
        relevant = set(question.positive_document_ids)
        for cutoff in valid_cutoffs:
            recalls[cutoff].append(len(relevant & set(ranked_ids[:cutoff])) / len(relevant))
    return {
        **{
            f"recall_at_{cutoff}": float(np.mean(values)) if values else 0.0
            for cutoff, values in recalls.items()
        },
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

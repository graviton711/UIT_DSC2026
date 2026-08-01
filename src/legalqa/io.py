from __future__ import annotations

from pathlib import Path
from typing import Any

from legalir.io import flatten_text, read_records

from .models import QAExample

QUESTION_ID_KEYS = ("id", "question_id", "query_id", "qid")
QUESTION_TEXT_KEYS = ("question", "query", "text", "content", "cau_hoi")
ANSWER_KEYS = ("answer", "reference_answer", "target", "response", "tra_loi")


def _first(record: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        value = record.get(key)
        if value is not None and value != "":
            return value
    return None


def load_qa_examples(path: str | Path, require_answers: bool = False) -> list[QAExample]:
    records = read_records(path)
    examples: list[QAExample] = []
    seen: set[str] = set()
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise TypeError(f"Question thứ {index} không phải object JSON")
        question_id = _first(record, QUESTION_ID_KEYS)
        question = _first(record, QUESTION_TEXT_KEYS)
        if question_id is None or question is None:
            raise ValueError(f"Thiếu id/question ở phần tử {index}; keys={list(record)}")
        question_id = str(question_id)
        if question_id in seen:
            raise ValueError(f"Trùng question_id: {question_id}")
        seen.add(question_id)
        answer = _first(record, ANSWER_KEYS)
        if answer is not None and not isinstance(answer, str):
            raise TypeError(f"Answer của {question_id} phải là string")
        if require_answers and (answer is None or not answer.strip()):
            raise ValueError(f"Question {question_id} không có answer tham chiếu")
        examples.append(
            QAExample(
                question_id=question_id,
                question=flatten_text(question),
                answer=answer.strip() if isinstance(answer, str) else None,
            )
        )
    if not examples:
        raise ValueError(f"Không có câu hỏi trong dữ liệu: {path}")
    return examples

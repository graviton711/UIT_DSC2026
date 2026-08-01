from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class QAExample:
    question_id: str
    question: str
    answer: str | None = None


@dataclass(frozen=True)
class Evidence:
    document_id: str
    title: str
    passage: str
    score: float

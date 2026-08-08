from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Document:
    document_id: str
    title: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def searchable_text(self) -> str:
        metadata_text = " ".join(
            f"{key}: {value}"
            for key, value in self.metadata.items()
            if isinstance(value, (str, int, float)) and str(value).strip()
        )
        return "\n".join(part for part in (self.title, metadata_text, self.content) if part)


@dataclass(frozen=True)
class Question:
    question_id: str
    text: str
    positive_document_id: str | None = None
    positive_document_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Preserve every warm-up label while keeping the single-label API."""

        positives = self.positive_document_ids
        if isinstance(positives, str):
            positives = (positives,)
        else:
            positives = tuple(str(item) for item in positives)
        primary = str(self.positive_document_id) if self.positive_document_id is not None else None
        if primary is not None and primary not in positives:
            positives = (primary, *positives)
        if primary is None and positives:
            primary = positives[0]
        object.__setattr__(self, "positive_document_id", primary)
        object.__setattr__(self, "positive_document_ids", positives)


@dataclass(frozen=True)
class RankedDocument:
    document_id: str
    score: float
    lexical_score: float = 0.0
    dense_score: float = 0.0
    reference_score: float = 0.0
    metadata_score: float = 0.0
    reranker_score: float = 0.0

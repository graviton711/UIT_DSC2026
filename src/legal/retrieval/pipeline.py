from __future__ import annotations

from typing import Any

from legal.utils.config import project_path
from legal.utils.models import Document, Question, RankedDocument

from .ranking import HybridRanker
from .rerank import build_reranker


class RetrievalPipeline:
    """Task IR facade: a configured HybridRanker plus the output settings."""

    def __init__(self, config: dict[str, Any], documents: list[Document]):
        self.config = config
        self.documents = documents
        self.hybrid = HybridRanker(
            config,
            documents,
            cache_dir=project_path(config, "artifacts/dense_cache"),
            reranker=build_reranker(config.get("reranker"), project_path(config, ".")),
        )

    def rank(
        self, query: str, dense_scores=None
    ) -> list[RankedDocument]:
        return self.hybrid.rank(query, dense_scores)

    def predict(self, questions: list[Question]) -> dict[str, list[RankedDocument]]:
        return self.hybrid.predict(questions)

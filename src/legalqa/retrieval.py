from __future__ import annotations

from typing import Any

from legalir.models import Document, RankedDocument
from legalir.pipeline import LegalIRPipeline
from legalir.text import best_passage

from .models import Evidence


class EvidenceRetriever:
    """Reuse the Task 1 hybrid ranker, then select the best legal passage."""

    def __init__(self, config: dict[str, Any], documents: list[Document]):
        retrieval_config = {
            "_project_root": config["_project_root"],
            "retrieval": config["retrieval"],
            "reranker": config.get("reranker", {"type": "none"}),
            "output": {"top_k": 5, "minimum_documents": 3, "maximum_documents": 5},
        }
        self.documents = documents
        self.by_id = {document.document_id: document for document in documents}
        self.pipeline = LegalIRPipeline(retrieval_config, documents)

    def rank(self, query: str) -> list[RankedDocument]:
        return self.pipeline.rank(query)

    def retrieve(
        self,
        query: str,
        top_documents: int = 3,
        max_passage_chars: int = 3500,
    ) -> list[Evidence]:
        ranked = self.rank(query)[: max(1, top_documents)]
        return [
            Evidence(
                document_id=row.document_id,
                title=self.by_id[row.document_id].title,
                passage=best_passage(
                    query, self.by_id[row.document_id], max_chars=max_passage_chars
                ),
                score=row.score,
            )
            for row in ranked
        ]

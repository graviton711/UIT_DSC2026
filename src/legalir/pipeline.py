from __future__ import annotations

from typing import Any

import numpy as np

from .config import project_path
from .models import Document, Question, RankedDocument
from .rerank import FeatureReranker, TransformerReranker
from .retrieval import DenseRetriever, LexicalRetriever


class LegalIRPipeline:
    def __init__(self, config: dict[str, Any], documents: list[Document]):
        self.config = config
        self.documents = documents
        self.document_ids = [document.document_id for document in documents]
        self.lexical = LexicalRetriever(config["retrieval"]).fit(documents)
        dense_config = config["retrieval"].get("dense", {})
        self.dense = None
        if dense_config.get("enabled", False):
            self.dense = DenseRetriever(
                dense_config, cache_dir=project_path(config, "artifacts/dense_cache")
            ).fit(documents)
        reranker_config = config.get("reranker", {})
        reranker_type = reranker_config.get("type", "none")
        self.reranker = None
        if reranker_type == "feature":
            model_path = project_path(config, reranker_config["model_path"])
            if not model_path.exists():
                raise FileNotFoundError(
                    f"Chưa có feature reranker tại {model_path}. "
                    "Hãy chạy lệnh train-feature trước."
                )
            self.reranker = FeatureReranker(model_path)
        elif reranker_type == "transformer":
            model_value = reranker_config["model_path"]
            local_model = project_path(config, model_value)
            model_path = local_model if local_model.exists() else model_value
            self.reranker = TransformerReranker(
                model_path,
                batch_size=int(reranker_config.get("batch_size", 4)),
                max_length=int(reranker_config.get("max_length", 1024)),
            )

    def _retrieval_scores(self, query: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        retrieval_config = self.config["retrieval"]
        word, char, references = self.lexical.score_all(query)
        dense = np.zeros(len(self.documents), dtype=np.float32)
        if self.dense is not None:
            dense = self.dense.score_all(query, int(retrieval_config.get("candidate_k", 250)))
        combined = (
            float(retrieval_config.get("word_weight", 0.55)) * word
            + float(retrieval_config.get("char_weight", 0.35)) * char
            + float(retrieval_config.get("reference_weight", 0.10)) * references
            + float(retrieval_config.get("dense", {}).get("weight", 0.0)) * dense
        )
        return combined, word + char, dense, references

    def rank(self, query: str) -> list[RankedDocument]:
        combined, lexical, dense, references = self._retrieval_scores(query)
        initial_order = np.argsort(-combined, kind="stable")
        final_scores = combined.copy()
        reranker_scores = np.zeros(len(self.documents), dtype=np.float32)
        if self.reranker is not None:
            candidate_k = min(
                len(self.documents), int(self.config["reranker"].get("candidate_k", 80))
            )
            candidate_indices = initial_order[:candidate_k]
            candidate_documents = [self.documents[index] for index in candidate_indices]
            candidate_retrieval = [float(combined[index]) for index in candidate_indices]
            scored = self.reranker.score(query, candidate_documents, candidate_retrieval)
            blend = float(self.config["reranker"].get("retrieval_blend", 0.2))
            candidate_final = (1.0 - blend) * scored + blend * combined[candidate_indices]
            # Every reranked candidate must remain above the un-reranked tail even when
            # configured retrieval weights sum to more than one.
            final_scores[candidate_indices] = candidate_final + float(combined.max()) + 1e-3
            reranker_scores[candidate_indices] = scored
        order = np.argsort(-final_scores, kind="stable")
        return [
            RankedDocument(
                document_id=self.document_ids[index],
                score=float(final_scores[index]),
                lexical_score=float(lexical[index]),
                dense_score=float(dense[index]),
                reference_score=float(references[index]),
                reranker_score=float(reranker_scores[index]),
            )
            for index in order
        ]

    def predict(self, questions: list[Question]) -> dict[str, list[RankedDocument]]:
        return {question.question_id: self.rank(question.text) for question in questions}

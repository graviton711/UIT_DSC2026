from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from legal.indexing.dense import DenseRetriever, resolve_dense_config
from legal.indexing.sparse import LexicalRetriever, _minmax
from legal.utils.logging import get_logger, log_progress
from legal.utils.models import Document, Question, RankedDocument


@dataclass(frozen=True)
class RetrievalScoreBundle:
    """All first-stage channels from the exact serving computation."""

    combined: np.ndarray
    sparse_combined: np.ndarray
    lexical: np.ndarray
    dense: np.ndarray
    references: np.ndarray
    metadata: np.ndarray
    fusion: str


def stable_descending_ranks(scores: np.ndarray) -> np.ndarray:
    """Return one-based ranks with the same stable tie handling as serving."""

    values = np.asarray(scores)
    order = np.argsort(-values, kind="stable")
    ranks = np.empty(len(values), dtype=np.int64)
    ranks[order] = np.arange(1, len(values) + 1, dtype=np.int64)
    return ranks


def blend_reranker_scores(
    reranker_scores: np.ndarray,
    retrieval_scores: np.ndarray,
    blend: float,
) -> np.ndarray:
    """Shared pre-LTR serving blend for inference and D1 manifests."""

    reranker_values = np.asarray(reranker_scores, dtype=np.float32)
    retrieval_values = np.asarray(retrieval_scores, dtype=np.float32)
    if reranker_values.shape != retrieval_values.shape:
        raise ValueError(
            "reranker_scores và retrieval_scores phải có cùng shape: "
            f"{reranker_values.shape} != {retrieval_values.shape}"
        )
    if not 0.0 <= float(blend) <= 1.0:
        raise ValueError(f"retrieval blend phải nằm trong [0, 1], nhận {blend}")
    return (1.0 - float(blend)) * reranker_values + float(blend) * retrieval_values


def rrf_fuse(*streams: np.ndarray, k: float = 60.0) -> np.ndarray:
    """Reciprocal Rank Fusion dùng chung inference + mining (fix 14/09).

    Cùng công thức từng nằm rời ở `_retrieval_scores` và
    `_hybrid_candidate_doc_ids` (bản sao tay — drift class). k=60 chuẩn:
    gold mà MỘT retriever tin (hạng cao) vẫn được giữ dù retriever kia
    chấm thấp.
    """
    fused = np.zeros(len(streams[0]), dtype=np.float32)
    for scores in streams:
        ranks = stable_descending_ranks(scores).astype(np.float32)
        fused += 1.0 / (k + ranks)
    return fused


class HybridRanker:
    """Shared ranking engine: combine lexical, dense and legal-reference scores.

    The reranker is injected by the caller (see `retrieval.rerank.build_reranker`);
    the ranking behavior, including the blend and the offset that keeps reranked
    candidates above the un-reranked tail, is preserved from LegalIRPipeline.
    """

    def __init__(
        self,
        config: dict[str, Any],
        documents: list[Document],
        cache_dir: str | Path | None = None,
        reranker: Any = None,
    ):
        self.config = config
        self.documents = documents
        self.document_ids = [document.document_id for document in documents]
        self.lexical = LexicalRetriever(config["retrieval"], cache_dir=cache_dir).fit(documents)
        dense_config = resolve_dense_config(config)
        self.dense = None
        if dense_config.get("enabled", False):
            get_logger("retrieval").info("Dense retriever bật: %s", dense_config.get("model"))
            self.dense = DenseRetriever(dense_config, cache_dir=cache_dir).fit(documents)
        else:
            get_logger("retrieval").info("Dense retriever tắt — chỉ dùng lexical + reference + metadata")
        self.reranker = reranker
        self.reranker_config = config.get("reranker", {})
        self.chunk_selection = str(self.reranker_config.get("chunk_selection", "sparse"))
        self.documents_by_id = {document.document_id: document for document in documents}
        self.ltr = None
        ltr_model = self.reranker_config.get("ltr_model")
        reranker_type = self.reranker_config.get("type", "none")
        if ltr_model and reranker_type != "none":
            # Import muộn — tránh kéo lightgbm vào các pipeline không dùng LTR.
            from legal.retrieval.ltr import LTRRescorer
            from legal.utils.config import project_path

            ltr_path = project_path(config, ltr_model)
            if not Path(ltr_path).is_file():
                raise FileNotFoundError(f"reranker.ltr_model không tồn tại: {ltr_path}")
            self.ltr = LTRRescorer(ltr_path)
        self._stage_times: dict[str, float] = {
            "score_all": 0.0,
            "rerank": 0.0,
            "ltr": 0.0,
        }

    def retrieval_score_bundle(self, query: str) -> RetrievalScoreBundle:
        """Compute first-stage scores once and expose exact serving provenance."""

        retrieval_config = self.config["retrieval"]
        started = time.perf_counter()
        word, char, references = self.lexical.score_all(query)
        metadata_scores = self.lexical.metadata_scores_all(query)
        dense = np.zeros(len(self.documents), dtype=np.float32)
        if self.dense is not None:
            dense = self.dense.score_all(query, int(retrieval_config.get("candidate_k", 250)))
        sparse_combined = (
            float(retrieval_config.get("word_weight", 0.55)) * word
            + float(retrieval_config.get("char_weight", 0.35)) * char
            + float(retrieval_config.get("reference_weight", 0.10)) * references
            + float(retrieval_config.get("metadata_weight", 0.10)) * metadata_scores
        )
        fusion = "sparse"
        if self.dense is not None:
            dense_config = retrieval_config.get("dense", {})
            fusion = str(dense_config.get("fusion", "weighted"))
            if fusion == "rrf":
                # Reciprocal Rank Fusion: cộng 1/(60+rank) theo HẠNG của từng
                # retriever — gold mà MỘT retriever tin (hạng cao) vẫn được giữ
                # dù retriever kia chấm thấp, khắc phục weighted-sum trừ lẫn
                # (debug 200 câu: weighted-sum 30/70 ròng -2 câu).
                combined = rrf_fuse(sparse_combined, dense)
            else:
                # Weighted fusion: minmax từng luồng rồi blend theo dense.weight
                # (debug 200 câu: hybrid 189 vs sparse 191 matches — hơi âm).
                dense_weight = float(dense_config.get("weight", 0.7))
                combined = (1.0 - dense_weight) * _minmax(sparse_combined) + dense_weight * _minmax(dense)
        else:
            combined = sparse_combined
        self._stage_times["score_all"] = time.perf_counter() - started
        return RetrievalScoreBundle(
            combined=np.asarray(combined, dtype=np.float32),
            sparse_combined=np.asarray(sparse_combined, dtype=np.float32),
            lexical=np.asarray(word + char, dtype=np.float32),
            dense=np.asarray(dense, dtype=np.float32),
            references=np.asarray(references, dtype=np.float32),
            metadata=np.asarray(metadata_scores, dtype=np.float32),
            fusion=fusion,
        )

    def _retrieval_scores(
        self, query: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Backward-compatible tuple view used by older callers/tests."""

        bundle = self.retrieval_score_bundle(query)
        return (
            bundle.combined,
            bundle.lexical,
            bundle.dense,
            bundle.references,
            bundle.metadata,
        )

    def rank(self, query: str) -> list[RankedDocument]:
        bundle = self.retrieval_score_bundle(query)
        combined = bundle.combined
        lexical = bundle.lexical
        dense = bundle.dense
        references = bundle.references
        metadata_scores = bundle.metadata
        initial_order = np.argsort(-combined, kind="stable")
        final_scores = combined.copy()
        reranker_scores = np.zeros(len(self.documents), dtype=np.float32)
        if self.reranker is not None:
            rerank_started = time.perf_counter()
            candidate_k = min(
                len(self.documents), int(self.reranker_config.get("candidate_k", 80))
            )
            candidate_indices = initial_order[:candidate_k]
            candidate_documents = [self.documents[index] for index in candidate_indices]
            candidate_retrieval = [float(combined[index]) for index in candidate_indices]
            chunk_k = int(self.reranker_config.get("chunk_k", 0))
            if chunk_k > 0 and hasattr(self.reranker, "score_chunks"):
                if self.chunk_selection == "dense":
                    if self.dense is None:
                        raise RuntimeError(
                            "reranker.chunk_selection=dense cần retrieval.dense.enabled=true"
                        )
                    # Dense chunks trùng khớp 1:1 lexical chunks (production dense
                    # thừa kế chunking lexical qua resolve_dense_config). Lệch →
                    # config đã khai báo dense.chunking riêng và mapping identity sai.
                    if len(self.dense.embeddings) != len(self.lexical.chunks):
                        raise RuntimeError(
                            f"dense chunks ({len(self.dense.embeddings)}) != lexical "
                            f"chunks ({len(self.lexical.chunks)}) — chunk_selection=dense "
                            "chỉ đúng khi dense thừa kế chunking lexical (bỏ dense.chunking)"
                        )
                    chunk_scores = self.dense.chunk_scores(query)
                else:
                    chunk_scores = self.lexical.score_chunks(query)
                groups = self.lexical.best_chunk_texts(
                    query, candidate_documents, k=chunk_k, scores=chunk_scores
                )
                flat_passages = [text for group in groups for text in group]
                flat_scores = self.reranker.score_chunks(query, flat_passages)
                scored = np.empty(len(candidate_documents), dtype=np.float32)
                offset = 0
                for index, group in enumerate(groups):
                    if not group:
                        scored[index] = 0.0
                        continue
                    scored[index] = flat_scores[offset : offset + len(group)].max()
                    offset += len(group)
            else:
                scored = self.reranker.score(query, candidate_documents, candidate_retrieval)
            blend = float(self.reranker_config.get("retrieval_blend", 0.2))
            candidate_final = blend_reranker_scores(
                scored, combined[candidate_indices], blend
            )
            # Every reranked candidate must remain above the un-reranked tail even when
            # configured retrieval weights sum to more than one.
            final_scores[candidate_indices] = candidate_final + float(combined.max()) + 1e-3
            reranker_scores[candidate_indices] = scored
            self._stage_times["rerank"] = time.perf_counter() - rerank_started
        order = np.argsort(-final_scores, kind="stable")
        ranked = [
            RankedDocument(
                document_id=self.document_ids[index],
                score=float(final_scores[index]),
                lexical_score=float(lexical[index]),
                dense_score=float(dense[index]),
                reference_score=float(references[index]),
                metadata_score=float(metadata_scores[index]),
                reranker_score=float(reranker_scores[index]),
            )
            for index in order
        ]
        if self.ltr is not None:
            ranked = self._ltr_rescore(query, ranked)
        return ranked

    def _ltr_rescore(
        self, query: str, ranked: list[RankedDocument]
    ) -> list[RankedDocument]:
        """Xếp lại head candidates bằng LTR, tail giữ nguyên thứ tự.

        head = top `ltr_candidate_k` (mặc định 40 — khớp số rows/câu trong
        rankings dump mà model được train). Chỉ REORDER, không đổi score.
        """
        started = time.perf_counter()
        head_k = min(len(ranked), int(self.reranker_config.get("ltr_candidate_k", 40)))
        head, tail = ranked[:head_k], ranked[head_k:]
        scores = self.ltr.rescore(query, head, self.documents_by_id)
        order = np.argsort(-scores, kind="stable")
        self._stage_times["ltr"] = time.perf_counter() - started
        return [head[index] for index in order] + tail

    def predict(self, questions: list[Question]) -> dict[str, list[RankedDocument]]:
        logger = get_logger("retrieval")
        logger.info("Predict %d câu hỏi", len(questions))
        started = time.perf_counter()
        results: dict[str, list[RankedDocument]] = {}
        total = len(questions)
        for index, question in enumerate(questions, start=1):
            results[question.question_id] = self.rank(question.text)
            if index == 1 or index % 10 == 0 or index == total:
                log_progress(
                    logger,
                    "predict",
                    index,
                    total,
                    started,
                    extra=(
                        f"question_id={question.question_id}, "
                        f"score_all={self._stage_times['score_all']:.2f}s, "
                        f"rerank={self._stage_times['rerank']:.2f}s, "
                        f"ltr={self._stage_times['ltr']:.2f}s"
                    ),
                )
        logger.info("Predict xong %d câu sau %.1fs", total, time.perf_counter() - started)
        return results

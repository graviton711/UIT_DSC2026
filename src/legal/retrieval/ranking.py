from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from legal.indexing.dense import DenseRetriever, resolve_dense_config
from legal.indexing.sparse import LexicalRetriever, _minmax
from legal.utils.logging import get_logger, log_progress
from legal.utils.models import Document, Question, RankedDocument

# Tắt tqdm progress bar khi load model weights (spam log kernel 100+ dòng).
os.environ.setdefault("TRANSFORMERS_TQDM_DISABLE", "1")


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
    """Shared weighted pre-LTR blend for inference and D1 manifests."""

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
        # Near-tie resolve (19/09): trong cửa sổ ε quanh điểm final, reorder theo
        # 1 rule thay thế. Offline sweep (dev 500): dense@ε=0.05 = +0.77 điểm —
        # reranker bó tay ở vùng "2 văn bản đều trả lời được" (19/27 ca) nhưng
        # dense embedding phân biệt được (margin analysis: dense đồng ý gold
        # trong 74% miss). Mặc định tắt — bật bằng config, không đổi behavior
        # champion khi flag-off.
        self.near_tie = dict(self.reranker_config.get("near_tie", {}) or {})
        # Fusion tầng chấm: weighted (linear blend, champion) | rrf (rank fusion
        # rerank × combined). RRF dùng HẠNG nên bất biến thang đo — reranker bẹt
        # ở đỉnh (0.9998 vs 0.9996 = nhiễu) không còn áp đảo; offline sweep
        # 17/09: dev 0.9127 → 0.9353 (+2.26). RRF gộp near-tie luôn (dense bỏ
        # phiếu bằng hạng) nên near_tie bị bỏ qua khi fusion=rrf.
        self.fusion = str(self.reranker_config.get("fusion", "weighted"))
        self.rrf_k = float(self.reranker_config.get("rrf_k", 60.0))
        self.documents_by_id = {document.document_id: document for document in documents}
        self.ltr = None
        ltr_model = self.reranker_config.get("ltr_model")
        if ltr_model and self.reranker_config.get("type", "none") != "none":
            # LTR is opt-in: production has no ltr_model; experiment chain adds
            # it with an explicit CLI override.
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

    def retrieval_score_bundle(
        self, query: str, dense_scores: np.ndarray | None = None
    ) -> RetrievalScoreBundle:
        """Expose the exact first-stage serving channels for D1 provenance."""

        retrieval_config = self.config["retrieval"]
        started = time.perf_counter()
        word, char, references = self.lexical.score_all(query)
        metadata_scores = self.lexical.metadata_scores_all(query)
        dense = np.zeros(len(self.documents), dtype=np.float32)
        if dense_scores is not None:
            dense = dense_scores
        elif self.dense is not None:
            dense = self.dense.score_all(
                query, int(retrieval_config.get("candidate_k", 250))
            )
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
                combined = rrf_fuse(sparse_combined, dense)
            else:
                dense_weight = float(dense_config.get("weight", 0.7))
                combined = (1.0 - dense_weight) * _minmax(
                    sparse_combined
                ) + dense_weight * _minmax(dense)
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
        self, query: str, dense_scores: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        bundle = self.retrieval_score_bundle(query, dense_scores)
        return (
            bundle.combined,
            bundle.lexical,
            bundle.dense,
            bundle.references,
            bundle.metadata,
        )

    def rank(
        self, query: str, dense_scores: np.ndarray | None = None
    ) -> list[RankedDocument]:
        combined, lexical, dense, references, metadata_scores = self._retrieval_scores(
            query, dense_scores
        )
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
            if self.fusion == "rrf":
                # Rank fusion: hạng reranker + hạng combined trong cửa sổ
                # candidate_k (rrf_fuse dùng chung với first-stage).
                fused = rrf_fuse(
                    scored,
                    np.asarray(combined[candidate_indices], dtype=np.float32),
                    k=self.rrf_k,
                )
                candidate_final = fused
                offset = float(fused.max()) + float(combined.max()) + 1e-3
            else:
                blend = float(self.reranker_config.get("retrieval_blend", 0.2))
                candidate_final = (1.0 - blend) * scored + blend * combined[candidate_indices]
                offset = float(combined.max()) + 1e-3
            final_scores[candidate_indices] = candidate_final + offset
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
        ranked = self._resolve_near_ties(ranked, query)
        if self.ltr is not None:
            ranked = self._ltr_rescore(query, ranked)
        return ranked

    def _ltr_rescore(
        self, query: str, ranked: list[RankedDocument]
    ) -> list[RankedDocument]:
        """Optionally reorder only the candidate head; preserve the tail."""

        started = time.perf_counter()
        head_k = min(
            len(ranked), int(self.reranker_config.get("ltr_candidate_k", 40))
        )
        head, tail = ranked[:head_k], ranked[head_k:]
        scores = self.ltr.rescore(query, head, self.documents_by_id)
        order = np.argsort(-scores, kind="stable")
        self._stage_times["ltr"] = time.perf_counter() - started
        return [head[index] for index in order] + tail

    def _resolve_near_ties(self, ranked: list[RankedDocument], query: str) -> list[RankedDocument]:
        """Reorder trong cluster near-tie (chênh điểm < ε) theo rule thay thế.

        Chỉ đổi thứ tự TRONG cluster — điểm final và mọi score giữ nguyên, thứ
        tự ngoài cluster bất biến (behavior champion khi flag-off). Rule:
        `dense` (dense_score desc — offline sweep +0.57…+0.77 dev) hoặc
        `none` (tắt).
        """
        rule = str(self.near_tie.get("rule", "none"))
        if rule == "none" or len(ranked) < 2:
            return ranked
        if self.fusion == "rrf":
            # RRF đã gộp near-tie bằng hạng (dense bỏ phiếu); eps của near_tie
            # hiệu chỉnh cho thang linear blend → vô nghĩa ở thang RRF.
            get_logger("retrieval").warning(
                "near_tie bỏ qua khi reranker.fusion=rrf (RRF đã gộp near-tie bằng hạng)"
            )
            return ranked
        if rule != "dense":
            get_logger("retrieval").warning(
                "near_tie.rule=%s không hỗ trợ — bỏ qua (hỗ trợ: none|dense)", rule
            )
            return ranked
        eps = float(self.near_tie.get("eps", 0.05))
        key = {"dense": lambda r: r.dense_score, "none": lambda r: 0.0}[rule]

        resolved: list[RankedDocument] = []
        cluster: list[RankedDocument] = []
        order_index = {r.document_id: i for i, r in enumerate(ranked)}

        def flush() -> None:
            if not cluster:
                return
            if len(cluster) > 1:
                cluster.sort(key=lambda r: (-key(r), order_index[r.document_id]))
            resolved.extend(cluster)
            cluster.clear()

        for row in ranked:
            if cluster and abs(cluster[-1].score - row.score) > eps:
                flush()
            cluster.append(row)
        flush()
        return resolved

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
                        f"rerank={self._stage_times['rerank']:.1f}s, "
                        f"ltr={self._stage_times['ltr']:.1f}s"
                    ),
                )
        logger.info("Predict xong %d câu sau %.1fs", total, time.perf_counter() - started)
        return results

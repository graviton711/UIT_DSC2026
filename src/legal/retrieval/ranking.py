from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from legal.indexing.dense import DenseRetriever, resolve_dense_config
from legal.indexing.sparse import LexicalRetriever, _minmax
from legal.retrieval.repeals import CLEAN_REPEALS
from legal.retrieval.structural import StructuralInjector
from legal.utils.logging import get_logger
from legal.utils.models import Document, Question, RankedDocument

# Tắt tqdm progress bar khi load model weights (spam log kernel 100+ dòng).
os.environ.setdefault("TRANSFORMERS_TQDM_DISABLE", "1")


def rrf_fuse(
    *streams: np.ndarray,
    weights: list[float] | tuple[float, ...] | None = None,
    k: float = 60.0,
) -> np.ndarray:
    """Reciprocal Rank Fusion dùng chung inference + mining (fix 14/09).

    Cùng công thức từng nằm rời ở `_retrieval_scores` và
    `_hybrid_candidate_doc_ids` (bản sao tay — drift class). k=60 chuẩn:
    gold mà MỘT retriever tin (hạng cao) vẫn được giữ dù retriever kia
    chấm thấp. Hỗ trợ weights không đối xứng (Reranker dominance).
    """
    fused = np.zeros(len(streams[0]), dtype=np.float32)
    if weights is None:
        stream_weights = [1.0] * len(streams)
    else:
        stream_weights = list(weights)
    for w, scores in zip(stream_weights, streams):
        if w <= 0.0:
            continue
        order = np.argsort(-scores, kind="stable")
        ranks = np.empty(len(scores), dtype=np.float32)
        ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float32)
        fused += float(w) / (k + ranks)
    return fused


def candidates_fingerprint(config: dict) -> dict:
    """Fingerprint cửa sổ candidate — 1 nguồn duy nhất cho retrieve (ghi
    sidecar) và eval (assert khớp). Lệch chunk_selection/chunk_k/candidate_k/
    dense model mà chấm là đo số rác im lặng (vụ chunk sparse/dense 19/09)."""
    retrieval = config.get("retrieval", {})
    reranker = config.get("reranker", {})
    dense = retrieval.get("dense", {})
    return {
        "chunk_selection": str(reranker.get("chunk_selection", "sparse")),
        "chunk_k": int(reranker.get("chunk_k", 5)),
        "candidate_k": int(reranker.get("candidate_k", 40)),
        "dense_model": str(dense.get("model", "")),
        "dense_fusion": str(dense.get("fusion", "weighted")),
    }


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
        # Reranker Dominance: retrieval_weight < 1.0 hạ tỷ trọng first-stage
        # để ngăn first-stage phủ quyết (veto) docs reranker xếp cao. gated_top_k > 0
        # bảo toàn tuyệt đối top-k của reranker ở đầu danh sách.
        self.retrieval_weight = float(self.reranker_config.get("retrieval_weight", 1.0))
        self.gated_top_k = int(self.reranker_config.get("gated_top_k", 0))
        # Adaptive Tiered Chunking: danh sách ngưỡng [[up_to_rank, k_val], ...]
        adaptive_cfg = self.reranker_config.get("adaptive_chunk_k", None)
        self.adaptive_chunk_k = (
            [(int(item[0]), int(item[1])) for item in adaptive_cfg]
            if adaptive_cfg
            else None
        )
        self.documents_by_id = {document.document_id: document for document in documents}
        self.doc_id_to_index = {document.document_id: idx for idx, document in enumerate(documents)}
        self.structural_injector = StructuralInjector(documents)
        self._stage_times: dict[str, float] = {
            "score_all": 0.0,
            "rerank": 0.0,
        }

    def _retrieval_scores(
        self, query: str, dense_scores: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        retrieval_config = self.config["retrieval"]
        started = time.perf_counter()
        word, char, references = self.lexical.score_all(query)
        metadata_scores = self.lexical.metadata_scores_all(query)
        title_scores = self.lexical.score_title_all(query)
        dense = np.zeros(len(self.documents), dtype=np.float32)
        if dense_scores is not None:
            # Batch cross-question tính sẵn (score_all_batch) — cùng hợp đồng
            # output score_all (doc scores đã minmax).
            dense = dense_scores
        elif self.dense is not None:
            dense = self.dense.score_all(query, int(retrieval_config.get("candidate_k", 250)))
        sparse_combined = (
            float(retrieval_config.get("word_weight", 0.55)) * word
            + float(retrieval_config.get("char_weight", 0.35)) * char
            + float(retrieval_config.get("reference_weight", 0.10)) * references
            + float(retrieval_config.get("metadata_weight", 0.10)) * metadata_scores
        )
        title_weight = float(retrieval_config.get("title_weight", 0.0))
        if self.dense is not None:
            dense_config = retrieval_config.get("dense", {})
            fusion = str(dense_config.get("fusion", "weighted"))
            if fusion == "rrf":
                if title_weight > 0.0:
                    combined = rrf_fuse(
                        sparse_combined, dense, title_scores, weights=[1.0, 1.0, title_weight]
                    )
                else:
                    combined = rrf_fuse(sparse_combined, dense)
            else:
                dense_weight = float(dense_config.get("weight", 0.7))
                combined = (1.0 - dense_weight) * _minmax(sparse_combined) + dense_weight * _minmax(dense)
                if title_weight > 0.0:
                    combined += title_weight * title_scores
        else:
            if title_weight > 0.0:
                combined = rrf_fuse(sparse_combined, title_scores, weights=[1.0, title_weight])
            else:
                combined = sparse_combined
        self._stage_times["score_all"] = time.perf_counter() - started
        return combined, word + char, dense, references, metadata_scores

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
            # Structural Injection (Lever A): Thay thế tối đa 2 vị trí đuôi bằng văn bản viện dẫn từ Top 5
            cands_doc_ids = [self.document_ids[idx] for idx in candidate_indices]
            injected_doc_ids = self.structural_injector.inject_candidates(cands_doc_ids, max_inject=2)
            if injected_doc_ids != cands_doc_ids:
                candidate_indices = np.array(
                    [self.doc_id_to_index[did] for did in injected_doc_ids], dtype=np.int64
                )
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
                if self.adaptive_chunk_k is not None:
                    k_per_doc = []
                    for rank_idx in range(len(candidate_documents)):
                        doc_rank = rank_idx + 1
                        doc_k = chunk_k
                        for up_to_rank, val in self.adaptive_chunk_k:
                            if doc_rank <= up_to_rank:
                                doc_k = val
                                break
                        k_per_doc.append(doc_k)
                    actual_k: int | list[int] = k_per_doc
                else:
                    actual_k = chunk_k
                groups = self.lexical.best_chunk_texts(
                    query, candidate_documents, k=actual_k, scores=chunk_scores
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
                # Rank fusion: M1-M8 Multi-Signal Optimization Pipeline
                candidate_final = self._fuse_candidates_rrf(candidate_indices, scored)
                offset = float(combined.max()) + 1e-3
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
        return ranked

    def _fuse_candidates_rrf(
        self, candidate_indices: np.ndarray, scored: np.ndarray
    ) -> np.ndarray:
        """Hậu xử lý RRF tích hợp toàn bộ chuỗi Milestones M1-M8:

        1. Saturated Plateau Tie-Break (M1): s >= 0.99, Delta <= 1e-4 -> First-Stage order
        2. Top-FS Near-Tie Resolution (M8): s <= 0.01, Delta <= 1.5e-4, FS <= 4 vs FS >= 8
        3. Multi-Signal RRF Fusion (k=60, w_cb=retrieval_weight):
           - M3: Low-confidence tail penalty (cr >= 25, s < 0.02 -> -0.005)
           - M5: First-Stage consensus anchor (max_s < 0.0036, cr < 4 -> +0.008)
           - M6: Dual-Stage consensus bonus (cr < 3, s >= 0.15 -> +0.0003)
           - M7: High-Score deep rescue (s >= 0.95, cr >= 20 -> +0.003)
        4. Gated Top-1 Lock
        5. Clean Repeals Demotion (29 cặp luật/nghị định/thông tư từ CLEAN_REPEALS)
        """
        num_cands = len(candidate_indices)
        if num_cands == 0:
            return np.zeros(0, dtype=np.float32)

        # 1. Sắp xếp sơ bộ theo điểm Cross-Encoder
        raw_order = sorted(range(num_cands), key=lambda i: float(scored[i]), reverse=True)

        # 2. M1: Saturated plateau tie-break (s >= 0.99, Delta <= 1e-4)
        clusters: list[list[int]] = []
        curr_cluster = [raw_order[0]] if raw_order else []
        for i in raw_order[1:]:
            prev_sc = float(scored[curr_cluster[-1]])
            curr_sc = float(scored[i])
            if prev_sc >= 0.99 and curr_sc >= 0.99 and abs(prev_sc - curr_sc) <= 1e-4:
                curr_cluster.append(i)
            else:
                clusters.append(curr_cluster)
                curr_cluster = [i]
        if curr_cluster:
            clusters.append(curr_cluster)

        resolved: list[int] = []
        for cl in clusters:
            if len(cl) > 1:
                # candidate_indices đã sắp xếp theo First-Stage -> index i chính là thứ tự FS
                cl_sorted = sorted(cl, key=lambda idx: idx)
                resolved.extend(cl_sorted)
            else:
                resolved.extend(cl)

        # 3. M8: Top-FS Near-Tie Resolution (s <= 0.01, Delta <= 1.5e-4)
        changed = True
        while changed:
            changed = False
            for j in range(len(resolved) - 1):
                idx_b = resolved[j]
                idx_a = resolved[j + 1]
                s_b = float(scored[idx_b])
                s_a = float(scored[idx_a])
                fs_a = idx_a + 1
                fs_b = idx_b + 1
                if (
                    s_b <= 0.01
                    and s_a <= 0.01
                    and abs(s_b - s_a) <= 0.00015
                    and fs_a <= 4
                    and fs_b >= fs_a + 4
                ):
                    resolved[j], resolved[j + 1] = resolved[j + 1], resolved[j]
                    changed = True
                    break

        # 4. Multi-Signal RRF Fusion (M3, M5, M6, M7, M9)
        rr_ranks = {idx: r for r, idx in enumerate(resolved)}
        max_s = float(scored.max()) if num_cands > 0 else 0.0
        is_low_conf = max_s < 0.0036

        # M9: Controlled Statutory Affinity (Cap = 1, bonus = 0.0015)
        injector = getattr(self, "structural_injector", None)
        best_affinity_cand_idx = (
            injector.find_best_affinity_candidate(
                resolved,
                candidate_indices,
                scored,
                self.document_ids,
                max_s,
            )
            if injector is not None
            else None
        )

        fused = np.zeros(num_cands, dtype=np.float32)
        for i in range(num_cands):
            rr = rr_ranks[i]
            cr = i  # Thứ hạng 0-indexed trong First-Stage window
            s_rr = float(scored[i])

            tail_pen = 0.005 if (cr >= 25 and s_rr < 0.02) else 0.0
            boost = 0.008 if (is_low_conf and cr < 4) else 0.0
            consensus_boost = 0.0003 if (cr < 3 and s_rr >= 0.15) else 0.0
            deep_rescue = 0.003 if (s_rr >= 0.95 and cr >= 20) else 0.0
            aff_bonus = 0.0015 if (i == best_affinity_cand_idx) else 0.0

            fused[i] = (
                (1.0 / (self.rrf_k + rr + 1))
                + self.retrieval_weight * (1.0 / (self.rrf_k + cr + 1))
                - tail_pen
                + boost
                + consensus_boost
                + deep_rescue
                + aff_bonus
            )

        # 5. Gated Top-1 Lock
        candidate_sorted = sorted(range(num_cands), key=lambda i: float(fused[i]), reverse=True)
        if self.gated_top_k > 0 and resolved and resolved[0] in candidate_sorted:
            candidate_sorted.remove(resolved[0])
            candidate_sorted.insert(0, resolved[0])

        # 6. Clean Repeals Demotion (M2, M4, M8)
        base_doc_ids = {self.document_ids[candidate_indices[i]] for i in candidate_sorted}
        clean_sorted: list[int] = []
        demoted_sorted: list[int] = []
        for i in candidate_sorted:
            doc_id = self.document_ids[candidate_indices[i]]
            if doc_id in CLEAN_REPEALS:
                newer_id = CLEAN_REPEALS[doc_id]
                if newer_id in base_doc_ids:
                    demoted_sorted.append(i)
                    continue
            clean_sorted.append(i)
        final_candidate_order = clean_sorted + demoted_sorted

        # Gán điểm phân định tuyệt đối bảo toàn thứ tự xếp hạng
        candidate_final = np.zeros(num_cands, dtype=np.float32)
        for rank_pos, i in enumerate(final_candidate_order):
            candidate_final[i] = 1000.0 - float(rank_pos)

        return candidate_final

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
            if index % 10 == 0:
                per_question = (time.perf_counter() - started) / index
                remaining_minutes = per_question * (total - index) / 60
                logger.info(
                    "predict: %d/%d (tb %.1fs/câu, score_all %.2fs + rerank %.1fs, "
                    "còn ~%.0f phút)",
                    index,
                    total,
                    per_question,
                    self._stage_times["score_all"],
                    self._stage_times["rerank"],
                    remaining_minutes,
                )
        logger.info("Predict xong %d câu sau %.1fs", total, time.perf_counter() - started)
        return results

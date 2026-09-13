from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np

from legal.retrieval.ranking import HybridRanker
from legal.utils.config import project_path
from legal.utils.io import write_jsonl
from legal.utils.models import Document, Question

LOGGER = logging.getLogger(__name__)


def _negative_chunk_candidates(
    top: np.ndarray,
    chunk_doc_ids: np.ndarray,
    positive_ids: set[str],
    dedup_per_doc: int,
    neg_min_rank: int,
) -> list[int]:
    """Chunk sai doc trong top-N, rank >= neg_min_rank, dedup <=dedup_per_doc/doc.

    Bỏ qua K chunk hạng cao nhất (neg_min_rank) để tránh false negatives
    near-duplicate — recipe FlagEmbedding (range 2-200), Sentence Transformers
    (range_min 10), DRILL top-2/3 (skip top-5), ViDRILL (rank 10-40).
    """
    candidates: list[int] = []
    seen_per_doc: dict[str, int] = {}
    for rank, chunk_index in enumerate(top, start=1):
        document_id = chunk_doc_ids[int(chunk_index)]
        if document_id in positive_ids:
            continue
        if rank < neg_min_rank:
            continue
        seen = seen_per_doc.get(document_id, 0)
        if seen >= dedup_per_doc:
            continue
        seen_per_doc[document_id] = seen + 1
        candidates.append(int(chunk_index))
    return candidates


def _doc_maxpool_minmax(
    values: np.ndarray, chunk_doc_idx: np.ndarray, num_docs: int
) -> np.ndarray:
    """Max-pool chunk→doc + minmax — cùng công thức `_pool_chunks` + `_minmax`."""
    from legal.indexing.sparse import _minmax

    pooled = np.zeros(num_docs, dtype=np.float32)
    np.maximum.at(pooled, chunk_doc_idx, np.asarray(values, dtype=np.float32))
    return _minmax(pooled)


def _hybrid_candidate_doc_ids(
    sparse_combined: np.ndarray,
    dense_doc_scores: np.ndarray,
    documents: list[Document],
    top_k: int,
) -> set[str]:
    """Top-K doc ids theo RRF hybrid — sao chép `_retrieval_scores`
    (retrieval/ranking.py) để mining thấy đúng candidate inference.
    """
    rrf = np.zeros(len(documents), dtype=np.float32)
    for stream in (sparse_combined, dense_doc_scores):
        stream_order = np.argsort(-stream, kind="stable")
        ranks = np.empty(len(stream), dtype=np.float32)
        ranks[stream_order] = np.arange(1, len(stream) + 1, dtype=np.float32)
        rrf += 1.0 / (60.0 + ranks)
    top_docs = np.argsort(-rrf, kind="stable")[: min(top_k, len(documents))]
    return {documents[int(index)].document_id for index in top_docs}


def mine_training_pairs(
    config: dict[str, Any],
    documents: list[Document],
    questions: list[Question],
    negatives_per_query: int = 12,
    random_negatives: int = 2,
    chunk_n: int | None = None,
    dedup_per_doc: int | None = None,
    neg_min_rank: int | None = None,
    cap_pos: int | None = None,
    cap_hard: int | None = None,
    exclude_question_ids: set[str] | None = None,
    use_dense_positive: bool = False,
    use_hybrid_candidates: bool = False,
    hybrid_candidate_k: int | None = None,
) -> list[dict[str, Any]]:
    """Chunk-level mining: top-N chunk theo điểm sparse, nhãn theo doc.

    Positive = chunk thuộc doc answer trong top-N sparse. Khi có nhiều
    positive chunks: cap_pos=1 giữ chunk ĐẦU theo thứ tự sparse (default)
    hoặc chunk có điểm dense cao nhất (use_dense_positive=True — ViDRILL
    consensus). Negative = chunk sai doc còn lại, bỏ qua `neg_min_rank`
    hạng đầu (tránh false negative), dedup `dedup_per_doc` chunk/doc,
    random sample `negatives_per_query` từ window. Câu không có chunk
    positive nào trong top-N bị skip.

    `cap_pos`/`cap_hard` cắt số pair/câu TRÊN THỨ TỰ SAMPLE (pos đầu + hard
    đầu, không sort) — champion protocol 17/08. `exclude_question_ids` loại
    câu (dev) SAU khi mine — rng stream giữ nguyên, chống leak.

    `use_dense_positive=True`: load dense embeddings (AITeamVN) 1 lần,
    score mỗi positive chunk bằng cosine(query, chunk), giữ chunk điểm
    cao nhất thay vì chunk đầu theo sparse. Yêu cầu `out-index` mounted
    (artifacts/dense_cache/dense_*.npz).

    `use_hybrid_candidates=True`: cửa sổ candidate KHÔNG còn là top-N
    chunk toàn corpus mà là chunks thuộc top-K DOCS theo RRF hybrid
    (sparse_combined + dense, k=60 — y hệt `_retrieval_scores` lúc
    inference). K = `hybrid_candidate_k` hoặc `reranker.candidate_k`
    (40). Mục tiêu: pairs cùng phân phối candidate mà reranker thấy lúc
    rerank (stage-aware mining — LCE/MeVer/FPT-DRiLL). Chunk ordering
    bên trong window vẫn sparse (khớp `chunk_selection=sparse`).
    Cũng yêu cầu dense enabled + `out-index` mounted.
    """
    retrieval_config = json.loads(json.dumps(config))
    retrieval_config["reranker"]["type"] = "none"
    pipeline = HybridRanker(
        retrieval_config,
        documents,
        cache_dir=project_path(config, "artifacts/dense_cache"),
    )
    lexical = pipeline.lexical
    by_id = {document.document_id: document for document in documents}
    rng = random.Random(int(config.get("seed", 2026)))
    hybrid_k: int | None = None
    hybrid_qembs: np.ndarray | None = None
    hybrid_doc_emb: np.ndarray | None = None
    hybrid_chunk_doc: np.ndarray | None = None
    hybrid_num_docs = 0
    if use_hybrid_candidates:
        if not config.get("retrieval", {}).get("dense", {}).get("enabled"):
            raise ValueError(
                "use_hybrid_candidates cần retrieval.dense.enabled=true — "
                "CLI mine-negatives phải truyền --use-hybrid-candidates "
                "(đừng force-tắt dense)"
            )
        if pipeline.dense is None:
            raise ValueError(
                "use_hybrid_candidates cần DenseRetriever — mount out-index "
                "(artifacts/dense_cache/dense_*.npz)"
            )
        hybrid_k = hybrid_candidate_k or int(
            config.get("reranker", {}).get("candidate_k", 40)
        )
        hybrid_k = max(1, hybrid_k)
        import hashlib

        from sentence_transformers import SentenceTransformer

        dense_cfg = config.get("retrieval", {}).get("dense", {})
        dense_cache_dir = project_path(config, "artifacts/dense_cache")
        dense_cache_dir.mkdir(parents=True, exist_ok=True)
        model_name = str(dense_cfg.get("model", "AITeamVN/Vietnamese_Embedding_v2"))
        qtexts = [q.text for q in questions]
        # Disk cache query embeddings (29MB/7000 câu): mine lại bỏ qua
        # encode hoàn toàn — chìa khóa tốc độ iterative mining.
        qkey = hashlib.sha256(
            (model_name + "\n" + "\n".join(qtexts)).encode("utf-8")
        ).hexdigest()[:12]
        qcache = dense_cache_dir / f"qembs_{qkey}.npz"
        if qcache.exists():
            hybrid_qembs = np.asarray(
                np.load(qcache)["embeddings"], dtype=np.float32
            )
            LOGGER.info(
                "Query embeddings cache hit: %s (%d queries)",
                qcache.name, len(hybrid_qembs),
            )
        else:
            query_encoder = SentenceTransformer(model_name, trust_remote_code=True)
            encode_kwargs: dict[str, Any] = {
                "batch_size": 32,
                "normalize_embeddings": True,
                "show_progress_bar": False,
                "convert_to_numpy": True,
            }
            query_instruction = dense_cfg.get("query_instruction", "")
            if query_instruction:
                encode_kwargs["prompt"] = query_instruction + "\nQuery: "
            hybrid_qembs = np.asarray(
                query_encoder.encode(qtexts, **encode_kwargs), dtype=np.float32
            )
            np.savez(qcache, embeddings=hybrid_qembs)
            LOGGER.info(
                "Query embeddings cache miss — encoded %d queries → %s",
                len(hybrid_qembs), qcache.name,
            )
        # MRL truncate như DenseRetriever.score_all.
        embed_dim = int(dense_cfg.get("embed_dim", 0))
        if embed_dim and embed_dim < hybrid_qembs.shape[1]:
            hybrid_qembs = hybrid_qembs[:, :embed_dim]
            norms = np.linalg.norm(hybrid_qembs, axis=1, keepdims=True)
            hybrid_qembs = hybrid_qembs / np.maximum(norms, 1e-12)
        # Doc embeddings đã cache-load bởi pipeline.dense.fit — renormalize
        # 1 lần để dot = cosine (như nhánh dense-positive).
        hybrid_doc_emb = np.asarray(pipeline.dense.embeddings, dtype=np.float32)
        if embed_dim and embed_dim < hybrid_doc_emb.shape[1]:
            hybrid_doc_emb = hybrid_doc_emb[:, :embed_dim]
        norms = np.linalg.norm(hybrid_doc_emb, axis=1, keepdims=True)
        hybrid_doc_emb = hybrid_doc_emb / np.maximum(norms, 1e-12)
        hybrid_chunk_doc = np.asarray(
            pipeline.dense.chunk_document_indices, dtype=np.int64
        )
        hybrid_num_docs = int(pipeline.dense.num_documents)
        if hybrid_num_docs != len(documents):
            raise ValueError(
                f"dense docs ({hybrid_num_docs}) != documents ({len(documents)})"
            )
        LOGGER.info(
            "Hybrid candidates: %d queries, K=%d, qembs %s, doc_emb %s",
            len(questions), hybrid_k,
            hybrid_qembs.shape, hybrid_doc_emb.shape,
        )
    chunk_n = chunk_n or int(config.get("reranker", {}).get("chunk_n", 100) or 100)
    dedup_per_doc = dedup_per_doc or int(
        config.get("reranker", {}).get("chunk_neg_dedup", 2) or 2
    )
    if neg_min_rank is None:
        neg_min_rank = int(
            config.get("reranker", {}).get("chunk_neg_min_rank", 5) or 5
        )
    chunk_n = max(1, chunk_n)
    dedup_per_doc = max(1, dedup_per_doc)
    neg_min_rank = max(1, neg_min_rank)
    chunk_doc_ids = np.fromiter(
        (documents[index].document_id for index in lexical.chunk_document_indices),
        dtype=object,
        count=len(lexical.chunk_document_indices),
    )
    chunk_texts = [
        f"{chunk.title}\n{chunk.content}".strip() for chunk in lexical.chunks
    ]
    # Dense positive selection: load embeddings + query encoder 1 lần.
    dense_embeddings: np.ndarray | None = None
    query_encoder = None
    if use_dense_positive:
        dense_cache_dir = project_path(config, "artifacts/dense_cache")
        npz_files = list(dense_cache_dir.glob("dense_*.npz"))
        if not npz_files:
            raise FileNotFoundError(
                f"Không tìm thấy dense npz trong {dense_cache_dir} — "
                "cần mount out-index (artifacts/dense_cache/dense_*.npz)"
            )
        cached = np.load(npz_files[0])
        dense_embeddings = cached["embeddings"]
        if len(dense_embeddings) != len(lexical.chunks):
            raise ValueError(
                f"dense chunks ({len(dense_embeddings)}) != lexical chunks "
                f"({len(lexical.chunks)}) — dense_consensus cần dense thừa kế chunking lexical"
            )
        # Renormalize để dot product = cosine
        norms = np.linalg.norm(dense_embeddings, axis=1, keepdims=True)
        dense_embeddings = dense_embeddings / np.maximum(norms, 1e-12)
        from sentence_transformers import SentenceTransformer
        dense_config = config.get("retrieval", {}).get("dense", {})
        model_name = str(dense_config.get("model", "AITeamVN/Vietnamese_Embedding_v2"))
        query_encoder = SentenceTransformer(model_name, trust_remote_code=True)
        LOGGER.info(
            "Dense positive selection: loaded %d chunk embeddings + %s query encoder",
            len(dense_embeddings),
            model_name,
        )
    all_ids = list(by_id)
    records: list[dict[str, Any]] = []
    for processed, question in enumerate(questions, start=1):
        if processed % 500 == 0 or processed == len(questions):
            LOGGER.info("mine: %d/%d câu", processed, len(questions))
        positive_ids = set(question.positive_document_ids)
        if not positive_ids:
            raise ValueError(f"Question {question.question_id} không có nhãn")
        invalid = positive_ids - set(by_id)
        if invalid:
            raise ValueError(f"Nhãn {sorted(invalid)} không tồn tại trong corpus")
        scores = lexical.score_chunks(question.text)
        order = np.argsort(-scores)
        if use_hybrid_candidates and hybrid_k is not None:
            # Stage-aware mining: sparse per-question (nhanh ~0.2s),
            # dense vectorized 1 matmul (~5ms). Window trống → skip.
            qi = processed - 1
            word, char, references = lexical.score_all(question.text)
            metadata_scores = lexical.metadata_scores_all(question.text)
            rcfg = config["retrieval"]
            sparse_combined = (
                float(rcfg.get("word_weight", 0.55)) * word
                + float(rcfg.get("char_weight", 0.35)) * char
                + float(rcfg.get("reference_weight", 0.10)) * references
                + float(rcfg.get("metadata_weight", 0.10)) * metadata_scores
            )
            dense_doc = _doc_maxpool_minmax(
                hybrid_doc_emb @ hybrid_qembs[qi],
                hybrid_chunk_doc,
                hybrid_num_docs,
            )
            allowed_ids = _hybrid_candidate_doc_ids(
                sparse_combined, dense_doc, documents, hybrid_k
            )
            mask = np.fromiter(
                (chunk_doc_ids[int(index)] in allowed_ids for index in order),
                dtype=bool,
                count=len(order),
            )
            order = order[mask]
        top = order[: min(chunk_n, len(order))]
        positive_chunks = [
            int(chunk_index)
            for chunk_index in top
            if chunk_doc_ids[int(chunk_index)] in positive_ids
        ]
        if not positive_chunks:
            continue
        # Dense consensus: giữ chunk positive có điểm dense cao nhất
        # thay vì chunk đầu theo thứ tự sparse (ViDRILL protocol).
        if use_dense_positive and dense_embeddings is not None and query_encoder is not None:
            dense_config = config.get("retrieval", {}).get("dense", {})
            query_instruction = dense_config.get("query_instruction", "")
            encode_kwargs: dict[str, Any] = {
                "batch_size": 1,
                "normalize_embeddings": True,
                "show_progress_bar": False,
                "convert_to_numpy": True,
            }
            if query_instruction:
                encode_kwargs["prompt"] = query_instruction + "\nQuery: "
            qemb = np.asarray(
                query_encoder.encode([question.text], **encode_kwargs),
                dtype=np.float32,
            )[0]
            # Dot product trên normalized vectors = cosine similarity
            pos_scores = dense_embeddings[positive_chunks] @ qemb
            best_idx = int(np.argmax(pos_scores))
            positive_chunks = [positive_chunks[best_idx]]
        candidates = _negative_chunk_candidates(
            top, chunk_doc_ids, positive_ids, dedup_per_doc, neg_min_rank
        )
        negative_chunks = rng.sample(
            candidates, min(negatives_per_query, len(candidates))
        )
        selected = [(index, 1) for index in positive_chunks] + [
            (index, 0) for index in negative_chunks
        ]
        if cap_pos is not None or cap_hard is not None:
            # Champion protocol: cắt trên THỨ TỰ SAMPLE — pos đầu rồi hard
            # đầu, không sort lại (file champion 17/08 giữ thứ tự window).
            kept: list[tuple[int, int]] = []
            pos_taken = 0
            hard_taken = 0
            for chunk_index, label in selected:
                if label == 1:
                    if cap_pos is not None and pos_taken >= cap_pos:
                        continue
                    pos_taken += 1
                elif cap_hard is not None and hard_taken >= cap_hard:
                    continue
                else:
                    hard_taken += 1
                kept.append((chunk_index, label))
            selected = kept
        question_rows: list[dict[str, Any]] = []
        used_docs = {chunk_doc_ids[index] for index, _ in selected}
        if random_negatives:
            remaining = [
                item
                for item in all_ids
                if item not in positive_ids and item not in used_docs
            ]
            if remaining:
                picked = rng.sample(remaining, min(random_negatives, len(remaining)))
                # Cap bật (champion protocol): vẫn sample để giữ rng stream
                # nhất quán protocol gốc, nhưng không ghi random negatives.
                if cap_pos is None and cap_hard is None:
                    groups = lexical.best_chunk_texts(
                        question.text,
                        [by_id[item] for item in picked],
                        k=1,
                        scores=scores,
                    )
                    for document_id, passages in zip(picked, groups):
                        for passage in passages:
                            question_rows.append(
                                {
                                    "question_id": question.question_id,
                                    "query": question.text,
                                    "document_id": document_id,
                                    "passage": passage,
                                    "label": 0,
                                    "retrieval_score": 0.0,
                                }
                            )
        for chunk_index, label in selected:
            question_rows.append(
                {
                    "question_id": question.question_id,
                    "query": question.text,
                    "document_id": chunk_doc_ids[chunk_index],
                    "passage": chunk_texts[chunk_index],
                    "label": label,
                    "retrieval_score": float(scores[chunk_index]),
                }
            )
        if exclude_question_ids is not None and question.question_id in exclude_question_ids:
            # Dev: vẫn mine đủ (rng stream nhất quán với protocol gốc) nhưng
            # không ghi pairs — chống leak.
            continue
        records.extend(question_rows)
    return records


def save_training_pairs(path: str | Path, records: list[dict[str, Any]]) -> None:
    write_jsonl(path, records)


def sweep_chunk_n(
    config: dict[str, Any],
    documents: list[Document],
    questions: list[Question],
    ns: list[int],
    max_questions: int = 0,
    negatives_per_query: int = 14,
    dedup_per_doc: int = 2,
    neg_min_rank: int | None = None,
) -> dict[str, Any]:
    """Khảo sát N (số chunk candidate/query) cho chunk-level mining.

    Mô phỏng đúng `mine_training_pairs` (skip `neg_min_rank`, dedup
    `dedup_per_doc`, random sample `negatives_per_query`): với mỗi câu sort
    điểm sparse một lần, rồi với mỗi N đếm positive chunks trong top-N và
    rank của các negative sample được.
    """
    retrieval_config = json.loads(json.dumps(config))
    retrieval_config["reranker"]["type"] = "none"
    pipeline = HybridRanker(
        retrieval_config,
        documents,
        cache_dir=project_path(config, "artifacts/dense_cache"),
    )
    lexical = pipeline.lexical
    if max_questions > 0:
        questions = questions[:max_questions]
    if neg_min_rank is None:
        neg_min_rank = int(
            config.get("reranker", {}).get("chunk_neg_min_rank", 5) or 5
        )
    neg_min_rank = max(1, neg_min_rank)
    rng = random.Random(int(config.get("seed", 2026)))
    chunk_doc_ids = np.fromiter(
        (documents[index].document_id for index in lexical.chunk_document_indices),
        dtype=object,
        count=len(lexical.chunk_document_indices),
    )
    per_n: dict[int, list[int]] = {n: [] for n in ns}
    retained: dict[int, list[bool]] = {n: [] for n in ns}
    neg_ranks: dict[int, list[list[int]]] = {n: [] for n in ns}
    for question in questions:
        positive_ids = set(question.positive_document_ids)
        scores = lexical.score_chunks(question.text)
        order = np.argsort(-scores)
        rank_of = np.empty_like(order)
        rank_of[order] = np.arange(len(order))
        is_positive = np.fromiter(
            (document_id in positive_ids for document_id in chunk_doc_ids),
            dtype=bool,
            count=len(chunk_doc_ids),
        )
        for n in ns:
            top = order[: min(n, len(order))]
            selected_pos = is_positive[top]
            per_n[n].append(int(selected_pos.sum()))
            retained[n].append(bool(selected_pos.any()))
            candidates = _negative_chunk_candidates(
                top, chunk_doc_ids, positive_ids, dedup_per_doc, neg_min_rank
            )
            sampled = rng.sample(
                candidates, min(negatives_per_query, len(candidates))
            )
            neg_ranks[n].append([int(rank_of[index]) + 1 for index in sampled])
    stats: list[dict[str, Any]] = []
    for n in ns:
        total = len(retained[n])
        kept = sum(retained[n])
        pos_values = [value for value, flag in zip(per_n[n], retained[n]) if flag]
        all_ranks = [rank for ranks in neg_ranks[n] for rank in ranks]
        stats.append(
            {
                "n": n,
                "retained_questions": kept,
                "retained_pct": round(100.0 * kept / total, 1) if total else 0.0,
                "median_positive_chunks": median(pos_values) if pos_values else 0.0,
                "median_negative_rank": median(all_ranks) if all_ranks else 0.0,
                "median_pairs_per_question": median(
                    [p + len(r) for p, r in zip(per_n[n], neg_ranks[n])]
                ),
            }
        )
    return {
        "ns": ns,
        "questions": len(questions),
        "total_chunks": len(chunk_doc_ids),
        "config": {
            "negatives_per_query": negatives_per_query,
            "dedup_per_doc": dedup_per_doc,
            "neg_min_rank": neg_min_rank,
        },
        "per_n": stats,
    }

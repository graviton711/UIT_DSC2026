from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np

from legal.indexing.dense import _scores_from_embedding
from legal.retrieval.ranking import HybridRanker
from legal.utils.config import project_path, require_seed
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


def _hybrid_candidate_doc_order(
    sparse_combined: np.ndarray,
    dense_doc_scores: np.ndarray,
    documents: list[Document],
    top_k: int,
) -> list[str]:
    """Top-K doc ids theo RRF hybrid, GIỮ THỨ TỰ hạng.

    Dùng chung `rrf_fuse` với inference (fix 14/09). Trả list (không set) để
    mining mirror serve được thứ tự doc trong window.
    """
    from legal.retrieval.ranking import rrf_fuse

    rrf = rrf_fuse(sparse_combined, dense_doc_scores)
    top_docs = np.argsort(-rrf, kind="stable")[: min(top_k, len(documents))]
    return [documents[int(index)].document_id for index in top_docs]


def _hybrid_candidate_doc_ids(
    sparse_combined: np.ndarray,
    dense_doc_scores: np.ndarray,
    documents: list[Document],
    top_k: int,
) -> set[str]:
    """Top-K doc ids theo RRF hybrid (set — cho đường lọc order cũ)."""
    return set(_hybrid_candidate_doc_order(sparse_combined, dense_doc_scores, documents, top_k))


def _load_shared_qembs(artifacts_dir, questions, model_name, embed_dim):
    """Ma trận query embeddings do mine lần trước lưu (`qembs_train.npz`).

    Khớp model + embed_dim + `question_id` đúng thứ tự thì dùng — lệch/thiếu
    là None (fallback encode như cũ). All-or-nothing: không trộn nửa-nọ
    nửa-kia (khó truy nguồn).
    """
    path = Path(artifacts_dir) / "qembs_train.npz"
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            ids = [str(x) for x in data["ids"]]
            emb = np.asarray(data["embeddings"], dtype=np.float32)
            model = str(data["model"])
            dim = int(data["embed_dim"])
    except (OSError, KeyError, ValueError):
        return None
    if model != model_name or dim != int(embed_dim):
        return None
    if ids != [q.question_id for q in questions]:
        return None
    if emb.ndim != 2 or emb.shape[0] != len(questions):
        return None
    return emb


def _save_shared_qembs(artifacts_dir, questions, model_name, embed_dim, matrix, logger) -> None:
    """Lưu qembs cho lần mine sau (28MB) — đi kèm dataset out-qembs."""
    path = Path(artifacts_dir) / "qembs_train.npz"
    try:
        Path(artifacts_dir).mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as handle:
            np.savez_compressed(
                handle,
                ids=np.asarray([q.question_id for q in questions]),
                embeddings=np.asarray(matrix, dtype=np.float32),
                model=np.asarray(str(model_name)),
                embed_dim=np.asarray(int(embed_dim)),
            )
        logger.info("Đã lưu shared qembs %s (%d queries)", path.name, len(questions))
    except OSError as exc:
        logger.warning("Không lưu được shared qembs (%s) — lần sau encode lại", exc)


def _doc_chunk_slices(chunk_doc_idx: np.ndarray) -> dict[int, np.ndarray]:
    """chunk indices theo từng doc — sort 1 lần thay vì nonzero-scan mỗi câu.

    `np.nonzero(chunk_doc_idx == i)` 40 lần/câu trên 267k phần tử là điểm nóng
    mine (~0.3s/câu). Sort stable 1 lần (~0.5s tổng), mỗi câu chỉ slice.
    Thứ tự trong slice = chỉ số chunk tăng dần = đúng thứ tự nonzero →
    argpartition sau đó cho kết quả bit-identical.
    """
    order = np.argsort(chunk_doc_idx, kind="stable")
    keys, starts = np.unique(chunk_doc_idx[order], return_index=True)
    bounds = np.append(starts, len(order))
    return {int(k): order[s:e] for k, s, e in zip(keys, bounds[:-1], bounds[1:])}


def _inference_window_candidates(
    select_scores: np.ndarray,
    chunk_doc_idx: np.ndarray,
    doc_order: list[str],
    document_indices: dict[str, int],
    chunk_k: int,
    doc_slices: dict[int, np.ndarray] | None = None,
) -> list[int]:
    """Candidate chunk của cửa sổ serve: mỗi doc top-`chunk_k` theo select_scores.

    Mirror `LexicalRetriever.best_chunk_indices` (cùng argpartition + argsort)
    nhưng chạy theo THỨ TỰ doc RRF → candidate list trùng khít cái reranker
    gặp lúc inference. Doc không có chunk bị bỏ qua (serve cũng vậy).
    `doc_slices` (từ `_doc_chunk_slices`) thay scan — bit-identical.
    """
    picks: list[int] = []
    for doc_id in doc_order:
        doc_index = document_indices.get(doc_id)
        if doc_index is None:
            continue
        if doc_slices is not None:
            idxs = doc_slices.get(doc_index, np.empty(0, dtype=np.intp))
        else:
            idxs = np.nonzero(chunk_doc_idx == doc_index)[0]
        if not len(idxs):
            continue
        take = min(max(1, chunk_k), len(idxs))
        chosen = idxs[np.argpartition(-select_scores[idxs], take - 1)[:take]]
        chosen = chosen[np.argsort(-select_scores[chosen])]
        picks.extend(int(index) for index in chosen)
    return picks


def _hybrid_doc_hardness(doc_order: list[str]) -> dict[str, float]:
    """Độ khó negative theo hạng RRF doc (đúng thứ tự serve).

    Train caps giữ `retrieval_score` DESC → hardest-blocker (doc RRF hạng cao,
    đúng kẻ giết gold lúc inference), thay vì chunk sparse cao (có thể nằm ở
    doc RRF hạng 30 vô hại). Mine v6: score_source=sparse nhưng neg mang điểm
    hybrid — sparse chỉ chọn pool, hybrid quyết thứ tự giữ.

    PHẢI dương (1/rank): `_cap_pairs_per_question` phân loại hard/random bằng
    `retrieval_score > 0` — giá trị âm (bản đầu) rớt hết vào nhóm random rồi bị
    `neg_random=0` cắt sạch (bug train-v6 19/09: 32.757 pos / 0 neg, loss sập
    về 0). Rank 1 → 1.0 cao nhất, giữ thứ tự hardest-first.
    """
    return {doc_id: 1.0 / rank for rank, doc_id in enumerate(doc_order, start=1)}


def _inference_chunk_scores(
    config: dict[str, Any],
    pipeline: HybridRanker,
    lexical: Any,
    query: str,
    sparse_scores: np.ndarray,
    query_embedding: np.ndarray | None = None,
) -> np.ndarray:
    """Chunk score ĐÚNG như serve — đọc `reranker.chunk_selection` (ranking.py).

    `dense`: điểm dense từng chunk (cần embeddings == lexical chunks, guard y
    hệt `HybridRanker.rank`). `sparse` (mặc định): giữ điểm sparse.
    `query_embedding`: qemb đã encode sẵn cho câu này (mine batch 1 lần) —
    tái dùng thay vì forward 568M lại mỗi câu. Cùng weights/instruction/MRL
    truncate + masked pooling (batch-invariant) → bit-identical.
    """
    selection = str(config.get("reranker", {}).get("chunk_selection", "sparse"))
    if selection != "dense":
        return sparse_scores
    if pipeline.dense is None:
        raise ValueError("chunk_selection=dense cần retrieval.dense.enabled=true")
    if len(pipeline.dense.embeddings) != len(lexical.chunks):
        raise ValueError(
            f"dense chunks ({len(pipeline.dense.embeddings)}) != lexical "
            f"chunks ({len(lexical.chunks)}) — chunk_selection=dense chỉ đúng khi "
            "dense thừa kế chunking lexical"
        )
    if query_embedding is not None:
        return np.asarray(
            pipeline.dense.embeddings @ np.asarray(query_embedding, dtype=np.float32),
            dtype=np.float32,
        )
    return np.asarray(pipeline.dense.chunk_scores(query), dtype=np.float32)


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
    use_hybrid_candidates: bool = False,
    hybrid_candidate_k: int | None = None,
    inference_window: bool = False,
    score_source: str = "sparse",
    perc_pos: float = 0.95,
) -> list[dict[str, Any]]:
    """Chunk-level mining: top-N chunk, positive/negative theo score_source.

    score_source="sparse" (mặc định): giữ nguyên protocol champion 17/08 —
    positive = chunk đầu theo sparse rank, negative = random từ sparse window.

    score_source="reranker": zero-shot reranker score cho cả positive selection
    và negative filtering. Positive = chunk gold có reranker score CAO nhất.
    Negative = negatives mà reranker đang nhầm (score > 0). PercPos filter:
    skip negatives có score > perc_pos × max_gold_score (NV-Retriever).
    Nếu reranker load fail → fallback sparse + warning.

    `use_hybrid_candidates=True`: cửa sổ candidate = chunks thuộc top-K
    DOCS theo RRF hybrid, chunk ordering vẫn sparse.

    `inference_window=True` (mine v5/v6): mirror ĐÚNG cửa sổ serve — top-K doc RRF
    hybrid → mỗi doc top-`reranker.chunk_k` chunk theo CÙNG scorer serve
    (`reranker.chunk_selection`: dense|sparse) → candidate list = đúng 200
    chunk reranker gặp lúc inference. Cần `use_hybrid_candidates=True` + dense.
    Negative lấy từ chính window này (thay vì sparse top-100 chỉ phủ ~6 doc).
    Mine v6: neg mang hạng RRF doc (`_hybrid_doc_hardness`) để train caps giữ
    hardest-blocker thay vì chunk sparse cao.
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
    rng = random.Random(require_seed(config))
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
        shared = _load_shared_qembs(
            project_path(config, "artifacts"), questions, model_name,
            int(dense_cfg.get("embed_dim", 0)),
        )
        shared_hit = shared is not None
        if shared_hit:
            hybrid_qembs = shared
            LOGGER.info(
                "Query embeddings shared hit: qembs_train.npz (%d queries) — "
                "khỏi encode lại",
                len(hybrid_qembs),
            )
            qcache = None
        else:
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
                    # Batch lớn cho CPU vectorize (queries ngắn, ~67MB/batch) —
                    # masked pooling nên batch-size không đổi giá trị embeddings.
                    "batch_size": 256,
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
        if not shared_hit:
            # Lưu cho lần mine sau (đi kèm dataset out-qembs) — matrix đã trim,
            # đúng thứ dùng tiếp nên load về xài ngay không xử lý thêm.
            _save_shared_qembs(
                project_path(config, "artifacts"), questions, model_name,
                embed_dim, hybrid_qembs, LOGGER,
            )
        # Doc embeddings đã cache-load bởi pipeline.dense.fit — renormalize
        # 1 lần để dot = cosine.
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
    if inference_window and not use_hybrid_candidates:
        raise ValueError(
            "inference_window cần use_hybrid_candidates=True — window serve = "
            "top-K doc RRF hybrid (không phải sparse top-N chunk)"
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
    # chunk→doc POSITION (int) cho max-pool; document_id (str) KHÔNG dùng
    # làm index numpy được (IndexError 15/09 trên kernel retrieve-candidates).
    chunk_doc_idx = np.asarray(lexical.chunk_document_indices, dtype=np.intp)
    doc_slices = _doc_chunk_slices(chunk_doc_idx)
    chunk_doc_ids = np.fromiter(
        (documents[index].document_id for index in lexical.chunk_document_indices),
        dtype=object,
        count=len(lexical.chunk_document_indices),
    )
    chunk_texts = [
        f"{chunk.title}\n{chunk.content}".strip() for chunk in lexical.chunks
    ]
    all_ids = list(by_id)
    # --- Reranker mining: load stock reranker (zero-shot) ---
    reranker = None
    if score_source == "reranker":
        from legal.retrieval.rerank import build_reranker

        reranker_cfg = json.loads(json.dumps(config))
        reranker_cfg.setdefault("reranker", {})
        reranker_cfg["reranker"]["type"] = "transformer"
        reranker_cfg["reranker"].setdefault(
            "model_path", "BAAI/bge-reranker-v2-m3"
        )
        reranker_cfg["reranker"].setdefault("batch_size", 16)
        reranker_cfg["reranker"].setdefault("max_length", 2048)
        try:
            reranker = build_reranker(
                reranker_cfg.get("reranker"), project_root=None
            )
            LOGGER.info(
                "Reranker mining: loaded %s (batch_size=%s, max_length=%s)",
                reranker_cfg["reranker"]["model_path"],
                reranker_cfg["reranker"]["batch_size"],
                reranker_cfg["reranker"]["max_length"],
            )
        except (RuntimeError, OSError, ImportError):
            LOGGER.warning(
                "Reranker mining: không thể load reranker — fallback sparse",
                exc_info=True,
            )
            reranker = None
    records: list[dict[str, Any]] = []
    recall_at_40_hits = 0
    recall_at_40_total = 0
    window_kept = 0
    window_total = 0
    for processed, question in enumerate(questions, start=1):
        if processed % 500 == 0 or processed == len(questions):
            LOGGER.info("mine: %d/%d câu", processed, len(questions))
        positive_ids = set(question.positive_document_ids)
        if not positive_ids:
            raise ValueError(f"Question {question.question_id} không có nhãn")
        invalid = positive_ids - set(by_id)
        if invalid:
            raise ValueError(f"Nhãn {sorted(invalid)} không tồn tại trong corpus")
        chunk_word, chunk_char = lexical.score_chunk_channels(question.text)
        scores = chunk_word + chunk_char
        order = np.argsort(-scores)
        # Recall@40: max-pool chunk→doc, check gold in top-40 docs
        doc_scores = np.zeros(len(documents), dtype=np.float32)
        np.maximum.at(doc_scores, chunk_doc_idx, np.asarray(scores, dtype=np.float32))
        top_40_doc_ids = set()
        for idx in np.argsort(-doc_scores)[:40]:
            top_40_doc_ids.add(documents[int(idx)].document_id)
        recall_at_40_total += 1
        if positive_ids & top_40_doc_ids:
            recall_at_40_hits += 1
        hybrid_hardness: dict[str, float] | None = None
        if use_hybrid_candidates and hybrid_k is not None:
            # Stage-aware mining: sparse per-question (nhanh ~0.2s),
            # dense vectorized 1 matmul (~5ms). Window trống → skip.
            qi = processed - 1
            word, char, references = lexical.score_all(
                question.text, chunk_scores=(chunk_word, chunk_char)
            )
            metadata_scores = lexical.metadata_scores_all(question.text)
            rcfg = config["retrieval"]
            sparse_combined = (
                float(rcfg.get("word_weight", 0.55)) * word
                + float(rcfg.get("char_weight", 0.35)) * char
                + float(rcfg.get("reference_weight", 0.10)) * references
                + float(rcfg.get("metadata_weight", 0.10)) * metadata_scores
            )
            dense_doc = _scores_from_embedding(
                hybrid_doc_emb,
                pipeline.dense.index,
                hybrid_chunk_doc,
                hybrid_num_docs,
                hybrid_qembs[qi],
                int(config.get("retrieval", {}).get("candidate_k", 250)),
            )
            allowed_order = _hybrid_candidate_doc_order(
                sparse_combined, dense_doc, documents, hybrid_k
            )
            allowed_ids = set(allowed_order)
            if inference_window:
                # Mirror serve: mỗi doc trong window lấy top-`chunk_k` chunk theo
                # ĐÚNG scorer inference (dense nếu chunk_selection=dense), xếp
                # theo hạng doc RRF — candidate list = đúng cái reranker gặp.
                select_scores = _inference_chunk_scores(
                    config, pipeline, lexical, question.text, scores,
                    query_embedding=hybrid_qembs[qi],
                )
                serve_chunk_k = max(
                    1, int(config.get("reranker", {}).get("chunk_k", 5) or 5)
                )
                picks = _inference_window_candidates(
                    select_scores,
                    chunk_doc_idx,
                    allowed_order,
                    lexical.document_indices,
                    serve_chunk_k,
                    doc_slices=doc_slices,
                )
                order = np.asarray(picks, dtype=np.intp)
                hybrid_hardness = _hybrid_doc_hardness(allowed_order)
            else:
                hybrid_hardness = None
                mask = np.fromiter(
                    (chunk_doc_ids[int(index)] in allowed_ids for index in order),
                    dtype=bool,
                    count=len(order),
                )
                order = order[mask]
        top = (
            order
            if inference_window
            else order[: min(chunk_n, len(order))]
        )
        positive_chunks = [
            int(chunk_index)
            for chunk_index in top
            if chunk_doc_ids[int(chunk_index)] in positive_ids
        ]
        if not positive_chunks:
            window_total += 1
            continue
        window_total += 1
        window_kept += 1
        # --- Reranker scoring ---
        reranker_scores: np.ndarray | None = None
        s_pos_max = 0.0
        if reranker is not None and len(top) > 0:
            try:
                top_texts = [chunk_texts[int(idx)] for idx in top]
                reranker_scores = reranker.score_chunks(question.text, top_texts)
                # Lấy max score trong các positive chunks
                pos_mask = np.fromiter(
                    (chunk_doc_ids[int(idx)] in positive_ids for idx in top),
                    dtype=bool,
                    count=len(top),
                )
                pos_scores = reranker_scores[pos_mask]
                if len(pos_scores) > 0:
                    s_pos_max = float(pos_scores.max())
            except (RuntimeError, OSError, ValueError):
                LOGGER.warning(
                    "Reranker score fail cho câu %s — fallback sparse",
                    question.question_id,
                    exc_info=True,
                )
                reranker_scores = None
        # Positive selection: nếu reranker active, chọn chunk gold có score cao nhất
        if reranker is not None and reranker_scores is not None:
            # Map chunk_index (trong top) → reranker score
            pos_chunk_scores = [
                (int(idx), float(reranker_scores[i]))
                for i, idx in enumerate(top)
                if chunk_doc_ids[int(idx)] in positive_ids
            ]
            pos_chunk_scores.sort(key=lambda x: x[1], reverse=True)
            positive_chunks = [pos_chunk_scores[0][0]]
        # PercPos filter: bỏ negatives mà reranker đã chấm đúng
        negative_chunks: list[int] = []
        if reranker is not None and reranker_scores is not None and s_pos_max > 1e-6:
            threshold = perc_pos * s_pos_max
            candidates = _negative_chunk_candidates(
                top, chunk_doc_ids, positive_ids, dedup_per_doc, neg_min_rank
            )
            # Lọc theo reranker score
            filtered = []
            skipped_false_neg = 0
            for ci in candidates:
                idx_in_top = int(np.where(top == ci)[0][0]) if ci in top else -1
                if idx_in_top >= 0 and float(reranker_scores[idx_in_top]) > threshold:
                    skipped_false_neg += 1
                    continue
                filtered.append(ci)
            if skipped_false_neg > 0:
                LOGGER.debug(
                    "PercPos: câu %s bỏ %d/%d negatives (threshold=%.4f)",
                    question.question_id, skipped_false_neg, len(candidates), threshold,
                )
            negative_chunks = rng.sample(
                filtered, min(negatives_per_query, len(filtered))
            )
        else:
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
            # retrieval_score: reranker score nếu active; neg ở inference-window
            # mang hạng RRF doc (mine v6); còn lại sparse score.
            if reranker_scores is not None and label == 1:
                # Positive: dùng reranker score (đã chọn chunk cao nhất)
                idx_in_top = int(np.where(top == chunk_index)[0][0]) if chunk_index in top else -1
                rscore = float(reranker_scores[idx_in_top]) if idx_in_top >= 0 else float(scores[chunk_index])
            elif reranker_scores is not None and label == 0:
                # Negative: dùng reranker score (boundary signal)
                idx_in_top = int(np.where(top == chunk_index)[0][0]) if chunk_index in top else -1
                rscore = float(reranker_scores[idx_in_top]) if idx_in_top >= 0 else 0.0
            elif label == 0 and hybrid_hardness is not None:
                # Mine v6: neg mang hạng RRF doc (blocker hạng cao = khó nhất),
                # không phải sparse chunk score. Train caps giữ top DESC.
                rscore = hybrid_hardness.get(
                    str(chunk_doc_ids[chunk_index]), float(scores[chunk_index])
                )
            else:
                rscore = float(scores[chunk_index])
            question_rows.append(
                {
                    "question_id": question.question_id,
                    "query": question.text,
                    "document_id": chunk_doc_ids[chunk_index],
                    "passage": chunk_texts[chunk_index],
                    "label": label,
                    "retrieval_score": rscore,
                }
            )
        if exclude_question_ids is not None and question.question_id in exclude_question_ids:
            # Dev: vẫn mine đủ (rng stream nhất quán với protocol gốc) nhưng
            # không ghi pairs — chống leak.
            continue
        records.extend(question_rows)
    recall_pct = 100.0 * recall_at_40_hits / recall_at_40_total if recall_at_40_total else 0.0
    LOGGER.info(
        "Recall@40 (sparse, chunk→doc max-pool): %d/%d = %.1f%%",
        recall_at_40_hits, recall_at_40_total, recall_pct,
    )
    if use_hybrid_candidates:
        kept_pct = 100.0 * window_kept / window_total if window_total else 0.0
        LOGGER.info(
            "Window hybrid/inference giữ gold: %d/%d = %.1f%% "
            "(câu không gold trong window bị skip)",
            window_kept, window_total, kept_pct,
        )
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
    rng = random.Random(require_seed(config))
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

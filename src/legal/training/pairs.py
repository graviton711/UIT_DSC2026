from __future__ import annotations

import json
import random
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np

from legal.retrieval.ranking import HybridRanker
from legal.utils.config import project_path
from legal.utils.io import write_jsonl
from legal.utils.models import Document, Question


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


def mine_training_pairs(
    config: dict[str, Any],
    documents: list[Document],
    questions: list[Question],
    negatives_per_query: int = 12,
    random_negatives: int = 2,
    chunk_n: int | None = None,
    dedup_per_doc: int | None = None,
    neg_min_rank: int | None = None,
) -> list[dict[str, Any]]:
    """Chunk-level mining: top-N chunk theo điểm sparse, nhãn theo doc.

    Positive = MỌI chunk trong top-N thuộc doc trong answer (MaxP thuần —
    phòng thủ chunk-selection của sparse ở inference, khi doc đúng chiếm
    nhiều slot top-N). Negative = chunk sai doc còn lại, bỏ qua
    `neg_min_rank` hạng đầu (tránh false negative), dedup `dedup_per_doc`
    chunk/doc, random sample `negatives_per_query` từ window (FlagEmbedding/
    DRILL — diversity thay vì top cứng). Câu không có chunk positive nào
    trong top-N bị skip (không thể cứu bằng reranker).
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
    all_ids = list(by_id)
    records: list[dict[str, Any]] = []
    for question in questions:
        positive_ids = set(question.positive_document_ids)
        if not positive_ids:
            raise ValueError(f"Question {question.question_id} không có nhãn")
        invalid = positive_ids - set(by_id)
        if invalid:
            raise ValueError(f"Nhãn {sorted(invalid)} không tồn tại trong corpus")
        scores = lexical.score_chunks(question.text)
        order = np.argsort(-scores)
        top = order[: min(chunk_n, len(order))]
        positive_chunks = [
            int(chunk_index)
            for chunk_index in top
            if chunk_doc_ids[int(chunk_index)] in positive_ids
        ]
        if not positive_chunks:
            continue
        candidates = _negative_chunk_candidates(
            top, chunk_doc_ids, positive_ids, dedup_per_doc, neg_min_rank
        )
        negative_chunks = rng.sample(
            candidates, min(negatives_per_query, len(candidates))
        )
        selected = [(index, 1) for index in positive_chunks] + [
            (index, 0) for index in negative_chunks
        ]
        used_docs = {chunk_doc_ids[index] for index, _ in selected}
        if random_negatives:
            remaining = [
                item
                for item in all_ids
                if item not in positive_ids and item not in used_docs
            ]
            if remaining:
                picked = rng.sample(remaining, min(random_negatives, len(remaining)))
                groups = lexical.best_chunk_texts(
                    question.text,
                    [by_id[item] for item in picked],
                    k=1,
                    scores=scores,
                )
                for document_id, passages in zip(picked, groups):
                    for passage in passages:
                        records.append(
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
            records.append(
                {
                    "question_id": question.question_id,
                    "query": question.text,
                    "document_id": chunk_doc_ids[chunk_index],
                    "passage": chunk_texts[chunk_index],
                    "label": label,
                    "retrieval_score": float(scores[chunk_index]),
                }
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

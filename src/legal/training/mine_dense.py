from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from legal.chunking.chunking import load_chunks
from legal.indexing.dense import DenseRetriever
from legal.utils.logging import get_logger
from legal.utils.models import Document


def mine_dense_pairs_v5(
    config: dict[str, Any],
    documents: list[Document],
    base_pairs_path: str | Path,
    output_path: str | Path,
    exclude_question_ids: set[str] | None = None,
    cache_dir: str | Path | None = None,
    num_dense: int = 2,
    sparse_hard_per_question: int = 3,
    range_min: int = 10,
    range_max: int = 100,
    relative_margin: float = 0.05,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Mine pairs v5: pos 1 + sparse-hard 3 + dense-hard 2 mỗi câu.

    Dense-hard negatives theo recipe NV-Retriever (TopK-PercPos):
    - faiss search top-`range_max` chunks bằng dense embeddings (cache hit từ
      out-index — KHÔNG encode lại corpus);
    - bỏ `range_min` hạng đầu (chống false negative — docs liên quan thật
      không được BTC đánh gold sẽ rank rất cao trên dense);
    - bỏ chunks thuộc gold docs + docs đã dùng làm sparse-hard;
    - **margin 95%**: chỉ giữ candidates có cosine ≤ 0.95 × điểm dense của
      gold docs (MaxP trên các chunk gold trong top-`range_max`) — loại ứng
      viên "gần bằng positive" (false negative số 1);
    - fallback: câu thiếu candidates sau margin → bỏ margin, giữ rank ≥
      `range_min` (đếm trong stats để theo dõi).

    Trả về stats + ghi JSONL rows có thêm field ``source: "dense"``.
    """
    logger = get_logger("training.mine_dense")
    exclude = exclude_question_ids or set()

    base_rows: list[dict[str, Any]] = []
    with Path(base_pairs_path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if row["question_id"] not in exclude:
                    base_rows.append(row)

    by_question: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in base_rows:
        by_question[row["question_id"]].append(row)
    question_ids = list(by_question)
    logger.info("Base pairs: %d rows, %d câu (loại dev)", len(base_rows), len(question_ids))

    # Dense retriever: cache hit npz từ out-index + build faiss
    dense_config = dict(config["retrieval"].get("dense", {}))
    dense_config["enabled"] = True
    retriever = DenseRetriever(dense_config, cache_dir=cache_dir).fit(documents)
    chunks, _ = load_chunks(documents, config["retrieval"].get("chunking"), cache_dir)
    if retriever.index is None:
        raise RuntimeError("Faiss index chưa sẵn sàng — kiểm tra out-index mount")

    # Encode queries (GPU — vài phút cho ~6K câu)
    queries = [by_question[qid][0]["query"] for qid in question_ids]
    model = retriever._load_model()
    query_embeddings = np.asarray(
        model.encode(
            queries,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
            convert_to_numpy=True,
        ),
        dtype=np.float32,
    )
    logger.info("Search top-%d dense chunks cho %d câu", range_max, len(question_ids))
    search_scores, search_indices = retriever.index.search(query_embeddings, range_max)

    chunk_doc_ids = np.asarray([chunk.doc_id for chunk in chunks])

    output_rows: list[dict[str, Any]] = []
    stats = {
        "questions": len(question_ids),
        "questions_full_dense_negs": 0,
        "questions_fallback_no_margin": 0,
        "questions_without_dense_candidates": 0,
    }
    for row_index, qid in enumerate(question_ids):
        group = by_question[qid]
        relevant = {row["document_id"] for row in group if int(row["label"])}
        positives = [row for row in group if int(row["label"])]
        sparse_hard = sorted(
            (
                row
                for row in group
                if not int(row["label"]) and float(row.get("retrieval_score", 0.0)) > 0.0
            ),
            key=lambda row: float(row["retrieval_score"]),
            reverse=True,
        )[:sparse_hard_per_question]

        # pos + sparse-hard rows (giữ nguyên từ base pairs)
        output_rows.append(dict(positives[0], source="sparse"))
        output_rows.extend(dict(row, source="sparse") for row in sparse_hard)
        excluded_docs = relevant | {row["document_id"] for row in sparse_hard}

        # Dense candidates: duyệt theo hạng, áp rank-min + margin + exclusions
        row_scores = search_scores[row_index]
        row_indices = search_indices[row_index]
        gold_scores = [
            float(row_scores[position])
            for position, chunk_index in enumerate(row_indices)
            if chunk_index >= 0 and str(chunk_doc_ids[chunk_index]) in relevant
        ]
        threshold = (
            max(gold_scores) * (1.0 - relative_margin) if gold_scores else None
        )

        dense_rows: list[dict[str, Any]] = []
        fallback_used = False
        for position, chunk_index in enumerate(row_indices):
            if chunk_index < 0 or position < range_min:
                continue
            chunk_index = int(chunk_index)
            doc_id = str(chunk_doc_ids[chunk_index])
            if doc_id in excluded_docs:
                continue
            score = float(row_scores[position])
            if threshold is not None and score > threshold:
                continue  # áp margin; fallback chỉ khi thiếu cuối vòng
            chunk = chunks[chunk_index]
            dense_rows.append(
                {
                    "question_id": qid,
                    "query": group[0]["query"],
                    "document_id": doc_id,
                    "passage": f"{chunk.title}\n{chunk.content}".strip(),
                    "label": 0,
                    "retrieval_score": score,
                    "source": "dense",
                }
            )
            if len(dense_rows) == num_dense and threshold is not None:
                break
        if len(dense_rows) < num_dense:
            # Fallback: bỏ margin, quét lại từ rank ≥ range_min
            fallback_used = True
            for position, chunk_index in enumerate(row_indices):
                if chunk_index < 0 or position < range_min:
                    continue
                chunk_index = int(chunk_index)
                doc_id = str(chunk_doc_ids[chunk_index])
                if doc_id in excluded_docs:
                    continue
                if any(row["document_id"] == doc_id for row in dense_rows):
                    continue
                chunk = chunks[chunk_index]
                dense_rows.append(
                    {
                        "question_id": qid,
                        "query": group[0]["query"],
                        "document_id": doc_id,
                        "passage": f"{chunk.title}\n{chunk.content}".strip(),
                        "label": 0,
                        "retrieval_score": float(row_scores[position]),
                        "source": "dense",
                    }
                )
                if len(dense_rows) == num_dense:
                    break

        if not dense_rows:
            stats["questions_without_dense_candidates"] += 1
        elif fallback_used:
            stats["questions_fallback_no_margin"] += 1
        else:
            stats["questions_full_dense_negs"] += 1
        output_rows.extend(dense_rows[:num_dense])
        if (row_index + 1) % 1000 == 0:
            logger.info("Mined %d/%d câu", row_index + 1, len(question_ids))

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in output_rows) + "\n",
        encoding="utf-8",
    )
    stats["total_rows"] = len(output_rows)
    stats["pos_rows"] = sum(1 for row in output_rows if int(row["label"]) == 1)
    stats["sparse_hard_rows"] = sum(
        1 for row in output_rows if row.get("source") == "sparse" and int(row["label"]) == 0
    )
    stats["dense_hard_rows"] = sum(1 for row in output_rows if row.get("source") == "dense")
    logger.info("Mine dense pairs xong: %s — output: %s", stats, output_file)
    return stats

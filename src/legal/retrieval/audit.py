from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from legal.utils.logging import get_logger
from legal.utils.models import Question


def _json_default(value: Any) -> Any:
    """numpy scalars (int64/float32...) xuất phát từ argsort/metrics — về Python thuần."""
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _dump_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, default=_json_default) + "\n")


def run_audit(
    pipeline: Any,
    questions: list[Question],
    output_dir: str | Path,
    candidate_k: int = 40,
    top_k: int = 5,
    sample_non_gold: int = 30,
    sample_gold_chunks: int = 50,
) -> dict[str, Any]:
    """Audit per-question misses: phân loại nguyên nhân + xuất samples đọc tay.

    Mỗi câu miss được xếp vào 1 bucket theo vị trí của gold doc:
    - `outside_candidates`: gold nằm ngoài top-`candidate_k` sparse → reranker
      không bao giờ nhìn thấy; bệnh thuộc first-stage retrieval.
    - `rank_6_20` / `rank_21_40`: gold nằm trong candidates nhưng bị rerank
      đẩy xuống — bệnh thuộc reranker (chunk đại diện hoặc thiếu tín hiệu
      phân biệt gold vs non-gold tương đồng).

    Hai file sample phục vụ kiểm chứng thủ công:
    - `sample_top5_non_gold.jsonl`: doc chiếm chỗ top-5 của câu miss kèm
      passage đại diện + điểm → đo tỷ lệ "non-gold nhưng thực sự liên quan".
    - `sample_gold_chunks.jsonl`: passage đại diện (theo sparse) của gold khi
      bị miss → đo mức label noise của positive pairs single-chunk.

    An toàn chi phí GPU: mọi record được ghi xuống đĩa NGAY khi xử lý xong
    (streaming + flush) — crash ở bất kỳ đâu sau `predict` vẫn giữ được phần
    đã phân tích, không phải predict lại.
    """
    logger = get_logger("retrieval.audit")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    hybrid = pipeline.hybrid
    documents_by_id = {document.document_id: document for document in pipeline.documents}
    rankings = pipeline.predict(questions)

    recall_values: list[float] = []
    precision_values: list[float] = []
    bucket_counts: Counter[str] = Counter()
    gold_rerank_scores: list[float] = []
    non_gold_rerank_scores: list[float] = []
    samples_non_gold_count = 0
    samples_gold_count = 0

    misses_path = out_dir / "misses.jsonl"
    non_gold_path = out_dir / "sample_top5_non_gold.jsonl"
    gold_path = out_dir / "sample_gold_chunks.jsonl"

    def _write_line(handle: Any, record: dict[str, Any]) -> None:
        handle.write(json.dumps(record, ensure_ascii=False, default=_json_default) + "\n")
        handle.flush()

    with (
        misses_path.open("w", encoding="utf-8") as miss_handle,
        non_gold_path.open("w", encoding="utf-8") as non_gold_handle,
        gold_path.open("w", encoding="utf-8") as gold_handle,
    ):
        for question in questions:
            relevant = set(question.positive_document_ids)
            rows = rankings[question.question_id]
            ranked_ids = [row.document_id for row in rows]
            predicted = set(ranked_ids[:top_k])
            matches = len(relevant & predicted)
            recall_values.append(matches / len(relevant))
            precision_values.append(matches / len(predicted) if predicted else 0.0)
            if relevant and matches == len(relevant):
                continue

            final_position = {doc_id: position + 1 for position, doc_id in enumerate(ranked_ids)}
            combined, _, _, _, _ = hybrid._retrieval_scores(question.text)
            sparse_position = {
                hybrid.document_ids[int(index)]: int(index) + 1
                for index in np.argsort(-combined, kind="stable")
            }
            gold_positions = [
                {
                    "document_id": gold_id,
                    "final_rank": final_position.get(gold_id),
                    "sparse_rank": sparse_position.get(gold_id),
                }
                for gold_id in sorted(relevant)
            ]
            present = [item for item in gold_positions if item["final_rank"] is not None]
            best_sparse_rank = min(
                (item["sparse_rank"] for item in present if item["sparse_rank"] is not None),
                default=None,
            )
            if best_sparse_rank is None:
                bucket = "gold_missing_from_corpus"
            elif best_sparse_rank > candidate_k:
                bucket = "outside_candidates"
            else:
                best_final_rank = min(item["final_rank"] for item in present)
                bucket = "rank_6_20" if best_final_rank <= 20 else "rank_21_40"
            bucket_counts[bucket] += 1

            top_blockers = [
                {
                    "document_id": row.document_id,
                    "reranker_score": round(row.reranker_score, 6),
                    "lexical_score": round(row.lexical_score, 6),
                }
                for row in rows[:top_k]
            ]
            for blocker in top_blockers:
                if blocker["document_id"] not in relevant:
                    non_gold_rerank_scores.append(blocker["reranker_score"])
            for item in present:
                gold_row = rows[item["final_rank"] - 1]
                gold_rerank_scores.append(gold_row.reranker_score)

            _write_line(
                miss_handle,
                {
                    "question_id": question.question_id,
                    "query": question.text,
                    "relevant": sorted(relevant),
                    "gold_positions": gold_positions,
                    "bucket": bucket,
                    "top5_blockers": top_blockers,
                },
            )

            need_passage_text = (
                samples_non_gold_count < sample_non_gold or samples_gold_count < sample_gold_chunks
            )
            if not need_passage_text:
                continue
            chunk_scores = hybrid.lexical.score_chunks(question.text)
            if samples_non_gold_count < sample_non_gold and top_blockers:
                blocker_row = next(
                    (row for row in rows[:top_k] if row.document_id not in relevant),
                    None,
                )
                if blocker_row is not None:
                    document = documents_by_id[blocker_row.document_id]
                    passages = hybrid.lexical.best_chunk_texts(
                        question.text, [document], k=1, scores=chunk_scores
                    )
                    _write_line(
                        non_gold_handle,
                        {
                            "question_id": question.question_id,
                            "query": question.text,
                            "document_id": blocker_row.document_id,
                            "title": document.title,
                            "passage": passages[0][0] if passages and passages[0] else "",
                            "reranker_score": round(blocker_row.reranker_score, 6),
                            "lexical_score": round(blocker_row.lexical_score, 6),
                        },
                    )
                    samples_non_gold_count += 1
            if samples_gold_count < sample_gold_chunks:
                missed_in_candidates = [
                    item
                    for item in present
                    if item["sparse_rank"] is not None and item["sparse_rank"] <= candidate_k
                ]
                if missed_in_candidates:
                    item = missed_in_candidates[0]
                    gold_id = item["document_id"]
                    document = documents_by_id[gold_id]
                    passages = hybrid.lexical.best_chunk_texts(
                        question.text, [document], k=1, scores=chunk_scores
                    )
                    _write_line(
                        gold_handle,
                        {
                            "question_id": question.question_id,
                            "query": question.text,
                            "document_id": gold_id,
                            "title": document.title,
                            "passage": passages[0][0] if passages and passages[0] else "",
                            "final_rank": item["final_rank"],
                            "sparse_rank": item["sparse_rank"],
                            "reranker_score": round(
                                rankings[question.question_id][item["final_rank"] - 1].reranker_score,
                                6,
                            ),
                        },
                    )
                    samples_gold_count += 1

    report_path = out_dir / "report.json"
    report = {
        "questions": float(len(questions)),
        "recall": float(np.mean(recall_values)) if recall_values else 0.0,
        "precision": float(np.mean(precision_values)) if precision_values else 0.0,
        "misses": sum(bucket_counts.values()),
        "miss_buckets": dict(sorted(bucket_counts.items())),
        "mean_gold_rerank_score_when_missed": round(float(np.mean(gold_rerank_scores)), 6)
        if gold_rerank_scores
        else None,
        "mean_nongold_top5_rerank_score_when_missed": round(
            float(np.mean(non_gold_rerank_scores)), 6
        )
        if non_gold_rerank_scores
        else None,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(
        "Audit xong: %d/%d câu miss → %s; output: %s",
        sum(bucket_counts.values()),
        len(questions),
        dict(sorted(bucket_counts.items())),
        out_dir,
    )
    return report

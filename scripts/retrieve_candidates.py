"""Retrieve hybrid (sparse+dense RRF) top-40 docs × top-5 chunks/câu — GPU step.

Chạy trên KERNEL GPU T4 (step `retrieve-candidates`):
    python scripts/retrieve_candidates.py --config configs/production.yaml

Cửa sổ candidate = cửa sổ serve của pipeline (ranking.py): RRF fuse
sparse (word+char+reference+metadata, chunk→doc max-pool) và dense ở
tầng DOC → top `reranker.candidate_k` doc → mỗi doc top `reranker.chunk_k`
chunk theo sparse (chunk_selection mặc định sparse) → zero-shot reranker
chấm từng chunk rồi MaxP về doc. Đúng phân phối serve để mine biết
điểm yếu reranker.

Đọc từ config:
    data.train_questions   — câu hỏi cần retrieve
    reranker.candidate_k   — số DOC top-K (mặc định 40, = window serve)
    reranker.chunk_k       — số chunk/doc (mặc định 5, = chunk_k serve)

Output:
    artifacts/candidates_top40.jsonl — per question:
      - docs: doc-window scores doc-level (combined/lexical/dense/reference/
        metadata) — đủ để tầng sau (eval/LTR) xếp lại mà không fit lại pipeline
      - candidates: 40 doc × chunk_k chunk với chunk_index, chunk_text,
        sparse_score, document_id, doc_rank, chunk_rank_in_doc
    + Recall@K doc-window logged (đúng candidate set, không phải pool toàn corpus)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from legal.retrieval.pipeline import RetrievalPipeline
from legal.utils.config import load_config, project_path
from legal.utils.data import load_documents, load_questions
from legal.utils.logging import get_logger, setup_logging


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/production.yaml")
    parser.add_argument("--out", default="artifacts/candidates_top40.jsonl")
    parser.add_argument("--override", nargs="*", default=[])
    args = parser.parse_args()

    setup_logging()
    logger = get_logger("retrieve-candidates")

    config = load_config(ROOT / args.config, args.override)

    # Chỉ disable reranker/LTR (giữ dense để đo hybrid); ép reranker=none
    # để không kéo LTR (production.yaml có ltr_model cho predict).
    config.setdefault("reranker", {})["type"] = "none"
    config["reranker"].pop("ltr_model", None)

    # Window = đúng window serve
    doc_k = int(config.get("reranker", {}).get("candidate_k", 40))
    chunk_k = int(config.get("reranker", {}).get("chunk_k", 5))
    if doc_k < 1:
        doc_k = 40
    if chunk_k < 1:
        chunk_k = 5

    questions_path = config.get("data", {}).get("train_questions", "data/legalir/train.json")

    logger.info("Load documents...")
    documents = load_documents(project_path(config, config["data"]["documents"]))
    logger.info("Đã đọc %d documents", len(documents))
    questions = load_questions(project_path(config, questions_path), require_labels=True)
    logger.info("Đã đọc %d questions từ %s", len(questions), questions_path)
    relevant_sets = {q.question_id: set(q.positive_document_ids) for q in questions}

    logger.info("Fit retrieval (lexical + dense) — cùng code path serve...")
    pipeline = RetrievalPipeline(config, documents)
    lexical = pipeline.hybrid.lexical

    recall_k_hits = 0
    recall_5_hits = 0
    records: list[dict] = []
    started = time.perf_counter()

    for qi, question in enumerate(questions, start=1):
        # Ranked doc thứ tự RRF — cùng combined với serve
        ranked = pipeline.rank(question.text)
        window_docs = ranked[:doc_k]
        window_ids = {row.document_id for row in window_docs}

        # Recall@K doc-window (đúng candidate set)
        gold = relevant_sets.get(question.question_id) or set()
        if gold:
            if gold & window_ids:
                recall_k_hits += 1
            if gold & {row.document_id for row in window_docs[:5]}:
                recall_5_hits += 1

        # Top chunk_k chunk/doc theo sparse (chunk_selection mặc định)
        # Truyền scores mượn để tránh matmul lặp (pipeline.rank đã tính 1 lần
        # nhưng không expose chunk scores → chấp nhận 1 matmul phụ).
        chunk_scores = lexical.score_chunks(question.text)
        # Giữ order doc trong window_docs
        by_id = {d.document_id: d for d in documents}
        ordered_docs = [by_id[row.document_id] for row in window_docs]
        groups = lexical.best_chunk_indices(question.text, ordered_docs, k=chunk_k, scores=chunk_scores)

        # Doc-level scores cho tầng sau (eval/dump/LTR): cùng RankedDocument mà
        # pipeline.predict xuất ra, nên downstream không cần fit lại pipeline.
        docs = [
            {
                "document_id": row.document_id,
                "doc_rank": position,
                "combined": float(row.score),
                "lexical_score": float(row.lexical_score),
                "dense_score": float(row.dense_score),
                "reference_score": float(row.reference_score),
                "metadata_score": float(row.metadata_score),
            }
            for position, row in enumerate(window_docs, start=1)
        ]

        candidates: list[dict] = []
        doc_rank = 0
        for row, indices in zip(window_docs, groups):
            doc_rank += 1
            if not indices:
                continue
            for chunk_rank_in_doc, ci in enumerate(indices, start=1):
                candidates.append({
                    "chunk_index": int(ci),
                    "chunk_text": f"{lexical.chunks[int(ci)].title}\n{lexical.chunks[int(ci)].content}".strip(),
                    "sparse_score": float(chunk_scores[int(ci)]),
                    "document_id": row.document_id,
                    "doc_rank": doc_rank,
                    "chunk_rank_in_doc": chunk_rank_in_doc,
                    "rank": len(candidates) + 1,  # compat: rank tổng
                })

        records.append({
            "question_id": question.question_id,
            "query": question.text,
            "docs": docs,
            "candidates": candidates,
        })

        if qi % 500 == 0 or qi == len(questions):
            elapsed = time.perf_counter() - started
            per = elapsed / qi if qi else 0.0
            logger.info(
                "retrieve: %d/%d (%.2fs/câu, còn ~%.1f phút)",
                qi, len(questions), per, per * (len(questions) - qi) / 60,
            )

    recall_k_pct = 100.0 * recall_k_hits / len(questions) if questions else 0.0
    recall_5_pct = 100.0 * recall_5_hits / len(questions) if questions else 0.0
    logger.info(
        "Recall@%d (hybrid doc-window): %d/%d = %.1f%%",
        doc_k, recall_k_hits, len(questions), recall_k_pct,
    )
    logger.info(
        "Recall@5  (hybrid doc-window top-5): %d/%d = %.1f%%",
        recall_5_hits, len(questions), recall_5_pct,
    )
    logger.info(
        "Candidates/câu: ~%d (doc_k=%d × chunk_k=%d)",
        doc_k * chunk_k, doc_k, chunk_k,
    )

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    logger.info("Đã ghi %d questions → %s", len(records), out_path)


if __name__ == "__main__":
    main()

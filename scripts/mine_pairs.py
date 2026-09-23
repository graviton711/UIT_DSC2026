"""Mine training pairs from hybrid doc-window — retrieval-based doc-level, semi-hard.

Chạy trên KERNEL CPU (step `mine-pairs-v3`):
    python scripts/mine_pairs.py --config configs/production.yaml

Paradigm (1) — tối đa Recall@5 doc: window 40 doc×5 chunk =200/câu từ
hybrid RRF (đúng serve) → mine hard DOC mà retriever đưa lên. Không dùng
zero-shot reranker score (đã cắt score-zeroshot khỏi chain chính để tiết kiệm
4h/1.4M cặp). score-zeroshot giữ làm diagnostic tùy chọn.

Pos = gold doc có sparse chunk max cao nhất trong 5 chunk/doc.
Neg = hard doc: non-gold trong window, doc_rank>neg_min_rank,
      sparse_score <= perc_pos*pos_max (false-negative guard), dedup/doc,
      semi-hard random (DRiLL/4Huiter: semi-hard 0.78 > hard 0.47).

Đọc từ config:
    data.train_questions, training.exclude_dev/cap_pos/cap_hard,
    reranker.chunk_neg_dedup/chunk_neg_min_rank/perc_pos

Output (mặc định `--out`):
    artifacts/training_pairs_v3.jsonl — 1 pos +5 hard /câu, doc-level
    + Mining recall % logged.
    Multi-pos (18/09): `--override training.cap_pos=null` giữ TẤT CẢ golds
    trong window làm pos (BTC đòi full set) → file v4.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from legal.utils.config import load_config, project_path
from legal.utils.data import load_questions
from legal.utils.logging import get_logger, setup_logging


def _flatten_overrides(values) -> list[str]:
    flat: list[str] = []
    for item in values or []:
        if isinstance(item, (list, tuple)):
            flat.extend(str(value) for value in item)
        else:
            flat.append(str(item))
    return flat


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/production.yaml")
    parser.add_argument("--out", default="artifacts/training_pairs_v3.jsonl")
    parser.add_argument("--override", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()

    setup_logging()
    logger = get_logger("mine-pairs")

    config = load_config(ROOT / args.config, _flatten_overrides(args.override))

    questions_path = config.get("data", {}).get("train_questions", "data/legalir/train.json")
    exclude_dev = config.get("training", {}).get("exclude_dev", True)
    cap_pos = config.get("training", {}).get("cap_pos")
    cap_hard = config.get("training", {}).get("cap_hard")
    mining_cfg = config.get("reranker", {})
    dedup_per_doc = int(mining_cfg.get("chunk_neg_dedup", 2))
    neg_min_rank = int(mining_cfg.get("chunk_neg_min_rank", 5))
    perc_pos = float(mining_cfg.get("perc_pos", 0.95))

    questions = load_questions(project_path(config, questions_path), require_labels=True)
    qid_to_positives = {q.question_id: set(q.positive_document_ids) for q in questions}
    logger.info("Loaded %d questions", len(questions))

    exclude_ids: set[str] | None = None
    if exclude_dev:
        dev_path = config.get("data", {}).get("dev_questions")
        if dev_path:
            dev_questions = load_questions(project_path(config, dev_path))
            exclude_ids = {q.question_id for q in dev_questions}
            logger.info("Excluding %d dev questions", len(exclude_ids))

    cand_map: dict[str, dict] = {}
    with (ROOT / "artifacts/candidates_top40.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                cand_map[rec["question_id"]] = rec

    # score file là diagnostic tùy chọn — mine retrieval-based không cần
    score_map: dict[str, list[float]] | None = None
    score_path = ROOT / "artifacts/reranker_scores.jsonl"
    if score_path.exists():
        score_map = {}
        with score_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    score_map[rec["question_id"]] = rec["scores"]
        logger.info("Scores diagnostic loaded: %d questions", len(score_map))
    else:
        logger.info("Không có reranker_scores.jsonl — mine retrieval-based (không dùng reranker score)")

    rng = random.Random(config.get("seed", 42))
    records: list[dict[str, Any]] = []
    mining_recall_hits = 0
    skipped_no_positive = 0
    # benchmark mine
    percpos_filtered = 0
    percpos_total = 0
    hard_ranks: list[int] = []
    started = time.perf_counter()

    for qi, question in enumerate(questions, start=1):
        qid = question.question_id
        positive_ids = qid_to_positives.get(qid, set())
        if not positive_ids:
            continue

        cand_rec = cand_map.get(qid)
        if not cand_rec:
            skipped_no_positive += 1
            continue

        candidates: list[dict] = cand_rec["candidates"]
        # Group 200 chunk theo doc — mỗi doc 5 chunk/doc
        doc_to_chunks: dict[str, list[dict]] = defaultdict(list)
        doc_rank_of: dict[str, int] = {}
        for c in candidates:
            doc_to_chunks[c["document_id"]].append(c)
            # doc_rank là rank doc trong window (1..40), không phải rank chunk
            if c["document_id"] not in doc_rank_of:
                doc_rank_of[c["document_id"]] = int(c.get("doc_rank", c.get("rank", 999)))

        # Gold doc trong window?
        gold_docs_in_window = [d for d in doc_to_chunks if d in positive_ids]
        if not gold_docs_in_window:
            skipped_no_positive += 1
            continue

        # Pos: gold doc có sparse max cao nhất → best chunk của doc đó
        # 5 chunk/doc → max sparse trong doc
        def _best_sparse(doc_id: str, chunks=doc_to_chunks) -> float:
            return max(float(x.get("sparse_score", 0.0)) for x in chunks[doc_id])

        best_gold_doc = max(gold_docs_in_window, key=_best_sparse)
        best_gold_chunk = max(doc_to_chunks[best_gold_doc], key=lambda x: float(x.get("sparse_score", 0.0)))
        s_pos_max = float(best_gold_chunk.get("sparse_score", 0.0))

        # Neg docs: non-gold, doc_rank>neg_min_rank, sparse <= perc_pos*pos (guard)
        neg_docs: list[str] = []
        for doc_id in doc_to_chunks:
            if doc_id in positive_ids:
                continue
            if doc_rank_of.get(doc_id, 999) <= neg_min_rank:
                continue
            percpos_total += 1
            doc_best = _best_sparse(doc_id)
            if s_pos_max > 1e-6 and doc_best > perc_pos * s_pos_max:
                percpos_filtered += 1
                continue
            # dedup/doc đã 1 best chunk/doc
            neg_docs.append(doc_id)

        # Semi-hard random (DRiLL/4Huiter): random sample, không lấy top reranker hard
        hard_docs = rng.sample(neg_docs, min(12, len(neg_docs)))
        hard_ranks.extend([doc_rank_of[d] for d in hard_docs])

        # Multi-pos (fix 18/09): giữ TẤT CẢ golds trong window — BTC đòi full
        # set mới full điểm, best-gold-duy-nhất bỏ lỡ 553 câu train / 30 dev.
        # Thứ tự doc_rank (deterministic, khớp candidates); best chunk mỗi doc.
        # s_pos_max vẫn neo best gold (guard perc_pos giữ nguyên độ chặt).
        pos_final_docs = sorted(gold_docs_in_window, key=lambda d: doc_rank_of.get(d, 999))
        if cap_pos is not None:
            pos_final_docs = pos_final_docs[:cap_pos]
        if cap_hard is not None:
            hard_docs = hard_docs[:cap_hard]

        question_rows: list[dict] = []
        for doc_id in pos_final_docs:
            # best chunk của pos doc
            chunk = max(doc_to_chunks[doc_id], key=lambda x: float(x.get("sparse_score", 0.0)))
            question_rows.append({
                "question_id": qid,
                "query": question.text,
                "document_id": doc_id,
                "passage": chunk["chunk_text"],
                "label": 1,
                "retrieval_score": float(chunk.get("sparse_score", 0.0)),
            })
        for doc_id in hard_docs:
            chunk = max(doc_to_chunks[doc_id], key=lambda x: float(x.get("sparse_score", 0.0)))
            question_rows.append({
                "question_id": qid,
                "query": question.text,
                "document_id": doc_id,
                "passage": chunk["chunk_text"],
                "label": 0,
                "retrieval_score": float(chunk.get("sparse_score", 0.0)),
            })

        # dedup/doc guard (mỗi doc 1 chunk nên đã dedup)
        _ = dedup_per_doc  # giữ param để không unused, log khi cần

        mining_recall_hits += 1
        if exclude_ids and qid in exclude_ids:
            continue
        records.extend(question_rows)

        if qi % 1000 == 0 or qi == len(questions):
            elapsed = time.perf_counter() - started
            per = elapsed / qi
            logger.info("mine: %d/%d (%.2fs/câu)", qi, len(questions), per)

    n_total = len(questions)
    mining_recall_pct = 100.0 * mining_recall_hits / n_total if n_total else 0.0
    logger.info("Mining recall: %d/%d = %.1f%%", mining_recall_hits, n_total, mining_recall_pct)
    logger.info("Skipped (no positive): %d, Total pairs: %d", skipped_no_positive, len(records))
    if percpos_total:
        logger.info("PercPos filtered: %d/%d = %.1f%%", percpos_filtered, percpos_total, 100.0 * percpos_filtered / percpos_total)
    if hard_ranks:
        hard_ranks_sorted = sorted(hard_ranks)
        median_rank = hard_ranks_sorted[len(hard_ranks_sorted) // 2]
        logger.info("Hard doc_rank median: %d (p25=%d p75=%d)", median_rank, hard_ranks_sorted[len(hard_ranks_sorted)//4], hard_ranks_sorted[3*len(hard_ranks_sorted)//4])
    if mining_recall_hits:
        logger.info("Pairs/câu (trên câu có pos): %.2f", len(records) / mining_recall_hits)

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    logger.info("Đã ghi %d pairs → %s", len(records), out_path)


if __name__ == "__main__":
    main()

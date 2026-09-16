"""Mine training pairs from candidates + reranker scores — CPU step.

Chạy trên KERNEL CPU (step `mine-pairs-v3`):
    python scripts/mine_pairs.py --config configs/production.yaml

Đọc từ config:
    data.train_questions     — câu hỏi cần mine
    training.exclude_dev     — loại dev questions khỏi pairs
    training.cap_pos         — max positive/câu
    training.cap_hard        — max hard negative/câu
    reranker.chunk_neg_dedup / chunk_neg_min_rank / perc_pos — hyperparams mine

Output:
    artifacts/training_pairs_v3.jsonl  — positive/negative pairs (reranker-centric)
    + Mining recall % logged
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from legal.utils.config import load_config, project_path
from legal.utils.data import load_questions
from legal.utils.logging import get_logger, setup_logging


def _negative_chunk_indices(
    candidates: list[dict],
    reranker_scores: list[float],
    positive_ids: set[str],
    dedup_per_doc: int,
    neg_min_rank: int,
) -> list[int]:
    """Negatives reranker-centric: rank theo reranker desc, skip top-K rerank rank, dedup/doc.

    Trước đây filter theo `c[\"rank\"]` (sparse). Nay rank = reranker rank —
    đúng paradigm mới (mine điểm yếu reranker, không phải retrieval).
    """
    order = sorted(range(len(candidates)), key=lambda i: reranker_scores[i], reverse=True)
    rank_of = [-1] * len(candidates)
    for r, idx in enumerate(order, start=1):
        rank_of[idx] = r
    result: list[int] = []
    seen_per_doc: dict[str, int] = {}
    for i, c in enumerate(candidates):
        if c["document_id"] in positive_ids:
            continue
        if rank_of[i] <= neg_min_rank:
            continue
        seen = seen_per_doc.get(c["document_id"], 0)
        if seen >= dedup_per_doc:
            continue
        seen_per_doc[c["document_id"]] = seen + 1
        result.append(i)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/production.yaml")
    parser.add_argument("--out", default="artifacts/training_pairs_v3.jsonl")
    parser.add_argument("--override", nargs="*", default=[])
    args = parser.parse_args()

    setup_logging()
    logger = get_logger("mine-pairs")

    config = load_config(ROOT / args.config, args.override)

    # Đọc từ config — hyperparams mine đọc từ reranker.* (mirror legacy_sparse),
    # cap_pos/cap_hard từ training.* (cap trên thứ tự sample).
    questions_path = config.get("data", {}).get("train_questions", "data/legalir/train.json")
    exclude_dev = config.get("training", {}).get("exclude_dev", True)
    cap_pos = config.get("training", {}).get("cap_pos")
    cap_hard = config.get("training", {}).get("cap_hard")
    mining_cfg = config.get("reranker", {})
    dedup_per_doc = int(mining_cfg.get("chunk_neg_dedup", 2))
    neg_min_rank = int(mining_cfg.get("chunk_neg_min_rank", 5))
    perc_pos = float(mining_cfg.get("perc_pos", 0.95))

    # Load question labels
    questions = load_questions(project_path(config, questions_path), require_labels=True)
    qid_to_positives = {q.question_id: set(q.positive_document_ids) for q in questions}
    logger.info("Loaded %d questions", len(questions))

    # Load dev exclude
    exclude_ids: set[str] | None = None
    if exclude_dev:
        dev_path = config.get("data", {}).get("dev_questions")
        if dev_path:
            dev_questions = load_questions(project_path(config, dev_path))
            exclude_ids = {q.question_id for q in dev_questions}
            logger.info("Excluding %d dev questions", len(exclude_ids))

    # Load candidates
    cand_map: dict[str, dict] = {}
    with (ROOT / "artifacts/candidates_top40.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                cand_map[rec["question_id"]] = rec

    # Load scores
    score_map: dict[str, list[float]] = {}
    with (ROOT / "artifacts/reranker_scores.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                score_map[rec["question_id"]] = rec["scores"]

    rng = random.Random(config.get("seed", 42))
    records: list[dict[str, Any]] = []
    mining_recall_hits = 0
    skipped_no_positive = 0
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

        candidates = cand_rec["candidates"]
        reranker_scores = score_map.get(qid, [c.get("reranker_score", 0.0) for c in candidates])

        # Positive chunks
        pos_indices = [i for i, c in enumerate(candidates) if c["document_id"] in positive_ids]
        if not pos_indices:
            skipped_no_positive += 1
            continue

        # Positive selection: chunk gold có reranker score cao nhất
        if reranker_scores:
            pos_with_scores = [(i, reranker_scores[i]) for i in pos_indices]
            pos_with_scores.sort(key=lambda x: x[1], reverse=True)
            best_pos_idx = pos_with_scores[0][0]
            s_pos_max = pos_with_scores[0][1]
        else:
            best_pos_idx = pos_indices[0]
            s_pos_max = 0.0

        # Negative candidates — reranker-centric hard negatives
        neg_indices = _negative_chunk_indices(candidates, reranker_scores, positive_ids, dedup_per_doc, neg_min_rank)

        # PercPos filter
        if reranker_scores and s_pos_max > 1e-6:
            threshold = perc_pos * s_pos_max
            neg_indices = [i for i in neg_indices if reranker_scores[i] <= threshold]

        # Sample negatives
        hard_neg = rng.sample(neg_indices, min(12, len(neg_indices)))

        # Cap
        pos_final = [best_pos_idx]
        if cap_pos is not None:
            pos_final = pos_final[:cap_pos]
        if cap_hard is not None:
            hard_neg = hard_neg[:cap_hard]

        # Build records
        question_rows: list[dict] = []
        for pi in pos_final:
            c = candidates[pi]
            rscore = reranker_scores[pi] if reranker_scores else 0.0
            question_rows.append({
                "question_id": qid,
                "query": question.text,
                "document_id": c["document_id"],
                "passage": c["chunk_text"],
                "label": 1,
                "retrieval_score": float(rscore),
            })
        for ni in hard_neg:
            c = candidates[ni]
            rscore = reranker_scores[ni] if reranker_scores else 0.0
            question_rows.append({
                "question_id": qid,
                "query": question.text,
                "document_id": c["document_id"],
                "passage": c["chunk_text"],
                "label": 0,
                "retrieval_score": float(rscore),
            })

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
    logger.info(
        "Mining recall: %d/%d = %.1f%%",
        mining_recall_hits, n_total, mining_recall_pct,
    )
    logger.info("Skipped (no positive): %d, Total pairs: %d", skipped_no_positive, len(records))

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    logger.info("Đã ghi %d pairs → %s", len(records), out_path)


if __name__ == "__main__":
    main()

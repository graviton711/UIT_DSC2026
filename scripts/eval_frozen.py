"""Evaluate one grouped checkpoint on a frozen dev500 candidate file.

Shared evaluator for BCE/LCE/D1-C arms: same candidates, same fusion,
full 40-candidate ranking saved (not just top-5).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from legal.retrieval.evaluation import evaluate_rankings
from legal.retrieval.rerank import build_reranker
from legal.utils.config import load_config, project_path
from legal.utils.data import load_questions
from legal.utils.logging import get_logger, setup_logging
from scripts.eval_candidates import (
    _dense_by_doc_all_from_records,
    _load_records,
    _rankings_at,
    _rrf_rankings_at,
    _score_questions,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/production.yaml")
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--questions", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--override", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()

    setup_logging()
    logger = get_logger("eval-frozen")
    flat_overrides: list[str] = []
    for item in args.override or []:
        if isinstance(item, (list, tuple)):
            flat_overrides.extend(str(v) for v in item)
        else:
            flat_overrides.append(str(item))
    config = load_config(ROOT / args.config, flat_overrides)
    questions_path = args.questions or config.get("data", {}).get("dev_questions")
    questions = load_questions(ROOT / project_path(config, questions_path), require_labels=True)
    records = _load_records(ROOT / args.candidates)
    reranker = build_reranker(config.get("reranker"), project_path(config, "."))
    if reranker is None:
        raise SystemExit("reranker.type=none — eval cần reranker")
    gpu_mem = ""
    try:
        import torch

        if torch.cuda.is_available():
            gpu_mem = (
                f", cuda_allocated={torch.cuda.memory_allocated() / 1024**3:.2f}GiB, "
                f"cuda_reserved={torch.cuda.memory_reserved() / 1024**3:.2f}GiB"
            )
    except ImportError:
        pass
    logger.info(
        "Eval start: model=%s, batch_size=%d, max_length=%d, device=%s%s, "
        "questions=%d, candidate_records=%d",
        config.get("reranker", {}).get("model_path"),
        reranker.batch_size,
        reranker.max_length,
        reranker.device,
        gpu_mem,
        len(questions),
        len(records),
    )
    doc_rerank_all, doc_combined_all, evaluated = _score_questions(
        questions, records, reranker, logger, tag=""
    )
    if not evaluated:
        raise SystemExit("Không có câu nào khớp giữa questions và candidates")
    top_k = int(config.get("output", {}).get("top_k", 5))
    blend = float(config.get("reranker", {}).get("retrieval_blend", 0.25))
    fusion = str(config.get("reranker", {}).get("fusion", "weighted"))
    rrf_k = float(config.get("reranker", {}).get("rrf_k", 60.0))
    dense_by_doc = _dense_by_doc_all_from_records(records)
    if fusion == "rrf":
        rankings = _rrf_rankings_at(evaluated, doc_rerank_all, doc_combined_all, rrf_k)
    else:
        eps = float(((config.get("reranker", {}) or {}).get("near_tie", {}) or {}).get("eps", 0.05))
        rankings = _rankings_at(evaluated, doc_rerank_all, doc_combined_all, dense_by_doc, blend, eps)
    # Full 40-candidate ranking per query (ordered doc ids), plus metrics.
    full_rankings = {q.question_id: rankings[q.question_id] for q in evaluated}
    metrics = evaluate_rankings(evaluated, rankings, top_k=top_k)
    per_query = {}
    for q in evaluated:
        ranked = full_rankings[q.question_id]
        gold = set(q.positive_document_ids)
        gold_ranks = [i + 1 for i, d in enumerate(ranked) if d in gold]
        per_query[q.question_id] = {
            "gold_rank": min(gold_ranks) if gold_ranks else None,
            "gold_ranks": gold_ranks,
            "top5": ranked[:5],
            "full_ranking": ranked,
        }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "questions_file": str(questions_path),
                "candidates_file": str(args.candidates),
                "n_candidates_questions": len(records),
                "n_evaluated": len(evaluated),
                "top_k": top_k,
                "fusion": fusion,
                "blend": blend,
                "rrf_k": rrf_k,
                "metrics": metrics,
                "per_query": per_query,
                "rankings": full_rankings,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("Eval-frozen done n=%d recall=%.4f precision=%.4f -> %s",
                len(evaluated), metrics["recall"], metrics["precision"], out_path)


if __name__ == "__main__":
    main()

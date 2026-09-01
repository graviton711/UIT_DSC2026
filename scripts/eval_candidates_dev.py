"""Đo candidate Recall@K dev 500 — sparse-only vs hybrid (RRF sparse+dense) trong 1 process.

Chạy trên KERNEL (step `eval-candidates-dev`, T4, mounts data + out-index + out-lexical):
    python scripts/eval_candidates_dev.py [--max-questions 8] [--out ...]

Input:
    data/legalir/dev_500.json          — labels (bắt buộc)
    mount out-lexical → dense_cache    — lexical cache hit (không re-fit TF-IDF)
    mount out-index   → index cache    — dense embeddings (không re-encode corpus)

Output:
    bảng Recall@K 2 luồng in ra log (macro per-question |rel ∩ top-K| / |rel|)
    + đếm số câu có ≥1 gold ngoài từng mốc + dump `artifacts/candidates_dev.json`.

Hybrid đi ĐÚNG code path production: RetrievalPipeline (ir_competitive, reranker
ép `none`, ltr_model bỏ nếu có) → `pipeline.predict()` = RRF(sparse, dense) —
cùng công thức `ranking.py`. Sparse-only chấm song song từ CÙNG LexicalRetriever
(`score_all` + `metadata_scores_all`) với weights config — không đụng code
production, không nhân đôi RAM lexical/dense.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from legal.retrieval.pipeline import RetrievalPipeline  # noqa: E402
from legal.utils.config import load_config, project_path  # noqa: E402
from legal.utils.data import load_documents, load_questions  # noqa: E402
from legal.utils.logging import get_logger, setup_logging  # noqa: E402

DEFAULT_CUTOFFS = (5, 10, 20, 30, 40, 50, 60, 80, 100, 150, 250)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/ir_competitive.yaml")
    parser.add_argument("--questions", default="data/legalir/dev_500.json")
    parser.add_argument("--cutoffs", default=",".join(str(c) for c in DEFAULT_CUTOFFS))
    parser.add_argument("--max-questions", type=int, default=None)
    parser.add_argument("--out", default="artifacts/candidates_dev.json")
    parser.add_argument("--override", nargs="*", default=[], help="Ghi đè config key=value")
    args = parser.parse_args()

    setup_logging()
    logger = get_logger("eval-candidates")

    config = load_config(ROOT / args.config, args.override)
    # Chỉ đo tầng candidate: tắt reranker + LTR (không mount adapter).
    reranker_config = config.setdefault("reranker", {})
    reranker_config["type"] = "none"
    reranker_config.pop("ltr_model", None)

    logger.info("Load documents...")
    documents = load_documents(project_path(config, config["data"]["documents"]))
    questions = load_questions(project_path(config, args.questions), require_labels=True)
    if args.max_questions:
        questions = questions[: args.max_questions]
        logger.info("Chỉ đo %d câu đầu (smoke)", len(questions))
    relevant_sets = {q.question_id: set(q.positive_document_ids) for q in questions}
    cutoffs = tuple(int(value) for value in args.cutoffs.split(","))
    max_cut = max(cutoffs)
    doc_ids = [d.document_id for d in documents]

    retrieval_config = config["retrieval"]
    weights = {
        "word": float(retrieval_config.get("word_weight", 0.55)),
        "char": float(retrieval_config.get("char_weight", 0.35)),
        "ref": float(retrieval_config.get("reference_weight", 0.10)),
        "meta": float(retrieval_config.get("metadata_weight", 0.10)),
    }

    logger.info("Build pipeline (dense %s)...", retrieval_config.get("dense", {}).get("enabled"))
    pipeline = RetrievalPipeline(config, documents)
    lexical = pipeline.hybrid.lexical

    logger.info("Luồng hybrid: predict %d câu (code path production)...", len(questions))
    hybrid_rankings = pipeline.predict(questions)

    logger.info("Luồng sparse-only: chấm %d câu từ lexical đã nạp...", len(questions))
    sparse_rankings: dict[str, list[str]] = {}
    started = time.perf_counter()
    for index, question in enumerate(questions, start=1):
        word, char, references = lexical.score_all(question.text)
        metadata = lexical.metadata_scores_all(question.text)
        scores = (
            weights["word"] * word
            + weights["char"] * char
            + weights["ref"] * references
            + weights["meta"] * metadata
        )
        order = np.argsort(-scores, kind="stable")[:max_cut]
        sparse_rankings[question.question_id] = [doc_ids[i] for i in order]
        if index % 50 == 0 or index == len(questions):
            per = (time.perf_counter() - started) / index
            logger.info(
                "sparse: %d/%d (tb %.2fs/câu, còn ~%.0f phút)",
                index, len(questions), per, per * (len(questions) - index) / 60,
            )

    rows: dict[str, dict[str, float]] = {}
    outside: dict[str, dict[int, int]] = {}
    for name, rankings in (
        ("sparse", sparse_rankings),
        ("hybrid", {qid: [row.document_id for row in rows_] for qid, rows_ in hybrid_rankings.items()}),
    ):
        per_cutoff: dict[int, list[float]] = {c: [] for c in cutoffs}
        misses: dict[int, int] = {c: 0 for c in cutoffs}
        for question in questions:
            rel = relevant_sets[question.question_id]
            ranked = rankings[question.question_id]
            for c in cutoffs:
                overlap = len(rel & set(ranked[:c]))
                per_cutoff[c].append(overlap / len(rel))
                if overlap < len(rel):
                    misses[c] += 1
        rows[name] = {f"recall@{c}": round(float(np.mean(v)), 4) for c, v in per_cutoff.items()}
        outside[name] = misses

    header = f"{'luồng':8s} " + " ".join(f"@{c:<7d}" for c in cutoffs)
    print("\n" + header)
    print("-" * len(header))
    for name in ("sparse", "hybrid"):
        cells = " ".join(f"{rows[name][f'recall@{c}']:.4f}  " for c in cutoffs)
        print(f"{name:8s} {cells}")
    print("\nSố câu có ≥1 gold NGOÀI top-K (miss-question):")
    for name in ("sparse", "hybrid"):
        cells = " ".join(f"{outside[name][c]:<8d}" for c in cutoffs)
        print(f"{name:8s} {cells}")

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "cutoffs": list(cutoffs),
                "questions": len(questions),
                "config": args.config,
                "recall": rows,
                "miss_questions": outside,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("Đã ghi %s", out_path)


if __name__ == "__main__":
    main()

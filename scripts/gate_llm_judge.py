"""Gate LLM judge — rescore top-20 đầu LTR bằng Qwen3-1.7B (kernel T4).

Chạy trên KERNEL (step `gate-llm-judge` / `gate-llm-judge-smoke`):
    python scripts/gate_llm_judge.py [--max-questions 8] [--save-scores ...]

Input:
    artifacts/rankings_dev_full.json  — dump 6 scores × 40 candidates × 500 câu (mount out-rankings)
    artifacts/ltr_rerank.txt          — booster LTR (mount out-rankings v2)
    data/legalir/dev_500.json         — labels; documents theo config ir_baseline.yaml

Quy trình (docs/llm_judge_gate.md):
    dump order → LTR order → judge p_yes top-20 (text-only) → LTR+judge order.
    Split seed 2026: tune 250 / val 250 — verdict CHỈ ĐỌC val (+0.3 recall@5
    ròng), tune chỉ để chẩn đoán (prompt không được chỉnh theo val).
    Dump artifacts/judge_scores_dev.json → mọi phân tích threshold/window
    sau đó làm LOCAL, không tốn kernel.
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

from legal.chunking.passage import best_passage  # noqa: E402
from legal.retrieval.judge import LLMJudge  # noqa: E402
from legal.retrieval.ltr import LTRRescorer, SCORE_KEYS  # noqa: E402
from legal.utils.config import load_config, project_path  # noqa: E402
from legal.utils.data import load_documents, load_questions  # noqa: E402
from legal.utils.logging import get_logger, setup_logging  # noqa: E402
from legal.utils.models import RankedDocument  # noqa: E402

PASSAGE_MAX_CHARS = 4500


def recall_at_k(order_ids: list[str], relevant: set[str], k: int = 5) -> float:
    hits = sum(1 for doc_id in order_ids[:k] if doc_id in relevant)
    return hits / len(relevant) if relevant else 0.0


def best_gold_rank(order_ids: list[str], relevant: set[str]) -> int | None:
    for index, doc_id in enumerate(order_ids, start=1):
        if doc_id in relevant:
            return index
    return None


def band_label(rank: int | None, n_candidates: int) -> str:
    if rank is None:
        return "outside"
    if rank <= 5:
        return "top5"
    if rank <= 10:
        return "rank_6_10"
    if rank <= 20:
        return "rank_11_20"
    if rank <= 40:
        return "rank_21_40"
    return "beyond_40" if rank <= n_candidates else "outside"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rankings", default="artifacts/rankings_dev_full.json")
    parser.add_argument("--questions", default="data/legalir/dev_500.json")
    parser.add_argument("--config", default="configs/ir_baseline.yaml")
    parser.add_argument("--window", type=int, default=20)
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-questions", type=int, default=None)
    parser.add_argument("--save-scores", default="artifacts/judge_scores_dev.json")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    tick_every = 1 if args.max_questions else 10

    setup_logging()
    logger = get_logger("gate-judge")

    rankings = json.loads((ROOT / args.rankings).read_text(encoding="utf-8"))
    n_dump_questions = len(rankings)
    max_rows_per_q = max(len(v) for v in rankings.values()) if rankings else 0
    if n_dump_questions < 100 or max_rows_per_q > 200:
        logger.error(
            "Dump bất thường: %d câu × %d rows/câu (kỳ vọng ~500 × 40) — %s hỏng. "
            "Re-run `dump-rankings-dev` (full) rồi `push-dataset out-rankings` trước khi gate.",
            n_dump_questions, max_rows_per_q, args.rankings,
        )
        sys.exit(1)
    logger.info(
        "Dump OK: %d câu × %d-%d rows/câu",
        n_dump_questions, min(len(v) for v in rankings.values()), max_rows_per_q,
    )
    questions = load_questions(ROOT / args.questions, require_labels=True)
    if args.max_questions:
        questions = questions[: args.max_questions]
        logger.info("Smoke: chỉ gate %d câu đầu", len(questions))
    config = load_config(ROOT / args.config, [])
    documents = load_documents(project_path(config, config["data"]["documents"]))
    documents_by_id = {d.document_id: d for d in documents}

    total_questions = len(questions)
    started = time.perf_counter()
    rescorer = LTRRescorer(ROOT / "artifacts" / "ltr_rerank.txt")
    logger.info("Bắt đầu loop LTR features (%d câu — pair_features CPU)", total_questions)

    cases = []
    skipped = 0
    for q_index, question in enumerate(questions, start=1):
        dump_rows = rankings.get(question.question_id) or []
        rows = [
            RankedDocument(
                document_id=row["document_id"],
                score=float(row.get("score") or 0.0),
                lexical_score=float(row.get("lexical_score") or 0.0),
                dense_score=float(row.get("dense_score") or 0.0),
                reference_score=float(row.get("reference_score") or 0.0),
                metadata_score=float(row.get("metadata_score") or 0.0),
                reranker_score=float(row.get("reranker_score") or 0.0),
            )
            for row in dump_rows
            if row["document_id"] in documents_by_id
        ]
        if not rows:
            skipped += 1
            continue
        relevant = set(question.positive_document_ids)
        ltr_scores = rescorer.rescore(question.text, rows, documents_by_id)
        order = np.argsort(-ltr_scores, kind="stable")
        ltr_rows = [rows[i] for i in order]
        cases.append(
            {
                "question": question,
                "relevant": relevant,
                "dump_ids": [r.document_id for r in rows],
                "ltr_rows": ltr_rows,
            }
        )
        if q_index % tick_every == 0 or q_index == total_questions:
            per_question = (time.perf_counter() - started) / q_index
            logger.info(
                "ltr-order: %d/%d (tb %.1fs/câu, còn ~%.0f phút)",
                q_index, total_questions, per_question,
                per_question * (total_questions - q_index) / 60,
            )
    logger.info(
        "%d câu usable, bỏ %d câu (không dump/doc) — chuẩn bị LTR xong sau %.1fs",
        len(cases), skipped, time.perf_counter() - started,
    )

    bands: dict[str, int] = {}
    for case in cases:
        n_candidates = len(case["ltr_rows"])
        rank = best_gold_rank([r.document_id for r in case["ltr_rows"]], case["relevant"])
        bands[band_label(rank, n_candidates)] = bands.get(band_label(rank, n_candidates), 0) + 1
    window_ceiling = bands.get("rank_6_10", 0) + bands.get("rank_11_20", 0)
    logger.info("Phân bố gold post-LTR (500 câu): %s", bands)
    logger.info(
        "Trần cửa sổ top-%d: %d câu gold ở rank 6-20 — "
        "trần < 5 câu thì KHÔNG ĐẠT không cần chấm",
        args.window, window_ceiling,
    )
    if args.max_questions is None and window_ceiling < 5:
        # Chỉ dừng sớm với run FULL — smoke (max-questions) vẫn phải nạp judge
        # để kiểm chứng toàn pipeline.
        logger.info("Dừng sớm — trần cửa sổ quá thấp, judge không đáng chi")
        return

    init_started = time.perf_counter()
    logger.info(
        "Nạp judge model %s (tải ~6GB lần đầu — im lặng vài phút là bình thường)",
        args.model,
    )
    judge = LLMJudge(args.model, batch_size=args.batch_size)
    logger.info("Judge model sẵn sàng sau %.0fs", time.perf_counter() - init_started)
    started = time.perf_counter()
    for index, case in enumerate(cases, start=1):
        question = case["question"]
        top_rows = case["ltr_rows"][: args.window]
        passages = [
            best_passage(question.text, documents_by_id[row.document_id], max_chars=PASSAGE_MAX_CHARS)
            for row in top_rows
        ]
        p_yes = judge.score_passages(question.text, passages)
        case["p_yes"] = [float(v) for v in p_yes]
        case["top_rows"] = top_rows
        if index % tick_every == 0 or index == len(cases):
            per_question = (time.perf_counter() - started) / index
            logger.info(
                "judge: %d/%d (tb %.1fs/câu, còn ~%.0f phút)",
                index, len(cases), per_question,
                per_question * (len(cases) - index) / 60,
            )

    payload = {
        case["question"].question_id: [
            {"document_id": row.document_id, "p_yes": case["p_yes"][i], "rank_post_ltr": i + 1}
            for i, row in enumerate(case["top_rows"])
        ]
        for case in cases
    }
    save_path = ROOT / args.save_scores
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    logger.info("Đã dump judge scores → %s (%d câu)", save_path, len(payload))

    rng = np.random.default_rng(args.seed)
    qids = [case["question"].question_id for case in cases]
    order = rng.permutation(len(qids))
    half = len(qids) // 2
    split_of = {}
    for pos, index in enumerate(order):
        split_of[qids[index]] = "tune" if pos < half else "val"

    results: dict[str, dict[str, list[float]]] = {
        "tune": {"dump": [], "ltr": [], "judge": []},
        "val": {"dump": [], "ltr": [], "judge": []},
    }
    rescued: list[str] = []
    lost: list[str] = []
    for case in cases:
        question = case["question"]
        split = split_of[question.question_id]
        ltr_ids = [r.document_id for r in case["ltr_rows"]]
        p_yes = np.asarray(case["p_yes"], dtype=np.float32)
        top_order = np.argsort(-p_yes, kind="stable")
        judge_ids = [case["top_rows"][i].document_id for i in top_order]
        judge_ids += ltr_ids[args.window:]
        relevant = case["relevant"]
        results[split]["dump"].append(recall_at_k(case["dump_ids"], relevant))
        results[split]["ltr"].append(recall_at_k(ltr_ids, relevant))
        results[split]["judge"].append(recall_at_k(judge_ids, relevant))
        if split == "val":
            if results["val"]["judge"][-1] > results["val"]["ltr"][-1]:
                rescued.append(question.question_id)
            elif results["val"]["judge"][-1] < results["val"]["ltr"][-1]:
                lost.append(question.question_id)

    for split in ("tune", "val"):
        block = results[split]
        logger.info(
            "[%s] recall@5 dump=%.4f ltr=%.4f judge=%.4f (n=%d)",
            split,
            float(np.mean(block["dump"])),
            float(np.mean(block["ltr"])),
            float(np.mean(block["judge"])),
            len(block["dump"]),
        )
    gain = float(np.mean(results["val"]["judge"]) - np.mean(results["val"]["ltr"]))
    logger.info("GAIN ròng val (LTR → LTR+judge) = %+.4f (rescued %d / lost %d)", gain, len(rescued), len(lost))
    verdict = "ĐẠT — integrate tầng 3" if gain >= 0.003 else "KHÔNG ĐẠT — phân tích local trên dump trước khi bỏ lever"
    logger.info("Gate +0.3: %s", verdict)
    logger.info("rescued: %s", rescued)
    logger.info("lost: %s", lost)


if __name__ == "__main__":
    main()

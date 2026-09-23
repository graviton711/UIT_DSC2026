"""Eval reranker trên candidate window — GPU step, KHÔNG retrieve lại.

Chạy trên KERNEL GPU T4×2 (step `eval`, route token `eval-rerank`):
    python scripts/eval_candidates.py --config configs/production.yaml
    python scripts/eval_candidates.py --config configs/production.yaml --parallel 2

`--parallel N` spawn N shard (mỗi shard 1 GPU qua CUDA_VISIBLE_DEVICES,
như `legal.cli evaluate --parallel`): shard chấm questions[i::N] rồi ghi
partial; parent gộp scores rồi mới tính metric + sweep một lần.

Đọc candidate window (40 doc × chunk_k chunk/câu) từ
artifacts/candidates_top40.jsonl (do step `retrieve-candidates` sinh), chấm lại
bằng reranker production, rồi:
  - tính recall/precision@5 tại retrieval_blend trong config
  - quét retrieval_blend (--sweep-blend) để đọc độ nhạy trộn reranker/retrieval
  - ghi artifacts/eval_report.json

Trộn khớp inference (ranking.py:160-164):
    final = (1 - blend) * reranker_maxp + blend * combined
`combined`/`lexical`/... là doc-level scores lưu sẵn trong field `docs` của
candidates record — nên eval không cần fit lại retrieval pipeline.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from legal.retrieval.evaluation import evaluate_rankings
from legal.retrieval.ranking import rrf_fuse
from legal.retrieval.rerank import build_reranker
from legal.utils.config import load_config, project_path
from legal.utils.data import load_questions
from legal.utils.logging import get_logger, setup_logging

BLEND_GRID = [round(index * 0.05, 2) for index in range(11)]  # 0.00 .. 0.50


def _flatten_overrides(values) -> list[str]:
    """Normalize --override values across argparse styles.

    ``legal.cli`` uses ``action="append"`` (one KEY=VALUE per flag) while the
    standalone scripts historically used ``nargs="*"``. Flatten both shapes
    into a plain list of KEY=VALUE strings so ``load_config`` receives the
    same contract everywhere.
    """
    flat: list[str] = []
    for item in values or []:
        if isinstance(item, (list, tuple)):
            flat.extend(str(value) for value in item)
        else:
            flat.append(str(item))
    return flat


def _dense_by_doc_all_from_records(records: dict[str, dict]) -> dict[str, dict[str, float]]:
    """Dense doc-level scores from candidates records for near-tie resolve."""
    dense_by_doc_all: dict[str, dict[str, float]] = {}
    for qid, record in records.items():
        dense_by_doc_all[qid] = {
            doc["document_id"]: float(doc.get("dense_score", 0.0))
            for doc in (record.get("docs") or [])
        }
    return dense_by_doc_all


def _load_records(path: Path) -> dict[str, dict]:
    records: dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                records[record["question_id"]] = record
    return records


def _score_questions(questions, records, reranker, logger, tag=""):
    doc_rerank_all: dict[str, dict[str, float]] = {}
    doc_combined_all: dict[str, dict[str, float]] = {}
    evaluated = []
    started = time.perf_counter()
    for index, question in enumerate(questions, start=1):
        record = records.get(question.question_id)
        if record is None:
            continue
        docs = record.get("docs") or []
        if not docs:
            continue

        chunks_by_doc: dict[str, list[str]] = {}
        for candidate in record.get("candidates", []):
            chunks_by_doc.setdefault(candidate["document_id"], []).append(candidate["chunk_text"])

        doc_ids = [doc["document_id"] for doc in docs]
        flat_texts: list[str] = []
        spans: list[tuple[str, int, int]] = []
        for document_id in doc_ids:
            texts = chunks_by_doc.get(document_id) or []
            start = len(flat_texts)
            flat_texts.extend(texts)
            spans.append((document_id, start, len(flat_texts)))

        scores = (
            reranker.score_chunks(question.text, flat_texts)
            if flat_texts
            else np.zeros(0, dtype=np.float32)
        )

        doc_rerank: dict[str, float] = {}
        for document_id, start, end in spans:
            # Doc không có chunk (retrieve_candidates bỏ qua) → 0.0, khớp
            # hành vi MaxP group rỗng ở ranking.py:153-155.
            doc_rerank[document_id] = float(scores[start:end].max()) if end > start else 0.0

        doc_rerank_all[question.question_id] = doc_rerank
        doc_combined_all[question.question_id] = {
            doc["document_id"]: float(doc["combined"]) for doc in docs
        }
        evaluated.append(question)

        if index % 50 == 0 or index == len(questions):
            elapsed = time.perf_counter() - started
            per = elapsed / index
            logger.info(
                "%srerank: %d/%d (%.2fs/câu, còn ~%.1f phút)",
                tag, index, len(questions), per, per * (len(questions) - index) / 60,
            )
    return doc_rerank_all, doc_combined_all, evaluated


# Cùng hành vi near-tie resolve của HybridRanker (ranking.py): cluster chênh
# điểm final < eps → reorder theo dense desc, thứ tự ngoài cluster bất biến.


def _resolve_near_tie_dense(
    items: list[tuple[str, float, float]], eps: float
) -> list[tuple[str, float, float]]:
    resolved: list[tuple[str, float, float]] = []
    cluster: list[tuple[str, float, float]] = []

    def flush() -> None:
        if not cluster:
            return
        if len(cluster) > 1:
            order = {item[0]: index for index, item in enumerate(cluster)}
            cluster.sort(key=lambda item: (-item[2], order[item[0]]))
        resolved.extend(cluster)
        cluster.clear()

    for item in items:
        if cluster and abs(cluster[-1][1] - item[1]) > eps:
            flush()
        cluster.append(item)
    flush()
    return resolved


def _doc_window_order(doc_combined: dict[str, float]) -> dict[str, int]:
    return {document_id: index for index, document_id in enumerate(doc_combined)}


def _rrf_rankings_at(
    evaluated, doc_rerank_all, doc_combined_all, k: float
) -> dict[str, list[str]]:
    """RRF rank-fusion rerank × combined (mirrors ranking.py fusion=rrf)."""
    import numpy as np

    rankings: dict[str, list[str]] = {}
    for question in evaluated:
        qid = question.question_id
        doc_rerank = doc_rerank_all[qid]
        doc_combined = doc_combined_all[qid]
        doc_ids = list(doc_combined)
        rerank_vec = np.asarray(
            [doc_rerank.get(document_id, 0.0) for document_id in doc_ids],
            dtype=np.float32,
        )
        combined_vec = np.asarray(
            [doc_combined[document_id] for document_id in doc_ids],
            dtype=np.float32,
        )
        fused = rrf_fuse(rerank_vec, combined_vec, k=k)
        order = np.argsort(-fused, kind="stable")
        rankings[qid] = [doc_ids[index] for index in order]
    return rankings


def _rankings_at(
    evaluated, doc_rerank_all, doc_combined_all, dense_by_doc_all, blend_value: float, eps: float = 0.05
) -> dict[str, list[str]]:
    rankings: dict[str, list[str]] = {}
    for question in evaluated:
        qid = question.question_id
        doc_rerank = doc_rerank_all[qid]
        doc_combined = doc_combined_all[qid]
        doc_dense = (dense_by_doc_all or {}).get(qid, {})
        items = []
        for document_id, combined in doc_combined.items():
            final = (1.0 - blend_value) * doc_rerank.get(document_id, 0.0) + blend_value * combined
            items.append((document_id, final, doc_dense.get(document_id, 0.0)))
        items.sort(key=lambda item: (-item[1], _doc_window_order(doc_combined).get(item[0], 0)))
        resolved = _resolve_near_tie_dense(items, eps)
        rankings[qid] = [doc_id for doc_id, _score, _dense in resolved]
    return rankings


def _write_report(
    doc_rerank_all, doc_combined_all, dense_by_doc_all, evaluated, *, top_k, blend,
    sweep_blend, out, questions_path, candidates_file,
    n_candidates_questions, logger, fusion: str = "weighted", rrf_k: float = 60.0,
) -> None:
    if fusion == "rrf":
        metrics = evaluate_rankings(
            evaluated,
            _rrf_rankings_at(evaluated, doc_rerank_all, doc_combined_all, rrf_k),
            top_k=top_k,
        )
        logger.info(
            "fusion=rrf k=%.0f → recall@%d=%.4f precision=%.4f (%d câu)",
            rrf_k, top_k, metrics["recall"], metrics["precision"], metrics["questions"],
        )
        report: dict = {
            "questions_file": str(questions_path),
            "candidates_file": str(candidates_file),
            "n_candidates_questions": n_candidates_questions,
            "n_evaluated": len(evaluated),
            "top_k": top_k,
            "fusion": "rrf",
            "rrf_k": rrf_k,
            "metrics": metrics,
        }
        out_path = ROOT / out
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("Đã ghi %s", out_path)
        return
    metrics = evaluate_rankings(
        evaluated,
        _rankings_at(evaluated, doc_rerank_all, doc_combined_all,
                     dense_by_doc_all, blend),
        top_k=top_k,
    )
    logger.info(
        "blend=%.2f → recall@%d=%.4f precision=%.4f (%d câu)",
        blend, top_k, metrics["recall"], metrics["precision"], metrics["questions"],
    )

    report: dict = {
        "questions_file": str(questions_path),
        "candidates_file": str(candidates_file),
        "n_candidates_questions": n_candidates_questions,
        "n_evaluated": len(evaluated),
        "top_k": top_k,
        "blend": blend,
        "metrics": metrics,
    }

    if sweep_blend:
        curve = []
        for value in BLEND_GRID:
            sweep_metrics = evaluate_rankings(
                evaluated,
                _rankings_at(evaluated, doc_rerank_all, doc_combined_all,
                             dense_by_doc_all, value),
                top_k=top_k,
            )
            curve.append({
                "blend": value,
                "recall": sweep_metrics["recall"],
                "precision": sweep_metrics["precision"],
            })
        report["blend_sweep"] = curve
        best = max(curve, key=lambda row: row["recall"])
        logger.info("Sweep blend (recall@%d):", top_k)
        for row in curve:
            logger.info(
                "  blend=%.2f  recall=%.4f  precision=%.4f",
                row["blend"], row["recall"], row["precision"],
            )
        logger.info(
            "Best: blend=%.2f recall=%.4f | config=%.2f recall=%.4f",
            best["blend"], best["recall"], blend, metrics["recall"],
        )

    out_path = ROOT / out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Đã ghi %s", out_path)


def _run_sharded_parent(args) -> None:
    logger = get_logger("eval-rerank")
    parts = [ROOT / f"artifacts/eval_scores_part{index}.json" for index in range(args.parallel)]
    base = [sys.executable, str(Path(__file__)), "--config", args.config,
            "--candidates", args.candidates]
    if args.questions:
        base += ["--questions", args.questions]
    if args.top_k is not None:
        base += ["--top-k", str(args.top_k)]
    if args.max_questions is not None:
        base += ["--max-questions", str(args.max_questions)]
    for single_override in _flatten_overrides(args.override):
        base += ["--override", single_override]
    procs = []
    for index in range(args.parallel):
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(index)
        cmd = [*base, "--shard-index", str(index), "--shard-count", str(args.parallel),
               "--part-out", str(parts[index])]
        procs.append(subprocess.Popen(cmd, env=env))
    codes = [proc.wait() for proc in procs]
    if any(codes):
        raise SystemExit(f"Shard thất bại, exit codes: {codes}")

    config = load_config(ROOT / args.config, _flatten_overrides(args.override))
    questions_path = args.questions or config.get("data", {}).get("dev_questions")
    if not questions_path:
        raise SystemExit("Thiếu --questions và data.dev_questions trong config")
    questions = load_questions(ROOT / project_path(config, questions_path), require_labels=True)
    if args.max_questions:
        questions = questions[: args.max_questions]
    records = _load_records(ROOT / args.candidates)
    merged: dict[str, dict] = {}
    for part in parts:
        merged.update(json.loads(part.read_text(encoding="utf-8"))["questions"])
    doc_rerank_all = {qid: payload["doc_rerank"] for qid, payload in merged.items()}
    doc_combined_all = {qid: payload["doc_combined"] for qid, payload in merged.items()}
    # Dense doc-level scores từ candidates record (field `docs`) — phục vụ
    # near-tie resolve trong eval (mirrors ranking.py inference).
    dense_by_doc_all = _dense_by_doc_all_from_records(records)
    evaluated = [question for question in questions if question.question_id in merged]
    if not evaluated:
        raise SystemExit("Không có câu nào khớp giữa questions và candidates")
    top_k = args.top_k or int(config.get("output", {}).get("top_k", 5))
    blend = float(config.get("reranker", {}).get("retrieval_blend", 0.2))
    fusion = str(config.get("reranker", {}).get("fusion", "weighted"))
    rrf_k = float(config.get("reranker", {}).get("rrf_k", 60.0))
    _write_report(
        doc_rerank_all, doc_combined_all, dense_by_doc_all, evaluated,
        top_k=top_k, blend=blend, sweep_blend=args.sweep_blend, out=args.out,
        questions_path=questions_path, candidates_file=args.candidates,
        n_candidates_questions=len(records), logger=logger,
        fusion=fusion, rrf_k=rrf_k,
    )
    logger.info("Đã gộp %d shards → %s", args.parallel, args.out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/production.yaml")
    parser.add_argument("--questions", help="Mặc định data.dev_questions trong config")
    parser.add_argument("--candidates", default="artifacts/candidates_top40.jsonl")
    parser.add_argument("--top-k", type=int, help="Mặc định output.top_k (5)")
    parser.add_argument("--max-questions", type=int, help="Debug: chỉ chấm N câu đầu")
    parser.add_argument(
        "--sweep-blend",
        action="store_true",
        help="Quét retrieval_blend 0.00..0.50 và ghi đường cong vào report",
    )
    parser.add_argument("--out", default="artifacts/eval_report.json")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Ghi đè config, key lồng nhau cách bởi dấu chấm (ví dụ reranker.model_path=artifacts/x)",
    )
    parser.add_argument("--parallel", type=int, default=1,
                        help=">1: spawn N shard, mỗi shard 1 GPU (như evaluate --parallel)")
    parser.add_argument("--shard-index", type=int, default=0, help="(Nội bộ) Chỉ số shard hiện tại")
    parser.add_argument("--shard-count", type=int, default=1, help="(Nội bộ) Tổng số shard")
    parser.add_argument("--part-out", help="(Nội bộ) Shard ghi scores partial JSON rồi thoát")
    args = parser.parse_args()

    setup_logging()
    logger = get_logger("eval-rerank")

    if args.parallel > 1 and args.shard_count == 1:
        _run_sharded_parent(args)
        return

    config = load_config(ROOT / args.config, _flatten_overrides(args.override))
    questions_path = args.questions or config.get("data", {}).get("dev_questions")
    if not questions_path:
        raise SystemExit("Thiếu --questions và data.dev_questions trong config")
    questions = load_questions(ROOT / project_path(config, questions_path), require_labels=True)
    if args.max_questions:
        questions = questions[: args.max_questions]
        logger.info("Debug: chỉ chấm %d câu đầu", len(questions))
    if args.shard_count > 1:
        questions = questions[args.shard_index :: args.shard_count]
        logger.info("Shard %d/%d — %d câu", args.shard_index + 1, args.shard_count, len(questions))
    top_k = args.top_k or int(config.get("output", {}).get("top_k", 5))
    blend = float(config.get("reranker", {}).get("retrieval_blend", 0.2))
    fusion = str(config.get("reranker", {}).get("fusion", "weighted"))
    rrf_k = float(config.get("reranker", {}).get("rrf_k", 60.0))

    candidates_path = ROOT / args.candidates
    records = _load_records(candidates_path)
    logger.info("Loaded %d câu từ %s", len(records), candidates_path)

    reranker = build_reranker(config.get("reranker"), project_path(config, "."))
    if reranker is None:
        raise SystemExit("reranker.type=none — eval cần reranker production")

    tag = f"shard {args.shard_index + 1}/{args.shard_count} " if args.shard_count > 1 else ""
    doc_rerank_all, doc_combined_all, evaluated = _score_questions(
        questions, records, reranker, logger, tag
    )

    if args.shard_count > 1:
        # Shard: ghi partial scores rồi thoát — parent gộp + tính metric.
        if args.part_out:
            part_path = Path(args.part_out)
        else:
            part_path = ROOT / f"artifacts/eval_scores_part{args.shard_index}.json"
        if not part_path.is_absolute():
            part_path = ROOT / part_path
        part_path.parent.mkdir(parents=True, exist_ok=True)
        part_path.write_text(
            json.dumps(
                {"questions": {
                    qid: {"doc_rerank": doc_rerank_all[qid],
                          "doc_combined": doc_combined_all[qid]}
                    for qid in doc_rerank_all
                }},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        logger.info(
            "Shard %d/%d đã ghi %s (%d câu)",
            args.shard_index + 1, args.shard_count, part_path, len(doc_rerank_all),
        )
        return

    if not evaluated:
        raise SystemExit("Không có câu nào khớp giữa questions và candidates")
    _write_report(
        doc_rerank_all, doc_combined_all,
        _dense_by_doc_all_from_records(records), evaluated,
        top_k=top_k, blend=blend, sweep_blend=args.sweep_blend, out=args.out,
        questions_path=questions_path, candidates_file=args.candidates,
        n_candidates_questions=len(records), logger=logger,
        fusion=fusion, rrf_k=rrf_k,
    )


if __name__ == "__main__":
    main()
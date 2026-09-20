"""Margin analysis — đo headroom cho ListNet trước khi tốn GPU retrain.

ListNet chỉ thắng BCE khi vấn đề là calibration tương đối: gold thua doc
khác với cách biệt NHỎ. Nếu gold thua xa thì lỗi nằm ở representation —
đổi loss không cứu được.

Đọc `rankings_dev_full.json` của step `dump` (thứ tự rows = thứ tự rank
final pre-LTR), với mỗi câu có gold trong top-40:
  - gap_final = score(doc ngay trên gold) - score(gold)
  - needed = gap_final / (1 - blend): reranker_score phải nhích bao nhiêu
    để lật (xấp xỉ bậc nhất — blend tuyến tính, bỏ qua doc khác vượt lên)

Chạy CPU (không cần GPU, không cần đợi step `eval`):
    python scripts/margin_analysis.py --config configs/production.yaml
    python scripts/margin_analysis.py --rankings artifacts/rankings_dev_full.json \\
        --questions data/legalir/dev_500.json --blend 0.25
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from legal.utils.config import load_config, project_path
from legal.utils.data import load_questions
from legal.utils.logging import get_logger, setup_logging

GAP_BINS = (0.02, 0.05, 0.10, 0.20)
RANK_BUCKETS = (("rank_2_5", 2, 5), ("rank_6_20", 6, 20), ("rank_21_40", 21, 40))
FLIP_DELTAS = (0.05, 0.10, 0.20)


def _bucket(rank: int) -> str | None:
    for name, low, high in RANK_BUCKETS:
        if low <= rank <= high:
            return name
    return None


def analyze_margins(
    rankings: dict[str, list[dict]], gold_sets: dict[str, set[str]], blend: float
) -> dict:
    """Gap gold-vs-doc-trên cho mọi câu có gold trong top-40.

    rankings: {qid: [row, ...]} theo đúng thứ tự rank (row có
    document_id/score, reranker_score optional). Trả stats thuần dict.
    """
    weight = 1.0 - blend
    buckets: dict[str, list[float]] = {name: [] for name, _, _ in RANK_BUCKETS}
    needed_all: list[float] = []
    n_top1 = 0
    n_outside = 0
    for qid, gold in gold_sets.items():
        rows = rankings.get(qid) or []
        ids = [row["document_id"] for row in rows]
        positions = [pos for pos, doc_id in enumerate(ids) if doc_id in gold]
        if not positions:
            n_outside += 1
            continue
        best = min(positions) + 1
        if best == 1:
            n_top1 += 1
            continue
        bucket = _bucket(best)
        if bucket is None:
            n_outside += 1
            continue
        gap = float(rows[best - 2].get("score", 0.0)) - float(rows[best - 1].get("score", 0.0))
        buckets[bucket].append(gap)
        needed_all.append(gap / weight if weight > 0 else float("inf"))
    gap_hist = {}
    for name, gaps in buckets.items():
        hist = {}
        for bound in GAP_BINS:
            hist[f"<{bound:.2f}"] = sum(1 for value in gaps if value < bound)
        hist[">=0.20"] = sum(1 for value in gaps if value >= GAP_BINS[-1])
        gap_hist[name] = hist
    return {
        "n_questions": len(gold_sets),
        "n_gold_top1": n_top1,
        "n_gold_outside": n_outside,
        "buckets": {name: sorted(gaps) for name, gaps in buckets.items()},
        "gap_hist": gap_hist,
        "flip_at": {
            f"<={delta:.2f}": sum(1 for value in needed_all if value <= delta)
            for delta in FLIP_DELTAS
        },
    }


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/production.yaml")
    parser.add_argument("--rankings", help="Mặc định ltr.rankings trong config")
    parser.add_argument("--questions", help="Mặc định data.dev_questions trong config")
    parser.add_argument("--blend", type=float, help="Mặc định reranker.retrieval_blend")
    args = parser.parse_args()

    setup_logging()
    logger = get_logger("margin")

    config = load_config(ROOT / args.config, [])
    rankings_path = args.rankings or (config.get("output", {}) or {}).get(
        "rankings_out", "artifacts/rankings_dev_full.json"
    )
    questions_path = args.questions or config.get("data", {}).get(
        "dev_questions", "data/legalir/dev_500.json"
    )
    blend = args.blend
    if blend is None:
        blend = float((config.get("reranker", {}) or {}).get("retrieval_blend", 0.25))

    rankings = json.loads((ROOT / rankings_path).read_text(encoding="utf-8"))
    questions = load_questions(ROOT / project_path(config, questions_path), require_labels=True)
    gold_sets = {q.question_id: set(q.positive_document_ids) for q in questions}

    stats = analyze_margins(rankings, gold_sets, blend)
    logger.info(
        "Câu hỏi: %d | gold top-1: %d | gold ngoài top-40: %d",
        stats["n_questions"], stats["n_gold_top1"], stats["n_gold_outside"],
    )
    for name, _, _ in RANK_BUCKETS:
        gaps = stats["buckets"][name]
        logger.info(
            "%s: n=%d median_gap=%.4f hist=%s",
            name, len(gaps), _median(gaps), stats["gap_hist"][name],
        )
    logger.info("Lật được nếu reranker nhích gold lên: %s", stats["flip_at"])
    small = sum(stats["gap_hist"][name]["<0.05"] for name, _, _ in RANK_BUCKETS)
    total = sum(len(stats["buckets"][name]) for name, _, _ in RANK_BUCKETS)
    share = small / total if total else 0.0
    logger.info(
        "Gap <0.05: %d/%d (%.1f%%) — %s",
        small, total, 100.0 * share,
        "headroom lớn, ListNet đáng thử" if share >= 0.5 else "gap lớn, lỗi representation",
    )


if __name__ == "__main__":
    main()

"""LTR combiner — LightGBM xếp lại top-40 candidates từ 6 scores + features cấu trúc.

Rank-features (rank/rr per score channel) ĐÃ THỬ 01/09: OOF 0.9365 < 0.9406 —
bỏ. Khi thử LTR variant, chuẩn so là OOF hiện tại (0.9406), không phải dump.

Chạy trên KERNEL CPU (step `train-ltr`):
    python scripts/train_ltr.py --config configs/production.yaml
    # --save-model mặc định lấy từ ltr.save_model
    # (artifacts/ltr_rerank_cross_fullv3.txt).

Input:
    artifacts/rankings_dev_full.json  — dump champion từ kernel gate-1
                                        eval-ir-reranker-dev-maxp-hybrid-chunkk5-full
                                        (mount out-rankings; sinh bởi adapter full-v3)
    data/legalir/dev_500.json         — labels
    documents                         — theo config configs/production.yaml (cho pair_features)

Đánh giá: OOF 5-fold (mỗi câu được xếp bởi model KHÔNG thấy nó) → recall@5
paired vs thứ tự gốc của dump. Gate: +0.3 ròng mới tích hợp inference.
--save-model: train thêm model FINAL trên toàn bộ 500 câu (dùng hết label)
→ file booster cho tầng inference (config `reranker.ltr_model`).

Bản đồ miss HONEST (OOF, thay số in-sample leaky từ audit-ir-dev-ltr):
    artifacts/ltr_oof_orders.json — per-question OOF order + gold ranks +
    miss buckets (outside_candidates / rank_6_20 / rank_21_40).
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

from legal.retrieval.ltr import (
    cross_candidate_block,
    feature_names,
    unique_feature_names,
)
from legal.utils.config import load_config, project_path, require_seed
from legal.utils.data import load_documents, load_questions
from legal.utils.logging import get_logger, setup_logging

SCORE_KEYS = ("score", "lexical_score", "dense_score", "reference_score",
              "metadata_score", "reranker_score")

# Bump khi đổi CÁCH TÍNH features (khác n_features) — vào cache_path nên cache
# tự invalid; vụ 02/09: vòng lặp đổi giữ nguyên số cột → cache phục vụ sai.
# Variant retest v4/v31: kết luận cũ (0.9437) void — đo trên vòng lặp mất guard.
FEATURE_VERSION = "v3-guard-1"
CROSS_VARIANTS = {"v3": None, "v31": "v31-retest-1", "v4": "v4-retest-1", "v32": "v32-vintage-1"}


def variant_feature_version(cross_variant: str) -> str:
    return CROSS_VARIANTS[cross_variant] or FEATURE_VERSION


def recall_at_k(order_ids: list[str], relevant: set[str], k: int = 5) -> float:
    hits = sum(1 for doc_id in order_ids[:k] if doc_id in relevant)
    return hits / len(relevant) if relevant else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rankings")
    parser.add_argument("--questions")
    parser.add_argument("--config", default="configs/production.yaml")
    parser.add_argument("--folds", type=int)
    parser.add_argument("--save-model",
                        help="Đường dẫn booster final (train trên toàn bộ câu)")
    parser.add_argument("--oof-out",
                        help="Bản đồ miss OOF (mặc định artifacts/ltr_oof_orders.json)")
    parser.add_argument("--cross-variant", choices=sorted(CROSS_VARIANTS),
                        help="v3 chuẩn (6 cross) | v31 (+title_jaccard_head1) | v4 (+contained_by_ratio, family_size, title_jaccard_head1) — retest trên code đã fix guard")
    parser.add_argument("--no-feature-cache", action="store_true",
                        help="Bỏ qua/ghi đè feature cache (bật khi đổi code features)")
    args = parser.parse_args()

    setup_logging()
    logger = get_logger("ltr")

    try:
        import lightgbm as lgb
    except ImportError:
        logger.error("Thiếu lightgbm — đã có trong install_deps của runtime")
        sys.exit(1)

    config = load_config(ROOT / args.config, [])
    ltr_config: dict = config.get("ltr", {}) or {}

    def resolve(flag_value, config_key: str, default):
        """3 tầng: CLI flag (nếu truyền) > config ltr.* > default."""
        if flag_value is not None:
            return flag_value
        return ltr_config.get(config_key, default)

    args.rankings = resolve(args.rankings, "rankings", "artifacts/rankings_dev_full.json")
    args.questions = resolve(
        args.questions, "questions", config.get("data", {}).get("dev_questions", "data/legalir/dev_500.json")
    )
    args.folds = resolve(args.folds, "folds", 5)
    args.save_model = resolve(args.save_model, "save_model", "artifacts/ltr_rerank_cross_fullv3.txt")
    args.cross_variant = resolve(args.cross_variant, "cross_variant", "v3")
    args.oof_out = resolve(args.oof_out, "oof_out", "artifacts/ltr_oof_orders.json")

    rankings = json.loads((ROOT / args.rankings).read_text(encoding="utf-8"))
    questions = load_questions(ROOT / args.questions, require_labels=True)
    documents = load_documents(project_path(config, config["data"]["documents"]))
    documents_by_id = {d.document_id: d for d in documents}

    # Feature cache theo fingerprint (dump + labels + feature version) — pha
    # features (tokenize toàn văn 20K rows, ~11 phút) là deterministic; chỉ
    # LightGBM (vài giây) chạy lại khi tune. Cache invalid khi dump đổi.
    import hashlib

    dump_digest = hashlib.sha256(
        (ROOT / args.rankings).read_bytes()
    ).hexdigest()[:16]
    labels_digest = hashlib.sha256(
        json.dumps({q.question_id: sorted(q.positive_document_ids) for q in questions},
                   sort_keys=True).encode("utf-8")
    ).hexdigest()[:12]
    feature_version = variant_feature_version(args.cross_variant)
    cache_path = (
        ROOT / "artifacts" /
        f"ltr_features_{feature_version}_{dump_digest}_{labels_digest}.pkl"
    )
    cache_hit = False
    groups: list[list[list[float]]] = []
    labels: list[list[int]] = []
    group_questions: list = []
    skipped = 0
    outside_questions: list[str] = []  # gold ngoài candidates — bucket outside
    if cache_path.exists() and not args.no_feature_cache:
        import joblib

        cached = joblib.load(cache_path)
        if cached.get("n_features") != len(feature_names(args.cross_variant)):
            logger.warning("Cache stale (n_features %s) — rebuild",
                           cached.get("n_features"))
        else:
            groups = cached["groups"]
            labels = cached["labels"]
            group_questions = cached["group_questions"]
            skipped = cached["skipped"]
            outside_questions = cached["outside_questions"]
            cache_hit = True
            logger.info(
                "Feature cache hit: %s (%d câu — bỏ qua pha features)",
                cache_path.name, len(groups),
            )
    if not cache_hit:
        groups, labels, group_questions = [], [], []
        skipped = 0
        outside_questions = []
        features_started = time.perf_counter()
        for q_index, question in enumerate(questions, start=1):
            rows = rankings.get(question.question_id)
            if not rows:
                skipped += 1
                outside_questions.append(question.question_id)
                continue
            relevant = set(question.positive_document_ids)
            rows_in = []
            for row in rows:
                document = documents_by_id.get(row["document_id"])
                if document is not None:
                    rows_in.append((row, document))
            # Cross-candidate hierarchy features (tính 1 lần/nhóm — cần ĐẦY ĐỦ group)
            cross_block = cross_candidate_block(
                [doc for _, doc in rows_in], variant=args.cross_variant
            )
            group_f, group_y = [], []
            for pos, (row, document) in enumerate(rows_in):
                feats = [float(row.get(key) or 0.0) for key in SCORE_KEYS]
                feats.extend(float(v) for v in pair_features_local(
                    question.text, document, float(row.get("lexical_score") or 0.0)))
                feats.extend(float(v) for v in cross_block[pos])
                group_f.append(feats)
                group_y.append(1 if row["document_id"] in relevant else 0)
            if not any(group_y):
                skipped += 1  # lambdarank cần ≥1 positive trong group
                outside_questions.append(question.question_id)
                continue
            groups.append(group_f)
            labels.append(group_y)
            group_questions.append(question)
            if q_index % 50 == 0 or q_index == len(questions):
                per = (time.perf_counter() - features_started) / q_index
                logger.info(
                    "Features: %d/%d câu (%.0fs, còn ~%.0fs)",
                    q_index, len(questions), time.perf_counter() - features_started,
                    per * (len(questions) - q_index),
                )
        import joblib

        joblib.dump(
            {
                "groups": groups,
                "labels": labels,
                "group_questions": group_questions,
                "skipped": skipped,
                "outside_questions": outside_questions,
                "n_features": len(feature_names(args.cross_variant)),
            },
            cache_path,
        )
        logger.info("Đã ghi feature cache: %s", cache_path.name)

    n_docs = sum(len(g) for g in groups)
    logger.info("%d câu train (%d docs), bỏ %d câu (gold ngoài candidates / thiếu doc)",
                len(groups), n_docs, skipped)

    flat_x = np.vstack([np.asarray(g, dtype=np.float32) for g in groups])
    flat_y = np.asarray([y for g in labels for y in g], dtype=np.int32)
    group_sizes = np.asarray([len(g) for g in groups], dtype=np.int32)
    group_starts = np.concatenate([[0], np.cumsum(group_sizes)[:-1]])

    params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 20,
        "verbosity": -1,
        "seed": require_seed(config),
    }

    def train_ranker(x: np.ndarray, y: np.ndarray, group: np.ndarray) -> lgb.Booster:
        # feature_name PHẢI qua constructor của Dataset — truyền qua params chỉ
        # sinh UserWarning "will be ignored" và model file mất tên feature.
        dataset = lgb.Dataset(x, label=y, group=group,
                              feature_name=unique_feature_names(args.cross_variant))
        return lgb.train(params, dataset, num_boost_round=200, callbacks=[lgb.log_evaluation(0)])

    rng = np.random.default_rng(2026)
    qids = [q.question_id for q in group_questions]
    fold_of = {qid: i % args.folds for i, qid in enumerate(rng.permutation(qids))}

    baseline_recalls: list[float] = []
    ltr_recalls: list[float] = []
    rescued: list[str] = []
    lost: list[str] = []
    oof_records: dict[str, dict] = {}
    buckets = {"outside_candidates": 0, "rank_6_20": 0, "rank_21_40": 0}

    for fold in range(args.folds):
        train_pos = [i for i, q in enumerate(group_questions) if fold_of[q.question_id] != fold]
        test_pos = [i for i, q in enumerate(group_questions) if fold_of[q.question_id] == fold]
        tr_groups = group_sizes[train_pos]
        tr_start = group_starts[train_pos]
        tr_idx = np.concatenate(
            [np.arange(s, s + n) for s, n in zip(tr_start, tr_groups)]
        )

        ranker = train_ranker(flat_x[tr_idx], flat_y[tr_idx], tr_groups)

        logger.info("Fold %d/%d train xong (%d câu train, %d câu test)",
                    fold + 1, args.folds, len(train_pos), len(test_pos))

        for i in test_pos:
            question = group_questions[i]
            rows = rankings[question.question_id]
            docs = [r["document_id"] for r in rows]
            relevant = set(question.positive_document_ids)
            baseline_recalls.append(recall_at_k(docs, relevant))
            scores = ranker.predict(
                flat_x[group_starts[i]:group_starts[i] + group_sizes[i]]
            )
            order = [docs[j] for j in np.argsort(-scores)]
            ltr_recalls.append(recall_at_k(order, relevant))
            if ltr_recalls[-1] > baseline_recalls[-1]:
                rescued.append(question.question_id)
            elif ltr_recalls[-1] < baseline_recalls[-1]:
                lost.append(question.question_id)

            # Bản đồ miss honest: gold xa nhất trong OOF order quyết định bucket
            gold_oof_ranks = [pos + 1 for pos, d in enumerate(order) if d in relevant]
            gold_dump_ranks = [pos + 1 for pos, d in enumerate(docs) if d in relevant]
            max_gold = max(gold_oof_ranks) if gold_oof_ranks else 0
            if max_gold > 5:
                bucket = "rank_6_20" if max_gold <= 20 else "rank_21_40"
                buckets[bucket] += 1
            else:
                bucket = None
            oof_records[question.question_id] = {
                "oof_order_top20": order[:20],
                "gold_oof_ranks": gold_oof_ranks,
                "gold_dump_ranks": gold_dump_ranks,
                "bucket": bucket,
            }

    base = float(np.mean(baseline_recalls))
    ltr_recall = float(np.mean(ltr_recalls))
    gain = ltr_recall - base
    logger.info("recall@5 baseline = %.4f", base)
    logger.info("recall@5 LTR-OOF  = %.4f", ltr_recall)
    logger.info("GAIN ròng = %+.4f (rescued %d / lost %d)", gain, len(rescued), len(lost))
    # OOF-honest (fix 13/09): means trên chỉ tính subset bỏ câu skipped
    # (gold ngoài candidates) → phồng tuyệt đối. Skipped = recall 0 cho cả
    # baseline lẫn LTR (gold ngoài top-40, top-5 không thể trúng).
    n_full = len(questions)
    n_eval = len(group_questions)
    n_skipped = n_full - n_eval
    assert n_skipped == skipped, f"skipped={skipped} != full-eval={n_full}-{n_eval}"
    honest_base = (float(sum(baseline_recalls)) + 0.0 * n_skipped) / n_full
    honest_ltr = (float(sum(ltr_recalls)) + 0.0 * n_skipped) / n_full
    honest_gain = honest_ltr - honest_base
    logger.info("recall@5 baseline (honest full-%d) = %.4f", n_full, honest_base)
    logger.info("recall@5 LTR-OOF  (honest full-%d) = %.4f", n_full, honest_ltr)
    logger.info("GAIN honest = %+.4f (subset %d câu, bỏ %d câu outside)",
                honest_gain, n_eval, n_skipped)
    verdict = "ĐẠT — tích hợp inference" if honest_gain >= 0.003 else "KHÔNG ĐẠT — ghi nhận, sang lever kế"
    logger.info("Gate +0.3 (honest): %s", verdict)
    logger.info("rescued: %s", rescued)
    logger.info("lost: %s", lost)

    # Bản đồ miss honest (OOF) — thay số in-sample leaky 0.9723 từ audit kernel
    buckets["outside_candidates"] = len(outside_questions)
    total_miss = sum(buckets.values())
    logger.info("Miss map OOF (honest): %d/%d câu miss → %s",
                total_miss, len(questions), buckets)
    # Câu skipped (gold ngoài candidates) cũng vào map để downstream thấy
    # đủ 500 câu — schema giữ nguyên, đọc defensively (.get/or-fallback).
    for qid in outside_questions:
        if qid not in oof_records:
            oof_records[qid] = {
                "oof_order_top20": [],
                "gold_oof_ranks": [],
                "gold_dump_ranks": [],
                "bucket": "outside_candidates",
            }
    out_orders = ROOT / args.oof_out
    out_orders.parent.mkdir(parents=True, exist_ok=True)
    out_orders.write_text(
        json.dumps(
            {
                "oof_recall_at_5": round(ltr_recall, 4),
                "baseline_recall_at_5": round(base, 4),
                "oof_recall_at_5_honest": round(honest_ltr, 4),
                "baseline_recall_at_5_honest": round(honest_base, 4),
                "n_eval_questions": n_eval,
                "n_skipped_questions": n_skipped,
                "miss_buckets": buckets,
                "questions": oof_records,
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    logger.info("Đã ghi %s (%d câu)", out_orders, len(oof_records))

    # Model FINAL — train trên toàn bộ câu (dùng hết label) cho tầng inference.
    save_path = ROOT / args.save_model
    save_path.parent.mkdir(parents=True, exist_ok=True)
    final_ranker = train_ranker(flat_x, flat_y, group_sizes)
    final_ranker.save_model(str(save_path))
    logger.info("Đã save model final → %s (%.1f KB)", save_path,
                save_path.stat().st_size / 1024)
    importance = sorted(
        zip(feature_names(args.cross_variant), final_ranker.feature_importance()),
        key=lambda x: -x[1],
    )[:10]
    logger.info("Top-10 feature importance: %s",
                {name: int(value) for name, value in importance})


def pair_features_local(query: str, document, lexical_score: float) -> list[float]:
    # Import muộn — giữ module import nhẹ và nhất quán với inference (ltr.py).
    from legal.retrieval.rerank import pair_features

    return [float(v) for v in pair_features(query, document, lexical_score)]


if __name__ == "__main__":
    main()

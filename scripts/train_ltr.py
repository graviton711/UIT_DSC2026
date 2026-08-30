"""LTR combiner — LightGBM xếp lại top-40 candidates từ 6 scores + features cấu trúc.

Chạy trên KERNEL CPU (step `train-ltr`):
    python scripts/train_ltr.py --save-model artifacts/ltr_rerank.txt

Input:
    artifacts/rankings_dev_full.json  — dump từ step `dump-rankings-dev` (mount out-rankings)
    data/legalir/dev_500.json         — labels
    documents                         — theo config ir_baseline.yaml (cho pair_features)

Đánh giá: OOF 5-fold (mỗi câu được xếp bởi model KHÔNG thấy nó) → recall@5
paired vs thứ tự gốc của dump. Gate: +0.3 ròng mới tích hợp inference.
--save-model: train thêm model FINAL trên toàn bộ 500 câu (dùng hết label)
→ file booster cho tầng inference (config `reranker.ltr_model`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from legal.retrieval.rerank import FEATURE_NAMES as PAIR_FEATURE_NAMES  # noqa: E402
from legal.utils.config import load_config, project_path  # noqa: E402
from legal.utils.data import load_documents, load_questions  # noqa: E402
from legal.utils.logging import get_logger, setup_logging  # noqa: E402

SCORE_KEYS = ("score", "lexical_score", "dense_score", "reference_score",
              "metadata_score", "reranker_score")
FEATURE_NAMES = list(SCORE_KEYS) + list(PAIR_FEATURE_NAMES)


def recall_at_k(order_ids: list[str], relevant: set[str], k: int = 5) -> float:
    hits = sum(1 for doc_id in order_ids[:k] if doc_id in relevant)
    return hits / len(relevant) if relevant else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rankings", default="artifacts/rankings_dev_full.json")
    parser.add_argument("--questions", default="data/legalir/dev_500.json")
    parser.add_argument("--config", default="configs/ir_baseline.yaml")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--save-model", default="artifacts/ltr_rerank.txt",
                        help="Đường dẫn booster final (train trên toàn bộ câu)")
    args = parser.parse_args()

    setup_logging()
    logger = get_logger("ltr")

    try:
        import lightgbm as lgb
    except ImportError:
        logger.error("Thiếu lightgbm — đã có trong install_deps của runtime")
        sys.exit(1)

    rankings = json.loads((ROOT / args.rankings).read_text(encoding="utf-8"))
    questions = load_questions(ROOT / args.questions, require_labels=True)
    config = load_config(ROOT / args.config, [])
    documents = load_documents(project_path(config, config["data"]["documents"]))
    documents_by_id = {d.document_id: d for d in documents}

    groups: list[list[list[float]]] = []
    labels: list[list[int]] = []
    group_questions: list = []
    skipped = 0
    for question in questions:
        rows = rankings.get(question.question_id)
        if not rows:
            skipped += 1
            continue
        relevant = set(question.positive_document_ids)
        group_f, group_y = [], []
        for row in rows:
            document = documents_by_id.get(row["document_id"])
            if document is None:
                continue
            feats = [float(row.get(key) or 0.0) for key in SCORE_KEYS]
            feats.extend(float(v) for v in pair_features_local(
                question.text, document, float(row.get("lexical_score") or 0.0)))
            group_f.append(feats)
            group_y.append(1 if row["document_id"] in relevant else 0)
        if not any(group_y):
            skipped += 1  # lambdarank cần ≥1 positive trong group
            continue
        groups.append(group_f)
        labels.append(group_y)
        group_questions.append(question)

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
        "seed": 2026,
    }

    def train_ranker(x: np.ndarray, y: np.ndarray, group: np.ndarray) -> "lgb.Booster":
        # feature_name PHẢI qua constructor của Dataset — truyền qua params chỉ
        # sinh UserWarning "will be ignored" và model file mất tên feature.
        dataset = lgb.Dataset(x, label=y, group=group, feature_name=FEATURE_NAMES)
        return lgb.train(params, dataset, num_boost_round=200, callbacks=[lgb.log_evaluation(0)])

    rng = np.random.default_rng(2026)
    qids = [q.question_id for q in group_questions]
    fold_of = {qid: i % args.folds for i, qid in enumerate(rng.permutation(qids))}

    baseline_recalls: list[float] = []
    ltr_recalls: list[float] = []
    rescued: list[str] = []
    lost: list[str] = []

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

    base = float(np.mean(baseline_recalls))
    ltr = float(np.mean(ltr_recalls))
    gain = ltr - base
    logger.info("recall@5 baseline = %.4f", base)
    logger.info("recall@5 LTR-OOF  = %.4f", ltr)
    logger.info("GAIN ròng = %+.4f (rescued %d / lost %d)", gain, len(rescued), len(lost))
    verdict = "ĐẠT — tích hợp inference" if gain >= 0.003 else "KHÔNG ĐẠT — ghi nhận, sang lever kế"
    logger.info("Gate +0.3: %s", verdict)
    logger.info("rescued: %s", rescued)
    logger.info("lost: %s", lost)

    # Model FINAL — train trên toàn bộ câu (dùng hết label) cho tầng inference.
    save_path = ROOT / args.save_model
    save_path.parent.mkdir(parents=True, exist_ok=True)
    final_ranker = train_ranker(flat_x, flat_y, group_sizes)
    final_ranker.save_model(str(save_path))
    logger.info("Đã save model final → %s (%.1f KB)", save_path,
                save_path.stat().st_size / 1024)
    importance = sorted(
        zip(FEATURE_NAMES, final_ranker.feature_importance()), key=lambda x: -x[1]
    )[:10]
    logger.info("Top-10 feature importance: %s",
                {name: int(value) for name, value in importance})


def pair_features_local(query: str, document, lexical_score: float) -> list[float]:
    # Import muộn — giữ module import nhẹ và nhất quán với inference (ltr.py).
    from legal.retrieval.rerank import pair_features

    return [float(v) for v in pair_features(query, document, lexical_score)]


if __name__ == "__main__":
    main()

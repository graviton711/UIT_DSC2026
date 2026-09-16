"""Tune LTR one-shot — random search hyperparams + adopt gate + final.

Đợt mạnh nhất một lần (quyết định 14/09): search 60 trials trên OOF-honest,
adopt khi best ≥ baseline + gate và lost không tăng, rồi retrain full-data.
Fail gate → giữ booster cũ (chỉ ghi tune report).

Không gian search (seed 2026, deterministic):
    objective {lambdarank, rank_xendcg} — A/B trực tiếp (backing EDM top-private
        DRiLL dùng rank_xendcg stage-2; lambdarank là incumbent)
    num_boost_round {100, 200, 400, 800} — 200 hiện tại chưa từng search
    learning_rate log-uniform 0.01–0.2
    num_leaves {15, 31, 63, 127} — OOF tự loại nếu overfit
    min_data_in_leaf {10, 20, 50, 100}
    feature_fraction {0.6, 0.8, 1.0}
    lambda_l2 {0, 1, 10}
    bagging {off, 0.8/freq 1}
Trial 0 = params incumbent hiện tại (anchor so sánh + self-check harness).

Fold split GIỮ NGUYÊN seed/permutation của train_ltr.py → mọi trial so được
với nhau và với incumbent. Feature cache SHARE với train_ltr (cùng công thức
digest) nên kernel tune sau train-ltr được cache hit.

Chống overfit (500 câu + 60 trials):
    - objective chọn = OOF-honest full-500 (không subset-mean)
    - tie-break: lost ít hơn → rounds ít hơn
    - gate adopt: best_honest ≥ baseline + --adopt-gain (mặc định 0.003)
      VÀ best_lost ≤ --max-lost (mặc định 6 = incumbent)
    - best-trên-OOF lạc quan (selection bias) — log spread best/median để đọc,
      confirmation cuối bằng public submit.

Outputs (artifacts/):
    ltr_tune_report.json          — LUÔN ghi (bảng trials + verdict)
    ltr_tune_best.json            — chỉ khi adopt (params best)
    ltr_rerank_cross_fullv3.txt   — chỉ khi adopt (full-data retrain, drop-in)
    ltr_ensemble_fullv3/fold{i}.txt — chỉ khi adopt (5 fold-models của trial
        best, cho ensemble inference bước sau; dormant ở đợt này)
    ltr_oof_orders.json           — chỉ khi adopt (OOF của trial best, cùng
        schema train_ltr để downstream tương thích)

Chạy trên KERNEL CPU (step `train-ltr-tune`):
    tune-ltr --config configs/production.yaml --trials 60
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_ltr as base

from legal.retrieval.ltr import (
    cross_candidate_block,
    feature_names,
    unique_feature_names,
)
from legal.utils.config import load_config, project_path, require_seed
from legal.utils.data import load_documents, load_questions
from legal.utils.logging import get_logger, setup_logging

INCUMBENT = {
    "objective": "lambdarank",
    "num_boost_round": 200,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 20,
    "feature_fraction": 1.0,
    "lambda_l2": 0.0,
    "bagging_fraction": 1.0,
    "bagging_freq": 0,
}

BASE_PARAMS = {
    "metric": "ndcg",
    "verbosity": -1,
}


def sample_trial(rng: np.random.Generator, index: int) -> dict:
    """Trial 0 = incumbent anchor; còn lại random (objective xen kẽ 50/50)."""
    if index == 0:
        return dict(INCUMBENT)
    bagging = rng.random() < 0.5
    return {
        "objective": "rank_xendcg" if index % 2 == 1 else "lambdarank",
        "num_boost_round": int(rng.choice([100, 200, 400, 800])),
        "learning_rate": float(10 ** rng.uniform(-2.0, -0.7)),
        "num_leaves": int(rng.choice([15, 31, 63, 127])),
        "min_data_in_leaf": int(rng.choice([10, 20, 50, 100])),
        "feature_fraction": float(rng.choice([0.6, 0.8, 1.0])),
        "lambda_l2": float(rng.choice([0.0, 1.0, 10.0])),
        "bagging_fraction": 0.8 if bagging else 1.0,
        "bagging_freq": 1 if bagging else 0,
    }


def to_lgb_params(trial: dict, seed: int) -> dict:
    params = dict(BASE_PARAMS)
    params["seed"] = seed
    params.update(
        {
            "objective": trial["objective"],
            "learning_rate": trial["learning_rate"],
            "num_leaves": trial["num_leaves"],
            "min_data_in_leaf": trial["min_data_in_leaf"],
            "feature_fraction": trial["feature_fraction"],
            "lambda_l2": trial["lambda_l2"],
            "bagging_fraction": trial["bagging_fraction"],
            "bagging_freq": trial["bagging_freq"],
        }
    )
    return params


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rankings")
    parser.add_argument("--questions")
    parser.add_argument("--config", default="configs/production.yaml")
    parser.add_argument("--folds", type=int)
    parser.add_argument("--cross-variant", choices=sorted(base.CROSS_VARIANTS))
    parser.add_argument("--trials", type=int, default=60)
    parser.add_argument("--adopt-gain", type=float, default=0.003)
    parser.add_argument("--max-lost", type=int, default=6)
    parser.add_argument("--baseline-honest", type=float, default=0.9287)
    parser.add_argument("--save-model")
    parser.add_argument("--oof-out")
    parser.add_argument("--folds-dir")
    parser.add_argument("--report")
    parser.add_argument("--params-out")
    parser.add_argument("--no-feature-cache", action="store_true")
    args = parser.parse_args()

    setup_logging()
    logger = get_logger("ltr-tune")

    try:
        import lightgbm as lgb
    except ImportError:
        logger.error("Thiếu lightgbm — đã có trong install_deps của runtime")
        sys.exit(1)

    config = load_config(ROOT / args.config, [])
    ltr_config: dict = config.get("ltr", {}) or {}

    def resolve(flag_value, config_key: str, default):
        if flag_value is not None:
            return flag_value
        return ltr_config.get(config_key, default)

    args.rankings = resolve(args.rankings, "rankings", "artifacts/rankings_dev_full.json")
    args.questions = resolve(
        args.questions, "questions",
        config.get("data", {}).get("dev_questions", "data/legalir/dev_500.json"),
    )
    args.folds = resolve(args.folds, "folds", 5)
    args.cross_variant = resolve(args.cross_variant, "cross_variant", "v3")
    args.save_model = resolve(args.save_model, "save_model", "artifacts/ltr_rerank_cross_fullv3.txt")
    args.oof_out = resolve(args.oof_out, "oof_out", "artifacts/ltr_oof_orders.json")
    folds_dir = ROOT / str(resolve(args.folds_dir, "folds_dir", "artifacts/ltr_ensemble_fullv3"))
    report_path = ROOT / str(resolve(args.report, "tune_report", "artifacts/ltr_tune_report.json"))
    params_path = ROOT / str(resolve(args.params_out, "tune_params", "artifacts/ltr_tune_best.json"))

    rankings = json.loads((ROOT / args.rankings).read_text(encoding="utf-8"))
    questions = load_questions(ROOT / args.questions, require_labels=True)
    documents = load_documents(project_path(config, config["data"]["documents"]))
    documents_by_id = {d.document_id: d for d in documents}

    # ---- Features (cùng công thức cache với train_ltr → share cache) ----
    import hashlib

    import joblib

    dump_digest = hashlib.sha256((ROOT / args.rankings).read_bytes()).hexdigest()[:16]
    labels_digest = hashlib.sha256(
        json.dumps({q.question_id: sorted(q.positive_document_ids) for q in questions},
                   sort_keys=True).encode("utf-8")
    ).hexdigest()[:12]
    feature_version = base.variant_feature_version(args.cross_variant)
    cache_path = (
        ROOT / "artifacts" /
        f"ltr_features_{feature_version}_{dump_digest}_{labels_digest}.pkl"
    )
    groups: list = []
    labels: list = []
    group_questions: list = []
    skipped = 0
    outside_questions: list[str] = []
    if cache_path.exists() and not args.no_feature_cache:
        cached = joblib.load(cache_path)
        if cached.get("n_features") != len(feature_names(args.cross_variant)):
            logger.warning("Cache stale — rebuild")
        else:
            groups = cached["groups"]
            labels = cached["labels"]
            group_questions = cached["group_questions"]
            skipped = cached["skipped"]
            outside_questions = cached["outside_questions"]
            logger.info("Feature cache hit: %s (%d câu)", cache_path.name, len(groups))
    if not groups:
        for q_index, question in enumerate(questions, start=1):
            rows = rankings.get(question.question_id)
            if not rows:
                skipped += 1
                outside_questions.append(question.question_id)
                continue
            relevant = set(question.positive_document_ids)
            rows_in = [(row, documents_by_id[row["document_id"]])
                       for row in rows if row["document_id"] in documents_by_id]
            cross_block = cross_candidate_block(
                [doc for _, doc in rows_in], variant=args.cross_variant
            )
            group_f, group_y = [], []
            for pos, (row, document) in enumerate(rows_in):
                feats = [float(row.get(key) or 0.0) for key in base.SCORE_KEYS]
                feats.extend(float(v) for v in base.pair_features_local(
                    question.text, document, float(row.get("lexical_score") or 0.0)))
                feats.extend(float(v) for v in cross_block[pos])
                group_f.append(feats)
                group_y.append(1 if row["document_id"] in relevant else 0)
            if not any(group_y):
                skipped += 1
                outside_questions.append(question.question_id)
                continue
            groups.append(group_f)
            labels.append(group_y)
            group_questions.append(question)
        joblib.dump(
            {"groups": groups, "labels": labels, "group_questions": group_questions,
             "skipped": skipped, "outside_questions": outside_questions,
             "n_features": len(feature_names(args.cross_variant))},
            cache_path,
        )
        logger.info("Đã ghi feature cache: %s", cache_path.name)

    flat_x = np.vstack([np.asarray(g, dtype=np.float32) for g in groups])
    flat_y = np.asarray([y for g in labels for y in g], dtype=np.int32)
    group_sizes = np.asarray([len(g) for g in groups], dtype=np.int32)
    group_starts = np.concatenate([[0], np.cumsum(group_sizes)[:-1]])
    feat_names = unique_feature_names(args.cross_variant)
    logger.info("%d câu train, variant %s (%d features)",
                len(groups), args.cross_variant, len(feat_names))

    # ---- Fold split GIỮ NGUYÊN train_ltr (seed/permutation) ----
    rng = np.random.default_rng(2026)
    qids = [q.question_id for q in group_questions]
    fold_of = {qid: i % args.folds for i, qid in enumerate(rng.permutation(qids))}

    def eval_trial(lgb_params: dict, rounds: int, keep_models: bool = False):
        """OOF 1 trial: returns (honest, lost, rescued_n, oof_recalls, orders, models)."""
        oof_recalls: list[float] = []
        base_recalls: list[float] = []
        rescued: list[str] = []
        lost: list[str] = []
        orders: dict[str, dict] = {}
        models: list = []
        for fold in range(args.folds):
            train_pos = [i for i, q in enumerate(group_questions) if fold_of[q.question_id] != fold]
            test_pos = [i for i, q in enumerate(group_questions) if fold_of[q.question_id] == fold]
            tr_groups = group_sizes[train_pos]
            tr_start = group_starts[train_pos]
            tr_idx = np.concatenate(
                [np.arange(s, s + n) for s, n in zip(tr_start, tr_groups)]
            )
            dataset = lgb.Dataset(flat_x[tr_idx], label=flat_y[tr_idx],
                                  group=tr_groups, feature_name=feat_names)
            ranker = lgb.train(lgb_params, dataset, num_boost_round=rounds,
                               callbacks=[lgb.log_evaluation(0)])
            if keep_models:
                models.append(ranker)
            for i in test_pos:
                question = group_questions[i]
                rows = rankings[question.question_id]
                docs = [r["document_id"] for r in rows]
                relevant = set(question.positive_document_ids)
                base_recalls.append(base.recall_at_k(docs, relevant))
                scores = ranker.predict(
                    flat_x[group_starts[i]:group_starts[i] + group_sizes[i]])
                order = [docs[j] for j in np.argsort(-scores)]
                rec = base.recall_at_k(order, relevant)
                oof_recalls.append(rec)
                if rec > base_recalls[-1]:
                    rescued.append(question.question_id)
                elif rec < base_recalls[-1]:
                    lost.append(question.question_id)
                orders[question.question_id] = {"order": order, "rec": rec,
                                                "base": base_recalls[-1]}
        n_full = len(questions)
        honest = float(sum(oof_recalls)) / n_full  # skipped = 0 cho cả 2 phía
        return honest, lost, rescued, oof_recalls, orders, models

    # Seed duy nhất từ config (fix 14/09 — không default câm ở 3 nơi).
    lgb_seed = require_seed(config)

    # ---- Search ----
    trial_rng = np.random.default_rng(2026)
    table: list[dict] = []
    best: dict | None = None
    tmp_dir = ROOT / "artifacts" / ".tune_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    search_started = time.perf_counter()
    for t in range(args.trials):
        trial = sample_trial(trial_rng, t)
        honest, lost, rescued, _, orders, models = eval_trial(
            to_lgb_params(trial, lgb_seed), trial["num_boost_round"], keep_models=True)
        row = {"t": t, "objective": trial["objective"],
               "rounds": trial["num_boost_round"],
               "lr": round(trial["learning_rate"], 4),
               "leaves": trial["num_leaves"], "min_data": trial["min_data_in_leaf"],
               "feat_frac": trial["feature_fraction"], "l2": trial["lambda_l2"],
               "bag": trial["bagging_freq"],
               "honest": round(honest, 4), "lost": len(lost),
               "rescued": len(rescued)}
        table.append(row)
        logger.info("trial %d/%d obj=%s R%d lr=%s leaves=%d honest=%.4f lost=%d rescued=%d",
                    t + 1, args.trials, trial["objective"], trial["num_boost_round"],
                    row["lr"], trial["num_leaves"], honest, len(lost), len(rescued))
        key = (round(honest, 6), -len(lost), -trial["num_boost_round"])
        if best is None or key > best["key"]:
            best = {"key": key, "trial": trial, "row": row, "honest": honest,
                    "lost": lost, "rescued": rescued, "orders": orders}
            for i, m in enumerate(models):
                m.save_model(str(tmp_dir / f"fold{i}.txt"))
    assert best is not None
    honests = [r["honest"] for r in table]
    logger.info("Search xong %.0fs — best %.4f / median %.4f / incumbent(t0) %.4f",
                time.perf_counter() - search_started, best["honest"],
                float(np.median(honests)), table[0]["honest"])
    if abs(table[0]["honest"] - args.baseline_honest) > 0.003:
        logger.warning("Trial-0 (%.4f) lệch baseline --baseline-honest (%.4f) > 0.003 — "
                       "harness hoặc dump đã drift, đọc kỹ trước khi adopt",
                       table[0]["honest"], args.baseline_honest)

    # ---- Adopt gate ----
    adopted = (best["honest"] >= args.baseline_honest + args.adopt_gain
               and len(best["lost"]) <= args.max_lost)
    logger.info("Gate adopt (≥%.4f & lost≤%d): %s",
                args.baseline_honest + args.adopt_gain, args.max_lost,
                "ADOPT" if adopted else "GIỮ BOOSTER CŨ")
    if adopted:
        save_path = ROOT / args.save_model
        save_path.parent.mkdir(parents=True, exist_ok=True)
        full_dataset = lgb.Dataset(flat_x, label=flat_y, group=group_sizes,
                                   feature_name=feat_names)
        final_ranker = lgb.train(to_lgb_params(best["trial"], lgb_seed), full_dataset,
                                 num_boost_round=best["trial"]["num_boost_round"],
                                 callbacks=[lgb.log_evaluation(0)])
        final_ranker.save_model(str(save_path))
        if folds_dir.exists():
            shutil.rmtree(folds_dir)
        folds_dir.mkdir(parents=True)
        for i in range(args.folds):
            shutil.move(str(tmp_dir / f"fold{i}.txt"), str(folds_dir / f"fold{i}.txt"))
        params_path.parent.mkdir(parents=True, exist_ok=True)
        params_path.write_text(json.dumps(best["trial"], indent=1), encoding="utf-8")
        logger.info("Đã adopt — booster %s + %d fold models", save_path.name, args.folds)
    else:
        logger.info("Không adopt — booster/folds cũ giữ nguyên")
    # OOF orders của best trial LUÔN ghi (kể cả fail gate) — cùng schema
    # train_ltr để downstream tương thích, và để dataset không bao giờ khuyết
    # oof (bài học 14/09: file chỉ tồn tại khi step ghi lại sẽ bị push làm rơi).
    buckets = {"outside_candidates": 0, "rank_6_20": 0, "rank_21_40": 0}
    oof_records: dict[str, dict] = {}
    for qid, info in best["orders"].items():
        question = next(q for q in group_questions if q.question_id == qid)
        relevant = set(question.positive_document_ids)
        docs = [r["document_id"] for r in rankings[qid]]
        gold_oof = [p + 1 for p, d in enumerate(info["order"]) if d in relevant]
        gold_dump = [p + 1 for p, d in enumerate(docs) if d in relevant]
        max_gold = max(gold_oof) if gold_oof else 0
        bucket = ("rank_6_20" if max_gold <= 20 else "rank_21_40") if max_gold > 5 else None
        if bucket:
            buckets[bucket] += 1
        oof_records[qid] = {"oof_order_top20": info["order"][:20],
                            "gold_oof_ranks": gold_oof,
                            "gold_dump_ranks": gold_dump, "bucket": bucket}
    buckets["outside_candidates"] = len(outside_questions)
    for qid in outside_questions:
        if qid not in oof_records:
            oof_records[qid] = {"oof_order_top20": [], "gold_oof_ranks": [],
                                "gold_dump_ranks": [], "bucket": "outside_candidates"}
    (ROOT / args.oof_out).write_text(json.dumps({
        "oof_recall_at_5": round(float(np.mean(
            [info["rec"] for info in best["orders"].values()])), 4),
        "baseline_recall_at_5": round(float(np.mean(
            [info["base"] for info in best["orders"].values()])), 4),
        "oof_recall_at_5_honest": round(best["honest"], 4),
        "baseline_recall_at_5_honest": round(
            float(sum(info["base"] for info in best["orders"].values())) / len(questions), 4),
        "n_eval_questions": len(group_questions),
        "n_skipped_questions": len(questions) - len(group_questions),
        "miss_buckets": buckets, "questions": oof_records,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    logger.info("Đã ghi oof orders (best trial, adopted=%s)", adopted)
    shutil.rmtree(tmp_dir, ignore_errors=True)

    report_path.write_text(json.dumps({
        "baseline_honest_arg": args.baseline_honest,
        "incumbent_trial0_honest": table[0]["honest"],
        "best": best["row"], "best_lost_qids": best["lost"],
        "adopted": adopted,
        "adopt_gate": {"min_honest": round(args.baseline_honest + args.adopt_gain, 4),
                       "max_lost": args.max_lost},
        "spread": {"median": round(float(np.median(honests)), 4),
                   "min": round(min(honests), 4)},
        "trials": table,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    logger.info("Đã ghi %s (adopted=%s)", report_path.name, adopted)


if __name__ == "__main__":
    main()

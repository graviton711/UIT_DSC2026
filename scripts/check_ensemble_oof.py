"""Kiểm chứng ensemble song song (không đụng predict/kernel khác).

2 việc trong 1 job CPU (~15-20'), push None (chỉ đọc dump + folds, không
ghi đè dataset):

1. REPEATED-CV (số honest, quyết định flip): train lại đúng best params
   (đọc từ ltr_tune_best.json — single source of truth) trên 5-fold với
   seeds MỚI (--seeds, mặc định 4 seeds). Mỗi câu dev có K OOF predictions
   (mỗi cái từ model chưa từng thấy nó) → mean → recall honest → so với
   single-best. Kèm self-check seed 2026 (phải ≈ số tune đã báo).
2. FOLD-AGREEMENT (sanity, KHÔNG phải số performance): nạp đúng 5 folds
   đã ship (ltr_ensemble_fullv3/), đo correlation + rank-shift vs booster
   full-data. In-sample nên bias — chỉ để bắt fold lạc bầy, không để báo số.

Gate flip (đọc ở log): ensemble-mean ≥ single + 0.002.

Chạy sau khi clear-state (không tranh tracking với job khác), step
`check-ensemble-oof` trong kaggle_cli.py STEPS.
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rankings")
    parser.add_argument("--questions")
    parser.add_argument("--config", default="configs/production.yaml")
    parser.add_argument("--folds", type=int)
    parser.add_argument("--cross-variant", choices=sorted(base.CROSS_VARIANTS))
    parser.add_argument("--best-params",
                        help="JSON params thắng của tune (mặc định artifacts/ltr_tune_best.json)")
    parser.add_argument("--seeds", default="7,42,99,1234",
                        help="Seeds mới cho repeated-CV (khác 2026 của tune)")
    parser.add_argument("--folds-dir")
    parser.add_argument("--full-model")
    parser.add_argument("--report")
    parser.add_argument("--no-feature-cache", action="store_true")
    args = parser.parse_args()

    setup_logging()
    logger = get_logger("ltr-check")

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
    best_params_path = ROOT / resolve(
        args.best_params, "tune_params", "artifacts/ltr_tune_best.json")
    if not best_params_path.is_file():
        logger.error("Thiếu %s — chạy train-ltr-tune (adopt) trước", best_params_path)
        sys.exit(2)
    best = json.loads(best_params_path.read_text(encoding="utf-8"))
    seeds = [int(s) for s in str(args.seeds).split(",") if s.strip()]
    if 2026 in seeds:
        logger.error("--seeds chứa 2026 (trùng folds tune) — đổi seeds khác")
        sys.exit(2)
    folds_dir = ROOT / resolve(args.folds_dir, "folds_dir", "artifacts/ltr_ensemble_fullv3")
    full_model_path = ROOT / resolve(
        args.full_model, "save_model", "artifacts/ltr_rerank_cross_fullv3.txt")
    report_path = ROOT / resolve(
        args.report, "check_report", "artifacts/ensemble_check_report.json")
    seed = require_seed(config)

    lgb_params = {
        "metric": "ndcg", "verbosity": -1, "seed": seed,
        "objective": best["objective"],
        "learning_rate": best["learning_rate"],
        "num_leaves": best["num_leaves"],
        "min_data_in_leaf": best["min_data_in_leaf"],
        "feature_fraction": best["feature_fraction"],
        "lambda_l2": best["lambda_l2"],
        "bagging_fraction": best["bagging_fraction"],
        "bagging_freq": best["bagging_freq"],
    }
    rounds = int(best["num_boost_round"])
    logger.info("Best params từ %s: %s", best_params_path.name, best)

    rankings = json.loads((ROOT / args.rankings).read_text(encoding="utf-8"))
    questions = load_questions(ROOT / args.questions, require_labels=True)
    documents = load_documents(project_path(config, config["data"]["documents"]))
    documents_by_id = {d.document_id: d for d in documents}

    # ---- Features (cùng công thức cache với train_ltr/tune_ltr) ----
    import hashlib

    import joblib

    dump_digest = hashlib.sha256((ROOT / args.rankings).read_bytes()).hexdigest()[:16]
    labels_digest = hashlib.sha256(
        json.dumps({q.question_id: sorted(q.positive_document_ids) for q in questions},
                   sort_keys=True).encode("utf-8")
    ).hexdigest()[:12]
    cache_path = (
        ROOT / "artifacts" /
        f"ltr_features_{base.variant_feature_version(args.cross_variant)}"
        f"_{dump_digest}_{labels_digest}.pkl"
    )
    groups: list = []
    labels: list = []
    group_questions: list = []
    if cache_path.exists() and not args.no_feature_cache:
        cached = joblib.load(cache_path)
        if cached.get("n_features") == len(feature_names(args.cross_variant)):
            groups = cached["groups"]
            labels = cached["labels"]
            group_questions = cached["group_questions"]
            logger.info("Feature cache hit: %s (%d câu)", cache_path.name, len(groups))
    if not groups:
        for question in questions:
            rows = rankings.get(question.question_id)
            if not rows:
                continue
            relevant = set(question.positive_document_ids)
            rows_in = [(row, documents_by_id[row["document_id"]])
                       for row in rows if row["document_id"] in documents_by_id]
            cross_block = cross_candidate_block(
                [doc for _, doc in rows_in], variant=args.cross_variant)
            group_f, group_y = [], []
            for pos, (row, document) in enumerate(rows_in):
                feats = [float(row.get(key) or 0.0) for key in base.SCORE_KEYS]
                feats.extend(float(v) for v in base.pair_features_local(
                    question.text, document, float(row.get("lexical_score") or 0.0)))
                feats.extend(float(v) for v in cross_block[pos])
                group_f.append(feats)
                group_y.append(1 if row["document_id"] in relevant else 0)
            if not any(group_y):
                continue
            groups.append(group_f)
            labels.append(group_y)
            group_questions.append(question)
        joblib.dump(
            {"groups": groups, "labels": labels, "group_questions": group_questions,
             "skipped": len(questions) - len(groups), "outside_questions": [],
             "n_features": len(feature_names(args.cross_variant))},
            cache_path,
        )
        logger.info("Đã build features: %d câu → %s", len(groups), cache_path.name)

    flat_x = np.vstack([np.asarray(g, dtype=np.float32) for g in groups])
    flat_y = np.asarray([y for g in labels for y in g], dtype=np.int32)
    group_sizes = np.asarray([len(g) for g in groups], dtype=np.int32)
    group_starts = np.concatenate([[0], np.cumsum(group_sizes)[:-1]])
    feat_names = unique_feature_names(args.cross_variant)
    n_full = len(questions)

    def oof_for_seed(split_seed: int):
        """OOF predictions/side cho 1 seed: {qid: (order, rec, base_rec)}."""
        rng = np.random.default_rng(split_seed)
        qids = [q.question_id for q in group_questions]
        fold_of = {qid: i % args.folds for i, qid in enumerate(rng.permutation(qids))}
        out: dict[str, tuple] = {}
        for fold in range(args.folds):
            train_pos = [i for i, q in enumerate(group_questions)
                         if fold_of[q.question_id] != fold]
            test_pos = [i for i, q in enumerate(group_questions)
                        if fold_of[q.question_id] == fold]
            tr_groups = group_sizes[train_pos]
            tr_start = group_starts[train_pos]
            tr_idx = np.concatenate(
                [np.arange(s, s + n) for s, n in zip(tr_start, tr_groups)])
            dataset = lgb.Dataset(flat_x[tr_idx], label=flat_y[tr_idx],
                                  group=tr_groups, feature_name=feat_names)
            ranker = lgb.train(lgb_params, dataset, num_boost_round=rounds,
                               callbacks=[lgb.log_evaluation(0)])
            for i in test_pos:
                question = group_questions[i]
                rows = rankings[question.question_id]
                docs = [r["document_id"] for r in rows]
                relevant = set(question.positive_document_ids)
                base_rec = base.recall_at_k(docs, relevant)
                scores = ranker.predict(
                    flat_x[group_starts[i]:group_starts[i] + group_sizes[i]])
                scores = np.asarray(scores, dtype=np.float32)
                order = [docs[j] for j in np.argsort(-scores)]
                out[question.question_id] = (scores, order,
                                             base.recall_at_k(order, relevant),
                                             base_rec)
        return out

    # Self-check seed 2026: phải ≈ số tune đã báo (không thì harness drift).
    ref = oof_for_seed(2026)
    ref_honest = float(sum(v[2] for v in ref.values())) / n_full
    logger.info("Self-check seed 2026: OOF-honest %.4f (tune báo best, so để đọc drift)",
                ref_honest)

    def minmax(vec: np.ndarray) -> np.ndarray:
        lo, hi = float(vec.min()), float(vec.max())
        return (vec - lo) / (hi - lo + 1e-12)

    # Repeated-CV ensemble ĐÚNG chuẩn (Burges 2011: mean ĐIỂM, không vote
    # hạng — RRF sinh ra cho hệ heterogeneous, folds corr ~0.96 không hợp):
    # mỗi câu có K vector điểm OOF (mỗi vector từ model chưa từng thấy nó).
    per_q: dict[str, list] = {q.question_id: [] for q in group_questions}
    for s in seeds:
        started = time.perf_counter()
        oof = oof_for_seed(s)
        for qid, (scores, _, _, _) in oof.items():
            per_q[qid].append(scores)
        logger.info("seed %d xong (%.0fs)", s, time.perf_counter() - started)

    def honest_of(rank_fn) -> float:
        recs = []
        for question in group_questions:
            relevant = set(question.positive_document_ids)
            docs = [r["document_id"] for r in rankings[question.question_id]]
            order = rank_fn(docs, per_q[question.question_id])
            recs.append(base.recall_at_k(order, relevant))
        return float(sum(recs)) / n_full

    def rank_mean(docs, vecs):
        mean = sum(vecs) / len(vecs)
        return [docs[j] for j in np.argsort(-mean, kind="stable")]

    def rank_norm_mean(docs, vecs):
        mean = sum(minmax(v) for v in vecs) / len(vecs)
        return [docs[j] for j in np.argsort(-mean, kind="stable")]

    arms = {
        "mean_scores": honest_of(rank_mean),
        "minmax_mean_scores": honest_of(rank_norm_mean),
    }
    single_ref = ref_honest
    best_arm = max(arms, key=lambda k: arms[k])
    best_ens = arms[best_arm]
    for name, value in arms.items():
        logger.info("Ensemble-%s (%d seeds) OOF-honest = %.4f vs single-seed2026 = %.4f",
                    name, len(seeds), value, single_ref)
    logger.info("Verdict ensemble (gate flip ≥ +0.002): %s",
                "FLIP" if best_ens >= single_ref + 0.002 else "GIỮ SINGLE")

    # Fold-agreement sanity trên đúng folds đã ship (IN-SAMPLE — chỉ bắt
    # fold lạc bầy, KHÔNG phải số performance).
    agreement: dict = {"note": "in-sample sanity only"}
    fold_files = sorted(folds_dir.glob("fold*.txt")) if folds_dir.is_dir() else []
    if len(fold_files) >= 2 and full_model_path.is_file():
        fold_models = [lgb.Booster(model_file=str(p)) for p in fold_files]
        full = lgb.Booster(model_file=str(full_model_path))
        corrs = []
        shifts = []
        for i in range(len(groups)):
            mat = flat_x[group_starts[i]:group_starts[i] + group_sizes[i]]
            preds = [m.predict(mat) for m in fold_models]
            full_pred = full.predict(mat)
            stacked = np.vstack(preds)
            c = np.corrcoef(stacked)
            corrs.append(float(c[np.triu_indices(len(preds), 1)].mean()))
            ens_rank = np.argsort(-stacked.mean(axis=0), kind="stable")[:5]
            full_rank = np.argsort(-full_pred, kind="stable")[:5]
            shifts.append(len(set(ens_rank) & set(full_rank)) / 5)
        agreement = {"n_folds": len(fold_models),
                     "mean_pairwise_corr": round(float(np.mean(corrs)), 4),
                     "min_pairwise_corr": round(float(np.min(corrs)), 4),
                     "mean_top5_overlap_ens_vs_full": round(float(np.mean(shifts)), 4)}
        logger.info("Fold-agreement (in-sample sanity): %s", agreement)
        if agreement["min_pairwise_corr"] < 0.5:
            logger.warning("Có fold corr < 0.5 — kiểm tra fold lạc bầy trước khi flip")
    else:
        logger.warning("Thiếu folds shipped (%d) hoặc full model — bỏ qua agreement",
                       len(fold_files))

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps({
        "seeds": seeds,
        "single_seed2026_honest": round(single_ref, 4),
        "arms": {k: round(v, 4) for k, v in arms.items()},
        "best_arm": best_arm,
        "verdict": "FLIP" if best_ens >= single_ref + 0.002 else "GIỮ SINGLE",
        "agreement": agreement,
        "best_params": best,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    logger.info("Đã ghi %s", report_path.name)


if __name__ == "__main__":
    main()

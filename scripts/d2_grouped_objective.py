"""Isolated D2 grouped-BCE versus grouped-LCE mini experiment.

The job consumes the frozen D1-C v40 pair and shadow manifests.  It never
mines candidates and never writes to the legacy D1-C artifact directory.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from legal.retrieval.rerank import TransformerReranker
from legal.training.d1_self_mining import score_candidate_manifest
from legal.training.grouped_reranker import (
    GROUPED_BCE,
    GROUPED_LCE,
    hash_group_order,
    load_locked_pair_groups,
    sha256_file,
    train_grouped_reranker,
)
from legal.utils.config import load_config
from legal.utils.logging import get_logger, setup_logging

logger = get_logger("d2-grouped-mini")

SEED = 2026
EXPECTED_GROUPS = 497
EXPECTED_STEPS = 249
EXPECTED_SHADOW_QUERIES = 256
OLD_BCE_RECALL_AT_5 = 0.8811848958333333
FROZEN_FILES = {
    "training_pairs_d1.jsonl": "d8b8bd6db6fef9575a31dc6e9d7c03d500e85fd16361b2fff2acf8e41be883ab",
    "candidate_manifest_shadow.json": "80d8326cbb1b2920e68aefcfd22d03c32a563ef0f2cb60370f690729e461e551",
    "scored_manifest_shadow_d1.json": "2af66d1595c523267d90335f314c13a58ce2e8681d3705ada3c46f0309cb6351",
    "local_metrics.json": "e7ad1482551d075e4f388ea094395bed203ce5d94809bc223966f359984cc72b",
    "run_manifest.json": "4f5aa3e1022dfaf42dbe247960b2cdfa8017fe381a60ffe36ff5e87c412b3d45",
}


def d2_output_root(run_id: str) -> Path:
    if not run_id or any(value in run_id for value in ("/", "\\", "..")):
        raise ValueError("D2 run_id không hợp lệ")
    return ROOT / "artifacts" / "challengers" / f"d2-grouped-lce-20260918-{run_id}"


def _validate_frozen_manifest_contract(
    candidate: dict[str, Any], old_scored: dict[str, Any]
) -> list[str]:
    """Validate fields at the layer that actually owns them.

    Candidate manifests predate reranker scoring and therefore intentionally
    do not carry ``retrieval_blend``.  That invariant belongs to the scored
    manifest and the production config.
    """

    candidate_ids = [str(row["query_id"]) for row in candidate.get("queries", [])]
    old_ids = [str(row["query_id"]) for row in old_scored.get("queries", [])]
    if len(candidate_ids) != EXPECTED_SHADOW_QUERIES or candidate_ids != old_ids:
        raise ValueError("D2 shadow candidate/old-BCE query population mismatch")
    if any(bool(row.get("dev_overlap", True)) for row in candidate["queries"]):
        raise ValueError("D2 frozen shadow manifest có dev overlap")
    if int(candidate.get("chunk_k", -1)) != 5:
        raise ValueError("D2 frozen candidate chunk_k drift")
    if int(old_scored.get("chunk_k", -1)) != 5:
        raise ValueError("D2 frozen scored chunk_k drift")
    if not np.isclose(float(old_scored.get("retrieval_blend", -1)), 0.25):
        raise ValueError("D2 frozen scored retrieval_blend drift")
    return candidate_ids


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _environment_manifest() -> dict[str, Any]:
    packages: dict[str, str] = {}
    for name in ("numpy", "torch", "transformers", "peft", "accelerate"):
        try:
            module = __import__(name)
            packages[name] = str(getattr(module, "__version__", "unknown"))
        except ImportError:
            packages[name] = "not-installed"
    gpu: dict[str, Any] = {"available": False, "count": 0, "names": []}
    try:
        import torch

        gpu = {
            "available": bool(torch.cuda.is_available()),
            "count": int(torch.cuda.device_count()),
            "names": [
                torch.cuda.get_device_name(index)
                for index in range(torch.cuda.device_count())
            ],
            "world_size_env": int(os.environ.get("WORLD_SIZE", "1")),
            "rank_env": int(os.environ.get("RANK", "0")),
        }
    except ImportError:
        pass
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": packages,
        "gpu": gpu,
    }


def _source_fingerprint() -> str:
    digest_parts: list[str] = []
    paths = [
        ROOT / "src" / "legal" / "training" / "grouped_reranker.py",
        ROOT / "scripts" / "d2_grouped_objective.py",
        ROOT / "scripts" / "kaggle_cli.py",
        ROOT / "scripts" / "kaggle_runtime.py",
        ROOT / "configs" / "production.yaml",
    ]
    for path in paths:
        digest_parts.append(f"{path.relative_to(ROOT).as_posix()}\t{sha256_file(path)}")
    import hashlib

    return hashlib.sha256("\n".join(digest_parts).encode("utf-8")).hexdigest()


def _git_head() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else "unavailable-in-kaggle-bundle"


def validate_frozen_inputs(input_root: Path) -> dict[str, Any]:
    observed: dict[str, Any] = {}
    for name, expected_sha256 in FROZEN_FILES.items():
        path = input_root / name
        if not path.is_file():
            raise FileNotFoundError(f"D2 thiếu frozen input: {path}")
        digest = sha256_file(path)
        if digest != expected_sha256:
            raise ValueError(
                f"D2 frozen input hash mismatch {name}: "
                f"expected={expected_sha256}, observed={digest}"
            )
        observed[name] = {"sha256": digest, "bytes": path.stat().st_size}

    groups = load_locked_pair_groups(
        input_root / "training_pairs_d1.jsonl",
        expected_sha256=FROZEN_FILES["training_pairs_d1.jsonl"],
        expected_groups=EXPECTED_GROUPS,
    )
    candidate = json.loads(
        (input_root / "candidate_manifest_shadow.json").read_text(encoding="utf-8")
    )
    old_scored = json.loads(
        (input_root / "scored_manifest_shadow_d1.json").read_text(encoding="utf-8")
    )
    candidate_ids = _validate_frozen_manifest_contract(candidate, old_scored)
    return {
        "files": observed,
        "groups": groups,
        "candidate_manifest": candidate,
        "old_scored_manifest": old_scored,
        "shadow_query_ids": candidate_ids,
    }


def _evaluate_scored(
    manifest: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    recall_values: dict[int, list[float]] = {1: [], 3: [], 5: []}
    precisions: list[float] = []
    margins: list[float] = []
    coverage = 0
    per_query: dict[str, dict[str, Any]] = {}
    for query in manifest["queries"]:
        gold = {str(value) for value in query["all_gold_document_ids"]}
        ordered = sorted(query["candidates"], key=lambda row: row["candidate_pre_ltr_rank"])
        ranked_ids = [str(row["candidate_document_id"]) for row in ordered]
        gold_ranks = [
            rank
            for rank, document_id in enumerate(ranked_ids, start=1)
            if document_id in gold
        ]
        coverage += int(bool(gold_ranks))
        for cutoff in (1, 3, 5):
            recall_values[cutoff].append(
                len(gold & set(ranked_ids[:cutoff])) / max(1, len(gold))
            )
        matches5 = len(gold & set(ranked_ids[:5]))
        precisions.append(matches5 / max(1, len(set(ranked_ids[:5]))))
        gold_logits = [
            float(row["maxp_raw_logit"])
            for row in ordered
            if str(row["candidate_document_id"]) in gold
        ]
        blocker_logits = [
            float(row["maxp_raw_logit"])
            for row in ordered
            if str(row["candidate_document_id"]) not in gold
        ]
        margin = max(gold_logits) - max(blocker_logits) if gold_logits and blocker_logits else None
        if margin is not None:
            margins.append(margin)
        per_query[str(query["query_id"])] = {
            "gold_rank": min(gold_ranks) if gold_ranks else None,
            "recall_at_5": recall_values[5][-1],
            "correct_at_5": bool(matches5),
            "gold_minus_top_blocker_raw_logit": margin,
        }
    count = len(manifest["queries"])
    return (
        {
            **{
                f"recall_at_{cutoff}": float(np.mean(values))
                for cutoff, values in recall_values.items()
            },
            "precision_at_5": float(np.mean(precisions)),
            "candidate_coverage": coverage / count,
            "questions": count,
            "mean_gold_minus_top_blocker_raw_logit": float(np.mean(margins)),
            "median_gold_minus_top_blocker_raw_logit": float(np.median(margins)),
        },
        per_query,
    )


def _compare(
    baseline_metrics: dict[str, Any],
    baseline_rows: dict[str, dict[str, Any]],
    challenger_metrics: dict[str, Any],
    challenger_rows: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if set(baseline_rows) != set(challenger_rows):
        raise ValueError("D2 comparison query population mismatch")
    rescued = sorted(
        query_id
        for query_id in baseline_rows
        if not baseline_rows[query_id]["correct_at_5"]
        and challenger_rows[query_id]["correct_at_5"]
    )
    lost = sorted(
        query_id
        for query_id in baseline_rows
        if baseline_rows[query_id]["correct_at_5"]
        and not challenger_rows[query_id]["correct_at_5"]
    )
    transitions = Counter(
        f"{baseline_rows[query_id]['gold_rank']}->{challenger_rows[query_id]['gold_rank']}"
        for query_id in baseline_rows
    )
    return {
        "delta_recall_at_5": challenger_metrics["recall_at_5"]
        - baseline_metrics["recall_at_5"],
        "delta_precision_at_5": challenger_metrics["precision_at_5"]
        - baseline_metrics["precision_at_5"],
        "delta_median_gold_minus_top_blocker_raw_logit": challenger_metrics[
            "median_gold_minus_top_blocker_raw_logit"
        ]
        - baseline_metrics["median_gold_minus_top_blocker_raw_logit"],
        "rescued": rescued,
        "lost": lost,
        "unchanged": len(baseline_rows) - len(rescued) - len(lost),
        "rank_transitions": dict(transitions),
    }


def _release_cuda() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _publish(staging: Path, final_root: Path) -> None:
    if final_root.exists():
        raise FileExistsError(f"D2 output đã tồn tại: {final_root}")
    required = {
        "config/production.yaml",
        "config/experiment.json",
        "environment_manifest.json",
        "run_manifest.json",
        "local_metrics.json",
        "training_pairs_d1.jsonl",
        "models/grouped_bce/adapter_config.json",
        "models/grouped_bce/checkpoint-249/trainer_state.json",
        "models/grouped_lce_tau1/adapter_config.json",
        "models/grouped_lce_tau1/checkpoint-249/trainer_state.json",
        "scored_manifest_shadow_grouped_bce.json",
        "scored_manifest_shadow_grouped_lce.json",
        "logs/d2.log",
        "logs/evaluation.log",
    }
    present = {
        path.relative_to(staging).as_posix()
        for path in staging.rglob("*")
        if path.is_file()
    }
    missing = sorted(required - present)
    if missing:
        raise ValueError(f"D2 staging thiếu artifacts: {missing}")
    hashes = {
        path.relative_to(staging).as_posix(): {
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
        for path in sorted(item for item in staging.rglob("*") if item.is_file())
    }
    _write_json(staging / "hashes.json", hashes)
    final_root.parent.mkdir(parents=True, exist_ok=True)
    os.replace(staging, final_root)


def run(args: argparse.Namespace) -> Path:
    started = time.perf_counter()
    input_root = ROOT / args.input_root
    frozen = validate_frozen_inputs(input_root)
    groups = frozen["groups"]
    candidate_manifest = frozen["candidate_manifest"]
    old_scored = frozen["old_scored_manifest"]

    config_path = ROOT / args.config
    config = load_config(config_path)
    if int(config.get("seed", -1)) != SEED:
        raise ValueError("D2 production seed drift")
    if int(config["reranker"]["chunk_k"]) != 5:
        raise ValueError("D2 chunk_k drift")
    if not np.isclose(float(config["reranker"]["retrieval_blend"]), 0.25):
        raise ValueError("D2 retrieval blend drift")

    final_root = d2_output_root(args.run_id)
    temp_parent = ROOT / "tmp"
    temp_parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f"d2-{args.run_id}-", dir=temp_parent))
    (staging / "logs").mkdir(parents=True, exist_ok=True)
    log_handler = logging.FileHandler(staging / "logs" / "d2.log", encoding="utf-8")
    log_handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)-7s [%(name)s] %(message)s")
    )
    logging.getLogger().addHandler(log_handler)

    environment = _environment_manifest()
    if not environment["gpu"]["available"] or environment["gpu"]["count"] != 2:
        raise RuntimeError(f"D2 cần đúng 2 GPU T4-compatible: {environment['gpu']}")
    logger.info("D2 frozen inputs validated: %s", frozen["files"])
    logger.info("D2 GPU preflight: %s", environment["gpu"])

    models_root = staging / "models"
    grouped_bce = train_grouped_reranker(
        groups,
        models_root / "grouped_bce",
        mode=GROUPED_BCE,
    )
    _release_cuda()
    grouped_lce = train_grouped_reranker(
        groups,
        models_root / "grouped_lce_tau1",
        mode=GROUPED_LCE,
        expected_initial_sha256=grouped_bce["initial_trainable_parameters_sha256"],
        expected_group_order_sha256=grouped_bce["group_order_sha256"],
    )
    _release_cuda()
    if grouped_bce["slot_order_sha256"] != grouped_lce["slot_order_sha256"]:
        raise AssertionError("D2 grouped BCE/LCE slot order mismatch")
    if grouped_bce["padding_group_id"] != grouped_lce["padding_group_id"]:
        raise AssertionError("D2 grouped BCE/LCE padded group mismatch")

    logger.info("D2 grouped-BCE shadow evaluation started")
    bce_scorer = TransformerReranker(
        models_root / "grouped_bce", batch_size=16, max_length=2048
    )
    scored_bce = score_candidate_manifest(
        candidate_manifest, bce_scorer, progress_label="D2 grouped-BCE shadow MaxP scoring"
    )
    del bce_scorer
    _release_cuda()
    logger.info("D2 grouped-LCE shadow evaluation started")
    lce_scorer = TransformerReranker(
        models_root / "grouped_lce_tau1", batch_size=16, max_length=2048
    )
    scored_lce = score_candidate_manifest(
        candidate_manifest, lce_scorer, progress_label="D2 grouped-LCE shadow MaxP scoring"
    )
    del lce_scorer
    _release_cuda()

    old_metrics, old_rows = _evaluate_scored(old_scored)
    bce_metrics, bce_rows = _evaluate_scored(scored_bce)
    lce_metrics, lce_rows = _evaluate_scored(scored_lce)
    if not np.isclose(old_metrics["recall_at_5"], OLD_BCE_RECALL_AT_5):
        raise ValueError(f"D2 old-BCE safety anchor mismatch: {old_metrics['recall_at_5']}")
    objective_effect = _compare(bce_metrics, bce_rows, lce_metrics, lce_rows)
    batch_regime_drift = _compare(old_metrics, old_rows, bce_metrics, bce_rows)
    total_effect = _compare(old_metrics, old_rows, lce_metrics, lce_rows)

    gates = {
        "recall_gate": objective_effect["delta_recall_at_5"] >= 0.005,
        "margin_gate": objective_effect[
            "delta_median_gold_minus_top_blocker_raw_logit"
        ]
        > 0.0,
        "rescued_lost_gate": len(objective_effect["rescued"])
        > len(objective_effect["lost"])
        and len(objective_effect["lost"]) <= 2,
        "precision_gate": objective_effect["delta_precision_at_5"] >= -0.002,
        "numerical_stability": bool(
            grouped_bce["loss_finite"] and grouped_lce["loss_finite"]
        ),
        "group_coverage": bool(
            grouped_bce["num_real_groups_seen"] == EXPECTED_GROUPS
            and grouped_lce["num_real_groups_seen"] == EXPECTED_GROUPS
        ),
        "old_bce_safety_anchor": lce_metrics["recall_at_5"] >= old_metrics["recall_at_5"],
    }
    primary_gate_names = (
        "recall_gate",
        "margin_gate",
        "rescued_lost_gate",
        "precision_gate",
        "numerical_stability",
        "group_coverage",
    )
    primary_pass = all(gates[name] for name in primary_gate_names)
    directional = objective_effect["delta_recall_at_5"] > 0.0
    if primary_pass and gates["old_bce_safety_anchor"]:
        verdict = "PROMOTE"
    elif directional:
        verdict = "PARK"
    else:
        verdict = "FAIL"

    metrics = {
        "evidence_level": "smoke-only-no-shadow-retuning",
        "old_bce": old_metrics,
        "grouped_bce": bce_metrics,
        "grouped_lce_tau1": lce_metrics,
        "comparisons": {
            "grouped_lce_minus_grouped_bce": objective_effect,
            "grouped_bce_minus_old_bce": batch_regime_drift,
            "grouped_lce_minus_old_bce": total_effect,
        },
        "gates": gates,
        "primary_gate_pass": primary_pass,
        "verdict": verdict,
        "old_bce_per_query": old_rows,
        "grouped_bce_per_query": bce_rows,
        "grouped_lce_per_query": lce_rows,
    }
    _write_json(staging / "local_metrics.json", metrics)
    _write_json(staging / "environment_manifest.json", environment)
    _write_json(staging / "scored_manifest_shadow_grouped_bce.json", scored_bce)
    _write_json(staging / "scored_manifest_shadow_grouped_lce.json", scored_lce)
    shutil.copy2(input_root / "training_pairs_d1.jsonl", staging / "training_pairs_d1.jsonl")
    (staging / "config").mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, staging / "config" / "production.yaml")
    experiment_config = {
        "seed": SEED,
        "arms": [GROUPED_BCE, GROUPED_LCE],
        "tau": 1.0,
        "pos_weight": 5.0,
        "groups_per_gpu": 1,
        "pairs_per_gpu": 6,
        "gpu_count": 2,
        "global_groups_per_update": 2,
        "global_pairs_per_update": 12,
        "gradient_accumulation": 1,
        "optimizer_steps": EXPECTED_STEPS,
        "epochs": 1.0,
        "learning_rate": 2e-4,
        "scheduler": "cosine",
        "warmup_ratio": 0.1,
        "max_length": 2048,
        "pair_sha256": FROZEN_FILES["training_pairs_d1.jsonl"],
        "no_remine": True,
        "no_shadow_tuning": True,
    }
    _write_json(staging / "config" / "experiment.json", experiment_config)
    run_manifest = {
        "run_id": args.run_id,
        "mode": "d2-grouped-objective-mini",
        "seed": SEED,
        "evidence_level": "smoke-only-no-shadow-retuning",
        "code_commit": _git_head(),
        "working_tree_source_fingerprint": _source_fingerprint(),
        "frozen_inputs": frozen["files"],
        "shadow_query_ids_sha256": hash_group_order(frozen["shadow_query_ids"]),
        "training": {
            "grouped_bce": grouped_bce,
            "grouped_lce_tau1": grouped_lce,
        },
        "same_locked_pairs": True,
        "same_group_order": grouped_bce["slot_order_sha256"]
        == grouped_lce["slot_order_sha256"],
        "same_initialization": grouped_bce["initial_trainable_parameters_sha256"]
        == grouped_lce["initial_trainable_parameters_sha256"],
        "same_optimizer_config": True,
        "same_scheduler": True,
        "same_batch_regime": True,
        "only_primary_variable": "loss_objective",
        "full_group_coverage": f"{EXPECTED_GROUPS}/{EXPECTED_GROUPS}",
        "runtime_seconds": time.perf_counter() - started,
        "verdict": verdict,
    }
    _write_json(staging / "run_manifest.json", run_manifest)
    evaluation_lines = [
        f"old_bce_recall_at_5={old_metrics['recall_at_5']}",
        f"grouped_bce_recall_at_5={bce_metrics['recall_at_5']}",
        f"grouped_lce_recall_at_5={lce_metrics['recall_at_5']}",
        f"objective_effect={json.dumps(objective_effect, ensure_ascii=False, sort_keys=True)}",
        f"batch_regime_drift={json.dumps(batch_regime_drift, ensure_ascii=False, sort_keys=True)}",
        f"total_effect={json.dumps(total_effect, ensure_ascii=False, sort_keys=True)}",
        f"gates={json.dumps(gates, sort_keys=True)}",
        f"verdict={verdict}",
    ]
    (staging / "logs" / "evaluation.log").write_text(
        "\n".join(evaluation_lines) + "\n", encoding="utf-8"
    )
    logger.info("D2 evaluation complete verdict=%s gates=%s", verdict, gates)
    logging.getLogger().removeHandler(log_handler)
    log_handler.close()
    _publish(staging, final_root)
    print(
        json.dumps(
            {"run_root": str(final_root), "verdict": verdict, "metrics": metrics},
            ensure_ascii=False,
            indent=2,
        )
    )
    return final_root


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/production.yaml")
    parser.add_argument("--input-root", default="artifacts/d2_inputs")
    parser.add_argument("--run-id", default="grouped-objective-mini")
    return parser


def main() -> None:
    setup_logging()
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()

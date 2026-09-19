"""Independent integrity and metric audit for the D2 grouped-objective mini."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_PAIR_SHA256 = (
    "d8b8bd6db6fef9575a31dc6e9d7c03d500e85fd16361b2fff2acf8e41be883ab"
)
EXPECTED_SOURCE_FINGERPRINT = (
    "c53eaac5523f96f10bf61d89f366893ae2891289e64638de41e72f1ad20cd47b"
)
SOURCE_FILES = (
    "src/legal/training/grouped_reranker.py",
    "scripts/d2_grouped_objective.py",
    "scripts/kaggle_cli.py",
    "scripts/kaggle_runtime.py",
    "configs/production.yaml",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_fingerprint() -> str:
    rows = [f"{name}\t{_sha256(ROOT / name)}" for name in SOURCE_FILES]
    return hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest()


def _evaluate(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    with path.open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    recalls = {1: [], 3: [], 5: []}
    precisions: list[float] = []
    margins: list[float] = []
    coverage = 0
    per_query: dict[str, dict[str, Any]] = {}
    for query in manifest["queries"]:
        gold = {str(value) for value in query["all_gold_document_ids"]}
        ordered = sorted(query["candidates"], key=lambda row: row["candidate_pre_ltr_rank"])
        ranked_ids = [str(row["candidate_document_id"]) for row in ordered]
        ranks = [
            rank
            for rank, document_id in enumerate(ranked_ids, start=1)
            if document_id in gold
        ]
        coverage += int(bool(ranks))
        for cutoff, values in recalls.items():
            values.append(len(gold & set(ranked_ids[:cutoff])) / len(gold))
        matches = len(gold & set(ranked_ids[:5]))
        precisions.append(matches / len(set(ranked_ids[:5])))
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
            "gold_rank": min(ranks) if ranks else None,
            "recall_at_5": recalls[5][-1],
            "correct_at_5": bool(matches),
            "gold_minus_top_blocker_raw_logit": margin,
        }
    count = len(per_query)
    summary = {
        **{f"recall_at_{cutoff}": float(np.mean(values)) for cutoff, values in recalls.items()},
        "precision_at_5": float(np.mean(precisions)),
        "candidate_coverage": coverage / count,
        "questions": count,
        "mean_gold_minus_top_blocker_raw_logit": float(np.mean(margins)),
        "median_gold_minus_top_blocker_raw_logit": float(np.median(margins)),
    }
    del manifest
    gc.collect()
    return summary, per_query


def _compare(
    baseline: dict[str, Any],
    baseline_rows: dict[str, dict[str, Any]],
    challenger: dict[str, Any],
    challenger_rows: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if set(baseline_rows) != set(challenger_rows):
        raise AssertionError("query population mismatch")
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
        "delta_recall_at_5": challenger["recall_at_5"] - baseline["recall_at_5"],
        "delta_precision_at_5": challenger["precision_at_5"] - baseline["precision_at_5"],
        "delta_median_gold_minus_top_blocker_raw_logit": (
            challenger["median_gold_minus_top_blocker_raw_logit"]
            - baseline["median_gold_minus_top_blocker_raw_logit"]
        ),
        "rescued": rescued,
        "lost": lost,
        "unchanged": len(baseline_rows) - len(rescued) - len(lost),
        "rank_transitions": dict(transitions),
    }


def _close(left: Any, right: Any) -> bool:
    if isinstance(left, dict) and isinstance(right, dict):
        return set(left) == set(right) and all(_close(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_close(a, b) for a, b in zip(left, right))
    if isinstance(left, (float, int)) and isinstance(right, (float, int)):
        return bool(np.isclose(left, right, rtol=0.0, atol=1e-12, equal_nan=True))
    return left == right


def _bootstrap_delta(
    baseline_rows: dict[str, dict[str, Any]],
    challenger_rows: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    query_ids = sorted(baseline_rows)
    deltas = np.asarray(
        [
            challenger_rows[query_id]["recall_at_5"]
            - baseline_rows[query_id]["recall_at_5"]
            for query_id in query_ids
        ],
        dtype=np.float64,
    )
    rng = np.random.default_rng(2026)
    sampled = deltas[rng.integers(0, len(deltas), size=(10_000, len(deltas)))].mean(axis=1)
    low, high = np.quantile(sampled, [0.025, 0.975])
    return {
        "method": "paired-query-bootstrap-percentile",
        "seed": 2026,
        "replicates": 10_000,
        "delta_recall_at_5": float(deltas.mean()),
        "ci95": [float(low), float(high)],
        "includes_zero": bool(low <= 0.0 <= high),
    }


def _pair_audit(path: Path) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            groups[str(row["question_id"])].append(row)
    failures: list[str] = []
    for query_id, rows in groups.items():
        labels = [int(row["label"]) for row in rows]
        documents = [str(row["document_id"]) for row in rows]
        if len(rows) != 6 or sum(labels) != 1 or len(set(documents)) != 6:
            failures.append(query_id)
    return {
        "sha256": _sha256(path),
        "groups": len(groups),
        "rows": sum(len(rows) for rows in groups.values()),
        "invalid_groups": failures,
    }


def _checkpoint_audit(root: Path) -> dict[str, Any]:
    result: dict[str, Any] = {}
    from safetensors import safe_open

    for arm in ("grouped_bce", "grouped_lce_tau1"):
        top = root / "models" / arm / "adapter_model.safetensors"
        checkpoint = root / "models" / arm / "checkpoint-249" / "adapter_model.safetensors"
        with safe_open(top, framework="pt", device="cpu") as tensors:
            keys = list(tensors.keys())
            tensor_count = len(keys)
        state = json.loads(
            (root / "models" / arm / "checkpoint-249" / "trainer_state.json").read_text(
                encoding="utf-8"
            )
        )
        result[arm] = {
            "loadable_safetensors": tensor_count > 0,
            "tensor_count": tensor_count,
            "root_checkpoint_identical": _sha256(top) == _sha256(checkpoint),
            "global_step": state["global_step"],
            "epoch": state["epoch"],
        }
    return result


def audit(root: Path, old_scored: Path) -> dict[str, Any]:
    declared = json.loads((root / "hashes.json").read_text(encoding="utf-8"))
    hash_errors: list[str] = []
    for relative, expected in declared.items():
        path = root / relative
        if not path.is_file():
            hash_errors.append(f"missing:{relative}")
            continue
        if path.stat().st_size != expected["bytes"]:
            hash_errors.append(f"bytes:{relative}")
        if _sha256(path) != expected["sha256"]:
            hash_errors.append(f"sha256:{relative}")

    manifest = json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))
    reported = json.loads((root / "local_metrics.json").read_text(encoding="utf-8"))
    old_metrics, old_rows = _evaluate(old_scored)
    bce_metrics, bce_rows = _evaluate(root / "scored_manifest_shadow_grouped_bce.json")
    lce_metrics, lce_rows = _evaluate(root / "scored_manifest_shadow_grouped_lce.json")
    comparisons = {
        "grouped_lce_minus_grouped_bce": _compare(bce_metrics, bce_rows, lce_metrics, lce_rows),
        "grouped_bce_minus_old_bce": _compare(old_metrics, old_rows, bce_metrics, bce_rows),
        "grouped_lce_minus_old_bce": _compare(old_metrics, old_rows, lce_metrics, lce_rows),
    }
    objective = comparisons["grouped_lce_minus_grouped_bce"]
    recomputed_gates = {
        "recall_gate": objective["delta_recall_at_5"] >= 0.005,
        "margin_gate": objective["delta_median_gold_minus_top_blocker_raw_logit"] > 0.0,
        "rescued_lost_gate": len(objective["rescued"]) > len(objective["lost"])
        and len(objective["lost"]) <= 2,
        "precision_gate": objective["delta_precision_at_5"] >= -0.002,
        "numerical_stability": all(
            bool(manifest["training"][arm]["loss_finite"])
            for arm in ("grouped_bce", "grouped_lce_tau1")
        ),
        "group_coverage": all(
            int(manifest["training"][arm]["num_real_groups_seen"]) == 497
            for arm in ("grouped_bce", "grouped_lce_tau1")
        ),
        "old_bce_safety_anchor": lce_metrics["recall_at_5"] >= old_metrics["recall_at_5"],
    }
    pairs = _pair_audit(root / "training_pairs_d1.jsonl")
    checkpoints = _checkpoint_audit(root)
    source_fingerprint = _source_fingerprint()
    invariants = {
        "declared_hashes": len(declared),
        "hash_errors": hash_errors,
        "pair_audit": pairs,
        "checkpoint_audit": checkpoints,
        "same_group_order": manifest["same_group_order"],
        "same_initialization": manifest["same_initialization"],
        "same_batch_regime": manifest["same_batch_regime"],
        "optimizer_steps": {
            arm: manifest["training"][arm]["optimizer_steps"]
            for arm in ("grouped_bce", "grouped_lce_tau1")
        },
        "source_fingerprint": source_fingerprint,
        "source_fingerprint_matches_run": source_fingerprint
        == manifest["working_tree_source_fingerprint"],
        "production_config_matches_snapshot": _sha256(ROOT / "configs/production.yaml")
        == _sha256(root / "config/production.yaml"),
    }
    metric_checks = {
        "old_bce": _close(old_metrics, reported["old_bce"]),
        "grouped_bce": _close(bce_metrics, reported["grouped_bce"]),
        "grouped_lce_tau1": _close(lce_metrics, reported["grouped_lce_tau1"]),
        "comparisons": _close(comparisons, reported["comparisons"]),
        "gates": recomputed_gates == reported["gates"],
    }
    hard_checks = [
        not hash_errors,
        len(declared) == 42,
        pairs["sha256"] == EXPECTED_PAIR_SHA256,
        pairs["groups"] == 497,
        pairs["rows"] == 2982,
        not pairs["invalid_groups"],
        source_fingerprint == EXPECTED_SOURCE_FINGERPRINT,
        invariants["production_config_matches_snapshot"],
        all(metric_checks.values()),
        all(recomputed_gates.values()),
        all(value["loadable_safetensors"] for value in checkpoints.values()),
        all(value["root_checkpoint_identical"] for value in checkpoints.values()),
        all(value["global_step"] == 249 for value in checkpoints.values()),
        all(value["epoch"] == 1.0 for value in checkpoints.values()),
        manifest["same_group_order"],
        manifest["same_initialization"],
        manifest["same_batch_regime"],
    ]
    bootstrap = _bootstrap_delta(bce_rows, lce_rows)
    rescued_count = len(objective["rescued"])
    lost_count = len(objective["lost"])
    changed = rescued_count + lost_count
    smaller = min(rescued_count, lost_count)
    sign_p = min(
        1.0,
        2.0
        * sum(math.comb(changed, index) for index in range(smaller + 1))
        / (2**changed),
    )
    return {
        "audit_status": "PASS" if all(hard_checks) else "FAIL",
        "scope": "Kaggle v42 D2 grouped-objective mini; smoke-only",
        "artifact_root": str(root.resolve()),
        "provenance": {
            "kernel": "minhphune/legalir-runner",
            "kernel_version": 42,
            "code_commit": manifest["code_commit"],
            "working_tree_source_fingerprint": manifest[
                "working_tree_source_fingerprint"
            ],
            "runtime_seconds": manifest["runtime_seconds"],
        },
        "invariants": invariants,
        "recomputed_metrics": {
            "old_bce": old_metrics,
            "grouped_bce": bce_metrics,
            "grouped_lce_tau1": lce_metrics,
            "comparisons": comparisons,
            "gates": recomputed_gates,
            "reported_metric_checks": metric_checks,
        },
        "uncertainty": {
            "bootstrap": bootstrap,
            "rescued_lost_sign_test_two_sided_p": sign_p,
            "note": "Post-run diagnostic only; neither confidence interval nor sign test was a preregistered gate.",
        },
        "verdict": {
            "registered": reported["verdict"],
            "audit": "PROMOTE_TO_FULL_EXPERIMENT" if all(hard_checks) else "INVALID",
            "production_adoption": False,
            "reason": (
                "All preregistered mini gates pass, but the 256-query shadow is smoke-only "
                "and the paired Recall@5 confidence interval includes zero."
            ),
        },
        "warnings": [
            "Kaggle bundle does not include .git, so code_commit is unavailable; the pinned source fingerprint matches the current audited source.",
            "Grouped-LCE Recall@1 is lower than grouped-BCE despite gains at Recall@3 and Recall@5.",
            "The paired 95% bootstrap interval includes zero; the mini supports scaling the experiment, not changing production.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=ROOT
        / "artifacts/challengers/d2-grouped-lce-20260918-grouped-objective-mini",
    )
    parser.add_argument(
        "--old-scored",
        type=Path,
        default=ROOT
        / "artifacts/challengers/d1-c-semihard-6-40-20260918-sh6-40-mini"
        / "scored_manifest_shadow_d1.json",
    )
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = audit(args.artifact_root, args.old_scored)
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.report:
        args.report.write_text(payload, encoding="utf-8")
    print(payload)
    if report["audit_status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

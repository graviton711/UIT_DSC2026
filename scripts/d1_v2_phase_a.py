"""No-GPU Phase-A preflight for D1-v2-RC-SafeBand-v1.

The command derives the frozen feature table, produces human-review queues,
audits any supplied adjudications, and stops before training unless the human
ground-truth contract is complete.  It never creates proxy labels.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from legal.training.d1_self_mining import canonical_json_bytes, sha256_bytes, sha256_file
from legal.training.d1_v2 import (
    D1_V2_POLICY,
    apply_risk_model,
    audit_adjudications,
    build_review_artifacts,
    choose_threshold_grid,
    derive_feature_manifest,
    evaluate_phase_a_grid,
    fit_risk_model,
    select_safe_band,
)

DEFAULT_SOURCE = ROOT / "artifacts" / "challengers" / "d1-local-20260917-kaggle-mini"
OUTPUT_PREFIX = "d1-v2-rc-safeband-20260917-"


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    # TextIO iteration splits on physical ``\n`` only. ``str.splitlines()``
    # also treats valid in-string U+2028/U+2029 characters as separators and
    # can corrupt otherwise valid one-object-per-line JSONL review files.
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json_bytes(value))


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(canonical_json_bytes(row) for row in rows))


def _git_value(*args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return (result.stdout or "").strip() if result.returncode == 0 else "unavailable"


def _label_paths(explicit: list[str], source_root: Path) -> list[Path]:
    candidates = [Path(value) for value in explicit]
    candidates.extend(
        [
            ROOT / "data" / "legalir" / "d1_v2_calibration_labels.jsonl",
            ROOT / "data" / "legalir" / "d1_v2_certification_labels.jsonl",
        ]
    )
    seen: set[Path] = set()
    return [
        path
        for path in candidates
        if path.is_file() and not (path.resolve() in seen or seen.add(path.resolve()))
    ]


def _d0_negative_document_ids(source_root: Path) -> dict[str, list[str]]:
    path = source_root / "training_pairs_d0.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Thiếu D0 anchors: {path}")
    grouped: dict[str, list[str]] = {}
    for row in _read_jsonl(path):
        if int(row["label"]) != 0:
            continue
        grouped.setdefault(str(row["question_id"]), []).append(
            str(row["document_id"])
        )
    invalid = {qid: len(document_ids) for qid, document_ids in grouped.items() if len(document_ids) != 5}
    if invalid:
        raise ValueError(f"D0 anchors phải đúng 5 documents/query: {invalid}")
    return grouped


def _source_inventory(source_root: Path, scored_path: Path) -> dict[str, Any]:
    full_candidate = source_root / "candidate_manifest_full.json"
    source_hashes = source_root / "hashes.json"
    hashes_mentions_full = False
    if source_hashes.is_file():
        hashes_mentions_full = "candidate_manifest_full.json" in _read_json(source_hashes)
    return {
        "source_root": str(source_root),
        "scored_manifest": {
            "path": str(scored_path),
            "bytes": scored_path.stat().st_size,
            "sha256": sha256_file(scored_path),
        },
        "candidate_manifest_full_present": full_candidate.is_file(),
        "candidate_manifest_full_listed_in_source_hashes": hashes_mentions_full,
        "source_candidate_cache_reconstructable": bool(
            full_candidate.is_file() and hashes_mentions_full
        ),
        "source_provenance_note": (
            "v36 predates the full-candidate-payload fix; use only to construct "
            "review work, never to certify a scientific gate"
            if not (full_candidate.is_file() and hashes_mentions_full)
            else "full candidate payload present"
        ),
    }


def _contract(run_id: str, source_inventory: dict[str, Any]) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "policy_version": D1_V2_POLICY,
        "hypothesis": (
            "Risk-calibrated semi-hard negatives can be harder than D0 while "
            "meeting the frozen false-negative safety gate."
        ),
        "baseline": "D0 production negative policy",
        "independent_variable": "negative guard and selection policy only",
        "phase": "A no-GPU feasibility preflight",
        "seed": 2026,
        "calibration_review_n": 300,
        "certification_review_n": 480,
        "safety_gate": {
            "weighted_unsafe_point_estimate_max": 0.03,
            "one_sided_95_ucb_max": 0.05,
        },
        "coverage_gate": "100% baseline-eligible queries produce exact 1:5",
        "hardness_gate": {
            "p50_gt_d0": True,
            "p75_gt_d0": True,
            "query_mean_harder_fraction_min": 0.60,
        },
        "phase_b_if_and_only_if_phase_a_passes": {
            "arms": ["D0", D1_V2_POLICY],
            "optimizer_steps_per_arm": 400,
            "shadow_queries": 512,
        },
        "stop_conditions": [
            "missing legitimate non-dev human adjudications",
            "no safe operating point",
            "exact 1:5 coverage failure",
            "hardness failure",
            "invalid current-run provenance",
        ],
        "source_inventory_sha256": sha256_bytes(canonical_json_bytes(source_inventory)),
    }


def _report(
    run_id: str,
    source_inventory: dict[str, Any],
    feature_manifest: dict[str, Any],
    label_audit: dict[str, Any],
    gate: dict[str, Any],
    risk_model: dict[str, Any] | None,
    threshold_grid: dict[str, Any] | None,
    grid_evaluation: dict[str, Any] | None,
) -> str:
    coverage = feature_manifest["coverage"]
    chosen = (grid_evaluation or {}).get("chosen") or {}
    calibration = (
        "Risk calibration was not run because the 300-row human-adjudicated "
        "calibration set was incomplete."
        if risk_model is None
        else (
            f"The frozen 300-row calibration set contains {risk_model['unsafe_count']} "
            f"unsafe labels; cross-fitted Brier={risk_model['cross_fitted_brier']:.6f}. "
            f"The registered grid contains {len(threshold_grid['grid'])} points, "
            f"of which {grid_evaluation['safety_passing_points']} pass the familywise "
            "3% point-estimate / 5% one-sided-UCB safety gate."
        )
    )
    operating_point = (
        "No operating point was evaluated."
        if not chosen
        else (
            f"The best diagnostic point has risk_threshold={chosen['risk_threshold']:.12g}, "
            f"delta_upper={chosen['delta_upper']:.12g}, safety UCB="
            f"{chosen['familywise_one_sided_ucb']:.6f}, and exact 1:5 coverage "
            f"{chosen['eligible_queries']}/{chosen['query_count']} "
            f"({chosen['coverage']:.2%}). Hardness pass={chosen['hardness_pass']} "
            f"with D1 p50/p75={chosen['d1_p50']:.6f}/{chosen['d1_p75']:.6f} "
            f"versus D0={chosen['d0_p50']:.6f}/{chosen['d0_p75']:.6f}."
        )
    )
    return f"""# D1-v2 Phase-A preflight — 2026-09-18

## Outcome

`MINI NOT RUN BY DESIGN`

Final verdict: `{gate['verdict']}`.

{calibration}

{operating_point}

No GPU model was initialized and no Kaggle job was launched. A human-reviewed
calibration set permits risk fitting; it does not override the preregistered
safety, exact-coverage, hardness, certification, or provenance gates.

## Run identity

- Run ID: `{run_id}`
- Policy: `{D1_V2_POLICY}`
- Seed: `2026`
- HEAD: `{_git_value('rev-parse', 'HEAD')}`
- Working-tree diff SHA-256: `{sha256_bytes(_git_value('diff', '--binary').encode())}`

## Review ground truth

- Required calibration labels: {label_audit['required_calibration']}
- Missing calibration labels: {label_audit['missing_calibration_count']}
- Calibration complete: {label_audit['calibration_complete']}
- Required certification-reserve labels: {label_audit['required_certification_reserve']}
- Missing certification-reserve labels: {label_audit['missing_certification_count']}
- Certification complete: {label_audit['certification_complete']}
- Valid supplied labels: {label_audit['valid_supplied']}

The certification file is a non-overlapping reserve. Under the research
contract, the final certification sample must be confirmed/redrawn from the
frozen selected-policy universe after calibration; this reserve is not being
misreported as a completed certification audit.

## Feature/metadata inventory

- Candidate feature rows: {coverage.get('rows', 0)}
- Hard excluded: {coverage.get('guard_hard_excluded', 0)}
- Quarantined: {coverage.get('guard_quarantine', 0)}
- Guard-eligible: {coverage.get('guard_eligible', 0)}
- Number/year resolved: {coverage.get('number_year_resolved', 0)}
- Number/year unresolved: {coverage.get('number_year_unresolved', 0)}
- Family resolved: {coverage.get('family_resolved', 0)}
- Family unresolved: {coverage.get('family_unresolved', 0)}
- Relation-edge covered: {coverage.get('relation_covered', 0)}
- Vintage covered: {coverage.get('vintage_covered', 0)}

## Provenance

This Phase-A bundle is hash-complete for its own outputs and embeds the exact
scored source snapshot. The source v36 scientific run itself remains
`INVALID_PROVENANCE` because `candidate_manifest_full.json` was not pulled:
`source_candidate_cache_reconstructable={str(source_inventory['source_candidate_cache_reconstructable']).lower()}`.
The observed failure is sufficient to stop this mini-train attempt safely; it
must not be promoted into an adoption claim for a challenger.

## Preserved protections

- Historical P10/C code and replay remain diagnostic-only and unchanged.
- Dev filtering, raw-logit/no-fallback scoring, variable 1–5 chunks, exact 1:5
  trainer preservation, consumed-input fingerprints, progress logs, and the
  post-v36 full-candidate requirement remain in place.
- The v2 code requires explicit adjudications before risk fitting and has no
  threshold relaxation, family-cap relaxation, D0 backfill, or sparse fallback.
"""


def run(args: argparse.Namespace) -> Path:
    source_root = Path(args.source_root).resolve()
    scored_path = source_root / "scored_manifest.json"
    if not scored_path.is_file():
        raise FileNotFoundError(f"Thiếu scored manifest: {scored_path}")
    final_root = ROOT / "artifacts" / "challengers" / f"{OUTPUT_PREFIX}{args.run_id}"
    if final_root.exists():
        raise FileExistsError(f"Run root đã tồn tại: {final_root}")
    temp_root = ROOT / "tmp"
    temp_root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="d1-v2-phase-a-", dir=temp_root))

    scored = _read_json(scored_path)
    source_inventory = _source_inventory(source_root, scored_path)
    contract = _contract(args.run_id, source_inventory)
    features = derive_feature_manifest(scored)
    review = build_review_artifacts(features)
    paths = _label_paths(args.labels, source_root)
    supplied_rows = [row for path in paths for row in _read_jsonl(path)]
    label_audit = audit_adjudications(review, supplied_rows)
    risk_model: dict[str, Any] | None = None
    risk_predictions: dict[str, Any] | None = None
    threshold_grid: dict[str, Any] | None = None
    grid_evaluation: dict[str, Any] | None = None
    diagnostic_selection: dict[str, Any] | None = None
    gate = {
        "policy_version": D1_V2_POLICY,
        "phase": "A",
        "status": "BLOCKED_BEFORE_MINI",
        "reason": "MISSING_CALIBRATION_GROUND_TRUTH",
        "risk_model_fitted": False,
        "threshold_frozen": False,
        "trainer_initialized": False,
        "gpu_work_started": False,
        "kaggle_chain_started": False,
        "verdict": "BLOCKED_MISSING_GROUND_TRUTH",
    }
    calibration_keys = {
        (str(row["query_id"]), str(row["document_id"]))
        for row in review["calibration"]
    }
    calibration_rows = [
        row
        for row in supplied_rows
        if (str(row.get("query_id", "")), str(row.get("document_id", "")))
        in calibration_keys
    ]
    if label_audit["calibration_complete"]:
        risk_model = fit_risk_model(features["rows"], calibration_rows)
        risk_predictions = apply_risk_model(features, risk_model)
        threshold_grid = choose_threshold_grid(risk_model)
        d0_ids = _d0_negative_document_ids(source_root)
        grid_evaluation = evaluate_phase_a_grid(
            features, risk_predictions, threshold_grid, d0_ids
        )
        if grid_evaluation.get("chosen"):
            diagnostic_threshold = {
                "chosen": grid_evaluation["chosen"],
            }
            diagnostic_selection = select_safe_band(
                features, risk_predictions, diagnostic_threshold, d0_ids
            )
        common_gate = {
            "risk_model_fitted": True,
            "threshold_frozen": threshold_grid["status"] == "FROZEN",
            "phase_a_grid_status": grid_evaluation["status"],
            "safety_passing_points": grid_evaluation.get(
                "safety_passing_points", 0
            ),
            "joint_feasible_points": grid_evaluation.get(
                "joint_feasible_points", 0
            ),
        }
        if grid_evaluation["status"] != "FEASIBLE":
            gate.update(
                {
                    **common_gate,
                    "status": "KILL_D1_FEASIBILITY",
                    "reason": grid_evaluation["status"],
                    "verdict": "KILL_D1",
                }
            )
        elif not source_inventory["source_candidate_cache_reconstructable"]:
            gate.update(
                {
                    **common_gate,
                    "status": "BLOCKED_BEFORE_MINI",
                    "reason": "INVALID_CURRENT_RUN_PROVENANCE",
                    "verdict": "INVALID_PROVENANCE",
                }
            )
        else:
            gate.update(
                {
                    **common_gate,
                    "status": "BLOCKED_BEFORE_MINI",
                    "reason": "MISSING_INDEPENDENT_SELECTED_POLICY_CERTIFICATION",
                    "verdict": "BLOCKED_MISSING_CERTIFICATION_GROUND_TRUTH",
                }
            )

    _write_json(staging / "experiment_contract.json", contract)
    _write_json(staging / "source_inventory.json", source_inventory)
    _write_json(staging / "features_manifest.json", features)
    _write_json(staging / "review_sampling_manifest.json", {
        key: value for key, value in review.items() if key not in {"calibration", "certification_reserve"}
    })
    _write_jsonl(staging / "calibration_review_queue.jsonl", review["calibration"])
    _write_jsonl(
        staging / "certification_review_reserve.jsonl", review["certification_reserve"]
    )
    _write_json(staging / "label_audit.json", label_audit)
    if calibration_rows:
        _write_jsonl(staging / "calibration_adjudications.jsonl", calibration_rows)
    if risk_model is not None:
        _write_json(staging / "risk_model.json", risk_model)
        _write_json(staging / "risk_predictions.json", risk_predictions)
        _write_json(staging / "threshold_grid.json", threshold_grid)
        _write_json(staging / "phase_a_grid_evaluation.json", grid_evaluation)
    if diagnostic_selection is not None:
        _write_json(
            staging / "diagnostic_selection_manifest.json", diagnostic_selection
        )
    _write_json(staging / "phase_a_gate.json", gate)
    _write_json(staging / "environment_manifest.json", {
        "python": sys.version,
        "platform": platform.platform(),
        "gpu_queried_or_initialized": False,
        "label_files_inspected": [str(path) for path in paths],
    })
    source_copy = staging / "source" / "scored_manifest.json"
    source_copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(scored_path, source_copy)
    report = _report(
        args.run_id,
        source_inventory,
        features,
        label_audit,
        gate,
        risk_model,
        threshold_grid,
        grid_evaluation,
    )
    (staging / "d1-v2-mini-audit-2026-09-18.md").write_text(
        report, encoding="utf-8"
    )
    (staging / "logs").mkdir(parents=True, exist_ok=True)
    (staging / "logs" / "phase_a.log").write_text(
        "D1-v2 Phase A no-GPU preflight\n"
        f"feature_rows={features['coverage'].get('rows', 0)}\n"
        f"valid_labels={label_audit['valid_supplied']}\n"
        f"calibration_complete={label_audit['calibration_complete']}\n"
        f"grid_status={(grid_evaluation or {}).get('status', 'NOT_RUN')}\n"
        f"verdict={gate['verdict']}\n",
        encoding="utf-8",
    )
    run_manifest = {
        "run_id": args.run_id,
        "mode": "phase-a-no-gpu",
        "policy_version": D1_V2_POLICY,
        "seed": 2026,
        "head": _git_value("rev-parse", "HEAD"),
        "working_tree_diff_sha256": sha256_bytes(
            _git_value("diff", "--binary").encode()
        ),
        "source_scored_manifest_sha256": sha256_file(scored_path),
        "feature_manifest_sha256": sha256_file(staging / "features_manifest.json"),
        "calibration_queue_sha256": sha256_file(
            staging / "calibration_review_queue.jsonl"
        ),
        "certification_reserve_sha256": sha256_file(
            staging / "certification_review_reserve.jsonl"
        ),
        "phase_a": gate,
    }
    _write_json(staging / "run_manifest.json", run_manifest)

    hashes: dict[str, dict[str, Any]] = {}
    for path in sorted(item for item in staging.rglob("*") if item.is_file()):
        relative = path.relative_to(staging).as_posix()
        hashes[relative] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    _write_json(staging / "hashes.json", hashes)
    final_root.parent.mkdir(parents=True, exist_ok=True)
    os.replace(staging, final_root)
    print(json.dumps({"run_root": str(final_root), "phase_a": gate}, ensure_ascii=False))
    return final_root


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", default=str(DEFAULT_SOURCE))
    parser.add_argument("--run-id", default="missing-ground-truth-preflight")
    parser.add_argument("--labels", action="append", default=[])
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())

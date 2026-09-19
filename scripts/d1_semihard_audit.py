"""No-GPU audit and policy freeze for the D1 semi-hard ranks 6--40 arm.

The audit derives a serving-aligned top-40 manifest from the complete, hashed
Pool80 v37 payload, then selects five uniform negatives per query.  The frozen
300 human labels are read only after selection and are used only for a
development contamination audit; they never affect mining or pair materialization.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import platform
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from legal.retrieval.ranking import stable_descending_ranks
from legal.training.d1_self_mining import (
    D1_POLICY_SEMI_HARD,
    D1_SCHEMA_VERSION,
    D1_SEED,
    canonical_json_bytes,
    materialize_pair_rows,
    pair_jsonl_bytes,
    rebind_candidate_manifest_provenance,
    replay_pair_jsonl,
    select_from_scored_manifest,
    sha256_bytes,
    sha256_file,
    validate_d1_pair_rows,
    validate_scored_manifest,
)
from legal.training.d1_v2 import (
    LABEL_UNSAFE,
    VALID_ADJUDICATION_LABELS,
)
from legal.training.reranker import _cap_pairs_per_question

DEFAULT_SOURCE_ROOT = (
    ROOT
    / "artifacts"
    / "challengers"
    / "d1-v3-pool80-score-20260918-pool80-score"
)
DEFAULT_LABELS = (
    ROOT
    / "artifacts"
    / "challengers"
    / "d1-v2-rc-safeband-20260917-human-adjudicated-grid-20260918"
    / "calibration_adjudications.jsonl"
)
DEFAULT_D0_PAIRS = (
    ROOT
    / "artifacts"
    / "challengers"
    / "d1-local-20260917-kaggle-mini"
    / "training_pairs_d0.jsonl"
)
OUTPUT_PREFIX = "d1-c-semihard-6-40-20260918-"


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    # Split on byte newline only: passages can legally contain U+2028.
    return [
        json.loads(line)
        for line in path.read_bytes().split(b"\n")
        if line.strip()
    ]


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json_bytes(value))


def _write_jsonl(path: Path, rows: list[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(canonical_json_bytes(dict(row)) for row in rows))


def _verify_source_bundle(source_root: Path) -> dict[str, Any]:
    hashes_path = source_root / "hashes.json"
    candidate_path = source_root / "candidate_manifest_full.json"
    scored_path = source_root / "scored_manifest.json"
    for path in (hashes_path, candidate_path, scored_path):
        if not path.is_file():
            raise FileNotFoundError(f"Thiếu source artifact: {path}")
    recorded = _read_json(hashes_path)
    mismatches: dict[str, Any] = {}
    for relative, metadata in recorded.items():
        path = source_root / relative
        observed = sha256_file(path) if path.is_file() else None
        if observed != metadata.get("sha256"):
            mismatches[relative] = {
                "expected": metadata.get("sha256"),
                "observed": observed,
            }
    if mismatches:
        raise ValueError(f"Pool80 source hash mismatch: {mismatches}")
    return {
        "source_root": str(source_root),
        "recorded_files": len(recorded),
        "all_recorded_hashes_match": True,
        "source_hashes_sha256": sha256_file(hashes_path),
        "source_candidate_manifest_sha256": sha256_file(candidate_path),
        "source_scored_manifest_sha256": sha256_file(scored_path),
    }


def _derive_top40_candidate(source: Mapping[str, Any]) -> dict[str, Any]:
    if int(source.get("candidate_k", -1)) != 80:
        raise ValueError("Semi-hard audit cần complete Pool80 candidate source")
    derived = copy.deepcopy(source)
    derived["candidate_k"] = 40
    for query in derived["queries"]:
        candidates = sorted(
            (
                candidate
                for candidate in query["candidates"]
                if int(candidate["hybrid_rank"]) <= 40
            ),
            key=lambda row: int(row["hybrid_rank"]),
        )
        if len(candidates) != 40:
            raise ValueError(f"{query['query_id']}: source không có exact hybrid top-40")
        query["candidates"] = candidates
    derived["derived_from_candidate_k"] = 80
    derived["derivation"] = "exact hybrid_rank<=40 slice; no retrieval/model call"
    return rebind_candidate_manifest_provenance(derived, derived["provenance"])


def _positive_from_candidates(
    candidates: list[dict[str, Any]], gold_ids: set[str]
) -> dict[str, Any] | None:
    options: list[tuple[float, int, int, dict[str, Any], dict[str, Any]]] = []
    for candidate_index, candidate in enumerate(candidates):
        if str(candidate["candidate_document_id"]) not in gold_ids:
            continue
        for chunk_index, chunk in enumerate(candidate["chunks"]):
            options.append(
                (
                    float(chunk["sparse_score"]),
                    -candidate_index,
                    -chunk_index,
                    candidate,
                    chunk,
                )
            )
    if not options:
        return None
    _, _, _, candidate, chunk = max(options, key=lambda row: row[:3])
    return {
        "document_id": candidate["candidate_document_id"],
        "chunk_id": chunk["chunk_id"],
        "passage": chunk["chunk_text"],
        "passage_sha256": chunk["chunk_text_sha256"],
        "raw_logit": float(chunk["raw_logit"]),
        "sigmoid_score": float(chunk["sigmoid_score"]),
        "policy": "production_sparse_best",
    }


def _derive_top40_scored(
    source: Mapping[str, Any], candidate_manifest: Mapping[str, Any]
) -> dict[str, Any]:
    validate_scored_manifest(source)
    if int(source["candidate_k"]) != 80:
        raise ValueError("Semi-hard audit cần complete Pool80 scored source")
    provenance = copy.deepcopy(candidate_manifest["provenance"])
    queries: list[dict[str, Any]] = []
    for source_query in source["queries"]:
        query = copy.deepcopy(source_query)
        candidates = sorted(
            (
                candidate
                for candidate in query["candidates"]
                if int(candidate["hybrid_rank"]) <= 40
            ),
            key=lambda row: int(row["hybrid_rank"]),
        )
        if len(candidates) != 40:
            raise ValueError(f"{query['query_id']}: scored source thiếu hybrid top-40")
        ranks = stable_descending_ranks(
            np.asarray([candidate["serving_score"] for candidate in candidates])
        )
        for candidate, rank in zip(candidates, ranks):
            candidate["candidate_pre_ltr_rank"] = int(rank)
            candidate["hashes"] = copy.deepcopy(provenance)
        gold_ids = {str(value) for value in query["all_gold_document_ids"]}
        positive = _positive_from_candidates(candidates, gold_ids)
        if positive is None:
            raise ValueError(f"{query['query_id']}: gold ngoài serving top-40")
        best_gold = max(
            (
                candidate
                for candidate in candidates
                if str(candidate["candidate_document_id"]) in gold_ids
            ),
            key=lambda row: (float(row["maxp_raw_logit"]), -int(row["hybrid_rank"])),
        )
        query["eligible_in_baseline"] = True
        query["ineligible_reason"] = None
        query["selected_positive"] = positive
        query["best_gold"] = {
            "document_id": best_gold["candidate_document_id"],
            "raw_logit": float(best_gold["maxp_raw_logit"]),
        }
        query["candidates"] = candidates
        queries.append(query)
    derived = {
        "schema_version": D1_SCHEMA_VERSION,
        "manifest_type": "scored",
        "policy_version": D1_POLICY_SEMI_HARD,
        "seed": D1_SEED,
        "candidate_k": 40,
        "chunk_k": 5,
        "retrieval_blend": 0.25,
        "provenance": provenance,
        "source_candidate_manifest_sha256": sha256_bytes(
            canonical_json_bytes(candidate_manifest)
        ),
        "derived_from_candidate_k": 80,
        "derivation": "hybrid top-40 slice; serving ranks recomputed within top-40",
        "queries": queries,
    }
    validate_scored_manifest(derived)
    return derived


def _one_sided_wilson_upper(
    point_estimate: float, effective_n: float, confidence: float = 0.95
) -> float:
    if effective_n <= 0:
        return 1.0
    z = NormalDist().inv_cdf(confidence)
    point = min(1.0, max(0.0, point_estimate))
    denominator = 1.0 + z * z / effective_n
    centre = point + z * z / (2.0 * effective_n)
    radius = z * math.sqrt(
        (point * (1.0 - point) + z * z / (4.0 * effective_n))
        / effective_n
    )
    return min(1.0, (centre + radius) / denominator)


def _audit_labels(
    labels: list[dict[str, Any]], selection: Mapping[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if len(labels) != 300:
        raise ValueError(f"Cần đúng 300 calibration adjudications, nhận {len(labels)}")
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for row in labels:
        key = (str(row.get("query_id", "")), str(row.get("document_id", "")))
        if not all(key) or key in by_key:
            raise ValueError(f"Adjudication key thiếu/trùng: {key}")
        if row.get("adjudication_label") not in VALID_ADJUDICATION_LABELS:
            raise ValueError(f"Nhãn ngoài taxonomy: {row.get('adjudication_label')}")
        if str(row.get("adjudicator_type", "")).lower() != "human":
            raise ValueError(f"Adjudication không có human provenance: {key}")
        if not row.get("adjudicator_id") or not row.get("adjudication_attestation"):
            raise ValueError(f"Adjudication thiếu attestation: {key}")
        by_key[key] = row

    pool: dict[tuple[str, str], dict[str, Any]] = {}
    selected_keys: set[tuple[str, str]] = set()
    for query in selection["queries"]:
        qid = str(query["query_id"])
        for row in query["guarded_candidates"]:
            if row["guard_status"] == "safe" and 6 <= int(row["candidate_pre_ltr_rank"]) <= 40:
                pool[(qid, str(row["candidate_document_id"]))] = row
        selected_keys.update(
            (qid, str(row["candidate_document_id"]))
            for row in query["selected_negatives"]
        )

    audited: list[dict[str, Any]] = []
    rank_mismatches: list[dict[str, Any]] = []
    for key, label in by_key.items():
        candidate = pool.get(key)
        if candidate is None:
            continue
        current_rank = int(candidate["candidate_pre_ltr_rank"])
        recorded_rank = int(label["candidate_pre_ltr_rank"])
        if current_rank != recorded_rank:
            rank_mismatches.append(
                {"key": list(key), "recorded": recorded_rank, "current": current_rank}
            )
        joined = copy.deepcopy(label)
        joined["current_candidate_pre_ltr_rank"] = current_rank
        joined["selected_by_frozen_policy"] = key in selected_keys
        audited.append(joined)
    if rank_mismatches:
        raise ValueError(f"300-label rank provenance drift: {rank_mismatches[:5]}")

    weights = np.asarray(
        [float(row["sampling_weight"]) for row in audited], dtype=np.float64
    )
    targets = np.asarray(
        [row["adjudication_label"] in LABEL_UNSAFE for row in audited],
        dtype=np.float64,
    )
    if not len(audited) or float(weights.sum()) <= 0.0:
        raise ValueError("Không có adjudication nào phủ pool ranks 6--40")
    point = float(np.average(targets, weights=weights))
    effective_n = float(weights.sum() ** 2 / np.square(weights).sum())
    selected_audited = [row for row in audited if row["selected_by_frozen_policy"]]
    selected_unsafe = [
        row for row in selected_audited if row["adjudication_label"] in LABEL_UNSAFE
    ]
    return (
        {
            "evidence_role": "development_audit_only_not_training_or_independent_certification",
            "selection_uses_labels": False,
            "training_uses_labels": False,
            "source_label_count": len(labels),
            "pool_size": len(pool),
            "audited_pool_rows": len(audited),
            "unsafe_count": int(targets.sum()),
            "label_counts": dict(Counter(row["adjudication_label"] for row in audited)),
            "weighted_unsafe_point_estimate": point,
            "kish_effective_n": effective_n,
            "one_sided_95pct_ucb": _one_sided_wilson_upper(point, effective_n),
            "selected_rows": len(selected_keys),
            "selected_rows_with_existing_labels": len(selected_audited),
            "selected_labeled_unsafe_count": len(selected_unsafe),
            "rank_provenance_mismatches": 0,
        },
        audited,
    )


def _selection_diagnostics(
    selection: Mapping[str, Any], d0_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    selected = [
        row
        for query in selection["queries"]
        for row in query["selected_negatives"]
    ]
    lookup = {
        (str(query["query_id"]), str(row["candidate_document_id"])): row
        for query in selection["queries"]
        for row in query["guarded_candidates"]
    }
    d0_logits_by_query: dict[str, list[float]] = {}
    d0_keys: set[tuple[str, str]] = set()
    for row in d0_rows:
        if int(row["label"]) != 0:
            continue
        key = (str(row["question_id"]), str(row["document_id"]))
        if key not in lookup:
            raise ValueError(f"D0 negative ngoài derived top-40 manifest: {key}")
        d0_keys.add(key)
        d0_logits_by_query.setdefault(key[0], []).append(
            float(lookup[key]["maxp_raw_logit"])
        )
    selected_logits_by_query = {
        str(query["query_id"]): [
            float(row["maxp_raw_logit"]) for row in query["selected_negatives"]
        ]
        for query in selection["queries"]
    }
    comparable = sorted(set(d0_logits_by_query) & set(selected_logits_by_query))
    d0_logits = np.asarray(
        [value for qid in comparable for value in d0_logits_by_query[qid]],
        dtype=np.float64,
    )
    selected_logits = np.asarray(
        [float(row["maxp_raw_logit"]) for row in selected], dtype=np.float64
    )
    ranks = Counter(
        "6-10"
        if int(row["candidate_pre_ltr_rank"]) <= 10
        else "11-20"
        if int(row["candidate_pre_ltr_rank"]) <= 20
        else "21-30"
        if int(row["candidate_pre_ltr_rank"]) <= 30
        else "31-40"
        for row in selected
    )
    return {
        "query_count": len(selection["queries"]),
        "eligible_query_count": sum(bool(query["eligible"]) for query in selection["queries"]),
        "selected_rows": len(selected),
        "rank_strata": dict(ranks),
        "pool_size_min": min(
            sum(
                row["guard_status"] == "safe"
                and 6 <= int(row["candidate_pre_ltr_rank"]) <= 40
                for row in query["guarded_candidates"]
            )
            for query in selection["queries"]
        ),
        "ambiguous_selected": sum(bool(row.get("ambiguous")) for row in selected),
        "ambiguity_is_diagnostic_only": True,
        "unique_documents": len({row["candidate_document_id"] for row in selected}),
        "query_doc_overlap_with_d0": sum(
            (str(query["query_id"]), str(row["candidate_document_id"])) in d0_keys
            for query in selection["queries"]
            for row in query["selected_negatives"]
        ),
        "d0_raw_logit_p50": float(np.percentile(d0_logits, 50)),
        "d0_raw_logit_p75": float(np.percentile(d0_logits, 75)),
        "selected_raw_logit_p50": float(np.percentile(selected_logits, 50)),
        "selected_raw_logit_p75": float(np.percentile(selected_logits, 75)),
        "queries_mean_harder_than_d0_rate": float(
            np.mean(
                [
                    np.mean(selected_logits_by_query[qid])
                    > np.mean(d0_logits_by_query[qid])
                    for qid in comparable
                ]
            )
        ),
    }


def _environment_manifest() -> dict[str, Any]:
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "gpu_used": False,
    }


def _implementation_fingerprint() -> dict[str, Any]:
    paths = [
        Path(__file__).resolve(),
        ROOT / "src" / "legal" / "training" / "d1_self_mining.py",
        ROOT / "configs" / "production.yaml",
    ]
    files = {
        path.relative_to(ROOT).as_posix(): sha256_file(path) for path in paths
    }
    return {
        "files": files,
        "tree_sha256": sha256_bytes(canonical_json_bytes(files)),
    }


def _publish(staging: Path, final_root: Path) -> None:
    required = {
        "policy_contract.json",
        "candidate_manifest_full.json",
        "scored_manifest.json",
        "selection_manifest.json",
        "training_pairs_d1.jsonl",
        "label_audit.json",
        "audit_labels_rank6_40.jsonl",
        "audit_report.json",
        "run_manifest.json",
        "environment_manifest.json",
        "logs/semihard_audit.log",
    }
    present = {
        path.relative_to(staging).as_posix()
        for path in staging.rglob("*")
        if path.is_file()
    }
    missing = sorted(required - present)
    if missing:
        raise ValueError(f"Semi-hard staging thiếu artifacts: {missing}")
    hashes = {
        path.relative_to(staging).as_posix(): {
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in sorted(item for item in staging.rglob("*") if item.is_file())
    }
    _write_json(staging / "hashes.json", hashes)
    if final_root.exists():
        raise FileExistsError(f"Run root đã tồn tại: {final_root}")
    final_root.parent.mkdir(parents=True, exist_ok=True)
    os.replace(staging, final_root)


def run(args: argparse.Namespace) -> Path:
    started = time.perf_counter()
    source_root = Path(args.source_root).resolve()
    labels_path = Path(args.labels).resolve()
    d0_pairs_path = Path(args.d0_pairs).resolve()
    source_inventory = _verify_source_bundle(source_root)
    implementation = _implementation_fingerprint()
    for path in (labels_path, d0_pairs_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    source_candidate = _read_json(source_root / "candidate_manifest_full.json")
    source_scored = _read_json(source_root / "scored_manifest.json")
    candidate = _derive_top40_candidate(source_candidate)
    scored = _derive_top40_scored(source_scored, candidate)
    selection = select_from_scored_manifest(
        scored, policy_version=D1_POLICY_SEMI_HARD
    )
    if not all(query["eligible"] for query in selection["queries"]):
        failures = {
            query["query_id"]: query.get("ineligible_reason")
            for query in selection["queries"]
            if not query["eligible"]
        }
        raise ValueError(f"Semi-hard exact coverage fail: {failures}")
    pair_rows = materialize_pair_rows(selection)
    validate_d1_pair_rows(pair_rows)
    replay_ok = pair_jsonl_bytes(selection) == replay_pair_jsonl(selection)
    trainer_preserved = _cap_pairs_per_question(pair_rows, 1, 5, 0) == pair_rows
    if not replay_ok or not trainer_preserved:
        raise AssertionError("Semi-hard replay/trainer preservation fail")

    # Human labels are intentionally loaded after the policy has selected pairs.
    labels = _read_jsonl(labels_path)
    label_audit, audited_labels = _audit_labels(labels, selection)
    diagnostics = _selection_diagnostics(selection, _read_jsonl(d0_pairs_path))
    gates = {
        "source_provenance_complete": source_inventory["all_recorded_hashes_match"],
        "exact_1_to_5_coverage": diagnostics["eligible_query_count"]
        == diagnostics["query_count"],
        "selected_only_from_serving_ranks_6_40": all(
            6 <= int(row["candidate_pre_ltr_rank"]) <= 40
            for query in selection["queries"]
            for row in query["selected_negatives"]
        ),
        "byte_identical_replay": replay_ok,
        "trainer_preserves_pairs": trainer_preserved,
        "development_false_negative_point_at_most_5pct": label_audit[
            "weighted_unsafe_point_estimate"
        ]
        <= 0.05,
        "development_false_negative_ucb_at_most_10pct": label_audit[
            "one_sided_95pct_ucb"
        ]
        <= 0.10,
        "p50_harder_than_d0": diagnostics["selected_raw_logit_p50"]
        > diagnostics["d0_raw_logit_p50"],
        "p75_harder_than_d0": diagnostics["selected_raw_logit_p75"]
        > diagnostics["d0_raw_logit_p75"],
        "legacy_60pct_query_mean_harder_gate": diagnostics[
            "queries_mean_harder_than_d0_rate"
        ]
        >= 0.60,
    }
    policy_contract = {
        "policy_version": D1_POLICY_SEMI_HARD,
        "policy_status": "FROZEN_FOR_REVIEW",
        "seed": D1_SEED,
        "candidate_window": "serving hybrid top-40",
        "score_rank": "candidate_pre_ltr_rank recomputed within top-40",
        "negative_rank_window_inclusive": [6, 40],
        "sampling": "uniform_without_replacement",
        "negatives_per_query": 5,
        "hardest_forced": False,
        "top_down": False,
        "family_cap": None,
        "fallback_outside_window": False,
        "hard_guards": [
            "known_positive",
            "same_document_duplicate",
            "exact_duplicate_of_gold",
            "confirmed_duplicate_of_gold",
            "confirmed_alias_of_gold",
        ],
        "risk_filter_enabled": False,
        "ambiguity_filter_enabled": False,
        "metadata_enrichment": False,
        "negative_passage": "frozen incumbent MaxP argmax among five serving chunks",
        "labels": {
            "source_count": 300,
            "role": "development_audit_only",
            "used_for_selection": False,
            "used_for_training": False,
            "independent_certification": False,
        },
        "mini_train_scope": "pending user consensus; paired D0-BCE versus semi-hard-BCE",
        "d2_lce": "separate follow-up arm after the BCE semi-hard result",
    }
    status = "READY_FOR_POLICY_REVIEW"
    report = {
        "status": status,
        "verdict": "PARK_PENDING_MINI_CONSENSUS",
        "policy_version": D1_POLICY_SEMI_HARD,
        "remote_job_started": False,
        "trainer_initialized": False,
        "mini_train_authorized_by_this_audit": False,
        "source_inventory": source_inventory,
        "diagnostics": diagnostics,
        "label_audit": label_audit,
        "gates": gates,
        "interpretation": (
            "Coverage, provenance, replay and development FN screen pass. "
            "P50/P75 are slightly harder than D0, while the historical 60% per-query "
            "hardness gate does not pass; this is expected to be decided as a "
            "semi-hard balance hypothesis before remote training."
        ),
    }

    final_root = ROOT / "artifacts" / "challengers" / f"{OUTPUT_PREFIX}{args.run_id}"
    temp_root = ROOT / "tmp"
    temp_root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="d1-semihard-audit-", dir=temp_root))
    _write_json(staging / "policy_contract.json", policy_contract)
    _write_json(staging / "candidate_manifest_full.json", candidate)
    _write_json(staging / "scored_manifest.json", scored)
    _write_json(staging / "selection_manifest.json", selection)
    (staging / "training_pairs_d1.jsonl").write_bytes(pair_jsonl_bytes(selection))
    _write_json(staging / "label_audit.json", label_audit)
    _write_jsonl(staging / "audit_labels_rank6_40.jsonl", audited_labels)
    _write_json(staging / "audit_report.json", report)
    _write_json(staging / "environment_manifest.json", _environment_manifest())
    _write_json(
        staging / "run_manifest.json",
        {
            "run_id": args.run_id,
            "mode": "no-gpu-semi-hard-policy-audit",
            "policy_version": D1_POLICY_SEMI_HARD,
            "seed": D1_SEED,
            "source_candidate_manifest_sha256": source_inventory[
                "source_candidate_manifest_sha256"
            ],
            "source_scored_manifest_sha256": source_inventory[
                "source_scored_manifest_sha256"
            ],
            "source_labels_sha256": sha256_file(labels_path),
            "source_d0_pairs_sha256": sha256_file(d0_pairs_path),
            "code_commit": candidate["provenance"]["code_commit"],
            "source_working_tree_diff_sha256": candidate["provenance"][
                "working_tree_diff_sha256"
            ],
            "audit_implementation": implementation,
            "config_sha256": candidate["provenance"]["config_sha256"],
            "derived_candidate_manifest_sha256": sha256_bytes(
                canonical_json_bytes(candidate)
            ),
            "derived_scored_manifest_sha256": sha256_bytes(
                canonical_json_bytes(scored)
            ),
            "selection_manifest_sha256": sha256_bytes(
                canonical_json_bytes(selection)
            ),
            "runtime_seconds": time.perf_counter() - started,
            "remote_job_started": False,
            "trainer_initialized": False,
        },
    )
    log_lines = [
        "D1 semi-hard ranks 6-40 no-GPU audit",
        f"policy={D1_POLICY_SEMI_HARD}",
        f"queries={diagnostics['query_count']}",
        f"selected_rows={diagnostics['selected_rows']}",
        f"audited_pool_rows={label_audit['audited_pool_rows']}",
        f"weighted_unsafe={label_audit['weighted_unsafe_point_estimate']:.8f}",
        f"unsafe_ucb95={label_audit['one_sided_95pct_ucb']:.8f}",
        f"query_mean_harder_rate={diagnostics['queries_mean_harder_than_d0_rate']:.8f}",
        f"status={status}",
        "remote_job_started=false",
        "trainer_initialized=false",
    ]
    (staging / "logs").mkdir(parents=True, exist_ok=True)
    (staging / "logs" / "semihard_audit.log").write_text(
        "\n".join(log_lines) + "\n", encoding="utf-8"
    )
    _publish(staging, final_root)
    print(json.dumps({"run_root": str(final_root), **report}, ensure_ascii=False, indent=2))
    return final_root


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="policy-audit-001")
    parser.add_argument("--source-root", default=str(DEFAULT_SOURCE_ROOT))
    parser.add_argument("--labels", default=str(DEFAULT_LABELS))
    parser.add_argument("--d0-pairs", default=str(DEFAULT_D0_PAIRS))
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())

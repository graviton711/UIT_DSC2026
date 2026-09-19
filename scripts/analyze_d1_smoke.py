"""Audit a pulled D1 Kaggle mini-run without loading either model."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from legal.training.d1_self_mining import (
    D1_POLICY_C,
    canonical_json_bytes,
    materialize_pair_rows,
    replay_pair_jsonl,
    select_from_scored_manifest,
    sha256_bytes,
    sha256_file,
    validate_d1_pair_rows,
)


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _loss_summary(state: dict[str, Any]) -> dict[str, Any]:
    rows = [row for row in state.get("log_history", []) if "loss" in row]
    losses = [float(row["loss"]) for row in rows]
    return {
        "global_step": int(state.get("global_step", -1)),
        "epoch": float(state.get("epoch", 0.0)),
        "logged_losses": losses,
        "first_logged_loss": losses[0] if losses else None,
        "last_logged_loss": losses[-1] if losses else None,
        "mean_logged_loss": float(np.mean(losses)) if losses else None,
        "total_flos": float(state.get("total_flos", 0.0)),
        "train_batch_size": int(state.get("train_batch_size", -1)),
    }


def _length_summary(rows: list[dict[str, Any]], label: int) -> dict[str, Any]:
    values = np.asarray(
        [len(str(row["passage"])) for row in rows if int(row["label"]) == label],
        dtype=np.float64,
    )
    return {
        "count": len(values),
        "mean_chars": float(values.mean()) if len(values) else None,
        "p50_chars": float(np.percentile(values, 50)) if len(values) else None,
        "p90_chars": float(np.percentile(values, 90)) if len(values) else None,
    }


def _selection_diagnostics(
    selection: dict[str, Any],
    d0_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    selected = [
        row
        for query in selection["queries"]
        if query.get("eligible")
        for row in query["selected_negatives"]
    ]
    candidate_lookup = {
        (str(query["query_id"]), str(row["candidate_document_id"])): row
        for query in selection["queries"]
        for row in query["guarded_candidates"]
    }
    d0_logits_by_query: dict[str, list[float]] = {}
    for row in d0_rows:
        if int(row["label"]) != 0:
            continue
        query_id = str(row["question_id"])
        candidate = candidate_lookup[(query_id, str(row["document_id"]))]
        d0_logits_by_query.setdefault(query_id, []).append(float(candidate["maxp_raw_logit"]))
    selected_logits_by_query = {
        str(query["query_id"]): [
            float(row["maxp_raw_logit"]) for row in query["selected_negatives"]
        ]
        for query in selection["queries"]
        if query.get("eligible")
    }
    d0_logits = np.asarray(
        [value for values in d0_logits_by_query.values() for value in values],
        dtype=np.float64,
    )
    selected_logits = np.asarray(
        [float(row["maxp_raw_logit"]) for row in selected], dtype=np.float64
    )
    comparable_ids = sorted(set(d0_logits_by_query) & set(selected_logits_by_query))
    query_harder = [
        np.mean(selected_logits_by_query[query_id])
        > np.mean(d0_logits_by_query[query_id])
        for query_id in comparable_ids
    ]
    ess_values: list[float] = []
    for query in selection["queries"]:
        safe_top10 = [
            row
            for row in query["guarded_candidates"]
            if row["guard_status"] == "safe"
            and int(row["candidate_pre_ltr_rank"]) <= 10
        ]
        if not safe_top10:
            continue
        logits = np.asarray([float(row["maxp_raw_logit"]) for row in safe_top10])
        weights = np.exp(logits - logits.max())
        probabilities = weights / weights.sum()
        ess_values.append(float(1.0 / np.square(probabilities).sum()))
    ambiguity_rate = sum(bool(row.get("ambiguous")) for row in selected) / max(
        1, len(selected)
    )
    d0_p50, d0_p75 = np.percentile(d0_logits, [50, 75])
    selected_p50, selected_p75 = np.percentile(selected_logits, [50, 75])
    eligible_queries = sum(bool(query.get("eligible")) for query in selection["queries"])
    requested_queries = len(selection["queries"])
    return {
        "policy": selection["policy_version"],
        "requested_queries": requested_queries,
        "eligible_queries": eligible_queries,
        "complete_1_to_5_rate": eligible_queries / max(1, requested_queries),
        "selected_rows": len(selected),
        "ambiguous_selected": sum(bool(row.get("ambiguous")) for row in selected),
        "ambiguity_rate": ambiguity_rate,
        "unique_documents": len({row["candidate_document_id"] for row in selected}),
        "unique_families": len({row["normalized_instrument_family"] for row in selected}),
        "d0_raw_logit_p50": float(d0_p50),
        "d0_raw_logit_p75": float(d0_p75),
        "selected_raw_logit_p50": float(selected_p50),
        "selected_raw_logit_p75": float(selected_p75),
        "queries_mean_harder_than_d0_rate": float(np.mean(query_harder)),
        "softmax_ess_median_top10_safe": float(np.median(ess_values)),
        "query_doc_overlap_with_d0": len(
            {
                (str(query["query_id"]), str(row["candidate_document_id"]))
                for query in selection["queries"]
                for row in query["selected_negatives"]
            }
            & {
                (str(row["question_id"]), str(row["document_id"]))
                for row in d0_rows
                if int(row["label"]) == 0
            }
        ),
        "gates_without_manual_review": {
            "complete_exact_groups": eligible_queries == requested_queries,
            "ambiguity_at_most_15pct": ambiguity_rate <= 0.15,
            "p50_harder_than_d0": bool(selected_p50 > d0_p50),
            "p75_harder_than_d0": bool(selected_p75 > d0_p75),
            "at_least_60pct_queries_mean_harder": bool(
                float(np.mean(query_harder)) >= 0.60
            ),
        },
    }


def _manual_review_rows(selection: dict[str, Any]) -> list[dict[str, Any]]:
    rows = [
        {
            "query_id": query["query_id"],
            "query": query["query"],
            "all_gold_document_ids": query["all_gold_document_ids"],
            "selected_positive": query["selected_positive"],
            "candidate_document_id": row["candidate_document_id"],
            "candidate_pre_ltr_rank": row["candidate_pre_ltr_rank"],
            "maxp_raw_logit": row["maxp_raw_logit"],
            "selection_bucket": row["selection_bucket"],
            "training_chunk_id": row["training_chunk_id"],
            "training_passage": row["training_passage"],
            "metadata_provenance": row.get("metadata_provenance", {}),
            "normalized_instrument_family": row["normalized_instrument_family"],
            "relation_flags": row.get("relation_flags", []),
            "vintage_flags": row.get("vintage_flags", []),
            "ambiguous": bool(row.get("ambiguous")),
            "ambiguity_reasons": row.get("ambiguity_reasons", []),
            "manual_label": None,
            "manual_notes": None,
        }
        for query in selection["queries"]
        if query.get("eligible")
        for row in query["selected_negatives"]
    ]
    ambiguous = sorted(
        (row for row in rows if row["ambiguous"]),
        key=lambda row: (-float(row["maxp_raw_logit"]), str(row["query_id"])),
    )[:50]
    ambiguous_keys = {
        (row["query_id"], row["candidate_document_id"]) for row in ambiguous
    }
    remaining = [
        row
        for row in rows
        if (row["query_id"], row["candidate_document_id"]) not in ambiguous_keys
    ]
    top5 = sorted(
        (row for row in remaining if int(row["candidate_pre_ltr_rank"]) <= 5),
        key=lambda row: (-float(row["maxp_raw_logit"]), str(row["query_id"])),
    )[:75]
    top5_keys = {(row["query_id"], row["candidate_document_id"]) for row in top5}
    tail = sorted(
        (
            row
            for row in remaining
            if (row["query_id"], row["candidate_document_id"]) not in top5_keys
        ),
        key=lambda row: (
            sha256_bytes(
                f"2026|{row['query_id']}|{row['candidate_document_id']}".encode()
            ),
        ),
    )[:75]
    return [*ambiguous, *top5, *tail]


def analyze(run_root: Path) -> dict[str, Any]:
    required = [
        "run_manifest.json",
        "hashes.json",
        "candidate_manifest.json",
        "scored_manifest.json",
        "selection_manifest.json",
        "training_pairs_d0.jsonl",
        "training_pairs_d1.jsonl",
        "local_metrics.json",
    ]
    missing = [name for name in required if not (run_root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Run thiếu artifact bắt buộc: {missing}")

    hashes = _json(run_root / "hashes.json")
    hash_mismatches: dict[str, dict[str, Any]] = {}
    for relative, metadata in hashes.items():
        path = run_root / relative
        if not path.is_file():
            hash_mismatches[relative] = {
                "expected": metadata["sha256"],
                "observed": None,
            }
            continue
        observed_hash = sha256_file(path)
        if observed_hash != metadata["sha256"]:
            hash_mismatches[relative] = {
                "expected": metadata["sha256"],
                "observed": observed_hash,
            }
    manifest = _json(run_root / "run_manifest.json")
    candidates = _json(run_root / "candidate_manifest.json")
    scored = _json(run_root / "scored_manifest.json")
    selection = _json(run_root / "selection_manifest.json")
    conservative_selection = select_from_scored_manifest(scored, policy_version=D1_POLICY_C)
    conservative_rows = materialize_pair_rows(conservative_selection)
    metrics = _json(run_root / "local_metrics.json")
    d0_rows = _jsonl(run_root / "training_pairs_d0.jsonl")
    d1_rows = _jsonl(run_root / "training_pairs_d1.jsonl")
    validate_d1_pair_rows(d1_rows)

    full_candidate_path = run_root / "candidate_manifest_full.json"
    full_candidates = _json(full_candidate_path) if full_candidate_path.is_file() else None
    candidate_payload = copy.deepcopy(
        full_candidates["queries"] if full_candidates is not None else candidates["queries"]
    )
    for query in candidate_payload:
        for candidate in query["candidates"]:
            candidate.pop("hashes", None)
    candidate_hash = sha256_bytes(canonical_json_bytes(candidate_payload))
    scored_hash = sha256_bytes(canonical_json_bytes(scored))
    pair_replay_matches = (run_root / "training_pairs_d1.jsonl").read_bytes() == replay_pair_jsonl(
        selection
    )

    d0_positives = {
        str(row["question_id"]): (str(row["document_id"]), str(row["chunk_id"]))
        for row in d0_rows
        if int(row["label"]) == 1
    }
    d1_positives = {
        str(row["question_id"]): (str(row["document_id"]), str(row["chunk_id"]))
        for row in d1_rows
        if int(row["label"]) == 1
    }
    d0_negative_docs = {
        (str(row["question_id"]), str(row["document_id"]))
        for row in d0_rows
        if int(row["label"]) == 0
    }
    d1_negative_docs = {
        (str(row["question_id"]), str(row["document_id"]))
        for row in d1_rows
        if int(row["label"]) == 0
    }

    d0_state = _json(
        run_root
        / "models/d0-local-smoke-incumbent/checkpoint-40/trainer_state.json"
    )
    d1_state = _json(
        run_root / "models/d1-p10-challenger/checkpoint-40/trainer_state.json"
    )
    d0_adapter = _json(run_root / "models/d0-local-smoke-incumbent/adapter_config.json")
    d1_adapter = _json(run_root / "models/d1-p10-challenger/adapter_config.json")

    baseline = metrics["baseline_per_query"]
    challenger = metrics["challenger_per_query"]
    rank_changes = [
        {
            "query_id": query_id,
            "baseline_rank": baseline[query_id]["gold_rank"],
            "challenger_rank": challenger[query_id]["gold_rank"],
            "delta_rank": baseline[query_id]["gold_rank"]
            - challenger[query_id]["gold_rank"],
            "crossed_top5": baseline[query_id]["correct_at_5"]
            != challenger[query_id]["correct_at_5"],
        }
        for query_id in sorted(baseline)
        if baseline[query_id]["gold_rank"] != challenger[query_id]["gold_rank"]
    ]
    integrity = {
        "all_recorded_hashes_match": not hash_mismatches,
        "d1_pair_replay_byte_identical": pair_replay_matches,
        "full_candidate_cache_payload_present": full_candidates is not None,
        "candidate_cache_hash_matches": full_candidates is not None
        and candidate_hash
        == candidates["provenance"]["candidate_cache_sha256"],
        "scored_to_selection_hash_matches": scored_hash
        == selection["source_scored_manifest_sha256"],
        "exact_same_pair_count": len(d0_rows) == len(d1_rows),
        "exact_same_positive_map": d0_positives == d1_positives,
        "exact_steps_both_arms": int(d0_state["global_step"])
        == int(d1_state["global_step"])
        == int(manifest["max_steps_per_arm"]),
        "same_adapter_hyperparameters": d0_adapter == d1_adapter,
        "train_shadow_query_ids_disjoint": not (
            set(manifest["mini_train_query_ids"])
            & set(manifest["shadow_query_ids"])
        ),
    }
    integrity_pass = all(integrity.values())
    paired = metrics["paired"]
    p10_diagnostics = _selection_diagnostics(selection, d0_rows)
    conservative_diagnostics = _selection_diagnostics(conservative_selection, d0_rows)
    policy_verdicts = {
        "D1-P10-v1": (
            "PARK"
            if p10_diagnostics["gates_without_manual_review"]["ambiguity_at_most_15pct"]
            else "KILL"
        ),
        "D1-C-v1": (
            "PARK"
            if conservative_diagnostics["gates_without_manual_review"][
                "ambiguity_at_most_15pct"
            ]
            else "KILL"
        ),
    }
    if not integrity_pass:
        evidence_status = "INVALID_PROVENANCE"
    else:
        evidence_status = "VALID_SMOKE"
    if paired["interpretation"] == "clear_local_regression":
        lever_verdict = "KILL"
        next_step = "do not scale D1-P10"
    else:
        lever_verdict = "PARK"
        next_step = (
            "do not scale the current policies; complete the 200-row false-negative review, "
            "define a principled metadata/version guard, and rerun diagnostic selection only"
        )

    return {
        "run_root": str(run_root.resolve()),
        "evidence_status": evidence_status,
        "lever_verdict": lever_verdict,
        "policy_verdicts": policy_verdicts,
        "evidence_level": manifest["evidence_level"],
        "next_step": next_step,
        "integrity": integrity,
        "hash_mismatches": hash_mismatches,
        "paired_metrics": {
            "baseline": metrics["baseline_d0"],
            "challenger": metrics["challenger_d1_p10"],
            "comparison": paired,
            "rank_changes": rank_changes,
        },
        "pair_population": {
            "queries": len(d0_positives),
            "rows_per_arm": len(d0_rows),
            "negative_rows_per_arm": len(d0_negative_docs),
            "negative_query_doc_overlap": len(d0_negative_docs & d1_negative_docs),
            "negative_overlap_rate": len(d0_negative_docs & d1_negative_docs)
            / max(1, len(d1_negative_docs)),
            "d0_positive_lengths": _length_summary(d0_rows, 1),
            "d0_negative_lengths": _length_summary(d0_rows, 0),
            "d1_positive_lengths": _length_summary(d1_rows, 1),
            "d1_negative_lengths": _length_summary(d1_rows, 0),
        },
        "training": {
            "d0": _loss_summary(d0_state),
            "d1": _loss_summary(d1_state),
            "same_learning_rate_schedule": [
                row.get("learning_rate") for row in d0_state["log_history"]
            ]
            == [row.get("learning_rate") for row in d1_state["log_history"]],
        },
        "mining": metrics["d1_mining"],
        "diagnostic_gates": {
            "d1_p10": p10_diagnostics,
            "d1_c": conservative_diagnostics,
            "manual_false_negative_gate": "PENDING_200_ROW_REVIEW",
            "d1_c_pair_rows": len(conservative_rows),
        },
        "provenance": manifest["provenance"],
        "_manual_review_rows": _manual_review_rows(selection),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-root",
        default="artifacts/challengers/d1-local-20260917-kaggle-mini",
    )
    parser.add_argument("--output")
    parser.add_argument("--review-output")
    args = parser.parse_args()
    report = analyze(ROOT / args.run_root)
    review_rows = report.pop("_manual_review_rows")
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        output = ROOT / args.output
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    if args.review_output:
        review_output = ROOT / args.review_output
        review_output.parent.mkdir(parents=True, exist_ok=True)
        review_output.write_bytes(b"".join(canonical_json_bytes(row) for row in review_rows))
    print(rendered, end="")


if __name__ == "__main__":
    main()

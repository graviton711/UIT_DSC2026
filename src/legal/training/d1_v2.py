"""Risk-calibrated safe-band mining for the bounded Direction 1 v2 experiment.

This module is deliberately independent from the historical P10/C selectors.
It contains the no-GPU Phase-A contracts and a pure, replayable selector.  A
missing human-adjudication bundle is a first-class blocked result, never an
invitation to infer labels from scores or metadata.
"""

from __future__ import annotations

import copy
import hashlib
import math
import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from itertools import pairwise
from statistics import NormalDist
from typing import Any

import numpy as np

from legal.training.d1_self_mining import (
    D1_SEED,
    canonical_json_bytes,
    sha256_bytes,
    validate_scored_manifest,
)

D1_V2_POLICY = "D1-v2-RC-SafeBand-v1"
D1_POOL80_POLICY = "D1-v3-RC-SafeBand-Pool80-v1"
SAFE_BAND_POLICIES = frozenset({D1_V2_POLICY, D1_POOL80_POLICY})
D1_V2_SCHEMA = "d1-v2-rc-safeband-v1"
D1_V2_PAIR_CONTRACT = "d1-v2-exact-1-positive-5-negatives-v1"

CALIBRATION_REVIEW_SIZE = 300
CERTIFICATION_REVIEW_SIZE = 480
FAMILY_CAP = 2

LABEL_CLEAR = "clearly_nonrelevant_legal_contrast"
LABEL_UNSAFE = {
    "confirmed_relevant",
    "likely_relevant",
    "unresolved_or_ambiguous",
}
VALID_ADJUDICATION_LABELS = {LABEL_CLEAR, *LABEL_UNSAFE}
NON_HUMAN_REVIEWER_MARKERS = (
    "chatgpt",
    "gpt-",
    "openai",
    "claude",
    "gemini",
    "llm",
    "language-model",
)

RISK_FEATURE_NAMES = (
    "maxp_raw_logit",
    "best_gold_raw_logit",
    "delta_logit",
    "within_query_logit_quantile",
    "candidate_pre_ltr_rank",
    "rrf_rank",
    "rrf_score",
    "sparse_rank",
    "dense_rank",
    "sparse_rank_margin",
    "dense_rank_margin",
    "passage_length_chars",
    "chunk_count",
    "number_year_resolved",
    "family_resolved",
    "identity_ambiguous",
    "has_relation_flag",
    "has_vintage_flag",
    "near_duplicate_score",
    "cross_query_positive_count",
    "max_other_gold_query_similarity",
    "candidate_query_frequency",
    "positive_query_frequency",
)


class MissingGroundTruthError(RuntimeError):
    """Raised before model/trainer initialization when adjudication is absent."""


def _stable_rank_desc(values: Sequence[float]) -> list[int]:
    order = sorted(range(len(values)), key=lambda index: (-values[index], index))
    ranks = [0] * len(values)
    for rank, index in enumerate(order, start=1):
        ranks[index] = rank
    return ranks


def _maxp_chunk(candidate: Mapping[str, Any]) -> Mapping[str, Any]:
    chunk_id = str(candidate["maxp_argmax_chunk_id"])
    matches = [chunk for chunk in candidate["chunks"] if str(chunk["chunk_id"]) == chunk_id]
    if len(matches) != 1:
        raise ValueError(
            f"{candidate.get('candidate_document_id')}: MaxP chunk provenance không unique"
        )
    return matches[0]


def _resolved_identity(candidate: Mapping[str, Any]) -> tuple[bool, list[str]]:
    metadata = candidate.get("metadata_provenance") or {}
    missing: list[str] = []
    if not str(metadata.get("doc_number") or "").strip():
        missing.append("doc_number")
    if metadata.get("year") in (None, ""):
        missing.append("year")
    family = str(candidate.get("normalized_instrument_family") or "")
    if not family or family.startswith("unknown:"):
        missing.append("instrument_family")
    return not missing, missing


def _v2_guard(candidate: Mapping[str, Any], gold_ids: set[str]) -> tuple[str, list[str]]:
    document_id = str(candidate["candidate_document_id"])
    reasons: list[str] = []
    if document_id in gold_ids:
        reasons.append("known_positive")
    if candidate.get("same_document_duplicate"):
        reasons.append("same_document_duplicate")
    if candidate.get("exact_duplicate_of_gold"):
        reasons.append("exact_normalized_duplicate_of_gold")
    if candidate.get("confirmed_duplicate_of_gold"):
        reasons.append("confirmed_consolidated_equivalent")
    if candidate.get("confirmed_alias_of_gold"):
        reasons.append("confirmed_alias_of_gold")
    if reasons:
        return "hard_excluded", reasons

    identity_resolved, missing = _resolved_identity(candidate)
    quarantine: list[str] = []
    if not identity_resolved or candidate.get("ambiguous"):
        quarantine.extend(f"unresolved_{field}" for field in missing)
        quarantine.extend(str(value) for value in candidate.get("ambiguity_reasons", []))
    if candidate.get("near_duplicate_score") is not None:
        quarantine.append("near_duplicate_signal")
    if quarantine:
        return "quarantine", sorted(set(quarantine))
    return "eligible", []


def derive_feature_manifest(
    scored_manifest: Mapping[str, Any],
    *,
    policy_version: str = D1_V2_POLICY,
) -> dict[str, Any]:
    """Derive inspectable v2 features without retriever/model calls."""

    validate_scored_manifest(scored_manifest)
    if policy_version not in SAFE_BAND_POLICIES:
        raise ValueError(f"Safe-band policy không hỗ trợ: {policy_version}")
    candidate_frequency: Counter[str] = Counter()
    positive_frequency: Counter[str] = Counter()
    for query in scored_manifest["queries"]:
        candidate_frequency.update(
            str(candidate["candidate_document_id"]) for candidate in query["candidates"]
        )
        positive_frequency.update(str(value) for value in query["all_gold_document_ids"])

    rows: list[dict[str, Any]] = []
    query_context: dict[str, dict[str, Any]] = {}
    coverage = Counter()
    for query in scored_manifest["queries"]:
        qid = str(query["query_id"])
        gold_ids = {str(value) for value in query["all_gold_document_ids"]}
        best_gold = query.get("best_gold")
        best_gold_logit = (
            float(best_gold["raw_logit"]) if isinstance(best_gold, Mapping) else None
        )
        query_context[qid] = {
            "query": str(query["query"]),
            "all_gold_document_ids": sorted(gold_ids),
            "eligible_in_baseline": bool(query.get("eligible_in_baseline")),
            "ineligible_reason": query.get("ineligible_reason"),
            "selected_positive": copy.deepcopy(query.get("selected_positive")),
            "best_gold": copy.deepcopy(best_gold),
        }
        logits = [float(candidate["maxp_raw_logit"]) for candidate in query["candidates"]]
        logit_ranks = _stable_rank_desc(logits)
        sparse_ranks = [int(candidate["sparse_rank"]) for candidate in query["candidates"]]
        dense_ranks = [int(candidate["dense_rank"]) for candidate in query["candidates"]]
        for index, candidate in enumerate(query["candidates"]):
            document_id = str(candidate["candidate_document_id"])
            guard_status, guard_reasons = _v2_guard(candidate, gold_ids)
            metadata = copy.deepcopy(candidate.get("metadata_provenance") or {})
            identity_resolved, identity_missing = _resolved_identity(candidate)
            family = str(
                candidate.get("normalized_instrument_family") or f"unknown:{document_id}"
            )
            maxp_chunk = _maxp_chunk(candidate)
            raw_logit = float(candidate["maxp_raw_logit"])
            query_size = len(logits)
            quantile = (
                1.0 - (logit_ranks[index] - 1) / (query_size - 1)
                if query_size > 1
                else 1.0
            )
            relation_flags = [str(value) for value in candidate.get("relation_flags", [])]
            vintage_flags = [str(value) for value in candidate.get("vintage_flags", [])]
            near_duplicate = candidate.get("near_duplicate_score")
            number_year_resolved = bool(
                str(metadata.get("doc_number") or "").strip()
                and metadata.get("year") not in (None, "")
            )
            row = {
                "query_id": qid,
                "query": str(query["query"]),
                "query_text_sha256": query.get("query_text_sha256"),
                "all_gold_document_ids": sorted(gold_ids),
                "eligible_in_baseline": bool(query.get("eligible_in_baseline")),
                "document_id": document_id,
                "is_known_positive": document_id in gold_ids,
                "guard_status": guard_status,
                "guard_reasons": guard_reasons,
                "maxp_raw_logit": raw_logit,
                "maxp_sigmoid_score": float(candidate["maxp_sigmoid_score"]),
                "best_gold_raw_logit": best_gold_logit,
                "delta_logit": (
                    raw_logit - best_gold_logit if best_gold_logit is not None else None
                ),
                "within_query_logit_rank": logit_ranks[index],
                "within_query_logit_quantile": quantile,
                "candidate_pre_ltr_rank": int(candidate["candidate_pre_ltr_rank"]),
                "serving_score": float(candidate["serving_score"]),
                "rrf_rank": int(candidate["rrf_rank"]),
                "rrf_score": float(candidate["rrf_score"]),
                "sparse_rank": sparse_ranks[index],
                "dense_rank": dense_ranks[index],
                "sparse_rank_margin": float(sparse_ranks[index] - min(sparse_ranks)),
                "dense_rank_margin": float(dense_ranks[index] - min(dense_ranks)),
                "maxp_chunk_id": str(maxp_chunk["chunk_id"]),
                "maxp_chunk_text_sha256": str(maxp_chunk["chunk_text_sha256"]),
                "maxp_passage": str(maxp_chunk["chunk_text"]),
                "maxp_passage_length_chars": len(str(maxp_chunk["chunk_text"])),
                "passage_length_chars": len(str(maxp_chunk["chunk_text"])),
                "chunk_count": len(candidate["chunks"]),
                "maxp_provenance": {
                    "argmax_chunk_id": str(candidate["maxp_argmax_chunk_id"]),
                    "argmax_chunk_text_sha256": str(
                        candidate["maxp_argmax_chunk_text_sha256"]
                    ),
                    "raw_logit": raw_logit,
                    "chunk_count": len(candidate["chunks"]),
                },
                "document_type": metadata.get("doc_type"),
                "document_number": metadata.get("doc_number"),
                "document_year": metadata.get("year"),
                "authority": candidate.get("authority"),
                "effective_date": candidate.get("effective_date"),
                "normalized_instrument_family": family,
                "number_year_resolved": number_year_resolved,
                "family_resolved": not family.startswith("unknown:"),
                "identity_resolved": identity_resolved,
                "identity_ambiguous": bool(candidate.get("ambiguous")),
                "identity_missing_fields": identity_missing,
                "relation_flags": relation_flags,
                "vintage_flags": vintage_flags,
                "near_duplicate_score": near_duplicate,
                "cross_query_positive_count": int(positive_frequency[document_id]),
                "max_other_gold_query_similarity": None,
                "candidate_query_frequency": int(candidate_frequency[document_id]),
                "positive_query_frequency": int(positive_frequency[document_id]),
                "selected_negative_frequency": None,
                "feature_missingness": {
                    "authority": candidate.get("authority") in (None, ""),
                    "effective_date": candidate.get("effective_date") in (None, ""),
                    "relation_edges": not relation_flags,
                    "vintage_edges": not vintage_flags,
                    "near_duplicate_score": near_duplicate is None,
                    "max_other_gold_query_similarity": True,
                    "selected_negative_frequency": True,
                },
            }
            rows.append(row)
            coverage["rows"] += 1
            coverage[f"guard_{guard_status}"] += 1
            coverage["number_year_resolved" if number_year_resolved else "number_year_unresolved"] += 1
            coverage["family_resolved" if row["family_resolved"] else "family_unresolved"] += 1
            coverage["relation_covered" if relation_flags else "relation_uncovered"] += 1
            coverage["vintage_covered" if vintage_flags else "vintage_uncovered"] += 1

    return {
        "schema_version": D1_V2_SCHEMA,
        "manifest_type": "features",
        "policy_version": policy_version,
        "seed": D1_SEED,
        "source_scored_manifest_sha256": sha256_bytes(
            canonical_json_bytes(scored_manifest)
        ),
        "provenance": copy.deepcopy(scored_manifest["provenance"]),
        "feature_names": list(RISK_FEATURE_NAMES),
        "coverage": dict(sorted(coverage.items())),
        "query_context": query_context,
        "rows": rows,
    }


def _review_stratum(row: Mapping[str, Any]) -> str:
    if row.get("relation_flags") or row.get("vintage_flags"):
        return "legal_relation_or_vintage"
    if row.get("guard_status") == "quarantine" or not row.get("identity_resolved"):
        return "metadata_missing_or_ambiguous"
    if float(row.get("within_query_logit_quantile") or 0.0) >= 0.9:
        return "upper_logit_decile"
    if int(row.get("cross_query_positive_count") or 0) > 0:
        return "cross_query_warning"
    if int(row.get("candidate_query_frequency") or 0) > 1:
        return "candidate_hub"
    return "ordinary_candidate"


def _sample_stratified(
    rows: Sequence[Mapping[str, Any]],
    size: int,
    *,
    phase: str,
    excluded_keys: set[tuple[str, str]] | None = None,
) -> list[dict[str, Any]]:
    excluded_keys = excluded_keys or set()
    pools: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (str(row["query_id"]), str(row["document_id"]))
        if key in excluded_keys or row.get("is_known_positive"):
            continue
        if row.get("guard_status") == "hard_excluded":
            continue
        pools[_review_stratum(row)].append(row)
    available = sum(len(values) for values in pools.values())
    if available < size:
        raise ValueError(f"{phase}: chỉ có {available} rows reviewable, cần {size}")
    for stratum, values in pools.items():
        values.sort(
            key=lambda row: hashlib.sha256(
                f"{D1_SEED}|{D1_V2_POLICY}|{phase}|{stratum}|"
                f"{row['query_id']}|{row['document_id']}".encode()
            ).hexdigest()
        )

    strata = sorted(pools)
    target = {stratum: 0 for stratum in strata}
    # Guaranteed pilot coverage where possible, followed by proportional fill.
    minimum = min(20, size // max(1, len(strata)))
    for stratum in strata:
        target[stratum] = min(minimum, len(pools[stratum]))
    remaining = size - sum(target.values())
    while remaining:
        eligible = [s for s in strata if target[s] < len(pools[s])]
        if not eligible:
            raise AssertionError("Review allocation exhausted unexpectedly")
        chosen = max(
            eligible,
            key=lambda s: (len(pools[s]) / (target[s] + 1), -strata.index(s)),
        )
        target[chosen] += 1
        remaining -= 1

    selected: list[dict[str, Any]] = []
    for stratum in strata:
        population_n = len(pools[stratum])
        sample_n = target[stratum]
        probability = sample_n / population_n
        for source in pools[stratum][:sample_n]:
            selected.append(
                {
                    "review_contract": "d1-v2-human-adjudication-v1",
                    "sample_phase": phase,
                    "stratum": stratum,
                    "stratum_population_n": population_n,
                    "stratum_sample_n": sample_n,
                    "inclusion_probability": probability,
                    "sampling_weight": 1.0 / probability,
                    "query_id": source["query_id"],
                    "query": source["query"],
                    "all_gold_document_ids": source["all_gold_document_ids"],
                    "document_id": source["document_id"],
                    "maxp_chunk_id": source["maxp_chunk_id"],
                    "maxp_raw_logit": source["maxp_raw_logit"],
                    "best_gold_raw_logit": source["best_gold_raw_logit"],
                    "delta_logit": source["delta_logit"],
                    "candidate_pre_ltr_rank": source["candidate_pre_ltr_rank"],
                    "maxp_passage": source["maxp_passage"],
                    "maxp_chunk_text_sha256": source["maxp_chunk_text_sha256"],
                    "metadata": {
                        "document_type": source["document_type"],
                        "document_number": source["document_number"],
                        "document_year": source["document_year"],
                        "family": source["normalized_instrument_family"],
                        "relation_flags": source["relation_flags"],
                        "vintage_flags": source["vintage_flags"],
                        "identity_missing_fields": source["identity_missing_fields"],
                    },
                    "adjudication_label": None,
                    "reviewer_1_id": None,
                    "reviewer_1_type": None,
                    "reviewer_1_label": None,
                    "reviewer_2_id": None,
                    "reviewer_2_type": None,
                    "reviewer_2_label": None,
                    "adjudicator_id": None,
                    "adjudicator_type": None,
                    "adjudicated_at": None,
                    "adjudication_attestation": None,
                    "reviewed_at": None,
                    "rationale": None,
                }
            )
    selected.sort(
        key=lambda row: hashlib.sha256(
            f"{D1_SEED}|{phase}|{row['query_id']}|{row['document_id']}".encode()
        ).hexdigest()
    )
    return selected


def build_review_artifacts(feature_manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Create independent review queues without creating proxy labels.

    The certification queue is explicitly a reserve until a calibrated policy
    has been frozen.  It cannot be reported as the final selected-policy audit.
    """

    rows = list(feature_manifest["rows"])
    calibration = _sample_stratified(
        rows, CALIBRATION_REVIEW_SIZE, phase="calibration_development"
    )
    calibration_keys = {
        (str(row["query_id"]), str(row["document_id"])) for row in calibration
    }
    certification = _sample_stratified(
        rows,
        CERTIFICATION_REVIEW_SIZE,
        phase="certification_reserve_pending_frozen_policy",
        excluded_keys=calibration_keys,
    )
    certification_keys = {
        (str(row["query_id"]), str(row["document_id"])) for row in certification
    }
    if calibration_keys & certification_keys:
        raise AssertionError("Calibration/certification review queues overlap")
    return {
        "schema_version": D1_V2_SCHEMA,
        "policy_version": D1_V2_POLICY,
        "source_feature_manifest_sha256": sha256_bytes(
            canonical_json_bytes(feature_manifest)
        ),
        "calibration": calibration,
        "certification_reserve": certification,
        "certification_status": (
            "PENDING_POLICY_FREEZE: redraw/confirm against selected-policy universe"
        ),
    }


def audit_adjudications(
    review_artifacts: Mapping[str, Any],
    label_rows: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """Audit labels against the frozen review keys; never infer missing labels."""

    supplied: dict[tuple[str, str], Mapping[str, Any]] = {}
    invalid: list[dict[str, Any]] = []
    for row in label_rows:
        key = (str(row.get("query_id", "")), str(row.get("document_id", "")))
        label = row.get("adjudication_label")
        if not all(key) or label not in VALID_ADJUDICATION_LABELS:
            invalid.append({"key": key, "reason": "invalid_key_or_frozen_label"})
            continue
        reviewer_id = str(
            row.get("reviewer_1_id") or row.get("reviewer_id") or ""
        ).strip()
        reviewer_type = str(
            row.get("reviewer_1_type") or row.get("reviewer_type") or ""
        ).strip().lower()
        adjudicator_id = str(row.get("adjudicator_id") or "").strip()
        adjudicator_type = str(row.get("adjudicator_type") or "").strip().lower()
        human_reviewer = bool(reviewer_id) and reviewer_type == "human" and not any(
            marker in reviewer_id.lower() for marker in NON_HUMAN_REVIEWER_MARKERS
        )
        human_adjudicator = (
            bool(adjudicator_id)
            and adjudicator_type == "human"
            and not any(
                marker in adjudicator_id.lower()
                for marker in NON_HUMAN_REVIEWER_MARKERS
            )
        )
        if human_adjudicator and not (
            str(row.get("adjudicated_at") or "").strip()
            and str(row.get("adjudication_attestation") or "").strip()
        ):
            invalid.append(
                {"key": key, "reason": "missing_human_adjudication_attestation"}
            )
            continue
        if not reviewer_id and not adjudicator_id:
            invalid.append({"key": key, "reason": "missing_reviewer_provenance"})
            continue
        if not (human_reviewer or human_adjudicator):
            invalid.append({"key": key, "reason": "non_human_reviewer"})
            continue
        if key in supplied:
            invalid.append({"key": key, "reason": "duplicate_adjudication"})
            continue
        supplied[key] = row

    expected_calibration = {
        (str(row["query_id"]), str(row["document_id"]))
        for row in review_artifacts["calibration"]
    }
    expected_certification = {
        (str(row["query_id"]), str(row["document_id"]))
        for row in review_artifacts["certification_reserve"]
    }
    missing_calibration = sorted(expected_calibration - supplied.keys())
    missing_certification = sorted(expected_certification - supplied.keys())
    calibration_complete = not invalid and not missing_calibration
    certification_complete = not invalid and not missing_certification
    complete = calibration_complete and certification_complete
    if complete:
        verdict = "READY_FOR_RISK_CALIBRATION"
    elif calibration_complete:
        verdict = "CALIBRATION_READY_CERTIFICATION_PENDING"
    else:
        verdict = "BLOCKED_MISSING_GROUND_TRUTH"
    return {
        "schema_version": D1_V2_SCHEMA,
        "manifest_type": "label_audit",
        "required_calibration": len(expected_calibration),
        "required_certification_reserve": len(expected_certification),
        "valid_supplied": len(supplied),
        "missing_calibration_count": len(missing_calibration),
        "missing_certification_count": len(missing_certification),
        "missing_calibration_keys": [list(key) for key in missing_calibration],
        "missing_certification_keys": [list(key) for key in missing_certification],
        "invalid_rows": invalid,
        "calibration_complete": calibration_complete,
        "certification_complete": certification_complete,
        "complete": complete,
        "verdict": verdict,
    }


def require_complete_adjudications(label_audit: Mapping[str, Any]) -> None:
    if not label_audit.get("complete"):
        raise MissingGroundTruthError(
            "BLOCKED_BEFORE_MINI: MISSING_CALIBRATION_GROUND_TRUTH"
        )


def _feature_matrix(rows: Sequence[Mapping[str, Any]]) -> np.ndarray:
    matrix: list[list[float]] = []
    for row in rows:
        values: list[float] = []
        for name in RISK_FEATURE_NAMES:
            value = row.get(name)
            if isinstance(value, bool):
                values.append(float(value))
            elif value is None:
                values.append(float("nan"))
            else:
                values.append(float(value))
        matrix.append(values)
    return np.asarray(matrix, dtype=np.float64)


def _calibration_bins(y_true: np.ndarray, probabilities: np.ndarray) -> list[dict[str, Any]]:
    bins: list[dict[str, Any]] = []
    edges = np.linspace(0.0, 1.0, 11)
    for index, (lower, upper) in enumerate(pairwise(edges)):
        mask = (probabilities >= lower) & (
            probabilities <= upper if index == 9 else probabilities < upper
        )
        if not np.any(mask):
            continue
        bins.append(
            {
                "lower": float(lower),
                "upper": float(upper),
                "count": int(mask.sum()),
                "mean_predicted": float(probabilities[mask].mean()),
                "observed_unsafe": float(y_true[mask].mean()),
            }
        )
    return bins


def fit_risk_model(
    feature_rows: Sequence[Mapping[str, Any]],
    adjudications: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Fit L2 logistic -> isotonic and report cross-fitted safety diagnostics."""

    try:
        from sklearn.calibration import calibration_curve
        from sklearn.impute import SimpleImputer
        from sklearn.isotonic import IsotonicRegression
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import confusion_matrix, precision_recall_curve
        from sklearn.model_selection import StratifiedKFold, cross_val_predict
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:  # pragma: no cover - dependency gate on Kaggle
        raise RuntimeError("D1-v2 risk model cần scikit-learn") from exc

    by_key = {
        (str(row["query_id"]), str(row["document_id"])): row for row in feature_rows
    }
    joined_features: list[Mapping[str, Any]] = []
    labels: list[int] = []
    weights: list[float] = []
    for label_row in adjudications:
        label = label_row.get("adjudication_label")
        if label not in VALID_ADJUDICATION_LABELS:
            raise ValueError(f"Nhãn ngoài frozen taxonomy: {label}")
        key = (str(label_row["query_id"]), str(label_row["document_id"]))
        if key not in by_key:
            raise ValueError(f"Adjudication không có feature row: {key}")
        joined_features.append(by_key[key])
        labels.append(int(label in LABEL_UNSAFE))
        weights.append(float(label_row.get("sampling_weight", 1.0)))
    y = np.asarray(labels, dtype=np.int64)
    if len(y) < CALIBRATION_REVIEW_SIZE or len(np.unique(y)) != 2:
        raise ValueError("Calibration cần >=300 nhãn và có cả safe/unsafe classes")
    x = _feature_matrix(joined_features)
    class_counts = np.bincount(y, minlength=2)
    folds = min(5, int(class_counts.min()))
    if folds < 2:
        raise ValueError("Không đủ examples mỗi class cho cross-fitting")
    base = make_pipeline(
        SimpleImputer(
            strategy="median", add_indicator=True, keep_empty_features=True
        ),
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=2000, random_state=D1_SEED),
    )
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=D1_SEED)
    raw_oof = cross_val_predict(
        base, x, y, cv=splitter, method="predict_proba", n_jobs=1
    )[:, 1]
    calibrated_oof = np.empty_like(raw_oof)
    for train_index, test_index in splitter.split(x, y):
        calibrator = IsotonicRegression(out_of_bounds="clip")
        calibrator.fit(raw_oof[train_index], y[train_index], sample_weight=np.asarray(weights)[train_index])
        calibrated_oof[test_index] = calibrator.predict(raw_oof[test_index])
    base.fit(x, y, logisticregression__sample_weight=np.asarray(weights))
    final_raw = base.predict_proba(x)[:, 1]
    final_iso = IsotonicRegression(out_of_bounds="clip")
    final_iso.fit(final_raw, y, sample_weight=np.asarray(weights))
    precision, recall, pr_thresholds = precision_recall_curve(y, calibrated_oof)
    operating_points: list[dict[str, Any]] = []
    for threshold in (0.01, 0.03, 0.05, 0.10, 0.20, 0.50):
        predicted = (calibrated_oof >= threshold).astype(np.int64)
        matrix = confusion_matrix(y, predicted, labels=[0, 1])
        operating_points.append(
            {"threshold": threshold, "confusion_matrix": matrix.tolist()}
        )
    # Persist enough state to replay predictions without pickles.
    imputer = base.named_steps["simpleimputer"]
    scaler = base.named_steps["standardscaler"]
    logistic = base.named_steps["logisticregression"]
    return {
        "schema_version": D1_V2_SCHEMA,
        "model_type": "L2LogisticRegression+IsotonicRegression",
        "feature_names": list(RISK_FEATURE_NAMES),
        "sample_count": len(y),
        "unsafe_count": int(y.sum()),
        "cross_fitted_brier": float(np.mean((calibrated_oof - y) ** 2)),
        "calibration_bins": _calibration_bins(y, calibrated_oof),
        "calibration_curve": {
            "observed": calibration_curve(y, calibrated_oof, n_bins=10)[0].tolist(),
            "predicted": calibration_curve(y, calibrated_oof, n_bins=10)[1].tolist(),
        },
        "precision_recall": {
            "precision": precision.tolist(),
            "recall": recall.tolist(),
            "thresholds": pr_thresholds.tolist(),
        },
        "operating_points": operating_points,
        "replay_state": {
            "imputer_statistics": [
                float(value) if np.isfinite(value) else None
                for value in np.asarray(imputer.statistics_, dtype=np.float64)
            ],
            "imputer_indicator_features": (
                np.asarray(imputer.indicator_.features_).tolist()
                if getattr(imputer, "indicator_", None) is not None
                else []
            ),
            "scaler_mean": np.asarray(scaler.mean_).tolist(),
            "scaler_scale": np.asarray(scaler.scale_).tolist(),
            "logistic_coef": np.asarray(logistic.coef_[0]).tolist(),
            "logistic_intercept": float(logistic.intercept_[0]),
            "isotonic_x_thresholds": np.asarray(final_iso.X_thresholds_).tolist(),
            "isotonic_y_thresholds": np.asarray(final_iso.y_thresholds_).tolist(),
        },
        "oof_predictions": [
            {
                "query_id": row["query_id"],
                "document_id": row["document_id"],
                "unsafe": int(target),
                "risk": float(risk),
                "sampling_weight": float(weight),
                "delta_logit": row.get("delta_logit"),
            }
            for row, target, risk, weight in zip(
                joined_features, y, calibrated_oof, weights
            )
        ],
    }


def _isotonic_predict(value: float, xs: Sequence[float], ys: Sequence[float]) -> float:
    return float(np.interp(value, np.asarray(xs), np.asarray(ys)))


def apply_risk_model(
    feature_manifest: Mapping[str, Any], model_artifact: Mapping[str, Any]
) -> dict[str, Any]:
    state = model_artifact["replay_state"]
    x = _feature_matrix(feature_manifest["rows"])
    serialized_statistics = list(state["imputer_statistics"])
    valid_statistics = np.asarray(
        [value is not None for value in serialized_statistics], dtype=bool
    )
    statistics = np.asarray(
        [0.0 if value is None else float(value) for value in serialized_statistics],
        dtype=np.float64,
    )
    missing = np.isnan(x)
    x = np.where(missing, statistics, x)
    # sklearn drops columns that were entirely missing during fit, then appends
    # their missingness indicators. Reproduce that transform exactly.
    x = x[:, valid_statistics]
    indicator_features = [int(value) for value in state["imputer_indicator_features"]]
    if indicator_features:
        x = np.concatenate([x, missing[:, indicator_features].astype(float)], axis=1)
    mean = np.asarray(state["scaler_mean"], dtype=np.float64)
    scale = np.asarray(state["scaler_scale"], dtype=np.float64)
    scaled = (x - mean) / np.where(scale == 0.0, 1.0, scale)
    logits = scaled @ np.asarray(state["logistic_coef"], dtype=np.float64)
    logits += float(state["logistic_intercept"])
    raw = 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))
    risk = [
        _isotonic_predict(
            float(value), state["isotonic_x_thresholds"], state["isotonic_y_thresholds"]
        )
        for value in raw
    ]
    rows = [
        {
            "query_id": source["query_id"],
            "document_id": source["document_id"],
            "raw_logistic_probability": float(raw_value),
            "calibrated_unsafe_risk": float(risk_value),
        }
        for source, raw_value, risk_value in zip(feature_manifest["rows"], raw, risk)
    ]
    policy_version = str(feature_manifest.get("policy_version", D1_V2_POLICY))
    if policy_version not in SAFE_BAND_POLICIES:
        raise ValueError(f"Safe-band policy không hỗ trợ: {policy_version}")
    return {
        "schema_version": D1_V2_SCHEMA,
        "manifest_type": "risk_predictions",
        "policy_version": policy_version,
        "source_feature_manifest_sha256": sha256_bytes(
            canonical_json_bytes(feature_manifest)
        ),
        "risk_model_sha256": sha256_bytes(canonical_json_bytes(model_artifact)),
        "rows": rows,
    }


def one_sided_wilson_upper(unsafe: int, total: int, confidence: float = 0.95) -> float:
    if total <= 0:
        return 1.0
    z = NormalDist().inv_cdf(confidence)
    p = unsafe / total
    denominator = 1.0 + z * z / total
    centre = p + z * z / (2.0 * total)
    radius = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)
    return min(1.0, (centre + radius) / denominator)


def _one_sided_wilson_rate_upper(
    point_estimate: float, effective_n: float, confidence: float = 0.95
) -> float:
    if effective_n <= 0:
        return 1.0
    z = NormalDist().inv_cdf(confidence)
    p = min(1.0, max(0.0, point_estimate))
    denominator = 1.0 + z * z / effective_n
    centre = p + z * z / (2.0 * effective_n)
    radius = z * math.sqrt(
        (p * (1.0 - p) + z * z / (4.0 * effective_n)) / effective_n
    )
    return min(1.0, (centre + radius) / denominator)


def choose_threshold_grid(model_artifact: Mapping[str, Any]) -> dict[str, Any]:
    """Freeze a risk/delta grid point meeting the registered 3%/5% gate."""

    rows = model_artifact["oof_predictions"]
    risks = np.asarray([float(row["risk"]) for row in rows], dtype=np.float64)
    deltas = np.asarray(
        [float(row["delta_logit"]) for row in rows if row.get("delta_logit") is not None],
        dtype=np.float64,
    )
    if not len(deltas):
        raise ValueError("Threshold grid thiếu positive-relative delta labels")
    risk_quantiles = sorted(
        {float(value) for value in np.quantile(risks, np.linspace(0.1, 0.9, 17))}
    )
    delta_quantiles = sorted(
        {float(value) for value in np.quantile(deltas, np.linspace(0.1, 0.9, 17))}
    )
    grid_size = len(risk_quantiles) * len(delta_quantiles)
    familywise_alpha = 0.05
    per_test_confidence = 1.0 - familywise_alpha / grid_size
    decisions: list[dict[str, Any]] = []
    for risk_threshold in risk_quantiles:
        for delta_upper in delta_quantiles:
            selected = [
                row
                for row in rows
                if float(row["risk"]) <= risk_threshold
                and row.get("delta_logit") is not None
                and float(row["delta_logit"]) <= delta_upper
            ]
            weights = np.asarray(
                [float(row.get("sampling_weight", 1.0)) for row in selected],
                dtype=np.float64,
            )
            targets = np.asarray(
                [float(row["unsafe"]) for row in selected], dtype=np.float64
            )
            if len(selected) and float(weights.sum()) > 0.0:
                point = float(np.average(targets, weights=weights))
                effective_n = float(weights.sum() ** 2 / np.square(weights).sum())
                unsafe = int(targets.sum())
            else:
                point, effective_n, unsafe = 1.0, 0.0, 0
            ucb = _one_sided_wilson_rate_upper(
                point, effective_n, confidence=per_test_confidence
            )
            decisions.append(
                {
                    "risk_threshold": risk_threshold,
                    "delta_upper": delta_upper,
                    "selected_labels": len(selected),
                    "kish_effective_n": effective_n,
                    "unsafe_count": unsafe,
                    "weighted_unsafe_point_estimate": point,
                    "familywise_one_sided_ucb": ucb,
                    "per_test_confidence": per_test_confidence,
                    "passes_safety": point <= 0.03 and ucb <= 0.05,
                }
            )
    passing = [row for row in decisions if row["passes_safety"]]
    chosen = (
        max(
            passing,
            key=lambda row: (
                row["selected_labels"],
                row["delta_upper"],
                row["risk_threshold"],
            ),
        )
        if passing
        else None
    )
    return {
        "schema_version": D1_V2_SCHEMA,
        "manifest_type": "threshold_grid",
        "policy_version": D1_V2_POLICY,
        "risk_model_sha256": sha256_bytes(canonical_json_bytes(model_artifact)),
        "multiple_testing_control": {
            "method": "Bonferroni",
            "familywise_alpha": familywise_alpha,
            "grid_size": grid_size,
            "per_test_confidence": per_test_confidence,
        },
        "grid": decisions,
        "chosen": chosen,
        "status": "FROZEN" if chosen else "NO_SAFE_OPERATING_POINT",
    }


def select_safe_band(
    feature_manifest: Mapping[str, Any],
    risk_manifest: Mapping[str, Any],
    threshold_artifact: Mapping[str, Any],
    d0_negative_document_ids: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    """Pure deterministic safe-band selection with no cap/threshold fallback."""

    policy_version = str(feature_manifest.get("policy_version", D1_V2_POLICY))
    if policy_version not in SAFE_BAND_POLICIES:
        raise ValueError(f"Safe-band policy không hỗ trợ: {policy_version}")
    if risk_manifest.get("policy_version", policy_version) != policy_version:
        raise ValueError("Feature/risk policy mismatch")
    chosen_threshold = threshold_artifact.get("chosen")
    if not chosen_threshold:
        raise ValueError("D1-v2 không có frozen safe operating point")
    risk_by_key = {
        (str(row["query_id"]), str(row["document_id"])): float(
            row["calibrated_unsafe_risk"]
        )
        for row in risk_manifest["rows"]
    }
    rows_by_query: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in feature_manifest["rows"]:
        rows_by_query[str(row["query_id"])].append(row)
    output_queries: list[dict[str, Any]] = []
    risk_threshold = float(chosen_threshold["risk_threshold"])
    delta_upper = float(chosen_threshold["delta_upper"])
    query_context = feature_manifest.get("query_context", {})
    for qid, rows in rows_by_query.items():
        d0_ids = {str(value) for value in d0_negative_document_ids.get(qid, [])}
        d0_logits = [
            float(row["maxp_raw_logit"]) for row in rows if str(row["document_id"]) in d0_ids
        ]
        if len(d0_logits) != 5:
            output_queries.append(
                {
                    "query_id": qid,
                    "eligible": False,
                    "ineligible_reason": "missing_exact_five_d0_hardness_anchors",
                    "selected_negatives": [],
                }
            )
            continue
        lower_edge = float(np.median(np.asarray(d0_logits)))
        decisions: list[dict[str, Any]] = []
        safe_pool: list[dict[str, Any]] = []
        for source in rows:
            row = copy.deepcopy(source)
            key = (qid, str(row["document_id"]))
            risk = risk_by_key[key]
            reasons: list[str] = []
            if row["guard_status"] != "eligible":
                reasons.append(f"guard:{row['guard_status']}")
            if float(row["maxp_raw_logit"]) < lower_edge:
                reasons.append("below_d0_median_lower_edge")
            if row.get("delta_logit") is None or float(row["delta_logit"]) > delta_upper:
                reasons.append("above_positive_relative_upper_edge")
            if risk > risk_threshold:
                reasons.append("above_frozen_risk_threshold")
            row["calibrated_unsafe_risk"] = risk
            row["safe_band_lower_edge"] = lower_edge
            row["safe_band_upper_delta"] = delta_upper
            row["safe_band_included"] = not reasons
            row["safe_band_exclusion_reasons"] = reasons
            decisions.append(row)
            if not reasons:
                safe_pool.append(row)
        safe_pool.sort(key=lambda row: str(row["document_id"]))
        rng_seed = int.from_bytes(
            hashlib.sha256(f"{D1_SEED}|{qid}|{policy_version}".encode()).digest()[:8],
            "big",
        )
        rng = random.Random(rng_seed)
        rng.shuffle(safe_pool)
        selected: list[dict[str, Any]] = []
        family_counts: Counter[str] = Counter()
        for row in safe_pool:
            family = str(row["normalized_instrument_family"])
            if family_counts[family] >= FAMILY_CAP:
                continue
            selected.append(row)
            family_counts[family] += 1
            if len(selected) == 5:
                break
        if len(selected) != 5:
            output_queries.append(
                {
                    "query_id": qid,
                    "eligible": False,
                    "ineligible_reason": "fewer_than_five_after_frozen_band_and_family_cap",
                    "safe_band_lower_edge": lower_edge,
                    "safe_band_upper_delta": delta_upper,
                    "risk_threshold": risk_threshold,
                    "candidate_decisions": decisions,
                    "selected_negatives": [],
                }
            )
            continue
        for index, row in enumerate(selected, start=1):
            row["selection_index"] = index
            row["selection_bucket"] = "uniform_rc_safe_band"
            row["rng_seed"] = rng_seed
            row["sampling_pool_size"] = len(safe_pool)
            row["sampling_probability"] = 5.0 / len(safe_pool)
            row["training_chunk_id"] = row["maxp_chunk_id"]
            row["training_passage"] = row["maxp_passage"]
            row["training_passage_sha256"] = row["maxp_chunk_text_sha256"]
        output_queries.append(
            {
                "query_id": qid,
                "query": rows[0]["query"],
                "all_gold_document_ids": rows[0]["all_gold_document_ids"],
                "selected_positive": copy.deepcopy(
                    query_context.get(qid, {}).get("selected_positive")
                ),
                "eligible": True,
                "ineligible_reason": None,
                "safe_band_lower_edge": lower_edge,
                "safe_band_upper_delta": delta_upper,
                "risk_threshold": risk_threshold,
                "candidate_decisions": decisions,
                "selected_negatives": selected,
            }
        )
    return {
        "schema_version": D1_V2_SCHEMA,
        "manifest_type": "selection",
        "policy_version": policy_version,
        "seed": D1_SEED,
        "source_feature_manifest_sha256": sha256_bytes(
            canonical_json_bytes(feature_manifest)
        ),
        "source_risk_manifest_sha256": sha256_bytes(canonical_json_bytes(risk_manifest)),
        "threshold_artifact_sha256": sha256_bytes(
            canonical_json_bytes(threshold_artifact)
        ),
        "queries": output_queries,
    }


def evaluate_phase_a_grid(
    feature_manifest: Mapping[str, Any],
    risk_manifest: Mapping[str, Any],
    threshold_grid: Mapping[str, Any],
    d0_negative_document_ids: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    """Evaluate every pre-registered safety-passing operating point.

    This uses no human certification labels and never mutates the grid after
    seeing results.  It identifies whether safety, exact coverage and hardness
    are jointly feasible before any trainer/model initialization.
    """

    policy_version = str(feature_manifest.get("policy_version", D1_V2_POLICY))
    if policy_version not in SAFE_BAND_POLICIES:
        raise ValueError(f"Safe-band policy không hỗ trợ: {policy_version}")
    if risk_manifest.get("policy_version", policy_version) != policy_version:
        raise ValueError("Feature/risk policy mismatch")
    feature_by_key = {
        (str(row["query_id"]), str(row["document_id"])): row
        for row in feature_manifest["rows"]
    }
    query_count = len(feature_manifest.get("query_context", {}))
    if not query_count:
        raise ValueError("Phase-A feature manifest không có query context")
    d0_logits: list[float] = []
    d0_means: dict[str, float] = {}
    for qid, document_ids in d0_negative_document_ids.items():
        values = [
            float(feature_by_key[(str(qid), str(document_id))]["maxp_raw_logit"])
            for document_id in document_ids
        ]
        if len(values) != 5:
            raise ValueError(f"{qid}: D0 anchor phải đúng 5 documents")
        d0_logits.extend(values)
        d0_means[str(qid)] = float(np.mean(values))
    if len(d0_means) != query_count:
        raise ValueError(
            f"D0/query population mismatch: {len(d0_means)} != {query_count}"
        )

    evaluated: list[dict[str, Any]] = []
    for decision in threshold_grid["grid"]:
        if not decision.get("passes_safety"):
            continue
        local_threshold = {"chosen": copy.deepcopy(decision)}
        selection = select_safe_band(
            feature_manifest,
            risk_manifest,
            local_threshold,
            d0_negative_document_ids,
        )
        eligible = [query for query in selection["queries"] if query.get("eligible")]
        selected = [row for query in eligible for row in query["selected_negatives"]]
        selected_logits = [float(row["maxp_raw_logit"]) for row in selected]
        harder_count = 0
        for query in eligible:
            selected_mean = float(
                np.mean([float(row["maxp_raw_logit"]) for row in query["selected_negatives"]])
            )
            harder_count += selected_mean > d0_means[str(query["query_id"])]
        coverage = len(eligible) / query_count
        harder_fraction = harder_count / query_count
        eligible_harder_fraction = (
            harder_count / len(eligible) if eligible else 0.0
        )
        d1_p50 = float(np.median(selected_logits)) if selected_logits else None
        d1_p75 = float(np.quantile(selected_logits, 0.75)) if selected_logits else None
        d0_p50 = float(np.median(d0_logits))
        d0_p75 = float(np.quantile(d0_logits, 0.75))
        coverage_pass = len(eligible) == query_count
        hardness_pass = bool(
            selected_logits
            and d1_p50 > d0_p50
            and d1_p75 > d0_p75
            and harder_fraction >= 0.60
        )
        failures = Counter(
            str(query.get("ineligible_reason"))
            for query in selection["queries"]
            if not query.get("eligible")
        )
        evaluated.append(
            {
                "risk_threshold": float(decision["risk_threshold"]),
                "delta_upper": float(decision["delta_upper"]),
                "calibration_selected_labels": int(decision["selected_labels"]),
                "weighted_unsafe_point_estimate": float(
                    decision["weighted_unsafe_point_estimate"]
                ),
                "familywise_one_sided_ucb": float(
                    decision["familywise_one_sided_ucb"]
                ),
                "eligible_queries": len(eligible),
                "query_count": query_count,
                "coverage": coverage,
                "coverage_pass": coverage_pass,
                "failure_reasons": dict(sorted(failures.items())),
                "selected_negative_count": len(selected),
                "d1_p50": d1_p50,
                "d1_p75": d1_p75,
                "d0_p50": d0_p50,
                "d0_p75": d0_p75,
                "query_mean_harder_fraction": harder_fraction,
                "eligible_query_mean_harder_fraction": eligible_harder_fraction,
                "hardness_pass": hardness_pass,
                "joint_feasibility_pass": coverage_pass and hardness_pass,
            }
        )
    if not evaluated:
        return {
            "schema_version": D1_V2_SCHEMA,
            "manifest_type": "phase_a_grid_evaluation",
            "policy_version": policy_version,
            "status": "NO_SAFETY_PASSING_OPERATING_POINT",
            "evaluated": [],
            "chosen": None,
        }
    feasible = [row for row in evaluated if row["joint_feasibility_pass"]]
    pool = feasible or evaluated
    chosen = max(
        pool,
        key=lambda row: (
            row["joint_feasibility_pass"],
            row["eligible_queries"],
            row["query_mean_harder_fraction"],
            row["calibration_selected_labels"],
            row["delta_upper"],
            row["risk_threshold"],
        ),
    )
    return {
        "schema_version": D1_V2_SCHEMA,
        "manifest_type": "phase_a_grid_evaluation",
        "policy_version": policy_version,
        "source_feature_manifest_sha256": sha256_bytes(
            canonical_json_bytes(feature_manifest)
        ),
        "source_risk_manifest_sha256": sha256_bytes(
            canonical_json_bytes(risk_manifest)
        ),
        "source_threshold_grid_sha256": sha256_bytes(
            canonical_json_bytes(threshold_grid)
        ),
        "status": "FEASIBLE" if feasible else "NO_JOINT_FEASIBLE_OPERATING_POINT",
        "safety_passing_points": len(evaluated),
        "joint_feasible_points": len(feasible),
        "chosen": chosen,
        "evaluated": evaluated,
    }


def materialize_v2_pairs(selection_manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Materialize exact 1:5 groups from a frozen v2 selection only."""

    if selection_manifest.get("policy_version") != D1_V2_POLICY:
        raise ValueError("Sai D1-v2 policy")
    selection_hash = sha256_bytes(canonical_json_bytes(selection_manifest))
    rows: list[dict[str, Any]] = []
    ineligible = [
        str(query["query_id"])
        for query in selection_manifest["queries"]
        if not query.get("eligible")
    ]
    if ineligible:
        raise ValueError(f"D1-v2 exact coverage fail: {ineligible}")
    for query in selection_manifest["queries"]:
        positive = query.get("selected_positive")
        if not positive:
            raise ValueError(f"{query['query_id']}: thiếu frozen positive")
        common = {
            "question_id": query["query_id"],
            "query": query["query"],
            "pair_contract": D1_V2_PAIR_CONTRACT,
            "pair_policy_version": D1_V2_POLICY,
            "seed": D1_SEED,
            "selection_manifest_sha256": selection_hash,
        }
        rows.append(
            {
                **common,
                "document_id": positive["document_id"],
                "chunk_id": positive["chunk_id"],
                "passage": positive["passage"],
                "passage_sha256": positive["passage_sha256"],
                "label": 1,
                "selection_index": 0,
                "selection_bucket": "positive_production_sparse_best",
            }
        )
        for negative in query["selected_negatives"]:
            rows.append(
                {
                    **common,
                    "document_id": negative["document_id"],
                    "chunk_id": negative["training_chunk_id"],
                    "passage": negative["training_passage"],
                    "passage_sha256": negative["training_passage_sha256"],
                    "maxp_argmax_chunk_id": negative["maxp_chunk_id"],
                    "label": 0,
                    "selection_index": int(negative["selection_index"]),
                    "selection_bucket": negative["selection_bucket"],
                    "calibrated_unsafe_risk": negative["calibrated_unsafe_risk"],
                }
            )
    validate_v2_pair_rows(rows)
    return rows


def validate_v2_pair_rows(rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError("D1-v2 pairs rỗng")
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("pair_contract") != D1_V2_PAIR_CONTRACT:
            raise ValueError("D1-v2 pair contract mismatch")
        if row.get("pair_policy_version") != D1_V2_POLICY:
            raise ValueError("D1-v2 pair policy mismatch")
        if int(row.get("seed", -1)) != D1_SEED:
            raise ValueError("D1-v2 pair seed mismatch")
        if sha256_bytes(str(row["passage"]).encode()) != row.get("passage_sha256"):
            raise ValueError("D1-v2 passage hash mismatch")
        groups[str(row["question_id"])].append(row)
    for qid, group in groups.items():
        if len(group) != 6 or [int(row["selection_index"]) for row in group] != list(range(6)):
            raise ValueError(f"{qid}: D1-v2 group phải đúng ordered 1:5")
        positives = [row for row in group if int(row["label"]) == 1]
        negatives = [row for row in group if int(row["label"]) == 0]
        if len(positives) != 1 or len(negatives) != 5:
            raise ValueError(f"{qid}: D1-v2 labels phải đúng 1:5")
        negative_ids = [str(row["document_id"]) for row in negatives]
        if len(set(negative_ids)) != 5 or positives[0]["document_id"] in negative_ids:
            raise ValueError(f"{qid}: D1-v2 document uniqueness violation")
        if any(row["chunk_id"] != row["maxp_argmax_chunk_id"] for row in negatives):
            raise ValueError(f"{qid}: D1-v2 negative không dùng MaxP passage")


def replay_v2_pair_jsonl(selection_manifest: Mapping[str, Any]) -> bytes:
    return b"".join(canonical_json_bytes(row) for row in materialize_v2_pairs(selection_manifest))

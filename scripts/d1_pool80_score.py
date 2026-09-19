"""Score the frozen D1 population with an 80-document candidate window.

This is an exploratory, score-only Phase-A extension.  It reuses the exact
v36 D0 adapter and query population, preserves the RC-SafeBand filters and
deterministic random sampler, and never initializes a trainer.  Safety results
from the top-40 calibration are treated as transferred diagnostics until a
fresh selected-policy audit is completed.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import platform
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from d1_local_self_mine import (
    STARTING_HEAD,
    _tree_hash,
    _verify_data_fingerprints,
)

from legal.retrieval.ranking import HybridRanker
from legal.retrieval.rerank import TransformerReranker
from legal.training.d1_self_mining import (
    D1_SEED,
    build_candidate_manifest,
    canonical_json_bytes,
    make_serving_candidate_provider,
    score_candidate_manifest,
    sha256_bytes,
    sha256_file,
    validate_incumbent_adapter,
)
from legal.training.d1_v2 import (
    CERTIFICATION_REVIEW_SIZE,
    D1_POOL80_POLICY,
    apply_risk_model,
    derive_feature_manifest,
    evaluate_phase_a_grid,
    select_safe_band,
)
from legal.utils.config import load_config, project_path
from legal.utils.data import load_documents, load_questions
from legal.utils.logging import setup_logging

DEFAULT_SOURCE = ROOT / "artifacts" / "d1_pool80_inputs"
OUTPUT_PREFIX = "d1-v3-pool80-score-20260918-"
FROZEN_INPUT_SHA256 = {
    "training_pairs_d0.jsonl": "210be689bbd2e9652c41a3e4a7f1799a7bbc51ac0cfeefaa23b39aeab4224e33",
    "run_manifest.json": "c915734094f94b7e18a334cd6f6a5fb220aa0362a075c94b63086137b640b767",
    "risk_model.json": "2d81ae4033b2e4f234b472ea30980961dd1e69fc0fcae2421552c40e699d3dbd",
    "threshold_grid.json": "34ebd834801d67ccf9b52efc0bcff05fc93130ee972c764b9c2f087214f26819",
    "calibration_adjudications.jsonl": "c9738658a4157624c79c6e6d074d907d8856b011467030b6e115b54944a1ce1c",
}


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json_bytes(value))


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(canonical_json_bytes(row) for row in rows))


def _environment_manifest() -> dict[str, Any]:
    packages: dict[str, str] = {}
    for name in ("numpy", "torch", "transformers", "peft", "sklearn"):
        try:
            module = __import__(name)
            packages[name] = str(getattr(module, "__version__", "unknown"))
        except ImportError:
            packages[name] = "not-installed"
    gpu: dict[str, Any] = {"available": False}
    try:
        import torch

        gpu = {
            "available": bool(torch.cuda.is_available()),
            "count": int(torch.cuda.device_count()),
            "names": [
                torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())
            ],
        }
    except ImportError:
        pass
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": packages,
        "gpu": gpu,
    }


def _d0_contract(rows: list[dict[str, Any]]) -> tuple[list[str], dict[str, list[str]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    for row in rows:
        qid = str(row["question_id"])
        if qid not in grouped:
            grouped[qid] = []
            order.append(qid)
        grouped[qid].append(row)
    invalid = {
        qid: {
            "rows": len(values),
            "positives": sum(int(row["label"]) == 1 for row in values),
            "negatives": sum(int(row["label"]) == 0 for row in values),
        }
        for qid, values in grouped.items()
        if len(values) != 6
        or sum(int(row["label"]) == 1 for row in values) != 1
        or sum(int(row["label"]) == 0 for row in values) != 5
    }
    if invalid:
        raise ValueError(f"D0 source không đúng exact 1:5: {invalid}")
    negatives = {
        qid: [str(row["document_id"]) for row in values if int(row["label"]) == 0]
        for qid, values in grouped.items()
    }
    return order, negatives


def _certification_queue(
    selection: dict[str, Any], calibration_rows: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    calibration_keys = {(str(row["query_id"]), str(row["document_id"])) for row in calibration_rows}
    universe: list[dict[str, Any]] = []
    for query in selection["queries"]:
        if not query.get("eligible"):
            continue
        for row in query["selected_negatives"]:
            key = (str(query["query_id"]), str(row["document_id"]))
            if key in calibration_keys:
                continue
            universe.append(
                {
                    "review_contract": "d1-v3-pool80-selected-policy-certification-v1",
                    "sample_phase": "selected_policy_certification",
                    "query_id": str(query["query_id"]),
                    "query": query["query"],
                    "all_gold_document_ids": query["all_gold_document_ids"],
                    "document_id": str(row["document_id"]),
                    "maxp_chunk_id": row["maxp_chunk_id"],
                    "maxp_raw_logit": row["maxp_raw_logit"],
                    "best_gold_raw_logit": row["best_gold_raw_logit"],
                    "delta_logit": row["delta_logit"],
                    "candidate_pre_ltr_rank": row["candidate_pre_ltr_rank"],
                    "calibrated_unsafe_risk": row["calibrated_unsafe_risk"],
                    "maxp_passage": row["maxp_passage"],
                    "maxp_chunk_text_sha256": row["maxp_chunk_text_sha256"],
                    "adjudication_label": None,
                    "reviewer_1_id": None,
                    "reviewer_1_type": None,
                    "adjudicator_id": None,
                    "adjudicator_type": None,
                    "adjudicated_at": None,
                    "adjudication_attestation": None,
                    "rationale": None,
                }
            )
    universe.sort(
        key=lambda row: sha256_bytes(
            (
                f"{D1_SEED}|{D1_POOL80_POLICY}|certification|{row['query_id']}|{row['document_id']}"
            ).encode()
        )
    )
    if len(universe) < CERTIFICATION_REVIEW_SIZE:
        return [], {
            "status": "INSUFFICIENT_NON_OVERLAPPING_SELECTED_ROWS",
            "universe_size": len(universe),
            "required": CERTIFICATION_REVIEW_SIZE,
        }
    probability = CERTIFICATION_REVIEW_SIZE / len(universe)
    queue = []
    for source in universe[:CERTIFICATION_REVIEW_SIZE]:
        row = copy.deepcopy(source)
        row["selected_policy_universe_n"] = len(universe)
        row["inclusion_probability"] = probability
        row["sampling_weight"] = 1.0 / probability
        queue.append(row)
    return queue, {
        "status": "READY_FOR_INDEPENDENT_HUMAN_REVIEW",
        "universe_size": len(universe),
        "sample_size": len(queue),
        "excluded_calibration_keys": len(calibration_keys),
        "sampling_method": "deterministic_sha256_without_replacement",
    }


def _publish(staging: Path, final_root: Path) -> None:
    required = {
        "candidate_manifest_full.json",
        "scored_manifest.json",
        "features_manifest.json",
        "risk_predictions.json",
        "phase_a_grid_evaluation.json",
        "diagnostic_selection_manifest.json",
        "phase_a_gate.json",
        "run_manifest.json",
        "environment_manifest.json",
        "logs/pool80.log",
    }
    present = {
        path.relative_to(staging).as_posix() for path in staging.rglob("*") if path.is_file()
    }
    missing = sorted(required - present)
    if missing:
        raise ValueError(f"Pool80 staging thiếu artifacts: {missing}")
    hashes: dict[str, dict[str, Any]] = {}
    for path in sorted(item for item in staging.rglob("*") if item.is_file()):
        relative = path.relative_to(staging).as_posix()
        hashes[relative] = {
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
    _write_json(staging / "hashes.json", hashes)
    if final_root.exists():
        raise FileExistsError(f"Run root đã tồn tại: {final_root}")
    final_root.parent.mkdir(parents=True, exist_ok=True)
    os.replace(staging, final_root)


def run(args: argparse.Namespace) -> Path:
    if args.candidate_k != 80:
        raise ValueError("Pool-expansion diagnostic khóa candidate_k=80")
    source_root = Path(args.source_root).resolve()
    adapter = source_root / "d0-local-smoke-incumbent"
    d0_pairs_path = source_root / "training_pairs_d0.jsonl"
    source_run_path = source_root / "run_manifest.json"
    risk_model_path = source_root / "risk_model.json"
    threshold_grid_path = source_root / "threshold_grid.json"
    calibration_path = source_root / "calibration_adjudications.jsonl"
    required = [
        d0_pairs_path,
        source_run_path,
        risk_model_path,
        threshold_grid_path,
        calibration_path,
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing or not adapter.is_dir():
        raise FileNotFoundError(f"Thiếu frozen pool80 inputs: files={missing}, adapter={adapter}")

    started = time.perf_counter()
    source_run = _read_json(source_run_path)
    source_provenance = source_run["provenance"]
    adapter_meta = validate_incumbent_adapter(
        adapter,
        expected_adapter_sha256=source_provenance["clean_incumbent_adapter_sha256"],
    )
    if adapter_meta["tokenizer_sha256"] != source_provenance["tokenizer_sha256"]:
        raise ValueError("Frozen v36 tokenizer SHA mismatch")
    d0_rows = _read_jsonl(d0_pairs_path)
    query_ids, d0_ids = _d0_contract(d0_rows)

    config_path = ROOT / args.config
    config = load_config(config_path)
    if int(config["seed"]) != D1_SEED:
        raise ValueError("Production seed drift")
    data_fingerprints = _verify_data_fingerprints()
    documents = load_documents(project_path(config, config["data"]["documents"]))
    train_questions = load_questions(
        project_path(config, config["data"]["train_questions"]),
        require_labels=True,
    )
    dev_questions = load_questions(project_path(config, config["data"]["dev_questions"]))
    dev_ids = {question.question_id for question in dev_questions}
    if set(query_ids) & dev_ids:
        raise AssertionError("Dev leakage trong frozen D0 query population")
    by_id = {question.question_id: question for question in train_questions}
    missing_questions = sorted(set(query_ids) - by_id.keys())
    if missing_questions:
        raise ValueError(f"Frozen D0 query IDs không có trong train: {missing_questions}")
    questions = [by_id[qid] for qid in query_ids]

    retrieval_config = copy.deepcopy(config)
    retrieval_config["reranker"]["type"] = "none"
    retrieval_config["reranker"].pop("ltr_model", None)
    ranker = HybridRanker(
        retrieval_config,
        documents,
        cache_dir=project_path(config, "artifacts/dense_cache"),
        reranker=None,
    )
    index_dir = ROOT / "artifacts" / "dense_cache"
    index_files = sorted(path for path in index_dir.rglob("*") if path.is_file())
    lexical_files = [path for path in index_files if path.name.startswith("lexical_")]
    dense_files = [path for path in index_files if path not in lexical_files]
    lexical_sha = _tree_hash(lexical_files, ROOT)
    dense_sha = _tree_hash(dense_files, ROOT)
    if lexical_sha != source_provenance["lexical_index_sha256"]:
        raise ValueError("Pool80 lexical index SHA không khớp v36")
    if dense_sha != source_provenance["dense_index_sha256"]:
        raise ValueError("Pool80 dense index SHA không khớp v36")
    provenance = {
        "code_commit": STARTING_HEAD,
        "working_tree_diff_sha256": _tree_hash([ROOT / "src", Path(__file__), config_path], ROOT),
        "config_sha256": sha256_file(config_path),
        "base_model_revision": "BAAI/bge-reranker-v2-m3",
        "tokenizer_sha256": adapter_meta["tokenizer_sha256"],
        "clean_incumbent_adapter_sha256": adapter_meta["clean_incumbent_adapter_sha256"],
        "candidate_cache_sha256": sha256_bytes(b"filled-by-builder"),
        "lexical_index_sha256": lexical_sha,
        "dense_index_sha256": dense_sha,
        "data_tree_sha256": str(data_fingerprints["legalir"]["sha256"]),
        "legalir_tree_sha256": str(data_fingerprints["legalir"]["sha256"]),
        "corpus_tree_sha256": str(data_fingerprints["corpus"]["sha256"]),
    }
    provider = make_serving_candidate_provider(
        ranker, documents, candidate_k=args.candidate_k, chunk_k=5
    )
    candidates = build_candidate_manifest(
        questions,
        dev_ids,
        provider,
        provenance,
        candidate_k=args.candidate_k,
        chunk_k=5,
    )
    scorer = TransformerReranker(adapter, batch_size=16, max_length=2048)
    scored = score_candidate_manifest(
        candidates, scorer, progress_label="D1 pool80 MaxP scoring"
    )
    del scorer
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass

    features = derive_feature_manifest(scored, policy_version=D1_POOL80_POLICY)
    risk_model = _read_json(risk_model_path)
    threshold_grid = _read_json(threshold_grid_path)
    risks = apply_risk_model(features, risk_model)
    evaluation = evaluate_phase_a_grid(features, risks, threshold_grid, d0_ids)
    chosen = evaluation.get("chosen")
    if not chosen:
        raise ValueError("Pool80 không có transferred safety-passing point")
    selection = select_safe_band(features, risks, {"chosen": chosen}, d0_ids)
    coverage_feasible = evaluation["status"] == "FEASIBLE"
    gate = {
        "policy_version": D1_POOL80_POLICY,
        "candidate_k": args.candidate_k,
        "changed_variable": "candidate_window_40_to_80_only",
        "selection_method": "deterministic_uniform_random_with_family_cap_2",
        "d0_median_lower_edge_retained": True,
        "risk_and_delta_filters_retained": True,
        "top_down_selection": False,
        "coverage_hardness_status": evaluation["status"],
        "safety_status": "TRANSFERRED_TOP40_CALIBRATION_NOT_CERTIFIED_FOR_POOL80",
        "trainer_initialized": False,
        "gpu_training_started": False,
        "mini_train_allowed": False,
        "status": (
            "POOL80_COVERAGE_HARDNESS_FEASIBLE_CERTIFICATION_REQUIRED"
            if coverage_feasible
            else "KILL_POOL80_FEASIBILITY"
        ),
    }

    calibration_rows = _read_jsonl(calibration_path)
    certification_queue: list[dict[str, Any]] = []
    certification_manifest = {"status": "NOT_CREATED_COVERAGE_HARDNESS_FAILED"}
    if coverage_feasible:
        certification_queue, certification_manifest = _certification_queue(
            selection, calibration_rows
        )
    for path in required:
        expected = FROZEN_INPUT_SHA256[path.name]
        observed = sha256_file(path)
        if observed != expected:
            raise ValueError(
                f"Frozen Pool80 input SHA mismatch ({path.name}): "
                f"expected={expected}, observed={observed}"
            )

    final_root = ROOT / "artifacts" / "challengers" / f"{OUTPUT_PREFIX}{args.run_id}"
    temp_parent = ROOT / "tmp"
    temp_parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="d1-pool80-", dir=temp_parent))
    _write_json(staging / "candidate_manifest_full.json", candidates)
    _write_json(staging / "scored_manifest.json", scored)
    _write_json(staging / "features_manifest.json", features)
    _write_json(staging / "risk_predictions.json", risks)
    _write_json(staging / "phase_a_grid_evaluation.json", evaluation)
    _write_json(staging / "diagnostic_selection_manifest.json", selection)
    _write_json(staging / "phase_a_gate.json", gate)
    _write_json(staging / "certification_sampling_manifest.json", certification_manifest)
    if certification_queue:
        _write_jsonl(
            staging / "selected_policy_certification_queue.jsonl",
            certification_queue,
        )
    _write_json(staging / "environment_manifest.json", _environment_manifest())
    run_manifest = {
        "run_id": args.run_id,
        "mode": "pool80-score-only",
        "policy_version": D1_POOL80_POLICY,
        "seed": D1_SEED,
        "source_v36_run_manifest_sha256": sha256_file(source_run_path),
        "source_d0_pairs_sha256": sha256_file(d0_pairs_path),
        "source_risk_model_sha256": sha256_file(risk_model_path),
        "source_threshold_grid_sha256": sha256_file(threshold_grid_path),
        "query_ids_sha256": sha256_bytes(canonical_json_bytes(query_ids)),
        "query_count": len(query_ids),
        "candidate_k": args.candidate_k,
        "chunk_k": 5,
        "trainer_initialized": False,
        "runtime_seconds": time.perf_counter() - started,
        "gate": gate,
        "provenance": candidates["provenance"],
        "data_fingerprints": data_fingerprints,
    }
    _write_json(staging / "run_manifest.json", run_manifest)
    (staging / "logs").mkdir(parents=True, exist_ok=True)
    (staging / "logs" / "pool80.log").write_text(
        "\n".join(
            [
                "D1-v3 pool80 score-only diagnostic",
                f"queries={len(query_ids)}",
                f"candidate_k={args.candidate_k}",
                f"evaluation_status={evaluation['status']}",
                f"joint_feasible_points={evaluation.get('joint_feasible_points', 0)}",
                f"gate_status={gate['status']}",
                "trainer_initialized=false",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    _publish(staging, final_root)
    print(
        json.dumps(
            {"run_root": str(final_root), "gate": gate, "chosen": chosen},
            ensure_ascii=False,
            indent=2,
        )
    )
    return final_root


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/production.yaml")
    parser.add_argument("--source-root", default=str(DEFAULT_SOURCE))
    parser.add_argument("--run-id", default="pool80-score")
    parser.add_argument("--candidate-k", type=int, default=80)
    return parser


if __name__ == "__main__":
    setup_logging()
    run(build_parser().parse_args())

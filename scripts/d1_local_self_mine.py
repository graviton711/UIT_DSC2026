"""Local fixture and isolated Kaggle mini-train for Direction 1.

Both modes write only under ``artifacts/challengers/d1-local-20260917-*``.
Historical P10 code remains available for diagnostic replay.  The Kaggle entry
is now protected by the D1-v2 Phase-A gate and cannot start a trainer without a
hashable PASS artifact.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import platform
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from legal.retrieval.ranking import HybridRanker
from legal.retrieval.rerank import TransformerReranker
from legal.training.d1_self_mining import (
    D1_POLICY_P10,
    D1_POLICY_SEMI_HARD,
    D1_SEED,
    build_candidate_manifest,
    build_d0_pair_rows,
    canonical_json_bytes,
    make_serving_candidate_provider,
    materialize_pair_rows,
    pair_jsonl_bytes,
    rebind_candidate_manifest_provenance,
    replay_pair_jsonl,
    score_candidate_manifest,
    select_from_scored_manifest,
    sha256_bytes,
    sha256_file,
    split_bucket,
    validate_d1_pair_rows,
    validate_incumbent_adapter,
)
from legal.training.d1_v2 import D1_V2_POLICY, MissingGroundTruthError
from legal.training.reranker import _cap_pairs_per_question, train_transformer_reranker
from legal.utils.config import load_config, project_path
from legal.utils.data import load_documents, load_questions
from legal.utils.logging import get_logger, setup_logging
from legal.utils.models import Question

logger = get_logger("d1-mini")

STARTING_HEAD = "aaf5834ee8572b4c9ab641a8115d2421ec6ad842"
DATA_TREE_SHA256 = "96d6dccb8cf1a046117dc3de5edeff2641a5264590ea4b5f7d67ef222f04cc4f"
LEGALIR_TREE_SHA256 = "e76af1408efb38388716a55d67a56df49c1874143e9aa1b9ab401d0255703f5e"
CORPUS_TREE_SHA256 = "cb5f3ee5da970227a3e683c4549cee6c8466bc8d215b9a6c1ffffd8561dbd283"
EXPECTED_CORPUS = {
    "path": "data/legalir/selected_contexts",
    "files": 8_532,
    "bytes": 488_693_666,
    "sha256": CORPUS_TREE_SHA256,
}
REQUIRED_INPUT_FILES = {
    "train_questions": {
        "path": "data/legalir/train.json",
        "bytes": 1_526_741,
        "sha256": "c39cde9e74977e350f1456e7d487aafe67d2bcbaa4fa26fcabd557fe635635b7",
    },
    "dev_questions": {
        "path": "data/legalir/dev_500.json",
        "bytes": 98_878,
        "sha256": "f3b76076465b1a3c3c0435414ca6be698e614badac972a3a75a043ab5d821c6f",
    },
}


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8") + b"\n")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(canonical_json_bytes(row) for row in rows))


def _tree_hash(paths: list[Path], root: Path) -> str:
    records: list[str] = []
    for base in paths:
        if not base.exists():
            continue
        files = [base] if base.is_file() else sorted(path for path in base.rglob("*") if path.is_file())
        for path in files:
            relative = path.relative_to(root).as_posix()
            records.append(f"{relative}\t{path.stat().st_size}\t{sha256_file(path)}")
    return sha256_bytes("\n".join(records).encode("utf-8"))


def _scope_tree_summary(
    scope: Path, digest_cache: dict[Path, str]
) -> dict[str, int | str]:
    """Reproduce the audited scope-relative tree hash, following data symlinks."""

    if not scope.is_dir():
        raise FileNotFoundError(f"Thiếu data scope: {scope}")
    records: list[str] = []
    total_bytes = 0
    file_count = 0
    for current, directories, filenames in os.walk(scope, followlinks=True):
        directories.sort()
        filenames.sort()
        current_path = Path(current)
        for filename in filenames:
            path = current_path / filename
            if not path.is_file():
                continue
            size = path.stat().st_size
            resolved = path.resolve()
            digest = digest_cache.get(resolved)
            if digest is None:
                digest = sha256_file(path)
                digest_cache[resolved] = digest
            relative = path.relative_to(scope).as_posix()
            records.append(f"{relative}\t{size}\t{digest}")
            file_count += 1
            total_bytes += size
    records.sort()
    return {
        "files": file_count,
        "bytes": total_bytes,
        "sha256": sha256_bytes("\n".join(records).encode("utf-8")),
    }


def _verify_data_fingerprints() -> dict[str, Any]:
    """Gate only files consumed by LegalIR D1; record broader drift as context.

    The Kaggle ``legalir-data`` dataset intentionally contains the Task 1 and
    Task 2 directories but omits the local documentation file ``data/README.md``.
    A full ``data/`` tree gate therefore rejects a valid Task 1 mount.  D1
    instead gates the exact corpus/train/dev inputs it reads.
    """

    digest_cache: dict[Path, str] = {}
    legalir = _scope_tree_summary(ROOT / "data/legalir", digest_cache)
    corpus = _scope_tree_summary(ROOT / str(EXPECTED_CORPUS["path"]), digest_cache)
    corpus_mismatches = {
        key: {"expected": EXPECTED_CORPUS[key], "observed": corpus[key]}
        for key in ("files", "bytes", "sha256")
        if corpus[key] != EXPECTED_CORPUS[key]
    }
    if corpus_mismatches:
        raise ValueError(f"Data fingerprint mismatch (corpus): {corpus_mismatches}")

    files: dict[str, dict[str, int | str]] = {}
    for name, expected in REQUIRED_INPUT_FILES.items():
        path = ROOT / str(expected["path"])
        if not path.is_file():
            raise FileNotFoundError(f"Thiếu D1 input bắt buộc: {path}")
        observed = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
        mismatches = {
            key: {"expected": expected[key], "observed": observed[key]}
            for key in ("bytes", "sha256")
            if observed[key] != expected[key]
        }
        if mismatches:
            raise ValueError(f"Data fingerprint mismatch ({name}): {mismatches}")
        files[name] = {"path": str(expected["path"]), **observed}
    return {
        "scope": "LegalIR D1 consumed inputs only",
        "legalir": {
            **legalir,
            "path": "data/legalir",
            "historical_reference_sha256": LEGALIR_TREE_SHA256,
            "historical_reference_match": legalir["sha256"] == LEGALIR_TREE_SHA256,
        },
        "corpus": {**corpus, "path": str(EXPECTED_CORPUS["path"])},
        "files": files,
        "excluded_non_inputs": ["data/README.md", "data/legalqa/**"],
        "historical_full_data_reference_sha256": DATA_TREE_SHA256,
    }


def _source_fingerprint() -> str:
    return _tree_hash(
        [ROOT / "src", ROOT / "scripts" / "d1_local_self_mine.py", ROOT / "configs" / "production.yaml"],
        ROOT,
    )


def _environment_manifest() -> dict[str, Any]:
    packages: dict[str, str] = {}
    for name in ("numpy", "torch", "transformers", "peft", "datasets", "accelerate"):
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
            "names": [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())],
        }
    except ImportError:
        pass
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": packages,
        "gpu": gpu,
    }


def _publish_staged_run(staging: Path, final_root: Path) -> dict[str, dict[str, Any]]:
    if final_root.exists():
        raise FileExistsError(f"Run root đã tồn tại: {final_root}")
    required = {
        "run_manifest.json",
        "candidate_manifest_full.json",
        "candidate_manifest.json",
        "scored_manifest.json",
        "selection_manifest.json",
        "training_pairs_d1.jsonl",
        "local_metrics.json",
        "environment_manifest.json",
        "logs/d1.log",
    }
    present = {
        path.relative_to(staging).as_posix()
        for path in staging.rglob("*")
        if path.is_file()
    }
    missing = sorted(required - present)
    if missing:
        raise ValueError(f"Run staging thiếu artifacts: {missing}")
    hashes: dict[str, dict[str, Any]] = {}
    for path in sorted(item for item in staging.rglob("*") if item.is_file()):
        relative = path.relative_to(staging).as_posix()
        hashes[relative] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
    _write_json(staging / "hashes.json", hashes)
    final_root.parent.mkdir(parents=True, exist_ok=True)
    os.replace(staging, final_root)
    return hashes


def _provenance(
    config_path: Path,
    *,
    adapter_sha256: str,
    tokenizer_sha256: str,
    lexical_index_sha256: str,
    dense_index_sha256: str,
    data_fingerprints: dict[str, Any],
) -> dict[str, str]:
    return {
        "code_commit": STARTING_HEAD,
        "working_tree_diff_sha256": _source_fingerprint(),
        "config_sha256": sha256_file(config_path),
        "base_model_revision": "BAAI/bge-reranker-v2-m3",
        "tokenizer_sha256": tokenizer_sha256,
        "clean_incumbent_adapter_sha256": adapter_sha256,
        "candidate_cache_sha256": sha256_bytes(b"filled-by-builder"),
        "lexical_index_sha256": lexical_index_sha256,
        "dense_index_sha256": dense_index_sha256,
        "data_tree_sha256": str(data_fingerprints["legalir"]["sha256"]),
        "legalir_tree_sha256": str(data_fingerprints["legalir"]["sha256"]),
        "corpus_tree_sha256": str(data_fingerprints["corpus"]["sha256"]),
    }


def _baseline_positive_key(rows: list[dict[str, Any]]) -> dict[str, tuple[str, str]]:
    return {
        str(row["question_id"]): (str(row["document_id"]), str(row["chunk_id"]))
        for row in rows
        if int(row["label"]) == 1
    }


def _evaluate_scored(manifest: dict[str, Any]) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    per_query: dict[str, dict[str, Any]] = {}
    recall_values = {1: [], 3: [], 5: []}
    precisions: list[float] = []
    candidate_coverage = 0
    margins: list[float] = []
    for query in manifest["queries"]:
        gold = {str(value) for value in query["all_gold_document_ids"]}
        ordered = sorted(query["candidates"], key=lambda row: int(row["candidate_pre_ltr_rank"]))
        ranked_ids = [str(row["candidate_document_id"]) for row in ordered]
        gold_ranks = [rank for rank, document_id in enumerate(ranked_ids, start=1) if document_id in gold]
        candidate_coverage += int(bool(gold_ranks))
        for cutoff in (1, 3, 5):
            recall_values[cutoff].append(len(gold & set(ranked_ids[:cutoff])) / max(1, len(gold)))
        matches5 = len(gold & set(ranked_ids[:5]))
        precisions.append(matches5 / max(1, len(set(ranked_ids[:5]))))
        gold_logits = [float(row["maxp_raw_logit"]) for row in ordered if row["candidate_document_id"] in gold]
        blocker_logits = [float(row["maxp_raw_logit"]) for row in ordered if row["candidate_document_id"] not in gold]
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
    metrics = {
        **{f"recall_at_{cutoff}": float(np.mean(values)) if values else 0.0 for cutoff, values in recall_values.items()},
        "precision_at_5": float(np.mean(precisions)) if precisions else 0.0,
        "candidate_coverage": candidate_coverage / count if count else 0.0,
        "questions": count,
        "mean_gold_minus_top_blocker_raw_logit": float(np.mean(margins)) if margins else None,
    }
    return metrics, per_query


def _bootstrap_delta(
    baseline: dict[str, dict[str, Any]], challenger: dict[str, dict[str, Any]], n: int = 10000
) -> list[float]:
    qids = sorted(baseline)
    if not qids:
        return [0.0, 0.0]
    deltas = np.asarray(
        [challenger[qid]["recall_at_5"] - baseline[qid]["recall_at_5"] for qid in qids],
        dtype=np.float64,
    )
    rng = np.random.default_rng(D1_SEED)
    samples = np.empty(n, dtype=np.float64)
    for index in range(n):
        samples[index] = deltas[rng.integers(0, len(deltas), len(deltas))].mean()
    return [float(value) for value in np.percentile(samples, [2.5, 97.5])]


def _compare_metrics(
    baseline_metrics: dict[str, Any],
    baseline_rows: dict[str, dict[str, Any]],
    challenger_metrics: dict[str, Any],
    challenger_rows: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    rescued = sorted(
        qid
        for qid in baseline_rows
        if not baseline_rows[qid]["correct_at_5"] and challenger_rows[qid]["correct_at_5"]
    )
    lost = sorted(
        qid
        for qid in baseline_rows
        if baseline_rows[qid]["correct_at_5"] and not challenger_rows[qid]["correct_at_5"]
    )
    transitions = Counter()
    for qid in baseline_rows:
        before = baseline_rows[qid]["gold_rank"]
        after = challenger_rows[qid]["gold_rank"]
        if before is not None and 6 <= before <= 20 and after is not None and after <= 5:
            transitions["rank_6_20_to_top5"] += 1
        transitions[f"{before}->{after}"] += 1
    delta = challenger_metrics["recall_at_5"] - baseline_metrics["recall_at_5"]
    clear_regression = len(lost) - len(rescued) >= 3 or delta <= -0.005
    directional_positive = len(rescued) > len(lost) and delta >= 0.0
    return {
        "delta_recall_at_5": delta,
        "delta_precision_at_5": challenger_metrics["precision_at_5"]
        - baseline_metrics["precision_at_5"],
        "rescued": rescued,
        "lost": lost,
        "unchanged": len(baseline_rows) - len(rescued) - len(lost),
        "rank_transitions": dict(transitions),
        "bootstrap_95_ci_delta_recall_at_5": _bootstrap_delta(baseline_rows, challenger_rows),
        "interpretation": (
            "clear_local_regression"
            if clear_regression
            else "directional_positive"
            if directional_positive
            else "inconclusive"
        ),
    }


def _mining_statistics(selection: dict[str, Any], d0_rows: list[dict[str, Any]]) -> dict[str, Any]:
    selected = [
        row
        for query in selection["queries"]
        if query.get("eligible")
        for row in query["selected_negatives"]
    ]
    guard_counts = Counter(
        row["guard_status"]
        for query in selection["queries"]
        for row in query["guarded_candidates"]
    )
    buckets = Counter(row["selection_bucket"] for row in selected)
    ranks = Counter(
        "1-5"
        if row["candidate_pre_ltr_rank"] <= 5
        else "6-10"
        if row["candidate_pre_ltr_rank"] <= 10
        else "11-20"
        if row["candidate_pre_ltr_rank"] <= 20
        else "21-30"
        if row["candidate_pre_ltr_rank"] <= 30
        else "31-40"
        for row in selected
    )
    d0_docs = {
        (str(row["question_id"]), str(row["document_id"]))
        for row in d0_rows
        if int(row["label"]) == 0
    }
    overlap = sum(
        (str(query["query_id"]), str(row["candidate_document_id"])) in d0_docs
        for query in selection["queries"]
        for row in query["selected_negatives"]
    )
    logits = [float(row["maxp_raw_logit"]) for row in selected]
    return {
        "eligible_queries": sum(bool(query.get("eligible")) for query in selection["queries"]),
        "complete_1_to_5_queries": len(selected) // 5,
        "guard_counts": dict(guard_counts),
        "selection_buckets": dict(buckets),
        "selected_rank_strata": dict(ranks),
        "selected_raw_logit_p50": float(np.percentile(logits, 50)) if logits else None,
        "selected_raw_logit_p75": float(np.percentile(logits, 75)) if logits else None,
        "unique_documents": len({row["candidate_document_id"] for row in selected}),
        "unique_families": len({row["normalized_instrument_family"] for row in selected}),
        "ambiguous_selected": sum(bool(row.get("ambiguous")) for row in selected),
        "d0_query_doc_overlap": overlap,
        "fallback_reasons": dict(
            Counter(
                query.get("ineligible_reason") or "none"
                for query in selection["queries"]
            )
        ),
    }


def _release_cuda() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _training_state(output_dir: Path, expected_steps: int) -> dict[str, Any]:
    candidates = [
        output_dir / f"checkpoint-{expected_steps}" / "trainer_state.json",
        output_dir / "trainer_state.json",
    ]
    state_path = next((path for path in candidates if path.is_file()), None)
    if state_path is None:
        raise FileNotFoundError(
            f"Không thấy trainer_state cho exact-step gate trong {output_dir}"
        )
    state = json.loads(state_path.read_text(encoding="utf-8"))
    global_step = int(state.get("global_step", -1))
    if global_step != expected_steps:
        raise ValueError(
            f"Training arm dừng ở global_step={global_step}; cần đúng {expected_steps}"
        )
    return {
        "global_step": global_step,
        "trainer_state": state_path.relative_to(output_dir).as_posix(),
        "train_runtime": next(
            (
                float(row["train_runtime"])
                for row in reversed(state.get("log_history", []))
                if "train_runtime" in row
            ),
            None,
        ),
        "train_loss": next(
            (
                float(row["train_loss"])
                for row in reversed(state.get("log_history", []))
                if "train_loss" in row
            ),
            None,
        ),
    }


def _train_arm(pairs_path: Path, output_dir: Path, max_steps: int) -> dict[str, Any]:
    train_metrics = train_transformer_reranker(
        pairs_path,
        output_dir,
        seed=D1_SEED,
        base_model="BAAI/bge-reranker-v2-m3",
        epochs=1.0,
        max_length=2048,
        batch_size=8,
        gradient_accumulation_steps=1,
        max_steps=max_steps,
        resume=False,
        save_steps=max_steps,
        save_total_limit=1,
        gradient_checkpointing=True,
        pos_per_question=1,
        neg_hard_per_question=5,
        neg_random_per_question=0,
        group_by_length=True,
        reset_seed_before_model_init=True,
    )
    state = _training_state(output_dir, max_steps)
    state["train_runtime"] = train_metrics.get("train_runtime")
    state["train_loss"] = train_metrics.get("train_loss")
    state["train_samples_per_second"] = train_metrics.get("train_samples_per_second")
    state["train_steps_per_second"] = train_metrics.get("train_steps_per_second")
    return state


def _select_population(
    train_questions: list[Question], dev_ids: set[str], train_limit: int, shadow_limit: int
) -> tuple[list[Question], list[Question]]:
    non_dev = [question for question in train_questions if question.question_id not in dev_ids]
    mini = [question for question in non_dev if split_bucket(question.question_id) in {2, 3, 4, 5}]
    shadow = [question for question in non_dev if split_bucket(question.question_id) == 1]
    return mini[:train_limit], shadow[:shadow_limit]


def _require_v2_phase_a_pass() -> dict[str, Any]:
    """Defense in depth for direct Kaggle-step invocation.

    The local controller normally stops earlier when adjudication is missing.
    This check prevents a manual/direct call from silently executing the old
    P10 training path under a v2 run name.
    """

    gate_value = os.getenv("LEGALIR_D1_V2_PHASE_A_GATE", "").strip()
    if not gate_value:
        raise MissingGroundTruthError(
            "BLOCKED_BEFORE_MINI: MISSING_CALIBRATION_GROUND_TRUTH "
            "(LEGALIR_D1_V2_PHASE_A_GATE is not supplied)"
        )
    gate_path = Path(gate_value)
    if not gate_path.is_file():
        raise FileNotFoundError(f"Thiếu frozen D1-v2 Phase-A gate: {gate_path}")
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    if gate.get("status") != "PASS_PHASE_A" or gate.get("policy_version") != D1_V2_POLICY:
        raise ValueError("D1-v2 Phase-A gate không PASS hoặc sai policy")
    expected_sha = os.getenv("LEGALIR_D1_V2_PHASE_A_GATE_SHA256", "").strip()
    if not expected_sha or sha256_file(gate_path) != expected_sha:
        raise ValueError("D1-v2 Phase-A gate hash thiếu hoặc mismatch")
    return gate


def run_kaggle_mini(args: argparse.Namespace) -> Path:
    semi_hard = args.mode == "kaggle-semi-hard-mini"
    if semi_hard:
        if args.max_steps < 0:
            raise ValueError("Semi-hard max_steps phải >=0; 0 nghĩa là đúng một epoch")
        policy_version = D1_POLICY_SEMI_HARD
        output_prefix = "d1-c-semihard-6-40-20260918"
        challenger_model_name = "d1-c-semihard-challenger"
        log_title = "D1-C semi-hard ranks 6-40 Kaggle mini started"
    else:
        if args.max_steps != 400:
            raise ValueError("D1-v2 paired mini khóa đúng 400 optimizer steps/arm")
        _require_v2_phase_a_pass()
        policy_version = D1_POLICY_P10
        output_prefix = "d1-v2-rc-safeband-20260917"
        challenger_model_name = "d1-p10-challenger"
        log_title = "D1-v2 Kaggle mini started"
    final_root = (
        ROOT
        / "artifacts"
        / "challengers"
        / f"{output_prefix}-{args.run_id}"
    )
    temp_parent = ROOT / "tmp"
    temp_parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f"d1-{args.run_id}-", dir=temp_parent))
    started = time.perf_counter()
    log_lines = [log_title, f"seed={D1_SEED}", f"policy={policy_version}"]
    config_path = ROOT / args.config
    config = load_config(config_path)
    if config["seed"] != D1_SEED:
        raise ValueError("Production seed drift")
    data_fingerprints = _verify_data_fingerprints()
    log_lines.append(
        "data_fingerprints="
        + json.dumps(data_fingerprints, ensure_ascii=False, sort_keys=True)
    )
    documents = load_documents(project_path(config, config["data"]["documents"]))
    train_questions = load_questions(
        project_path(config, config["data"]["train_questions"]), require_labels=True
    )
    dev_questions = load_questions(project_path(config, config["data"]["dev_questions"]))
    dev_ids = {question.question_id for question in dev_questions}
    mini_questions, shadow_questions = _select_population(
        train_questions, dev_ids, args.mini_train_queries, args.shadow_queries
    )
    if {question.question_id for question in mini_questions + shadow_questions} & dev_ids:
        raise AssertionError("Dev leakage before candidate generation")
    log_lines.append(f"mini_queries_requested={len(mini_questions)}")
    log_lines.append(f"shadow_queries={len(shadow_questions)}")

    retrieval_config = copy.deepcopy(config)
    retrieval_config["reranker"]["type"] = "none"
    retrieval_config["reranker"].pop("ltr_model", None)
    ranker = HybridRanker(
        retrieval_config,
        documents,
        cache_dir=project_path(config, "artifacts/dense_cache"),
        reranker=None,
    )
    provider = make_serving_candidate_provider(ranker, documents)
    index_dir = ROOT / "artifacts" / "dense_cache"
    index_files = sorted(path for path in index_dir.rglob("*") if path.is_file())
    lexical_files = [path for path in index_files if path.name.startswith("lexical_")]
    dense_files = [path for path in index_files if path not in lexical_files]
    placeholder = sha256_bytes(b"pre-d0-placeholder")
    preliminary_provenance = _provenance(
        config_path,
        adapter_sha256=placeholder,
        tokenizer_sha256=placeholder,
        lexical_index_sha256=_tree_hash(lexical_files, ROOT),
        dense_index_sha256=_tree_hash(dense_files, ROOT),
        data_fingerprints=data_fingerprints,
    )
    preliminary = build_candidate_manifest(
        [*mini_questions, *shadow_questions],
        dev_ids,
        provider,
        preliminary_provenance,
    )
    mini_ids = {question.question_id for question in mini_questions}
    shadow_ids = {question.question_id for question in shadow_questions}
    d0_rows, eligible_ids, d0_stats = build_d0_pair_rows(
        preliminary, query_ids=mini_ids
    )
    eligible_set = set(eligible_ids)
    if not eligible_set:
        raise ValueError("D0 mini population rỗng")
    d0_pairs_path = staging / "training_pairs_d0.jsonl"
    _write_jsonl(d0_pairs_path, d0_rows)
    train_steps = int(args.max_steps)
    if semi_hard and train_steps == 0:
        # Kaggle mini uses two T4 processes with per-device batch 8: one exact
        # pass over the frozen paired rows is ceil(rows / global_batch_16).
        train_steps = math.ceil(len(d0_rows) / 16)
    if train_steps <= 0:
        raise ValueError("Số optimizer steps phải dương")
    log_lines.append(f"max_steps_per_arm={train_steps}")
    d0_model = staging / "models" / "d0-local-smoke-incumbent"
    logger.info(
        "D0 training started: queries=%d, pairs=%d, optimizer_steps=%d",
        len(eligible_ids),
        len(d0_rows),
        train_steps,
    )
    d0_training = _train_arm(d0_pairs_path, d0_model, train_steps)
    logger.info("D0 training complete: %s", json.dumps(d0_training, sort_keys=True))
    _release_cuda()

    adapter_sha = sha256_file(d0_model / "adapter_model.safetensors")
    adapter_meta = validate_incumbent_adapter(
        d0_model, expected_adapter_sha256=adapter_sha
    )
    frozen_provenance = _provenance(
        config_path,
        adapter_sha256=adapter_meta["clean_incumbent_adapter_sha256"],
        tokenizer_sha256=adapter_meta["tokenizer_sha256"],
        lexical_index_sha256=preliminary_provenance["lexical_index_sha256"],
        dense_index_sha256=preliminary_provenance["dense_index_sha256"],
        data_fingerprints=data_fingerprints,
    )
    candidates = rebind_candidate_manifest_provenance(preliminary, frozen_provenance)
    train_candidates = copy.deepcopy(candidates)
    train_candidates["queries"] = [
        query for query in candidates["queries"] if query["query_id"] in eligible_set
    ]
    train_candidates["query_count"] = len(train_candidates["queries"])
    shadow_candidates = copy.deepcopy(candidates)
    shadow_candidates["queries"] = [
        query for query in candidates["queries"] if query["query_id"] in shadow_ids
    ]
    shadow_candidates["query_count"] = len(shadow_candidates["queries"])

    logger.info("D0 scorer initialization started")
    d0_scorer = TransformerReranker(d0_model, batch_size=16, max_length=2048)
    scored_train_d0 = score_candidate_manifest(
        train_candidates, d0_scorer, progress_label="D0 train MaxP scoring"
    )
    scored_shadow_d0 = score_candidate_manifest(
        shadow_candidates, d0_scorer, progress_label="D0 shadow MaxP scoring"
    )
    del d0_scorer
    _release_cuda()
    selection = select_from_scored_manifest(
        scored_train_d0, policy_version=policy_version
    )
    if not all(query.get("eligible") for query in selection["queries"]):
        failures = {
            query["query_id"]: query.get("ineligible_reason")
            for query in selection["queries"]
            if not query.get("eligible")
        }
        raise ValueError(f"D1 population parity fail: {failures}")
    d1_rows = materialize_pair_rows(selection)
    validate_d1_pair_rows(d1_rows)
    if set(eligible_ids) != {str(row["question_id"]) for row in d1_rows}:
        raise ValueError("D0/D1 query population mismatch")
    if _baseline_positive_key(d0_rows) != _baseline_positive_key(d1_rows):
        raise ValueError("D0/D1 positive document/chunk mismatch")
    if len(d0_rows) != len(d1_rows):
        raise ValueError("D0/D1 pair count mismatch")
    if _cap_pairs_per_question(d1_rows, 1, 5, 0) != d1_rows:
        raise AssertionError("Trainer changed D1 selected rows")
    d1_pairs_path = staging / "training_pairs_d1.jsonl"
    d1_pairs_path.write_bytes(pair_jsonl_bytes(selection))
    if d1_pairs_path.read_bytes() != replay_pair_jsonl(selection):
        raise AssertionError("D1 replay is not byte-identical")

    d1_model = staging / "models" / challenger_model_name
    logger.info(
        "D1 training started: queries=%d, pairs=%d, optimizer_steps=%d",
        len(eligible_ids),
        len(d1_rows),
        train_steps,
    )
    d1_training = _train_arm(d1_pairs_path, d1_model, train_steps)
    logger.info("D1 training complete: %s", json.dumps(d1_training, sort_keys=True))
    _release_cuda()
    logger.info("D1 scorer initialization started")
    d1_scorer = TransformerReranker(d1_model, batch_size=16, max_length=2048)
    scored_shadow_d1 = score_candidate_manifest(
        shadow_candidates, d1_scorer, progress_label="D1 shadow MaxP scoring"
    )
    del d1_scorer
    _release_cuda()

    baseline_metrics, baseline_per_query = _evaluate_scored(scored_shadow_d0)
    challenger_metrics, challenger_per_query = _evaluate_scored(scored_shadow_d1)
    comparison = _compare_metrics(
        baseline_metrics, baseline_per_query, challenger_metrics, challenger_per_query
    )
    metrics = {
        "evidence_level": "smoke-only",
        "baseline_d0": baseline_metrics,
        "challenger": challenger_metrics,
        "challenger_policy": policy_version,
        "paired": comparison,
        "d0_mining": d0_stats,
        "d1_mining": _mining_statistics(selection, d0_rows),
        "baseline_per_query": baseline_per_query,
        "challenger_per_query": challenger_per_query,
    }
    review_rows = [
        {
            "query_id": query["query_id"],
            "query": query["query"],
            "all_gold_document_ids": query["all_gold_document_ids"],
            "selected_positive": query["selected_positive"],
            "document_id": row["candidate_document_id"],
            "pre_ltr_rank": row["candidate_pre_ltr_rank"],
            "maxp_raw_logit": row["maxp_raw_logit"],
            "selection_bucket": row["selection_bucket"],
            "training_chunk_id": row["training_chunk_id"],
            "training_passage": row["training_passage"],
            "metadata_provenance": row.get("metadata_provenance", {}),
            "relation_flags": row.get("relation_flags", []),
            "vintage_flags": row.get("vintage_flags", []),
            "ambiguous": row.get("ambiguous", False),
            "ambiguity_reasons": row.get("ambiguity_reasons", []),
            "manual_label": None,
        }
        for query in selection["queries"]
        for row in query["selected_negatives"]
    ][:200]

    _write_json(staging / "candidate_manifest_full.json", candidates)
    _write_json(staging / "candidate_manifest.json", train_candidates)
    _write_json(staging / "candidate_manifest_shadow.json", shadow_candidates)
    _write_json(staging / "scored_manifest.json", scored_train_d0)
    _write_json(staging / "scored_manifest_shadow_d0.json", scored_shadow_d0)
    _write_json(staging / "scored_manifest_shadow_d1.json", scored_shadow_d1)
    _write_json(staging / "selection_manifest.json", selection)
    _write_json(staging / "local_metrics.json", metrics)
    _write_json(staging / "environment_manifest.json", _environment_manifest())
    _write_jsonl(staging / "manual_review_sample.jsonl", review_rows)
    log_lines.append(f"eligible_train_queries={len(eligible_ids)}")
    log_lines.append(f"runtime_seconds={time.perf_counter() - started:.3f}")
    (staging / "logs").mkdir(parents=True, exist_ok=True)
    (staging / "logs" / "d1.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    run_manifest = {
        "run_id": args.run_id,
        "mode": "kaggle-mini",
        "seed": D1_SEED,
        "policy": policy_version,
        "evidence_level": "smoke-only",
        "mini_train_query_ids": eligible_ids,
        "shadow_query_ids": [query["query_id"] for query in shadow_candidates["queries"]],
        "mini_train_query_ids_sha256": sha256_bytes(canonical_json_bytes(eligible_ids)),
        "shadow_query_ids_sha256": sha256_bytes(
            canonical_json_bytes([query["query_id"] for query in shadow_candidates["queries"]])
        ),
        "max_steps_per_arm": train_steps,
        "training": {"d0": d0_training, "d1": d1_training},
        "same_pair_count": len(d0_rows) == len(d1_rows),
        "same_positive_map": _baseline_positive_key(d0_rows) == _baseline_positive_key(d1_rows),
        "provenance": candidates["provenance"],
        "data_fingerprints": data_fingerprints,
        "runtime_seconds": time.perf_counter() - started,
        "verdict_scope": "local/kaggle mini only; cannot ADOPT production",
    }
    _write_json(staging / "run_manifest.json", run_manifest)
    _publish_staged_run(staging, final_root)
    print(json.dumps({"run_root": str(final_root), "metrics": metrics}, ensure_ascii=False, indent=2))
    return final_root


class _FixtureScorer:
    def __init__(self):
        self.calls: list[str] = []

    def score_chunks_raw(self, query: str, passages: list[str]) -> np.ndarray:
        self.calls.append(query)
        return np.asarray(
            [float(passage.rsplit("logit=", 1)[1]) for passage in passages], dtype=np.float32
        )


def _fixture_provider(calls: list[str]):
    def provider(question: dict[str, Any]) -> list[dict[str, Any]]:
        qid = str(question["question_id"])
        calls.append(qid)
        candidates = []
        for rank in range(1, 41):
            gold_ids = sorted(str(value) for value in question["all_gold_document_ids"])
            document_id = gold_ids[0] if rank == 20 else f"{qid}-d{rank:02d}"
            if qid == "fixture-multi" and rank == 21:
                document_id = gold_ids[1]
            chunks = []
            for chunk_rank in range(1, 6):
                logit = 6.0 - rank * 0.15 - chunk_rank * 0.01
                if qid == "fixture-tie" and rank == 1 and chunk_rank in (1, 2):
                    logit = 5.9
                text = f"{qid}|{document_id}|{chunk_rank}|logit={logit:.6f}"
                chunks.append(
                    {
                        "chunk_id": f"{document_id}::c{chunk_rank}",
                        "chunk_text": text,
                        "chunk_text_sha256": sha256_bytes(text.encode()),
                        "sparse_chunk_rank": chunk_rank,
                        "sparse_score": 100.0 - rank - chunk_rank / 10,
                    }
                )
            quarantined = qid == "fixture-backfill" and rank <= 7
            family = "same-family" if qid == "fixture-family" and rank <= 6 else f"f-{rank}"
            candidates.append(
                {
                    "candidate_document_id": document_id,
                    "hybrid_rank": rank,
                    "sparse_rank": rank,
                    "dense_rank": 41 - rank,
                    "rrf_rank": rank,
                    "rrf_score": 2.0 / (60 + rank),
                    "retrieval_score": 2.0 / (60 + rank),
                    "document_text_sha256": sha256_bytes(document_id.encode()),
                    "exact_duplicate_of_gold": quarantined or (qid == "fixture-duplicate" and rank == 1),
                    "confirmed_duplicate_of_gold": False,
                    "confirmed_alias_of_gold": qid == "fixture-duplicate" and rank == 2,
                    "alias_provenance": "fixture" if qid == "fixture-duplicate" and rank == 2 else None,
                    "near_duplicate_score": None,
                    "normalized_instrument_family": (
                        f"unknown:{document_id}" if qid == "fixture-missing" and rank == 1 else family
                    ),
                    "family_provenance": {"source": "fixture"},
                    "relation_flags": ["parent_child"] if qid == "fixture-family" and rank == 3 else [],
                    "vintage_flags": ["wrong_vintage"] if qid == "fixture-family" and rank == 3 else [],
                    "metadata_provenance": {"source": "fixture"},
                    "ambiguous": qid == "fixture-missing" and rank == 1,
                    "ambiguity_reasons": (
                        ["missing_instrument_family_metadata"]
                        if qid == "fixture-missing" and rank == 1
                        else []
                    ),
                    "chunks": chunks,
                }
            )
        return candidates

    return provider


def run_fixture(args: argparse.Namespace) -> Path:
    final_root = ROOT / "artifacts" / "challengers" / f"d1-local-20260917-{args.run_id}"
    temp_parent = ROOT / "tmp"
    temp_parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f"d1-{args.run_id}-", dir=temp_parent))
    labels = ["multi", "blocker", "backfill", "duplicate", "family", "missing", "tie", "regular"]
    questions = [
        {
            "question_id": f"fixture-{label}",
            "query": f"fixture query {label}",
            "all_gold_document_ids": (
                ["fixture-multi-gold-a", "fixture-multi-gold-b"]
                if label == "multi"
                else [f"fixture-{label}-gold"]
            ),
        }
        for label in labels
    ]
    questions.append(
        {
            "question_id": "fixture-dev",
            "query": "fixture dev must not be called",
            "all_gold_document_ids": ["fixture-dev-gold"],
        }
    )
    fake_hash = lambda label: sha256_bytes(label.encode())
    provenance = {
        "code_commit": STARTING_HEAD,
        "working_tree_diff_sha256": _source_fingerprint(),
        "config_sha256": sha256_file(ROOT / "configs" / "production.yaml"),
        "base_model_revision": "fixture/mock-raw-logit-scorer",
        "tokenizer_sha256": fake_hash("fixture-tokenizer"),
        "clean_incumbent_adapter_sha256": fake_hash("fixture-adapter"),
        "candidate_cache_sha256": fake_hash("filled-by-builder"),
        "lexical_index_sha256": fake_hash("fixture-lexical"),
        "dense_index_sha256": fake_hash("fixture-dense"),
        "data_tree_sha256": fake_hash("fixture-data"),
        "corpus_tree_sha256": fake_hash("fixture-corpus"),
    }
    provider_calls: list[str] = []
    candidates = build_candidate_manifest(
        questions, {"fixture-dev"}, _fixture_provider(provider_calls), provenance
    )
    scorer = _FixtureScorer()
    scored = score_candidate_manifest(candidates, scorer)
    selection = select_from_scored_manifest(scored)
    pairs = materialize_pair_rows(selection)
    validate_d1_pair_rows(pairs)
    replay_ok = pair_jsonl_bytes(selection) == replay_pair_jsonl(selection)
    trainer_ok = _cap_pairs_per_question(pairs, 1, 5, 0) == pairs
    metrics = {
        "evidence_level": "functional-only",
        "input_queries": len(questions),
        "non_dev_queries": len(candidates["queries"]),
        "provider_dev_calls": sum(call == "fixture-dev" for call in provider_calls),
        "scorer_dev_calls": sum(query == "fixture dev must not be called" for query in scorer.calls),
        "eligible_queries": sum(bool(query["eligible"]) for query in selection["queries"]),
        "pairs": len(pairs),
        "exact_1_to_5": len(pairs) == 8 * 6,
        "replay_byte_identical": replay_ok,
        "trainer_preserved": trainer_ok,
        "mining": _mining_statistics(selection, []),
    }
    if not all(
        (
            metrics["provider_dev_calls"] == 0,
            metrics["scorer_dev_calls"] == 0,
            metrics["exact_1_to_5"],
            replay_ok,
            trainer_ok,
        )
    ):
        raise AssertionError(f"Fixture smoke invariant failed: {metrics}")
    _write_json(staging / "run_manifest.json", {"run_id": args.run_id, "mode": "fixture", "seed": D1_SEED})
    _write_json(staging / "candidate_manifest_full.json", candidates)
    _write_json(staging / "candidate_manifest.json", candidates)
    _write_json(staging / "scored_manifest.json", scored)
    _write_json(staging / "selection_manifest.json", selection)
    (staging / "training_pairs_d1.jsonl").write_bytes(pair_jsonl_bytes(selection))
    _write_json(staging / "local_metrics.json", metrics)
    _write_json(staging / "environment_manifest.json", _environment_manifest())
    _write_jsonl(
        staging / "manual_review_sample.jsonl",
        [
            {
                "query_id": query["query_id"],
                "document_id": row["candidate_document_id"],
                "manual_label": None,
            }
            for query in selection["queries"]
            for row in query["selected_negatives"]
        ],
    )
    (staging / "logs").mkdir(parents=True, exist_ok=True)
    (staging / "logs" / "d1.log").write_text("fixture smoke passed\n", encoding="utf-8")
    _publish_staged_run(staging, final_root)
    print(json.dumps({"run_root": str(final_root), "metrics": metrics}, ensure_ascii=False, indent=2))
    return final_root


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="mode", required=True)
    fixture = subparsers.add_parser("fixture-smoke")
    fixture.add_argument("--run-id", default="fixture-smoke")
    mini = subparsers.add_parser("kaggle-mini")
    mini.add_argument("--config", default="configs/production.yaml")
    mini.add_argument("--run-id", default="v2-rc-safeband-mini")
    mini.add_argument("--mini-train-queries", type=int, default=512)
    mini.add_argument("--shadow-queries", type=int, default=512)
    mini.add_argument("--max-steps", type=int, default=400)
    semi_hard = subparsers.add_parser("kaggle-semi-hard-mini")
    semi_hard.add_argument("--config", default="configs/production.yaml")
    semi_hard.add_argument("--run-id", default="sh6-40-mini")
    semi_hard.add_argument("--mini-train-queries", type=int, default=512)
    semi_hard.add_argument("--shadow-queries", type=int, default=256)
    semi_hard.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="0 = exact one pass over paired rows at global batch 16",
    )
    return parser


def main() -> None:
    setup_logging()
    args = build_parser().parse_args()
    if args.mode == "fixture-smoke":
        run_fixture(args)
    elif args.mode == "kaggle-mini":
        run_kaggle_mini(args)
    else:
        run_kaggle_mini(args)


if __name__ == "__main__":
    main()

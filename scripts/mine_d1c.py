"""Incumbent-aware D1-C self-mining for the full grouped-LCE experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from legal.retrieval.ranking import HybridRanker
from legal.retrieval.rerank import TransformerReranker
from legal.training.d1_self_mining import (
    D1_POLICY_SEMI_HARD,
    build_candidate_manifest,
    make_serving_candidate_provider,
    pair_jsonl_bytes,
    score_candidate_manifest,
    select_from_scored_manifest,
    sha256_file,
    validate_incumbent_adapter,
)
from legal.utils.config import load_config, project_path, require_seed
from legal.utils.data import load_documents, load_questions
from legal.utils.logging import get_logger, setup_logging


def _tree_hash(paths: list[Path], root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted((item for item in paths if item.is_file()), key=lambda p: p.as_posix()):
        try:
            relative = path.relative_to(root).as_posix()
        except ValueError:
            relative = path.as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/production.yaml")
    parser.add_argument("--incumbent", required=True)
    parser.add_argument("--out", default="artifacts/training_pairs_d1c.jsonl")
    parser.add_argument("--manifest-dir", default="artifacts/d1c_self_mining")
    args = parser.parse_args()

    setup_logging()
    logger = get_logger("mine-d1c")
    config_path = ROOT / args.config
    config = load_config(config_path)
    seed = require_seed(config)
    if seed != 2026:
        raise ValueError("D1-C khóa seed=2026")

    incumbent = project_path(config, args.incumbent)
    adapter_sha = sha256_file(incumbent / "adapter_model.safetensors")
    adapter_meta = validate_incumbent_adapter(
        incumbent, expected_adapter_sha256=adapter_sha
    )
    documents_path = project_path(config, config["data"]["documents"])
    train_path = project_path(config, config["data"]["train_questions"])
    dev_path = project_path(config, config["data"]["dev_questions"])
    documents = load_documents(documents_path)
    questions = load_questions(train_path, require_labels=True)
    dev_ids = {
        question.question_id
        for question in load_questions(dev_path, require_labels=True)
    }

    cache_dir = project_path(config, "artifacts/dense_cache")
    cache_files = [path for path in cache_dir.rglob("*") if path.is_file()]
    lexical_files = [path for path in cache_files if path.name.startswith("lexical_")]
    dense_files = [path for path in cache_files if path not in lexical_files]
    if not lexical_files or not dense_files:
        raise FileNotFoundError(
            "D1-C cần cả lexical và dense cache đã mount từ retrieval của main"
        )
    source_files = [
        path
        for parent in (ROOT / "src", ROOT / "scripts", ROOT / "configs")
        for path in parent.rglob("*")
        if path.is_file()
    ]
    data_files = [path for path in (ROOT / "data" / "legalir").rglob("*") if path.is_file()]
    corpus_files = [path for path in documents_path.rglob("*") if path.is_file()]
    config_sha256 = sha256_file(config_path)
    lexical_sha256 = _tree_hash(lexical_files, ROOT)
    dense_sha256 = _tree_hash(dense_files, ROOT)
    candidate_input_sha256 = hashlib.sha256(
        f"{lexical_sha256}\n{dense_sha256}\n{config_sha256}".encode("ascii")
    ).hexdigest()
    provenance = {
        "code_commit": os.environ.get("LEGALIR_SOURCE_COMMIT", "working-tree-bundle"),
        "working_tree_diff_sha256": _tree_hash(source_files, ROOT),
        "config_sha256": config_sha256,
        "base_model_revision": adapter_meta["base_model_revision"],
        "tokenizer_sha256": adapter_meta["tokenizer_sha256"],
        "clean_incumbent_adapter_sha256": adapter_meta[
            "clean_incumbent_adapter_sha256"
        ],
        "candidate_cache_sha256": candidate_input_sha256,
        "lexical_index_sha256": lexical_sha256,
        "dense_index_sha256": dense_sha256,
        "data_tree_sha256": _tree_hash(data_files, ROOT),
        "corpus_tree_sha256": _tree_hash(corpus_files, ROOT),
    }

    retrieval_config = json.loads(json.dumps(config))
    retrieval_config["reranker"]["type"] = "none"
    retrieval_config["reranker"].pop("ltr_model", None)
    ranker = HybridRanker(
        retrieval_config,
        documents,
        cache_dir=cache_dir,
        reranker=None,
    )
    provider = make_serving_candidate_provider(ranker, documents)
    candidates = build_candidate_manifest(
        questions,
        dev_ids,
        provider,
        provenance,
    )
    logger.info("D1-C candidate manifest: %d non-dev queries", candidates["query_count"])

    scorer = TransformerReranker(
        incumbent,
        batch_size=int(config["reranker"].get("batch_size", 16)),
        max_length=int(config["reranker"].get("max_length", 2048)),
    )
    scored = score_candidate_manifest(
        candidates,
        scorer,
        retrieval_blend=float(config["reranker"].get("retrieval_blend", 0.25)),
        reranker_fusion=str(config["reranker"].get("fusion", "weighted")),
        rrf_k=float(config["reranker"].get("rrf_k", 60.0)),
        progress_label="D1-C full incumbent MaxP scoring",
    )
    selection = select_from_scored_manifest(
        scored, policy_version=D1_POLICY_SEMI_HARD
    )
    eligible = [row for row in selection["queries"] if row.get("eligible")]
    if not eligible:
        raise ValueError("D1-C không có query eligible")
    pair_bytes = pair_jsonl_bytes(selection)
    out_path = project_path(config, args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(pair_bytes)

    manifest_dir = project_path(config, args.manifest_dir)
    _write_json(manifest_dir / "candidate_manifest.json", candidates)
    _write_json(manifest_dir / "scored_manifest.json", scored)
    _write_json(manifest_dir / "selection_manifest.json", selection)
    report = {
        "seed": seed,
        "policy": D1_POLICY_SEMI_HARD,
        "source_queries": len(selection["queries"]),
        "eligible_queries": len(eligible),
        "ineligible_queries": len(selection["queries"]) - len(eligible),
        "pairs": len(pair_bytes.splitlines()),
        "pairs_path": str(out_path),
        "pairs_sha256": hashlib.sha256(pair_bytes).hexdigest(),
        "incumbent": str(incumbent),
        "incumbent_adapter_sha256": adapter_sha,
        "reranker_fusion": config["reranker"].get("fusion", "weighted"),
    }
    _write_json(manifest_dir / "run_manifest.json", report)
    logger.info("D1-C self-mining complete: %s", report)


if __name__ == "__main__":
    main()

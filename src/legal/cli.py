from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from legal.generation.pipeline import QAPipeline, evaluate_answers, load_qa_examples
from legal.generation.submission import (
    answers_to_submission,
    load_submission_answers,
)
from legal.generation.submission import (
    create_submission_files as qa_create_submission_files,
)
from legal.generation.submission import (
    validate_submission as qa_validate_submission,
)
from legal.retrieval.audit import run_audit
from legal.retrieval.bench_dense import run_bench_dense
from legal.retrieval.evaluation import evaluate_candidate_recall, evaluate_rankings
from legal.retrieval.pipeline import RetrievalPipeline
from legal.retrieval.submission import (
    create_submission_files as ir_create_submission_files,
)
from legal.retrieval.submission import (
    rankings_to_submission,
)
from legal.retrieval.submission import (
    validate_submission as ir_validate_submission,
)
from legal.training import (
    mine_training_pairs,
    prepare_sft_records,
    save_training_pairs,
    sweep_chunk_n,
    train_feature_reranker,
    train_generator,
    train_transformer_reranker,
)
from legal.utils.config import load_config, project_path, require_seed
from legal.utils.data import load_documents, load_questions
from legal.utils.graceful import force_utf8_stdio, run_cli
from legal.utils.logging import get_logger, setup_logging, stage
from legal.utils.models import Question


def _add_override_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Ghi đè config, key lồng nhau cách bởi dấu chấm (ví dụ reranker.model_path=artifacts/x)",
    )


def _logging_path(config: dict[str, Any], log_file: str | Path) -> Path:
    """Resolve a configured log path, including config-free training commands."""

    return project_path(config, log_file) if "_project_root" in config else Path(log_file)


def _setup_logging(config: dict[str, Any]) -> logging.Logger:
    logging_config = config.get("logging", {})
    log_file = logging_config.get("file", "artifacts/logs/runtime.log")
    log_path = _logging_path(config, log_file)
    setup_logging(
        logging_config.get("level", "INFO"),
        log_path,
    )
    return get_logger("cli")


def _load_documents(config: dict[str, Any]):
    logger = _setup_logging(config)
    with stage(logger, "load documents"):
        return load_documents(project_path(config, config["data"]["documents"]))


def _load_ir_questions(config: dict[str, Any], key: str, require_labels: bool) -> list[Question]:
    logger = _setup_logging(config)
    with stage(logger, f"load {key}"):
        return load_questions(
            project_path(config, config["data"][key]), require_labels=require_labels
        )


def _load_qa_examples(config: dict[str, Any], key: str, require_answers: bool):
    logger = _setup_logging(config)
    with stage(logger, f"load {key}"):
        return load_qa_examples(
            project_path(config, config["data"][key]), require_answers=require_answers
        )


def _print(result: dict[str, Any]) -> None:
    print(json.dumps(result, ensure_ascii=False, indent=2))


def command_ir_inspect(args) -> None:
    config = load_config(args.config, args.override)
    logger = _setup_logging(config)
    documents = _load_documents(config)
    train_questions = _load_ir_questions(config, "train_questions", True)
    test_questions = _load_ir_questions(config, "test_questions", False)
    valid_ids = {document.document_id for document in documents}
    invalid_labels = sorted(
        {
            document_id
            for question in train_questions
            for document_id in question.positive_document_ids
            if document_id not in valid_ids
        }
    )
    logger.info(
        "Inspect: %d documents, %d train, %d test, %d invalid labels",
        len(documents),
        len(train_questions),
        len(test_questions),
        len(invalid_labels),
    )
    _print(
        {
            "documents": len(documents),
            "train_questions": len(train_questions),
            "test_questions": len(test_questions),
            "invalid_labels": invalid_labels,
            "sample_document_id": documents[0].document_id,
            "sample_question_id": train_questions[0].question_id,
        }
    )
    if invalid_labels:
        raise SystemExit(2)


def command_ir_train_feature(args) -> None:
    config = load_config(args.config, args.override)
    logger = _setup_logging(config)
    documents = _load_documents(config)
    questions = _load_ir_questions(config, "train_questions", True)
    output = project_path(config, args.output or config["reranker"]["model_path"])
    with stage(logger, "train feature reranker"):
        result = train_feature_reranker(
            config, documents, questions, output, negatives_per_query=args.negatives
        )
    _print({"saved_to": str(output), **result})


def command_ir_mine(args) -> None:
    config = load_config(args.config, args.override)
    logger = _setup_logging(config)
    use_hybrid = bool(getattr(args, "use_hybrid_candidates", False))
    # Mining protocol sparse-only (default): hard-negatives phải cùng phân
    # phối retrieval thô (trước rerank/dense) như lúc dump/predict chọn
    # candidate. Vào code thay vì tin config — config gộp production.yaml
    # bật dense cho eval/predict.
    # Ngoại lệ: --use-hybrid-candidates GIỮ dense bật để mine từ đúng
    # candidate inference (stage-aware, RRF top-K docs) — fix mismatch
    # sparse-train vs hybrid-inference (benchmark 13/09).
    dense = config.setdefault("retrieval", {}).setdefault("dense", {})
    if dense.get("enabled") and not use_hybrid:
        dense["enabled"] = False
        logger.info("Mining protocol sparse-only — tắt retrieval.dense.enabled (bị bật trong config)")
    documents = _load_documents(config)
    questions = _load_ir_questions(config, "train_questions", True)
    if args.sweep:
        ns = [int(item) for item in args.sweep_ns.split(",") if item.strip()]
        with stage(logger, "sweep chunk N candidates"):
            stats = sweep_chunk_n(
                config,
                documents,
                questions,
                ns=ns,
                max_questions=args.max_questions,
                negatives_per_query=args.negatives,
                dedup_per_doc=args.sweep_dedup,
                neg_min_rank=args.neg_min_rank,
            )
        logger.info(
            "%-5s %-10s %-12s %-12s %-12s %s",
            "N",
            "retained%",
            "med_pos",
            "med_neg_rank",
            "med_pairs",
            "questions",
        )
        for row in stats["per_n"]:
            logger.info(
                "%-5d %-10s %-12s %-12s %-12s %d",
                row["n"],
                f"{row['retained_pct']:.1f}",
                f"{row['median_positive_chunks']:.1f}",
                f"{row['median_negative_rank']:.0f}",
                f"{row['median_pairs_per_question']:.1f}",
                row["retained_questions"],
            )
        output = project_path(config, args.sweep_output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("Đã ghi kết quả sweep vào %s", output)
        _print(stats)
        return
    with stage(logger, "mine training pairs"):
        cap_pos = args.cap_pos if args.cap_pos is not None else config.get("training", {}).get("cap_pos")
        cap_hard = args.cap_hard if args.cap_hard is not None else config.get("training", {}).get("cap_hard")
        exclude_ids: set[str] | None = None
        if args.exclude_dev or config.get("training", {}).get("exclude_dev"):
            dev_questions = config.get("data", {}).get("dev_questions")
            if not dev_questions:
                raise SystemExit(
                    "exclude-dev cần data.dev_questions trong config — config hiện tại không có"
                )
            dev_path = project_path(config, dev_questions)
            exclude_ids = {
                str(key) for key in json.loads(dev_path.read_text(encoding="utf-8"))
            }
        records = mine_training_pairs(
            config,
            documents,
            questions,
            negatives_per_query=args.negatives,
            random_negatives=args.random,
            chunk_n=args.chunk_n,
            dedup_per_doc=args.dedup,
            neg_min_rank=args.neg_min_rank,
            cap_pos=cap_pos,
            cap_hard=cap_hard,
            exclude_question_ids=exclude_ids,
            use_hybrid_candidates=use_hybrid,
            hybrid_candidate_k=getattr(args, "hybrid_candidate_k", None),
            score_source=getattr(args, "mine_score_source", "sparse"),
            perc_pos=float(getattr(args, "perc_pos", 0.95)),
        )
    output = project_path(config, args.output or config.get("training", {}).get("pairs_path", "artifacts/training_pairs.jsonl"))
    save_training_pairs(output, records)
    logger.info("Đã ghi %d pairs vào %s", len(records), output)
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    logger.info("SHA256: %s", digest)
    _print(
        {
            "saved_to": str(output),
            "pairs": len(records),
            "questions": len({record["question_id"] for record in records}),
            "sha256": digest,
        }
    )


def command_ir_train_transformer(args) -> None:
    logger = _setup_logging({})
    config = load_config(args.config, args.override) if getattr(args, "config", None) else {}

    def resolve(flag_value, config_key: str, default):
        """3 tầng: CLI flag (nếu truyền) > config training.* > default."""
        if flag_value is not None:
            return flag_value
        node: Any = config
        for part in config_key.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def resolve_flag(flag_value, config_key: str, default: bool) -> bool:
        """Cho store_true flag: None (absent) → config → default."""
        if flag_value:
            return True
        value = resolve(None, config_key, default)
        return bool(value)

    pairs = resolve(args.pairs, "training.pairs_path", None)
    output = resolve(args.output, "training.output", None)
    if not pairs or not output:
        raise ValueError(
            "train-transformer cần --pairs/--output hoặc config training.pairs_path/training.output"
        )

    with stage(logger, "train transformer reranker"):
        if args.seed is not None:
            seed = args.seed
        elif config:
            seed = require_seed(config)
        else:
            raise ValueError(
                "train-transformer cần --seed hoặc config có seed — "
                "không default câm (fix 14/09)"
            )
        train_transformer_reranker(
            pairs,
            output,
            seed=seed,
            base_model=resolve(args.base_model, "training.base_model", "BAAI/bge-reranker-v2-m3"),
            epochs=resolve(args.epochs, "training.epochs", 2.0),
            max_length=resolve(args.max_length, "training.max_length", 768),
            batch_size=resolve(args.batch_size, "training.batch_size", 1),
            gradient_accumulation_steps=resolve(
                args.gradient_accumulation, "training.gradient_accumulation", 16
            ),
            max_steps=resolve(args.max_steps, "training.max_steps", -1),
            max_train_samples=resolve(args.max_train_samples, "training.max_train_samples", None),
            resume=resolve_flag(args.resume, "training.resume", False),
            save_steps=resolve(args.save_steps, "training.save_steps", None),
            save_total_limit=resolve(args.save_total_limit, "training.save_total_limit", 2),
            gradient_checkpointing=resolve_flag(
                args.gradient_checkpointing, "training.gradient_checkpointing", False
            ),
            group_by_length=resolve_flag(
                args.group_by_length, "training.group_by_length", False
            ),
            pos_per_question=resolve(
                args.pos_per_question, "training.pos_per_question", None
            ),
            neg_hard_per_question=resolve(
                args.neg_hard_per_question, "training.neg_hard_per_question", None
            ),
            neg_random_per_question=resolve(
                args.neg_random_per_question, "training.neg_random_per_question", None
            ),
        )


def command_ir_index_dense(args) -> None:
    config = load_config(args.config, args.override)
    logger = _setup_logging(config)
    from legal.chunking.chunking import load_chunks
    from legal.indexing.dense import DenseRetriever, resolve_dense_config
    from legal.indexing.store import ChunkStore

    dense_config = resolve_dense_config(config)
    if not dense_config.get("enabled", False):
        logger.error("retrieval.dense.enabled=false — index-dense không làm gì cả")
        raise SystemExit(2)
    limit = getattr(args, "limit", None)
    skip_store = bool(getattr(args, "skip_store", False))
    documents = _load_documents(config)
    cache_dir = project_path(config, "artifacts/dense_cache")
    store = None
    if skip_store:
        logger.info("--skip-store: bỏ qua build ChunkStore (không phục vụ đường dense)")
        with stage(logger, "load chunks"):
            chunks, _fingerprint = load_chunks(
                documents, config.get("chunking") or config["retrieval"].get("chunking"), cache_dir
            )
    else:
        with stage(logger, "build chunk store (DuckDB)"):
            chunks, fingerprint = load_chunks(
                documents, config.get("chunking") or config["retrieval"].get("chunking"), cache_dir
            )
            store = ChunkStore(project_path(config, config.get("indexing", {}).get("db_path", "artifacts/index/legal.duckdb")))
            store.build(documents, chunks, fingerprint)
    if limit:
        chunks = chunks[:limit]
        logger.info("--limit %d: smoke encode %d/%d chunks — bỏ qua cache write + faiss", limit, len(chunks), limit)
    with stage(logger, f"fit dense retriever ({dense_config.get('model')})"):
        retriever = DenseRetriever(dense_config, cache_dir=cache_dir)
        if limit:
            retriever.fit_chunks(chunks, documents, write_cache=False, build_index=False)
        else:
            retriever.fit(documents)
    embeddings = retriever.embeddings
    _print(
        {
            "model": dense_config.get("model"),
            "embeddings": int(embeddings.shape[0]) if embeddings is not None else 0,
            "dim": int(embeddings.shape[1]) if embeddings is not None else 0,
            "cache": str(retriever.cache_path) if retriever.cache_path else None,
            "documents": len(documents),
            "chunk_store": str(store.db_path) if store is not None else "(skipped)",
        }
    )


def command_ir_index_lexical(args) -> None:
    config = load_config(args.config, args.override)
    logger = _setup_logging(config)
    documents = _load_documents(config)
    from legal.indexing.sparse import LexicalRetriever

    cache_dir = project_path(config, "artifacts/dense_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    with stage(logger, "fit lexical TF-IDF"):
        retriever = LexicalRetriever(config.get("retrieval", {}), cache_dir=cache_dir)
        retriever.fit(documents)
    _print(
        {
            "chunks": len(retriever.chunks),
            "vocab_size": retriever.vectorizer.max_features if hasattr(retriever, "vectorizer") else 0,
            "cache_dir": str(cache_dir),
        }
    )


def _run_sharded(task: str, command: str, args, parts: list[str]) -> None:
    """Spawn `args.parallel` subprocess — mỗi cái ghim 1 GPU qua
    CUDA_VISIBLE_DEVICES và xử lý shard của mình (child nhận
    --shard-index/--shard-count + --rankings-out part tương ứng)."""
    procs = []
    for shard in range(args.parallel):
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(shard)
        env["LEGALIR_SHARD_INDEX"] = str(shard)
        cmd = [
            sys.executable,
            "-m",
            "legal.cli",
            "--task",
            task,
            command,
            "--config",
            args.config,
            *[
                item
                for override in (args.override or [])
                for item in ("--override", override)
            ],
            "--shard-index",
            str(shard),
            "--shard-count",
            str(args.parallel),
        ]
        if getattr(args, "questions", None):
            cmd += ["--questions", args.questions]
        if getattr(args, "max_questions", None):
            cmd += ["--max-questions", str(args.max_questions)]
        cmd += ["--rankings-out", parts[shard]]
        procs.append(subprocess.Popen(cmd, env=env))
    codes = [proc.wait() for proc in procs]
    if any(codes):
        raise SystemExit(f"Shard thất bại, exit codes: {codes}")


def command_ir_evaluate(args) -> None:
    parallel = int(getattr(args, "parallel", 1) or 1)
    shard_count = int(getattr(args, "shard_count", 1) or 1)
    config = load_config(args.config, args.override)
    # Dump/evaluate luôn pre-LTR: gate paired so pre-LTR vs OOF — nếu lọt
    # ltr_model thì dump là post-LTR và mọi số gate sai lệch. Vào code thay vì
    # tin config (config gộp production.yaml chứa ltr_model cho predict).
    popped_ltr = config.get("reranker", {}).pop("ltr_model", None)
    logger = _setup_logging(config)
    if popped_ltr:
        logger.info("Evaluate/dump pre-LTR — bỏ reranker.ltr_model=%s", popped_ltr)
    documents = _load_documents(config)
    questions_arg = args.questions or config.get("data", {}).get("dev_questions")
    if questions_arg:
        with stage(logger, f"load {questions_arg}"):
            questions = load_questions(
                project_path(config, questions_arg), require_labels=True
            )
    else:
        questions = _load_ir_questions(config, "train_questions", True)
    if getattr(args, "max_questions", None):
        questions = questions[: args.max_questions]
        logger.info("Debug: chỉ đánh giá %d câu đầu", len(questions))
    top_k = args.top_k or int(config["output"].get("top_k", 5))

    rankings_out = args.rankings_out or config.get("output", {}).get("rankings_out")

    if parallel > 1 and shard_count == 1:
        # Parent: spawn shards (mỗi GPU một nửa câu), gộp rankings, evaluate.
        parts = [
            project_path(config, f"artifacts/rankings_part{index}.json")
            for index in range(parallel)
        ]
        _run_sharded("ir", "evaluate", args, parts)
        rankings_full: dict[str, list[str]] = {}
        for part in parts:
            rankings_full.update(json.loads(Path(part).read_text(encoding="utf-8")))
        if rankings_out:
            candidate_k = int(config.get("reranker", {}).get("candidate_k", 40))
            Path(rankings_out).parent.mkdir(parents=True, exist_ok=True)
            Path(rankings_out).write_text(
                json.dumps(
                    {qid: rows[:candidate_k] for qid, rows in rankings_full.items()},
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        with stage(logger, f"merge {len(rankings_full)} rankings từ {parallel} shards"):
            metrics = evaluate_rankings(questions, rankings_full, top_k=top_k)
        _print(metrics)
        return

    if shard_count > 1:
        questions = questions[args.shard_index :: shard_count]
        logger.info(
            "Shard %d/%d — %d câu", args.shard_index + 1, shard_count, len(questions)
        )
    with stage(logger, "fit retrieval pipeline"):
        pipeline = RetrievalPipeline(config, documents)
    with stage(logger, f"predict + evaluate top_k={top_k}"):
        rankings = pipeline.predict(questions)
    if rankings_out:
        candidate_k = int(config.get("reranker", {}).get("candidate_k", 40))
        rankings_payload = {
            question_id: [
                {
                    "document_id": row.document_id,
                    "score": row.score,
                    "lexical_score": row.lexical_score,
                    "dense_score": row.dense_score,
                    "reference_score": row.reference_score,
                    "metadata_score": row.metadata_score,
                    "reranker_score": row.reranker_score,
                }
                for row in rows[:candidate_k]
            ]
            for question_id, rows in rankings.items()
        }
        Path(rankings_out).parent.mkdir(parents=True, exist_ok=True)
        Path(rankings_out).write_text(
            json.dumps(rankings_payload, ensure_ascii=False), encoding="utf-8"
        )
        return
    metrics = evaluate_rankings(questions, rankings, top_k=top_k)
    _print(metrics)


def command_ir_evaluate_candidates(args) -> None:
    config = load_config(args.config, args.override)
    logger = _setup_logging(config)
    documents = _load_documents(config)
    questions = _load_ir_questions(config, "train_questions", True)
    with stage(logger, "fit retrieval pipeline"):
        pipeline = RetrievalPipeline(config, documents)
    cutoffs = (
        tuple(int(value) for value in args.cutoffs.split(","))
        if args.cutoffs
        else (5, 10, 20, 30, 40, 50, 60, 80, 100, 150, 250)
    )
    with stage(logger, "predict + evaluate candidate recall"):
        metrics = evaluate_candidate_recall(
            questions, pipeline.predict(questions), cutoffs=cutoffs
        )
    _print(metrics)


def command_ir_audit(args) -> None:
    config = load_config(args.config, args.override)
    logger = _setup_logging(config)
    documents = _load_documents(config)
    if args.questions:
        with stage(logger, f"load {args.questions}"):
            questions = load_questions(
                project_path(config, args.questions), require_labels=True
            )
    else:
        questions = _load_ir_questions(config, "train_questions", True)
    with stage(logger, "fit retrieval pipeline"):
        pipeline = RetrievalPipeline(config, documents)
    reranker_config = config.get("reranker", {})
    with stage(logger, "audit misses + xuất samples"):
        report = run_audit(
            pipeline,
            questions,
            project_path(config, args.output),
            candidate_k=int(reranker_config.get("candidate_k", 80)),
            top_k=args.top_k or int(config["output"].get("top_k", 5)),
            sample_non_gold=args.sample_non_gold,
            sample_gold_chunks=args.sample_gold_chunks,
        )
    _print(report)


def command_ir_bench_dense(args) -> None:
    config = load_config(args.config, args.override)
    logger = _setup_logging(config)
    documents = _load_documents(config)
    if args.questions:
        with stage(logger, f"load {args.questions}"):
            questions = load_questions(
                project_path(config, args.questions), require_labels=True
            )
    else:
        questions = _load_ir_questions(config, "train_questions", True)
    with stage(logger, f"bench dense pool ({args.model}, top {args.top_chunks} chunks)"):
        report = run_bench_dense(
            config,
            documents,
            questions,
            project_path(config, args.output),
            model_name=args.model,
            top_chunks=args.top_chunks,
            batch_size=args.batch_size,
            max_seq_length=args.max_seq,
            cache_dir=project_path(config, "artifacts/dense_cache"),
            hybrid_weights=tuple(float(w) for w in args.hybrid_weights.split(",")),
        )
    _print(report)


def command_ir_debug_dense_fusion(args) -> None:
    """Phân biệt giả thuyết A/B sau khi eval hybrid ra kết quả trùng sparse:
    A — fusion dense vô hiệu (rankings identical); B — fusion hoạt động nhưng
    tổng matches top-5 trùng khớp. In per-question: overlap top-`candidate_k`
    giữa 2 phiên bản candidates, top-5 + matches cạnh nhau."""
    config = load_config(args.config, args.override)
    logger = _setup_logging(config)
    documents = _load_documents(config)
    with stage(logger, f"load {args.questions}"):
        questions = load_questions(
            project_path(config, args.questions), require_labels=True
        )[: args.num_questions]
    candidate_k = int(config.get("reranker", {}).get("candidate_k", 40))

    config_sparse = copy.deepcopy(config)
    config_sparse.setdefault("retrieval", {}).setdefault("dense", {})["enabled"] = False

    with stage(logger, "fit pipeline HYBRID (dense bật)"):
        pipeline_hybrid = RetrievalPipeline(config, documents)
    with stage(logger, "fit pipeline SPARSE (dense tắt)"):
        pipeline_sparse = RetrievalPipeline(config_sparse, documents)

    with stage(logger, f"rank {len(questions)} câu × 2 phiên bản"):
        rankings_hybrid = pipeline_hybrid.predict(questions)
        rankings_sparse = pipeline_sparse.predict(questions)

    total_h = total_s = diff_candidates = diff_matches = 0
    saved: list[str] = []  # hybrid hit, sparse miss
    lost: list[str] = []  # sparse hit, hybrid miss
    overlaps: list[float] = []
    lines: list[str] = []
    for question in questions:
        qid = question.question_id
        relevant = set(question.positive_document_ids)
        rows_h = rankings_hybrid[qid]
        rows_s = rankings_sparse[qid]
        top_h = [row.document_id for row in rows_h[:candidate_k]]
        top_s = [row.document_id for row in rows_s[:candidate_k]]
        overlap = len(set(top_h) & set(top_s))
        overlaps.append(overlap)
        if overlap < candidate_k:
            diff_candidates += 1
        matches_h = sum(1 for row in rows_h[:5] if row.document_id in relevant)
        matches_s = sum(1 for row in rows_s[:5] if row.document_id in relevant)
        total_h += matches_h
        total_s += matches_s
        if matches_h > matches_s:
            saved.append(qid)
        elif matches_h < matches_s:
            lost.append(qid)
        if matches_h != matches_s:
            diff_matches += 1

        def _fmt(rows: list) -> str:
            return "  ".join(
                f"{row.document_id}({row.reranker_score:.3f})" for row in rows[:5]
            )

        if matches_h != matches_s or overlap < candidate_k // 2:
            lines.append(
                f"{qid} | overlap@{candidate_k}: {overlap}/{candidate_k} | "
                f"matches hybrid {matches_h}/{len(relevant)} vs sparse {matches_s}/{len(relevant)}\n"
                f"  hybrid top5: {_fmt(rows_h)}\n"
                f"  sparse top5: {_fmt(rows_s)}"
            )

    report = {
        "questions": len(questions),
        "candidate_k": candidate_k,
        "questions_with_different_candidates": diff_candidates,
        "questions_with_different_matches": diff_matches,
        "total_matches_top5_hybrid": total_h,
        "total_matches_top5_sparse": total_s,
        "saved_by_hybrid": {"count": len(saved), "question_ids": saved[:50]},
        "lost_by_hybrid": {"count": len(lost), "question_ids": lost[:50]},
        "overlap_top_candidates": {
            "mean": round(float(np.mean(overlaps)), 1) if overlaps else 0.0,
            "median": float(np.median(overlaps)) if overlaps else 0.0,
            "min": int(min(overlaps)) if overlaps else 0,
            "full_overlap_questions": sum(1 for o in overlaps if o == candidate_k),
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "\n".join(lines)
        + "\n\n"
        + f"SAVED by hybrid ({len(saved)}): {saved}\n"
        + f"LOST by hybrid ({len(lost)}): {lost}\n\n"
        + json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info(
        "Debug fusion: %d/%d câu có candidates khác nhau; matches top-5 "
        "hybrid %d vs sparse %d; SAVED %d câu, LOST %d câu; overlap TB %.1f/%d "
        "— output: %s",
        diff_candidates,
        len(questions),
        total_h,
        total_s,
        len(saved),
        len(lost),
        float(np.mean(overlaps)) if overlaps else 0.0,
        candidate_k,
        output,
    )
    _print(report)


def command_ir_predict(args) -> None:
    parallel = int(getattr(args, "parallel", 1) or 1)
    shard_count = int(getattr(args, "shard_count", 1) or 1)
    config = load_config(args.config, args.override)
    logger = _setup_logging(config)
    documents = _load_documents(config)
    questions = _load_ir_questions(config, "test_questions", False)
    if args.max_questions:
        questions = questions[: args.max_questions]
        logger.info("Debug: chỉ predict %d câu hỏi đầu", len(questions))
    top_k = int(config["output"].get("top_k", 5))

    if parallel > 1 and shard_count == 1:
        parts = [
            project_path(config, f"artifacts/submission_part{index}.json")
            for index in range(parallel)
        ]
        _run_sharded("ir", "predict", args, parts)
        payload: dict[str, dict[str, list[str]]] = {}
        for part in parts:
            payload.update(json.loads(Path(part).read_text(encoding="utf-8")))
        json_path, zip_path = _submission_paths(config, args)
        ir_create_submission_files(payload, json_path, zip_path)
        result = ir_validate_submission(
            zip_path,
            expected_question_ids={question.question_id for question in questions},
            valid_document_ids={document.document_id for document in documents},
            minimum_documents=int(config["output"].get("minimum_documents", 3)),
            maximum_documents=int(config["output"].get("maximum_documents", 5)),
        )
        logger.info("Submission hợp lệ: %d questions", result["questions"])
        _print({"json": str(json_path), "zip": str(zip_path), **result})
        return

    if shard_count > 1:
        questions = questions[args.shard_index :: shard_count]
        logger.info(
            "Shard %d/%d — %d câu", args.shard_index + 1, shard_count, len(questions)
        )
    with stage(logger, "fit retrieval pipeline"):
        pipeline = RetrievalPipeline(config, documents)
    with stage(logger, "predict test set"):
        rankings = pipeline.predict(questions)
    if args.max_questions and shard_count == 1:
        logger.info("Debug mode — bỏ qua ghi/nộp submission")
        return
    payload = rankings_to_submission(questions, rankings, top_k=top_k)
    if getattr(args, "rankings_out", None):
        Path(args.rankings_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.rankings_out).write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )
        return
    json_path, zip_path = _submission_paths(config, args)
    ir_create_submission_files(payload, json_path, zip_path)
    result = ir_validate_submission(
        zip_path,
        expected_question_ids={question.question_id for question in questions},
        valid_document_ids={document.document_id for document in documents},
        minimum_documents=int(config["output"].get("minimum_documents", 3)),
        maximum_documents=int(config["output"].get("maximum_documents", 5)),
    )
    logger.info("Submission hợp lệ: %d questions", result["questions"])
    _print({"json": str(json_path), "zip": str(zip_path), **result})


def _submission_paths(config, args) -> tuple[Path, Path]:
    """(json, zip) cho bài nộp — flag > config output.submission > default.

    output.submission trỏ file ZIP; json sinh cạnh đó (cùng tên, .json).
    Trước đây zip/json là hardcode — predict ghi đè bài nộp thật dù config
    trỏ chỗ khác (vụ đè dump 02/09 là cùng bệnh).
    """
    default = config.get("output", {}).get("submission", "submissions/ir/submission.zip")
    zip_path = project_path(config, args.zip_output or default)
    json_path = project_path(config, args.json_output or zip_path.with_suffix(".json"))
    return json_path, zip_path


def command_ir_validate(args) -> None:
    config = load_config(args.config, args.override)
    logger = _setup_logging(config)
    documents = _load_documents(config)
    questions = _load_ir_questions(config, "test_questions", False)
    submission = (
        args.submission
        or config.get("output", {}).get("submission", "submissions/ir/submission.zip")
    )
    with stage(logger, "validate submission"):
        result = ir_validate_submission(
            submission,
            expected_question_ids={question.question_id for question in questions},
            valid_document_ids={document.document_id for document in documents},
            minimum_documents=int(config["output"].get("minimum_documents", 3)),
            maximum_documents=int(config["output"].get("maximum_documents", 5)),
        )
    _print(result)


def command_qa_inspect(args) -> None:
    config = load_config(args.config, args.override)
    logger = _setup_logging(config)
    documents = _load_documents(config)
    train_examples = _load_qa_examples(config, "train_questions", True)
    test_examples = _load_qa_examples(config, "test_questions", False)
    logger.info(
        "Inspect: %d documents, %d train, %d test",
        len(documents),
        len(train_examples),
        len(test_examples),
    )
    _print(
        {
            "documents": len(documents),
            "train_questions": len(train_examples),
            "test_questions": len(test_examples),
            "question_id_overlap": len(
                {example.question_id for example in train_examples}
                & {example.question_id for example in test_examples}
            ),
            "sample_document_id": documents[0].document_id,
            "sample_question_id": train_examples[0].question_id,
        }
    )


def _build_qa_pipeline(config, memory_examples=None):
    return QAPipeline(config, _load_documents(config), memory_examples=memory_examples)


def command_qa_predict(args) -> None:
    config = load_config(args.config, args.override)
    logger = _setup_logging(config)
    train_path = project_path(config, config["data"]["train_questions"])
    with stage(logger, "load train examples"):
        train_examples = (
            load_qa_examples(train_path, require_answers=True) if train_path.exists() else []
        )
    test_examples = _load_qa_examples(config, "test_questions", False)
    with stage(logger, "build pipeline"):
        pipeline = _build_qa_pipeline(config, memory_examples=train_examples)
    with stage(logger, "predict test set"):
        answers = pipeline.predict(test_examples)
    payload = answers_to_submission(test_examples, answers)
    default = config.get("output", {}).get("submission", "submissions/qa/submission.zip")
    zip_path = project_path(config, args.zip_output or default)
    json_path = project_path(config, args.json_output or zip_path.with_suffix(".json"))
    qa_create_submission_files(payload, json_path, zip_path)
    result = qa_validate_submission(
        zip_path, expected_question_ids={example.question_id for example in test_examples}
    )
    logger.info("Submission hợp lệ: %d questions", result["questions"])
    _print({"json": str(json_path), "zip": str(zip_path), **result})


def command_qa_validate(args) -> None:
    config = load_config(args.config, args.override)
    logger = _setup_logging(config)
    test_examples = _load_qa_examples(config, "test_questions", False)
    submission = (
        args.submission
        or config.get("output", {}).get("submission", "submissions/qa/submission.zip")
    )
    with stage(logger, "validate submission"):
        result = qa_validate_submission(
            submission,
            expected_question_ids={example.question_id for example in test_examples},
        )
    _print(result)


def command_qa_evaluate(args) -> None:
    config = load_config(args.config, args.override)
    logger = _setup_logging(config)
    configured_path = args.questions or config["data"].get(
        "validation_questions", config["data"]["train_questions"]
    )
    evaluation_path = project_path(config, configured_path)
    with stage(logger, "load evaluation examples"):
        examples = load_qa_examples(evaluation_path, require_answers=True)
    if args.submission:
        answers = load_submission_answers(args.submission)
    else:
        # Never feed the evaluated references into nearest-answer memory.
        train_path = project_path(config, config["data"]["train_questions"])
        same_file = Path(train_path).resolve() == Path(evaluation_path).resolve()
        memory_examples = (
            load_qa_examples(train_path, require_answers=True)
            if not same_file and Path(train_path).exists()
            else []
        )
        with stage(logger, "build pipeline"):
            pipeline = _build_qa_pipeline(config, memory_examples=memory_examples)
        with stage(logger, "predict evaluation set"):
            answers = pipeline.predict(examples)
    with stage(logger, "evaluate answers"):
        metrics = evaluate_answers(examples, answers)
    _print(metrics)


def command_qa_prepare_sft(args) -> None:
    config = load_config(args.config, args.override)
    logger = _setup_logging(config)
    input_path = project_path(config, args.input or config["data"]["train_questions"])
    output_path = project_path(config, args.output)
    with stage(logger, "prepare SFT records"):
        rows = prepare_sft_records(input_path, output_path)
    logger.info("Đã ghi %d records vào %s", rows, output_path)
    _print({"saved_to": str(output_path), "examples": rows})


def command_qa_train_generator(args) -> None:
    config = load_config(args.config, args.override)
    logger = _setup_logging(config)
    input_path = project_path(config, args.input or config["data"]["train_questions"])
    output_path = project_path(config, args.output)
    with stage(logger, "train generator"):
        train_generator(
            input_path,
            output_path,
            base_model=args.base_model,
            epochs=args.epochs,
            max_length=args.max_length,
            batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation,
            resume=args.resume,
            save_steps=args.save_steps,
            save_total_limit=args.save_total_limit,
        )


def _add_common_args(
    parser: argparse.ArgumentParser,
    *,
    with_override: bool = True,
    required_config: bool = True,
) -> None:
    parser.add_argument("--config", required=required_config)
    if with_override:
        _add_override_argument(parser)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="legal", description="UIT DSC 2026 LegalIR/LegalQA unified pipeline"
    )
    parser.add_argument(
        "--task", choices=("ir", "qa"), required=True, help="Task cần chạy (pipeline tương ứng)"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Shared commands (giữ nguyên tên lệnh từ legalir/legalqa cũ).
    inspect = subparsers.add_parser("inspect", help="Kiểm tra schema và liên kết nhãn")
    _add_common_args(inspect)
    inspect.set_defaults(func=None)

    evaluate = subparsers.add_parser("evaluate", help="Đánh giá trên train/validation set")
    _add_common_args(evaluate)
    evaluate.add_argument("--questions", help="(QA/IR) File câu hỏi để đánh giá (IR: thay thế train_questions, vd dev set)")
    evaluate.add_argument("--submission", help="(QA) Đánh giá submission có sẵn thay vì predict")
    evaluate.add_argument("--top-k", type=int, choices=(3, 4, 5), help="(IR) Số answer mỗi câu")
    evaluate.add_argument("--max-questions", type=int, help="(IR) Debug: chỉ đánh giá N câu đầu")
    evaluate.add_argument("--parallel", type=int, default=1, help="(IR) Số GPU — >1 thì spawn shard, mỗi GPU một nửa câu")
    evaluate.add_argument("--shard-index", type=int, default=0, help="(Nội bộ) Chỉ số shard hiện tại")
    evaluate.add_argument("--shard-count", type=int, default=1, help="(Nội bộ) Tổng số shard")
    evaluate.add_argument("--rankings-out", help="(Nội bộ/Smoke) Ghi rankings JSON ra file thay vì evaluate")
    evaluate.set_defaults(func=None)

    evaluate_candidates = subparsers.add_parser(
        "evaluate-candidates",
        help="(IR) Đo candidate Recall@K trước reranker (mặc định 5..250)",
    )
    _add_common_args(evaluate_candidates)
    evaluate_candidates.add_argument(
        "--cutoffs",
        help="(IR) Các mốc K cách nhau bởi dấu phẩy, vd: 5,40,80,250",
    )
    evaluate_candidates.set_defaults(func=command_ir_evaluate_candidates, task="ir")

    audit = subparsers.add_parser(
        "audit",
        help="(IR) Audit misses trên dev: phân loại nguyên nhân + xuất samples đọc tay",
    )
    _add_common_args(audit)
    audit.add_argument("--questions", help="(IR) File câu hỏi dev (vd data/legalir/dev_500.json)")
    audit.add_argument("--output", default="artifacts/audit", help="Thư mục chứa report + samples")
    audit.add_argument("--top-k", type=int, choices=(3, 4, 5), help="(IR) Số answer mỗi câu")
    audit.add_argument(
        "--sample-non-gold",
        type=int,
        default=30,
        help="Số mẫu doc chiếm chỗ top-5 (non-gold) để review tay",
    )
    audit.add_argument(
        "--sample-gold-chunks",
        type=int,
        default=50,
        help="Số mẫu passage đại diện của gold bị miss để đo label noise",
    )
    audit.set_defaults(func=command_ir_audit, task="ir")

    bench_dense = subparsers.add_parser(
        "bench-dense-pool",
        help="(IR) Phép thử dense trong pool top-K chunks sparse — quyết định hướng dense ~40 phút",
    )
    _add_common_args(bench_dense)
    bench_dense.add_argument("--questions", help="(IR) File câu hỏi dev (vd data/legalir/dev_500.json)")
    bench_dense.add_argument("--output", default="artifacts/bench_dense.json")
    bench_dense.add_argument(
        "--model",
        default="AITeamVN/Vietnamese_Embedding_v2",
        help="Embedding model dùng cho pool (SentenceTransformer-compatible)",
    )
    bench_dense.add_argument(
        "--top-chunks",
        type=int,
        default=200,
        help="Pool = union top-K chunk theo sparse của từng câu (200 ≈ Recall@200 0.98)",
    )
    bench_dense.add_argument("--batch-size", type=int, default=64)
    bench_dense.add_argument("--max-seq", type=int, default=512)
    bench_dense.add_argument(
        "--hybrid-weights",
        default="0.7,0.5,0.3",
        help="Trọng số sparse cho các biến thể hybrid, cách nhau bởi dấu phẩy",
    )
    bench_dense.set_defaults(func=command_ir_bench_dense, task="ir")

    debug_fusion = subparsers.add_parser(
        "debug-dense-fusion",
        help="(IR) So candidates hybrid vs sparse per-question — phân biệt bug dense vs trùng matches",
    )
    _add_common_args(debug_fusion)
    debug_fusion.add_argument("--questions", help="(IR) File câu hỏi dev")
    debug_fusion.add_argument(
        "--num-questions", type=int, default=5, help="Số câu đầu để so sánh"
    )
    debug_fusion.add_argument(
        "--output", default="artifacts/debug_dense_fusion.txt", help="File report chi tiết"
    )
    debug_fusion.set_defaults(func=command_ir_debug_dense_fusion, task="ir")

    predict = subparsers.add_parser("predict", help="Tạo submission.json và submission.zip")
    _add_common_args(predict)
    predict.add_argument("--json-output")
    predict.add_argument("--zip-output")
    predict.add_argument("--max-questions", type=int, help="(IR) Debug: chỉ predict N câu hỏi đầu")
    predict.add_argument("--parallel", type=int, default=1, help="(IR) Số GPU — >1 thì spawn shard, mỗi GPU một nửa câu")
    predict.add_argument("--shard-index", type=int, default=0, help="(Nội bộ) Chỉ số shard hiện tại")
    predict.add_argument("--shard-count", type=int, default=1, help="(Nội bộ) Tổng số shard")
    predict.add_argument("--rankings-out", help="(Nội bộ) Ghi submission part JSON ra file")
    predict.set_defaults(func=None)
    validate = subparsers.add_parser("validate", help="Kiểm tra bài nộp")
    validate.add_argument("--config", required=True)
    validate.add_argument("--submission")
    _add_override_argument(validate)
    validate.set_defaults(func=None)

    # IR-only commands.
    train_feature = subparsers.add_parser("train-feature", help="(IR) Train reranker nhẹ")
    _add_common_args(train_feature)
    train_feature.add_argument("--output")
    train_feature.add_argument("--negatives", type=int, default=12)
    train_feature.set_defaults(func=command_ir_train_feature, task="ir")

    mine = subparsers.add_parser("mine-negatives", help="(IR) Tạo positive/hard-negative pairs")
    _add_common_args(mine)
    mine.add_argument("--output")
    mine.add_argument("--negatives", type=int, default=12)
    mine.add_argument("--random", type=int, default=2)
    mine.add_argument(
        "--cap-pos",
        type=int,
        help="Giữ tối đa N positive/câu theo thứ tự sample (mặc định training.cap_pos)",
    )
    mine.add_argument(
        "--cap-hard",
        type=int,
        help="Giữ tối đa N hard negative/câu theo thứ tự sample (mặc định training.cap_hard)",
    )
    mine.add_argument(
        "--exclude-dev",
        action="store_true",
        help="Loại câu dev (data.dev_questions) khỏi pairs — mine đủ để giữ rng stream (mặc định training.exclude_dev)",
    )
    mine.add_argument(
        "--chunk-n",
        type=int,
        help="Số chunk candidate/query (mặc định reranker.chunk_n=100)",
    )
    mine.add_argument(
        "--dedup",
        type=int,
        help="Số chunk tối đa/doc cho negative (mặc định reranker.chunk_neg_dedup=2)",
    )
    mine.add_argument(
        "--neg-min-rank",
        type=int,
        help="Bỏ qua K chunk hạng đầu khi lấy negative (mặc định reranker.chunk_neg_min_rank=5)",
    )
    mine.add_argument(
        "--sweep",
        action="store_true",
        help="Khảo sát N chunk candidate cho chunk-level mining (không ghi pairs)",
    )
    mine.add_argument("--sweep-ns", default="20,40,60,100,200,400,1000")
    mine.add_argument("--sweep-output", default="artifacts/sweep_chunk_n.json")
    mine.add_argument("--sweep-dedup", type=int, default=2)
    mine.add_argument("--max-questions", type=int, default=0, help="Giới hạn số câu khảo sát (0 = hết)")
    mine.add_argument(
        "--use-hybrid-candidates",
        action="store_true",
        help="Stage-aware mining: cửa sổ candidate = chunks trong top-K docs RRF hybrid (đúng phân phối inference), thay vì top-N chunks sparse toàn corpus",
    )
    mine.add_argument(
        "--hybrid-candidate-k",
        type=int,
        default=None,
        help="Số docs RRF top-K cho stage-aware mining (mặc định reranker.candidate_k=40)",
    )
    mine.add_argument(
        "--mine-score-source",
        choices=("sparse", "reranker"),
        default="sparse",
        help="Nguồn điểm cho positive selection + negative filtering (mặc định sparse)",
    )
    mine.add_argument(
        "--perc-pos",
        type=float,
        default=0.95,
        help="PercPos threshold: bỏ negatives có reranker_score > perc_pos × max_gold (mặc định 0.95)",
    )
    mine.set_defaults(func=command_ir_mine, task="ir")

    transformer = subparsers.add_parser("train-transformer", help="(IR) Fine-tune LoRA reranker")
    # --config optional: chain production truyền (params trong ir_train.yaml);
    # benchmark steps không truyền (flags trực tiếp) vẫn chạy như cũ.
    # seed KHÔNG default câm (fix 14/09): flag > config seed (bắt buộc) > lỗi.
    _add_common_args(transformer, required_config=False)
    transformer.add_argument("--seed", type=int, default=None)
    transformer.add_argument("--pairs")
    transformer.add_argument("--output")
    transformer.add_argument("--base-model")
    transformer.add_argument("--epochs", type=float)
    transformer.add_argument("--max-length", type=int)
    transformer.add_argument("--batch-size", type=int)
    transformer.add_argument("--gradient-accumulation", type=int)
    transformer.add_argument(
        "--max-steps",
        type=int,
        help="Giới hạn số optimizer steps (dùng để benchmark); không truyền = toàn bộ epoch",
    )
    transformer.add_argument(
        "--max-train-samples",
        type=int,
        help="Chỉ lấy N pairs đầu để microbenchmark; mặc định dùng toàn bộ",
    )
    transformer.add_argument("--resume", action="store_true", default=None)
    transformer.add_argument("--save-steps", type=int)
    transformer.add_argument("--save-total-limit", type=int)
    transformer.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        default=None,
        help="Bật gradient checkpointing (tốn ~20-35%% throughput; chỉ cần khi memory-bound)",
    )
    transformer.add_argument(
        "--group-by-length",
        action="store_true",
        default=None,
        help="Ghép batch theo độ dài token hóa (LengthGroupedSampler) — cắt waste của dynamic padding; samples/epoch không đổi",
    )
    transformer.add_argument(
        "--pos-per-question",
        type=int,
        help="Giữ tối đa N positive đầu tiên mỗi câu (coverage 100%% thay vì cắt ngang file)",
    )
    transformer.add_argument(
        "--neg-hard-per-question",
        type=int,
        help="Giữ tối đa N hard negative đầu tiên mỗi câu (retrieval_score > 0; coverage 100%%)",
    )
    transformer.add_argument(
        "--neg-random-per-question",
        type=int,
        help="Giữ tối đa N random negative đầu tiên mỗi câu (retrieval_score == 0; coverage 100%%)",
    )
    transformer.set_defaults(func=command_ir_train_transformer, task="ir")

    index_dense = subparsers.add_parser(
        "index-dense", help="(IR) Encode dense embedding cho toàn bộ chunks"
    )
    _add_common_args(index_dense)
    index_dense.add_argument(
        "--limit",
        type=int,
        help="(Smoke) Chỉ encode N chunks đầu — bỏ qua cache write + faiss",
    )
    index_dense.add_argument(
        "--skip-store",
        action="store_true",
        help="(Smoke) Bỏ qua build ChunkStore DuckDB (không phục vụ đường dense)",
    )
    index_dense.set_defaults(func=command_ir_index_dense, task="ir")

    index_lexical = subparsers.add_parser(
        "index-lexical", help="(IR) Fit TF-IDF lexical index cho corpus"
    )
    _add_common_args(index_lexical)
    index_lexical.set_defaults(func=command_ir_index_lexical, task="ir")

    # QA-only commands.
    prepare_sft = subparsers.add_parser("prepare-sft", help="(QA) Xuất JSONL huấn luyện generator")
    _add_common_args(prepare_sft)
    prepare_sft.add_argument("--input")
    prepare_sft.add_argument("--output", default="artifacts/task2/sft.jsonl")
    prepare_sft.set_defaults(func=command_qa_prepare_sft, task="qa")

    train_generator_parser = subparsers.add_parser("train-generator", help="(QA) Fine-tune LoRA generator")
    _add_common_args(train_generator_parser)
    train_generator_parser.add_argument("--input")
    # Output khớp generation.model_path của qa_competitive.yaml — hết drift
    train_generator_parser.add_argument("--output", default="artifacts/models/qa-lora")
    train_generator_parser.add_argument("--base-model", default="Qwen/Qwen3-1.7B")
    train_generator_parser.add_argument("--epochs", type=float, default=2.0)
    train_generator_parser.add_argument("--max-length", type=int, default=2048)
    train_generator_parser.add_argument("--batch-size", type=int, default=1)
    train_generator_parser.add_argument("--gradient-accumulation", type=int, default=16)
    train_generator_parser.add_argument("--resume", action="store_true")
    train_generator_parser.add_argument("--save-steps", type=int)
    train_generator_parser.add_argument("--save-total-limit", type=int, default=2)
    train_generator_parser.set_defaults(func=command_qa_train_generator, task="qa")
    return parser


def _resolve_handler(args) -> tuple[Any, str]:
    """Chọn handler theo task khi lệnh dùng chung (inspect/evaluate/predict/validate)."""
    command = args.command
    if command == "inspect":
        return (command_ir_inspect if args.task == "ir" else command_qa_inspect), args.task
    if command == "evaluate":
        return (command_ir_evaluate if args.task == "ir" else command_qa_evaluate), args.task
    if command == "predict":
        return (command_ir_predict if args.task == "ir" else command_qa_predict), args.task
    if command == "validate":
        return (command_ir_validate if args.task == "ir" else command_qa_validate), args.task
    return args.func, args.task


def main() -> None:
    force_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args()
    handler, _ = _resolve_handler(args)
    run_cli(handler, args)


if __name__ == "__main__":
    main()

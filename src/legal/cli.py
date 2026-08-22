from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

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
    cross_validate_feature_reranker,
    mine_training_pairs,
    prepare_sft_records,
    save_training_pairs,
    sweep_chunk_n,
    train_feature_reranker,
    train_generator,
    train_transformer_reranker,
)
from legal.utils.config import load_config, project_path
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
        records = mine_training_pairs(
            config,
            documents,
            questions,
            negatives_per_query=args.negatives,
            random_negatives=args.random,
            chunk_n=args.chunk_n,
            dedup_per_doc=args.dedup,
            neg_min_rank=args.neg_min_rank,
        )
    output = project_path(config, args.output)
    save_training_pairs(output, records)
    logger.info("Đã ghi %d pairs vào %s", len(records), output)
    _print({"saved_to": str(output), "pairs": len(records)})


def command_ir_train_transformer(args) -> None:
    logger = _setup_logging({})
    with stage(logger, "train transformer reranker"):
        train_transformer_reranker(
            args.pairs,
            args.output,
            base_model=args.base_model,
            epochs=args.epochs,
            max_length=args.max_length,
            batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation,
            max_steps=args.max_steps,
            max_train_samples=args.max_train_samples,
            resume=args.resume,
            save_steps=args.save_steps,
            save_total_limit=args.save_total_limit,
            gradient_checkpointing=args.gradient_checkpointing,
            pos_per_question=args.pos_per_question,
            neg_hard_per_question=args.neg_hard_per_question,
            neg_random_per_question=args.neg_random_per_question,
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
    documents = _load_documents(config)
    cache_dir = project_path(config, "artifacts/dense_cache")
    with stage(logger, "build chunk store (DuckDB)"):
        chunks, fingerprint = load_chunks(
            documents, config.get("chunking") or config["retrieval"].get("chunking"), cache_dir
        )
        store = ChunkStore(project_path(config, config.get("indexing", {}).get("db_path", "artifacts/index/legal.duckdb")))
        store.build(documents, chunks, fingerprint)
    with stage(logger, f"fit dense retriever ({dense_config.get('model')})"):
        retriever = DenseRetriever(dense_config, cache_dir=cache_dir).fit(documents)
    embeddings = retriever.embeddings
    _print(
        {
            "model": dense_config.get("model"),
            "embeddings": int(embeddings.shape[0]) if embeddings is not None else 0,
            "dim": int(embeddings.shape[1]) if embeddings is not None else 0,
            "cache": str(retriever.cache_path) if retriever.cache_path else None,
            "documents": len(documents),
            "chunk_store": str(store.db_path),
        }
    )


def command_ir_evaluate(args) -> None:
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
    top_k = args.top_k or int(config["output"].get("top_k", 5))
    with stage(logger, "fit retrieval pipeline"):
        pipeline = RetrievalPipeline(config, documents)
    with stage(logger, f"predict + evaluate top_k={top_k}"):
        metrics = evaluate_rankings(questions, pipeline.predict(questions), top_k=top_k)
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


def command_ir_cross_validate(args) -> None:
    config = load_config(args.config, args.override)
    logger = _setup_logging(config)
    documents = _load_documents(config)
    questions = _load_ir_questions(config, "train_questions", True)
    with stage(logger, f"cross-validate {args.folds} folds"):
        result = cross_validate_feature_reranker(
            config,
            documents,
            questions,
            project_path(config, args.output_dir),
            folds=args.folds,
            negatives_per_query=args.negatives,
        )
    _print(result)


def command_ir_predict(args) -> None:
    config = load_config(args.config, args.override)
    logger = _setup_logging(config)
    documents = _load_documents(config)
    questions = _load_ir_questions(config, "test_questions", False)
    if args.max_questions:
        questions = questions[: args.max_questions]
        logger.info("Debug: chỉ predict %d câu hỏi đầu", len(questions))
    with stage(logger, "fit retrieval pipeline"):
        pipeline = RetrievalPipeline(config, documents)
    with stage(logger, "predict test set"):
        rankings = pipeline.predict(questions)
    if args.max_questions:
        logger.info("Debug mode — bỏ qua ghi/nộp submission")
        return
    top_k = int(config["output"].get("top_k", 5))
    payload = rankings_to_submission(questions, rankings, top_k=top_k)
    json_path = project_path(config, args.json_output or "submissions/ir/submission.json")
    zip_path = project_path(config, args.zip_output or "submissions/ir/submission.zip")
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


def command_ir_validate(args) -> None:
    config = load_config(args.config, args.override)
    logger = _setup_logging(config)
    documents = _load_documents(config)
    questions = _load_ir_questions(config, "test_questions", False)
    with stage(logger, "validate submission"):
        result = ir_validate_submission(
            args.submission,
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
    json_path = project_path(config, args.json_output or "submissions/qa/submission.json")
    zip_path = project_path(config, args.zip_output or "submissions/qa/submission.zip")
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
    with stage(logger, "validate submission"):
        result = qa_validate_submission(
            args.submission,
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


def _add_common_args(parser: argparse.ArgumentParser, *, with_override: bool = True) -> None:
    parser.add_argument("--config", required=True)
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

    predict = subparsers.add_parser("predict", help="Tạo submission.json và submission.zip")
    _add_common_args(predict)
    predict.add_argument("--json-output")
    predict.add_argument("--zip-output")
    predict.add_argument("--max-questions", type=int, help="(IR) Debug: chỉ predict N câu hỏi đầu")
    predict.set_defaults(func=None)
    validate = subparsers.add_parser("validate", help="Kiểm tra bài nộp")
    validate.add_argument("--config", required=True)
    validate.add_argument("--submission", required=True)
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
    mine.add_argument("--output", default="artifacts/training_pairs.jsonl")
    mine.add_argument("--negatives", type=int, default=12)
    mine.add_argument("--random", type=int, default=2)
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
    mine.set_defaults(func=command_ir_mine, task="ir")

    transformer = subparsers.add_parser("train-transformer", help="(IR) Fine-tune LoRA reranker")
    transformer.add_argument("--pairs", required=True)
    transformer.add_argument("--output", required=True)
    transformer.add_argument("--base-model", default="BAAI/bge-reranker-v2-m3")
    transformer.add_argument("--epochs", type=float, default=2.0)
    transformer.add_argument("--max-length", type=int, default=768)
    transformer.add_argument("--batch-size", type=int, default=1)
    transformer.add_argument("--gradient-accumulation", type=int, default=16)
    transformer.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="Giới hạn số optimizer steps (dùng để benchmark); -1 = toàn bộ epoch",
    )
    transformer.add_argument(
        "--max-train-samples",
        type=int,
        help="Chỉ lấy N pairs đầu để microbenchmark; mặc định dùng toàn bộ",
    )
    transformer.add_argument("--resume", action="store_true")
    transformer.add_argument("--save-steps", type=int)
    transformer.add_argument("--save-total-limit", type=int, default=2)
    transformer.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Bật gradient checkpointing (tốn ~20-35%% throughput; chỉ cần khi memory-bound)",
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
    index_dense.set_defaults(func=command_ir_index_dense, task="ir")

    cross_validate = subparsers.add_parser(
        "cross-validate", help="(IR) GroupKFold theo document_id để ước lượng tổng quát hóa"
    )
    _add_common_args(cross_validate)
    cross_validate.add_argument("--output-dir", default="artifacts/cv")
    cross_validate.add_argument("--folds", type=int, default=5)
    cross_validate.add_argument("--negatives", type=int, default=12)
    cross_validate.set_defaults(func=command_ir_cross_validate, task="ir")

    # QA-only commands.
    prepare_sft = subparsers.add_parser("prepare-sft", help="(QA) Xuất JSONL huấn luyện generator")
    _add_common_args(prepare_sft)
    prepare_sft.add_argument("--input")
    prepare_sft.add_argument("--output", default="artifacts/task2/sft.jsonl")
    prepare_sft.set_defaults(func=command_qa_prepare_sft, task="qa")

    train_generator_parser = subparsers.add_parser("train-generator", help="(QA) Fine-tune LoRA generator")
    _add_common_args(train_generator_parser)
    train_generator_parser.add_argument("--input")
    train_generator_parser.add_argument("--output", default="artifacts/task2/legalqa-lora")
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

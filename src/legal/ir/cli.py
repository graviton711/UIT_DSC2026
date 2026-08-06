from __future__ import annotations

import argparse
import json
import sys

from legal.core import load_config, load_documents, load_questions, project_path

from .pipeline import (
    LegalIRPipeline,
    create_submission_files,
    evaluate_rankings,
    rankings_to_submission,
    validate_submission,
)
from .training import (
    cross_validate_feature_reranker,
    mine_training_pairs,
    save_training_pairs,
    train_feature_reranker,
    train_transformer_reranker,
)


def _add_override_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Ghi đè config, key lồng nhau cách bởi dấu chấm (ví dụ reranker.model_path=artifacts/x)",
    )


def _load_from_config(config, question_key: str, require_labels: bool):
    documents = load_documents(project_path(config, config["data"]["documents"]))
    questions = load_questions(
        project_path(config, config["data"][question_key]), require_labels=require_labels
    )
    return documents, questions


def command_inspect(args) -> None:
    config = load_config(args.config, args.override)
    documents, train_questions = _load_from_config(config, "train_questions", True)
    _, test_questions = _load_from_config(config, "test_questions", False)
    valid_ids = {document.document_id for document in documents}
    invalid_labels = sorted(
        {
            document_id
            for question in train_questions
            for document_id in question.positive_document_ids
            if document_id not in valid_ids
        }
    )
    result = {
        "documents": len(documents),
        "train_questions": len(train_questions),
        "test_questions": len(test_questions),
        "invalid_labels": invalid_labels,
        "sample_document_id": documents[0].document_id,
        "sample_question_id": train_questions[0].question_id,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if invalid_labels:
        raise SystemExit(2)


def command_train_feature(args) -> None:
    config = load_config(args.config, args.override)
    documents, questions = _load_from_config(config, "train_questions", True)
    output = project_path(config, args.output or config["reranker"]["model_path"])
    result = train_feature_reranker(
        config, documents, questions, output, negatives_per_query=args.negatives
    )
    print(json.dumps({"saved_to": str(output), **result}, ensure_ascii=False, indent=2))


def command_mine(args) -> None:
    config = load_config(args.config, args.override)
    documents, questions = _load_from_config(config, "train_questions", True)
    records = mine_training_pairs(
        config, documents, questions, negatives_per_query=args.negatives, random_negatives=args.random
    )
    output = project_path(config, args.output)
    save_training_pairs(output, records)
    print(json.dumps({"saved_to": str(output), "pairs": len(records)}, ensure_ascii=False, indent=2))


def command_train_transformer(args) -> None:
    train_transformer_reranker(
        args.pairs,
        args.output,
        base_model=args.base_model,
        epochs=args.epochs,
        max_length=args.max_length,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
    )


def command_evaluate(args) -> None:
    config = load_config(args.config, args.override)
    documents, questions = _load_from_config(config, "train_questions", True)
    pipeline = LegalIRPipeline(config, documents)
    metrics = evaluate_rankings(
        questions,
        pipeline.predict(questions),
        top_k=args.top_k or int(config["output"].get("top_k", 5)),
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


def command_cross_validate(args) -> None:
    config = load_config(args.config, args.override)
    documents, questions = _load_from_config(config, "train_questions", True)
    result = cross_validate_feature_reranker(
        config,
        documents,
        questions,
        project_path(config, args.output_dir),
        folds=args.folds,
        negatives_per_query=args.negatives,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def command_predict(args) -> None:
    config = load_config(args.config, args.override)
    documents, questions = _load_from_config(config, "test_questions", False)
    pipeline = LegalIRPipeline(config, documents)
    rankings = pipeline.predict(questions)
    top_k = int(config["output"].get("top_k", 5))
    payload = rankings_to_submission(questions, rankings, top_k=top_k)
    json_path = project_path(config, args.json_output)
    zip_path = project_path(config, args.zip_output)
    create_submission_files(payload, json_path, zip_path)
    result = validate_submission(
        zip_path,
        expected_question_ids={question.question_id for question in questions},
        valid_document_ids={document.document_id for document in documents},
        minimum_documents=int(config["output"].get("minimum_documents", 3)),
        maximum_documents=int(config["output"].get("maximum_documents", 5)),
    )
    print(json.dumps({"json": str(json_path), "zip": str(zip_path), **result}, ensure_ascii=False, indent=2))


def command_validate(args) -> None:
    config = load_config(args.config, args.override)
    documents, questions = _load_from_config(config, "test_questions", False)
    result = validate_submission(
        args.submission,
        expected_question_ids={question.question_id for question in questions},
        valid_document_ids={document.document_id for document in documents},
        minimum_documents=int(config["output"].get("minimum_documents", 3)),
        maximum_documents=int(config["output"].get("maximum_documents", 5)),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="legalir", description="UIT DSC 2026 LegalIR pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect", help="Kiểm tra schema và liên kết nhãn")
    inspect_parser.add_argument("--config", required=True)
    _add_override_argument(inspect_parser)
    inspect_parser.set_defaults(func=command_inspect)

    feature_parser = subparsers.add_parser("train-feature", help="Train reranker nhẹ")
    feature_parser.add_argument("--config", required=True)
    feature_parser.add_argument("--output")
    feature_parser.add_argument("--negatives", type=int, default=12)
    _add_override_argument(feature_parser)
    feature_parser.set_defaults(func=command_train_feature)

    mine_parser = subparsers.add_parser("mine-negatives", help="Tạo positive/hard-negative pairs")
    mine_parser.add_argument("--config", required=True)
    mine_parser.add_argument("--output", default="artifacts/training_pairs.jsonl")
    mine_parser.add_argument("--negatives", type=int, default=12)
    mine_parser.add_argument("--random", type=int, default=2)
    _add_override_argument(mine_parser)
    mine_parser.set_defaults(func=command_mine)

    transformer_parser = subparsers.add_parser("train-transformer", help="Fine-tune LoRA reranker")
    transformer_parser.add_argument("--pairs", required=True)
    transformer_parser.add_argument("--output", required=True)
    transformer_parser.add_argument("--base-model", default="BAAI/bge-reranker-v2-m3")
    transformer_parser.add_argument("--epochs", type=float, default=2.0)
    transformer_parser.add_argument("--max-length", type=int, default=768)
    transformer_parser.add_argument("--batch-size", type=int, default=1)
    transformer_parser.add_argument("--gradient-accumulation", type=int, default=16)
    transformer_parser.set_defaults(func=command_train_transformer)

    evaluate_parser = subparsers.add_parser(
        "evaluate", help="Tính Recall (chính) và Precision (phụ) với 3-5 answer"
    )
    evaluate_parser.add_argument("--config", required=True)
    evaluate_parser.add_argument(
        "--top-k",
        type=int,
        choices=(3, 4, 5),
        help="Thử số answer mỗi câu; mặc định lấy output.top_k trong YAML",
    )
    _add_override_argument(evaluate_parser)
    evaluate_parser.set_defaults(func=command_evaluate)

    cv_parser = subparsers.add_parser(
        "cross-validate", help="GroupKFold theo document_id để ước lượng tổng quát hóa"
    )
    cv_parser.add_argument("--config", required=True)
    cv_parser.add_argument("--output-dir", default="artifacts/cv")
    cv_parser.add_argument("--folds", type=int, default=5)
    cv_parser.add_argument("--negatives", type=int, default=12)
    _add_override_argument(cv_parser)
    cv_parser.set_defaults(func=command_cross_validate)

    predict_parser = subparsers.add_parser("predict", help="Tạo submission.json và submission.zip")
    predict_parser.add_argument("--config", required=True)
    predict_parser.add_argument("--json-output", default="submissions/ir/submission.json")
    predict_parser.add_argument("--zip-output", default="submissions/ir/submission.zip")
    _add_override_argument(predict_parser)
    predict_parser.set_defaults(func=command_predict)

    validate_parser = subparsers.add_parser("validate", help="Kiểm tra bài nộp")
    validate_parser.add_argument("--config", required=True)
    validate_parser.add_argument("--submission", required=True)
    _add_override_argument(validate_parser)
    validate_parser.set_defaults(func=command_validate)
    return parser


def _force_utf8_stdio() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")


def main() -> None:
    _force_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

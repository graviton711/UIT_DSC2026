from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from legal.core import load_config, load_documents, project_path

from .pipeline import (
    LegalQAPipeline,
    answers_to_submission,
    create_submission_files,
    evaluate_answers,
    load_qa_examples,
    load_submission_answers,
    validate_submission,
)
from .training import prepare_sft_records, train_generator


def _add_override_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Ghi đè config, key lồng nhau cách bởi dấu chấm (ví dụ generation.model_path=artifacts/x)",
    )


def _load_documents(config):
    return load_documents(project_path(config, config["data"]["documents"]))


def _load_examples(config, key: str, require_answers: bool):
    return load_qa_examples(
        project_path(config, config["data"][key]), require_answers=require_answers
    )


def command_inspect(args) -> None:
    config = load_config(args.config, args.override)
    documents = _load_documents(config)
    train_examples = _load_examples(config, "train_questions", True)
    test_examples = _load_examples(config, "test_questions", False)
    result = {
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
    print(json.dumps(result, ensure_ascii=False, indent=2))


def _build_pipeline(config, memory_examples=None):
    return LegalQAPipeline(config, _load_documents(config), memory_examples=memory_examples)


def command_predict(args) -> None:
    config = load_config(args.config, args.override)
    train_path = project_path(config, config["data"]["train_questions"])
    train_examples = (
        load_qa_examples(train_path, require_answers=True) if train_path.exists() else []
    )
    test_examples = _load_examples(config, "test_questions", False)
    pipeline = _build_pipeline(config, memory_examples=train_examples)
    answers = pipeline.predict(test_examples)
    payload = answers_to_submission(test_examples, answers)
    json_path = project_path(config, args.json_output)
    zip_path = project_path(config, args.zip_output)
    create_submission_files(payload, json_path, zip_path)
    result = validate_submission(
        zip_path, expected_question_ids={example.question_id for example in test_examples}
    )
    print(
        json.dumps(
            {"json": str(json_path), "zip": str(zip_path), **result},
            ensure_ascii=False,
            indent=2,
        )
    )


def command_validate(args) -> None:
    config = load_config(args.config, args.override)
    test_examples = _load_examples(config, "test_questions", False)
    result = validate_submission(
        args.submission,
        expected_question_ids={example.question_id for example in test_examples},
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def command_evaluate(args) -> None:
    config = load_config(args.config, args.override)
    configured_path = args.questions or config["data"].get(
        "validation_questions", config["data"]["train_questions"]
    )
    evaluation_path = project_path(config, configured_path)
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
        answers = _build_pipeline(config, memory_examples=memory_examples).predict(examples)
    print(json.dumps(evaluate_answers(examples, answers), ensure_ascii=False, indent=2))


def command_prepare_sft(args) -> None:
    config = load_config(args.config, args.override)
    input_path = project_path(config, args.input or config["data"]["train_questions"])
    output_path = project_path(config, args.output)
    rows = prepare_sft_records(input_path, output_path)
    print(json.dumps({"saved_to": str(output_path), "examples": rows}, ensure_ascii=False, indent=2))


def command_train_generator(args) -> None:
    config = load_config(args.config, args.override)
    input_path = project_path(config, args.input or config["data"]["train_questions"])
    output_path = project_path(config, args.output)
    train_generator(
        input_path,
        output_path,
        base_model=args.base_model,
        epochs=args.epochs,
        max_length=args.max_length,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="legalqa", description="UIT DSC 2026 LegalQA pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect", help="Kiểm tra schema dữ liệu Task 2")
    inspect_parser.add_argument("--config", required=True)
    _add_override_argument(inspect_parser)
    inspect_parser.set_defaults(func=command_inspect)

    predict_parser = subparsers.add_parser("predict", help="Sinh answer và tạo submission.zip")
    predict_parser.add_argument("--config", required=True)
    predict_parser.add_argument(
        "--json-output", default="submissions/qa/submission.json"
    )
    predict_parser.add_argument(
        "--zip-output", default="submissions/qa/submission.zip"
    )
    _add_override_argument(predict_parser)
    predict_parser.set_defaults(func=command_predict)

    validate_parser = subparsers.add_parser("validate", help="Kiểm tra submission Task 2")
    validate_parser.add_argument("--config", required=True)
    validate_parser.add_argument("--submission", required=True)
    _add_override_argument(validate_parser)
    validate_parser.set_defaults(func=command_validate)

    evaluate_parser = subparsers.add_parser("evaluate", help="Tính METEOR và ROUGE-L local")
    evaluate_parser.add_argument("--config", required=True)
    evaluate_parser.add_argument("--questions")
    evaluate_parser.add_argument("--submission")
    _add_override_argument(evaluate_parser)
    evaluate_parser.set_defaults(func=command_evaluate)

    prepare_parser = subparsers.add_parser("prepare-sft", help="Xuất JSONL huấn luyện generator")
    prepare_parser.add_argument("--config", required=True)
    prepare_parser.add_argument("--input")
    prepare_parser.add_argument("--output", default="artifacts/task2/sft.jsonl")
    _add_override_argument(prepare_parser)
    prepare_parser.set_defaults(func=command_prepare_sft)

    train_parser = subparsers.add_parser("train-generator", help="Fine-tune LoRA generator")
    train_parser.add_argument("--config", required=True)
    train_parser.add_argument("--input")
    train_parser.add_argument("--output", default="artifacts/task2/legalqa-lora")
    train_parser.add_argument("--base-model", default="Qwen/Qwen3-1.7B")
    train_parser.add_argument("--epochs", type=float, default=2.0)
    train_parser.add_argument("--max-length", type=int, default=2048)
    train_parser.add_argument("--batch-size", type=int, default=1)
    train_parser.add_argument("--gradient-accumulation", type=int, default=16)
    _add_override_argument(train_parser)
    train_parser.set_defaults(func=command_train_generator)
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

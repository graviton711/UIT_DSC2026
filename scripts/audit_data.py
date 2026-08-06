from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from legal.core import load_documents, load_questions
from legal.ir import validate_submission as validate_ir_submission
from legal.qa import (
    load_qa_examples,
)
from legal.qa import (
    validate_submission as validate_qa_submission,
)

OFFICIAL_PATHS = [
    "data/legalir/train.json",
    "data/legalir/public_test/public-official.json",
    "data/legalir/selected_contexts",
    "data/legalqa/train.json",
    "data/legalqa/public_test/public-official.json",
    "data/legalqa/selected_contexts",
]


def _official_files() -> dict[str, bool]:
    return {path: (PROJECT_ROOT / path).exists() for path in OFFICIAL_PATHS}


def _corpus_summary(path: Path) -> dict | None:
    if not path.exists():
        return None
    json_files = [
        item for item in path.rglob("*") if item.suffix.lower() in {".json", ".jsonl", ".ndjson"}
    ]
    return {
        "files": len(json_files),
        "total_bytes": sum(item.stat().st_size for item in json_files),
        "sample_file": json_files[0].name if json_files else None,
    }


def build_report() -> dict:
    report: dict = {"official_files": _official_files(), "sample": {}}

    for task in ("legalir", "legalqa"):
        corpus = PROJECT_ROOT / f"data/{task}/selected_contexts"
        report[f"{task}_corpus"] = _corpus_summary(corpus)

    sample_documents = load_documents(PROJECT_ROOT / "data/sample/documents.json")
    sample_ir_questions = load_questions(PROJECT_ROOT / "data/sample/task1_test.json")
    sample_qa_questions = load_qa_examples(PROJECT_ROOT / "data/sample/task2_test.json")
    ir_submission = PROJECT_ROOT / "submissions/ir/submission.zip"
    qa_submission = PROJECT_ROOT / "submissions/qa/submission.zip"
    report["sample"] = {
        "documents": len(sample_documents),
        "task1_test_questions": len(sample_ir_questions),
        "task2_test_questions": len(sample_qa_questions),
        "task1_submission": (
            validate_ir_submission(
                ir_submission,
                {question.question_id for question in sample_ir_questions},
                {document.document_id for document in sample_documents},
            )
            if ir_submission.exists()
            else "missing"
        ),
        "task2_submission": (
            validate_qa_submission(
                qa_submission, {example.question_id for example in sample_qa_questions}
            )
            if qa_submission.exists()
            else "missing"
        ),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit UIT DSC 2026 data and sample outputs")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Trả exit code 2 nếu thiếu bất kỳ file dữ liệu chính thức nào",
    )
    args = parser.parse_args()
    report = build_report()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.strict and not all(report["official_files"].values()):
        raise SystemExit(2)


if __name__ == "__main__":
    main()

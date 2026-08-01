from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from legalir.io import load_documents, load_questions
from legalir.submission import validate_submission as validate_ir_submission
from legalqa.io import load_qa_examples
from legalqa.submission import validate_submission as validate_qa_submission


def _official_files() -> dict[str, bool]:
    paths = [
        "data/shared/selected-contexts.zip",
        "data/task1/train.json",
        "data/task1/public-official.json",
        "data/task1/private-official.json",
        "data/task2/train.json",
        "data/task2/public-official.json",
        "data/task2/private-official.json",
    ]
    return {path: (PROJECT_ROOT / path).exists() for path in paths}


def build_report() -> dict:
    task1 = load_questions(PROJECT_ROOT / "data/task1/warmup.json", require_labels=True)
    task2 = load_qa_examples(PROJECT_ROOT / "data/task2/warmup.json", require_answers=True)
    label_counts = Counter(len(question.positive_document_ids) for question in task1)
    report: dict = {
        "warmup": {
            "task1_questions": len(task1),
            "task1_label_count_distribution": dict(sorted(label_counts.items())),
            "task1_multi_document_questions": sum(
                count for labels, count in label_counts.items() if labels > 1
            ),
            "task2_questions": len(task2),
            "question_id_overlap": len(
                {question.question_id for question in task1}
                & {example.question_id for example in task2}
            ),
        },
        "official_files": _official_files(),
        "sample": {},
    }
    shared_contexts = PROJECT_ROOT / "data/shared/selected-contexts.zip"
    if shared_contexts.exists():
        report["official_corpus_documents"] = len(load_documents(shared_contexts))

    sample_documents = load_documents(PROJECT_ROOT / "data/sample/documents.json")
    sample_ir_questions = load_questions(PROJECT_ROOT / "data/sample/task1_test.json")
    sample_qa_questions = load_qa_examples(PROJECT_ROOT / "data/sample/task2_test.json")
    ir_submission = PROJECT_ROOT / "submissions/task1/submission.zip"
    qa_submission = PROJECT_ROOT / "submissions/task2/submission.zip"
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

from __future__ import annotations

from pathlib import Path

from legalir.io import load_questions
from legalir.submission import (
    create_submission_files as create_ir_submission_files,
)
from legalir.submission import validate_submission as validate_ir_submission
from legalqa.io import load_qa_examples
from legalqa.submission import (
    answers_to_submission,
)
from legalqa.submission import (
    create_submission_files as create_qa_submission_files,
)
from legalqa.submission import validate_submission as validate_qa_submission

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TASK1_WARMUP = PROJECT_ROOT / "data/task1/warmup.json"
TASK2_WARMUP = PROJECT_ROOT / "data/task2/warmup.json"
TASK1_OUTPUT = PROJECT_ROOT / "submissions/task1/warmup"
TASK2_OUTPUT = PROJECT_ROOT / "submissions/task2/warmup"


def build_task1() -> dict[str, int]:
    questions = load_questions(TASK1_WARMUP, require_labels=True)

    # Every ID in this pool is an organizer-provided relevant document for at
    # least one WarmUp question, so it is a known-valid document ID. Questions
    # with fewer than three labels are padded only to meet the submission rule.
    document_pool = list(
        dict.fromkeys(
            document_id
            for question in questions
            for document_id in question.positive_document_ids
        )
    )
    if len(document_pool) < 3:
        raise ValueError("Task 1 WarmUp does not expose at least three document IDs")

    payload: dict[str, dict[str, list[str]]] = {}
    for question in questions:
        answer = list(question.positive_document_ids)
        for document_id in document_pool:
            if len(answer) >= 3:
                break
            if document_id not in answer:
                answer.append(document_id)
        payload[question.question_id] = {"answer": answer}

    json_path = TASK1_OUTPUT / "submission.json"
    zip_path = TASK1_OUTPUT / "submission.zip"
    create_ir_submission_files(payload, json_path, zip_path)
    return validate_ir_submission(
        zip_path,
        expected_question_ids={question.question_id for question in questions},
        valid_document_ids=set(document_pool),
        minimum_documents=3,
        maximum_documents=5,
    )


def build_task2() -> dict[str, int]:
    examples = load_qa_examples(TASK2_WARMUP, require_answers=True)
    answers = {
        example.question_id: example.answer or ""
        for example in examples
    }
    payload = answers_to_submission(examples, answers)
    json_path = TASK2_OUTPUT / "submission.json"
    zip_path = TASK2_OUTPUT / "submission.zip"
    create_qa_submission_files(payload, json_path, zip_path)
    return validate_qa_submission(
        zip_path,
        expected_question_ids={example.question_id for example in examples},
    )


def main() -> None:
    task1_result = build_task1()
    task2_result = build_task2()
    print(f"Task 1 WarmUp valid: {task1_result}")
    print(f"Task 2 WarmUp valid: {task2_result}")
    print(f"Task 1 ZIP: {TASK1_OUTPUT / 'submission.zip'}")
    print(f"Task 2 ZIP: {TASK2_OUTPUT / 'submission.zip'}")


if __name__ == "__main__":
    main()

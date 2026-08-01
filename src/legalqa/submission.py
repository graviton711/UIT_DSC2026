from __future__ import annotations

import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path

from legalir.io import write_json
from legalir.submission import loads_json_strict

from .models import QAExample


def answers_to_submission(
    examples: Sequence[QAExample], answers: Mapping[str, str]
) -> dict[str, dict[str, str]]:
    return {
        example.question_id: {"answer": answers[example.question_id]}
        for example in examples
    }


def create_submission_files(
    payload: Mapping[str, dict[str, str]], json_path: str | Path, zip_path: str | Path
) -> None:
    json_path = Path(json_path)
    zip_path = Path(zip_path)
    write_json(json_path, payload)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(json_path, arcname="submission.json")


def load_submission_answers(submission_path: str | Path) -> dict[str, str]:
    path = Path(submission_path)
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path, "r") as archive:
            members = archive.namelist()
            if members != ["submission.json"]:
                raise ValueError(
                    f"ZIP phải chứa duy nhất submission.json ở thư mục gốc; hiện có {members}"
                )
            payload = loads_json_strict(
                archive.read("submission.json").decode("utf-8-sig")
            )
    else:
        with path.open("r", encoding="utf-8-sig") as handle:
            payload = loads_json_strict(handle.read())
    if not isinstance(payload, dict):
        raise TypeError("submission.json phải là một JSON Object")
    answers: dict[str, str] = {}
    for question_id, row in payload.items():
        if not isinstance(question_id, str) or not question_id:
            raise ValueError("question_id phải là string không rỗng")
        if not isinstance(row, dict) or set(row) != {"answer"}:
            raise ValueError(f"Question {question_id} phải có đúng trường answer")
        answer = row["answer"]
        if not isinstance(answer, str):
            raise TypeError(f"Answer của {question_id} phải là string")
        if not answer.strip():
            raise ValueError(f"Answer của {question_id} không được rỗng")
        answers[question_id] = answer
    return answers


def validate_submission(
    submission_path: str | Path, expected_question_ids: set[str] | None = None
) -> dict[str, int]:
    answers = load_submission_answers(submission_path)
    if expected_question_ids is not None and set(answers) != expected_question_ids:
        missing = expected_question_ids - set(answers)
        extra = set(answers) - expected_question_ids
        raise ValueError(f"Sai tập question_id; thiếu={sorted(missing)}, thừa={sorted(extra)}")
    return {
        "questions": len(answers),
        "minimum_answer_chars": min((len(answer) for answer in answers.values()), default=0),
    }

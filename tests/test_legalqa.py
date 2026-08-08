import json
import zipfile

import pytest

from legal.generation.pipeline import (
    evaluate_answers,
    load_qa_examples,
    meteor_score,
    rouge_l_score,
)
from legal.generation.submission import (
    answers_to_submission,
    create_submission_files,
    validate_submission,
)


def test_task2_metrics_identical_answer():
    answer = "Người lao động có quyền nghỉ hằng năm và hưởng nguyên lương."
    assert meteor_score(answer, answer) > 0.99
    assert rouge_l_score(answer, answer) == 1.0


def test_task2_io_metrics_and_submission(tmp_path):
    question_path = tmp_path / "questions.json"
    question_path.write_text(
        json.dumps(
            {
                "147194": {"question": "Quy định thế nào?", "answer": "Theo Điều 1."},
                "147195": {"question": "Quyền gì?", "answer": "Có quyền yêu cầu."},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    examples = load_qa_examples(question_path, require_answers=True)
    answers = {example.question_id: example.answer for example in examples}
    assert evaluate_answers(examples, answers)["rouge_l"] == 1.0
    payload = answers_to_submission(examples, answers)
    json_path = tmp_path / "submission.json"
    zip_path = tmp_path / "submission.zip"
    create_submission_files(payload, json_path, zip_path)
    assert validate_submission(zip_path, {"147194", "147195"})["questions"] == 2
    with zipfile.ZipFile(zip_path) as archive:
        assert archive.namelist() == ["submission.json"]
        stored = json.loads(archive.read("submission.json").decode("utf-8"))
    assert stored["147194"]["answer"] == "Theo Điều 1."


def test_task2_rejects_non_string_answer(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"q1": {"answer": ["Sai kiểu"]}}), encoding="utf-8")
    with pytest.raises(TypeError, match="string"):
        validate_submission(path)

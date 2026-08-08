import json
import zipfile

import pytest

from legal.retrieval import (
    create_submission_files,
    rankings_to_submission,
    validate_submission,
)
from legal.utils.data import load_documents, load_questions
from legal.utils.models import RankedDocument


def test_load_and_submission(tmp_path):
    document_path = tmp_path / "documents.json"
    question_path = tmp_path / "questions.jsonl"
    document_path.write_text(
        json.dumps(
            [
                {"doc_id": "d1", "title": "A", "articles": [{"content": "Alpha"}]},
                {"doc_id": "d2", "title": "B", "content": "Beta"},
                {"doc_id": "d3", "title": "C", "content": "Gamma"},
            ]
        ),
        encoding="utf-8",
    )
    question_path.write_text(
        json.dumps({"question_id": "q1", "query": "Alpha", "gold_document_id": "d1"}),
        encoding="utf-8",
    )
    load_documents(document_path)
    questions = load_questions(question_path, require_labels=True)
    rankings = {
        "q1": [
            RankedDocument("d1", 1.0),
            RankedDocument("d2", 0.5),
            RankedDocument("d3", 0.1),
        ]
    }
    payload = rankings_to_submission(questions, rankings)
    with pytest.raises(ValueError, match="từ 3 đến tối đa 5"):
        rankings_to_submission(questions, rankings, top_k=6)
    json_path = tmp_path / "submission.json"
    zip_path = tmp_path / "submission.zip"
    create_submission_files(payload, json_path, zip_path)
    assert validate_submission(zip_path, {"q1"}, {"d1", "d2", "d3"})["questions"] == 1
    assert payload == {"q1": {"answer": ["d1", "d2", "d3"]}}
    with zipfile.ZipFile(zip_path) as archive:
        assert archive.namelist() == ["submission.json"]


def test_duplicate_document_rejected(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(
        json.dumps({"q1": {"answer": ["d1", "d1", "d2"]}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="trùng"):
        validate_submission(path)


def test_duplicate_question_key_rejected(tmp_path):
    path = tmp_path / "duplicate-key.json"
    path.write_text(
        '{"q1":{"answer":["d1","d2","d3"]},'
        '"q1":{"answer":["d1","d2","d3"]}}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Trùng khóa JSON"):
        validate_submission(path)


def test_more_than_five_documents_rejected(tmp_path):
    path = tmp_path / "too-many.json"
    path.write_text(
        json.dumps({"q1": {"answer": [f"d{index}" for index in range(6)]}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="vượt giới hạn tối đa 5"):
        validate_submission(path)


def test_load_documents_zip_and_questions_mapping(tmp_path):
    context_zip = tmp_path / "selected-contexts.zip"
    with zipfile.ZipFile(context_zip, "w") as archive:
        for index in range(1, 4):
            archive.writestr(
                f"contexts/context_{index}.json",
                json.dumps(
                    {
                        "id": index,
                        "name": f"Văn bản {index}",
                        "passage": f"Điều {index}. Nội dung {index}",
                    },
                    ensure_ascii=False,
                ).encode("utf-8"),
            )
    documents = load_documents(context_zip)
    assert [document.document_id for document in documents] == ["1", "2", "3"]
    assert documents[0].content == "Điều 1. Nội dung 1"

    questions_path = tmp_path / "questions.json"
    questions_path.write_text(
        json.dumps(
            {"q1": {"question": "Nội dung nào?", "answer": ["1", "2"]}},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    questions = load_questions(questions_path, require_labels=True)
    assert questions[0].positive_document_ids == ("1", "2")

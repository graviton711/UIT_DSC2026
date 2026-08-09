from legal.chunking.chunking import split_legal_text
from legal.chunking.passage import best_passage
from legal.utils.models import Document
from legal.utils.text import extract_references, reference_match_score


def test_legal_references():
    refs = extract_references("Khoản 2 Điều 5 Nghị định 12/2024/NĐ-CP")
    assert "12/2024/NĐ-CP" in refs["numbers"]
    assert refs["articles"] == {"5"}
    assert refs["clauses"] == {"2"}
    assert reference_match_score(
        "Điều 5 Nghị định 12/2024/NĐ-CP", "Nghị định 12/2024/NĐ-CP. Điều 5. Nội dung"
    ) == 1.0


def test_passage_selection():
    document = Document(
        "d",
        "Luật thử nghiệm",
        "Điều 1. Nội dung khác.\nĐiều 9. Điều kiện hưởng lương hưu của người lao động.",
    )
    passages = split_legal_text(document.content)
    assert len(passages) == 2
    assert "lương hưu" in best_passage("Điều kiện hưởng lương hưu", document)


def test_passage_max_content_chars_caps_huge_document():
    huge = Document(
        "d",
        "Luật khổng lồ",
        "Điều 1. Nội dung khác.\n" + ("nội dung xa không liên quan.\n" * 500),
    )
    capped = best_passage(
        "Điều kiện hưởng lương hưu", huge, max_chars=500, max_content_chars=200
    )
    assert len(capped) <= 200 + len("Luật khổng lồ") + 1
    uncapped = best_passage("Điều kiện hưởng lương hưu", huge, max_chars=500)
    assert len(uncapped) > len(capped)


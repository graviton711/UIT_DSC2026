import pytest

from legal.retrieval import evaluate_candidate_recall, evaluate_rankings, rankings_top_ids
from legal.utils.models import Question, RankedDocument


def test_official_metrics():
    questions = [Question("q1", "x", "doc_b"), Question("q2", "y", "doc_x")]
    rankings = {
        "q1": [RankedDocument("doc_a", 1), RankedDocument("doc_b", 0.5)],
        "q2": [
            RankedDocument("doc_a", 1),
            RankedDocument("doc_b", 0.9),
            RankedDocument("doc_c", 0.8),
            RankedDocument("doc_x", 0.7),
        ],
    }
    metrics = evaluate_rankings(questions, rankings)
    assert metrics["recall"] == 1.0
    assert metrics["precision"] == 0.375


def test_multiple_warmup_labels_are_supported():
    question = Question("q", "x", positive_document_ids=("doc_b", "doc_c"))
    rankings = {"q": [RankedDocument("doc_a", 1), RankedDocument("doc_c", 0.5)]}
    metrics = evaluate_rankings([question], rankings)
    assert metrics["recall"] == 0.5
    assert metrics["precision"] == 0.5


def test_metrics_only_consider_top_five():
    question = Question("q", "x", "doc_correct")
    rankings = {
        "q": [
            RankedDocument(f"doc_{index}", 10 - index)
            for index in range(1, 6)
        ]
        + [RankedDocument("doc_correct", 0.1)]
    }
    metrics = evaluate_rankings([question], rankings, top_k=5)
    assert metrics["recall"] == 0.0
    assert metrics["precision"] == 0.0
    with pytest.raises(ValueError, match="1 đến 5"):
        evaluate_rankings([question], rankings, top_k=6)


def test_candidate_recall_supports_cutoffs_above_five():
    question = Question("q", "x", positive_document_ids=("doc_b", "doc_c"))
    rankings = {
        "q": [RankedDocument("doc_a", 1)]
        + [RankedDocument(f"doc_{index}", 0.9 - index / 100) for index in range(2, 81)]
        + [RankedDocument("doc_b", 0.1), RankedDocument("doc_c", 0.05)]
    }
    metrics = evaluate_candidate_recall([question], rankings, cutoffs=(5, 80, 250))
    assert metrics["recall_at_5"] == 0.0
    assert metrics["recall_at_80"] == 0.0
    assert metrics["recall_at_250"] == 1.0


def test_rankings_top_ids_cat_theo_depth():
    rankings = {
        "q1": [RankedDocument("a", 3), RankedDocument("b", 2), RankedDocument("c", 1)],
        "q2": ["x", "y"],
    }
    assert rankings_top_ids(rankings, 2) == {"q1": ["a", "b"], "q2": ["x", "y"]}
    assert rankings_top_ids(rankings, 10) == {
        "q1": ["a", "b", "c"], "q2": ["x", "y"],
    }

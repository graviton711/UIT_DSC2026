from legalir.metrics import evaluate_rankings, reciprocal_rank
from legalir.models import Question, RankedDocument


def test_reciprocal_rank():
    assert reciprocal_rank(["doc_a", "doc_b", "doc_c"], "doc_b") == 0.5
    assert reciprocal_rank(["doc_a"], "doc_x") == 0.0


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
    assert metrics["mrr"] == 0.375
    assert metrics["recall_at_3"] == 0.5


def test_multiple_warmup_labels_are_supported():
    question = Question("q", "x", positive_document_ids=("doc_b", "doc_c"))
    rankings = {"q": [RankedDocument("doc_a", 1), RankedDocument("doc_c", 0.5)]}
    metrics = evaluate_rankings([question], rankings)
    assert metrics["mrr"] == 0.5
    assert metrics["recall_at_3"] == 0.5

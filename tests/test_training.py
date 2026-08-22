from legal.training.reranker import _cap_pairs_per_question


def _row(qid: str, label: int, score: float) -> dict:
    return {"question_id": qid, "label": label, "retrieval_score": score}


ROWS = [
    _row("q1", 0, 0.0),
    _row("q1", 1, 0.5),
    _row("q1", 0, 0.4),
    _row("q1", 0, 0.3),
    _row("q2", 0, 0.0),
    _row("q2", 1, 0.6),
    _row("q2", 0, 0.45),
    _row("q2", 1, 0.55),
]


def test_cap_keeps_hard_and_random_separately():
    kept = _cap_pairs_per_question(ROWS, pos_per_question=1, neg_hard_per_question=1, neg_random_per_question=1)
    labels = [(r["question_id"], r["label"], r["retrieval_score"]) for r in kept]
    assert labels == [
        ("q1", 1, 0.5),
        ("q1", 0, 0.4),
        ("q1", 0, 0.0),
        ("q2", 1, 0.6),
        ("q2", 0, 0.45),
        ("q2", 0, 0.0),
    ]


def test_cap_hard_only_drops_random_negatives():
    kept = _cap_pairs_per_question(ROWS, pos_per_question=1, neg_hard_per_question=1, neg_random_per_question=0)
    labels = [(r["question_id"], r["label"], r["retrieval_score"]) for r in kept]
    assert labels == [
        ("q1", 1, 0.5),
        ("q1", 0, 0.4),
        ("q2", 1, 0.6),
        ("q2", 0, 0.45),
    ]


def test_cap_hard_sorts_by_retrieval_score_desc():
    rows = [
        _row("q3", 1, 0.5),
        _row("q3", 0, 0.1),
        _row("q3", 0, 0.9),
        _row("q3", 0, 0.2),
    ]
    kept = _cap_pairs_per_question(rows, pos_per_question=1, neg_hard_per_question=2, neg_random_per_question=0)
    labels = [(r["question_id"], r["label"], r["retrieval_score"]) for r in kept]
    assert labels == [
        ("q3", 1, 0.5),
        ("q3", 0, 0.9),
        ("q3", 0, 0.2),
    ]


def test_cap_no_limits_returns_all():
    kept = _cap_pairs_per_question(ROWS, None, None, None)
    assert kept == ROWS
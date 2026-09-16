import importlib.util
import math

import pytest

from legal.training.reranker import (
    ListwiseCollator,
    _assert_no_leak,
    _cap_pairs_per_question,
    _GroupBatchSampler,
    _listnet_loss,
    _row_groups,
    train_transformer_reranker,
)

_HAS_TORCH = importlib.util.find_spec("torch") is not None
needs_torch = pytest.mark.skipif(not _HAS_TORCH, reason="cần torch")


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


def test_train_rejects_unknown_loss(tmp_path):
    with pytest.raises(ValueError, match="loss"):
        train_transformer_reranker(tmp_path / "p.jsonl", tmp_path / "o", seed=1, loss="hinge")


def test_train_rejects_max_train_samples_with_listnet(tmp_path):
    with pytest.raises(ValueError, match="max-train-samples"):
        train_transformer_reranker(
            tmp_path / "p.jsonl", tmp_path / "o", seed=1, loss="listnet", max_train_samples=10
        )


def test_row_groups_basic():
    assert _row_groups(["a", "a", "b", "b", "b", "a"]) == [[0, 1, 5], [2, 3, 4]]


def test_assert_no_leak():
    _assert_no_leak(["q1"], ["q2"], {"q9"})
    _assert_no_leak(["q1"], ["q2"], None)
    with pytest.raises(ValueError, match="dev"):
        _assert_no_leak(["q1", "q9"], ["q2"], {"q9"})


def test_group_sampler_keeps_whole_groups():
    groups = [[0, 1, 2, 3, 4, 5], [6, 7], [8, 9, 10, 11, 12, 13]]
    batches = list(_GroupBatchSampler(groups, batch_size=2, shuffle=False, seed=1))
    assert batches == [[0, 1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13]]
    assert sorted(i for batch in batches for i in batch) == list(range(14))


def test_group_sampler_seeded_deterministic():
    groups = [[i] for i in range(20)]
    first = list(_GroupBatchSampler(groups, batch_size=3, shuffle=True, seed=7))
    second = list(_GroupBatchSampler(groups, batch_size=3, shuffle=True, seed=7))
    assert first == second
    assert sorted(i for batch in first for i in batch) == list(range(20))


@needs_torch
def test_listnet_matches_hand_computation():
    torch = pytest.importorskip("torch")
    logits = torch.tensor([2.0, 0.0, -1.0, 1.0, 0.0])
    labels = torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0])
    loss = _listnet_loss(logits, labels, [3, 2])
    expected = (
        -math.log(1.0 / (math.exp(2.0) + 1.0 + math.exp(-1.0)))
        - math.log(math.exp(1.0) / (math.exp(1.0) + 1.0))
    ) / 2
    assert abs(float(loss) - expected) < 1e-4


@needs_torch
def test_listnet_rejects_bad_groups():
    torch = pytest.importorskip("torch")
    with pytest.raises(ValueError, match="đúng 1 positive"):
        _listnet_loss(torch.zeros(3), torch.zeros(3), [3])
    with pytest.raises(ValueError, match="đúng 1 positive"):
        _listnet_loss(torch.zeros(3), torch.ones(3), [3])
    with pytest.raises(ValueError, match="không khớp"):
        _listnet_loss(torch.zeros(4), torch.tensor([1.0, 0.0, 0.0, 0.0]), [3])


@needs_torch
def test_collator_groups_and_reorders():
    torch = pytest.importorskip("torch")

    def fake_pad(rows):
        count = len(rows)
        return {
            "input_ids": torch.zeros(count, 4, dtype=torch.long),
            "attention_mask": torch.ones(count, 4, dtype=torch.long),
        }

    rows = [
        {"question_id": "b", "labels": 0.0},
        {"question_id": "a", "labels": 0.0},
        {"question_id": "b", "labels": 1.0},
        {"question_id": "a", "labels": 0.0},
        {"question_id": "a", "labels": 0.0},
    ]
    out = ListwiseCollator(fake_pad)(rows)
    assert out["group_sizes"].tolist() == [2, 3]
    assert out["labels"].tolist() == [0.0, 1.0, 0.0, 0.0, 0.0]
    assert out["input_ids"].shape == (5, 4)
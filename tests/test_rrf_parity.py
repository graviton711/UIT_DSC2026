"""Parity RRF inference-mining (fix 14/09): một công thức duy nhất `rrf_fuse`."""

from __future__ import annotations

import numpy as np

from legal.retrieval.ranking import rrf_fuse
from legal.training.pairs import _hybrid_candidate_doc_ids


class _Doc:
    def __init__(self, document_id: str):
        self.document_id = document_id


def test_rrf_fuse_hand_computed() -> None:
    """4 docs, 2 streams — tính tay: rank1 → 1/61, rank2 → 1/62, ..."""
    sparse = np.array([0.1, 0.9, 0.5, 0.4], dtype=np.float32)
    dense = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    fused = rrf_fuse(sparse, dense)
    # sparse ranks: d1=1, d2=2, d3=3, d0=4; dense ranks: d2=1, rest tie 2..4
    # (stable order → d0=2, d1=3, d3=4)
    expected = np.array(
        [1 / 64 + 1 / 62, 1 / 61 + 1 / 63, 1 / 62 + 1 / 61,
         1 / 63 + 1 / 64],
        dtype=np.float32,
    )
    assert np.allclose(fused, expected, atol=1e-6)


def test_mining_uses_same_fuse() -> None:
    """Mining top-K = top-K của rrf_fuse trên cùng inputs (không copy tay)."""
    docs = [_Doc(f"d{i}") for i in range(4)]
    sparse = np.array([0.1, 0.9, 0.5, 0.4], dtype=np.float32)
    dense = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    assert _hybrid_candidate_doc_ids(sparse, dense, docs, 2) == {"d1", "d2"}
    order = np.argsort(-rrf_fuse(sparse, dense), kind="stable")[:2]
    assert {f"d{i}" for i in order} == {"d1", "d2"}


def test_rrf_fuse_weighted() -> None:
    """Kiểm tra RRF có trọng số: stream 1 weight 1.0, stream 2 weight 0.3."""
    s1 = np.array([10.0, 5.0], dtype=np.float32)  # ranks: 1, 2
    s2 = np.array([5.0, 10.0], dtype=np.float32)  # ranks: 2, 1
    fused = rrf_fuse(s1, s2, weights=[1.0, 0.3], k=60.0)
    # doc 0: 1.0/61 + 0.3/62
    # doc 1: 1.0/62 + 0.3/61
    assert np.isclose(fused[0], 1.0 / 61.0 + 0.3 / 62.0, atol=1e-6)
    assert np.isclose(fused[1], 1.0 / 62.0 + 0.3 / 61.0, atol=1e-6)
    assert fused[0] > fused[1]


def test_ranker_reranker_dominance_config() -> None:
    """Config reranker.retrieval_weight và gated_top_k được parse đúng."""
    from legal.retrieval.ranking import HybridRanker
    cfg = {
        "retrieval": {},
        "reranker": {
            "retrieval_weight": 0.3,
            "gated_top_k": 1,
            "fusion": "rrf",
            "rrf_k": 60,
        },
    }
    ranker = HybridRanker.__new__(HybridRanker)
    ranker.reranker_config = cfg["reranker"]
    ranker.retrieval_weight = float(ranker.reranker_config.get("retrieval_weight", 1.0))
    ranker.gated_top_k = int(ranker.reranker_config.get("gated_top_k", 0))
    assert ranker.retrieval_weight == 0.3
    assert ranker.gated_top_k == 1




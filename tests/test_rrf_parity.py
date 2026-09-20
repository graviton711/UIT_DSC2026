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

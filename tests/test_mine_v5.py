"""Mine v5 (inference-window): window + chunk selection ĐÚNG như serve.

Train negative cũ chỉ phủ ~6 doc / rank 2–5 (0% rank 21–40) vs inference
40 doc; doc dense-only bị đưa header chunk (sparse all-zero → 5 chunk đầu).
inference_window=True mirror serve: top-K doc RRF → mỗi doc top-chunk_k chunk
theo chunk_selection inference.
"""

from __future__ import annotations

import numpy as np
import pytest

from legal.training.pairs import (
    _hybrid_candidate_doc_ids,
    _hybrid_candidate_doc_order,
    _hybrid_doc_hardness,
    _inference_chunk_scores,
    _inference_window_candidates,
)


def test_hybrid_doc_hardness_theo_hang_rrf():
    # Mine v6: neg mang hạng RRF doc — hạng cao (blocker) điểm cao hơn.
    hardness = _hybrid_doc_hardness(["doc-a", "doc-b", "doc-c"])
    assert hardness == {"doc-a": -1.0, "doc-b": -2.0, "doc-c": -3.0}
    assert _hybrid_doc_hardness([]) == {}


def test_inference_window_candidates_per_doc_topk_in_doc_order():
    # 2 doc × 3 chunk. doc-1 xếp trước doc-0 theo RRF; k=2 → top-2 chunk/doc.
    chunk_doc_idx = np.array([0, 0, 0, 1, 1, 1], dtype=np.intp)
    scores = np.array([0.1, 0.9, 0.5, 0.2, 0.8, 0.4], dtype=np.float32)
    picks = _inference_window_candidates(
        scores, chunk_doc_idx, ["doc-1", "doc-0"], {"doc-0": 0, "doc-1": 1}, 2
    )
    # doc-1: index 4 (0.8), 5 (0.4) | doc-0: index 1 (0.9), 2 (0.5)
    assert picks == [4, 5, 1, 2]


def test_inference_window_candidates_all_zero_takes_first_k():
    # Doc lexically invisible (score 0 hết) → 5 chunk đầu — đúng hành vi serve
    # cũ (đây là degeneracy mà chunk_selection=dense loại bỏ).
    chunk_doc_idx = np.zeros(8, dtype=np.intp)
    scores = np.zeros(8, dtype=np.float32)
    picks = _inference_window_candidates(
        scores, chunk_doc_idx, ["doc-0"], {"doc-0": 0}, 5
    )
    assert picks == [0, 1, 2, 3, 4]


def test_inference_window_candidates_skips_unknown_and_empty_docs():
    chunk_doc_idx = np.array([1, 1], dtype=np.intp)
    scores = np.array([0.5, 0.9], dtype=np.float32)
    picks = _inference_window_candidates(
        scores, chunk_doc_idx, ["doc-missing", "doc-0", "doc-1"], {"doc-0": 0, "doc-1": 1}, 2
    )
    assert picks == [1, 0]  # doc-0 không có chunk → bỏ; doc-1 lấy cả 2 theo điểm


def _docs(names):
    from legal.utils.models import Document

    return [Document(document_id=f"doc-{i}", title=name, content=name + " nội dung") for i, name in enumerate(names)]


def test_hybrid_candidate_doc_order_rrf():
    docs = _docs(["a luật", "b luật", "c luật"])
    sparse = np.array([0.9, 0.1, 0.5], dtype=np.float32)
    dense = np.array([0.1, 0.9, 0.5], dtype=np.float32)
    order = _hybrid_candidate_doc_order(sparse, dense, docs, 2)
    assert len(order) == 2 and set(order) == set(_hybrid_candidate_doc_ids(sparse, dense, docs, 2))
    # Thứ tự là hạng RRF, không phải list gốc
    combined = sorted(zip(order, _hybrid_candidate_doc_ids(sparse, dense, docs, 10)), key=lambda pair: pair[0])
    assert len(combined) == 2
    assert order[0] in {"doc-0", "doc-1"}  # RRF thắng 1 trong 2 đầu


def test_inference_chunk_scores_sparse_passthrough():
    scores = np.array([0.1, 0.7, 0.3], dtype=np.float32)
    out = _inference_chunk_scores({"reranker": {"chunk_selection": "sparse"}}, None, None, "q", scores)
    assert out is scores


def test_inference_chunk_scores_dense_requires_dense():
    class _FakePipeline:
        def __init__(self):
            self.dense = None

    with pytest.raises(ValueError, match="dense.enabled"):
        _inference_chunk_scores({"reranker": {"chunk_selection": "dense"}}, _FakePipeline(), None, "q",
                                np.zeros(3, dtype=np.float32))


def test_inference_chunk_scores_dense_mismatch_lengths():
    class _FakeDense:
        def __init__(self):
            self.embeddings = [1, 2]

    class _FakePipeline:
        def __init__(self):
            self.dense = _FakeDense()

    class _FakeLexical:
        def __init__(self):
            self.chunks = [1, 2, 3]

    with pytest.raises(ValueError, match="dense chunks"):
        _inference_chunk_scores({"reranker": {"chunk_selection": "dense"}}, _FakePipeline(), _FakeLexical(), "q",
                                np.zeros(3, dtype=np.float32))
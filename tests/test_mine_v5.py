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
    _inference_chunk_scores,
)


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
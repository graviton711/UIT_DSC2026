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
    _doc_chunk_slices,
    _hybrid_candidate_doc_ids,
    _hybrid_candidate_doc_order,
    _hybrid_doc_hardness,
    _inference_chunk_scores,
    _inference_window_candidates,
    _load_shared_qembs,
    mine_training_pairs,
)


def test_hybrid_doc_hardness_theo_hang_rrf():
    # Mine v6: neg mang hạng RRF doc — hạng cao (blocker) điểm cao hơn.
    # PHẢI dương: _cap phân loại hard/random bằng score > 0 (bug 19/09:
    # hardness âm rớt hết vào nhóm random, train còn 0 neg).
    hardness = _hybrid_doc_hardness(["doc-a", "doc-b", "doc-c"])
    assert hardness == {"doc-a": 1.0, "doc-b": 0.5, "doc-c": 1.0 / 3}
    assert all(v > 0 for v in hardness.values())
    assert _hybrid_doc_hardness([]) == {}


def _fake_questions(ids):
    from types import SimpleNamespace

    return [SimpleNamespace(question_id=i, text=f"câu {i}") for i in ids]


def _write_qembs(path, ids, model="m", embed_dim=0):
    import numpy as np

    mat = np.arange(len(ids) * 4, dtype=np.float32).reshape(len(ids), 4)
    with open(path, "wb") as handle:
        np.savez_compressed(
            handle, ids=np.asarray(ids), embeddings=mat,
            model=np.asarray(model), embed_dim=np.asarray(int(embed_dim)),
        )
    return mat


def test_load_shared_qembs_hit(tmp_path):
    qs = _fake_questions(["a", "b"])
    mat = _write_qembs(tmp_path / "qembs_train.npz", ["a", "b"])
    got = _load_shared_qembs(tmp_path, qs, "m", 0)
    assert got is not None and (got == mat).all()


def test_load_shared_qembs_fallback(tmp_path):
    qs = _fake_questions(["a", "b"])
    assert _load_shared_qembs(tmp_path, qs, "m", 0) is None  # thiếu file
    _write_qembs(tmp_path / "qembs_train.npz", ["a", "b"], model="khac")
    assert _load_shared_qembs(tmp_path, qs, "m", 0) is None  # lệch model
    _write_qembs(tmp_path / "qembs_train.npz", ["a", "c"])
    assert _load_shared_qembs(tmp_path, qs, "m", 0) is None  # lệch ids/thứ tự
    _write_qembs(tmp_path / "qembs_train.npz", ["a", "b"], embed_dim=128)
    assert _load_shared_qembs(tmp_path, qs, "m", 0) is None  # lệch dim config


def test_mine_bat_negatives_random_explicit():
    # Default câm 12/2 đã stale (chain dùng 15/0) — thiếu là raise, không mine sai im lặng.
    with pytest.raises(ValueError, match="explicit"):
        mine_training_pairs({}, [], [])
    with pytest.raises(ValueError, match="explicit"):
        mine_training_pairs({}, [], [], negatives_per_query=15)


def test_save_shared_qembs_roundtrip(tmp_path):
    import logging

    import numpy as np

    from legal.training.pairs import _save_shared_qembs

    qs = _fake_questions(["a", "b"])
    mat = np.ones((2, 4), dtype=np.float32)
    _save_shared_qembs(tmp_path, qs, "m", 0, mat, logging.getLogger("t"))
    got = _load_shared_qembs(tmp_path, qs, "m", 0)
    assert got is not None and (got == mat).all()


def test_doc_slices_khop_nonzero_scan():    # Precompute 1 lần thay 40 scan/câu — picks phải bit-identical.
    rng = np.random.default_rng(2026)
    chunk_doc_idx = rng.integers(0, 40, size=2000)
    scores = rng.random(2000).astype(np.float32)
    doc_order = [f"doc-{i}" for i in rng.permutation(40)]
    doc_indices = {f"doc-{i}": i for i in range(40)}
    # map chunk_doc_idx (int position) — dung truc tiep nhu mine
    ref = _inference_window_candidates(scores, chunk_doc_idx, doc_order, doc_indices, 5)
    got = _inference_window_candidates(
        scores, chunk_doc_idx, doc_order, doc_indices, 5,
        doc_slices=_doc_chunk_slices(chunk_doc_idx),
    )
    assert got == ref
    # doc khong chunk + doc la deu skip nhu cu
    slices = _doc_chunk_slices(np.array([0, 0, 2], dtype=np.intp))
    assert list(slices[0]) == [0, 1] and list(slices[2]) == [2] and 1 not in slices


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


def test_mine_dense_mirror_serve_truncation():
    """Mine dùng chung _scores_from_embedding với serve (top-k truncate).

    Bug 19/09: mine matmul full còn serve chỉ xét top-2000 chunks (FAISS) —
    doc ngoài top bị serve cho 0 điểm nhưng mine cho điểm thật → lệch RRF top-40.
    """
    from legal.indexing.dense import _scores_from_embedding

    rng = np.random.default_rng(7)
    n_chunks, dim, n_docs = 500, 16, 50
    emb = rng.random((n_chunks, dim)).astype(np.float32)
    cdi = np.repeat(np.arange(n_docs), n_chunks // n_docs)
    q = rng.random(dim).astype(np.float32)
    # candidate_k nhỏ để ép truncate: chỉ top chunks được điểm, còn lại 0
    got = _scores_from_embedding(emb, None, cdi, n_docs, q, candidate_k=4)
    full = emb @ q
    top_docs = {int(cdi[i]) for i in np.argsort(-full)[: 4 * 8]}
    # Doc ngoài top-k chunks: serve cho 0 (truncate), mine cũ cho điểm thật.
    for d in range(n_docs):
        if d not in top_docs:
            assert got[d] == 0.0
    # minmax về [0,1], max = 1
    assert got.max() <= 1.0 + 1e-6 and got.min() >= 0.0
    assert abs(float(got.max()) - 1.0) < 1e-6
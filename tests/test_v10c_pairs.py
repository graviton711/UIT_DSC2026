"""Khóa rewrite v10c: pos nguyên, neg = blocker, fallback, không new-qids.

v10c là mảnh cuối spec v10 — 1 biến duy nhất so với v9 là phân phối neg.
Mọi assertion ở đây bảo vệ đúng cái đó: positives train v10c ≡ v9 từng chunk.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load_builder():
    spec = importlib.util.spec_from_file_location(
        "build_v10c_mod", SCRIPTS / "build_v10c_pairs.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _pos(qid, doc, passage):
    return {"question_id": qid, "document_id": doc, "label": 1,
            "retrieval_score": 0.5, "query": f"câu {qid}", "passage": passage}


def _neg(qid, doc, passage, score=0.1):
    return {"question_id": qid, "document_id": doc, "label": 0,
            "retrieval_score": score, "query": f"câu {qid}", "passage": passage}


def _chunk(doc, rank, score, text):
    return {"document_id": doc, "chunk_rank_in_doc": rank,
            "sparse_score": score, "chunk_text": text}


def _record(docs, cands):
    return {"question_id": "q1",
            "docs": [{"document_id": d, "doc_rank": r} for d, r in docs],
            "candidates": cands}


def test_blocker_selection_union_and_caps():
    mod = _load_builder()
    # gold d5 rank 5 + gold d9 rank 10 → blocker = rank < 10 (union)
    rows = [_pos("q1", "d5", "g1"), _pos("q1", "d9", "g2"),
            _neg("q1", "n1", "o1"), _neg("q1", "n2", "o2")]
    rec = _record([("d2", 2), ("d5", 5), ("d7", 7), ("d9", 10), ("d12", 12)],
                  [_chunk("d2", 1, 0.4, "b1"), _chunk("d2", 2, 0.3, "b2"),
                   _chunk("d2", 3, 0.2, "b3"), _chunk("d2", 4, 0.1, "b4"),
                   _chunk("d7", 1, 0.35, "b5"), _chunk("d5", 1, 0.9, "g1")])
    out, stats = mod.build_v10c_rows(rows, rec, blocker_docs=2, chunks_per_doc=3,
                                     neg_cap=15)
    negs = [r for r in out if not int(r["label"])]
    assert stats["blocker_docs"] == 2
    assert [r["document_id"] for r in negs] == ["d2", "d2", "d2", "d7"]
    assert [r["passage"] for r in negs] == ["b1", "b2", "b3", "b5"]  # top-3/doc
    assert all(r["retrieval_score"] > 0 for r in negs)  # sparse, nhóm hard
    assert all(r["query"] == "câu q1" for r in negs)
    assert "d12" not in {r["document_id"] for r in negs}  # rank 12, dưới gold
    assert "n1" not in {r["passage"] for r in negs}  # negs cũ bị thay hết


def test_pos_verbatim_and_neg_cap():
    mod = _load_builder()
    rows = [_pos("q1", "d5", "g1"), _pos("q1", "d5", "g2"), _neg("q1", "n1", "o1")]
    rec = _record([("d2", 2), ("d5", 5)],
                  [_chunk("d2", i, 0.4 - i * 0.01, f"b{i}") for i in range(1, 8)])
    out, _ = mod.build_v10c_rows(rows, rec, blocker_docs=5, chunks_per_doc=7,
                                 neg_cap=4)
    assert [r["passage"] for r in out if int(r["label"])] == ["g1", "g2"]  # pos nguyên
    assert len([r for r in out if not int(r["label"])]) == 4  # cap


def test_fallback_no_blocker_and_missing_record():
    mod = _load_builder()
    rows = [_pos("q1", "d1", "g1"), _neg("q1", "n1", "o1")]
    rec = _record([("d1", 1), ("d9", 9)], [_chunk("d9", 1, 0.3, "x")])
    out, stats = mod.build_v10c_rows(rows, rec)
    assert [r["passage"] for r in out if not int(r["label"])] == ["o1"]  # giữ cũ
    assert stats["neg_fallback"] == 1 and stats["neg_new"] == 0
    out2, stats2 = mod.build_v10c_rows(rows, None)  # câu vắng candidates
    assert [r["passage"] for r in out2 if not int(r["label"])] == ["o1"]
    assert stats2["neg_fallback"] == 1


def test_no_pos_and_zero_score_fail_loud():
    mod = _load_builder()
    with pytest.raises(ValueError, match="mất hết pos"):
        mod.build_v10c_rows([_neg("q1", "n1", "o1")],
                            _record([("n1", 1)], [_chunk("n1", 1, 0.3, "o1")]))
    rows = [_pos("q1", "d5", "g1")]
    rec = _record([("d2", 2), ("d5", 5)], [_chunk("d2", 1, 0.0, "b1")])
    with pytest.raises(ValueError, match="không dương"):
        mod.build_v10c_rows(rows, rec)


def test_deterministic():
    mod = _load_builder()
    rows = [_pos("q1", "d5", "g1"), _neg("q1", "n1", "o1")]
    rec = _record([("d2", 2), ("d5", 5), ("d3", 3)],
                  [_chunk("d2", 1, 0.4, "b1"), _chunk("d3", 1, 0.35, "b2")])
    out1, _ = mod.build_v10c_rows(rows, rec)
    out2, _ = mod.build_v10c_rows(rows, rec)
    assert out1 == out2

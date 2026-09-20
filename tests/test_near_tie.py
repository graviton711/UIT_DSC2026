"""reranker.near_tie — reorder cluster near-tie theo dense (offline sweep 19/09).

Cluster = dãy điểm final chênh nhau < eps. Rule dense sort dense_score desc
TRONG cluster; thứ tự ngoài cluster bất biến; flag-off = behavior champion.
"""

from __future__ import annotations

from legal.retrieval.ranking import HybridRanker
from legal.utils.models import RankedDocument


def _ranked(doc_id: str, score: float, dense: float) -> RankedDocument:
    return RankedDocument(
        document_id=doc_id,
        score=score,
        lexical_score=0.0,
        dense_score=dense,
        reference_score=0.0,
        metadata_score=0.0,
        reranker_score=0.0,
    )


def _ranker(rule: str, eps: float) -> HybridRanker:
    ranker = HybridRanker.__new__(HybridRanker)
    ranker.near_tie = {"rule": rule, "eps": eps}
    ranker.fusion = "weighted"
    return ranker


def test_off_keeps_order():
    rows = [_ranked("a", 0.9, 0.1), _ranked("b", 0.5, 0.9), _ranked("c", 0.2, 0.2)]
    out = _ranker("none", 0.05)._resolve_near_ties(rows, "q")
    assert [r.document_id for r in out] == ["a", "b", "c"]


def test_dense_reorders_within_cluster_only():
    rows = [_ranked("a", 0.90, 0.10), _ranked("b", 0.89, 0.95), _ranked("c", 0.88, 0.30)]
    out = _ranker("dense", 0.05)._resolve_near_ties(rows, "q")
    assert [r.document_id for r in out] == ["b", "c", "a"]  # sort dense desc trong cluster
    assert [r.score for r in out] == [0.89, 0.88, 0.90]  # chỉ đổi thứ tự, điểm giữ nguyên


def test_far_apart_docs_not_touched():
    rows = [
        _ranked("a", 0.90, 0.10),
        _ranked("b", 0.89, 0.95),
        _ranked("d", 0.30, 0.99),
        _ranked("e", 0.29, 0.10),
    ]
    out = _ranker("dense", 0.05)._resolve_near_ties(rows, "q")
    # cluster1 = {a,b} (chênh 0.01) → b,a; cluster2 = {d,e} (chênh 0.01) → d,e
    assert [r.document_id for r in out] == ["b", "a", "d", "e"]


def test_tie_boundary_exact_eps():
    # chênh < eps → cùng cluster; chênh > eps → tách cluster
    rows = [_ranked("a", 1.00, 0.10), _ranked("b", 0.96, 0.99)]
    assert [r.document_id for r in _ranker("dense", 0.05)._resolve_near_ties(rows, "q")] == ["b", "a"]
    rows = [_ranked("a", 1.00, 0.10), _ranked("b", 0.90, 0.99)]
    assert [r.document_id for r in _ranker("dense", 0.05)._resolve_near_ties(rows, "q")] == ["a", "b"]


def test_transitive_chain_cluster():
    # a–b chênh 0.03 (cùng cluster), b–c chênh 0.03 (cùng cluster) dù a–c = 0.06
    # lớn hơn nhiều eps cá nhân — cluster theo chuỗi (đúng sweep offline).
    rows = [
        _ranked("a", 0.90, 0.10),
        _ranked("b", 0.87, 0.99),
        _ranked("c", 0.84, 0.50),
    ]
    out = _ranker("dense", 0.05)._resolve_near_ties(rows, "q")
    assert [r.document_id for r in out] == ["b", "c", "a"]


def test_single_and_empty():
    rows = [_ranked("a", 0.9, 0.1)]
    assert [r.document_id for r in _ranker("dense", 0.05)._resolve_near_ties(rows, "q")] == ["a"]
    assert _ranker("dense", 0.05)._resolve_near_ties([], "q") == []
"""Unit tests cho pipeline hậu xử lý RRF M1-M8 trong HybridRanker._fuse_candidates_rrf.

Bao gồm:
- M1: Saturated Plateau Tie-Break
- M8: Top-FS Near-Tie Resolution (s <= 0.01, Delta <= 1.5e-4, FS <= 4 vs FS >= 8)
- M3: Low-confidence tail penalty
- M5: First-Stage consensus anchor
- M6: Dual-stage consensus bonus
- M7: High-score deep rescue
- Gated Top-1 lock
- M2, M4, M8: Clean Repeals Demotion (29 pairs)
"""

from __future__ import annotations

import numpy as np

from legal.retrieval.ranking import HybridRanker
from legal.retrieval.repeals import CLEAN_REPEALS


def test_repeals_catalog_integrity():
    assert len(CLEAN_REPEALS) == 29
    for older, newer in CLEAN_REPEALS.items():
        assert older != newer
        assert older.isdigit()
        assert newer.isdigit()


def _build_ranker(
    document_ids: list[str],
    rrf_k: int = 60,
    retrieval_weight: float = 0.3,
    gated_top_k: int = 1,
) -> HybridRanker:
    ranker = HybridRanker.__new__(HybridRanker)
    ranker.document_ids = document_ids
    ranker.rrf_k = rrf_k
    ranker.retrieval_weight = retrieval_weight
    ranker.gated_top_k = gated_top_k
    ranker.fusion = "rrf"
    return ranker


def test_empty_candidates():
    ranker = _build_ranker([])
    res = ranker._fuse_candidates_rrf(np.array([], dtype=np.int32), np.array([], dtype=np.float32))
    assert len(res) == 0


def test_m1_saturated_plateau_tiebreak():
    # 2 docs đạt trần điểm s >= 0.99, chênh <= 1e-4
    # Cross-encoder cho doc B (index 1) nhỉnh hơn doc A (index 0) 1e-5
    # Nhưng doc A có First-stage tốt hơn (index 0 < index 1)
    doc_ids = ["doc_A", "doc_B", "doc_C"]
    ranker = _build_ranker(doc_ids)

    candidate_indices = np.array([0, 1, 2], dtype=np.int32)
    scored = np.array([0.99500, 0.99501, 0.50000], dtype=np.float32)

    final_scores = ranker._fuse_candidates_rrf(candidate_indices, scored)
    # doc A (index 0) phải xếp trên doc B (index 1) nhờ M1 tiebreak theo FS
    order = np.argsort(-final_scores)
    assert doc_ids[order[0]] == "doc_A"
    assert doc_ids[order[1]] == "doc_B"
    assert doc_ids[order[2]] == "doc_C"


def test_m8_top_fs_near_tie_resolution():
    # Vùng sàn noise: s <= 0.01, chênh <= 1.5e-4
    # doc_deep (index 8, FS rank 9) có s = 0.001090
    # doc_top_fs (index 3, FS rank 4) có s = 0.000962
    # Chênh lệch = 0.000128 <= 1.5e-4. doc_top_fs có FS <= 4, doc_deep có FS >= 8.
    # M8 phải swap doc_top_fs lên trước doc_deep.
    doc_ids = [f"doc_{i}" for i in range(10)]
    ranker = _build_ranker(doc_ids, gated_top_k=0)

    candidate_indices = np.arange(10, dtype=np.int32)
    scored = np.full(10, 0.0005, dtype=np.float32)
    scored[8] = 0.001090  # FS rank 9
    scored[3] = 0.000962  # FS rank 4

    final_scores = ranker._fuse_candidates_rrf(candidate_indices, scored)
    # Thứ tự cuối cùng: doc_3 phải đứng trước doc_8
    assert final_scores[3] > final_scores[8]


def test_m8_safeguard_no_transitive_cascade():
    # Nếu FS rank không thoả FS <= 4 (ví dụ FS rank 7 và FS rank 10), không được swap
    doc_ids = [f"doc_{i}" for i in range(15)]
    ranker = _build_ranker(doc_ids, gated_top_k=0)

    candidate_indices = np.arange(15, dtype=np.int32)
    scored = np.full(15, 0.0005, dtype=np.float32)
    scored[6] = 0.000800  # FS rank 7
    scored[9] = 0.000850  # FS rank 10 nhỉnh hơn 0.000050

    final_scores = ranker._fuse_candidates_rrf(candidate_indices, scored)
    # doc_9 nhỉnh hơn điểm rerank và FS rank 7 không thoả <= 4 nên không bị M8 can thiệp
    # Reranker order giữ doc_9 > doc_6
    assert final_scores[9] > final_scores[6]


def test_clean_repeals_demotion():
    # BLLĐ 2012 (143446) bị bãi bỏ bởi BLLĐ 2019 (129823)
    doc_ids = ["143446", "129823", "999999"]
    ranker = _build_ranker(doc_ids)

    candidate_indices = np.array([0, 1, 2], dtype=np.int32)
    # Giả sử mô hình chấm 143446 điểm cao nhất, 129823 điểm nhì
    scored = np.array([0.90, 0.85, 0.10], dtype=np.float32)

    final_scores = ranker._fuse_candidates_rrf(candidate_indices, scored)
    order = np.argsort(-final_scores)

    # 143446 phải bị hạ xuống sau 129823 và 999999
    assert doc_ids[order[0]] == "129823"
    assert doc_ids[order[1]] == "999999"
    assert doc_ids[order[2]] == "143446"


def test_clean_repeals_tt24_demotion():
    # TT 24/2023 (160745) bị demote khi có TT 58/2020 (280282)
    doc_ids = ["160745", "280282", "50885"]
    ranker = _build_ranker(doc_ids)

    candidate_indices = np.array([0, 1, 2], dtype=np.int32)
    scored = np.array([0.50, 0.40, 0.30], dtype=np.float32)

    final_scores = ranker._fuse_candidates_rrf(candidate_indices, scored)
    order = np.argsort(-final_scores)

    # 160745 bị đẩy ra sau
    assert doc_ids[order[-1]] == "160745"


def test_gated_top_1_lock():
    # Reranker top 1 vững chắc phải luôn được lock ở rank 1 kể cả khi FS rank kém
    doc_ids = [f"doc_{i}" for i in range(10)]
    ranker = _build_ranker(doc_ids, gated_top_k=1)

    candidate_indices = np.arange(10, dtype=np.int32)
    scored = np.full(10, 0.1, dtype=np.float32)
    scored[9] = 0.99  # Doc 9 ở tận FS rank 10 nhưng reranker rất cao

    final_scores = ranker._fuse_candidates_rrf(candidate_indices, scored)
    order = np.argsort(-final_scores)
    assert order[0] == 9

"""Pooling chunk→doc với document_id string — regression IndexError 15/09.

Kernel retrieve-candidates rớt:
    IndexError: arrays used as indices must be of integer (or boolean) type
vì `chunk_doc_ids` (mảng str, dtype=object) bị đưa thẳng vào
`np.maximum.at(doc_scores, ...)` làm index. Fix: pool bằng
`lexical.chunk_document_indices` (int position), map ngược sang
string id chỉ khi so nhãn/ghi record.
"""
from __future__ import annotations

import numpy as np
import pytest

from legal.indexing.sparse import LexicalRetriever
from legal.utils.models import Document


@pytest.fixture
def lexical(tmp_path):
    docs = [
        Document("doc-luong", "Luong", "tiền lương hợp đồng lao động trả lương hàng tháng", {}),
        Document("doc-dat", "Dat", "quyền sử dụng đất chuyển nhượng đất nông nghiệp", {}),
        Document("doc-thue", "Thue", "thuế thu nhập cá nhân kê khai thuế", {}),
    ]
    return LexicalRetriever({}, cache_dir=tmp_path).fit(docs), docs


def test_chunk_document_indices_la_int(lexical):
    lex, _ = lexical
    assert lex.chunk_document_indices.dtype.kind == "i"


def test_pattern_cu_string_ids_lam_index_thi_crash(lexical):
    """Khóa nguyên nhân gốc: str ids KHÔNG dùng làm index numpy được."""
    lex, docs = lexical
    chunk_doc_ids = np.fromiter(
        (docs[i].document_id for i in lex.chunk_document_indices),
        dtype=object,
        count=len(lex.chunk_document_indices),
    )
    scores = lex.score_chunks("tiền lương hàng tháng")
    doc_scores = np.zeros(len(docs), dtype=np.float32)
    with pytest.raises(IndexError):
        np.maximum.at(doc_scores, chunk_doc_ids, np.asarray(scores, dtype=np.float32))


def test_pattern_moi_pool_int_map_nguoc_str(lexical):
    """Pattern đang dùng trong retrieve_candidates.py + pairs.mine_pairs."""
    lex, docs = lexical
    chunk_doc_idx = np.asarray(lex.chunk_document_indices, dtype=np.intp)
    scores = lex.score_chunks("tiền lương hàng tháng")
    doc_scores = np.zeros(len(docs), dtype=np.float32)
    np.maximum.at(doc_scores, chunk_doc_idx, np.asarray(scores, dtype=np.float32))
    top_docs = {docs[int(i)].document_id for i in np.argsort(-doc_scores)[:40]}
    assert "doc-luong" in top_docs

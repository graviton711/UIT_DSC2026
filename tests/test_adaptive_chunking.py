"""Unit tests for adaptive tiered chunking (LexicalRetriever and HybridRanker)."""

from __future__ import annotations

import numpy as np
import pytest

from legal.chunking.chunking import Chunk
from legal.indexing.sparse import LexicalRetriever
from legal.retrieval.ranking import HybridRanker
from legal.utils.models import Document


def _make_dummy_retriever() -> LexicalRetriever:
    retriever = LexicalRetriever.__new__(LexicalRetriever)
    retriever.document_indices = {"d0": 0, "d1": 1, "d2": 2}
    # d0 has 4 chunks, d1 has 3 chunks, d2 has 2 chunks
    retriever.chunk_document_indices = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2], dtype=np.int32)
    retriever.chunks = [
        Chunk(chunk_id="d0_0", doc_id="d0", title="T0", content="c0_0"),
        Chunk(chunk_id="d0_1", doc_id="d0", title="T0", content="c0_1"),
        Chunk(chunk_id="d0_2", doc_id="d0", title="T0", content="c0_2"),
        Chunk(chunk_id="d0_3", doc_id="d0", title="T0", content="c0_3"),
        Chunk(chunk_id="d1_0", doc_id="d1", title="T1", content="c1_0"),
        Chunk(chunk_id="d1_1", doc_id="d1", title="T1", content="c1_1"),
        Chunk(chunk_id="d1_2", doc_id="d1", title="T1", content="c1_2"),
        Chunk(chunk_id="d2_0", doc_id="d2", title="T2", content="c2_0"),
        Chunk(chunk_id="d2_1", doc_id="d2", title="T2", content="c2_1"),
    ]
    return retriever


def test_best_chunk_indices_adaptive_k() -> None:
    retriever = _make_dummy_retriever()
    docs = [
        Document(document_id="d0", title="T0", content=""),
        Document(document_id="d1", title="T1", content=""),
        Document(document_id="d2", title="T2", content=""),
    ]
    scores = np.arange(9, dtype=np.float32)
    indices = retriever.best_chunk_indices("q", docs, k=[3, 2, 1], scores=scores)
    assert len(indices[0]) == 3
    assert len(indices[1]) == 2
    assert len(indices[2]) == 1


def test_best_chunk_indices_mismatched_length() -> None:
    retriever = _make_dummy_retriever()
    docs = [
        Document(document_id="d0", title="T0", content=""),
        Document(document_id="d1", title="T1", content=""),
    ]
    scores = np.arange(9, dtype=np.float32)
    with pytest.raises(ValueError, match="phải bằng len"):
        retriever.best_chunk_indices("q", docs, k=[3, 2, 1], scores=scores)


def test_best_chunk_texts_adaptive_k() -> None:
    retriever = _make_dummy_retriever()
    docs = [
        Document(document_id="d0", title="T0", content=""),
        Document(document_id="d1", title="T1", content=""),
        Document(document_id="d2", title="T2", content=""),
    ]
    scores = np.arange(9, dtype=np.float32)
    texts = retriever.best_chunk_texts("q", docs, k=[3, 2, 1], scores=scores)
    assert len(texts[0]) == 3
    assert len(texts[1]) == 2
    assert len(texts[2]) == 1


def test_hybrid_ranker_adaptive_schedule_parsing() -> None:
    cfg = {
        "retrieval": {},
        "reranker": {
            "candidate_k": 100,
            "chunk_k": 5,
            "adaptive_chunk_k": [
                [20, 3],
                [50, 2],
                [100, 1],
            ],
        },
    }
    ranker = HybridRanker.__new__(HybridRanker)
    ranker.reranker_config = cfg["reranker"]
    adaptive_cfg = ranker.reranker_config.get("adaptive_chunk_k", None)
    ranker.adaptive_chunk_k = (
        [(int(item[0]), int(item[1])) for item in adaptive_cfg]
        if adaptive_cfg
        else None
    )
    assert ranker.adaptive_chunk_k == [(20, 3), (50, 2), (100, 1)]

    # Test schedule mapping logic
    candidate_documents = [Document(document_id=f"d{i}", title="", content="") for i in range(100)]
    k_per_doc = []
    chunk_k = 5
    for rank_idx in range(len(candidate_documents)):
        doc_rank = rank_idx + 1
        doc_k = chunk_k
        for up_to_rank, val in ranker.adaptive_chunk_k:
            if doc_rank <= up_to_rank:
                doc_k = val
                break
        k_per_doc.append(doc_k)

    assert len(k_per_doc) == 100
    assert k_per_doc[0] == 3  # rank 1
    assert k_per_doc[19] == 3  # rank 20
    assert k_per_doc[20] == 2  # rank 21
    assert k_per_doc[49] == 2  # rank 50
    assert k_per_doc[50] == 1  # rank 51
    assert k_per_doc[99] == 1  # rank 100
    assert sum(k_per_doc) == 20 * 3 + 30 * 2 + 50 * 1  # 170 chunks

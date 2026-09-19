"""reranker.chunk_selection — nhánh chọn chunk cho MaxP (sparse|dense).

Dense chunks trùng khớp 1:1 lexical chunks (dense thừa kế chunking lexical)
→ chunk_scores = dense.chunk_scores(query) trực tiếp; guard len kiểm config lệch.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

from legal.indexing.dense import DenseRetriever
from legal.retrieval.ranking import HybridRanker
from legal.utils.models import Document, Question


def _documents() -> list[Document]:
    return [
        Document(
            document_id="1/2021/QH15",
            title="Luật test 2021",
            content="Điều 1. Quy định chung về prueba một. Điều 2. Quy định cụ thể prueba hai.",
            metadata={},
        ),
        Document(
            document_id="2/2021/ND-CP",
            title="Nghị định test 2021",
            content="Điều 1. Hướng dẫn prueba ba chi tiết. Điều 2. Nội dung prueba bốn.",
            metadata={},
        ),
    ]


def _config(chunk_selection: str | None) -> dict:
    reranker: dict = {
        "type": "feature",
        "candidate_k": 2,
        "chunk_k": 1,
        "retrieval_blend": 0.25,
    }
    if chunk_selection is not None:
        reranker["chunk_selection"] = chunk_selection
    return {
        "retrieval": {
            "word_weight": 0.55,
            "char_weight": 0.35,
            "reference_weight": 0.10,
            "metadata_weight": 0.10,
            "word_ngram_range": [1, 2],
            "char_ngram_range": [3, 5],
            "chunking": {"max_chars": 60, "overlap_chars": 0},
            "candidate_k": 2,
            "dense": {"enabled": False},
        },
        "reranker": reranker,
        "output": {"top_k": 5},
    }


class _FakeReranker:
    def score_chunks(self, query: str, passages: list[str]) -> np.ndarray:
        return np.asarray([float(len(passage) % 7) for passage in passages], dtype=np.float32)


def _ranker(chunk_selection: str | None, cache_dir) -> HybridRanker:
    return HybridRanker(
        _config(chunk_selection), _documents(), cache_dir=cache_dir, reranker=_FakeReranker()
    )


def test_default_chunk_selection_is_sparse(tmp_path) -> None:
    assert _ranker(None, tmp_path).chunk_selection == "sparse"


def test_dense_selection_without_dense_raises(tmp_path) -> None:
    ranker = _ranker("dense", tmp_path)
    with pytest.raises(RuntimeError, match="chunk_selection=dense cần retrieval.dense"):
        ranker.rank("prueba là gì")


def test_dense_ranker_not_fit_raises() -> None:
    retriever = DenseRetriever({"enabled": False}, cache_dir=None)
    with pytest.raises(RuntimeError, match="chưa được fit"):
        retriever.chunk_scores("query")


def test_sparse_rank_smoke(tmp_path) -> None:
    ranker = _ranker(None, tmp_path)
    ranked = ranker.rank("prueba một")
    assert len(ranked) == 2
    assert {row.document_id for row in ranked[:2]} == {"1/2021/QH15", "2/2021/ND-CP"}


def test_full_predict_logs_first_and_final_query_progress(tmp_path, caplog) -> None:
    ranker = _ranker(None, tmp_path)
    questions = [Question("q1", "prueba một"), Question("q2", "prueba hai")]
    with caplog.at_level(logging.INFO, logger="legal.retrieval"):
        ranker.predict(questions)
    messages = "\n".join(record.message for record in caplog.records)
    assert "predict: 1/2 (50.0%" in messages
    assert "predict: 2/2 (100.0%" in messages
    assert "question_id=q2" in messages
    assert "rerank=" in messages

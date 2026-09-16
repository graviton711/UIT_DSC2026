from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from legal.indexing.sparse import LexicalRetriever, _minmax
from legal.utils.logging import get_logger
from legal.utils.models import Document, Question


def run_bench_dense(
    config: dict[str, Any],
    documents: list[Document],
    questions: list[Question],
    output_path: str | Path,
    model_name: str = "AITeamVN/Vietnamese_Embedding_v2",
    top_chunks: int = 200,
    batch_size: int = 64,
    max_seq_length: int = 512,
    cache_dir: str | Path | None = None,
    hybrid_weights: tuple[float, ...] = (0.7, 0.5, 0.3),
) -> dict[str, Any]:
    """Phép thử rẻ quyết định hướng dense: đo Recall@k trong pool thu hẹp.

    Thay vì encode toàn corpus (~4-6h GPU), chỉ encode **union top-`top_chunks`
    chunk theo sparse của từng câu** (Recall@200 ≈ 0.98 — đủ đại diện cho trần
    candidate). So sánh trong pool: sparse-only vs dense-only vs hybrid fusion
    (minmax + weighted sum). Recall@k đếm theo doc, công thức khớp
    `evaluate_rankings`: matches / len(relevant).

    Kết quả quyết định: hybrid vượt sparse rõ → đầu tư encode full corpus +
    tích hợp dense; ngang nhau → bỏ hướng dense.
    """
    logger = get_logger("retrieval.bench_dense")
    lexical = LexicalRetriever(config["retrieval"], cache_dir=cache_dir).fit(documents)
    chunks = lexical.chunks
    chunk_doc_ids = np.asarray([chunk.doc_id for chunk in chunks])

    # 1) Sparse scoring + dựng pool union
    pool: set[int] = set()
    sparse_full: dict[str, np.ndarray] = {}
    for index, question in enumerate(questions, start=1):
        scores = lexical.score_chunks(question.text)
        sparse_full[question.question_id] = scores.astype(np.float32)
        pool.update(int(i) for i in np.argsort(-scores)[:top_chunks])
        if index % 100 == 0 or index == len(questions):
            logger.info("Sparse scoring %d/%d — pool %d chunks", index, len(questions), len(pool))

    pool_array = np.asarray(sorted(pool))
    pool_texts = [
        f"{chunks[int(i)].title}\n{chunks[int(i)].content}".strip() for i in pool_array
    ]
    logger.info("Pool: %d chunks unique — encode bằng %s (max_seq=%d)", len(pool_array), model_name, max_seq_length)

    # 2) Encode pool + queries
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("Cài extra ML bằng: uv sync --extra ml") from exc
    model = SentenceTransformer(model_name, trust_remote_code=True)
    model.max_seq_length = max_seq_length
    pool_embeddings = model.encode(
        pool_texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    query_embeddings = model.encode(
        [question.text for question in questions],
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).astype(np.float32)

    # 3) Rank trong pool: sparse-only / dense-only / hybrid(w_sparse)
    ks = (40, 80, 100)
    methods = ["sparse"] + [f"hybrid_{int(w * 100)}" for w in hybrid_weights]
    hits: dict[str, dict[int, list[float]]] = {
        method: {k: [] for k in ks} for method in [*methods, "dense"]
    }
    covered = 0

    for query_index, question in enumerate(questions):
        relevant = set(question.positive_document_ids)
        sparse_scores = sparse_full[question.question_id]
        pool_sparse = _minmax(sparse_scores[pool_array])
        dense_all = pool_embeddings @ query_embeddings[query_index]
        pool_dense = _minmax(dense_all)

        gold_mask = np.isin(chunk_doc_ids[pool_array], list(relevant))
        if not gold_mask.any():
            continue  # gold hoàn toàn ngoài pool — đếm coverage riêng
        covered += 1

        rankings: dict[str, np.ndarray] = {"sparse": pool_sparse, "dense": pool_dense}
        for weight in hybrid_weights:
            rankings[f"hybrid_{int(weight * 100)}"] = weight * pool_sparse + (1 - weight) * pool_dense

        for method, ranking in rankings.items():
            order = np.argsort(-ranking, kind="stable")
            ranked_docs = chunk_doc_ids[pool_array[order]]
            for k in ks:
                top_k_docs = {str(doc_id) for doc_id in ranked_docs[:k]}
                matches = len(top_k_docs & relevant)
                hits[method][k].append(matches / len(relevant))

    def _recall(method: str, k: int) -> float:
        values = hits[method][k]
        return round(float(np.mean(values)), 4) if values else 0.0

    report = {
        "questions": float(len(questions)),
        "covered_in_pool": covered,
        "pool_chunks": len(pool_array),
        "top_chunks_per_query": top_chunks,
        "model": model_name,
        "max_seq_length": max_seq_length,
        "recall": {
            method: {f"@{k}": _recall(method, k) for k in ks}
            for method in hits
        },
    }
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Bench dense xong — output: %s\n%s", output_file, json.dumps(report, indent=2))
    return report

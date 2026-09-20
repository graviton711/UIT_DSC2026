from __future__ import annotations

import json
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from legal.chunking.chunking import chunks_fingerprint, load_chunks
from legal.utils.io import write_atomic
from legal.utils.logging import get_logger, stage
from legal.utils.models import Document

from .sparse import _chunk_texts, _minmax


def resolve_dense_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Tách dense config, thừa kế `chunking` từ retrieval khi dense không khai báo."""
    retrieval = config.get("retrieval", {})
    dense = dict(retrieval.get("dense", {}))
    if "chunking" not in dense and retrieval.get("chunking"):
        dense["chunking"] = retrieval["chunking"]
    return dense


def _embed_queries(model, texts: list[str], instruction: str | None, batch_size: int) -> np.ndarray:
    """Encode N queries 1 lần (batch) — tách để retrieve batch cross-question."""
    encode_kwargs: dict[str, Any] = {
        "batch_size": max(1, int(batch_size)),
        "normalize_embeddings": True,
        "show_progress_bar": False,
        "convert_to_numpy": True,
    }
    if instruction:
        encode_kwargs["prompt"] = instruction + "\nQuery: "
    return np.asarray(model.encode(list(texts), **encode_kwargs), dtype=np.float32)


def _trim_mrl(matrix: np.ndarray, embed_dim: int) -> np.ndarray:
    if embed_dim and embed_dim < matrix.shape[1]:
        matrix = matrix[:, :embed_dim]
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        matrix = matrix / np.maximum(norms, 1e-12)
    return matrix


def _scores_from_embedding(
    embeddings: np.ndarray,
    index,
    chunk_doc_indices: np.ndarray,
    num_docs: int,
    query_embedding: np.ndarray,
    candidate_k: int,
) -> np.ndarray:
    """Đuôi search + MaxP chunk→doc + minmax cho 1 query embedding (thuần numpy)."""
    chunk_k = min(len(embeddings), max(candidate_k * 8, candidate_k))
    if index is not None:
        scores, indices = index.search(query_embedding.reshape(1, -1), chunk_k)
        scores = scores[0]
        indices = indices[0]
    else:
        all_scores = embeddings @ query_embedding
        indices = np.argpartition(-all_scores, chunk_k - 1)[:chunk_k]
        indices = indices[np.argsort(-all_scores[indices])]
        scores = all_scores[indices]
    document_scores = np.zeros(num_docs, dtype=np.float32)
    for score, chunk_index in zip(scores, indices):
        if chunk_index < 0:
            continue
        document_index = int(chunk_doc_indices[chunk_index])
        document_scores[document_index] = max(document_scores[document_index], float(score))
    return _minmax(document_scores)


class DenseRetriever:
    """Sentence-Transformer chunk index with max-passage aggregation per document.

    Dùng chunking riêng (thường mịn hơn lexical, 500-800 chars) cho dense
    retrieval. Cache embeddings npz theo fingerprint (chunk params + model +
    max_length + embed_dim) nên index build trên GPU mạnh (Kaggle) copy về
    local đều tái dùng được.

    Hỗ trợ MRL (Matryoshka Representation Learning): nếu ``embed_dim`` < full
    dim, embeddings bị truncate và renormalize sau encode — giảm index size
    với mức chất lượng chấp nhận được.
    """

    def __init__(self, config: dict[str, Any], cache_dir: str | Path | None = None):
        self.config = config
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.model = None
        self.index = None
        self.embeddings: np.ndarray | None = None
        self.chunk_document_indices: np.ndarray | None = None
        self.num_documents = 0
        self.cache_path: Path | None = None

    def _load_model(self):
        if self.model is not None:
            return self.model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("Cài extra ML bằng: uv sync --extra ml") from exc
        model_name = self.config["model"]
        logger = get_logger("indexing")
        started = time.perf_counter()
        logger.info(
            "Dense model init: model=%s, max_length=%d",
            model_name,
            int(self.config.get("max_length", 32768)),
        )
        self.model = SentenceTransformer(model_name, trust_remote_code=True)
        self.model.max_seq_length = int(self.config.get("max_length", 32768))
        logger.info(
            "Dense model ready sau %.1fs (device=%s)",
            time.perf_counter() - started,
            getattr(self.model, "device", "unknown"),
        )
        return self.model

    def fit(self, documents: list[Document]) -> DenseRetriever:
        chunks, _ = load_chunks(documents, self.config.get("chunking"), self.cache_dir)
        return self.fit_chunks(chunks, documents)

    def fit_chunks(
        self,
        chunks: list[Any],
        documents: list[Document],
        write_cache: bool = True,
        build_index: bool = True,
    ) -> DenseRetriever:
        """Encode danh sách chunks cho sẵn — dùng bởi fit() và smoke (--limit).

        ``write_cache=False``: không đọc/ghi cache npz (smoke không đụng cache
        chính). ``build_index=False``: bỏ qua faiss (smoke không cần index).
        """
        logger = get_logger("indexing")
        self.num_documents = len(documents)
        doc_index = {document.document_id: index for index, document in enumerate(documents)}
        self.chunk_document_indices = np.asarray(
            [doc_index[chunk.doc_id] for chunk in chunks], dtype=np.int32
        )
        embed_dim = int(self.config.get("embed_dim", 0))
        model_extra = json.dumps(
            {
                "model": self.config.get("model"),
                "max_length": self.config.get("max_length", 32768),
                "token_budget": int(self.config.get("token_budget", 0)),
                "embed_dim": embed_dim,
            },
            sort_keys=True,
        )
        cache_path = self.cache_dir / f"dense_{chunks_fingerprint(chunks, model_extra)}.npz"
        if write_cache and cache_path.exists():
            self.cache_path = cache_path
            logger.info("Cache dense hit: %s", cache_path.name)
            # mmap read-only: OS share pages giữa các shard processes (fix OOM
            # 18/09: mỗi shard 1 bản copy embeddings + faiss copy riêng).
            # An toàn vì nhánh cache không ghi in-place (renorm chỉ ở nhánh encode).
            cached = np.load(cache_path, mmap_mode="r")
            self.embeddings = cached["embeddings"]
            logger.info("Đã nạp %d embeddings từ cache", len(self.embeddings))
        else:
            logger.info("Cache dense miss — encode %d chunks bằng %s", len(chunks), self.config.get("model"))
            with stage(logger, "encode dense embeddings"):
                import torch

                texts = _chunk_texts(chunks)
                max_length = int(self.config.get("max_length", 512))
                # Pre-truncate theo heuristic XLM-R tiếng Việt (~3 chars/token)
                # để worker multi-process không encode text dài hơn max_length.
                truncated = [text[: max_length * 3] for text in texts]
                model_name = str(self.config.get("model"))
                batch_size = int(self.config.get("batch_size", 64))

                num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
                if num_gpus > 1:
                    # Multi-GPU: workers kế thừa model object qua shared memory
                    # (spawn) — half() TRƯỚC start pool để mọi worker chạy fp16.
                    # Model gốc bị mutate về CPU vĩnh viễn bởi start pool;
                    # query-time: _load_model() load lại instance trên cuda.
                    logger.info(
                        "Encode đa GPU: %d devices qua encode_multi_process", num_gpus
                    )
                    from sentence_transformers import SentenceTransformer

                    model_started = time.perf_counter()
                    logger.info("Dense multi-GPU materialize weights trên CPU: %s", model_name)
                    st_cpu = SentenceTransformer(model_name, trust_remote_code=True, device="cpu")
                    logger.info(
                        "Dense multi-GPU weights ready sau %.1fs",
                        time.perf_counter() - model_started,
                    )
                    st_cpu.max_seq_length = max_length
                    st_cpu.half()
                    pool = st_cpu.start_multi_process_pool(
                        target_devices=[f"cuda:{gpu}" for gpu in range(num_gpus)]
                    )
                    try:
                        # precision="float32" = không quantize; compute vẫn fp16
                        # vì weights model đã half().
                        stacked_fp16 = st_cpu.encode_multi_process(
                            truncated,
                            pool,
                            batch_size=batch_size,
                            normalize_embeddings=True,
                            show_progress_bar=True,
                            precision="float32",
                        )
                    finally:
                        st_cpu.stop_multi_process_pool(pool)
                    stacked = np.asarray(stacked_fp16, dtype=np.float32)
                    self.model = None  # query-time: _load_model() load lại trên cuda
                else:
                    model = self._load_model()
                    model.max_seq_length = max_length
                    if torch.cuda.is_available():
                        model.half()
                    emb = model.encode(
                        truncated,
                        batch_size=batch_size,
                        normalize_embeddings=True,
                        show_progress_bar=True,
                        convert_to_numpy=True,
                    )
                    stacked = np.asarray(emb, dtype=np.float32)
                    self.model = model

                # encode_multi_process không normalize — renorm luôn (idempotent)
                norms = np.linalg.norm(stacked, axis=1, keepdims=True)
                stacked /= np.maximum(norms, 1e-12)
                self.embeddings = stacked
                if embed_dim and embed_dim < self.embeddings.shape[1]:
                    self.embeddings = self.embeddings[:, :embed_dim]
                    norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
                    self.embeddings = self.embeddings / np.maximum(norms, 1e-12)
                    logger.info("MRL truncate embeddings: %d → %d dims", stacked.shape[1], embed_dim)
            if cache_path and write_cache:
                logger.info("Ghi cache dense: %s", cache_path.name)

                def _save_npz(path: Path) -> None:
                    with open(path, "wb") as handle:
                        np.savez_compressed(handle, embeddings=self.embeddings)

                write_atomic(cache_path, _save_npz)
                self.cache_path = cache_path
        if build_index:
            try:
                import faiss

                self.index = faiss.IndexFlatIP(self.embeddings.shape[1])
                self.index.add(self.embeddings)
            except ImportError:
                self.index = None
        return self

    def _require_fit(self) -> None:
        if self.embeddings is None or self.chunk_document_indices is None:
            raise RuntimeError("DenseRetriever chưa được fit")

    def _query_matrix(self, queries: list[str], batch_size: int) -> np.ndarray:
        model = self._load_model()
        instruction = self.config.get("query_instruction")
        matrix = _embed_queries(model, queries, instruction, batch_size)
        return _trim_mrl(matrix, int(self.config.get("embed_dim", 0)))

    def score_all(self, query: str, candidate_k: int) -> np.ndarray:
        self._require_fit()
        query_embedding = self._query_matrix([query], 1)[0]
        return _scores_from_embedding(
            self.embeddings,
            self.index,
            self.chunk_document_indices,
            self.num_documents,
            query_embedding,
            candidate_k,
        )

    def score_all_batch(
        self, queries: list[str], candidate_k: int, batch_size: int = 64
    ) -> list[np.ndarray]:
        """Encode N queries 1 lần rồi search từng câu (retrieve batch cross-question).

        Kết quả từng câu đồng nhất bit với gọi `score_all` lẻ (cùng tail).
        """
        self._require_fit()
        if not queries:
            return []
        matrix = self._query_matrix(queries, batch_size)
        return [
            _scores_from_embedding(
                self.embeddings,
                self.index,
                self.chunk_document_indices,
                self.num_documents,
                row,
                candidate_k,
            )
            for row in matrix
        ]

    def chunk_scores(self, query: str) -> np.ndarray:
        """Điểm cosine RAW của TẤT CẢ chunks (trước pooling về doc).

        Production dense thừa kế chunking lexical (`resolve_dense_config` kế
        thừa khi không khai báo `dense.chunking`) → chunks trùng khớp 1:1 với
        `LexicalRetriever.chunks` theo thứ tự global index — nguyên liệu cho
        MaxP chọn passage theo dense (`reranker.chunk_selection=dense`).
        """
        if self.embeddings is None or self.chunk_document_indices is None:
            raise RuntimeError("DenseRetriever chưa được fit")
        model = self._load_model()
        encode_kwargs: dict[str, Any] = {
            "batch_size": 1,
            "normalize_embeddings": True,
            "show_progress_bar": False,
            "convert_to_numpy": True,
        }
        instruction = self.config.get("query_instruction")
        if instruction:
            encode_kwargs["prompt"] = instruction + "\nQuery: "
        query_embedding = np.asarray(model.encode([query], **encode_kwargs), dtype=np.float32)
        embed_dim = int(self.config.get("embed_dim", 0))
        if embed_dim and embed_dim < query_embedding.shape[1]:
            query_embedding = query_embedding[:, :embed_dim]
            norms = np.linalg.norm(query_embedding, axis=1, keepdims=True)
            query_embedding = query_embedding / np.maximum(norms, 1e-12)
        return (self.embeddings @ query_embedding[0]).astype(np.float32)

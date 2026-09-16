from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from legal.chunking.chunking import chunks_fingerprint, load_chunks
from legal.chunking.metadata import METADATA_WEIGHTS, field_match_ratio, normalize_match_value
from legal.utils.io import write_atomic
from legal.utils.logging import get_logger, stage
from legal.utils.models import Document
from legal.utils.text import REFERENCE_WEIGHTS, extract_references, normalize_text, tokenize


def _minmax(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    low = float(values.min(initial=0.0))
    high = float(values.max(initial=0.0))
    if high - low < 1e-8:
        return np.zeros_like(values)
    return (values - low) / (high - low)


def _chunk_texts(chunks: list[Any]) -> list[str]:
    return [f"{chunk.title}\n{chunk.content}".strip() for chunk in chunks]


def _build_reference_index(document_refs: list[dict[str, set[str]]]) -> dict[str, dict[str, list[int]]]:
    """Inverted index reference → doc indices, giúp score_all chỉ lookup thay vì
    quét regex trên toàn văn bản 8532 lần mỗi query (bottleneck 137s/câu)."""
    index: dict[str, dict[str, list[int]]] = {key: {} for key in REFERENCE_WEIGHTS}
    for doc_index, refs in enumerate(document_refs):
        for key in REFERENCE_WEIGHTS:
            for ref in refs[key]:
                index[key].setdefault(ref, []).append(doc_index)
    return index


def _reference_scores(
    query: str,
    reference_index: dict[str, dict[str, list[int]]],
    num_documents: int,
) -> np.ndarray:
    """Tương đương `reference_match_score(query, doc)` cho mọi doc cùng lúc.

    Với mỗi reference query nhắc tới, cộng `weight/len(wanted)` vào mọi doc có
    reference đó — tổng mỗi doc bằng `weight * |wanted ∩ doc_refs| / |wanted|`.
    """
    query_refs = extract_references(query)
    scores = np.zeros(num_documents, dtype=np.float32)
    active_weight = 0.0
    for key, weight in REFERENCE_WEIGHTS.items():
        wanted = query_refs[key]
        if not wanted:
            continue
        active_weight += weight
        per = weight / len(wanted)
        for ref in wanted:
            for doc_index in reference_index[key].get(ref, ()):
                scores[doc_index] += per
    if active_weight:
        scores /= active_weight
    return scores


def _document_metadata_norms(metadata: Mapping[str, Any]) -> dict[str, str]:
    norms: dict[str, str] = {}
    for key in METADATA_WEIGHTS:
        value = metadata.get(key)
        if value is None or not str(value).strip():
            continue
        norms[key] = normalize_match_value(str(value))
    return norms


def _build_metadata_index(
    metadata_norms: list[dict[str, str]],
) -> dict[str, dict[str, list[int]]]:
    """Inverted index giá trị metadata → doc indices (giá trị ít unique: category
    ~200, doc_type ~40 — tính ratio 1 lần mỗi unique value thay vì 8532 lần)."""
    index: dict[str, dict[str, list[int]]] = {key: {} for key in METADATA_WEIGHTS}
    for doc_index, norms in enumerate(metadata_norms):
        for key, value in norms.items():
            index[key].setdefault(value, []).append(doc_index)
    return index


def _metadata_scores_from_index(
    query: str,
    metadata_index: dict[str, dict[str, list[int]]],
    active_weights: np.ndarray,
) -> np.ndarray:
    """Tương đương `metadata_match_score(query, doc.metadata)` cho mọi doc cùng lúc."""
    query = normalize_match_value(query)
    scores = np.zeros(len(active_weights), dtype=np.float32)
    if not query:
        return scores
    query_tokens = query.split()
    query_bigrams = {f"{query_tokens[i]} {query_tokens[i + 1]}" for i in range(len(query_tokens) - 1)}
    for key, weight in METADATA_WEIGHTS.items():
        for value, doc_indices in metadata_index[key].items():
            ratio = field_match_ratio(value, query_tokens, query_bigrams)
            if ratio:
                scores[doc_indices] += weight * ratio
    np.divide(scores, active_weights, out=scores, where=active_weights > 0)
    return scores


class LexicalRetriever:
    """Word + character TF-IDF trên chunk, max-pooling về document.

    Corpus pháp luật có passage rất dài (trung bình ~39K, max 538K chars) nên
    TF-IDF trên toàn văn bản bị loãng và không khả thi; fit trên chunk (tầng
    `chunking`) rồi gộp điểm chunk về doc bằng max-pooling. Feature
    legal-reference giữ nguyên doc-level vì số hiệu/điều cần nhìn cả văn bản.
    """

    def __init__(self, config: dict[str, Any], cache_dir: str | Path | None = None):
        self.config = config
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.documents: list[Document] = []
        self.chunks: list[Any] = []
        self.word_vectorizer = TfidfVectorizer(
            tokenizer=tokenize,
            token_pattern=None,
            lowercase=False,
            ngram_range=tuple(config.get("word_ngram_range", [1, 2])),
            sublinear_tf=True,
            max_features=int(config.get("max_word_features", 250_000)),
            min_df=1,
            dtype=np.float32,
        )
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            lowercase=True,
            ngram_range=tuple(config.get("char_ngram_range", [3, 5])),
            sublinear_tf=True,
            max_features=int(config.get("max_char_features", 350_000)),
            min_df=1,
            dtype=np.float32,
        )
        self.word_matrix = None
        self.char_matrix = None
        self.chunk_document_indices: np.ndarray | None = None
        self.document_indices: dict[str, int] = {}
        self.reference_index: dict[str, dict[str, list[int]]] = {}
        self.metadata_index: dict[str, dict[str, list[int]]] = {}
        self.metadata_active: np.ndarray | None = None

    def fit(self, documents: list[Document]) -> LexicalRetriever:
        logger = get_logger("indexing")
        self.documents = documents
        chunks, _ = load_chunks(documents, self.config.get("chunking"), self.cache_dir)
        self.chunks = chunks
        doc_index = {document.document_id: index for index, document in enumerate(documents)}
        self.document_indices = doc_index
        self.chunk_document_indices = np.asarray(
            [doc_index[chunk.doc_id] for chunk in chunks], dtype=np.int32
        )
        cache_path = self.cache_dir / f"lexical_{chunks_fingerprint(chunks, 'lexical-v2')}.joblib"
        if cache_path.exists():
            logger.info("Cache lexical hit: %s", cache_path.name)
            cached = joblib.load(cache_path)
            self.word_vectorizer = cached["word_vectorizer"]
            self.char_vectorizer = cached["char_vectorizer"]
            self.word_matrix = cached["word_matrix"]
            self.char_matrix = cached["char_matrix"]
            self.reference_index = cached["reference_index"]
            self.metadata_index = cached["metadata_index"]
            self.metadata_active = cached["metadata_active"]
            logger.info(
                "Đã nạp lexical index từ cache (word %s, char %s)",
                self.word_matrix.shape,
                self.char_matrix.shape,
            )
            return self
        logger.info("Cache lexical miss — fit TF-IDF trên %d chunks", len(chunks))
        texts = _chunk_texts(chunks)
        with stage(logger, f"fit word TF-IDF ({len(chunks)} chunks)"):
            self.word_matrix = self.word_vectorizer.fit_transform(texts).tocsc()
        word_features = len(self.word_vectorizer.get_feature_names_out())
        logger.info("Word matrix %s, %d features", self.word_matrix.shape, word_features)
        with stage(logger, f"fit char TF-IDF ({len(chunks)} chunks)"):
            self.char_matrix = self.char_vectorizer.fit_transform(texts).tocsc()
        char_features = len(self.char_vectorizer.get_feature_names_out())
        logger.info("Char matrix %s, %d features", self.char_matrix.shape, char_features)
        with stage(logger, f"precompute legal references ({len(documents)} docs)"):
            document_refs = [
                extract_references(document.searchable_text) for document in documents
            ]
            self.reference_index = _build_reference_index(document_refs)
        with stage(logger, f"precompute metadata norms ({len(documents)} docs)"):
            metadata_norms = [
                _document_metadata_norms(document.metadata) for document in documents
            ]
            self.metadata_index = _build_metadata_index(metadata_norms)
            self.metadata_active = np.asarray(
                [sum(METADATA_WEIGHTS[key] for key in norms) for norms in metadata_norms],
                dtype=np.float32,
            )
        shard_index = os.environ.get("LEGALIR_SHARD_INDEX", "0")
        if shard_index not in ("", "0"):
            # Child shard: bỏ qua ghi lexical cache — 2 shards ghi cùng đường
            # dẫn gây race write_atomic (FileNotFoundError trên os.replace).
            logger.info(
                "Shard phụ (%s) — bỏ qua ghi lexical cache (chỉ fit in-memory)",
                shard_index,
            )
            return self
        if self.cache_dir:
            logger.info("Ghi cache lexical: %s", cache_path.name)
            write_atomic(
                cache_path,
                lambda path: joblib.dump(
                    {
                        "word_vectorizer": self.word_vectorizer,
                        "char_vectorizer": self.char_vectorizer,
                        "word_matrix": self.word_matrix,
                        "char_matrix": self.char_matrix,
                        "reference_index": self.reference_index,
                        "metadata_index": self.metadata_index,
                        "metadata_active": self.metadata_active,
                    },
                    path,
                    compress=3,
                ),
            )
        return self

    def _pool_chunks(self, chunk_scores: np.ndarray) -> np.ndarray:
        document_scores = np.zeros(len(self.documents), dtype=np.float32)
        np.maximum.at(document_scores, self.chunk_document_indices, chunk_scores)
        return document_scores

    def _word_char_chunk_scores(self, query: str) -> tuple[np.ndarray, np.ndarray]:
        word_query = self.word_vectorizer.transform([query]).T.tocsc()
        char_query = self.char_vectorizer.transform([normalize_text(query)]).T.tocsc()
        chunk_word = np.asarray((self.word_matrix @ word_query).toarray()).reshape(-1)
        chunk_char = np.asarray((self.char_matrix @ char_query).toarray()).reshape(-1)
        return chunk_word, chunk_char

    def score_chunk_channels(self, query: str) -> tuple[np.ndarray, np.ndarray]:
        """Điểm word/char RAW của từng chunk (trước pooling) — cho benchmark variant."""
        if self.word_matrix is None or self.char_matrix is None:
            raise RuntimeError("LexicalRetriever chưa được fit")
        return self._word_char_chunk_scores(query)

    def score_reference_all(self, query: str) -> np.ndarray:
        """Legal-reference score cho mọi doc (kênh doc-level, không qua pooling)."""
        if not self.reference_index:
            raise RuntimeError("LexicalRetriever chưa được fit")
        return _reference_scores(query, self.reference_index, len(self.documents))

    def score_all(self, query: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.word_matrix is None or self.char_matrix is None:
            raise RuntimeError("LexicalRetriever chưa được fit")
        chunk_word, chunk_char = self._word_char_chunk_scores(query)
        references = _reference_scores(query, self.reference_index, len(self.documents))
        return _minmax(self._pool_chunks(chunk_word)), _minmax(self._pool_chunks(chunk_char)), references

    def score_chunks(self, query: str) -> np.ndarray:
        """Điểm word+char của TỪNG chunk (trước max-pool) — dùng chọn passage cho reranker."""
        if self.word_matrix is None or self.char_matrix is None:
            raise RuntimeError("LexicalRetriever chưa được fit")
        chunk_word, chunk_char = self._word_char_chunk_scores(query)
        return chunk_word + chunk_char

    def best_chunk_indices(
        self,
        query: str,
        documents: list[Document],
        k: int = 1,
        scores: np.ndarray | None = None,
    ) -> list[list[int]]:
        """Top-k chunk GLOBAL INDEX của mỗi doc theo điểm sparse (xếp theo điểm).

        Helper cho cửa sổ candidate doc × chunk (retrieve-candidates): chỉ trả
        index, không build text — caller map chunk_index → text qua self.chunks.
        `best_chunk_texts` trước đây duplicate logic này; nay ủy thác về đây.
        """
        if k < 1:
            raise ValueError("k phải là số nguyên dương")
        if scores is None:
            scores = self.score_chunks(query)
        out: list[list[int]] = []
        for document in documents:
            index = self.document_indices.get(document.document_id)
            if index is None:
                out.append([])
                continue
            mask = self.chunk_document_indices == index
            candidates = np.nonzero(mask)[0]
            if not len(candidates):
                out.append([])
                continue
            top = min(k, len(candidates))
            selected = candidates[np.argpartition(-scores[candidates], top - 1)[:top]]
            selected = selected[np.argsort(-scores[selected])]
            out.append([int(i) for i in selected])
        return out

    def best_chunk_texts(
        self,
        query: str,
        documents: list[Document],
        k: int = 1,
        scores: np.ndarray | None = None,
    ) -> list[list[str]]:
        """Top-k chunk text của mỗi doc theo điểm sparse — nguyên liệu trực tiếp cho reranker.

        `scores` tùy chọn tránh tính lại matmul khi caller đã gọi `score_chunks`
        (xem `HybridRanker.rank`). Text trả về dạng `"title\\ncontent"`.
        """
        if k < 1:
            raise ValueError("k phải là số nguyên dương")
        if scores is None:
            scores = self.score_chunks(query)
        indices_per_doc = self.best_chunk_indices(query, documents, k=k, scores=scores)
        texts: list[list[str]] = []
        for document, indices in zip(documents, indices_per_doc):
            if not indices:
                fallback = f"{document.title}\n{document.content[:3000]}".strip()
                texts.append([fallback])
                continue
            texts.append(
                [f"{self.chunks[int(i)].title}\n{self.chunks[int(i)].content}".strip() for i in indices]
            )
        return texts

    def metadata_scores_all(self, query: str) -> np.ndarray:
        if self.metadata_active is None:
            raise RuntimeError("LexicalRetriever chưa được fit")
        return _metadata_scores_from_index(query, self.metadata_index, self.metadata_active)

    # dead code — không còn caller sau khi bỏ `lexical.save` (14/09 dọn). Giữ
    # stub để không gãy import nếu code ngoài gọi, nhưng mark deprecated.
    def save(self, path: str | Path) -> None:  # pragma: no cover
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, destination, compress=3)

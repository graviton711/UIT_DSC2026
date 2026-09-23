from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Sequence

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


def _fit_bm25_word(
    texts: list[str],
    tokenizer: Any,
    ngram_range: tuple[int, int],
    max_features: int,
    k1: float = 1.2,
    b: float = 0.75,
) -> tuple[Any, Any, Any, float]:
    """Fit kênh word dạng BM25 thay TF-IDF (variant lever 6 — 20/09).

    Khác TF-IDF: chuẩn hoá độ dài theo dl/avgdl (b) + saturation tf (k1).
    Nhắm đúng lỗi "doc dài lấn át" (measure-window 20/09: 7 gold ngoài 250 có
    cue đầy đủ nhưng bị doc ngắn đá xuống do tfidf cosine thiếu length-norm).
    Không dùng L2-norm (BM25 tự chuẩn hoá); vocab = CountVectorizer cùng
    tokenizer/ngram/max_features với kênh word TF-IDF để không tách vocabulary.
    Trả (count_vectorizer, ma trận BM25 (chunk × feature), doc_len, avgdl).
    Score query = BM25_matrix @ one-hot(query terms), query terms lấy qua
    `vectorizer.transform` để ăn cả bigram.
    """
    from sklearn.feature_extraction.text import CountVectorizer

    if not k1 > 0:
        raise ValueError(f"bm25.k1 phải > 0, nhận {k1!r}")
    if not 0.0 <= b <= 1.0:
        raise ValueError(f"bm25.b phải trong [0, 1], nhận {b!r}")
    vectorizer = CountVectorizer(
        tokenizer=tokenizer,
        token_pattern=None,
        lowercase=False,
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=1,
        dtype=np.float32,
    )
    counts = vectorizer.fit_transform(texts).tocsc()  # (n_chunk, n_feat)
    n_chunk, _ = counts.shape
    doc_len = np.asarray(counts.sum(axis=1)).reshape(-1).astype(np.float32)
    avgdl = float(doc_len.mean()) if doc_len.size else 1.0
    avgdl = max(avgdl, 1e-6)
    df = np.asarray((counts > 0).sum(axis=0)).reshape(-1).astype(np.float32)
    idf = np.log1p((n_chunk - df + 0.5) / (df + 0.5)).astype(np.float32)
    # CSC: mỗi nnz thuộc row counts.indices[i] — không dùng repeat(diff(indptr))
    # (đó là nnz-per-column, gán nhầm dl giữa các chunk).
    row_dl = doc_len[counts.indices].astype(np.float32)
    denom = counts.data + k1 * (1.0 - b + b * (row_dl / avgdl))
    weighted = counts.copy()
    weighted.data = (counts.data * (k1 + 1.0) / np.maximum(denom, 1e-6)).astype(np.float32)
    # nhân idf theo cột (không np.diag — 250k feature sẽ bùng bộ nhớ)
    weighted = weighted.tocsr().multiply(idf[np.newaxis, :]).tocsc()
    return vectorizer, weighted, doc_len, avgdl


def _score_bm25_query(bm25_matrix: Any, vectorizer: Any, query: str) -> np.ndarray:
    """Điểm BM25 của từng chunk cho query: tổng cột feature của các term có mặt.

    Dùng `vectorizer.transform([query])` để tách term đúng như lúc fit
    (tokenizer + ngram [1,2]) — lookup thủ công bằng `tokenize` bỏ sót bigram.
    Mỗi term tính 1 lần (dedup, qtf=1 — chuẩn cho query ngắn).
    """
    q = vectorizer.transform([query])
    if q.nnz == 0:
        return np.zeros(bm25_matrix.shape[0], dtype=np.float32)
    term_ids = np.asarray(sorted(set(q.indices)), dtype=np.int64)
    return np.asarray(bm25_matrix[:, term_ids].sum(axis=1)).reshape(-1).astype(np.float32)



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
        # word_scoring: tfidf (champion, mặc định — bit-identical khi flag-off)
        # | bm25 (lever 6, 20/09 — chuẩn hoá độ dài dl/avgdl + saturation tf).
        self.word_scoring = str(config.get("word_scoring", "tfidf")).lower()
        if self.word_scoring not in ("tfidf", "bm25"):
            raise ValueError(
                f"retrieval.word_scoring phải là 'tfidf' hoặc 'bm25', nhận {self.word_scoring!r}"
            )
        bm25_cfg = config.get("bm25", {}) or {}
        self.bm25_k1 = float(bm25_cfg.get("k1", 1.2))
        self.bm25_b = float(bm25_cfg.get("b", 0.75))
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
        # BM25 variant (word_scoring=bm25): count vectorizer + ma trận đã nhân idf.
        self.bm25_vectorizer = None
        self.bm25_matrix = None
        self.bm25_avgdl: float | None = None
        self.title_vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
            dtype=np.float32,
        )
        self.title_matrix = None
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
        # Fingerprint phải chứa mode + tham số BM25 — nếu không cache cũ (tfidf
        # hoặc bm25 khác k1/b) đè im lặng số mới (cùng class bug fingerprint
        # 19/09: đổi chunk_selection mà dùng chunk_text cũ).
        word_ngram = tuple(self.config.get("word_ngram_range", [1, 2]))
        max_word = int(self.config.get("max_word_features", 250_000))
        if self.word_scoring == "bm25":
            lexical_extra = (
                f"lexical-v3-{self.word_scoring}"
                f"-k1_{self.bm25_k1}-b_{self.bm25_b}"
                f"-ngram_{word_ngram[0]}-{word_ngram[1]}-max_{max_word}"
            )
        else:
            lexical_extra = f"lexical-v2-{self.word_scoring}"
        cache_path = self.cache_dir / (
            f"lexical_{chunks_fingerprint(chunks, lexical_extra)}.joblib"
        )
        if cache_path.exists():
            logger.info("Cache lexical hit: %s", cache_path.name)
            cached = joblib.load(cache_path)
            self.word_vectorizer = cached["word_vectorizer"]
            self.char_vectorizer = cached["char_vectorizer"]
            self.word_matrix = cached["word_matrix"]
            self.char_matrix = cached["char_matrix"]
            self.bm25_vectorizer = cached.get("bm25_vectorizer")
            self.bm25_matrix = cached.get("bm25_matrix")
            self.bm25_avgdl = cached.get("bm25_avgdl")
            if self.word_scoring == "bm25":
                if self.bm25_matrix is None:
                    raise RuntimeError(
                        "Cache lexical thiếu bm25_matrix cho mode bm25 "
                        f"({cache_path.name}) — xoá cache và fit lại"
                    )
                cached_k1 = cached.get("bm25_k1", self.bm25_k1)
                cached_b = cached.get("bm25_b", self.bm25_b)
                if abs(float(cached_k1) - self.bm25_k1) > 1e-9 or abs(
                    float(cached_b) - self.bm25_b
                ) > 1e-9:
                    raise RuntimeError(
                        f"Cache BM25 k1/b ({cached_k1}/{cached_b}) khác config "
                        f"({self.bm25_k1}/{self.bm25_b}) — xoá cache và fit lại"
                    )
            self.reference_index = cached["reference_index"]
            self.metadata_index = cached["metadata_index"]
            self.metadata_active = cached["metadata_active"]
            self.title_vectorizer = cached.get("title_vectorizer")
            self.title_matrix = cached.get("title_matrix")
            if self.title_matrix is None:
                title_texts = [normalize_text(document.title) for document in documents]
                self.title_vectorizer = TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    min_df=1,
                    sublinear_tf=True,
                    dtype=np.float32,
                )
                self.title_matrix = self.title_vectorizer.fit_transform(title_texts).tocsc()
            logger.info(
                "Đã nạp lexical index từ cache (word %s, char %s, title %s, mode %s)",
                self.word_matrix.shape,
                self.char_matrix.shape,
                self.title_matrix.shape,
                self.word_scoring,
            )
            return self
        logger.info("Cache lexical miss — fit TF-IDF trên %d chunks", len(chunks))
        texts = _chunk_texts(chunks)
        with stage(logger, f"fit word TF-IDF ({len(chunks)} chunks)"):
            self.word_matrix = self.word_vectorizer.fit_transform(texts).tocsc()
        word_features = len(self.word_vectorizer.get_feature_names_out())
        logger.info("Word matrix %s, %d features", self.word_matrix.shape, word_features)
        if self.word_scoring == "bm25":
            with stage(logger, f"fit word BM25 ({len(chunks)} chunks)"):
                self.bm25_vectorizer, self.bm25_matrix, _, avgdl = _fit_bm25_word(
                    texts,
                    tokenize,
                    tuple(self.config.get("word_ngram_range", [1, 2])),
                    int(self.config.get("max_word_features", 250_000)),
                    self.bm25_k1,
                    self.bm25_b,
                )
                self.bm25_avgdl = float(avgdl)
            logger.info("BM25 word matrix %s (avgdl %.1f)", self.bm25_matrix.shape, self.bm25_avgdl)
        with stage(logger, f"fit char TF-IDF ({len(chunks)} chunks)"):
            self.char_matrix = self.char_vectorizer.fit_transform(texts).tocsc()
        char_features = len(self.char_vectorizer.get_feature_names_out())
        logger.info("Char matrix %s, %d features", self.char_matrix.shape, char_features)
        with stage(logger, f"fit title TF-IDF ({len(documents)} docs)"):
            title_texts = [normalize_text(document.title) for document in documents]
            self.title_matrix = self.title_vectorizer.fit_transform(title_texts).tocsc()
        logger.info("Title matrix %s, %d features", self.title_matrix.shape, len(self.title_vectorizer.get_feature_names_out()))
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
                        "bm25_vectorizer": self.bm25_vectorizer,
                        "bm25_matrix": self.bm25_matrix,
                        "bm25_avgdl": self.bm25_avgdl,
                        "bm25_k1": self.bm25_k1,
                        "bm25_b": self.bm25_b,
                        "title_vectorizer": self.title_vectorizer,
                        "title_matrix": self.title_matrix,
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
        if self.word_scoring == "bm25":
            if self.bm25_matrix is None:
                raise RuntimeError("word_scoring=bm25 nhưng chưa fit bm25_matrix")
            chunk_word = _score_bm25_query(self.bm25_matrix, self.bm25_vectorizer, query)
        else:
            word_query = self.word_vectorizer.transform([query]).T.tocsc()
            chunk_word = np.asarray((self.word_matrix @ word_query).toarray()).reshape(-1)
        char_query = self.char_vectorizer.transform([normalize_text(query)]).T.tocsc()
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

    def score_title_all(self, query: str) -> np.ndarray:
        """Điểm TF-IDF tiêu đề văn bản (title stream) cho toàn bộ documents."""
        if self.title_matrix is None or self.title_vectorizer is None:
            return np.zeros(len(self.documents), dtype=np.float32)
        q_vec = self.title_vectorizer.transform([normalize_text(query)]).T.tocsc()
        scores = np.asarray((self.title_matrix @ q_vec).toarray()).reshape(-1).astype(np.float32)
        return _minmax(scores)

    def score_all(
        self,
        query: str,
        chunk_scores: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.word_matrix is None or self.char_matrix is None:
            raise RuntimeError("LexicalRetriever chưa được fit")
        if chunk_scores is None:
            chunk_word, chunk_char = self._word_char_chunk_scores(query)
        else:
            # Caller đã tính (vd mine gọi score_chunk_channels trước) — tái dùng,
            # khỏi transform + matmul lần 2. Cùng phép tính → bit-identical.
            chunk_word, chunk_char = chunk_scores
        references = _reference_scores(query, self.reference_index, len(self.documents))
        return _minmax(self._pool_chunks(chunk_word)), _minmax(self._pool_chunks(chunk_char)), references

    def score_chunks(self, query: str) -> np.ndarray:
        """Điểm word+char của TỪNG chunk (trước max-pool) — dùng chọn passage cho reranker."""
        if self.word_matrix is None or self.char_matrix is None:
            raise RuntimeError("LexicalRetriever chưa được fit")
        chunk_word, chunk_char = self._word_char_chunk_scores(query)
        if self.word_scoring == "bm25":
            # BM25 raw (0–50) nuốt char TF-IDF (0–1) nếu cộng trực tiếp.
            # Chuẩn hoá từng kênh về [0,1] rồi blend theo word/char_weight —
            # cùng tỉ lệ với doc-level trong ranking.py. TF-IDF giữ cộng raw
            # để bit-identical champion khi flag-off.
            word_w = float(self.config.get("word_weight", 0.55))
            char_w = float(self.config.get("char_weight", 0.35))
            return word_w * _minmax(chunk_word) + char_w * _minmax(chunk_char)
        return chunk_word + chunk_char

    def best_chunk_indices(
        self,
        query: str,
        documents: list[Document],
        k: int | Sequence[int] = 1,
        scores: np.ndarray | None = None,
    ) -> list[list[int]]:
        """Top-k chunk GLOBAL INDEX của mỗi doc theo điểm sparse (xếp theo điểm).

        Helper cho cửa sổ candidate doc × chunk (retrieve-candidates): chỉ trả
        index, không build text — caller map chunk_index → text qua self.chunks.
        `best_chunk_texts` trước đây duplicate logic này; nay ủy thác về đây.
        Hỗ trợ k là Sequence[int] cho adaptive chunking theo từng tài liệu.
        """
        if isinstance(k, (list, tuple)):
            if len(k) != len(documents):
                raise ValueError(f"len(k) ({len(k)}) phải bằng len(documents) ({len(documents)})")
            k_list = [int(x) for x in k]
            for val in k_list:
                if val < 1:
                    raise ValueError("Mọi giá trị k phải là số nguyên dương")
        else:
            if k < 1:
                raise ValueError("k phải là số nguyên dương")
            k_list = [int(k)] * len(documents)

        if scores is None:
            scores = self.score_chunks(query)
        out: list[list[int]] = []
        for doc_idx, document in enumerate(documents):
            index = self.document_indices.get(document.document_id)
            if index is None:
                out.append([])
                continue
            mask = self.chunk_document_indices == index
            candidates = np.nonzero(mask)[0]
            if not len(candidates):
                out.append([])
                continue
            doc_k = k_list[doc_idx]
            top = min(doc_k, len(candidates))
            selected = candidates[np.argpartition(-scores[candidates], top - 1)[:top]]
            selected = selected[np.argsort(-scores[selected])]
            out.append([int(i) for i in selected])
        return out

    def best_chunk_texts(
        self,
        query: str,
        documents: list[Document],
        k: int | Sequence[int] = 1,
        scores: np.ndarray | None = None,
    ) -> list[list[str]]:
        """Top-k chunk text của mỗi doc theo điểm sparse — nguyên liệu trực tiếp cho reranker.

        `scores` tùy chọn tránh tính lại matmul khi caller đã gọi `score_chunks`
        (xem `HybridRanker.rank`). Text trả về dạng `"title\\ncontent"`.
        Hỗ trợ k là Sequence[int] cho adaptive chunking theo từng tài liệu.
        """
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

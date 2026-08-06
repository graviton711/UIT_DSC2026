from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .data import Document, Question, RankedDocument
from .text import normalize_text, reference_match_score, split_legal_text, tokenize


def _minmax(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    low = float(values.min(initial=0.0))
    high = float(values.max(initial=0.0))
    if high - low < 1e-8:
        return np.zeros_like(values)
    return (values - low) / (high - low)


class LexicalRetriever:
    """Word + character TF-IDF, with legal-reference features kept separate."""

    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.documents: list[Document] = []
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

    def fit(self, documents: list[Document]) -> LexicalRetriever:
        self.documents = documents
        texts = [document.searchable_text for document in documents]
        self.word_matrix = self.word_vectorizer.fit_transform(texts)
        self.char_matrix = self.char_vectorizer.fit_transform(texts)
        return self

    def score_all(self, query: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.word_matrix is None or self.char_matrix is None:
            raise RuntimeError("LexicalRetriever chưa được fit")
        word_query = self.word_vectorizer.transform([query])
        char_query = self.char_vectorizer.transform([normalize_text(query)])
        word = np.asarray((self.word_matrix @ word_query.T).toarray()).reshape(-1)
        char = np.asarray((self.char_matrix @ char_query.T).toarray()).reshape(-1)
        references = np.array(
            [reference_match_score(query, document.searchable_text) for document in self.documents],
            dtype=np.float32,
        )
        return _minmax(word), _minmax(char), references

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, destination, compress=3)


class DenseRetriever:
    """Sentence-Transformer chunk index with max-passage aggregation per document."""

    def __init__(self, config: dict[str, Any], cache_dir: str | Path | None = None):
        self.config = config
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.model = None
        self.index = None
        self.embeddings: np.ndarray | None = None
        self.chunk_document_indices: np.ndarray | None = None
        self.num_documents = 0

    def _load_model(self):
        if self.model is not None:
            return self.model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("Cài extra ML bằng: uv sync --extra ml") from exc
        model_name = self.config["model"]
        self.model = SentenceTransformer(model_name, trust_remote_code=True)
        self.model.max_seq_length = int(self.config.get("max_length", 1024))
        return self.model

    def _fingerprint(self, documents: list[Document]) -> str:
        digest = hashlib.sha256()
        digest.update(str(self.config.get("model")).encode())
        digest.update(str(self.config.get("max_length", 1024)).encode())
        for document in documents:
            digest.update(document.document_id.encode("utf-8"))
            digest.update(document.searchable_text.encode("utf-8"))
        return digest.hexdigest()[:20]

    def fit(self, documents: list[Document]) -> DenseRetriever:
        self.num_documents = len(documents)
        fingerprint = self._fingerprint(documents)
        cache_path = self.cache_dir / f"dense_{fingerprint}.npz" if self.cache_dir else None
        if cache_path and cache_path.exists():
            cached = np.load(cache_path)
            self.embeddings = cached["embeddings"]
            self.chunk_document_indices = cached["chunk_document_indices"]
        else:
            chunks: list[str] = []
            chunk_doc_indices: list[int] = []
            for document_index, document in enumerate(documents):
                for chunk in split_legal_text(document.content, max_chars=3500, overlap_chars=250):
                    chunks.append(f"{document.title}\n{chunk}".strip())
                    chunk_doc_indices.append(document_index)
            model = self._load_model()
            self.embeddings = np.asarray(
                model.encode(
                    chunks,
                    batch_size=int(self.config.get("batch_size", 8)),
                    normalize_embeddings=True,
                    show_progress_bar=True,
                    convert_to_numpy=True,
                ),
                dtype=np.float32,
            )
            self.chunk_document_indices = np.asarray(chunk_doc_indices, dtype=np.int32)
            if cache_path:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    cache_path,
                    embeddings=self.embeddings,
                    chunk_document_indices=self.chunk_document_indices,
                )
        try:
            import faiss

            self.index = faiss.IndexFlatIP(self.embeddings.shape[1])
            self.index.add(self.embeddings)
        except ImportError:
            self.index = None
        return self

    def score_all(self, query: str, candidate_k: int) -> np.ndarray:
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
        chunk_k = min(len(self.embeddings), max(candidate_k * 8, candidate_k))
        if self.index is not None:
            scores, indices = self.index.search(query_embedding, chunk_k)
            scores = scores[0]
            indices = indices[0]
        else:
            all_scores = self.embeddings @ query_embedding[0]
            indices = np.argpartition(-all_scores, chunk_k - 1)[:chunk_k]
            indices = indices[np.argsort(-all_scores[indices])]
            scores = all_scores[indices]
        document_scores = np.zeros(self.num_documents, dtype=np.float32)
        for score, chunk_index in zip(scores, indices):
            if chunk_index < 0:
                continue
            document_index = int(self.chunk_document_indices[chunk_index])
            document_scores[document_index] = max(document_scores[document_index], float(score))
        return _minmax(document_scores)


class HybridRanker:
    """Shared ranking engine: combine lexical, dense and legal-reference scores.

    The reranker is injected by the caller (see `rerank.build_reranker`); the
    ranking behavior, including the blend and the offset that keeps reranked
    candidates above the un-reranked tail, is preserved from LegalIRPipeline.
    """

    def __init__(
        self,
        config: dict[str, Any],
        documents: list[Document],
        cache_dir: str | Path | None = None,
        reranker: Any = None,
    ):
        self.config = config
        self.documents = documents
        self.document_ids = [document.document_id for document in documents]
        self.lexical = LexicalRetriever(config["retrieval"]).fit(documents)
        dense_config = config["retrieval"].get("dense", {})
        self.dense = None
        if dense_config.get("enabled", False):
            self.dense = DenseRetriever(dense_config, cache_dir=cache_dir).fit(documents)
        self.reranker = reranker
        self.reranker_config = config.get("reranker", {})

    def _retrieval_scores(self, query: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        retrieval_config = self.config["retrieval"]
        word, char, references = self.lexical.score_all(query)
        dense = np.zeros(len(self.documents), dtype=np.float32)
        if self.dense is not None:
            dense = self.dense.score_all(query, int(retrieval_config.get("candidate_k", 250)))
        combined = (
            float(retrieval_config.get("word_weight", 0.55)) * word
            + float(retrieval_config.get("char_weight", 0.35)) * char
            + float(retrieval_config.get("reference_weight", 0.10)) * references
            + float(retrieval_config.get("dense", {}).get("weight", 0.0)) * dense
        )
        return combined, word + char, dense, references

    def rank(self, query: str) -> list[RankedDocument]:
        combined, lexical, dense, references = self._retrieval_scores(query)
        initial_order = np.argsort(-combined, kind="stable")
        final_scores = combined.copy()
        reranker_scores = np.zeros(len(self.documents), dtype=np.float32)
        if self.reranker is not None:
            candidate_k = min(
                len(self.documents), int(self.reranker_config.get("candidate_k", 80))
            )
            candidate_indices = initial_order[:candidate_k]
            candidate_documents = [self.documents[index] for index in candidate_indices]
            candidate_retrieval = [float(combined[index]) for index in candidate_indices]
            scored = self.reranker.score(query, candidate_documents, candidate_retrieval)
            blend = float(self.reranker_config.get("retrieval_blend", 0.2))
            candidate_final = (1.0 - blend) * scored + blend * combined[candidate_indices]
            # Every reranked candidate must remain above the un-reranked tail even when
            # configured retrieval weights sum to more than one.
            final_scores[candidate_indices] = candidate_final + float(combined.max()) + 1e-3
            reranker_scores[candidate_indices] = scored
        order = np.argsort(-final_scores, kind="stable")
        return [
            RankedDocument(
                document_id=self.document_ids[index],
                score=float(final_scores[index]),
                lexical_score=float(lexical[index]),
                dense_score=float(dense[index]),
                reference_score=float(references[index]),
                reranker_score=float(reranker_scores[index]),
            )
            for index in order
        ]

    def predict(self, questions: list[Question]) -> dict[str, list[RankedDocument]]:
        return {question.question_id: self.rank(question.text) for question in questions}

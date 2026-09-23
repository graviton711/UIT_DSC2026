# legal.indexing

Sparse index + dense index. Chỉ xử lý offline — không chứa logic rank (thuộc `legal.retrieval`).

| File | Trách nhiệm |
|---|---|
| `sparse.py` | `LexicalRetriever` — word+char TF-IDF trên chunk (max-pooling về doc), inverted index reference + metadata; kênh phụ `title_vectorizer` TF-IDF (1,2)-gram trên document.title (`score_title_all`, mặc định `title_weight=0.0` trong production); `score_chunks` trả điểm từng chunk (trước pool), `best_chunk_texts` chọn top-k chunk/doc cho reranker; cache joblib theo fingerprint; variant `retrieval.word_scoring=bm25` (kênh word BM25 chunk-level: saturation `k1` + length-norm `b`, vocab/ngram chung với TF-IDF, query terms qua `vectorizer.transform` để ăn bigram, chỉ dùng đo first-stage window qua `measure-window-bm25`) |
| `dense.py` | `DenseRetriever` (SentenceTransformer + FAISS), `resolve_dense_config`; cache npz theo fingerprint |

Input: `list[Document]` (đi qua `chunking.load_chunks`). Output: index artifacts
đã cache (joblib/npz) — dùng chung cho cả IR lẫn QA.

Dependency: `legal.utils`, `legal.chunking`.


# legal.indexing

Sparse index + dense index. Chỉ xử lý offline — không chứa logic rank (thuộc `legal.retrieval`).

| File | Trách nhiệm |
|---|---|
| `sparse.py` | `LexicalRetriever` — word+char TF-IDF trên chunk (max-pooling về doc), inverted index reference + metadata; `score_chunks` trả điểm từng chunk (trước pool), `best_chunk_texts` chọn top-k chunk/doc cho reranker; cache joblib theo fingerprint |
| `dense.py` | `DenseRetriever` (SentenceTransformer + FAISS), `resolve_dense_config`; cache npz theo fingerprint |

Input: `list[Document]` (đi qua `chunking.load_chunks`). Output: index artifacts
đã cache (joblib/npz) — dùng chung cho cả IR lẫn QA.

Dependency: `legal.utils`, `legal.chunking`.

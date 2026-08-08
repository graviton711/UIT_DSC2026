# legal.chunking

Chunk văn bản pháp luật + metadata có cấu trúc.

| File | Trách nhiệm |
|---|---|
| `chunking.py` | `Chunk`, `split_legal_text` (Điều/Chương → numbered → câu), `chunk_documents`, `load_chunks` + fingerprint (cache JSONL) |
| `metadata.py` | `parse_link_metadata` (doc_type/doc_number/year/category/title từ link thuvienphapluat), `metadata_match_score` (bỏ dấu 2 phía), `strip_diacritics`, `normalize_title` |
| `passage.py` | `best_passage` — chọn passage tốt nhất cho query (dùng bởi reranker + evidence QA) |

Input: `list[Document]` (+ params chunking). Output: `list[Chunk]` với
fingerprint dùng chung cho cache lexical (joblib), dense (npz) và store (DuckDB).

Dependency: `legal.utils`.

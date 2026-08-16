# legal.retrieval

Retrieve + rerank — engine rank chung cho cả hai task.

| File | Trách nhiệm |
|---|---|
| `ranking.py` | `HybridRanker` — blend lexical + dense + reference + metadata; reranker qua DI; offset bảo toàn thứ tự candidate; `chunk_k>0` → chọn top-k chunk bằng sparse (`best_chunk_texts`) rồi max-pool điểm chunk về doc |
| `rerank.py` | `pair_features` (10 đặc trưng) + `FEATURE_NAMES`, `FeatureReranker`, `TransformerReranker` (classifier), `QwenReranker` (causal yes/no), `build_reranker`; cả hai đều có `score_chunks(query, passages)` cho luồng chunk-level |
| `pipeline.py` | `RetrievalPipeline` — facade IR: HybridRanker + cache_dir/reranker từ config |
| `evaluation.py` | `evaluate_rankings` — Recall/Precision top_k 1-5 (metric IR); `evaluate_candidate_recall` — Recall@K diagnostic candidate (K tùy biến qua `--cutoffs`, mặc định 5..250) |
| `submission.py` | `rankings_to_submission`, `create_submission_files`, `validate_submission` (3-5 doc/câu) |

IR dừng tại đây (đóng submission). QA tiếp tục sang `legal.generation`.

Dependency: `legal.utils`, `legal.chunking`, `legal.indexing`.

`reranker.type=qwen` dùng Qwen3-Reranker: prompt gồm instruction tiếng Anh +
query + passage, sau đó lấy xác suất token `yes` so với `no`. Nó không dùng
đường `AutoModelForSequenceClassification` của BGE. `max_length` mặc định 2048,
`passage_max_chars` mặc định 10000 và `max_content_chars` mặc định 1MB (cap nội
dung doc trước khi trích passage — 5 doc >1MB trong corpus, max 7,9MB, làm
`best_passage` mất tới 5s/call). Step `predict-ir-qwen` override
`passage_max_chars=4500` (≈ 1550 token — dưới mức cắt 2048 nên không phí token).

### Chunk-level rerank (`chunk_k`)

Mặc định `chunk_k=0` → reranker tự trích passage bằng `best_passage` (heuristic
cũ, chỉ dùng cho type=feature/qwen fallback). Khi `chunk_k>0` với reranker có
`score_chunks`:

1. `HybridRanker.rank` gọi `LexicalRetriever.score_chunks(query)` — điểm
   word+char từng chunk (có sẵn từ index, trước max-pool).
2. `best_chunk_texts` chọn top-`chunk_k` chunk của mỗi candidate doc theo điểm
   đó (recipe TopK-R3/KeyB2: selection bằng chính index retrieval).
3. Reranker chấm từng chunk rồi `max`-pool về điểm doc (recipe MaxP/Dai&Callan).

Bỏ được `best_passage` (đếm trùng từ thô, không dùng index) và đảm bảo
`max_length` khớp chunk thay vì cắt passage 4500 chars. Dữ liệu train phải mine
cùng `chunk_k` (xem `legal.training.pairs`).

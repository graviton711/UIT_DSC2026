# legal.retrieval

Retrieve + rerank — engine rank chung cho cả hai task.

| File | Trách nhiệm |
|---|---|
| `ranking.py` | `HybridRanker` — blend lexical + dense + reference + metadata; reranker qua DI; offset bảo toàn thứ tự candidate; `chunk_k>0` → chọn top-k chunk theo `chunk_selection` (sparse|dense) rồi max-pool điểm chunk về doc; `candidates_fingerprint` cho eval check window |
| `rerank.py` | `TransformerReranker` (LoRA classifier), `build_reranker` (fail-fast khi model local thiếu); `score_chunks(query, passages)` cho luồng chunk-level; batch gom passage theo độ dài để giảm padding |
| `pipeline.py` | `RetrievalPipeline` — facade IR: HybridRanker + cache_dir/reranker từ config |
| `evaluation.py` | `evaluate_rankings` — Recall/Precision top_k 1-5 (metric IR); `evaluate_candidate_recall` — Recall@K diagnostic candidate (K tùy biến qua `--cutoffs`, mặc định 5..250); `rankings_to_submission`, `create_submission_files`, `validate_submission` (3-5 doc/câu, nguồn duy nhất) |
| `submission.py` | Shim tương thích — re-export từ `evaluation.py` (không duplicate logic) |

IR dừng tại đây (đóng submission). QA tiếp tục sang `legal.generation`.

Dependency: `legal.utils`, `legal.chunking`, `legal.indexing`.

### Chunk-level rerank (`chunk_k`)

Mặc định `chunk_k=0` → reranker tự trích passage bằng `best_passage` (heuristic
cũ). Khi `chunk_k>0` với reranker có `score_chunks`:

1. `HybridRanker.rank` gọi `LexicalRetriever.score_chunks(query)` — điểm
   word+char từng chunk (có sẵn từ index, trước max-pool).
2. `best_chunk_texts` chọn top-`chunk_k` chunk của mỗi candidate doc theo điểm
   đó (recipe TopK-R3/KeyB2: selection bằng chính index retrieval).
3. Reranker chấm từng chunk rồi `max`-pool về điểm doc (recipe MaxP/Dai&Callan).

Bỏ được `best_passage` (đếm trùng từ thô, không dùng index) và đảm bảo
`max_length` khớp chunk thay vì cắt passage 4500 chars. Dữ liệu train phải mine
cùng `chunk_k` (xem `legal.training.pairs`).

### Reranker Dominance (Asymmetric RRF)

Khi kết hợp điểm Cross-Encoder và First-Stage bằng RRF (`fusion=rrf`):
* `rrf_fuse(*streams, weights=..., k=60.0)`: hỗ trợ trọng số không đối xứng qua `weights`.
* `reranker.retrieval_weight` (mặc định 1.0, cấu hình khuyến nghị 0.3): hạ tỷ trọng First-Stage để ngăn First-Stage phủ quyết (veto) các tài liệu Cross-Encoder đã xếp hạng cao.
* `reranker.gated_top_k` (mặc định 0): bảo toàn tuyệt đối top-k ứng viên của Cross-Encoder trong danh sách xếp hạng cuối cùng.

### Adaptive Tiered Chunking (`adaptive_chunk_k`)

Khi mở rộng `candidate_k` (ví dụ lên 100), để tránh bùng nổ số lượng chunk và nhiễu distractor ở rank sâu:
* `reranker.adaptive_chunk_k`: danh sách các ngưỡng `[[up_to_rank, k_val], ...]`.
* Ví dụ: `[[20, 3], [50, 2], [100, 1]]` (Rank 1-20 lấy 3 chunks, Rank 21-50 lấy 2 chunks, Rank 51-100 lấy 1 chunk).
* `LexicalRetriever.best_chunk_texts` và `best_chunk_indices` hỗ trợ `k` là `int` hoặc `Sequence[int]`.


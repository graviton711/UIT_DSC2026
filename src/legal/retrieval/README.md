# legal.retrieval

Retrieve + rerank — engine rank chung cho cả hai task.

| File | Trách nhiệm |
|---|---|
| `ranking.py` | `HybridRanker` — blend lexical + dense + reference + metadata + title stream (`title_weight`); reranker qua DI; offset bảo toàn thứ tự candidate; `chunk_k>0` → chọn top-k chunk theo `chunk_selection` (sparse|dense) rồi max-pool điểm chunk về doc; `candidates_fingerprint` cho eval check window |
| `structural.py` | `StructuralInjector` — tiêm văn bản cấu trúc vào đuôi candidate_k (rank 39-40): trích dẫn điều khoản tác nghiệp (`quy định tại`, `theo quy định tại`), liên kết văn bản sửa đổi (`sua-doi-...`), luật định danh viện dẫn |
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
* `reranker.candidate_k`: **cố định = 40** (mọi nỗ lực mở rộng lên $k=60$ hoặc $k=100$ đều bị Negative Leakage — Reranker sinh điểm dương tính giả từ hard negatives đẩy rớt các gold thật ở rank 4–5 trên Private Test: $0.9360 \rightarrow 0.93496$).
* `retrieval.title_weight`: mặc định **0.0 (tắt)**; thử nghiệm $w=0.4$ cho thấy các luật khung có tiêu đề trùng từ khóa làm loãng các văn bản hướng dẫn chi tiết trên test thực tế ($0.9348$).
* `reranker.retrieval_weight` (mặc định 1.0, cấu hình khuyến nghị 0.3): hạ tỷ trọng First-Stage để ngăn First-Stage phủ quyết (veto) các tài liệu Cross-Encoder đã xếp hạng cao.
* `reranker.gated_top_k` (mặc định 0, cấu hình khuyến nghị 1): bảo toàn tuyệt đối top-k ứng viên của Cross-Encoder trong danh sách xếp hạng cuối cùng.

### Adaptive Tiered Chunking (`adaptive_chunk_k`)

Khi mở rộng `candidate_k` (ví dụ lên 100), để tránh bùng nổ số lượng chunk và nhiễu distractor ở rank sâu:
* `reranker.adaptive_chunk_k`: danh sách các ngưỡng `[[up_to_rank, k_val], ...]`.
* Ví dụ: `[[20, 3], [50, 2], [100, 1]]` (Rank 1-20 lấy 3 chunks, Rank 21-50 lấy 2 chunks, Rank 51-100 lấy 1 chunk).
* `LexicalRetriever.best_chunk_texts` và `best_chunk_indices` hỗ trợ `k` là `int` hoặc `Sequence[int]`.

### Post-Processing Optimization Pipeline (Milestones M1–M9)

Khi `fusion=rrf` và sử dụng `HybridRanker`, pipeline thực hiện 9 bước chuẩn hoá không phụ thuộc GPU:
1. **M1 (Saturated Plateau Tie-Break)**: Các văn bản bão hoà ở đỉnh ($s \ge 0.99, \Delta \le 10^{-4}$) được phân giải thứ hạng theo First-Stage.
2. **M8 (Top-FS Near-Tie Resolution)**: Các văn bản ở vùng sàn ($s \le 0.01, \Delta \le 1.5 \times 10^{-4}$) nếu văn bản sau thuộc Top-4 First-Stage còn văn bản trước từ hạng 8 trở đi thì đảo thứ tự ưu tiên First-Stage.
3. **M3 (Low-Confidence Tail Penalty)**: Phạt $-0.005$ cho các ứng viên ở đuôi sâu ($cr \ge 25$) và điểm rerank yếu ($s < 0.02$).
4. **M5 (First-Stage Consensus Anchor)**: Khi toàn câu hỏi có độ tự tin thấp ($\max(s) < 0.0036$), cộng $+0.008$ cho các ứng viên Top First-Stage ($cr < 4$).
5. **M6 (Dual-Stage Consensus Bonus)**: Khi ứng viên được cả First-Stage tin cậy ($cr < 3$) lẫn Reranker đánh giá cao ($s \ge 0.15$), cộng bonus $+0.0003$.
6. **M7 (High-Score Deep Rescue)**: Cứu các tài liệu bị First-Stage xếp sâu ($cr \ge 20$) nhưng Reranker đạt điểm tự tin cực cao ($s \ge 0.95$) bằng bonus $+0.003$.
7. **Gated Top-1 Lock**: Luôn bảo toàn vị trí số 1 của ứng viên dẫn đầu Reranker.
8. **Clean Repeals Demotion (M2, M4, M8)**: Hạ hạng các văn bản đã hết hiệu lực hoặc distractor hậu kỳ (từ điển `CLEAN_REPEALS`, gồm 29 cặp luật/nghị định/thông tư) khi văn bản mới cùng xuất hiện trong window.
9. **M9 (Controlled Statutory Affinity)**: Khi Top 2 có độ tự tin cao ($s \ge 0.85$), tìm tối đa 1 ứng viên duy nhất (`Cap = 1`, `cr < 20`, $s \ge 0.001$) có họ hàng pháp lý (Luật mẹ - Nghị định hướng dẫn) được cộng bonus $+0.0015$ để cứu các ca liên đới sát Top 5.



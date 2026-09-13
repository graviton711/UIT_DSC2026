# legal.training

Huấn luyện reranker + generator. Không nằm trong luồng predict — gọi riêng
qua CLI (`legal --task ir|qa train-*`).

| File | Trách nhiệm |
|---|---|
| `pairs.py` | `mine_training_pairs`/`save_training_pairs` — **chunk-level mining**: top-`reranker.chunk_n` chunk (mặc định 100) theo điểm sparse; chunk thuộc doc trong answer → positive (giữ mọi chunk), chunk sai → negative (skip `reranker.chunk_neg_min_rank` hạng đầu tránh false negative, dedup `reranker.chunk_neg_dedup`, random sample `negatives_per_query` trong window, seed config); skip câu không có positive chunk. Mỗi chunk là 1 record với nhãn của doc. `sweep_chunk_n` — khảo sát N để chốt `chunk_n`: sort điểm chunk 1 lần/câu, với mỗi N log % câu có positive, median positives/câu, median rank negative → đã chốt N=100 (retained 96.4%, median 11 pos/câu, độ hard negative không đổi từ N=40). Cả mine lẫn sweep dùng chung `_negative_chunk_candidates` (không drift). Biến thể flag-off: `use_dense_positive` (giữ positive dense-cao-nhất — micro FAIL 13/09, kill), `use_hybrid_candidates` (cửa sổ candidate = chunks trong top-K docs RRF hybrid, đúng phân phối inference — stage-aware; `_hybrid_candidate_doc_ids` sao chép `_retrieval_scores`) — mine vectorized: sparse 1 matmul/kênh cho mọi câu + qembs disk-cache (`dense_cache/qembs_*.npz`), ~4-6 phút/7000 câu |
| `reranker.py` | `train_feature_reranker`, `train_transformer_reranker` (LoRA, `--resume`/`save_steps`/`max_steps`; `--pos-per-question`/`--neg-hard-per-question`/`--neg-random-per-question` cắt theo câu — giữ 100% coverage, `_cap_pairs_per_question`; hard/random phân nhóm theo `retrieval_score` > 0 / == 0). Precision auto-detect bf16/fp16 (`is_bf16_supported()` — khớp champion; ép fp32 0.9177→0.866, experiment 12/09 đã revert) |
| `sft.py` | `prepare_sft_records`, `train_generator` (LoRA, `--resume`/`save_steps`) |

Dependency: `legal.utils`, `legal.chunking`, `legal.indexing`, `legal.retrieval`, `legal.generation`, `legal.prompts`.

`--max-steps` dùng để benchmark throughput hoặc kiểm tra OOM; khi đặt giá trị này,
Transformers dừng đúng số optimizer steps và ghi adapter vào output tạm.
Kết hợp `--max-train-samples` để microbenchmark không phải tokenize toàn bộ pairs.
